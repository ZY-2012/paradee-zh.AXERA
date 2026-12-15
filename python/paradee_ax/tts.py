"""Paradee-zh 8M on AX650: hybrid CPU/NPU runtime.

Only the hybrid pipeline is provided:

  A   (CPU, ONNX) : input_ids,speed,voice -> durations + token features
  B1  (CPU, ONNX) : expanded token features -> frame features / F0 / N / asr skip
  decoder (CPU, ONNX) : frame features -> decoder output (dynamic S)
  head (NPU3, axmodel, H=512/1024) : decoder output + F0 + noise -> waveform

The decoder keeps the exact dynamic frame count S on CPU.  The head has no
time-global InstanceNorm, so it can run on a fixed H (512/1024) with a tail-copy padding
and crop the output back to S*600 samples.  This keeps the timbre and avoids
the bucket-padding artefacts of a fully static vocoder.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .paradee_zh import ParadeeZhEn, excitation_noise, FRAME_HOP

MAX_FRAMES = 512            # head_h1024 supports 2*S <= 1024


class ParadeeAX(ParadeeZhEn):
    """Hybrid AX650 runtime: decoder on CPU, head/iSTFT on NPU."""

    def __init__(self, model_dir, config_path=None, threads=2, provider="CPUExecutionProvider",
                 verbose=False, warmup=False, decoder_path=None):
        model_dir = Path(model_dir)
        config_path = Path(config_path) if config_path else model_dir / "config.json"
        cfg = json.load(open(config_path, encoding="utf-8"))
        self.vocab = cfg["vocab"]
        self.voices = cfg["voices"]
        self.languages = cfg.get("languages", {})
        self.sample_rate = cfg.get("sample_rate", 24000)
        # join / tolerant defaults come from the reference implementation
        from .paradee_zh import (JOIN, TOLERANT, EDGE_HEAD_KEEP_MS, EDGE_TAIL_KEEP_MS,
                                 PAUSE_SEAM_MS, PAUSE_SENTENCE_MS)
        self.join = JOIN
        self.tolerant = TOLERANT
        self.edge_head_keep_ms = EDGE_HEAD_KEEP_MS
        self.edge_tail_keep_ms = EDGE_TAIL_KEEP_MS
        self.pause_seam_ms = PAUSE_SEAM_MS
        self.pause_sentence_ms = PAUSE_SENTENCE_MS
        self.last_dropped = []
        self._peak_seen = 0.0
        self._g2p = {}
        self.verbose = verbose

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.A = ort.InferenceSession(str(model_dir / "subA.onnx"), so, providers=[provider])
        self.B1 = ort.InferenceSession(str(model_dir / "subB1.onnx"), so, providers=[provider])
        dec_path = Path(decoder_path) if decoder_path else model_dir / "decoder_only.onnx"
        self._dec = ort.InferenceSession(str(dec_path), so, providers=[provider])
        self.model_dir = model_dir
        self._head = {}
        self.last_timing = {}
        if warmup:
            # Pay the one-time costs at service start instead of the first request:
            # misaki's Chinese phrase dictionary (~12-20 s on A55), jieba, the
            # ORT kernel init and the axmodel load. A real (short) synthesis is
            # the only reliable way to touch all of them.
            try:
                self("你好。", voice="zh")
            except Exception:
                pass

    def _head_session(self, H):
        if H not in self._head:
            import axengine as axe
            path = self.model_dir / f"head_h{H}.axmodel"
            self._head[H] = axe.InferenceSession(str(path))
        return self._head[H]

    def _run_hybrid(self, b1, S, noise, voice_row):
        """Decoder exact on CPU (dynamic S), head static on NPU (tail-copy padding).

        The head has no time-global InstanceNorm; copying the last M dec-frames
        after the valid part and again at the very end keeps both the valid
        prefix and the head's last-element gates identical to the exact run
        (host fp32: mel 0.9995 vs the full int8 reference).
        """
        import time
        t0 = time.perf_counter()
        dec_out = self._dec.run(None, {
            "/Concat_5_output_0": b1[0],
            "/F0_conv/Conv_output_0": b1[1],
            "/N_conv/Conv_output_0": b1[2],
            "/asr_res/asr_res.0/Conv_output_0": b1[3],
            "voice": np.array([voice_row], np.int64),
        })[0]
        t_dec = (time.perf_counter() - t0) * 1000.0
        H = 512 if 2 * S <= 512 else 1024
        if not (self.model_dir / f"head_h{H}.axmodel").is_file():
            raise RuntimeError(f"missing head_h{H}.axmodel for S={S}")
        M = max(0, min(40, (H - 2 * S) // 2))

        def pad3(x):
            if M <= 0:
                return np.concatenate([x, np.repeat(x[:, :, -1:], H - 2 * S, axis=2)], axis=2)
            first, end = x[:, :, -M:], x[:, :, -M:]
            mid = np.repeat(x[:, :, -1:], max(H - 2 * S - 2 * M, 0), axis=2)
            return np.concatenate([x, first, mid, end], axis=2)[:, :, :H]

        def pad2(x):
            if M <= 0:
                return np.concatenate([x, np.repeat(x[:, -1:], H - 2 * S, axis=1)], axis=1)
            first, end = x[:, -M:], x[:, -M:]
            mid = np.repeat(x[:, -1:], max(H - 2 * S - 2 * M, 0), axis=1)
            return np.concatenate([x, first, mid, end], axis=1)[:, :H]

        n = noise.reshape(-1)
        if len(n) < S * FRAME_HOP:
            n = np.tile(n, int(np.ceil(S * FRAME_HOP / max(len(n), 1))))
        n = n[:S * FRAME_HOP]
        if M > 0:
            tail = n[(S - M) * 300:S * 300]
            mid = np.zeros(max(H - 2 * S - 2 * M, 0) * 300, np.float32)
            npad = np.concatenate([n, tail, mid, tail])[:300 * H]
        else:
            npad = np.concatenate([n, np.zeros(max(300 * H - S * FRAME_HOP, 0), np.float32)])
        feed = {"dec": np.ascontiguousarray(pad3(dec_out)),
                "f0": np.ascontiguousarray(pad2(b1[4].reshape(1, -1))),
                "noise": np.ascontiguousarray(npad.reshape(1, -1))}
        sess = self._head_session(H)
        for i in sess.get_inputs():
            feed[i.name] = np.ascontiguousarray(feed[i.name], dtype=i.dtype)
        t1 = time.perf_counter()
        out = sess.run(None, feed)[0]
        t_head = (time.perf_counter() - t1) * 1000.0
        self.last_timing.update({"vocoder": "hybrid", "frames": S, "head_bucket": H,
                                 "decoder_ms": round(t_dec, 2), "head_ms": round(t_head, 2)})
        return out.reshape(-1)[:S * FRAME_HOP]

    # ------------------------------------------------------------ front-end
    def g2p(self, voice):
        """English-only G2P without spaCy when PARADEE_ZH_EN_BACKEND=espeak.

        misaki's en_callable already uses espeak for English words inside a
        Chinese sentence, but the reference class still imports misaki.en ->
        spaCy for an English voice. The board ships espeak-ng, so route the
        whole English sentence through it (same experimental backend the
        release documents for the code-switch path).
        """
        lang = self.voice_lang(voice)
        if (str(lang).startswith("en")
                and os.environ.get("PARADEE_ZH_EN_BACKEND", "spacy") == "espeak"):
            if lang not in self._g2p:
                from misaki import espeak

                fb = espeak.EspeakFallback(british=str(lang).endswith("gb"))

                class _Tok:
                    def __init__(self, t):
                        self.text = t

                class _EnEspeak:
                    def __call__(self, text):
                        words = text.split()
                        phones = []
                        for w in words:
                            ps, _ = fb(_Tok(w))
                            phones.append(ps or "")
                        return " ".join(phones), words

                self._g2p[lang] = _EnEspeak()
            return self._g2p[lang]
        return super().g2p(voice)

    def _run(self, phonemes, speed, voice):
        import time
        voice = self.resolve_voice(voice)
        ids = [0] + [self.vocab[c] for c in phonemes] + [0]
        voice_row = self.voices.index(voice) if voice in self.voices else 0
        t0 = time.perf_counter()
        d, f224, f512 = self.A.run(None, {
            "input_ids": np.array([ids], np.int64),
            "speed": np.array([speed], np.float32),
            "voice": np.array([voice_row], np.int64),
        })
        d = d.reshape(-1).astype(np.int64)
        S = int(d.sum())
        if S <= 0:
            return np.zeros(0, np.float32), d, ids
        if S > MAX_FRAMES:
            # split at a word/syllable boundary and concatenate the pieces
            cut = phonemes.rfind(" ", 0, len(phonemes) // 2 + 1)
            if cut < 10:
                cut = phonemes.rfind("/", 0, len(phonemes) // 2 + 1)
            if cut < 10:
                cut = len(phonemes) // 2
            a = self._run(phonemes[:cut].rstrip(" /"), speed, voice)
            b = self._run(phonemes[cut:].lstrip(" /"), speed, voice)
            return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]]), a[2] + b[2]
        idx = np.repeat(np.arange(f224.shape[2]), d)
        e224 = f224[:, :, idx]
        e512 = f512[:, :, idx]
        ta = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        b1 = self.B1.run(None, {"/MatMul_output_0": e224, "/MatMul_1_output_0": e512,
                                "voice": np.array([voice_row], np.int64)})
        tb = (time.perf_counter() - t1) * 1000.0
        # the reference supplies the same deterministic excitation noise
        noise = excitation_noise(phonemes, voice_row, speed, len(ids))
        wave = self._run_hybrid(b1, S, noise, voice_row)
        if int(d.sum()) * FRAME_HOP != len(wave):
            raise AssertionError(f"duration/audio mismatch: {int(d.sum())} frames vs {len(wave)} samples")
        self.last_timing.update({"frontend_A_ms": round(ta, 2), "predictor_B1_ms": round(tb, 2),
                                 "text": " ".join(phonemes.split())[:40]})
        return wave, d, ids

    # ------------------------------------------------------------------ API
    def synthesize(self, text, voice="zh", speed=1.0):
        return self(text, voice=voice, speed=speed)
