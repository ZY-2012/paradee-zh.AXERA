#!/usr/bin/env python3
"""Tiny CLI for the AX650 Paradee-zh 8M port.

Board usage (from the task directory):
  bash sdk/run_ax650.sh "今天天气很好，我们一起去公园散步吧。" out.wav --voice zh
"""
import argparse
import os
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
sys.path.insert(0, HERE)


def write_wav(path, wav, sr=24000):
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def main():
    from paradee_ax import ParadeeAX
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default="今天天气很好，我们一起去公园散步吧。")
    ap.add_argument("out", nargs="?", default="out.wav")
    local_models = "/root/paradee_ax_models"
    default_models = local_models if os.path.isdir(local_models) else os.path.join(os.path.dirname(HERE), "models")
    ap.add_argument("--model-dir", default=default_models)
    ap.add_argument("--voice", default="zh")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", action="store_true", help="prewarm G2P/ORT/axmodel (default)")
    ap.add_argument("--no-warmup", action="store_true", help="cold run (timing includes G2P init)")
    ap.add_argument("--decoder", default=None, help="optional decoder ONNX (e.g. decoder_only_fp32.onnx)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    warm = not args.no_warmup
    tts = ParadeeAX(args.model_dir, threads=args.threads, warmup=warm, decoder_path=args.decoder)
    t1 = time.perf_counter()
    wav = tts(args.text, voice=args.voice, speed=args.speed)
    t2 = time.perf_counter()
    write_wav(args.out, wav, tts.sample_rate)
    audio = len(wav) / tts.sample_rate
    print(f"init {1000*(t1-t0):.0f} ms | synth {1000*(t2-t1):.0f} ms | "
          f"audio {audio:.2f} s | RTF {(t2-t1)/max(audio,1e-9):.3f}")
    print(f"timing: {tts.last_timing}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
