#!/usr/bin/env python3
"""Collect decoder-only calibration inputs with the real A/B1 front end.

Usage (board or host with the Python G2P deps installed):
  python3 model_convert/make_decoder_calib.py \
      --models models --out work/calib/decoder

Each .npz stores feat/f0c/nc/asr/voice with the exact dynamic S of the sample.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "pylib"))

TEXTS = [
    "你好。",
    "今天很好。",
    "今天天气很好，我们一起去公园散步吧。",
    "会议定在下周三下午三点，地点是十二楼的会议室。",
    "人工智能正在改变我们的生活，语音合成技术可以让机器用自然的声音说话。",
    "会议定在下周三下午三点，地点是十二楼的会议室。请提前十分钟到达，并带上项目进度报告。",
    "今天天气很好，我们一起去公园散步吧。下午三点在十二楼会议室开会，请带上项目进度报告。",
    "语音合成技术正在快速发展。它可以把文字变成自然流畅的声音，用于手机、汽车和智能家居。",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "work" / "calib" / "decoder"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    from paradee_ax import ParadeeAX

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tts = ParadeeAX(args.models, threads=args.threads)
    n = 0
    for i, text in enumerate(TEXTS):
        speed = [1.0, 0.95, 1.05, 0.9, 1.0, 0.95, 1.05, 1.0][i % 8]
        ps, _ = tts.phonemize(text, "zh")
        ids = [0] + [tts.vocab[c] for c in ps] + [0]
        vr = tts.voices.index(tts.resolve_voice("zh"))
        d, f224, f512 = tts.A.run(None, {
            "input_ids": np.array([ids], np.int64),
            "speed": np.array([speed], np.float32),
            "voice": np.array([vr], np.int64),
        })
        d = d.reshape(-1).astype(np.int64)
        S = int(d.sum())
        if S <= 0:
            continue
        idx = np.repeat(np.arange(f224.shape[2]), d)
        b1 = tts.B1.run(None, {
            "/MatMul_output_0": f224[:, :, idx],
            "/MatMul_1_output_0": f512[:, :, idx],
            "voice": np.array([vr], np.int64),
        })
        np.savez(out / f"{n:02d}.npz",
                 feat=b1[0].astype(np.float32),
                 f0c=b1[1].astype(np.float32),
                 nc=b1[2].astype(np.float32),
                 asr=b1[3].astype(np.float32),
                 voice=np.array([vr], np.int64))
        n += 1
        print(f"{n:02d} S={S:3d} {text[:24]}")
    if n == 0:
        raise SystemExit("no calibration samples produced")
    print(f"wrote {n} samples to {out}")


if __name__ == "__main__":
    main()
