#!/usr/bin/env python3
"""Text -> Paradee phoneme string for the C++ runtime.

The C++ binary can call this helper with `--text`; `run_ax650.sh` also uses it.
Only the G2P is Python (misaki/pypinyin/jieba); all acoustic inference is C++.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pylib"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--voice", default="zh")
    ap.add_argument("--config", default=os.path.join(HERE, "..", "models", "config.json"))
    a = ap.parse_args()
    text = a.text
    if a.text_file:
        text = open(a.text_file, encoding="utf-8").read()
    if not text:
        ap.error("need --text or --text-file")
    from paradee_ax import ParadeeAX
    tts = ParadeeAX.phonemize_only(a.config)
    ps, _ = tts.phonemize(text, a.voice)
    sys.stdout.write(ps)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
