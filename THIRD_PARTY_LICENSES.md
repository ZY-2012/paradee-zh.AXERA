# Third-party components, licenses and obligations

Audited 2026-11-29 against the versions actually used to build and run v1.2.1.
This file is informative for users; the authoritative texts are the upstream LICENSE files.

## 1. Components whose code or weights are part of this work

| Component | Version | License | How it is used | Redistributed here? |
|---|---|---|---|---|
| [Paradee](https://github.com/sahilmahendrakar/paradee) | v1.3 (`af5ca1a`) | **Apache-2.0** | architecture, training/eval code lineage, v1.3 checkpoints for hot-start | code: no (vendored at build time); weights: **derived**, yes |
| [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) | 1.1-zh | **Apache-2.0** | teacher model; phoneme vocabulary used unchanged | **derived weights**, yes (distilled student) |
| [misaki](https://github.com/hexgrad/misaki) | 0.9.4 | **Apache-2.0** | G2P front end (runtime dependency) | no (pip) |
| [pypinyin](https://github.com/mozillazg/python-pinyin) | 0.55.0 | MIT | Mandarin readings (runtime) | no (pip) |
| [jieba](https://github.com/fxsjy/jieba) | 0.42.1 | MIT | word segmentation (runtime) | no (pip) |
| [spaCy](https://github.com/explosion/spaCy) | 3.8.16 | MIT | English G2P path (runtime, optional) | no (pip) |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | 1.30.0 | MIT | inference engine | no (pip) |
| [NumPy](https://numpy.org) | 2.5.3 | BSD-3-Clause | numerics | no (pip) |
| [PyTorch](https://pytorch.org) | 2.14.0 | BSD-3-Clause | training / export only | no (pip) |

## 2. GPL-family components (read this before redistribution)

| Component | Version | License | Status |
|---|---|---|---|
| [phonemizer-fork](https://github.com/bootphon/phonemizer) | 3.3.2 | **GPL-3.0-or-later** | installed by `misaki`; imported by the English G2P path |
| [espeakng-loader](https://pypi.org/project/espeakng-loader/) | 0.2.4 | **not declared** (ships `libespeak-ng`, **GPL-3.0**) | runtime dependency of the English front end |

**What this repository does and does not do.** The GPL components are *optional runtime
dependencies*: they are installed by the user through `pip`, not vendored or bundled in
this repository, and the released ONNX weights contain no espeak-ng code or data.
Whether linking/importing a GPL library from a Python module creates a derivative work
that must be GPL-licensed is **a legal question we have not resolved**. If you
redistribute a bundled application (desktop/mobile app, Docker image, hosted binary),
get your own legal advice, or start from the GPL-free path described in
`reference/research/sherpa-onnx-feasibility.md` (sherpa-onnx v2 removed espeak-ng).

Removing the text front end (a phoneme-in API) removes this dependency from the runtime.
See the release README, "Footprint and dependencies".

## 3. Training-text licenses

| Source | License | What we redistribute |
|---|---|---|
| Wikimedia Wikipedia `20231101.zh` (Chinese sentence text) | CC BY-SA 4.0 | nothing: sentence lists are not shipped with the model |
| Paradee's `training/data/wikitext_sents.json` (English sentence text) | CC BY-SA (WikiText-derived) | nothing |
| Code-switch templates (this project) | Apache-2.0 | nothing |

If you publish the sentence lists or an evaluation set built from them, you must keep the
CC BY-SA 4.0 attribution and share-alike terms for that text.

## 4. Evaluation-only tools (not part of the runtime)

Paraformer-zh (sherpa-onnx), Whisper large-v3, UTMOS22 and CAM++ are used to *measure* the
model. None of their weights are redistributed here; each keeps its own license.

## 5. AX650 C++ / Python SDK

- `cpp/src/ax_runner.hpp` is adapted from M5-TTS.AXERA (Apache-2.0);
  `cpp/src/main.cpp`, `ort_runner.hpp`, `audio.hpp` are written for this port.
- `python/paradee_ax/paradee_zh.py` is adapted from Paradee-zh v2.0.0 (Apache-2.0);
  `paradee_ax/tts.py`, `demo.py`, `text2phonemes.py` are the AX650 port.
- `python/pylib/` contains misaki, pypinyin-dict, addict and ordered-set
  (pure Python).  Their licenses are in `python/pylib/*.dist-info/`.
- ONNX Runtime `libonnxruntime.so.1.23.2` (MIT) is redistributed for the CPU
  decoder/front-end; see Microsoft ONNX Runtime LICENSE.
