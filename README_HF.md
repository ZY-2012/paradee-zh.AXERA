---
license: apache-2.0
library_name: axera
pipeline_tag: text-to-speech
base_model:
  - greenerdalii/paradee-zh-8m-bilingual
language:
  - zh
  - en
tags:
  - axera
  - ax650
  - npu
  - tts
  - text-to-speech
  - paradee
  - kokoro
  - bilingual
  - code-switching
  - python
  - cpp
  - hybrid
pretty_name: Paradee-zh 8M — AX650N hybrid NPU/CPU (C++/Python SDK)
---

# Paradee-zh.AXERA

![RTF](https://img.shields.io/badge/RTF-0.06--0.11-brightgreen)
![Mel](https://img.shields.io/badge/mel%20vs%20host-0.998--0.9998-blue)
![NPU](https://img.shields.io/badge/NPU-AX650N-orange)
![Lang](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E4%B8%AD%E6%96%87%20%2F%20%E8%8B%B1%E6%96%87-lightgrey)
![License](https://img.shields.io/badge/license-Apache--2.0-green)

**8M · 中文/英文/句内混读 · AX650N hybrid NPU/CPU**

| 项目 | 说明 |
|---|---|
| **支持语言** | 中文、英文、句内中英混读 |
| **推理方式** | C++ / Python；hybrid：A/B1 + decoder 在 CPU，head/iSTFT 在 NPU3 |
| **支持芯片** | AX650N（NPU3，三核） |
| **模型体积** | hybrid 模型约 **47 MB**（默认 int8 decoder + FP32 回退） |
| **首句/加载** | C++ 首次加载约 **5–8 s**；之后单句 111–476 ms |
| **实时率** | **RTF 0.060–0.105**（C++）；Python 约 **0.076–0.13** |
| **精度** | mel vs host **0.9976–0.9996**（int8 decoder） |
| **输出** | 24 kHz mono WAV / s16 |

- GitHub（源码 + 转换脚本 + C++）：https://github.com/ZY-2012/paradee-zh.AXERA
- 上游模型：https://huggingface.co/greenerdalii/paradee-zh-8m-bilingual

## 目录

- [模型转换](#convert)
- [支持平台](#platform)
- [上板部署](#deploy)
- [快速开始](#quickstart)
- [结果（精度与样例）](#results)
- [推理速度](#speed)
- [参考](#refs)

<a id="convert"></a>
## 模型转换

For those who are interested in model conversion, you can try to export axmodel through:

- [The repo of AXera Platform](https://github.com/AXERA-TECH), where you can get the detailed guide.
- [Pulsar2 Link, How to Convert ONNX to axmodel](https://pulsar2-docs.readthedocs.io/en/latest/pulsar2/introduction.html)

完整转换脚本与环境配置（ONNX 切图 / Pulsar2 配置）：
[model_convert/README.md](https://github.com/ZY-2012/paradee-zh.AXERA/tree/main/model_convert)

<a id="platform"></a>
## 支持平台

| 芯片 | NPU | 模型 | 运行时 |
|---|---|---|---|
| AX650N | NPU3（三核） | `models/` hybrid，head NPU3 | C++ `bin/paradee_ax650`；Python 板端自带 axengine |

<a id="deploy"></a>
## 上板部署

```text
paradee-zh.AXERA/
├── bin/                     # paradee_ax650
├── models/
│   ├── subA.onnx            # 文本/时长前端（CPU ORT）
│   ├── subB1.onnx           # F0/N/帧特征（CPU ORT）
│   ├── decoder_only.onnx    # 默认 decoder（CPU ORT，int8 QLinearConv，动态 S）
│   ├── decoder_only_fp32.onnx # 可选 FP32 回退（CPU ORT，动态 S）
│   ├── head_h512.axmodel    # head/iSTFT（NPU3，常规）
│   ├── head_h1024.axmodel   # head/iSTFT（NPU3，长句）
│   └── config.json
├── python/                  # paradee_ax + 离线 G2P
├── samples/hybrid/
├── setup.sh
└── run_ax650.sh
```

<a id="quickstart"></a>
## 快速开始

```bash
bash setup.sh
bash run_ax650.sh "今天天气很好，我们一起去公园散步吧。" out.wav
bash run_ax650.sh "The quick brown fox jumps over the lazy dog." en.wav
bash run_ax650.sh "你好。" out_py.wav --python
```

C++ 首次加载 ORT/head 约 5–8 s；之后单句 127–602 ms。Python 默认预热
G2P/ORT/axmodel；`--no-warmup` 可测冷启动。

<a id="results"></a>
## 结果（精度与样例）

> **RTF = 推理耗时 / 音频时长；RTF < 1 为实时。**

| 音频 | 文本 | 时长 | mel vs host |
|---|---|---|---|
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_00_zh.wav"></audio> | 你好。 | 1.35 s | **0.9996** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_01_zh.wav"></audio> | 今天很好。 | 1.85 s | **0.9992** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_02_zh.wav"></audio> | 今天天气很好，我们一起去公园散步吧。 | 4.35 s | **0.9989** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_03_zh.wav"></audio> | 会议定在下周三下午三点，地点是十二楼的会议室。 | 5.28 s | **0.9991** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_04_en.wav"></audio> | The quick brown fox jumps over the lazy dog. | 3.23 s | **0.9976** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_05_en.wav"></audio> | Hello, welcome to the Paradee text to speech demo. | 3.48 s | **0.9977** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_06_en.wav"></audio> | Speech synthesis on AX650 runs faster than real time. | 4.75 s | **0.9984** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_07_zh.wav"></audio> | 这个 PR 我下午再 review 一下，CI 通过就 merge。 | 4.55 s | **0.9986** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_08_mix.wav"></audio> | This is a bilingual test: 你好，世界。 | 3.58 s | **0.9988** |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/synth_hybrid.wav"></audio> | 会议定在下周三下午三点，地点是十二楼的会议室。请提前十分钟到达，并带上项目进度报告。 | 9.57 s | **0.9976** |

常规句使用 `head_h512`（NPU3，约 15 ms），长句使用 `head_h1024`（NPU3，约 30 ms）；
mel 保持在 0.9976–0.9996。

英文样例 4 条：`ax_04_en`（quick brown）、`ax_05_en`（welcome）、
`ax_06_en`（faster than real time）、`ax_08_mix`（中英混读）。

<a id="speed"></a>
## 推理速度

C++（AX650N，不含进程启动；subA 8 线程，B1/decoder 4 线程）：

| 用例 | 音频 | 总耗时 | A | B1 | decoder | head | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短句 | 1.35 s | **111–118 ms** | 39–42 | 32–55 | 15–23 | 15 | **0.082–0.087** |
| 常规句 | 4.35 s | **256–262 ms** | 101–102 | 94–101 | 33–34 | 15 | **0.059–0.060** |
| 会议句 | 5.27 s | **281–285 ms** | 124–125 | 89–112 | 39–43 | 15 | **0.053–0.054** |
| 长句 | 9.57 s | **476 ms** | 211 | 153 | 57 | 30 | **0.050** |

Python（同一 hybrid 流水线，默认预热）：

| 用例 | 音频 | 总耗时 | RTF |
|---|---:|---:|---:|
| 短句 | 1.35 s | 132 ms | 0.098 |
| 会议句 | 5.28 s | 329 ms | 0.062 |

head_h512 换到 NPU3 后从 42 ms 降到 15 ms；decoder 使用 int8 QLinearConv 后短句约 111–118 ms。



## decoder int8（默认）

decoder 默认使用 **QLinearConv int8**，ONNX 输入仍然是动态 `S`（没有固定 shape）。
A/B1 本来就是 weight-only int8；只有 decoder 的 Conv 从 FP32 改为 int8：

```text
models/decoder_only.onnx        # 默认 int8，QLinearConv，动态 S
models/decoder_only_fp32.onnx   # 可选的 FP32 回退
```

如果要求与 FP32 严格一致，可切回 FP32：

```bash
# C++
bash run_ax650.sh "会议定在下周三下午三点。" out_fp32.wav \
  --decoder models/decoder_only_fp32.onnx

# Python
bash run_ax650.sh "会议定在下周三下午三点。" out_fp32.wav --python \
  --decoder models/decoder_only_fp32.onnx
```

| 用例 | int8 decoder（默认） | FP32 decoder（可选） |
|---|---:|---:|
| 短句 1.35 s | **111–118 ms / RTF 0.082–0.087** | 127–142 ms / RTF 0.094–0.105 |
| 会议句 5.27 s | **281–285 ms / RTF 0.053–0.054** | 333–357 ms / RTF 0.063–0.068 |
| 长句 9.57 s | **476 ms / RTF 0.050** | 579–602 ms / RTF 0.060–0.063 |
| 英文短句 3.38 s | **220 ms / RTF 0.065** | 279–293 ms / RTF 0.083–0.087 |

质量：int8 decoder 与 FP32 decoder mel **0.9996–0.9998**；相对 host
**0.9976–0.9996**。主观基本无差异；严格逐位一致请使用 FP32 回退。

## 为什么只有 head 在 NPU3

A/B1/decoder 的输出长度随文本变化，而 Pulsar2 只接受静态 shape。把动态部分
pad 到固定长度会改变双向 LSTM / InstanceNorm 的统计量；板端/host 实测：

| 子图 | padding 实验 | 有效前缀 cos |
|---|---|---|
| A | T 74 → 96 | durations 0.907 / feat224 0.956 |
| B1 | S 211 → 224 | feat 0.994 |
| B1 | S 211 → 256 | feat 0.986 |
| decoder | 10 个 InstanceNormalization | 整段音频 mel 约 0.983 |

head/iSTFT 没有跨时间 InstanceNorm，只要尾部复制 padding 就能保持有效前缀和
`Slice(-1)` 门控一致，mel 仍为 **0.9998**。因此 head/iSTFT 放到 **NPU3**；
A/B1 保持 CPU 精确执行；decoder 默认使用 CPU int8（QLinearConv，动态 S），
需要逐位一致时可切到 `decoder_only_fp32.onnx`。

当前会议句的板端分解：A 约 124 ms、B1 约 90 ms、decoder int8 约 39 ms、
head 约 15 ms；CPU 三图仍占约 90% 的时间。要再显著提速，应继续优化 CPU 的
A/B1/decoder（线程、图融合、拷贝），或等 Pulsar2 支持动态 time shape /
可用的 masked InstanceNorm。

<a id="refs"></a>
## 参考

- 上游 Paradee-zh v2.0.0（Apache-2.0）：https://github.com/green-dalii/paradee-zh
- 上游模型：https://huggingface.co/greenerdalii/paradee-zh-8m-bilingual
- Pulsar2：https://pulsar2-docs.readthedocs.io
- AXERA：https://github.com/AXERA-TECH
- 工程结构参考：M5-TTS.AXERA、Paraformer-zh.AXERA

## License

Apache-2.0（模型与代码）。第三方许可见 `LICENSE`、`NOTICE`、
`THIRD_PARTY_LICENSES.md`。
