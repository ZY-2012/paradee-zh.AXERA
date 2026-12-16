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

**8M 参数 · 47 MB 超小体积 · AX650N 实时推理 · 中英双语 TTS**

| 项目 | 说明 |
|---|---|
| **支持语言** | 中文、英文 |
| **支持芯片** | AX650N（NPU3，三核） |
| **实时率** | **RTF 0.055–0.098**（C++）；Python 约 **0.062–0.11** |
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

### Python 环境

```bash
conda create -n paradee python=3.10
conda activate paradee

# axengine：https://github.com/AXERA-TECH/pyaxengine/releases/latest
pip install axengine-x.x.x-py3-none-any.whl

pip install -r python/requirements.txt
```

AX650 板端自带 axengine；G2P 依赖已随 `python/pylib/` 提供，板端无需联网安装。

<a id="quickstart"></a>
## 快速开始

```bash
bash setup.sh
bash run_ax650.sh "今天天气很好，我们一起去公园散步吧。" out.wav
bash run_ax650.sh "The quick brown fox jumps over the lazy dog." en.wav
bash run_ax650.sh "你好。" out_py.wav --python
```


<a id="results"></a>
## 结果（精度与样例）


| 音频 | 文本 |
|---|---|
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_00_zh.wav"></audio> | 你好。 |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_02_zh.wav"></audio> | 今天天气很好，我们一起去公园散步吧。 |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_03_zh.wav"></audio> | 会议定在下周三下午三点，地点是十二楼的会议室。 |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_09_zh_long.wav"></audio> | 人工智能正在改变我们的生活，语音合成技术可以让机器用自然的声音说话。 |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_04_en.wav"></audio> | The quick brown fox jumps over the lazy dog. |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_05_en.wav"></audio> | Hello, welcome to the Paradee text to speech demo. |
| <audio controls src="https://huggingface.co/HY-2012/paradee-zh.AXERA/resolve/main/samples/hybrid/ax_10_en_long.wav"></audio> | The meeting will be held in the conference room on the twelfth floor. Please arrive ten minutes early and bring your notes. |

<a id="speed"></a>
## 推理速度

C++（AX650N，不含进程启动；subA 8 线程，B1/decoder 4 线程）：

| 用例 | 音频 | 总耗时 | A | B1 | decoder | head | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| 短句 | 1.35 s | **111–118 ms** | 39–42 | 32–55 | 15–23 | 15 | **0.082–0.087** |
| 常规句 | 4.35 s | **256–262 ms** | 101–102 | 94–101 | 33–34 | 15 | **0.059–0.060** |
| 会议句 | 5.27 s | **281–285 ms** | 124–125 | 89–112 | 39–43 | 15 | **0.053–0.054** |
| 长句（两句） | 10.20 s | **556 ms** | 127+107 | 111+84 | 39+35 | 15+15 | **0.055** |

Python（同一 hybrid 流水线）：

| 用例 | 音频 | 总耗时 | RTF |
|---|---:|---:|---:|
| 短句 | 1.35 s | 132 ms | 0.098 |
| 会议句 | 5.28 s | 329 ms | 0.062 |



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