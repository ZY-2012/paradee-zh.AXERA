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

- HuggingFace（预编译模型 + SDK）：https://huggingface.co/HY-2012/paradee-zh.AXERA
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

完整转换脚本与环境配置（ONNX 切图 / Pulsar2 配置）：[model_convert/README.md](model_convert/README.md)

```bash
python3 model_convert/split_onnx.py        # 折叠 QDQ + 切 A/B1/C（C 为中间图）
python3 model_convert/split_hybrid.py      # 切 decoder-only / head-only
python3 model_convert/make_head.py 512     # 常规 head H=512
python3 model_convert/make_head.py 1024    # 长句 head H=1024
```

<a id="platform"></a>
## 支持平台

- AX650N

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
│   ├── npu1/                # 可选 NPU1 head（HuggingFace 提供）
│   │   ├── head_h512.axmodel
│   │   └── head_h1024.axmodel
│   └── config.json
├── python/                  # paradee_ax + 离线 G2P
├── cpp/                     # C++ 源码 + 交叉编译
├── samples/hybrid/          # 板端样例
├── setup.sh
└── run_ax650.sh
```

### 获取模型（GitHub 源码）

本仓库不含 axmodel/ONNX。下载 HF 的 hybrid 模型到 `models/`：

```bash
huggingface-cli download HY-2012/paradee-zh.AXERA --include "models/*" --local-dir .
```

或手动从 https://huggingface.co/HY-2012/paradee-zh.AXERA 下载
`subA.onnx`、`subB1.onnx`、`decoder_only.onnx`、`decoder_only_fp32.onnx`（可选）、`head_h512/1024.axmodel`、
`config.json`。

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
# 检查包完整性
bash setup.sh

# 默认 C++ hybrid
bash run_ax650.sh "今天天气很好，我们一起去公园散步吧。" out.wav
bash run_ax650.sh "The quick brown fox jumps over the lazy dog." en.wav

# 音色 / 语速 / 线程
bash run_ax650.sh "会议定在下周三下午三点。" out.wav --voice zh --speed 1.0 --threads 4

# Python hybrid
bash run_ax650.sh "你好。" out.wav --python
```

手动调用：

```bash
./bin/paradee_ax650 --text "你好。" --voice zh --out out.wav --models models --threads 4
./bin/paradee_ax650 --phonemes "ㄋㄧ2ㄏㄠ3." --voice zh --out out.wav --models models
```


<a id="results"></a>
## 结果（精度与样例）


样例（正常长短句、中英文）：

| 音频 | 文本 |
|---|---|
| [▶](samples/hybrid/ax_00_zh.wav) | 你好。 |
| [▶](samples/hybrid/ax_02_zh.wav) | 今天天气很好，我们一起去公园散步吧。 |
| [▶](samples/hybrid/ax_03_zh.wav) | 会议定在下周三下午三点，地点是十二楼的会议室。 |
| [▶](samples/hybrid/ax_09_zh_long.wav) | 人工智能正在改变我们的生活，语音合成技术可以让机器用自然的声音说话。 |
| [▶](samples/hybrid/ax_04_en.wav) | The quick brown fox jumps over the lazy dog. |
| [▶](samples/hybrid/ax_05_en.wav) | Hello, welcome to the Paradee text to speech demo. |
| [▶](samples/hybrid/ax_10_en_long.wav) | The meeting will be held in the conference room on the twelfth floor. Please arrive ten minutes early and bring your notes. |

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



### NPU1 可选模型（HuggingFace）

HuggingFace 仓库额外提供 NPU1 版本 head 模型，便于后续兼容或对比：

```text
models/npu1/head_h512.axmodel
models/npu1/head_h1024.axmodel
```

它们是同样的 U16/S8 量化权重，只是 `npu_mode=NPU1` 编译；质量与 NPU3 版本一致。
本地使用时把 NPU1 head 放进单独的模型目录即可：

```bash
mkdir -p models_npu1
cp models/*.onnx models/config.json models_npu1/
cp models/npu1/head_h*.axmodel models_npu1/
MODEL_DIR=$PWD/models_npu1 bash run_ax650.sh "你好。" out_npu1.wav
```

对应 RTF（C++，默认 int8 decoder，自适应切分）：

| 用例 | NPU3（默认） | NPU1（可选） |
|---|---:|---:|
| 短句 1.35 s | 111–118 ms / RTF 0.082–0.087 | 149–156 ms / RTF 0.110–0.115 |
| 常规句 4.35 s | 256–262 ms / RTF 0.059–0.060 | 268–290 ms / RTF 0.062–0.067 |
| 会议句 5.27 s | 281–285 ms / RTF 0.053–0.054 | 309–330 ms / RTF 0.059–0.063 |
| 长句 10.20 s | 556 ms / RTF 0.055 | 603–608 ms / RTF 0.059–0.060 |

NPU1 的 head 单次约 42 ms，NPU3 约 15 ms；所以 NPU1 主要作为兼容/备选，默认仍推荐 NPU3。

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