# C++ runtime (hybrid)

纯 C++17 实现（`cpp/src/main.cpp`）：

```
text/phonemes
  -> G2P (python/text2phonemes.py, optional)
  -> subA.onnx        (ONNX Runtime CPU, dynamic T)
  -> subB1.onnx       (ONNX Runtime CPU, dynamic S)
  -> decoder_only.onnx(ONNX Runtime CPU, dynamic S)
  -> head_h512/1024.axmodel (AX650 NPU3, fixed H + tail copy)
  -> 24 kHz WAV
```

| 文件 | 说明 |
|---|---|
| `src/main.cpp` | CLI + hybrid 流水线（特征展开、分块、噪声、head padding、H 自动选择） |
| `src/ort_runner.hpp` | ONNX Runtime C API 封装（name-based I/O） |
| `src/ax_runner.hpp` | AX_ENGINE 封装（name-based I/O） |
| `src/paradee_config.h` | 由 `models/config.json` 生成的 vocab/voice 表 |
| `src/audio.hpp` | 24 kHz mono s16 WAV 写出 |

## 编译

```bash
TOOLCHAIN_ROOT=/path/to/gcc-arm-9.2-...-aarch64-none-linux-gnu \
BSP_DIR=/path/to/ax650n_bsp_sdk/msp/out \
bash cpp/build_ax650.sh
```

依赖：

- Arm GNU 9.2 aarch64 交叉编译器
- AX650 BSP `msp/out`（`ax_engine` / `ax_sys`）
- `cpp/third_party/onnxruntime`（已带 1.21 C 头 + aarch64 1.23.2 运行库）

产物：`bin/paradee_ax650`（约 67 KB，strip 后）。

## 运行

```bash
./bin/paradee_ax650 --text "你好。" --voice zh --out out.wav --threads 4
./bin/paradee_ax650 --phonemes "ㄋㄧ2ㄏㄠ3." --voice zh --out out.wav
```

`--text` 调用 `python/text2phonemes.py`（Python G2P）；`--phonemes` 为纯 C++。
`--verbose` 额外输出 `A / B1 / decoder / head` 分段耗时。
`--decoder PATH` 可切换 decoder（默认 `models/decoder_only.onnx` = int8 QLinearConv；FP32 回退用 `models/decoder_only_fp32.onnx`）。
`LD_LIBRARY_PATH` 需包含 `./lib`、`/soc/lib`；根目录 `run_ax650.sh` 已处理。

## 说明

- 只提供 hybrid 流水线；C++ 与 Python SDK 的声学路径一致。
- head 按 `2*S` 自动选择 H=512 / 1024；NPU3 常规 head 约 15 ms，长句 30 ms。
- `subA` 使用 8 个 ORT 线程，`subB1` / decoder 使用 `--threads`（默认 4 最优）；
  这是 8 核 A55 上的实测最优组合。
- C++ 噪声使用 `std::mt19937_64`，与 Python numpy 不同；内容一致，波形不逐样本相同。
- 多句文本按标点切分，按 phoneme 长度估算帧数，贪心合并到约 250 帧预算；
  短句合并、长句拆开，单段超预算时按 word 边界兜底切分。
- 句间接缝 100 ms，逗号/word 切分 40 ms；目标 chunk 保持在 H=512（S<=256）。
- 首次运行加载 ORT/axmodel 约 5–8 s；热运行约 0.15–0.7 s/句。
