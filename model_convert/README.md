# Model conversion (Paradee-zh 8M → AX650 hybrid)

Required: Pulsar2 8.0 (`/root/.cache/magnetar/pulsar2/8.0`), Python with
`onnx`, `onnxruntime`, `numpy`; G2P deps from `python/pylib` for calibration.

## Layout

```
origin/paradee_int8.onnx     # upstream released weight-only QDQ ONNX (input only)
export/                      # generated: fp32, subA/B1, subC, decoder/head
models/                      # runtime hybrid bundle
work/                        # compile logs, calibration, quant debug
```

Put the upstream `paradee_int8.onnx` in `origin/` first.  It is only the
conversion input and is not part of the hybrid runtime bundle.

## Steps

```bash
python3 model_convert/split_onnx.py        # fold QDQ -> fp32; cut A/B1/C
python3 model_convert/split_hybrid.py      # cut decoder-only / head-only
python3 model_convert/make_head.py 512     # normal head H=512
python3 model_convert/make_head.py 1024    # long head H=1024
```

### decoder int8（默认，动态 S 不变）

A/B1 已经是 weight-only int8；decoder 由 FP32 生成 QLinearConv int8 作为默认，
同时保留 FP32 回退：

```bash
cp models/decoder_only.onnx models/decoder_only_fp32.onnx
python3 model_convert/make_decoder_calib.py --models models --out work/calib/decoder
python3 model_convert/quantize_decoder.py \
    --model models/decoder_only_fp32.onnx \
    --out models/decoder_only.onnx \
    --calib work/calib/decoder
```

`quantize_decoder.py` 会先把 Conv 的 Cast/缺失 bias 物化为 float initializer，再
用 static QOperator 量化 Conv（`QLinearConv`）。ONNX 的 `S` 维度保持动态；
`quantize_dynamic` 的 `ConvInteger` 在 AX650 ORT 1.23.2 上不可用。质量见 README：
int8 decoder 与 FP32 decoder mel **0.9996–0.9998**，默认启用；FP32 回退通过
`--decoder models/decoder_only_fp32.onnx` 选择。

`split_onnx.py` also writes `models/subA.onnx` and `models/subB1.onnx` from the
int8 graph (CPU ORT).  `split_hybrid.py` extracts `work/export/decoder_only.onnx`
and `work/export/head_only.onnx`.  `make_head.py` writes
`models/head_h{H}.axmodel` and `work/calib/head_h{H}/`.

Pulsar2 settings: AX650 / NPU3, U16 activation / S8 weight / U16 output,
SmoothQuant on, `compiler.check=0` (no simulation; verify on board).

## Notes

- The decoder is kept on CPU (dynamic S) so the head can use a fixed H without
  time-global InstanceNorm shifts.
- Head padding uses a tail copy of the last 40 dec frames plus an end copy;
  inference code (`python/paradee_ax/tts.py`, `cpp/src/main.cpp`) selects
  H=512/1024 by `2*S` and must use the same H/M layout.
- C++/Python runtime noise seeds differ; content is the same, waveform is not
  sample-identical.
