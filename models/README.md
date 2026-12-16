# models

Download the prebuilt AX650 hybrid models from HuggingFace:

https://huggingface.co/HY-2012/paradee-zh.AXERA

Required for the hybrid C++/Python SDK:

- `subA.onnx`, `subB1.onnx`
- `decoder_only.onnx` (default int8 QLinearConv)
- `decoder_only_fp32.onnx` (optional FP32 fallback)
- `head_h512.axmodel`, `head_h1024.axmodel`
- `config.json`

Put them in this directory; then `run_ax650.sh` works.

Optional NPU1 head models on HuggingFace:

- `npu1/head_h512.axmodel`
- `npu1/head_h1024.axmodel`
