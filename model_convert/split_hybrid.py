#!/usr/bin/env python3
"""Extract decoder-only / head-only subgraphs from export/subC.onnx.

  decoder: feat/f0c/nc/asr/voice -> dec[1,128,2S]
  head   : dec,f0,noise          -> waveform[1,300*B]

Run after split_onnx.py (which creates export/subC.onnx).
"""
import os
import onnx
from onnx.utils import extract_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "export", "subC.onnx")
WORK = os.path.join(ROOT, "work", "export")


def main():
    os.makedirs(WORK, exist_ok=True)
    m = onnx.load(SRC)
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
    inf = os.path.join(WORK, "subC_inf.onnx")
    onnx.save(m, inf)
    extract_model(inf, os.path.join(WORK, "decoder_only.onnx"),
                  ["/Concat_5_output_0", "/F0_conv/Conv_output_0", "/N_conv/Conv_output_0",
                   "/asr_res/asr_res.0/Conv_output_0", "voice"],
                  ["/decode.3/Mul_output_0"])
    extract_model(inf, os.path.join(WORK, "head_only.onnx"),
                  ["/decode.3/Mul_output_0", "/Squeeze_output_0", "p4_nz"],
                  ["waveform"])
    print("wrote", WORK + "/decoder_only.onnx", "and head_only.onnx")


if __name__ == "__main__":
    main()
