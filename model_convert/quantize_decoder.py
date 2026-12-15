#!/usr/bin/env python3
"""Static int8 QLinearConv decoder, dynamic time input preserved.

The decoder graph has dynamic S.  ONNX Runtime dynamic quantization emits
ConvInteger, which the AX650 ORT 1.23.2 aarch64 build does not implement.
Static QOperator quantization emits QLinearConv and keeps the ONNX input
dimensions dynamic; only Conv weights/activations are quantized.

The graph's Conv biases are Cast nodes (or missing); materialize them as
float initializers first so onnxruntime.quantization can handle the model.

Usage:
  python3 model_convert/quantize_decoder.py \
      --model models/decoder_only_fp32.onnx \
      --out models/decoder_only.onnx \
      --calib work/calib/decoder
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)

ROOT = Path(__file__).resolve().parent.parent

INPUT_NAMES = ["/Concat_5_output_0", "/F0_conv/Conv_output_0", "/N_conv/Conv_output_0",
               "/asr_res/asr_res.0/Conv_output_0", "voice"]
KEYS = ["feat", "f0c", "nc", "asr", "voice"]


class Reader(CalibrationDataReader):
    def __init__(self, files):
        self.items = []
        for f in files:
            z = np.load(f)
            self.items.append({name: z[key] for name, key in zip(INPUT_NAMES, KEYS)})
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        x = self.items[self.i]
        self.i += 1
        return x


def materialize_conv_bias(src: Path, dst: Path) -> int:
    m = onnx.load(str(src))
    inits = {i.name: i for i in m.graph.initializer}
    producers = {o: n for n in m.graph.node for o in n.output}
    new_inits = []
    changed = 0
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        if len(n.input) == 2:  # no bias: add zeros
            w = inits[n.input[1]]
            name = n.name.replace("/", "_") + "_zero_bias"
            new_inits.append(numpy_helper.from_array(np.zeros(w.dims[0], np.float32), name))
            n.input.append(name)
            changed += 1
        elif len(n.input) == 3 and n.input[2] not in inits:
            p = producers.get(n.input[2])
            if p is not None and p.op_type == "Cast" and p.input[0] in inits:
                arr = numpy_helper.to_array(inits[p.input[0]]).astype(np.float32)
                name = n.input[2] + "_mat"
                new_inits.append(numpy_helper.from_array(arr, name))
                n.input[2] = name
                changed += 1
    for i in new_inits:
        m.graph.initializer.append(i)
    onnx.save(m, str(dst))
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "decoder_only_fp32.onnx"))
    ap.add_argument("--out", default=str(ROOT / "models" / "decoder_only.onnx"))
    ap.add_argument("--calib", default=str(ROOT / "work" / "calib" / "decoder"))
    ap.add_argument("--per-channel", action="store_true", default=True)
    args = ap.parse_args()

    calib = sorted(Path(args.calib).glob("*.npz"))
    if not calib:
        raise SystemExit(f"no calibration .npz in {args.calib}")

    tmp = ROOT / "work" / "decoder_biased.onnx"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    changed = materialize_conv_bias(Path(args.model), tmp)
    print(f"materialized {changed} Conv biases -> {tmp}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        str(tmp), str(args.out), Reader(calib),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        reduce_range=False,
        op_types_to_quantize=["Conv"],
    )
    m = onnx.load(str(args.out))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB, "
          f"{len(m.graph.node)} nodes, dynamic input preserved)")


if __name__ == "__main__":
    main()
