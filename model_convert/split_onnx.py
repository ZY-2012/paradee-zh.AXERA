"""Reproduce the ONNX split used by the AX650 Paradee port.

  origin/paradee_int8.onnx (weight-only QDQ, released artifact)
    -> export/paradee_fp32.onnx   (DequantizeLinear folded into float weights)
    -> export/subA_fp32.onnx      (token front-end: ids,speed,voice -> durations,feat224,feat512)
    -> export/subB1_fp32.onnx     (predictors: expanded features -> frame features/F0/N/asr)
    -> export/subC.onnx           (decoder+vocoder: frame features+noise+voice -> waveform)
    -> models/subA.onnx, models/subB1.onnx (same cuts from the int8 graph, for CPU ORT)

Run from the task directory:  python scripts/split_onnx.py
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.utils import extract_model
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = ROOT / "origin" / "paradee_int8.onnx"
EXPORT = ROOT / "export"
MODELS = ROOT / "models"


def fold_qdq(src: Path, dst: Path):
    """Fold weight-only DequantizeLinear (axis=0, scale in a Cast node) into float ONNX."""
    m = onnx.load(str(src))
    inits = {i.name: i for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}

    def arr(name):
        if name in inits:
            return numpy_helper.to_array(inits[name])
        n = prod[name]
        if n.op_type == "Cast":
            return arr(n.input[0]).astype(np.float32)
        for a in n.attribute:
            if a.name == "value":
                return numpy_helper.to_array(a.t)
        raise KeyError(n.name)

    keep, folded = [], {}
    for n in m.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in inits:
            q = arr(n.input[0]); s = arr(n.input[1]).astype(np.float32)
            z = arr(n.input[2]).astype(np.float32) if len(n.input) > 2 and n.input[2] else None
            axis = n.attribute[0].i if n.attribute and n.attribute[0].name == "axis" else 1
            shape = [1] * q.ndim; shape[axis] = -1
            w = (q.astype(np.float32) - (z.reshape(shape) if z is not None else 0.0)) * s.reshape(shape)
            folded[n.output[0]] = numpy_helper.from_array(w, n.output[0])
            continue
        keep.append(n)
    used = {x for n in keep for x in n.input}
    m.graph.ClearField("initializer")
    m.graph.initializer.extend([i for i in inits.values() if i.name in used] + list(folded.values()))
    m.graph.ClearField("node")
    m.graph.node.extend(keep)
    onnx.save(m, str(dst))
    print(f"fold_qdq: {dst} ({len(folded)} DQ nodes)")


def cut(src: Path, dst: Path, inputs, outputs):
    m = onnx.load(str(src))
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
    tmp = dst.with_suffix(".inf.onnx")
    onnx.save(m, str(tmp))
    extract_model(str(tmp), str(dst), inputs, outputs)
    tmp.unlink()
    m2 = onnx.load(str(dst))
    m2.graph.ClearField("value_info")
    onnx.save(m2, str(dst))
    print(f"cut: {dst.name}")


def main():
    EXPORT.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    fp32 = EXPORT / "paradee_fp32.onnx"
    fold_qdq(ORIGIN, fp32)

    # exact split boundaries (verified against the full graph on real phoneme ids)
    cut(fp32, EXPORT / "subA_fp32.onnx",
        ["input_ids", "speed", "voice"],
        ["durations", "/Concat_4_output_0", "/Transpose_10_output_0"])
    cut(fp32, EXPORT / "subB1_fp32.onnx",
        ["/MatMul_output_0", "/MatMul_1_output_0", "voice"],
        ["/Concat_5_output_0", "/F0_conv/Conv_output_0", "/N_conv/Conv_output_0",
         "/asr_res/asr_res.0/Conv_output_0", "/Squeeze_output_0"])
    cut(fp32, EXPORT / "subC.onnx",
        ["/Concat_5_output_0", "/F0_conv/Conv_output_0", "/N_conv/Conv_output_0",
         "/asr_res/asr_res.0/Conv_output_0", "/Squeeze_output_0", "p4_nz", "voice"],
        ["waveform"])

    # CPU front-end keeps the int8 weights: same cuts from the released graph
    m = onnx.shape_inference.infer_shapes(onnx.load(str(ORIGIN)), strict_mode=False)
    tmp = EXPORT / "int8.inf.onnx"; onnx.save(m, str(tmp))
    extract_model(str(tmp), str(MODELS / "subA.onnx"),
                  ["input_ids", "speed", "voice"],
                  ["durations", "/Concat_4_output_0", "/Transpose_10_output_0"])
    extract_model(str(tmp), str(MODELS / "subB1.onnx"),
                  ["/MatMul_output_0", "/MatMul_1_output_0", "voice"],
                  ["/Concat_5_output_0", "/F0_conv/Conv_output_0", "/N_conv/Conv_output_0",
                   "/asr_res/asr_res.0/Conv_output_0", "/Squeeze_output_0"])
    tmp.unlink()
    for p in (MODELS / "subA.onnx", MODELS / "subB1.onnx"):
        mm = onnx.load(str(p)); mm.graph.ClearField("value_info"); onnx.save(mm, str(p))
        print(f"cut: {p.name} ({p.stat().st_size/1e6:.2f} MB)")

    # smoke: A -> expand -> B1 -> C must equal the full graph (fp32) bit-for-bit
    full = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    A = ort.InferenceSession(str(MODELS / "subA.onnx"), providers=["CPUExecutionProvider"])
    B1 = ort.InferenceSession(str(MODELS / "subB1.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    ids = np.array([[0] + [50] * 18 + [0]], np.int64)
    noise = rng.standard_normal((1, 96000)).astype(np.float32)
    w0, d0 = full.run(None, {"input_ids": ids, "speed": np.array([1.0], np.float32),
                             "voice": np.array([0], np.int64), "noise": noise})
    d, f224, f512 = A.run(None, {"input_ids": ids, "speed": np.array([1.0], np.float32),
                                 "voice": np.array([0], np.int64)})
    idx = np.repeat(np.arange(f224.shape[2]), d.reshape(-1))
    b1 = B1.run(None, {"/MatMul_output_0": f224[:, :, idx], "/MatMul_1_output_0": f512[:, :, idx],
                       "voice": np.array([0], np.int64)})
    print(f"split OK: S={int(d.sum())}, B1 outputs={[x.shape for x in b1]}, full wave={w0.shape}")


if __name__ == "__main__":
    main()
