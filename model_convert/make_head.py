"""Compile the head-only vocoder (decoder output -> waveform) for AX650.

Split of the C subgraph:
  decoder (CPU exact, dynamic): feat/f0c/nc/asr/voice -> dec[1,128,2S]
  head    (NPU static H):       dec[1,128,H], f0[1,H], noise[1,300H] -> waveform[1,300H]

The head has no time-global InstanceNorm; padding with a tail copy of the last
M dec-frames keeps the valid prefix and the global last-element gates exact
(host fp32 test: mel 0.9995 for S=211 at H=512).

Usage: python scripts/make_head.py 512
"""
import os, sys, json, shutil, subprocess, tarfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
WORK = ROOT / "work"
HEAD_ONNX = WORK / "export" / "head_only.onnx"
DEC_ONNX = WORK / "export" / "decoder_only.onnx"
M_TAIL = 40


def static_head(H: int, out_onnx: Path):
    m = onnx.load(str(HEAD_ONNX))
    ren = {"/decode.3/Mul_output_0": "dec", "/Squeeze_output_0": "f0", "p4_nz": "noise"}
    shapes = {"dec": [1, 128, H], "f0": [1, H], "noise": [1, 300 * H]}
    for i in m.graph.input:
        if i.name in ren:
            i.name = ren[i.name]
        if i.name in shapes:
            for d, v in zip(i.type.tensor_type.shape.dim, shapes[i.name]):
                d.ClearField("dim_param"); d.dim_value = v
    for n in m.graph.node:
        for k, x in enumerate(n.input):
            if x in ren: n.input[k] = ren[x]
        for k, x in enumerate(n.output):
            if x in ren: n.output[k] = ren[x]
    # fp64 -> fp32 (Pulsar2 has no double)
    for n in m.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == 11: a.i = 1
        if n.op_type in ("Constant", "ConstantOfShape"):
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == 11:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32)))
    # reflect Pad -> Conv zero padding (edges are cropped)
    for n in list(m.graph.node):
        if n.op_type != "Pad":
            continue
        cons = [x for x in m.graph.node if n.output[0] in x.input]
        if len(cons) != 1 or cons[0].op_type != "Conv":
            continue
        conv = cons[0]
        k = [a.ints[0] for a in conv.attribute if a.name == "kernel_shape"][0]
        for a in conv.attribute:
            if a.name == "pads": a.ints[:] = [k // 2, k // 2]
        conv.input[0] = n.input[0]
        m.graph.node.remove(n)
    # DCE
    nodes = list(m.graph.node)
    need = {o.name for o in m.graph.output}
    ch = True
    while ch:
        ch = False
        for n in nodes:
            if any(o in need for o in n.output):
                for x in n.input:
                    if x and x not in need:
                        need.add(x); ch = True
    nodes = [n for n in nodes if any(o in need for o in n.output)]
    used = {x for n in nodes for x in n.input}
    inits = [i for i in m.graph.initializer if i.name in used]
    del m.graph.node[:]; m.graph.node.extend(nodes)
    del m.graph.initializer[:]; m.graph.initializer.extend(inits)
    for o in m.graph.output:
        if o.name == "waveform":
            for d, v in zip(o.type.tensor_type.shape.dim, [1, 300 * H]):
                d.ClearField("dim_param"); d.dim_value = v
    m.graph.ClearField("value_info")
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_onnx))
    print("static head", H, "nodes", len(nodes), "->", out_onnx)


def calib(H: int, tts, dec, out_dir: Path, n=16):
    rng = np.random.default_rng(1000 + H)
    texts = ["你好。", "今天很好。", "今天天气很好，我们一起去公园散步吧。",
             "会议定在下周三下午三点，地点是十二楼的会议室。",
             ]
    data = {k: [] for k in ["dec", "f0", "noise"]}
    tries = 0
    while len(data["dec"]) < n and tries < n * 30:
        tries += 1
        text = texts[int(rng.integers(0, len(texts)))]
        speed = float(rng.uniform(0.85, 1.15))
        ps, _ = tts.phonemize(text, "zh")
        ids = [0] + [tts.vocab[c] for c in ps] + [0]
        vr = tts.voices.index(tts.resolve_voice("zh"))
        d, f224, f512 = tts.A.run(None, {"input_ids": np.array([ids], np.int64),
                                        "speed": np.array([speed], np.float32),
                                        "voice": np.array([vr], np.int64)})
        S = int(d.sum())
        if 2 * S > H - 2 * M_TAIL:
            continue
        idx = np.repeat(np.arange(f224.shape[2]), d.reshape(-1))
        b1 = tts.B1.run(None, {"/MatMul_output_0": f224[:, :, idx],
                               "/MatMul_1_output_0": f512[:, :, idx],
                               "voice": np.array([vr], np.int64)})
        dec_out = dec.run(None, {"/Concat_5_output_0": b1[0],
                                 "/F0_conv/Conv_output_0": b1[1],
                                 "/N_conv/Conv_output_0": b1[2],
                                 "/asr_res/asr_res.0/Conv_output_0": b1[3],
                                 "voice": np.array([vr], np.int64)})[0]
        from paradee_ax.paradee_zh import excitation_noise
        noise = excitation_noise(ps, vr, speed, len(ids)).reshape(-1)[:S * 600]

        def pad3(x):
            first = x[:, :, -M_TAIL:]; end = x[:, :, -M_TAIL:]
            mid = np.repeat(x[:, :, -1:], max(H - 2 * S - 2 * M_TAIL, 0), axis=2)
            return np.concatenate([x, first, mid, end], axis=2)[:, :, :H]
        def pad2(x):
            first = x[:, -M_TAIL:]; end = x[:, -M_TAIL:]
            mid = np.repeat(x[:, -1:], max(H - 2 * S - 2 * M_TAIL, 0), axis=1)
            return np.concatenate([x, first, mid, end], axis=1)[:, :H]
        tail = noise[(S - M_TAIL) * 300:S * 300]
        mid = np.zeros(max(H - 2 * S - 2 * M_TAIL, 0) * 300, np.float32)
        npad = np.concatenate([noise, tail, mid, tail])[:300 * H].reshape(1, -1)
        data["dec"].append(pad3(dec_out))
        data["f0"].append(pad2(b1[4].reshape(1, -1)))
        data["noise"].append(npad)
    for k, arrs in data.items():
        d = out_dir / k
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True)
        for i, a in enumerate(arrs):
            np.save(d / f"{i:04d}.npy", a)
        with tarfile.open(out_dir / f"{k}.tar.gz", "w:gz") as t:
            for f in sorted(os.listdir(d)):
                t.add(d / f, arcname=f)
    return len(data["dec"])


def main():
    H = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    MODELS.mkdir(exist_ok=True); WORK.mkdir(exist_ok=True)
    out_ax = MODELS / f"head_h{H}.axmodel"
    if out_ax.exists():
        print("skip", out_ax); return
    onnx_path = WORK / "export" / f"head_h{H}.onnx"
    static_head(H, onnx_path)
    sys.path.insert(0, str(ROOT / "python" / "pylib"))
    sys.path.insert(0, str(ROOT / "python"))
    from paradee_ax import ParadeeAX
    tts = ParadeeAX(str(MODELS), threads=4)
    dec = ort.InferenceSession(str(DEC_ONNX), providers=["CPUExecutionProvider"])
    cdir = WORK / "calib" / f"head_h{H}"
    n = calib(H, tts, dec, cdir)
    print("calib", n)
    cfg = {
        "input": str(onnx_path), "output_dir": str(WORK / f"compile_head_h{H}"),
        "output_name": f"head_h{H}.axmodel", "work_dir": str(WORK / f"work_head_h{H}"),
        "model_type": "ONNX", "target_hardware": "AX650", "npu_mode": "NPU3",
        "input_shapes": f"dec:1x128x{H};f0:1x{H};noise:1x{300*H}",
        "onnx_opt": {"disable_onnx_optimization": False, "enable_onnxsim": True, "model_check": True},
        "quant": {
            "input_configs": [{"tensor_name": k, "calibration_dataset": str(cdir / f"{k}.tar.gz"),
                               "calibration_format": "Numpy", "calibration_size": n}
                              for k in ["dec", "f0", "noise"]],
            "calibration_method": "MinMax", "highest_mix_precision": False,
            "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
                               "data_type": "U16", "weight_data_type": "S8", "output_data_type": "U16"}],
            "enable_smooth_quant": True,
        },
        "input_processors": [{"tensor_name": k, "tensor_layout": "NCHW",
                              "src_dtype": "FP32", "src_layout": "NCHW"} for k in ["dec", "f0", "noise"]],
        "compiler": {"check": 0},
    }
    cfg_path = WORK / f"cfg_head_h{H}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log = WORK / f"build_head_h{H}.log"
    print("compiling", H, "->", log)
    with open(log, "w") as f:
        p = subprocess.run(["/root/.cache/magnetar/pulsar2/8.0/bin/pulsar2", "build", "--config", str(cfg_path)],
                           stdout=f, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print("FAIL\n" + "\n".join(log.read_text(errors="ignore").splitlines()[-30:]))
        sys.exit(1)
    shutil.copy2(WORK / f"compile_head_h{H}" / f"head_h{H}.axmodel", out_ax)
    print("OK", out_ax, f"{out_ax.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
