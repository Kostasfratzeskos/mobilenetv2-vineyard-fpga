"""Prepare the edge-device runs (DD-036) on the PC: the ONNX files, their
checks, and the bundle the Raspberry Pi 4 runs from.

Run from software/, once the deployed checkpoint's two test reports exist:

    python edge/prepare_edge.py

Nothing starts unless the checkpoint, software/export/, both test reports and
the golden sets name one checkpoint (DD-036's one model). Then:

 1. ONNX FP32: torch.onnx.export at opset 13 - the highest TensorRT 8.2 reads,
    and 8.2 is the last TensorRT for the Jetson Nano (JetPack 4.6) - batch 1,
    with the TorchScript exporter (dynamo=False): the new exporter targets
    opset 18 and would need ONNX's version converter to get down to 13.
 2. Every test image of both splits, checked before any device sees the model:
      - edge_common.preprocess against torchvision's transform: equal tensors;
      - ONNX Runtime FP32 against PyTorch float: argmax and max |logit diff|;
      - the integer pipeline (export.IntExecutor): its int16 logits are what
        the C model must reproduce on the device;
      - PyTorch's and the integer pipeline's predictions, through
        edge_common.metrics, must give back the committed test reports'
        "float" and "int8" sections exactly.
    The golden sets' int8 inputs and logits are checked the same way.
 3. ONNX Runtime int8: quantize_static with QDQ nodes, int8 weights per
    channel, int8 activations per tensor and MinMax calibration on
    --calib-images TRAINING images drawn with --seed. The settings are fixed
    here, before any int8 number exists; a pre-flight on val/ (never test/)
    shows that the model runs.
 4. The bundle: build/edge/vine_edge/ and vine_edge.tar.gz - both ONNX files,
    the test images, manifest.json (every reference answer and hash), the
    scripts, the C model with software/export/ and the golden sets, and the
    pinned wheels for an offline install. Text files are staged with LF
    endings: this checkout has CRLF, and make on Linux rejects them.

The record of steps 1-3 is written to runs/<checkpoint>_onnx_check.json.
Commit software/edge/ first, so that record names a clean commit.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import warnings

import numpy as np

EDGE = os.path.dirname(os.path.abspath(__file__))
SOFTWARE = os.path.dirname(EDGE)
REPO = os.path.dirname(SOFTWARE)
sys.path.insert(0, SOFTWARE)
sys.path.insert(0, os.path.join(SOFTWARE, "train"))
sys.path.insert(0, EDGE)

import torch  # noqa: E402
from torchvision.datasets import ImageFolder  # noqa: E402

import edge_common as ec  # noqa: E402
import evaluate  # noqa: E402  (software/train; reused for load_groups and metrics)
from dataset import IMAGENET_MEAN, IMAGENET_STD, _eval_tf, make_eval_loader  # noqa: E402
from export import (IntExecutor, build_int_plan, calibrate_logit_scale,  # noqa: E402
                    quantize_input as export_quantize_input)
from model.mobilenetv2 import load_checkpoint  # noqa: E402
from quantize import fuse_conv_bn  # noqa: E402

BATCH = 32          # evaluate.py's batch: PyTorch's float logits are computed the same way
GOLDEN_SETS = ("gvlid_healthy_0002", "gvlid_blackrot_0065", "gvlid_esca_0007", "gvlid_blight_0003")
# cmodel/test/test_harness.c reads ../golden/image_1 for its loader round trip: shipped so that
# `make test` runs on the device, but it is no model's golden set (it names no checkpoint)
UNIT_TEST_SETS = ("image_1",)
EDGE_SCRIPTS = ("edge_common.py", "bench_ort.py", "bench_cmodel.py")
WHEEL_PYTHONS = ("311", "313")      # Raspberry Pi OS bookworm and trixie


def fail(msg):
    raise SystemExit(f"\nSTOP: {msg}")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def rel(path):
    """A repository-relative path with forward slashes, for the records."""
    return os.path.relpath(os.path.abspath(path), REPO).replace(os.sep, "/")


def git_commit():
    """HEAD, -dirty when anything under software/ differs from it, untracked
    files included: these scripts are new, and a record must name the code
    that produced it."""
    try:
        def git(*a):
            return subprocess.run(["git", *a], check=True, capture_output=True,
                                  text=True, cwd=SOFTWARE).stdout.strip()
        dirty = git("status", "--porcelain", "--", ".")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def onnx_ops(path):
    import onnx
    ops = {}
    for n in onnx.load(path).graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return dict(sorted(ops.items()))


def add_metadata(path, meta):
    import onnx
    m = onnx.load(path)
    del m.metadata_props[:]
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, path)


def read_hex_i8(path, shape):
    vals = np.array([int(t, 16) for t in open(path).read().split()], dtype=np.int64)
    return np.where(vals >= 128, vals - 256, vals).astype(np.int8).reshape(shape)


def expected_preds(errors, names, labels, classes):
    """Every image's prediction in a committed report: its label, unless the
    report lists it among the errors."""
    wrong = {e["file"]: classes.index(e["pred"]) for e in errors}
    return [wrong.get(n, y) for n, y in zip(names, labels)]


def export_fp32(model, path, img_size, meta):
    import onnx
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(model, (torch.zeros(1, 3, img_size, img_size),), path,
                          dynamo=False, opset_version=13, do_constant_folding=True,
                          input_names=["input"], output_names=["logits"])
    if any("legacy" in str(w.message).lower() for w in caught):
        print("  (torch notes that the TorchScript exporter is deprecated; it is the "
              "one that writes opset 13)")
    add_metadata(path, meta)
    m = onnx.load(path)
    return {"opset": [o.version for o in m.opset_import if o.domain in ("", "ai.onnx")][0],
            "ir_version": m.ir_version}


def check_split(split, root, report, classes, img_size, mean, std, model, sess32,
                executor, s_in):
    """Every test image of one split through the four paths; stops on any
    disagreement that must not exist. Returns (manifest rows, summary)."""
    ds = ImageFolder(os.path.join(root, "test"))
    if list(ds.classes) != classes:
        fail(f"{root}/test classes {ds.classes} differ from the checkpoint's {classes}")
    samples = ds.samples
    names = [f"{classes[y]}/{os.path.basename(p)}" for p, y in samples]
    labels = [y for _, y in samples]
    groups = evaluate.load_groups(root, samples, classes)
    if ec.file_list_sha256(names) != report["file_list_sha256"]:
        fail(f"{split}: the files under {root}/test are not the ones the committed report scored")

    tf = _eval_tf(img_size)
    rows, torch_pred, int_pred, ort_pred = [], [], [], []
    pre_bad, q_bad, max_diff = [], [], 0.0
    t0 = time.time()
    for start in range(0, len(samples), BATCH):
        chunk = samples[start:start + BATCH]
        imgs = [ec.load_image(p) for p, _ in chunk]
        x_tv = torch.stack([tf(im) for im in imgs])
        with torch.no_grad():
            lt_batch = model(x_tv).numpy()
        for j, (im, (path, y)) in enumerate(zip(imgs, chunk)):
            i = start + j
            x_np = ec.preprocess(im, img_size, mean, std)
            xt = x_tv[j:j + 1]
            if not np.array_equal(xt.numpy(), x_np):
                pre_bad.append(names[i])
            lt = lt_batch[j]
            lo = sess32.run(None, {"input": x_np})[0][0]
            max_diff = max(max_diff, float(np.abs(lt - lo).max()))
            q = export_quantize_input(xt, s_in)
            if not np.array_equal(q, ec.quantize_input(x_np, s_in)):
                q_bad.append(names[i])
            li, _, pi = executor.run(q)
            torch_pred.append(int(lt.argmax()))
            ort_pred.append(int(lo.argmax()))
            int_pred.append(int(pi))
            rows.append({
                "split": split, "name": names[i], "path": f"images/{split}/{names[i]}",
                "label": y, "group": groups[i],
                "file_sha256": ec.sha256_file(path),
                "tensor_sha256": ec.sha256_bytes(x_np.tobytes()),
                "q8_sha256": ec.sha256_bytes(ec.nhwc_bytes(q)),
                "torch_logits": [round(float(v), 6) for v in lt],
                "torch_pred": int(lt.argmax()),
                "int_logits": [int(v) for v in li],
                "int_pred": int(pi),
                "src": path,
            })
        print(f"\r  {split}: {len(rows)}/{len(samples)} images ({time.time() - t0:.0f}s)",
              end="", flush=True)
    print()

    if pre_bad:
        fail(f"{split}: edge_common.preprocess differs from torchvision on {len(pre_bad)} "
             f"images, e.g. {pre_bad[:3]}")
    if q_bad:
        fail(f"{split}: edge_common.quantize_input differs from export.quantize_input on "
             f"{len(q_bad)} images, e.g. {q_bad[:3]}")
    if torch_pred != expected_preds(report["float"]["errors"], names, labels, classes):
        fail(f"{split}: PyTorch's float predictions are not the committed report's")
    if int_pred != expected_preds(report["int8"]["errors"], names, labels, classes):
        fail(f"{split}: the integer pipeline's predictions are not the committed report's")
    m_float = ec.metrics(labels, torch_pred, classes, names, groups)
    m_int = ec.metrics(labels, int_pred, classes, names, groups)
    if m_float != evaluate.metrics(labels, torch_pred, classes, names, groups):
        fail("edge_common.metrics and evaluate.metrics disagree")
    if m_float != report["float"] or m_int != report["int8"]:
        fail(f"{split}: the metrics do not give back the committed report's sections")

    ort_vs_torch = ec.agreement(ort_pred, torch_pred, names)
    summary = {
        "data": os.path.basename(os.path.normpath(root)), "split": "test",
        "images": len(rows), "groups": len(set(groups)),
        "file_list_sha256": report["file_list_sha256"],
        "preprocess_equal_to_torchvision": len(rows) - len(pre_bad),
        "quantize_input_equal": len(rows) - len(q_bad),
        "torch_float_reproduces_report": True,
        "int_pipeline_reproduces_report": True,
        "metrics_reproduce_report": True,
        "ort_fp32_vs_torch_float": ort_vs_torch,
        "ort_fp32_max_abs_logit_diff": max_diff,
        "torch_float_accuracy": m_float["accuracy"],
        "int8_accuracy": m_int["accuracy"],
    }
    print(f"  {split}: tensors equal {summary['preprocess_equal_to_torchvision']}/{len(rows)}, "
          f"ORT FP32 argmax = PyTorch {ort_vs_torch['agree']}/{len(rows)}, "
          f"max |logit diff| {max_diff:.2e}, both reports reproduced")
    return rows, summary


def quantize_int8(fp32, out_path, train_root, n_images, seed, classes, img_size, mean, std):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    train = ImageFolder(train_root).samples
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(train), size=n_images, replace=False).tolist())
    paths = [train[i][0] for i in pick]
    names = [f"{classes[train[i][1]]}/{os.path.basename(train[i][0])}" for i in pick]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter(paths)

        def get_next(self):
            p = next(self._it, None)
            return None if p is None else {
                "input": ec.preprocess(ec.load_image(p), img_size, mean, std)}

    prep = out_path.replace(".onnx", "_prep.onnx")
    quant_pre_process(fp32, prep)
    quantize_static(prep, out_path, Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, reduce_range=False,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    os.remove(prep)
    settings = {"tool": "onnxruntime.quantization.quantize_static, after quant_pre_process",
                "quant_format": "QDQ", "per_channel": True, "reduce_range": False,
                "activation_type": "QInt8", "weight_type": "QInt8",
                "calibrate_method": "MinMax",
                "note": "onnxruntime's documented defaults, except per_channel=True: the "
                        "project's own scheme (DD-005) is per-channel too"}
    calibration = {"root": rel(train_root), "split": "train", "images": len(paths),
                   "seed": seed, "file_list_sha256": ec.file_list_sha256(names)}
    return settings, calibration


def preflight_val(val_root, sess32, sess8, classes, img_size, mean, std):
    """Both ONNX files on val/ - selection data, never test/ - to show the int8
    model runs and where it lands before the device scores the test splits."""
    val = ImageFolder(val_root).samples
    y, p32, p8 = [], [], []
    for path, lab in val:
        x = ec.preprocess(ec.load_image(path), img_size, mean, std)
        y.append(lab)
        p32.append(int(sess32.run(None, {"input": x})[0][0].argmax()))
        p8.append(int(sess8.run(None, {"input": x})[0][0].argmax()))
    y, p32, p8 = np.array(y), np.array(p32), np.array(p8)
    return {"root": rel(val_root), "split": "val", "images": len(y), "machine": "this PC (x86-64)",
            "ort_fp32_accuracy": float((p32 == y).mean()),
            "ort_int8_accuracy": float((p8 == y).mean()),
            "int8_vs_fp32_agree": int((p8 == p32).sum()),
            "note": "a pre-flight on selection data; the device's test-split runs are the result"}


def fetch_wheels(cache, versions):
    """Wheels for an offline install on a 64-bit Raspberry Pi OS (aarch64),
    pinned to this PC's versions. Returns {python tag: folder} for the ones
    that downloaded; a PC without internet just skips them."""
    pins = [f"onnxruntime=={versions['onnxruntime']}", f"numpy=={versions['numpy']}",
            f"pillow=={versions['pillow']}"]
    got = {}
    for py in WHEEL_PYTHONS:
        d = os.path.join(cache, f"cp{py}")
        want = [p.split("==")[0] for p in pins]
        have = os.listdir(d) if os.path.isdir(d) else []
        if not all(any(f.lower().startswith(f"{w}-{p.split('==')[1]}-") for f in have)
                   for w, p in zip(want, pins)):
            cmd = [sys.executable, "-m", "pip", "download", *pins, "-d", d,
                   "--only-binary=:all:", "--implementation", "cp", "--python-version", py,
                   "--platform", "manylinux_2_28_aarch64", "--platform", "manylinux_2_27_aarch64",
                   "--platform", "manylinux_2_17_aarch64", "--platform", "manylinux2014_aarch64"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  wheels for cp{py}: download failed, skipped (the Pi will need internet)")
                continue
        got[py] = d
    return got, pins


def stage_bundle(bdir, rows, models, golden_dir, golden_sets, export_dir, wheels, pins):
    """Copy everything the device needs; return {bundle path: sha256}."""
    if os.path.exists(bdir):
        if not os.path.exists(os.path.join(bdir, ec.MANIFEST)):
            fail(f"{bdir} exists and is not a bundle this script made; not deleting it")
        shutil.rmtree(bdir)
    files = {}

    def put(src, dst_rel, text=False, record=True):
        dst = os.path.join(bdir, *dst_rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if text:
            with open(src, "rb") as fh:
                data = fh.read().replace(b"\r\n", b"\n")
            with open(dst, "wb") as fh:
                fh.write(data)
        else:
            shutil.copyfile(src, dst)
        if record:
            files[dst_rel] = ec.sha256_file(dst)

    for dst_rel, src in models.items():
        put(src, dst_rel)
    for r in rows:
        put(r["src"], r["path"])
    for f in EDGE_SCRIPTS:
        put(os.path.join(EDGE, f), f"edge/{f}", text=True)
    cm = os.path.join(SOFTWARE, "cmodel")
    put(os.path.join(cm, "Makefile"), "cmodel/Makefile", text=True)
    for sub, exts in (("src", (".c", ".h")), ("test", (".c",)), ("bench", (".c",))):
        for f in sorted(os.listdir(os.path.join(cm, sub))):
            if f.endswith(exts):
                put(os.path.join(cm, sub, f), f"cmodel/{sub}/{f}", text=True)
    for f in sorted(os.listdir(export_dir)):
        if f == "manifest.json" or f.endswith(".hex"):
            put(os.path.join(export_dir, f), f"export/{f}", text=True)
    for gs in (*golden_sets, *UNIT_TEST_SETS):
        for f in sorted(os.listdir(os.path.join(golden_dir, gs))):
            put(os.path.join(golden_dir, gs, f), f"golden/{gs}/{f}",
                text=f.endswith((".hex", ".json")))
    for py, d in wheels.items():
        for f in sorted(os.listdir(d)):
            put(os.path.join(d, f), f"wheels/cp{py}/{f}", record=False)
    with open(os.path.join(bdir, "requirements-pi.txt"), "w", newline="\n") as fh:
        fh.write("# pinned to the versions on the PC that built this bundle "
                 "(software/edge/prepare_edge.py)\n" + "\n".join(pins) + "\n")
    os.makedirs(os.path.join(bdir, "reports"), exist_ok=True)
    return files


README = """vine_edge - the edge-device bundle (DD-036), made by software/edge/prepare_edge.py
checkpoint {sha12}, commit {commit}, {generated}

The full steps are in the lab guide. On the Pi, from this folder:

  python3 -m venv ~/venv-vine && . ~/venv-vine/bin/activate
  pip install -r requirements-pi.txt
     (no internet: pip install --no-index --find-links wheels/cp3XX -r requirements-pi.txt,
      with cp311 on Raspberry Pi OS bookworm and cp313 on trixie)
  python edge/bench_ort.py --model fp32
  python edge/bench_ort.py --model int8
  make -C cmodel all test bench && python edge/bench_cmodel.py

Every run writes one JSON report to reports/. Copy them to software/runs/ on the PC.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", default=os.path.join(SOFTWARE, "runs", "mobilenetv2_grape_pv_gvlid.pth"))
    p.add_argument("--scales", default=os.path.join(SOFTWARE, "runs", "quant_scales_grape_pv_gvlid.json"))
    p.add_argument("--data", default=os.path.join(REPO, "data", "grape_pv_gvlid"),
                   help="train/ calibrates the int8 model, val/ is the pre-flight, test/ is GVLiD's")
    p.add_argument("--pvtest", default=os.path.join(REPO, "data", "grape_pv_gvlid_pvtest"),
                   help="its test/ is PlantVillage's")
    p.add_argument("--report-gvlid", default=os.path.join(SOFTWARE, "runs", "mobilenetv2_grape_pv_gvlid_test.json"))
    p.add_argument("--report-pv", default=os.path.join(SOFTWARE, "runs", "mobilenetv2_grape_pv_gvlid_pvtest.json"))
    p.add_argument("--export", default=os.path.join(SOFTWARE, "export"))
    p.add_argument("--golden", default=os.path.join(SOFTWARE, "golden"))
    p.add_argument("--golden-sets", nargs="+", default=list(GOLDEN_SETS),
                   help="the first is the default set; its photograph is the latency image")
    p.add_argument("--calib-images", type=int, default=320,
                   help="training images for ONNX Runtime's calibration (quantize.py's 10 x 32)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=os.path.join(REPO, "build", "edge"))
    p.add_argument("--bundle-name", default="vine_edge")
    p.add_argument("--check-report", help="default: runs/<checkpoint>_onnx_check.json")
    p.add_argument("--no-wheels", action="store_true", help="skip the offline wheels")
    p.add_argument("--no-tar", action="store_true", help="stage the folder only")
    args = p.parse_args()

    import onnx
    import onnxruntime as ort
    import PIL
    import torchvision

    t_all = time.time()
    stem = os.path.splitext(os.path.basename(args.ckpt))[0]
    check_path = args.check_report or os.path.join(SOFTWARE, "runs", f"{stem}_onnx_check.json")
    commit = git_commit()
    print(f"commit {commit}")
    if commit.endswith("-dirty"):
        print("  (software/ differs from HEAD: commit software/edge/ first if this is the "
              "run whose record you keep)")

    # ---- 0. one model ------------------------------------------------------
    ckpt_sha = ec.sha256_file(args.ckpt)
    exp_man = load_json(os.path.join(args.export, "manifest.json"))
    reports = {"gvlid_test": load_json(args.report_gvlid), "pv_test": load_json(args.report_pv)}
    named = {rel(args.ckpt): ckpt_sha, "software/export/manifest.json": exp_man["ckpt_sha256"]}
    for path, r in ((args.report_gvlid, reports["gvlid_test"]), (args.report_pv, reports["pv_test"])):
        named[rel(path)] = r["ckpt_sha256"]
    for gs in args.golden_sets:
        named[f"golden/{gs}"] = load_json(os.path.join(args.golden, gs, "golden_manifest.json"))["ckpt_sha256"]
    if len(set(named.values())) != 1:
        fail("the artifacts name different checkpoints (DD-036):\n" +
             "\n".join(f"  {v[:12]}  {k}" for k, v in named.items()))
    print(f"one model: {ckpt_sha[:12]} in {len(named)} artifacts")

    model, ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    model.eval()
    classes = list(ckpt["classes"])
    img_size = int(ckpt.get("img_size", 224))
    mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
    for what, have in (("checkpoint norm_mean", ckpt.get("norm_mean", mean)),
                       ("export norm_mean", exp_man["norm_mean"])):
        if list(have) != mean:
            fail(f"{what} {have} is not dataset.IMAGENET_MEAN {mean}")
    for what, have in (("checkpoint norm_std", ckpt.get("norm_std", std)),
                       ("export norm_std", exp_man["norm_std"])):
        if list(have) != std:
            fail(f"{what} {have} is not dataset.IMAGENET_STD {std}")
    if exp_man["classes"] != classes or exp_man["img_size"] != img_size:
        fail("software/export/ has other classes or another input size than the checkpoint")

    # ---- 1. ONNX FP32 --------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    fp32 = os.path.join(args.out, f"{stem}_fp32.onnx")
    int8 = os.path.join(args.out, f"{stem}_int8.onnx")
    meta = {"ckpt_sha256": ckpt_sha, "classes": json.dumps(classes), "img_size": str(img_size),
            "norm_mean": json.dumps(mean), "norm_std": json.dumps(std),
            "input": f"float32 (1,3,{img_size},{img_size}): software/train/dataset.py _eval_tf",
            "output": "float32 (1,4) logits, in the order of classes",
            "made_by": "software/edge/prepare_edge.py"}
    print(f"\n1. ONNX FP32 -> {rel(fp32)}")
    fp32_info = export_fp32(model, fp32, img_size, meta)
    print(f"  opset {fp32_info['opset']}, {os.path.getsize(fp32):,} bytes, ops {onnx_ops(fp32)}")

    # ---- 2. every test image, four ways --------------------------------------
    print("\n2. every test image: torchvision vs edge_common, PyTorch vs ONNX Runtime, "
          "the integer pipeline vs the committed reports")
    fused = fuse_conv_bn(model).eval()
    scales = load_json(args.scales)
    act = {n: float(d["act_scale"]) for n, d in scales["layers"].items()}
    cal_loader, _ = make_eval_loader(args.data, 32, img_size, num_workers=0, split="val")
    _, s_logit = calibrate_logit_scale(fused, cal_loader, "cpu")
    if s_logit != exp_man["s_logit"] or any(r["s_logit"] != s_logit for r in reports.values()):
        fail(f"S_logit {s_logit!r} is not the export's {exp_man['s_logit']!r} and the reports'")
    s_in = act["features.0.0"]
    if s_in != exp_man["input_scale"]:
        fail(f"input scale {s_in!r} is not the export's {exp_man['input_scale']!r}")
    executor = IntExecutor(build_int_plan(fused, act, s_logit, args.scales))
    sess32 = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])

    rows, split_info = [], {}
    for split, root in (("gvlid_test", args.data), ("pv_test", args.pvtest)):
        r, info = check_split(split, root, reports[split], classes, img_size, mean, std,
                              model, sess32, executor, s_in)
        info["report"] = rel(args.report_gvlid if split == "gvlid_test" else args.report_pv)
        rows += r
        split_info[split] = info

    by_file = {os.path.basename(r["name"]): r for r in rows if r["split"] == "gvlid_test"}
    golden = []
    for gs in args.golden_sets:
        gdir = os.path.join(args.golden, gs)
        gm = load_json(os.path.join(gdir, "golden_manifest.json"))
        row = by_file.get(re.split(r"[\\/]", gm["image"])[-1])
        if row is None:
            fail(f"golden set {gs}'s photograph {gm['image']} is not in GVLiD's test split")
        q = read_hex_i8(os.path.join(gdir, "000_input.hex"), (1, 3, img_size, img_size))
        input_eq = ec.sha256_bytes(ec.nhwc_bytes(q)) == row["q8_sha256"]
        logits_eq = list(gm["logits_int16"]) == row["int_logits"]
        if not (input_eq and logits_eq):
            fail(f"golden set {gs}: int8 input equal {input_eq}, logits equal {logits_eq}")
        golden.append({"name": gs, "image": row["name"], "logits": row["int_logits"],
                       "layers": len(gm["files"]), "input_equal": True, "logits_equal": True})
    print(f"  golden sets: {len(golden)} - int8 input and logits equal for every one")

    # ---- 3. ONNX Runtime int8 ------------------------------------------------
    print(f"\n3. ONNX Runtime int8 -> {rel(int8)}  (calibration: {args.calib_images} "
          f"training images, seed {args.seed})")
    settings, calibration = quantize_int8(fp32, int8, os.path.join(args.data, "train"),
                                          args.calib_images, args.seed, classes, img_size,
                                          mean, std)
    add_metadata(int8, {**meta, "quantization": json.dumps(settings),
                        "calibration": json.dumps(calibration)})
    sess8 = ort.InferenceSession(int8, providers=["CPUExecutionProvider"])
    print(f"  {os.path.getsize(int8):,} bytes; pre-flight on val/ ...")
    preflight = preflight_val(os.path.join(args.data, "val"), sess32, sess8, classes,
                              img_size, mean, std)
    print(f"  val ({preflight['images']}): ORT FP32 {100 * preflight['ort_fp32_accuracy']:.2f}%, "
          f"ORT int8 {100 * preflight['ort_int8_accuracy']:.2f}%, int8 = FP32 on "
          f"{preflight['int8_vs_fp32_agree']}")

    vers = {"python": sys.version.split()[0], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "onnx": onnx.__version__,
            "onnxruntime": ort.__version__, "numpy": np.__version__, "pillow": PIL.__version__}

    # ---- 4. the bundle ---------------------------------------------------------
    bdir = os.path.join(args.out, args.bundle_name)
    print(f"\n4. bundle -> {rel(bdir)}")
    wheels, pins = ({}, [f"onnxruntime=={vers['onnxruntime']}", f"numpy=={vers['numpy']}",
                         f"pillow=={vers['pillow']}"])
    if not args.no_wheels:
        wheels, pins = fetch_wheels(os.path.join(args.out, "wheels"), vers)
    models = {f"models/{os.path.basename(fp32)}": fp32, f"models/{os.path.basename(int8)}": int8}
    files = stage_bundle(bdir, rows, models, args.golden, args.golden_sets, args.export,
                         wheels, pins)
    generated = ec.now_iso()
    lat = golden[0]
    manifest = {
        "kind": "edge_bundle", "generated": generated, "commit": commit,
        "ckpt": rel(args.ckpt), "ckpt_sha256": ckpt_sha,
        "classes": classes, "img_size": img_size, "norm_mean": mean, "norm_std": std,
        "input_scale": s_in, "s_logit": s_logit,
        "preprocess": "dataset._eval_tf: Resize(256) bilinear, CenterCrop(224), x/255, "
                      "(x - mean)/std; edge_common.preprocess, equal tensors on every test image",
        "onnx": {"fp32": {"file": f"models/{os.path.basename(fp32)}", "sha256": ec.sha256_file(fp32)},
                 "int8": {"file": f"models/{os.path.basename(int8)}", "sha256": ec.sha256_file(int8),
                          "settings": settings, "calibration": calibration}},
        "onnx_check": rel(check_path),
        "splits": {k: {kk: v[kk] for kk in ("data", "split", "images", "groups",
                                             "file_list_sha256", "report")}
                   for k, v in split_info.items()},
        "latency_image": {"split": "gvlid_test", "name": lat["image"], "golden_set": lat["name"]},
        "golden_sets": golden,
        "images": [{k: v for k, v in r.items() if k != "src"} for r in rows],
        "files": files,
    }
    ec.write_json(os.path.join(bdir, ec.MANIFEST), manifest)
    with open(os.path.join(bdir, "README.txt"), "w", newline="\n") as fh:
        fh.write(README.format(sha12=ckpt_sha[:12], commit=commit, generated=generated))
    print(f"  {len(files)} files with hashes, wheels for "
          f"{', '.join('cp' + k for k in wheels) or 'none'}")

    tar_info = None
    if not args.no_tar:
        tar_path = os.path.join(args.out, f"{args.bundle_name}.tar.gz")
        with tarfile.open(tar_path, "w:gz") as tf_:
            tf_.add(bdir, arcname=args.bundle_name)
        tar_info = {"file": rel(tar_path), "bytes": os.path.getsize(tar_path),
                    "sha256": ec.sha256_file(tar_path)}
        print(f"  {rel(tar_path)}: {tar_info['bytes'] / 1e6:.1f} MB, sha256 {tar_info['sha256'][:16]}...")

    check = {
        "kind": "onnx_check", "generated": generated, "commit": commit,
        "ckpt": rel(args.ckpt), "ckpt_sha256": ckpt_sha, "versions": vers,
        "onnx_fp32": {"file": rel(fp32), "sha256": manifest["onnx"]["fp32"]["sha256"],
                      "bytes": os.path.getsize(fp32), **fp32_info,
                      "exporter": "torch.onnx.export(dynamo=False, opset_version=13, "
                                  "do_constant_folding=True), batch 1",
                      "ops": onnx_ops(fp32)},
        "splits": split_info,
        "golden_sets": golden,
        "onnx_int8": {"file": rel(int8), "sha256": manifest["onnx"]["int8"]["sha256"],
                      "bytes": os.path.getsize(int8), "settings": settings,
                      "calibration": calibration, "ops": onnx_ops(int8)},
        "preflight_val": preflight,
        "bundle": {"dir": rel(bdir), "files": len(files), "manifest_sha256":
                   ec.sha256_file(os.path.join(bdir, ec.MANIFEST)), "tar": tar_info},
    }
    ec.write_json(check_path, check)
    print(f"\nwrote {rel(check_path)}   ({time.time() - t_all:.0f}s in all)")


if __name__ == "__main__":
    main()
