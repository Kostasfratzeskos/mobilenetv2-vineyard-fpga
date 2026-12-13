"""Run the ONNX model on this machine and write one report (DD-036).

On the Raspberry Pi 4 this is ONNX Runtime at FP32, or at its own int8: the
"best available stack" rows of the comparison. Run it from the bundle that
software/edge/prepare_edge.py built (the folder that holds manifest.json):

    python edge/bench_ort.py --model fp32
    python edge/bench_ort.py --model int8

Three phases, one report in reports/:
  1. accuracy  every test image of both splits once, in the manifest's order:
               decode, preprocess, run, argmax. Each tensor is checked against
               the hash the PC recorded from torchvision, so a different Pillow
               or numpy cannot pass unnoticed. Metrics as evaluate.py computes
               them, one set per split, never pooled (DD-037), and agreement
               with PyTorch's float answers and the integer pipeline's.
  2. latency   batch 1: --warmup untimed runs, then --repeat timed runs (at
               least 500, DD-036) on one image, the default golden set's
               photograph. "infer" times session.run alone; "e2e" times
               preprocess + run + argmax from the decoded 256 x 256 image in
               memory. The FPGA's figure (vinecam --image) starts later, at a
               finished int8 tensor, so the two are not the same measurement
               (DD-038). Decoding the files is timed per split in phase 1.
  3. power     only with --power-seconds: the wall-plug meter, idle and under a
               steady inference loop; type each reading in when asked.

The conditions (governor, clocks, temperature, throttling, versions) are read
before and after. It refuses to start unless every CPU runs the "performance"
governor (DD-036); --any-governor overrides that for a trial, and the report
says so.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edge_common as ec  # noqa: E402


def show_conditions(c, title):
    gov = sorted(set((c["governor"] or {}).values())) or ["n/a"]
    clk = f"{c['arm_clock_hz'] / 1e6:.0f} MHz" if c["arm_clock_hz"] else "n/a"
    print(f"{title}: {c['board'] or c['host']} | {c['os']} | governor {', '.join(gov)} | "
          f"arm {clk} | {c['temp_c'] if c['temp_c'] is not None else 'n/a'} C | "
          f"throttled {c['throttled'] or 'n/a'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bundle", default=os.path.dirname(HERE),
                   help="the folder that holds manifest.json (default: this script's parent)")
    p.add_argument("--model", required=True, choices=("fp32", "int8"))
    p.add_argument("--threads", type=int, default=4,
                   help="ONNX Runtime intra-op threads (the Pi 4 has four cores)")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--repeat", type=int, default=1000)
    p.add_argument("--power-seconds", type=int, default=0,
                   help="0: no power phase; otherwise the load lasts this long (at least 60)")
    p.add_argument("--limit", type=int, default=0,
                   help="smoke test: the first N images of each split; the report is marked smoke")
    p.add_argument("--any-governor", action="store_true",
                   help="run even if the governor is not 'performance' (a trial, not a result)")
    p.add_argument("--out", help="report path (default "
                                 "reports/<checkpoint>_<platform>_ort_<model>_t<threads>.json)")
    args = p.parse_args()

    import onnxruntime as ort

    smoke = args.limit > 0
    if not smoke and args.repeat < ec.MIN_TIMED_RUNS:
        sys.exit(f"--repeat must be at least {ec.MIN_TIMED_RUNS} (DD-036); --limit makes a smoke test")
    if args.power_seconds and args.power_seconds < 60:
        sys.exit("--power-seconds must be at least 60, so the meter can settle")
    gov_problem = ec.governor_problem()
    if gov_problem and not args.any_governor:
        sys.exit(gov_problem + "\n(or pass --any-governor for a trial run; the report records it)")

    bundle = os.path.abspath(args.bundle)
    man = ec.load_manifest(bundle)
    classes, img_size = man["classes"], man["img_size"]
    mean, std = man["norm_mean"], man["norm_std"]
    entry = man["onnx"][args.model]
    label = ec.platform_label()
    out = args.out or os.path.join(bundle, "reports", f"{ec.ckpt_stem(man)}_{label}_ort_{args.model}"
                                   f"_t{args.threads}{'_smoke' if smoke else ''}.json")

    print("checking the bundle against manifest.json ...")
    bad = ec.verify_files(bundle, man, ("models/", "images/"))
    if bad:
        sys.exit("the bundle differs from its manifest:\n  " + "\n  ".join(bad[:10]))
    before = ec.conditions()
    show_conditions(before, "before")

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(bundle, entry["file"]), sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def infer(x):
        return sess.run([oname], {iname: x})[0][0]

    lat = man["latency_image"]
    lat_row = next(r for r in man["images"] if r["split"] == lat["split"] and r["name"] == lat["name"])
    lat_img = ec.load_image(os.path.join(bundle, lat_row["path"]))
    lat_x = ec.preprocess(lat_img, img_size, mean, std)
    if ec.sha256_bytes(lat_x.tobytes()) != lat_row["tensor_sha256"]:
        sys.exit("the latency image's tensor differs from the one the PC recorded")

    print(f"\nONNX Runtime {ort.__version__}, {args.model}, {args.threads} threads, "
          f"{sess.get_providers()[0]}; warm-up {args.warmup} runs")
    for _ in range(args.warmup):
        infer(lat_x)

    # ---- 1. accuracy ----------------------------------------------------------
    splits = {}
    for split in ec.SPLITS:
        rows = ec.select_images(man, split, args.limit)
        names = [r["name"] for r in rows]
        labels = [r["label"] for r in rows]
        groups = [r["group"] for r in rows]
        preds, logits, t_dec, t_pre, t_inf, mism = [], [], [], [], [], []
        max_diff = 0.0
        t_split = time.time()
        for i, r in enumerate(rows):
            t0 = time.perf_counter_ns()
            img = ec.load_image(os.path.join(bundle, r["path"]))
            t_dec.append(ec.ms_since(t0))
            t0 = time.perf_counter_ns()
            x = ec.preprocess(img, img_size, mean, std)
            t_pre.append(ec.ms_since(t0))
            t0 = time.perf_counter_ns()
            lo = infer(x)
            t_inf.append(ec.ms_since(t0))
            preds.append(int(np.argmax(lo)))
            logits.append([round(float(v), 6) for v in lo])
            max_diff = max(max_diff, float(np.abs(lo - np.asarray(r["torch_logits"], np.float32)).max()))
            if ec.sha256_bytes(x.tobytes()) != r["tensor_sha256"]:
                mism.append(r["name"])
            if (i + 1) % 50 == 0 or i + 1 == len(rows):
                print(f"\r  {split}: {i + 1}/{len(rows)} images ({time.time() - t_split:.0f}s)",
                      end="", flush=True)
        print()
        m = ec.metrics(labels, preds, classes, names, groups)
        same_files = ec.file_list_sha256(names) == man["splits"][split]["file_list_sha256"]
        splits[split] = {
            "data": man["splits"][split]["data"], "split": "test",
            "images": len(rows), "groups": len(set(groups)),
            "file_list_sha256": ec.file_list_sha256(names),
            "same_files_as_pc_report": same_files,
            "tensor_hash_mismatches": mism,
            "metrics": m,
            "vs_torch_float": ec.agreement(preds, [r["torch_pred"] for r in rows], names),
            "vs_int_pipeline": ec.agreement(preds, [r["int_pred"] for r in rows], names),
            "max_abs_logit_diff_vs_torch": max_diff,
            "decode_ms": ec.stats(t_dec), "preprocess_ms": ec.stats(t_pre),
            "infer_ms": ec.stats(t_inf),
            "predictions": preds, "logits": logits,
        }

    # ---- 2. latency -------------------------------------------------------------
    print(f"latency: {args.repeat} timed runs, inference alone, then {args.repeat} end to end")
    t_inf = []
    for _ in range(args.repeat):
        t0 = time.perf_counter_ns()
        infer(lat_x)
        t_inf.append(ec.ms_since(t0))
    t_e2e = []
    for _ in range(args.repeat):
        t0 = time.perf_counter_ns()
        x = ec.preprocess(lat_img, img_size, mean, std)
        int(np.argmax(infer(x)))
        t_e2e.append(ec.ms_since(t0))
    after_latency = ec.conditions()

    # ---- 3. power ------------------------------------------------------------------
    power = None
    if args.power_seconds:
        state = {"runs": 0, "t0": 0.0, "t1": 0.0}

        def loop():
            state["t0"] = time.perf_counter()
            end = state["t0"] + args.power_seconds
            while time.perf_counter() < end:
                infer(lat_x)
                state["runs"] += 1
            state["t1"] = time.perf_counter()

        th = threading.Thread(target=loop, daemon=True)

        def finish():
            th.join()
            return state["runs"], state["t1"] - state["t0"]

        power = ec.power_phase(args.power_seconds, th.start, th.is_alive, finish)
        power["load"] = f"session.run in a loop on the latency image, {args.threads} threads"

    after = ec.conditions()
    show_conditions(after, "after")
    throttled_ok = None if after["throttled"] is None else after["throttled"] == "0x0"

    report = {
        "kind": "edge_run", "platform": label, "runtime": "onnxruntime", "precision": args.model,
        "smoke": smoke, "generated": ec.now_iso(),
        "model_file": entry["file"], "model_sha256": entry["sha256"],
        "ckpt_sha256": man["ckpt_sha256"], "bundle_commit": man["commit"],
        "bundle_manifest_sha256": ec.sha256_file(os.path.join(bundle, ec.MANIFEST)),
        "quantization": entry.get("settings"), "calibration": entry.get("calibration"),
        "session": {"providers": sess.get_providers(), "intra_op_num_threads": args.threads,
                    "inter_op_num_threads": 1, "execution_mode": "sequential",
                    "graph_optimization_level": "ORT_ENABLE_ALL"},
        "versions": ec.versions(),
        "governor_not_performance": gov_problem is not None,
        "conditions_before": before, "conditions_after_latency": after_latency,
        "conditions_after": after,
        "throttled_after": after["throttled"], "throttled_ok": throttled_ok,
        "splits": splits,
        "latency": {
            "image": f"{lat['split']}/{lat['name']}", "batch": 1,
            "warmup": args.warmup, "repeat": args.repeat,
            "definitions": {
                "infer": "session.run alone, on a ready float32 tensor",
                "e2e": "preprocess (crop, /255, normalise) + session.run + argmax, from the "
                       "decoded 256x256 RGB image in memory; file decoding is not included"},
            "infer_ms": ec.stats(t_inf), "e2e_ms": ec.stats(t_e2e),
            "infer_ms_raw": [round(v, 4) for v in t_inf],
            "e2e_ms_raw": [round(v, 4) for v in t_e2e],
        },
        "power": power,
    }
    ec.write_json(out, report)

    # ---- summary ----------------------------------------------------------------------
    problems = []
    print(f"\nONNX Runtime {args.model}, {args.threads} threads, on {after['board'] or after['host']}")
    for split, s in splits.items():
        m = s["metrics"]
        print(f"  {split:<10s} accuracy {100 * m['accuracy']:.2f}% ({m['correct']}/{m['images']})  "
              f"= PyTorch float on {s['vs_torch_float']['agree']}/{s['images']}, "
              f"= integer pipeline on {s['vs_int_pipeline']['agree']}/{s['images']}, "
              f"max |logit diff| vs PyTorch {s['max_abs_logit_diff_vs_torch']:.2e}")
        if s["tensor_hash_mismatches"]:
            problems.append(f"{split}: {len(s['tensor_hash_mismatches'])} tensors differ from "
                            f"the PC's (preprocessing is not the same here)")
        if not s["same_files_as_pc_report"] and not smoke:
            problems.append(f"{split}: not the files the PC's report scored")
    li, le = report["latency"]["infer_ms"], report["latency"]["e2e_ms"]
    print(f"  latency ({args.repeat} runs): inference median {li['median']:.2f} ms, "
          f"p95 {li['p95']:.2f}; end to end median {le['median']:.2f} ms, p95 {le['p95']:.2f}")
    if power:
        print(f"  power: idle {power['idle_w']} W, load {power['load_w']} W, "
              f"{power['inferences_per_s']:.1f} inferences/s")
    if throttled_ok is False:
        problems.append(f"throttled = {after['throttled']} {after['throttled_flags']}: "
                        "cooling or supply; these timings are not valid (DD-036)")
    if gov_problem:
        problems.append("the governor was not 'performance': a trial, not a result")
    if smoke:
        problems.append("smoke test (--limit): not a result")
    print("\n".join(["PROBLEMS:"] + [f"  - {x}" for x in problems]) if problems else "no problems")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
