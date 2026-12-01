"""Run the bit-exact C model on this machine and write one report (DD-036).

The "same arithmetic" row of the comparison: the integer pipeline that the
accelerator computes, as plain C on the CPU. Build it on the device first,
from the bundle (the folder that holds manifest.json):

    make -C cmodel all test bench
    python edge/bench_cmodel.py

  0. bit-exact here, first: cmodel/build/mobilenet on every golden set in the
     bundle, every layer against its golden vector, as on the PC. A mismatch
     stops the run: timing a model that is not the accelerator's means nothing.
  1. accuracy  every test image of both splits: decoded, preprocessed and
     quantised in Python (each int8 tensor checked against the PC's hash),
     then cmodel/build/bench computes the logits, which must equal the
     integer pipeline's from the PC, image for image. --jobs runs that many
     bench processes side by side, so this phase's times are not latencies.
  2. latency   one process, one image (the default golden set's photograph):
     --warmup untimed runs, then --repeat timed runs (at least 500, DD-036).
     The C model is single-threaded reference code, written to be readable
     and checkable, not fast: this times that code on this CPU.
  3. power     only with --power-seconds, as in bench_ort.py; one core busy.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edge_common as ec  # noqa: E402

EXE = ".exe" if os.name == "nt" else ""


def header_of(stdout):
    """compiler / cflags / layers / input lines that bench prints first."""
    h = {}
    for line in stdout.splitlines():
        k, sep, v = line.partition(": ")
        if sep and k in ("compiler", "cflags", "layers", "input", "inputs"):
            h[k] = v.strip()
    return h


def run(cmd, cwd):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def golden_check(mobilenet, export_dir, bundle, cm, g):
    """main.c on one golden set: logits, and how many layers match."""
    out = run([mobilenet, export_dir, os.path.join(bundle, "golden", g["name"])], cm)
    layers = re.search(r"(\d+) / (\d+) layers match golden", out)
    logits = re.search(r"logits = \[([-\d, ]+)\]", out)
    got = [int(v) for v in logits.group(1).split(",")] if logits else None
    ok = bool(layers) and layers.group(1) == layers.group(2) == str(g["layers"]) and got == g["logits"]
    return {"name": g["name"], "image": g["image"],
            "layers_matching": f"{layers.group(1)}/{layers.group(2)}" if layers else None,
            "logits": got, "expected_logits": g["logits"], "ok": ok}


def write_inputs(bundle, rows, path, img_size, mean, std, s_in):
    """The int8 inputs, NHWC, back to back; returns (times, hash mismatches)."""
    t_pre, mism = [], []
    with open(path, "wb") as fh:
        for r in rows:
            img = ec.load_image(os.path.join(bundle, r["path"]))
            t0 = time.perf_counter_ns()
            b = ec.nhwc_bytes(ec.quantize_input(ec.preprocess(img, img_size, mean, std), s_in))
            t_pre.append(ec.ms_since(t0))
            if ec.sha256_bytes(b) != r["q8_sha256"]:
                mism.append(r["name"])
            fh.write(b)
    return t_pre, mism


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bundle", default=os.path.dirname(HERE),
                   help="the folder that holds manifest.json (default: this script's parent)")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                   help="bench processes side by side in the accuracy phase")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeat", type=int, default=500)
    p.add_argument("--power-seconds", type=int, default=0,
                   help="0: no power phase; otherwise the load lasts this long (at least 60)")
    p.add_argument("--limit", type=int, default=0,
                   help="smoke test: the first N images of each split; the report is marked smoke")
    p.add_argument("--any-governor", action="store_true",
                   help="run even if the governor is not 'performance' (a trial, not a result)")
    p.add_argument("--out", help="report path (default reports/<checkpoint>_<platform>_cmodel_int8.json)")
    args = p.parse_args()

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
    mean, std, s_in = man["norm_mean"], man["norm_std"], man["input_scale"]
    label = ec.platform_label()
    out = args.out or os.path.join(bundle, "reports", f"{ec.ckpt_stem(man)}_{label}_cmodel_int8"
                                   f"{'_smoke' if smoke else ''}.json")
    cm = os.path.join(bundle, "cmodel")
    export_dir = os.path.join(bundle, "export")
    bench = os.path.join(cm, "build", "bench" + EXE)
    mobilenet = os.path.join(cm, "build", "mobilenet" + EXE)
    if not (os.path.exists(bench) and os.path.exists(mobilenet)):
        sys.exit("build the C model first, from the bundle:  make -C cmodel all test bench")

    print("checking the bundle against manifest.json ...")
    bad = ec.verify_files(bundle, man, ("images/", "export/", "golden/", "cmodel/"))
    if bad:
        sys.exit("the bundle differs from its manifest:\n  " + "\n  ".join(bad[:10]))
    with open(os.path.join(export_dir, "manifest.json"), encoding="utf-8") as fh:
        if json.load(fh)["ckpt_sha256"] != man["ckpt_sha256"]:
            sys.exit("export/ is another checkpoint's than the bundle's")
    before = ec.conditions()
    gcc = ec.run_text("gcc", "--version")
    report = {
        "kind": "edge_run", "platform": label, "runtime": "cmodel (software/cmodel, bench.c)",
        "precision": "int8 (the integer pipeline, bit-exact)", "smoke": smoke,
        "generated": ec.now_iso(), "ckpt_sha256": man["ckpt_sha256"],
        "bundle_commit": man["commit"],
        "bundle_manifest_sha256": ec.sha256_file(os.path.join(bundle, ec.MANIFEST)),
        "versions": {**ec.versions(), "gcc": gcc.splitlines()[0] if gcc else None},
        "governor_not_performance": gov_problem is not None,
        "conditions_before": before,
    }

    # ---- 0. bit-exact here ------------------------------------------------------
    print("\n0. golden sets, every layer:")
    golden = []
    for g in man["golden_sets"]:
        r = golden_check(mobilenet, export_dir, bundle, cm, g)
        golden.append(r)
        print(f"  {g['name']:<22s} {r['layers_matching']} layers, logits {r['logits']} "
              f"{'OK' if r['ok'] else 'MISMATCH'}")
    report["golden"] = golden
    if not all(r["ok"] for r in golden):
        report["aborted"] = "a golden set does not match: the C model is not bit-exact here"
        ec.write_json(out, report)
        sys.exit(f"STOP: {report['aborted']} (wrote {out})")

    # ---- 1. accuracy, every test image -------------------------------------------
    work = os.path.join(bundle, "work")
    os.makedirs(work, exist_ok=True)
    splits, build = {}, {}
    for split in ec.SPLITS:
        rows = ec.select_images(man, split, args.limit)
        names = [r["name"] for r in rows]
        labels = [r["label"] for r in rows]
        groups = [r["group"] for r in rows]
        qpath = os.path.join(work, f"{split}.q8")
        print(f"\n1. {split}: {len(rows)} int8 inputs -> {os.path.relpath(qpath, bundle)}")
        t_pre, mism = write_inputs(bundle, rows, qpath, img_size, mean, std, s_in)
        n = len(rows)
        jobs = max(1, min(args.jobs, n))
        bounds = [(k * n // jobs, (k + 1) * n // jobs) for k in range(jobs)]
        procs = []
        t0 = time.time()
        for k, (a, b) in enumerate(bounds):
            csv_k = os.path.join(work, f"{split}_{k}.csv")
            procs.append((subprocess.Popen([bench, "run", export_dir, qpath, csv_k, str(a), str(b - a)],
                                           cwd=cm, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           text=True), csv_k))
        print(f"  {jobs} bench processes running ...", flush=True)
        res = {}
        for proc, csv_k in procs:
            o, e = proc.communicate()
            if proc.returncode != 0:
                sys.exit(f"bench run failed:\n{o}\n{e}")
            build = header_of(o)
            with open(csv_k, newline="") as fh:
                for row in csv.DictReader(fh):
                    res[int(row["index"])] = row
        wall = time.time() - t0
        logits = [[int(res[i][f"l{k}"]) for k in range(len(classes))] for i in range(n)]
        preds = [int(res[i]["argmax"]) for i in range(n)]
        run_ms = [float(res[i]["ms"]) for i in range(n)]
        differ = [names[i] for i in range(n) if logits[i] != rows[i]["int_logits"]]
        m = ec.metrics(labels, preds, classes, names, groups)
        same_files = ec.file_list_sha256(names) == man["splits"][split]["file_list_sha256"]
        splits[split] = {
            "data": man["splits"][split]["data"], "split": "test",
            "images": n, "groups": len(set(groups)),
            "file_list_sha256": ec.file_list_sha256(names),
            "same_files_as_pc_report": same_files,
            "q8_hash_mismatches": mism,
            "logits_equal_to_int_pipeline": n - len(differ),
            "logits_differ": differ,
            "metrics": m,
            "vs_int_pipeline": ec.agreement(preds, [r["int_pred"] for r in rows], names),
            "vs_torch_float": ec.agreement(preds, [r["torch_pred"] for r in rows], names),
            "preprocess_quantize_ms": ec.stats(t_pre),
            "jobs": jobs, "wall_s": wall,
            "run_ms_with_jobs": ec.stats(run_ms),
            "predictions": preds,
        }
        print(f"  {wall:.0f} s; logits equal to the integer pipeline's on {n - len(differ)}/{n}; "
              f"accuracy {100 * m['accuracy']:.2f}% ({m['correct']}/{n})")

    # ---- 2. latency --------------------------------------------------------------
    lat = man["latency_image"]
    lat_row = next(r for r in man["images"] if r["split"] == lat["split"] and r["name"] == lat["name"])
    lpath = os.path.join(work, "latency.q8")
    _, lmism = write_inputs(bundle, [lat_row], lpath, img_size, mean, std, s_in)
    if lmism:
        sys.exit("the latency image's int8 input differs from the PC's")
    per = splits[lat["split"]]["run_ms_with_jobs"]["median"]
    print(f"\n2. latency: {args.warmup} warm-up + {args.repeat} timed runs on "
          f"{lat['split']}/{lat['name']}, one process (about "
          f"{(args.warmup + args.repeat) * per / 60000:.0f} min, from phase 1's times)", flush=True)
    tcsv = os.path.join(work, "latency.csv")
    o = run([bench, "time", export_dir, lpath, tcsv, "0", str(args.warmup), str(args.repeat)], cm)
    build = header_of(o)
    with open(tcsv, newline="") as fh:
        t_run = [float(r["ms"]) for r in csv.DictReader(fh)]
    last = re.search(r"logits: ([-\d ]+)", o)
    last_logits = [int(v) for v in last.group(1).split()] if last else None
    after_latency = ec.conditions()

    # ---- 3. power ------------------------------------------------------------------
    power = None
    if args.power_seconds:
        state = {}
        pcsv = os.path.join(work, "power.csv")

        def start():
            state["p"] = subprocess.Popen(
                [bench, "time", export_dir, lpath, pcsv, "0", "0", "1", str(args.power_seconds)],
                cwd=cm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def finish():
            o2, _ = state["p"].communicate()
            mm = re.search(r"timed runs: (\d+) in ([\d.]+) ms", o2)
            return (int(mm.group(1)), float(mm.group(2)) / 1000.0) if mm else (0, 0.0)

        power = ec.power_phase(args.power_seconds, start,
                               lambda: state["p"].poll() is None, finish)
        power["load"] = "bench time on the latency image: one process, one core"

    after = ec.conditions()
    throttled_ok = None if after["throttled"] is None else after["throttled"] == "0x0"
    report.update({
        "build": {"compiler": build.get("compiler"), "cflags": build.get("cflags"),
                  "layers": build.get("layers"), "gcc": report["versions"]["gcc"]},
        "conditions_after_latency": after_latency, "conditions_after": after,
        "throttled_after": after["throttled"], "throttled_ok": throttled_ok,
        "splits": splits,
        "latency": {
            "image": f"{lat['split']}/{lat['name']}", "batch": 1, "threads": 1,
            "warmup": args.warmup, "repeat": args.repeat,
            "definitions": {"infer": "run_inference alone (no dumps), on the ready int8 input",
                            "preprocess_quantize": "per split, in Python: crop, /255, "
                                                   "normalise, quantise, to NHWC"},
            "infer_ms": ec.stats(t_run),
            "last_logits": last_logits,
            "last_logits_equal": last_logits == lat_row["int_logits"],
            "infer_ms_raw": [round(v, 4) for v in t_run],
        },
        "power": power,
    })
    ec.write_json(out, report)

    # ---- summary ------------------------------------------------------------------------
    problems = []
    print(f"\nC model, int8, one thread, on {after['board'] or after['host']}  "
          f"({build.get('compiler')}, {build.get('cflags')})")
    print(f"  golden sets: {sum(r['ok'] for r in golden)}/{len(golden)} bit-exact, every layer")
    for split, s in splits.items():
        m = s["metrics"]
        print(f"  {split:<10s} accuracy {100 * m['accuracy']:.2f}% ({m['correct']}/{m['images']}), "
              f"logits = integer pipeline on {s['logits_equal_to_int_pipeline']}/{s['images']}")
        if s["logits_differ"] or s["q8_hash_mismatches"]:
            problems.append(f"{split}: {len(s['logits_differ'])} logits and "
                            f"{len(s['q8_hash_mismatches'])} inputs differ from the PC's")
        if not s["same_files_as_pc_report"] and not smoke:
            problems.append(f"{split}: not the files the PC's report scored")
    li = report["latency"]["infer_ms"]
    print(f"  latency ({args.repeat} runs, one thread): median {li['median']:.1f} ms, "
          f"p95 {li['p95']:.1f} ms")
    if not report["latency"]["last_logits_equal"]:
        problems.append("the latency run's logits differ from the PC's")
    if power:
        print(f"  power: idle {power['idle_w']} W, load {power['load_w']} W, "
              f"{power['inferences_per_s']:.2f} inferences/s")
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
