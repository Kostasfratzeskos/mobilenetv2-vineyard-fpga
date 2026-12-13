#!/usr/bin/env python3
"""Emit thesis/generated/numbers.tex from the repository's own artefacts.

Every number the manuscript quotes about the network or about an implementation
run is defined here as a LaTeX macro, recomputed from `software/export/manifest.json`,
from the Vivado reports under `build/`, and from the test-set reports that
`evaluate.py --report` writes (DD-034, DD-037). Nothing is typed into the text.

The reason is DD-019 in prose form: a number that was measured once and then
copied by hand is true only until the thing it measured changes. `analyze_workload.py`
already refuses to hard-code the architectural numbers; this does the same for the
manuscript.

What this file cannot derive - cycle counts from simulation logs - lives in
`thesis/manual_numbers.tex`, where each macro has to carry a comment saying where
it came from. If a number is not in one of those two files, it does not belong in
the text.

Usage:
    python scripts/thesis_numbers.py            # write thesis/generated/numbers.tex
    python scripts/thesis_numbers.py --stdout   # print instead, for inspection
"""

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from analyze_workload import load_ops  # noqa: E402  - one source of truth for the network

OUT = os.path.join(ROOT, "thesis", "generated", "numbers.tex")
MANIFEST = os.path.join(ROOT, "software", "export", "manifest.json")
# evaluate.py --split test --report: each held-out test split, scored once (DD-034).
# Since DD-037 the deployed model is scored on two test splits, reported separately
# and never pooled; the previous model's two reports stay, as what the change is
# measured against. Each entry: the report, its macro prefix, what it is, the name
# its groups take in the macro names, what one group is, and whether it must be the
# deployed model. \thAcc* keeps its meaning - the deployed model on PlantVillage's
# test split - so the text that quotes it stays true.
RUNS_DIR = os.path.join(ROOT, "software", "runs")
ACCURACY = [
    ("mobilenetv2_grape_pv_gvlid_pvtest.json", "Acc",
     "the deployed model on PlantVillage's test split",
     "Leaf", "independent leaves (healthy: runs of 4 frames, an approximation)", True),
    ("mobilenetv2_grape_pv_gvlid_test.json", "AccGv",
     "the deployed model on GVLiD's test split",
     "Group", "look-alike groups (prepare_gvlid.py), not plants", True),
    ("mobilenetv2_grape_leafsplit_test.json", "AccPrev",
     "the previous model (DD-034) on PlantVillage's test split",
     "Leaf", "independent leaves (healthy: runs of 4 frames, an approximation)", False),
    ("mobilenetv2_grape_leafsplit_gvlid_test.json", "AccGvBase",
     "the previous model on GVLiD's test split, before it was trained on any GVLiD photograph",
     "Group", "look-alike groups (prepare_gvlid.py), not plants", False),
]

# Device totals for the XCZU7EV-ffvc1156-2-e, so utilisation percentages are
# derived here rather than trusted from whichever report happened to be open.
# Source: DS891 v1.11.1, Table 5 (ZU7EV); the Available column of every Vivado
# utilisation report agrees. Chapter 3 quotes them as \th<Key>Device.
DEVICE = {
    "LUT": 230400,
    "FF": 460800,
    "BRAM": 312,
    "URAM": 96,
    "DSP": 1728,
}

# build/ directory -> macro suffix. Letters only: LaTeX macro names cannot carry
# digits or underscores. A directory that is missing is skipped with a note, so
# the file always regenerates on a fresh clone.
RUNS = [
    # the timing progression of the RTL review, chapter "Timing Closure"
    ("impl_base_4p000", "Base", "baseline, before the review"),
    ("impl_phase1_4p000", "PhaseOne", "observability only, no datapath change"),
    ("impl_dd020_4p000", "SyncReset", "DD-020, synchronous reset"),
    # Phase 2a as kept: DD-021's variant D. impl_p2a_4p000 is variant A, the
    # rejected `use_dsp` on the module (1,200 DSPs), and must not stand for 2a.
    ("impl_p2aD_4p000", "PhaseTwoA", "mac_lane and pe_array pipelined, DD-021 variant D"),
    ("impl_p2b_4p000", "PhaseTwoB", "dwconv3x3 pipelined"),
    ("impl_p2c_4p000", "PhaseTwoC", "conv3x3_std pipelined"),
    ("impl_p2d_4p000", "PhaseTwoD", "requantize pipelined"),
    ("impl_p3_4p000", "PhaseThree", "A-1, act_buffer address register"),
    ("impl_p4a_4p000", "PhaseFour", "correctness pass"),
    # the three tops, out of context, after the image path landed
    ("impl_accel_top_img_4p000", "AccelTop", "accelerator alone, OOC"),
    ("impl_accel_sys_img_4p000", "AccelSys", "+ weight DMA, OOC"),
    ("impl_accel_axi_img_4p000", "AccelAxi", "+ AXI-Lite CSR, OOC"),
    # in context, on the ZCU104 block design
    ("bd_187p5_explore", "Board", "ZCU104 block design, in context"),
]


def git_commit():
    try:
        out = subprocess.run(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def parse_period(run_dir):
    """Constrained clock period in ns, from the XDC that drove the run."""
    for name in sorted(os.listdir(run_dir)):
        if not name.endswith(".xdc"):
            continue
        with open(os.path.join(run_dir, name), encoding="utf-8", errors="replace") as fh:
            m = re.search(r"create_clock\s+-period\s+([0-9.]+)", fh.read())
            if m:
                return float(m.group(1))
    # block-design runs have no OOC XDC; the timing report states the period
    rpt = os.path.join(run_dir, "timing_summary.rpt")
    if os.path.exists(rpt):
        with open(rpt, encoding="utf-8", errors="replace") as fh:
            m = re.search(r"^Period\(ns\):\s+([0-9.]+)", fh.read(), re.M)
            if m:
                return float(m.group(1))
    return None


def parse_wns(run_dir):
    """Worst negative slack in ns, from the Design Timing Summary table."""
    rpt = os.path.join(run_dir, "timing_summary.rpt")
    if not os.path.exists(rpt):
        return None
    with open(rpt, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    m = re.search(r"Design Timing Summary.*?WNS\(ns\).*?\n\s*-+.*?\n\s*(-?[0-9.]+)",
                  text, re.S)
    return float(m.group(1)) if m else None


def parse_utilisation(run_dir):
    """LUT / FF / BRAM / URAM / DSP from the post-route utilisation report."""
    rpt = os.path.join(run_dir, "utilization.rpt")
    if not os.path.exists(rpt):
        return {}
    with open(rpt, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    def cell(label):
        # "| CLB LUTs  | 37349 | 0 | 0 | 230400 | 16.21 |" - first column only.
        # Block RAM comes out fractional (165.5) when RAMB18s are counted as halves.
        m = re.search(r"^\|\s*" + label + r"\s*\|\s*([0-9.]+)\s*\|", text, re.M)
        return float(m.group(1)) if m else None

    return {
        "LUT": cell(r"CLB LUTs"),
        "FF": cell(r"CLB Registers"),
        "BRAM": cell(r"Block RAM Tile"),
        "URAM": cell(r"URAM"),
        "DSP": cell(r"DSPs"),
    }


def emit(lines, macro, value, comment=None):
    tail = "  % " + comment if comment else ""
    lines.append(r"\newcommand{\th%s}{%s}%s" % (macro, value, tail))


def network_macros(lines):
    manifest, pw, dw, stem, macs, wbytes, bias_bytes = load_ops()
    total_macs = sum(macs.values())
    total_w = sum(wbytes.values())

    lines.append("% --- the network, replayed from software/export/manifest.json ---")
    emit(lines, "Classes", len(manifest["classes"]))
    emit(lines, "ClassList", ", ".join(manifest["classes"]))
    emit(lines, "ImgSize", manifest["img_size"])
    emit(lines, "CkptSha", manifest["ckpt_sha256"][:12],
         "first 12 hex digits; the manifest carries the full hash")
    emit(lines, "ManifestOps", len(manifest["ops"]))
    # Two totals, because "MACs per inference" is ambiguous and the repository's
    # documents have quoted both: the global-average-pool accumulations are
    # additions with no multiply, and counting them moves the figure by ~62.7k.
    # Pick one in the text and say which.
    conv_macs = macs["pointwise"] + macs["depthwise"] + macs["stem"]
    emit(lines, "Macs", "{:,}".format(total_macs).replace(",", r"\,"),
         "convolution + classifier + GAP accumulations")
    emit(lines, "MacsConv", "{:,}".format(conv_macs).replace(",", r"\,"),
         "convolution layers only")
    emit(lines, "MacsM", "{:.1f}".format(total_macs / 1e6))
    emit(lines, "WeightMB", "{:.2f}".format(total_w / 1e6))
    emit(lines, "BiasMB", "{:.2f}".format(bias_bytes / 1e6))
    emit(lines, "PwLayers", len(pw))
    emit(lines, "DwLayers", len(dw))
    emit(lines, "PwConvs", sum(1 for op in manifest["ops"] if op["kind"] == "conv"
                               and op["groups"] == 1 and op["weight_shape"][2] == 1),
         "1x1 convolutions only; PwLayers also counts the classifier, which runs on the array")
    emit(lines, "ResAdds", sum(1 for op in manifest["ops"] if op["kind"] == "res_add"),
         "residual additions")
    for key, macro in (("pointwise", "PwMacPct"), ("depthwise", "DwMacPct"),
                       ("stem", "StemMacPct"), ("other", "OtherMacPct")):
        emit(lines, macro, "{:.1f}".format(100.0 * macs[key] / total_macs))
    lines.append("")


RTL_TOP = os.path.join(ROOT, "hardware", "rtl", "control", "accel_top.v")
EXPORT_DIR = os.path.dirname(MANIFEST)


def _hex_values(path, bits):
    """One two's-complement value per line, as export.py writes them."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for tok in fh.read().split():
            v = int(tok, 16)
            out.append(v - (1 << bits) if v >= 1 << (bits - 1) else v)
    return out


def accumulator_macros(lines):
    """The accumulator bound (DD-019), replayed from the export on every run.

    These figures used to be copied by hand into manual_numbers.tex, and a retrain
    (DD-034) made every one of them wrong at once - DD-019's failure, in prose. The
    walk is export.py's acc_bound(): a_max starts at 128 (the int8 image), is a
    ReLU6 layer's relu6_qmax after it and 128 otherwise, and per output channel

        |acc + bias| <= (sum over taps of |w|) * a_max + |bias|

    It is repeated here rather than imported because export.py needs torch, and
    `make numbers` should not. Checked on 2026-10-22: replayed on the previous
    export it gives the hand-copied figures exactly (5,094,750 / 24 bits /
    classifier.1 / 14 layers over 21 bits / largest shift 48).
    """
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    a_max = 128
    worst = (0, "?", -1, 0)               # bound, layer, channel, that channel's bias
    big = (0, "?", -1)                    # the largest |folded bias|: conv layers only
    geo = (0, "?")                        # taps * 128 * 128, the format-only bound
    shift = (0, "?")
    peaks = []
    for op in manifest["ops"]:
        if op["kind"] in ("conv", "linear"):
            files = op["files"]
            w = _hex_values(os.path.join(EXPORT_DIR, files["w"]), 8)
            b = _hex_values(os.path.join(EXPORT_DIR, files["b"]), 32)
            sh = _hex_values(os.path.join(EXPORT_DIR, files["shift"]), 8)
            oc = op["weight_shape"][0]
            taps = len(w) // oc
            if op["kind"] == "conv":      # the classifier's bias is its own, not BN-folded
                for c in range(oc):
                    if abs(b[c]) > big[0]:
                        big = (abs(b[c]), op["name"], c)
            peak = 0
            for c in range(oc):
                bound = sum(abs(x) for x in w[c * taps:(c + 1) * taps]) * a_max + abs(b[c])
                peak = max(peak, bound)
                if bound > worst[0]:
                    worst = (bound, op["name"], c, b[c])
            peaks.append(peak)
            if taps * 128 * 128 > geo[0]:
                geo = (taps * 128 * 128, op["name"])
            top = max(v & 0xFF for v in sh)
            if top > shift[0]:
                shift = (top, op["name"])
        if op["kind"] == "save":
            continue
        a_max = max(int(op["relu6_qmax"]), 1) if op["kind"] == "conv" and op.get("relu6") else 128

    with open(RTL_TOP, encoding="utf-8") as fh:
        m = re.search(r"parameter\s+ACC_W\s*=\s*(\d+)", fh.read())
    acc_w = int(m.group(1)) if m else None
    bits = (worst[0]).bit_length() + 1   # signed bits that hold +-worst
    thin = lambda n: "{:,}".format(n).replace(",", r"\,")   # noqa: E731

    lines.append("% --- the accumulator bound (DD-019), replayed from software/export ---")
    emit(lines, "AccBound", thin(worst[0]), "the provable worst |acc + bias|, any input")
    emit(lines, "AccBoundBits", bits, "signed bits it needs")
    emit(lines, "AccBoundLayer", worst[1])
    emit(lines, "AccBoundChannel", worst[2])
    emit(lines, "AccBoundBias", thin(abs(worst[3])), "that channel's folded bias, alone")
    emit(lines, "BiasMax", thin(big[0]),
         "the largest |folded bias| of any convolution: %s, channel %d" % (big[1], big[2]))
    if acc_w:
        emit(lines, "AccW", acc_w, "ACC_W, the accumulator width, read from the RTL (DD-019)")
        emit(lines, "AccRange", thin(1 << (acc_w - 1)), "2^(ACC_W-1), ACC_W = %d read from the RTL" % acc_w)
        emit(lines, "AccMargin", "{:.1f}".format((1 << (acc_w - 1)) / worst[0]), "at ACC_W = %d" % acc_w)
    else:
        lines.append("% ACC_W not found in %s - AccRange/AccMargin not defined"
                     % os.path.relpath(RTL_TOP, ROOT))
    emit(lines, "AccMarginNarrow", "{:.1f}".format((1 << (bits - 1)) / worst[0]),
         "at the narrowest safe width, ACC_W = AccBoundBits")
    emit(lines, "AccGeom", thin(geo[0]), "taps * 128 * 128, maximised over the network: %s" % geo[1])
    emit(lines, "AccUnsafeLayers", sum(1 for p in peaks if p >= 1 << 20),
         "layers whose bound does not fit the original 21-bit accumulator")
    emit(lines, "MaxShift", shift[0], "the largest requantization shift exported")
    emit(lines, "MaxShiftLayer", shift[1])
    lines.append("")


def array_macros(lines):
    """The array sizes (DD-013, DD-014), read from the RTL top as ACC_W is."""
    with open(RTL_TOP, encoding="utf-8") as fh:
        rtl = fh.read()
    par = {}
    for name in ("TM", "TN", "TC"):
        m = re.search(r"parameter\s+%s\s*=\s*(\d+)" % name, rtl)
        par[name] = int(m.group(1)) if m else None
    lines.append("% --- the array sizes (DD-013, DD-014), read from "
                 + os.path.relpath(RTL_TOP, ROOT).replace("\\", "/") + " ---")
    if par["TM"] and par["TN"]:
        emit(lines, "PwMacsPerCycle", par["TM"] * par["TN"],
             "TM x TN = %d x %d, the pointwise array (DD-013)" % (par["TM"], par["TN"]))
    if par["TC"]:
        emit(lines, "DwChannels", par["TC"], "TC, depthwise channels in parallel (DD-014)")
    lines.append("")


def device_macros(lines):
    """The device totals the utilisation percentages are taken against.

    Named like the run macros (\\thLutBoard), with Device as the suffix.
    """
    lines.append("% --- the XCZU7EV's resources (DS891 Table 5), the DEVICE table above ---")
    for key, value in DEVICE.items():
        emit(lines, key.title() + "Device", "{:,}".format(value).replace(",", r"\,"))
    lines.append("")


# The MobileNetV2 table of Chapter 3: one row per line of the paper's Table 2.
# features.N belongs to the row whose tuple holds N.
TABLE_ROWS = [("Stem", (0,)), ("SeqA", (1,)), ("SeqB", (2, 3)), ("SeqC", (4, 5, 6)),
              ("SeqD", (7, 8, 9, 10)), ("SeqE", (11, 12, 13)), ("SeqF", (14, 15, 16)),
              ("SeqG", (17,)), ("Head", (18,))]


def table_macros(lines):
    """MACs per row of the MobileNetV2 table in Chapter 3, in millions.

    The walk is load_ops()'s, per op instead of per kind. The rows must add up
    to load_ops()'s total (\\thMacs); the script stops if they do not.
    """
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)
    row_of = {i: row for row, idx in TABLE_ROWS for i in idx}
    total = {row: 0 for row, _ in TABLE_ROWS}
    total["Gap"] = total["Fc"] = 0
    h = w = manifest["img_size"]
    c = 3
    for op in manifest["ops"]:
        if op["kind"] == "conv":
            oc, ic_g, kh, kw = op["weight_shape"]
            s, p = op["stride"][0], op["padding"][0]
            oh = (h + 2 * p - kh) // s + 1
            ow = (w + 2 * p - kw) // s + 1
            total[row_of[int(op["name"].split(".")[1])]] += oh * ow * oc * ic_g * kh * kw
            h, w, c = oh, ow, oc
        elif op["kind"] == "gap":
            total["Gap"] += c * h * w
            h = w = 1
        elif op["kind"] == "linear":
            oc, ic = op["weight_shape"][:2]
            total["Fc"] += oc * ic
            c = oc
    macs = load_ops()[4]
    if sum(total.values()) != sum(macs.values()):
        sys.exit("table_macros: the rows add up to %d, load_ops() to %d"
                 % (sum(total.values()), sum(macs.values())))
    lines.append("% --- MACs per row of the MobileNetV2 table of Chapter 3, in millions ---")
    for row in [r for r, _ in TABLE_ROWS] + ["Gap", "Fc"]:
        emit(lines, "Macs%sM" % row, "{:.2f}".format(total[row] / 1e6))
    emit(lines, "MacsTotalM", "{:.2f}".format(sum(total.values()) / 1e6))
    lines.append("")


def accuracy_macros(lines):
    """Float and int8 accuracy on the held-out test splits, from evaluate.py's reports.

    The int8 figures are the integer pipeline's - the arithmetic the accelerator
    reproduces bit for bit - so they are the accelerator's accuracy, provided the
    report's checkpoint is the one software/export/ was built from. For the reports
    that stand for the deployed model, a mismatch is said in the output, not left
    for a reader to discover. The previous model's reports name their own checkpoint.
    """
    with open(MANIFEST, encoding="utf-8") as fh:
        deployed = json.load(fh)["ckpt_sha256"]
    for entry in ACCURACY:
        report_macros(lines, deployed, *entry)


def report_macros(lines, deployed, report, prefix, what, unit, unit_note, must_be_deployed):
    """The \\th<prefix>* macros of one test report (see ACCURACY)."""
    path = os.path.join(RUNS_DIR, report)
    rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
    if not os.path.exists(path):
        lines.append("%% %s missing - \\th%s* not defined" % (rel, prefix))
        lines.append("")
        return
    with open(path, encoding="utf-8") as fh:
        rep = json.load(fh)
    if rep["split"] != "test":
        sys.exit("%s scores the %r split - only the test split is a result" % (rel, rep["split"]))

    def pct(x):
        return "{:.2f}".format(100.0 * x)

    def name(s):   # LaTeX macro names take letters only
        return re.sub(r"[^A-Za-z]", "", s)

    units = {"Leaf": "Leaves", "Group": "Groups"}[unit]
    lines.append("% --- " + what + ", from " + rel + " ---")
    if must_be_deployed and rep["ckpt_sha256"] != deployed:
        note = ("WARNING: %s measured on checkpoint %s, but software/export/ is built "
                "from %s - these are not the deployed model's numbers"
                % (rel, rep["ckpt_sha256"][:12], deployed[:12]))
        lines.append("% " + note)
        print(note, file=sys.stderr)
    if not must_be_deployed:
        lines.append("% the previous checkpoint's numbers, kept as the comparison - not the deployed model")
    emit(lines, prefix + "CkptSha", rep["ckpt_sha256"][:12], "the checkpoint these were measured on")
    emit(lines, prefix + "TestImages", rep["images"])
    emit(lines, prefix + "Test" + units, rep["groups"], unit_note)
    emit(lines, prefix + "BestEpoch", rep["ckpt_best_epoch"], "chosen on val/, never on test/")
    emit(lines, prefix + "ValSelect", pct(rep["ckpt_best_val_acc"]),
         "val accuracy at that epoch - a selection score, not a result")
    support = {c: r["support"] for c, r in rep["float"]["per_class"].items()}
    top = max(support, key=support.get)
    emit(lines, prefix + "MajorityClass", top, "the largest class of this test split")
    emit(lines, prefix + "MajorityPct", pct(support[top] / rep["images"]),
         "percent, the score of always answering %s - derived, %d/%d"
         % (top, support[top], rep["images"]))
    for key, tag in (("float", "Float"), ("int8", "Int")):
        if key not in rep:
            lines.append("%% no %s results in %s - \\th%s%s* not defined" % (key, rel, prefix, tag))
            continue
        m = rep[key]
        emit(lines, prefix + tag, pct(m["accuracy"]),
             "percent, %d/%d correct" % (m["correct"], m["images"]))
        emit(lines, prefix + tag + "Errors", m["images"] - m["correct"])
        lo, hi = m["ci95_per_image"]
        emit(lines, prefix + tag + "CiImageLo", pct(lo), "95% Wilson, photos as independent")
        emit(lines, prefix + tag + "CiImageHi", pct(hi))
        lo, hi = m["ci95_per_leaf"]
        emit(lines, prefix + tag + "Ci" + unit + "Lo", pct(lo),
             "95% Wilson, one observation per group: " + unit_note)
        emit(lines, prefix + tag + "Ci" + unit + "Hi", pct(hi))
        emit(lines, prefix + tag + "MacroF", "{:.4f}".format(m["macro_f1"]), "macro-averaged F1")
        for cls, r in m["per_class"].items():
            for metric, short in (("precision", "Prec"), ("recall", "Rec"), ("f1", "F")):
                emit(lines, prefix + tag + short + name(cls), "{:.4f}".format(r[metric]))
        for t, row in zip(rep["classes"], m["confusion"]):
            for p, v in zip(rep["classes"], row):
                emit(lines, prefix + tag + "Conf" + name(t) + name(p), v,
                     "true %s, predicted %s" % (t, p))
    for cls, r in rep["float"]["per_class"].items():
        emit(lines, prefix + "TestImages" + name(cls), r["support"])
        emit(lines, prefix + "Test" + units + name(cls), r["groups"])
    if "int8" in rep:
        emit(lines, prefix + "Drop", "{:.2f}".format(100.0 * (rep["float"]["accuracy"]
                                                              - rep["int8"]["accuracy"])),
             "points, float minus int8")
        emit(lines, prefix + "Disagree", len(rep["int8_float_disagree"]),
             "test images where int8 and float predict differently")
    lines.append("")


def run_macros(lines):
    lines.append("% --- implementation runs, parsed from build/*/ Vivado reports ---")
    for dirname, suffix, note in RUNS:
        run_dir = os.path.join(ROOT, "build", dirname)
        if not os.path.isdir(run_dir):
            lines.append("%% build/%s missing - macros \\th*%s not defined" % (dirname, suffix))
            continue

        period = parse_period(run_dir)
        wns = parse_wns(run_dir)
        util = parse_utilisation(run_dir)

        lines.append("%% build/%s - %s" % (dirname, note))
        if period is not None:
            emit(lines, "Clk" + suffix, "{:.1f}".format(1000.0 / period),
                 "MHz, the clock the run was CONSTRAINED at")
        if period is not None and wns is not None:
            emit(lines, "Wns" + suffix, "{:.3f}".format(wns))
            # For a failing run this is the frequency the design reaches. For a
            # met constraint it is a capability, not an operating point: the run
            # is signed off at its constrained clock, and on the PL clock grid
            # the achievable figure is usually not even selectable.
            emit(lines, "Fmax" + suffix, "{:.1f}".format(1000.0 / (period - wns)),
                 "MHz, = 1000/(%.3f - WNS)%s" % (
                     period, "; constraint MET, so quote ThClk instead" if wns >= 0 else ""))
        for key, value in util.items():
            if value is None:
                continue
            shown = "{:,}".format(int(value)) if float(value).is_integer() else "{:.1f}".format(value)
            emit(lines, key.title() + suffix, shown.replace(",", r"\,"))
            emit(lines, key.title() + "Pct" + suffix,
                 "{:.2f}".format(100.0 * value / DEVICE[key]))
        lines.append("")


# DD-023: the out-of-context runs whose worst path starts in act_buffer's URAM
# cascade, which is every OOC run from Phase 2d on. The board run is not in the
# list: in context its worst path is the weight DMA's (lab notebook, 2026-09-26).
URAM_PATH_RUNS = ["impl_p2d_4p000", "impl_p3_4p000", "impl_p4a_4p000",
                  "impl_accel_top_img_4p000", "impl_accel_sys_img_4p000",
                  "impl_accel_axi_img_4p000"]

SMALL_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                 "nine", "ten"]


def worst_path_uram_tiles(run_dir):
    """Distinct URAM288 sites on the worst setup path of timing_paths.rpt."""
    rpt = os.path.join(run_dir, "timing_paths.rpt")
    if not os.path.exists(rpt):
        return None
    with open(rpt, encoding="utf-8", errors="replace") as fh:
        paths = re.split(r"\n(?=Slack)", fh.read())
    worst = next((p for p in paths if p.startswith("Slack")), None)
    if worst is None:
        return None
    return len(set(re.findall(r"URAM288_X\d+Y\d+", worst)))


def target_macros(lines):
    """The out-of-context clock target, and DD-023's URAM cascade.

    ClkTarget: every run of the timing-closure campaign (all of RUNS but the
    in-context board run) is constrained at one period. If they ever disagree,
    there is no single target, and the macro is withheld with a WARNING.
    UramPathTiles: the URAM288 tiles that the worst path of each run in
    URAM_PATH_RUNS crosses, withheld with a WARNING unless all agree. It is
    spelled out, because Chapter 3 sets it beside the tool's default cascade
    height, which the prose writes as "eight".
    """
    lines.append("% --- the OOC clock target, and DD-023's URAM cascade on the worst path ---")
    periods = set()
    for dirname, suffix, _ in RUNS:
        run_dir = os.path.join(ROOT, "build", dirname)
        if suffix != "Board" and os.path.isdir(run_dir):
            period = parse_period(run_dir)
            if period is not None:
                periods.add(period)
    if len(periods) == 1:
        emit(lines, "ClkTarget", "{:.0f}".format(1000.0 / periods.pop()),
             "MHz, the out-of-context target every timing-closure run is constrained at")
    elif periods:
        lines.append("%% WARNING: the OOC runs have periods %s - \\thClkTarget not defined"
                     % sorted(periods))
    else:
        lines.append("% no OOC run found in build/ - \\thClkTarget not defined")

    counts = {}
    for dirname in URAM_PATH_RUNS:
        run_dir = os.path.join(ROOT, "build", dirname)
        if os.path.isdir(run_dir):
            tiles = worst_path_uram_tiles(run_dir)
            if tiles is not None:
                counts[dirname] = tiles
    values = set(counts.values())
    if len(values) == 1 and 0 < min(values) < len(SMALL_NUMBERS):
        emit(lines, "UramPathTiles", SMALL_NUMBERS[min(values)],
             "URAM288 tiles on the worst path of %d OOC runs (%s), DD-023"
             % (len(counts), ", ".join(sorted(counts))))
    elif counts:
        lines.append("%% WARNING: worst-path URAM288 tiles per run %s - \\thUramPathTiles not defined"
                     % counts)
    else:
        lines.append("% no timing_paths.rpt found in build/ - \\thUramPathTiles not defined")
    lines.append("")


RTL_AXI_TOP = os.path.join(ROOT, "hardware", "rtl", "top", "accel_axi.v")
RTL_WGT_DMA = os.path.join(ROOT, "hardware", "rtl", "axi", "wgt_dma.v")


def axi_macros(lines):
    """The weight DMA's AXI4 master, read from the RTL as the array sizes are.

    AxiBurstKB is the bytes of one full burst (AXI_DATA_W / 8 x MAX_BURST). The
    text says it is "exactly" the 4 KB page that the DMA splits at (wgt_dma.v's
    AXI_PAGE, the AXI4 rule), so it is withheld with a WARNING if the two differ.
    """
    with open(RTL_AXI_TOP, encoding="utf-8") as fh:
        rtl = fh.read()
    par = {}
    for name in ("AXI_DATA_W", "MAX_BURST", "MAX_OUTST"):
        m = re.search(r"parameter\s+%s\s*=\s*(\d+)" % name, rtl)
        par[name] = int(m.group(1)) if m else None
    with open(RTL_WGT_DMA, encoding="utf-8") as fh:
        m = re.search(r"localparam\s+AXI_PAGE\s*=\s*(\d+)", fh.read())
    page = int(m.group(1)) if m else None
    lines.append("% --- the weight DMA's AXI4 master, read from "
                 + os.path.relpath(RTL_AXI_TOP, ROOT).replace("\\", "/") + " ---")
    if None in par.values():
        lines.append("%% WARNING: AXI parameters not found %s - \\thAxi* not defined" % par)
        lines.append("")
        return
    emit(lines, "AxiDataW", par["AXI_DATA_W"], "bits, the DMA's AXI4 read data bus")
    emit(lines, "AxiMaxBurst", par["MAX_BURST"], "beats, the longest burst the DMA issues")
    if 0 < par["MAX_OUTST"] < len(SMALL_NUMBERS):
        emit(lines, "AxiOutst", SMALL_NUMBERS[par["MAX_OUTST"]],
             "MAX_OUTST, read bursts the DMA keeps outstanding")
    burst_bytes = par["AXI_DATA_W"] // 8 * par["MAX_BURST"]
    if page and burst_bytes == page and burst_bytes % 1024 == 0:
        emit(lines, "AxiBurstKB", burst_bytes // 1024,
             "KB, %d bytes x %d beats, = AXI_PAGE of wgt_dma.v"
             % (par["AXI_DATA_W"] // 8, par["MAX_BURST"]))
    else:
        lines.append("%% WARNING: a full burst is %d bytes but AXI_PAGE is %s - "
                     "\\thAxiBurstKB not defined" % (burst_bytes, page))
    lines.append("")


# The board build's PS configuration: the block design (requested and actual
# clocks) and the psu_init.tcl that Vivado generated from it (the register values).
BD_RUN = "bd_187p5_explore"
# The PL clock divisors whose frequencies Chapter 3 lists: 1500/10 ... 1500/6,
# i.e. 150 to 250 MHz, the achievable set make_bd.tcl measured by readback.
PL_GRID_DIVISORS = range(6, 11)


def _bd_value(text, key):
    m = re.search(r'"%s":\s*\{\s*"value":\s*"([^"]*)"' % key, text)
    return m.group(1) if m else None


def _psu_field(text, field):
    m = re.search(r"#\s*PSU_CRL_APB_%s\s+0x([0-9a-fA-F]+)" % field, text)
    return int(m.group(1), 16) if m else None


def ps_clock_macros(lines):
    """The A53 clock and the PL clock grid of the board design (Section 3.5.1).

    IopllMHz = PSS_REF_CLK x FBDIV / (2 if DIV2), from psu_init.tcl. The PL clock
    is IOPLL / (DIVISOR0 x DIVISOR1); the script checks that this equals the
    ACT_FREQMHZ the block design reports and that the source is the IOPLL, as
    the text says, and withholds the macros with a WARNING otherwise.
    """
    run_dir = os.path.join(ROOT, "build", BD_RUN)
    bd = glob.glob(os.path.join(run_dir, "proj", "*.srcs", "sources_1", "bd", "*", "*.bd"))
    psu = glob.glob(os.path.join(run_dir, "proj", "*.gen", "sources_1", "bd", "*", "ip",
                                 "*zynq_ps*", "psu_init.tcl"))
    lines.append("%% --- the PS clocks of the board design, build/%s ---" % BD_RUN)
    if len(bd) != 1 or len(psu) != 1:
        lines.append("%% build/%s: block design or psu_init.tcl not found - "
                     "\\thAcpuGHz, \\thIopllMHz, \\thPlGrid* not defined" % BD_RUN)
        lines.append("")
        return
    with open(bd[0], encoding="utf-8") as fh:
        bd_text = fh.read()
    with open(psu[0], encoding="utf-8", errors="replace") as fh:
        psu_text = fh.read()

    acpu = _bd_value(bd_text, "PSU__CRF_APB__ACPU_CTRL__ACT_FREQMHZ")
    if acpu is not None:
        emit(lines, "AcpuGHz", "{:g}".format(round(float(acpu) / 1000.0, 3)),
             "GHz, the Cortex-A53 clock (ACPU_CTRL ACT_FREQMHZ = %s)" % acpu)

    ref = _bd_value(bd_text, "PSU__PSS_REF_CLK__FREQMHZ")
    pl_act = _bd_value(bd_text, "PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ")
    pl_src = _bd_value(bd_text, "PSU__CRL_APB__PL0_REF_CTRL__SRCSEL")
    fbdiv = _psu_field(psu_text, "IOPLL_CTRL_FBDIV")
    div2 = _psu_field(psu_text, "IOPLL_CTRL_DIV2")
    d0 = _psu_field(psu_text, "PL0_REF_CTRL_DIVISOR0")
    d1 = _psu_field(psu_text, "PL0_REF_CTRL_DIVISOR1")
    if None in (ref, pl_act, pl_src, fbdiv, div2, d0, d1):
        lines.append("%% WARNING: PS clock settings incomplete (ref %s, PL0 %s from %s, "
                     "FBDIV %s, DIV2 %s, DIVISOR0 %s, DIVISOR1 %s) - \\thIopllMHz, "
                     "\\thPlGrid* not defined" % (ref, pl_act, pl_src, fbdiv, div2, d0, d1))
        lines.append("")
        return
    iopll = float(ref) * fbdiv / (2 if div2 else 1)
    pl_act = float(pl_act)
    grid = [iopll / k for k in PL_GRID_DIVISORS]
    if (pl_src != "IOPLL" or abs(iopll / (d0 * d1) - pl_act) > 0.01
            or d0 * d1 not in PL_GRID_DIVISORS):
        lines.append("%% WARNING: PL0 is %s MHz from %s, but IOPLL %.3f / (%d x %d) = %.3f "
                     "- \\thIopllMHz, \\thPlGrid* not defined"
                     % (pl_act, pl_src, iopll, d0, d1, iopll / (d0 * d1)))
        lines.append("")
        return

    def mhz(f):
        return "{:.1f}".format(f).rstrip("0").rstrip(".")

    asc = sorted(grid)
    emit(lines, "IopllMHz", mhz(iopll),
         "MHz, %s x FBDIV %d / %d (psu_init.tcl)" % (ref, fbdiv, 2 if div2 else 1))
    emit(lines, "PlGrid", ", ".join(mhz(f) for f in asc[:-1]) + " and " + mhz(asc[-1]),
         "MHz, IOPLL / %d ... %d; PL0 = IOPLL / (%d x %d) = %s, on the grid"
         % (PL_GRID_DIVISORS[-1], PL_GRID_DIVISORS[0], d0, d1, mhz(pl_act)))
    emit(lines, "PlGridLow", mhz(asc[0]), "MHz")
    emit(lines, "PlGridHigh", mhz(asc[-1]), "MHz")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", action="store_true", help="print instead of writing")
    args = ap.parse_args()

    lines = [
        "% Generated by scripts/thesis_numbers.py - DO NOT EDIT.",
        "% Regenerate with: make -C thesis numbers",
        "%% Repository commit: %s" % git_commit(),
        "%% Generated: %s" % datetime.date.today().isoformat(),
        "",
    ]
    network_macros(lines)
    accumulator_macros(lines)
    array_macros(lines)
    device_macros(lines)
    table_macros(lines)
    accuracy_macros(lines)
    run_macros(lines)
    target_macros(lines)
    axi_macros(lines)
    ps_clock_macros(lines)

    text = "\n".join(lines) + "\n"
    if args.stdout:
        sys.stdout.write(text)
        return

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    n = sum(1 for line in lines if line.startswith(r"\newcommand"))
    print("wrote %s (%d macros)" % (os.path.relpath(OUT, ROOT), n))


if __name__ == "__main__":
    main()
