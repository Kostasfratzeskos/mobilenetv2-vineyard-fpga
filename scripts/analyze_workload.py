#!/usr/bin/env python3
"""analyze_workload.py - recompute every architectural number from the manifest.

The roofline inputs and the sizing of every engine (DD-013 to DD-016) come from
here. Shapes are replayed from software/export/manifest.json, so if the network
is retrained or re-exported the numbers follow automatically. Only the design
constants below are typed in.

The cycle counts are a MODEL of the three convolution engines. They leave out
the pipeline drains, the residual adds, the pooling and the weight load, so the
modelled total (890,173 cycles) is 6.5% under the 952,062 that accel_tb measures.
Quote the measured count as the result, and this model for comparing options.

Since 2026-12-15 the constants are those of the built design: 187.5 MHz, one MAC
per DSP48E2 (int8 packing was never implemented, DD-018) and an eight-channel
stem. The DD entries and docs/controller_design.md keep the figures they were
decided with: 250 MHz, two MACs per DSP, and in DD-014 a one-channel stem.

Usage:
    python scripts/analyze_workload.py            # all sections
    python scripts/analyze_workload.py roofline   # one section
    python scripts/analyze_workload.py sweep depthwise

Sections: roofline | sweep | tail | depthwise | stem | requant
"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "software", "export", "manifest.json")

# --- design constants (TM, TN, TC, TS: hardware/rtl/control/accel_top.v) -----
CLK = 187.5e6        # Hz, the clock of the board build (bd_187p5_explore)
DSP_TOTAL = 1728     # DSP48E2 on the XCZU7EV
TM, TN = 32, 16      # DD-013
P = TM * TN          # MAC/cycle of the pointwise array
TC = 16              # DD-014, depthwise channels per cycle
TS = 8               # DD-016, stem output channels per cycle
DW_TAPS = 3 * 3      # multipliers per depthwise channel
STEM_TAPS = 3 * 3 * 3    # multipliers per stem output channel
INPUT_BYTES = 3 * 224 * 224


def load_ops():
    """Replay the network and return (pointwise, depthwise, stem, totals).

    Spatial dims are not in the manifest, so they are derived by walking the ops
    in order from the 224x224x3 input - exactly what the controller will do.
    """
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)

    h = w = 224
    c = 3
    pw, dw, stem = [], [], None
    macs = {"pointwise": 0, "depthwise": 0, "stem": 0, "other": 0}
    wbytes = {"pointwise": 0, "depthwise": 0, "stem": 0, "other": 0}
    bias_bytes = 0

    for op in manifest["ops"]:
        kind = op["kind"]
        if kind == "conv":
            oc, ic_g, kh, kw = op["weight_shape"]
            s = op["stride"][0]
            p = op["padding"][0]
            oh = (h + 2 * p - kh) // s + 1
            ow = (w + 2 * p - kw) // s + 1
            n_mac = oh * ow * oc * ic_g * kh * kw
            n_w = oc * ic_g * kh * kw

            if op["groups"] > 1:
                key = "depthwise"
                dw.append((op["name"], h, w, oh, ow, oc))
            elif kh == 1:
                key = "pointwise"
                pw.append((op["name"], oh, ow, c, oc))
            else:
                key = "stem"
                stem = (op["name"], h, w, oh, ow, oc)

            macs[key] += n_mac
            wbytes[key] += n_w
            bias_bytes += oc * 4
            h, w, c = oh, ow, oc

        elif kind == "gap":
            macs["other"] += c * h * w
            h = w = 1

        elif kind == "linear":
            oc, ic = op["weight_shape"][:2]
            macs["other"] += oc * ic
            wbytes["other"] += oc * ic
            bias_bytes += oc * 4
            # the classifier is a 1x1x1280 -> 4 dot product: it runs on the array too
            pw.append((op["name"], 1, 1, ic, oc))
            c = oc

    return manifest, pw, dw, stem, macs, wbytes, bias_bytes


def pw_cycles(oh, ow, ic, oc, tm, tn):
    """Cycle model of the output-stationary pointwise array (section 5)."""
    return oh * ow * math.ceil(oc / tm) * math.ceil(ic / tn)


def dw_cycles(dw, tc):
    """Cycles of all the depthwise layers with tc channels in parallel.

    Driven by the INPUT pixels, not the output ones: a line-buffer window
    generator must consume every input pixel to slide the window, even at stride
    2 where only every other window is emitted. Four depthwise layers are stride
    2, so the input grid is 4x the output grid there. The first version of this
    model used output pixels and came out 1.63x optimistic overall (DD-014).
    """
    return sum(math.ceil(oc / tc) * ih * iw for _, ih, iw, oh, ow, oc in dw)


def stem_cycles(stem, ts):
    """Cycles of the stem with ts output channels in parallel (DD-016).

    The image and its virtual edge stream in at one pixel per cycle, and each
    window needs ceil(OC/ts) cycles of compute. One of them overlaps the input
    stream; the others stall it. DD-016 quotes 401,408 cycles for ts=1, which is
    the compute alone; with the input stream it is 439,489.

    The built stem_feeder stalls for all ceil(OC/ts) cycles, not one fewer, so
    it takes 100,801 cycles at ts=8 where this model gives 88,257.
    """
    _, ih, iw, oh, ow, oc = stem
    return (ih + 1) * (iw + 1) + oh * ow * (math.ceil(oc / ts) - 1)


# --- sections ---------------------------------------------------------------
def sec_roofline(macs, wbytes, bias_bytes):
    total_mac = sum(macs.values())
    total_w = sum(wbytes.values())
    print("== roofline inputs (section 3) ==")
    print(f"  workload        : {total_mac:,} MACs ({total_mac/1e6:.1f} M)")
    print(f"  weights         : {total_w:,} B int8 ({total_w/1e6:.2f} MB)")
    print(f"  bias            : {bias_bytes:,} B int32 ({bias_bytes/1e6:.2f} MB)")
    print(f"  peak, whole chip: {DSP_TOTAL*CLK/1e9:.0f} GMAC/s at {CLK/1e6:g} MHz, 1 MAC/DSP")
    print(f"  peak, the array : {P*CLK/1e9:.0f} GMAC/s")

    print("\n  workload split:")
    for key in ("pointwise", "depthwise", "stem", "other"):
        share = 100 * macs[key] / total_mac
        wshare = 100 * wbytes[key] / total_w
        print(f"    {key:<10} {macs[key]:>13,} MACs  {share:5.1f}%   "
              f"{wbytes[key]:>9,} B  {wshare:5.1f}%")

    traffic = total_w + bias_bytes + INPUT_BYTES
    intensity = total_mac / traffic
    print(f"\n  DRAM traffic    : {traffic/1e6:.2f} MB (weights + bias + input)")
    print(f"  intensity       : {intensity:.0f} MAC/byte")
    for bw in (12e9, 19e9):
        ridge = DSP_TOTAL * CLK / bw     # the whole chip: the harder test
        verdict = "compute-bound" if intensity > ridge else "MEMORY-BOUND"
        print(f"  ridge @{bw/1e9:5.0f} GB/s: {ridge:5.0f} MAC/byte  -> {verdict}")


def sec_sweep(pw):
    print(f"== Tm/Tn sweep at constant P={P} (section 5, DD-013) ==")
    useful = sum(oh * ow * ic * oc for _, oh, ow, ic, oc in pw)
    configs = [(8, 64), (16, 32), (32, 16), (64, 8)]
    print(f"  {'Tm x Tn':>10} {'util':>8} {'cycles':>10} {f'ms@{CLK/1e6:g}MHz':>11}")
    for tm, tn in configs:
        cyc = sum(pw_cycles(oh, ow, ic, oc, tm, tn) for _, oh, ow, ic, oc in pw)
        mark = "  <-- DD-013" if (tm, tn) == (TM, TN) else ""
        print(f"  {f'{tm} x {tn}':>10} {100*useful/(P*cyc):7.1f}% {cyc:>10,} "
              f"{1e3*cyc/CLK:>11.2f}{mark}")


def sec_tail(pw):
    print(f"== where the tail-padding goes at Tm={TM}, Tn={TN} (section 5) ==")
    rows = []
    for name, oh, ow, ic, oc in pw:
        cyc = pw_cycles(oh, ow, ic, oc, TM, TN)
        rows.append((name, cyc, cyc - oh * ow * ic * oc / P, oc, ic))
    total = sum(r[1] for r in rows)
    waste = sum(r[2] for r in rows)
    print(f"  {total:,} cycles, {waste:,.0f} wasted ({100*waste/total:.1f}%)\n")
    print(f"  {'layer':<24}{'cycles':>10}{'wasted':>10}{'share':>8}  cause")
    for name, cyc, w, oc, ic in sorted(rows, key=lambda r: -r[2])[:6]:
        why = []
        if oc % TM:
            why.append(f"OC={oc}->{math.ceil(oc/TM)*TM}")
        if ic % TN:
            why.append(f"IC={ic}->{math.ceil(ic/TN)*TN}")
        print(f"  {name:<24}{cyc:>10,}{w:>10,.0f}{100*w/waste:>7.1f}%  "
              f"{', '.join(why) or '-'}")


def sec_depthwise(pw, dw, stem):
    """Depthwise cost with Tc channels in parallel, the other engines as built."""
    print(f"== depthwise cost, with the stem at Ts={TS} (section 6, DD-014) ==")
    pw_c = sum(pw_cycles(oh, ow, ic, oc, TM, TN) for _, oh, ow, ic, oc in pw)
    stem_c = stem_cycles(stem, TS)
    print(f"  {'Tc':>4} {'DSPs':>6} {'dw ms':>8} {'total ms':>10}"
          f" {'fps':>7} {'dw share':>10}")
    for tc in (1, 8, 16, 32):
        dw_c = dw_cycles(dw, tc)
        total = pw_c + dw_c + stem_c
        mark = "  <-- DD-014" if tc == TC else ""
        print(f"  {tc:>4} {tc*DW_TAPS:>6} {1e3*dw_c/CLK:>8.2f}"
              f" {1e3*total/CLK:>10.2f} {CLK/total:>7.0f}"
              f" {100*dw_c/total:>9.0f}%{mark}")
    print("  (modelled, not measured: see the module docstring)")
    print("")
    dw_c = dw_cycles(dw, TC)
    total = pw_c + dw_c + stem_c
    print(f"  where the time goes at Tc={TC}, Ts={TS}:")
    for label, cyc in (("pointwise", pw_c), ("depthwise", dw_c),
                       ("stem", stem_c), ("total", total)):
        print(f"    {label:<10}{cyc:>9,} cycles {1e3*cyc/CLK:>6.2f} ms"
              f" {100*cyc/total:>6.1f}%")
    print("")
    print("  stride-2 depthwise layers (input grid 4x the output grid):")
    for name, ih, iw, oh, ow, oc in dw:
        if ih != oh:
            print(f"    {name:<24} {ih}x{iw} -> {oh}x{ow}, C={oc}")


def sec_stem(pw, dw, stem):
    """Stem cost with Ts output channels in parallel, the other engines as built.

    Past the point where ceil(OC/Ts) equals the input cycles per window, the
    input stream is the limit and more lanes buy almost nothing.
    """
    print(f"== stem cost, with the depthwise at Tc={TC} (DD-016) ==")
    name, ih, iw, oh, ow, oc = stem
    other = (sum(pw_cycles(h, w, ic, c, TM, TN) for _, h, w, ic, c in pw)
             + dw_cycles(dw, TC))
    base = stem_cycles(stem, 1)
    stream = (ih + 1) * (iw + 1)
    print(f"  {name}: {stream:,} input cycles / {oh*ow:,} windows"
          f" = {stream/(oh*ow):.1f} per window\n")
    print(f"  {'Ts':>4} {'DSPs':>6} {'cyc/win':>8} {'cycles':>9} {'stem ms':>8}"
          f" {'total ms':>10} {'fps':>5} {'stem share':>11} {'speedup':>8}")
    for ts in (1, 2, 4, 8, 16, 32):
        cyc = stem_cycles(stem, ts)
        total = other + cyc
        mark = "  <-- DD-016" if ts == TS else ""
        print(f"  {ts:>4} {ts*STEM_TAPS:>6} {math.ceil(oc/ts):>8} {cyc:>9,}"
              f" {1e3*cyc/CLK:>8.2f} {1e3*total/CLK:>10.2f} {CLK/total:>5.0f}"
              f" {100*cyc/total:>10.0f}% {base/cyc:>7.1f}x{mark}")
    print("  (modelled, not measured: see the module docstring)")


def sec_requant(pw):
    """How many parallel requantize units does the drain need?

    The array finishes TM accumulators every n_ic cycles. A shadow register
    lets the drain overlap the next dot product, so with R units an output
    tile costs max(n_ic, ceil(TM/R)) cycles instead of n_ic. Layers with a
    small n_ic are the ones that stall.
    """
    print("== requantize parallelism (build plan #4) ==")
    base = sum(pw_cycles(oh, ow, ic, oc, TM, TN) for _, oh, ow, ic, oc in pw)
    print(f"  no-drain baseline: {base:,} cycles = {1e3*base/CLK:.2f} ms")
    print("")
    print(f"  {'R':>3} {'DSPs':>6} {'drain':>7} {'cycles':>11}"
          f" {'vs base':>9} {'ms':>7} {'layers hit':>11}")
    for r in (1, 2, 4, 8, 16, 32):
        drain = math.ceil(TM / r)
        tot = 0
        hit = 0
        for _, oh, ow, ic, oc in pw:
            nic = math.ceil(ic / TN)
            noc = math.ceil(oc / TM)
            tot += oh * ow * noc * max(nic, drain)
            if drain > nic:
                hit += 1
        over = 100 * (tot / base - 1)
        print(f"  {r:>3} {2*r:>6} {drain:>7} {tot:>11,} {over:>8.1f}%"
              f" {1e3*tot/CLK:>7.2f} {hit:>7}/{len(pw)}")
    print("")
    print(f"  (each unit is a 26x32 multiply -> 2 DSP48E2; the array is {P})")


SECTIONS = {
    "roofline": lambda ctx: sec_roofline(ctx["macs"], ctx["wbytes"], ctx["bias"]),
    "sweep": lambda ctx: sec_sweep(ctx["pw"]),
    "tail": lambda ctx: sec_tail(ctx["pw"]),
    "depthwise": lambda ctx: sec_depthwise(ctx["pw"], ctx["dw"], ctx["stem"]),
    "stem": lambda ctx: sec_stem(ctx["pw"], ctx["dw"], ctx["stem"]),
    "requant": lambda ctx: sec_requant(ctx["pw"]),
}


def main():
    if not os.path.exists(MANIFEST):
        sys.exit(f"manifest not found: {MANIFEST}\nRun software/train/export.py first.")

    _, pw, dw, stem, macs, wbytes, bias = load_ops()
    ctx = {"pw": pw, "dw": dw, "stem": stem,
           "macs": macs, "wbytes": wbytes, "bias": bias}

    wanted = sys.argv[1:] or list(SECTIONS)
    for name in wanted:
        if name not in SECTIONS:
            sys.exit(f"unknown section '{name}'. choose from: {', '.join(SECTIONS)}")
    for i, name in enumerate(wanted):
        if i:
            print()
        SECTIONS[name](ctx)


if __name__ == "__main__":
    main()
