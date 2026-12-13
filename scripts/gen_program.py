#!/usr/bin/env python3
"""gen_program.py - turn manifest.json into the accelerator's program.

Build plan #6. The top sequencer of docs/controller_design.md executes one
instruction per op, so this is the compiler: it replays the network, allocates
every feature map a place in the on-chip activation pool, and emits the
instruction stream plus a human-readable listing.

Three things it produces, in order of how much they matter:

  1. THE ALLOCATION, and its peak. Every tensor gets a static address, computed
     from real lifetimes, and the script proves no two live tensors overlap. The
     peak it reports is the actual size the pool has to be - the number
     controller_design.md section 4 estimates.
  2. The listing, which is what you read when the hardware disagrees with the
     C model.
  3. The instruction hex for $readmemh into the sequencer's program memory.

Two semantic points that fall out of reading the C reference model:

  * `save` MOVES NO DATA. run_inference() keeps every layer's output alive and
    residual_add reads the producing layer's buffer directly, so in hardware a
    save is purely a lifetime annotation: it tells the allocator "this tensor
    must survive until the matching res_add". It costs zero cycles and emits no
    instruction.
  * The stem's input is NOT in the pool. 224x224x3 stored as 32-channel entries
    would waste 91% of 1.53 MB; the image lives in its own 147 KB region that
    the PS fills, and only the stem reads it.

Usage:
    python scripts/gen_program.py                 # listing + allocation report
    python scripts/gen_program.py --emit          # also write the hex + listing
    python scripts/gen_program.py --pool 65536    # check against a pool size
"""
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "software", "export", "manifest.json")
OUT_DIR = os.path.join(ROOT, "software", "export")
#  NOT image_1: that set has no ckpt_sha256 (it predates the field and the
#  2026-07 retrain), so the check in emit_tb_include cannot verify it and now
#  refuses it. gvlid_healthy_0002 is the first GVLiD test photograph of the
#  healthy class (DD-036, DD-037: the golden sets are held-out images of the
#  deployed model), and it is the set the RTL testbenches compare against -
#  lin_datapath_tb's expected logits are its logits.
DEFAULT_GOLDEN_DIR = os.path.join(ROOT, "software", "golden", "gvlid_healthy_0002")
TB_INCLUDE = os.path.join(ROOT, "hardware", "tb", "program_ops.svh")
TB_SCALARS = os.path.join(ROOT, "hardware", "tb", "model_scalars.svh")

# --- datapath constants (keep in sync with the RTL parameters) ---------------
TM = 32          # pointwise lanes / channels per pool entry
TN = 16          # pointwise taps per cycle
TC = 16          # depthwise channels in parallel
POOL_TM = 32     # channels per activation-pool entry
ENTRY_BYTES = POOL_TM

# --- the sequencer's instruction ceiling, checked at BUILD time (T-1) --------
#  Mirrors top_seq's PGA_W / PROG_DEPTH. This is a real ceiling that the
#  hardware crosses SILENTLY: fetch_addr is {pc, fw}, three bits of word index
#  and PGA_W-3 of instruction index, so instruction MAX_INSTR fetches
#  instruction 0's words and executes it. There is no wraparound symptom - the
#  run completes and the answer is wrong.
#
#  This network has exactly 64 instructions, which is exactly the ceiling, so
#  one added layer or one debug op crosses it. The RTL now refuses an
#  out-of-range n_instr at S_IDLE and ties PGA_W to PROG_DEPTH at elaboration,
#  but this is the check that matters: it fires when the program is COMPILED,
#  before anyone has spent a simulation or a synthesis run on it.
PGA_W        = 9                                 # top_seq program address width
PROG_DEPTH   = 1 << PGA_W                        # 512 words
WORDS_PER_OP = 8
MAX_INSTR    = PROG_DEPTH // WORDS_PER_OP        # 64

# --- the pointwise weight buffer's depth, checked at BUILD time (C-6) --------
#  Mirrors pw_feeder's WA_W / wgt_buffer's DEPTH. pw_feeder's w_addr walks
#  0 .. n_oc*n_ic-1 in WA_W bits, so a layer needing more entries WRAPS and
#  re-reads the start of its own weight rectangle - plausible numbers, wrong
#  weights, no symptom.
#
#  No live overflow today: the worst layer is features.18.0 at 40*20 = 800 of
#  1024 (78%). The margin is small for a reason worth knowing - the classifier
#  needs only 1*80 = 80 entries because this model has FOUR classes. A stock
#  1000-class head is ceil(1000/32) * ceil(1280/16) = 32*80 = 2560, which would
#  read the wrong weights for two thirds of the layer.
PW_WA_W   = 10                                   # pw_feeder weight address width
PW_WDEPTH = 1 << PW_WA_W                         # 1024 entries

# --- opcodes (mirror the sequencer's localparams) ----------------------------
OP_STEM   = 0x1
OP_PW     = 0x2
OP_DW     = 0x3
OP_RES    = 0x4
OP_GAP    = 0x5
OP_LINEAR = 0x6

OPNAME = {OP_STEM: "STEM", OP_PW: "PW", OP_DW: "DW",
          OP_RES: "RES_ADD", OP_GAP: "GAP", OP_LINEAR: "LINEAR"}


def entries(h, w, c):
    """Pool entries a HxWxC tensor occupies (POOL_TM channels per entry)."""
    return h * w * math.ceil(c / POOL_TM)


def build_ops(manifest):
    """Replay the manifest into a list of instruction dicts plus tensor info.

    Returns (ops, tensors) where each op records which tensor it reads and
    which it defines, and `save` is folded into the lifetime of the tensor it
    marks rather than becoming an op of its own.
    """
    ops = []
    tensors = {}          # id -> dict(h, w, c, entries, def_op, last_use)
    h = w = 224
    c = 3
    cur = None            # id of the tensor holding the running activation
    saved = None          # id of the tensor the pending res_add will read
    next_id = 0

    def new_tensor(th, tw, tc, def_op):
        nonlocal next_id
        tid = next_id
        next_id += 1
        tensors[tid] = dict(h=th, w=tw, c=tc, entries=entries(th, tw, tc),
                            def_op=def_op, last_use=def_op, addr=None)
        return tid

    for op in manifest["ops"]:
        kind = op["kind"]

        if kind == "save":
            # no data movement: just keep `cur` alive until the res_add
            saved = cur
            continue

        idx = len(ops)

        if kind == "conv":
            oc, ic_g, kh, kw = op["weight_shape"]
            s = op["stride"][0]
            p = op["padding"][0]
            oh = (h + 2 * p - kh) // s + 1
            ow = (w + 2 * p - kw) // s + 1

            if op["groups"] > 1:
                opcode = OP_DW
            elif kh == 1:
                opcode = OP_PW
            else:
                opcode = OP_STEM

            inp = cur                      # None for the stem: image region
            out = new_tensor(oh, ow, oc, idx)
            wbytes = oc * ic_g * kh * kw

            ops.append(dict(
                idx=idx, opcode=opcode, name=op["name"],
                img_h=h, img_w=w, out_h=oh, out_w=ow, in_c=c, out_c=oc,
                stride2=(s == 2), act=1 if op["relu6"] else 0,
                qmax=op.get("relu6_qmax", 0) or 0,
                n_pix=oh * ow,
                n_oc=math.ceil(oc / TM), n_ic=math.ceil(c / TN),
                n_grp=math.ceil(oc / TC),
                n_ent_in=math.ceil(c / POOL_TM),
                n_ent_out=math.ceil(oc / POOL_TM),
                t_in=inp, t_saved=None, t_out=out,
                wbytes=wbytes, pchan=oc,
                files=op["files"], pconst=None))
            if inp is not None:
                tensors[inp]["last_use"] = idx
            cur = out
            h, w, c = oh, ow, oc

        elif kind == "res_add":
            #  L-13 / DD-025: the residual rescale must not exceed 1.
            #
            #  The three models disagree on the INTERMEDIATE clamp, not just the
            #  final one. Python's requantize_arr returns the raw shifted value
            #  (export.py:101) and only clamps after the add; the C model and the
            #  RTL both clamp the rescaled skip branch to int8 first, because in
            #  hardware that value comes out of the shared out_stage as int8 and
            #  is written to the pool as int8 - there is no wider intermediate to
            #  add. Worked example, saved rescaling to 200 with target -100:
            #  Python gives clamp_i8(100) = 100, the C and the RTL give
            #  clamp_i8(200) - 100 = 27.
            #
            #  That is unreachable exactly while M = m0 * 2**-shift <= 1, because
            #  then |res| <= 127 and the intermediate clamp never fires. Every
            #  res_add in the current manifest satisfies it - worst is
            #  features.10.add at M = 0.909 - but that is a property of THIS
            #  checkpoint's scales (M <= 1 means S_saved <= S_out), not of the
            #  architecture. A retrain could break it, and the symptom would be
            #  the RTL disagreeing with Python while still matching the
            #  C-validated goldens - i.e. silent.
            #
            #  Checked HERE, at build time, rather than in simulation: this must
            #  fail before the hardware is ever programmed, not only if a test
            #  vector happens to reach it.
            _res_M = op["m0"] / float(2 ** op["shift"])
            assert _res_M <= 1.0, (
                "res_add %s has rescale M = %.6f > 1 (m0=%d, shift=%d). "
                "The RTL and C clamp the rescaled skip branch to int8 before the "
                "add and Python does not, so they only agree while M <= 1. "
                "At M > 1 the hardware diverges from the Python reference "
                "SILENTLY - see DD-025." % (op["name"], _res_M, op["m0"], op["shift"]))

            out = new_tensor(h, w, c, idx)
            ops.append(dict(
                idx=idx, opcode=OP_RES, name=op["name"],
                img_h=h, img_w=w, out_h=h, out_w=w, in_c=c, out_c=c,
                stride2=False, act=0, qmax=0,
                n_pix=h * w, n_oc=math.ceil(c / TM), n_ic=math.ceil(c / TN),
                n_grp=math.ceil(c / TC),
                n_ent_in=math.ceil(c / POOL_TM),
                n_ent_out=math.ceil(c / POOL_TM),
                t_in=cur, t_saved=saved, t_out=out,
                # pchan is the channel count, NOT zero. The rescale of the skip
                # branch runs on the shared out_stage, which reads (bias, m0,
                # shift) out of the parameter banks like any other op - it just
                # happens to want the same triple in every channel. Leaving
                # pchan at 0 made top_seq take its `no_load` path and never ask
                # the DMA for them, so the banks still held the PREVIOUS layer's
                # scales.
                wbytes=0, pchan=c,
                files=None, pconst=(0, op["m0"], op["shift"])))
            tensors[cur]["last_use"] = idx
            if saved is not None:
                tensors[saved]["last_use"] = idx
            saved = None
            cur = out

        elif kind == "gap":
            out = new_tensor(1, 1, c, idx)
            ops.append(dict(
                idx=idx, opcode=OP_GAP, name="avgpool",
                img_h=h, img_w=w, out_h=1, out_w=1, in_c=c, out_c=c,
                stride2=False, act=0, qmax=0,
                # n_pix is how many spatial positions the FEEDER walks, which
                # for every other op is the output pixel count. Global pooling
                # is the one op that consumes more positions than it produces:
                # gap_feeder accumulates over h*w inputs to emit one. Emitting
                # the output count here (1) made it average a single pixel.
                n_pix=h * w, n_oc=math.ceil(c / TM), n_ic=math.ceil(c / TN),
                n_grp=math.ceil(c / TC),
                n_ent_in=math.ceil(c / POOL_TM),
                n_ent_out=math.ceil(c / POOL_TM),
                t_in=cur, t_saved=None, t_out=out,
                wbytes=0, pchan=c,
                files=None, pconst=(0, op["m0"], op["shift"])))
            tensors[cur]["last_use"] = idx
            cur = out
            h = w = 1

        elif kind == "linear":
            oc, ic = op["weight_shape"][:2]
            out = new_tensor(1, 1, oc, idx)
            ops.append(dict(
                idx=idx, opcode=OP_LINEAR, name=op["name"],
                img_h=1, img_w=1, out_h=1, out_w=1, in_c=ic, out_c=oc,
                stride2=False, act=0, qmax=0,
                n_pix=1, n_oc=math.ceil(oc / TM), n_ic=math.ceil(ic / TN),
                n_grp=math.ceil(oc / TC),
                n_ent_in=math.ceil(ic / POOL_TM),
                n_ent_out=math.ceil(oc / POOL_TM),
                t_in=cur, t_saved=None, t_out=out,
                wbytes=oc * ic, pchan=oc,
                files=op["files"], pconst=None))
            tensors[cur]["last_use"] = idx
            cur = out
            c = oc

    return ops, tensors


def allocate(ops, tensors):
    """Static first-fit allocation over the activation pool, in entries.

    A tensor is live from the op that defines it through its last use, so the
    inputs of the current op are still live when its output is placed - which is
    what stops an output overwriting an input it is still reading.
    """
    free = [(0, None)]        # list of (start, end) with None = unbounded
    live = []                 # list of tensor ids

    def intervals():
        return sorted((tensors[t]["addr"], tensors[t]["addr"] + tensors[t]["entries"])
                      for t in live)

    peak = 0
    for op in ops:
        # retire everything whose last use is behind us
        live[:] = [t for t in live if tensors[t]["last_use"] >= op["idx"]]

        out = op["t_out"]
        need = tensors[out]["entries"]

        # first fit in the gaps between live tensors
        addr = 0
        for lo, hi in intervals():
            if addr + need <= lo:
                break
            addr = max(addr, hi)
        tensors[out]["addr"] = addr
        live.append(out)
        peak = max(peak, addr + need)

    return peak


def verify(ops, tensors):
    """Every pair of tensors live at the same time must not overlap."""
    errs = []
    for op in ops:
        at = [t for t, v in tensors.items()
              if v["def_op"] <= op["idx"] <= v["last_use"]]
        for i, a in enumerate(at):
            for b in at[i + 1:]:
                a0, a1 = tensors[a]["addr"], tensors[a]["addr"] + tensors[a]["entries"]
                b0, b1 = tensors[b]["addr"], tensors[b]["addr"] + tensors[b]["entries"]
                if a0 < b1 and b0 < a1:
                    errs.append(f"op {op['idx']} ({op['name']}): tensors {a} and {b} overlap "
                                f"[{a0},{a1}) vs [{b0},{b1})")
        # an op must never write where it reads
        for src in (op["t_in"], op["t_saved"]):
            if src is None or src == op["t_out"]:
                continue
            s0, s1 = tensors[src]["addr"], tensors[src]["addr"] + tensors[src]["entries"]
            d0, d1 = tensors[op["t_out"]]["addr"], tensors[op["t_out"]]["addr"] + tensors[op["t_out"]]["entries"]
            if s0 < d1 and d0 < s1:
                errs.append(f"op {op['idx']} ({op['name']}): output overlaps its own input")
    return errs


# --- the instruction word ----------------------------------------------------
#  8 x 32-bit words. Density is irrelevant here - 74 ops is 2.4 KB either way -
#  so the layout is chosen to be readable in a hex dump and trivial to slice in
#  the RTL. Keep this table and the sequencer's field extraction in step.
#
#   w0  [3:0] opcode  [11:4] img_w  [19:12] img_h  [20] stride2  [21] act
#       [31:24] relu6_qmax
#   w1  [15:0] n_pix  [23:16] n_oc  [31:24] n_ic
#           n_pix = spatial positions the feeder WALKS: the output pixel
#           count for every op except GAP, which walks its input.
#   w2  [7:0]  n_grp  [15:8] n_ent_in  [23:16] n_ent_out
#   w3  [15:0] base_in   [31:16] base_out
#   w4  [15:0] base_saved
#   w5  [23:0] wgt_off      (byte offset into the weight blob)
#   w6  [19:0] wgt_bytes
#   w7  [15:0] pchan        (channels of per-channel parameters to load)
def encode(op, tensors):
    def addr(t):
        return 0 if t is None else tensors[t]["addr"]
    w = [0] * 8
    w[0] = ((op["opcode"] & 0xF)
            | ((op["img_w"] & 0xFF) << 4)
            | ((op["img_h"] & 0xFF) << 12)
            | ((1 if op["stride2"] else 0) << 20)
            | ((op["act"] & 1) << 21)
            | ((op["qmax"] & 0xFF) << 24))
    w[1] = ((op["n_pix"] & 0xFFFF)
            | ((op["n_oc"] & 0xFF) << 16)
            | ((op["n_ic"] & 0xFF) << 24))
    w[2] = ((op["n_grp"] & 0xFF)
            | ((op["n_ent_in"] & 0xFF) << 8)
            | ((op["n_ent_out"] & 0xFF) << 16))
    w[3] = (addr(op["t_in"]) & 0xFFFF) | ((addr(op["t_out"]) & 0xFFFF) << 16)
    w[4] = addr(op["t_saved"]) & 0xFFFF
    w[5] = op.get("wgt_off", 0) & 0xFFFFFF
    w[6] = op["wbytes"] & 0xFFFFF
    w[7] = op["pchan"] & 0xFFFF
    return w


# --- the two blobs the DMA reads --------------------------------------------
#  The sequencer hands the DMA (wgt_off, wgt_bytes, pchan) per op, so:
#
#    weights.hex   RANDOM access. wgt_off is a byte offset into this file and
#                  wgt_bytes is the length, both already in the instruction.
#    params_*.hex  SEQUENTIAL. There is no parameter offset in the instruction
#                  and there does not need to be: ops execute in program order,
#                  so the DMA keeps a running index and advances it by
#                  ceil(pchan/TM)*TM triples per op. Reset it on `start`.
#
#  The padding to a multiple of TM is IN the blob rather than left to the DMA.
#  A parameter entry covers TM consecutive channels and the banks are read a
#  whole tile at a time, so channels past pchan would otherwise be read as X -
#  and X survives being multiplied by the next layer's zero weights, which is
#  what the tail contract relies on being harmless. Zeros there make it so.
def read_lines(name):
    with open(os.path.join(OUT_DIR, name), encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def emit_blobs(ops):
    wbytes_seen = 0
    wlines = []
    b_lines, m0_lines, sh_lines = [], [], []
    problems = []

    for op in ops:
        # ---- weights -------------------------------------------------
        if op["wbytes"]:
            w = read_lines(op["files"]["w"])
            if len(w) != op["wbytes"]:
                problems.append(
                    f"op {op['idx']} ({op['name']}): {op['files']['w']} has "
                    f"{len(w)} bytes, instruction says {op['wbytes']}")
            if op["wgt_off"] != wbytes_seen:
                problems.append(
                    f"op {op['idx']} ({op['name']}): wgt_off {op['wgt_off']} "
                    f"but blob is at {wbytes_seen}")
            wlines.extend(w)
            wbytes_seen += len(w)

        # ---- parameters, padded to a whole tile ----------------------
        npad = math.ceil(op["pchan"] / TM) * TM if op["pchan"] else 0
        if npad == 0:
            continue
        if op["pconst"] is not None:
            bias, m0, sh = op["pconst"]
            b_lines .extend([f"{bias & 0xFFFFFFFF:08x}"] * npad)
            m0_lines.extend([f"{m0 & 0xFFFFFFFF:08x}"]   * npad)
            sh_lines.extend([f"{sh & 0xFF:02x}"]         * npad)
        else:
            bb = read_lines(op["files"]["b"])
            mm = read_lines(op["files"]["m0"])
            ss = read_lines(op["files"]["shift"])
            if not (len(bb) == len(mm) == len(ss) == op["pchan"]):
                problems.append(
                    f"op {op['idx']} ({op['name']}): parameter files are "
                    f"{len(bb)}/{len(mm)}/{len(ss)} long, pchan is {op['pchan']}")
            for ch in range(npad):
                inside = ch < len(bb)
                b_lines .append(bb[ch] if inside else "00000000")
                m0_lines.append(mm[ch] if inside else "00000000")
                sh_lines.append(ss[ch] if inside else "00")

    return wlines, b_lines, m0_lines, sh_lines, problems


# --- the quantisation constants, for the firmware ---------------------------
#  firmware/src/preproc.c turns a 256x256 RGB image into the int8 tensor the
#  accelerator expects. The constants it needs - the crop size, the ImageNet
#  mean and std, and the input scale - all live in manifest.json, and a second
#  hand-written copy in a C header is exactly the drift DD-030 is about. So the
#  header is GENERATED here, from the manifest, in the same run as everything
#  else.
#
#  ---- what the front end actually is, measured -------------------------
#
#  predict.py's pipeline is Resize(256) -> CenterCrop(224) -> ToTensor ->
#  Normalize. For THIS dataset all 13,089 images are already 256x256, so
#  Resize(256) is the identity and CenterCrop(224) is an integer crop at offset
#  16. There is NO resampling in the pipeline at all - which is why the front end
#  can be bit-exact in C without reimplementing Pillow's antialiased resampler,
#  and it was worth checking rather than assuming: the alternative would have
#  been a bounded-difference claim instead of an exact one.
#
#  Verified: crop + normalise + quantise reproduces all five golden
#  000_input.hex files bit-exactly from their source JPEGs, so the C front end
#  has the same reference the hardware's 6,895,780-element check starts from.
#
#  The rounding is round-half-to-EVEN (numpy rint / torch.round), which is C's
#  lrint() in the default mode. For THESE constants the distinction is
#  unreachable - all 768 (channel, byte) pairs were enumerated and the nearest
#  approach to a .5 tie is 6.4e-05 - but firmware/src/preproc.c uses lrint
#  anyway, so that it stays correct if the model is requantised.
def emit_quant_header(man, path):
    size  = int(man["img_size"])
    mean  = man["norm_mean"]
    std   = man["norm_std"]
    scale = float(man["input_scale"])
    classes = man["classes"]

    #  The source images are 256x256 and the crop is centred, so the offset is
    #  fixed here rather than computed on the board from a size it cannot know.
    src = 256
    off = (src - size) // 2

    L = []
    L.append("/* GENERATED by scripts/gen_program.py --emit -- DO NOT EDIT */")
    L.append("/*")
    L.append(" *  The preprocessing constants, from software/export/manifest.json.")
    L.append(" *")
    L.append(" *  manifest input_quant:")
    L.append(" *    %s" % man.get("input_quant", "(not recorded)"))
    L.append(" *")
    L.append(" *  Generated rather than written by hand because a second copy of a")
    L.append(" *  scale is how a deployed input tensor ends up silently different")
    L.append(" *  from the one the golden vectors were made with.")
    L.append(" *")
    L.append(" *  checkpoint %s" % man.get("ckpt_sha256", "?"))
    L.append(" */")
    L.append("#ifndef QUANT_PARAMS_H")
    L.append("#define QUANT_PARAMS_H")
    L.append("")
    L.append("#define QP_SRC_SIZE      %-6s /* the source images are square */"
             % ("%du" % src))
    L.append("#define QP_CROP_SIZE     %-6s /* CenterCrop                   */"
             % ("%du" % size))
    L.append("#define QP_CROP_OFFSET   %-6s /* (src - crop) / 2             */"
             % ("%du" % off))
    L.append("#define QP_CHANNELS      3u     /* RGB, HWC interleaved         */")
    L.append("")
    L.append("/*  Doubles, not floats: the reference arithmetic is float64 and the")
    L.append(" *  A53 has hardware double, so there is nothing to gain by risking a")
    L.append(" *  different answer on a value near a rounding boundary. */")
    L.append("#define QP_INPUT_SCALE   %.17g" % scale)
    L.append("")
    L.append("#define QP_MEAN_0        %.17g" % mean[0])
    L.append("#define QP_MEAN_1        %.17g" % mean[1])
    L.append("#define QP_MEAN_2        %.17g" % mean[2])
    L.append("#define QP_STD_0         %.17g" % std[0])
    L.append("#define QP_STD_1         %.17g" % std[1])
    L.append("#define QP_STD_2         %.17g" % std[2])
    L.append("")
    L.append("#define QP_N_CLASSES     %du" % len(classes))
    L.append("#define QP_CLASS_NAMES { %s }"
             % ", ".join('"%s"' % c for c in classes))
    L.append("")
    L.append("/*  What one step of the int16 logits is worth (DD-011). Not used by")
    L.append(" *  the arithmetic - the argmax needs no scale - only to show a")
    L.append(" *  softmax next to the class, which firmware/linux/src/ui.c does. */")
    L.append("#define QP_LOGIT_SCALE   %.17g" % float(man["s_logit"]))
    L.append("")
    L.append("#endif /* QUANT_PARAMS_H */")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return len(L)


# --- the same blobs, packed for the PS --------------------------------------
#  The .hex files are what the SIMULATION reads: $readmemh wants one value per
#  line of ASCII. The PS wants the opposite - bytes it can fread straight into
#  DDR and hand the accelerator a pointer to - and the difference is not small:
#  8.8 MB of ASCII against 2.6 MB of data, plus 2.2 million lines of parsing on
#  an A53 at boot for no benefit.
#
#  ---- why this is not the thing DD-030 warned about ---------------------
#
#  DD-030 rejected a packed parameter format because it would have been a FOURTH
#  hand-maintained encoding of numbers that export.py already wrote and this
#  script already validated. These files are the opposite: they are derived HERE,
#  in the same run, from the same lists that produce the .hex, and checked
#  against them before being written. There is no second source of truth to keep
#  in step - if the .hex is right the .bin is right, by construction.
#
#  That is also why they are written by --emit rather than a separate flag. A
#  flag you can forget is a way for the two to diverge.
#
#  ---- the layout the DMA and the CSR expect -----------------------------
#
#    weights.bin        one byte per weight, in blob order. ld_off indexes it.
#    params_b.bin       int32 LITTLE-ENDIAN per channel
#    params_m0.bin      int32 little-endian per channel
#    params_shift.bin   one byte per channel
#    program.bin        uint32 little-endian per instruction word
#
#  Little-endian throughout, which is what an ARM memcpy of a uint32 array
#  produces and what hardware/tb/axi_ddr_model.svh models for the parameter
#  blob - so the PS-side layout and the simulated one are the same statement.
def emit_bins(wlines, b_lines, m0_lines, sh_lines, prog_words):
    """Pack the blobs the PS loads. Returns [(name, bytes)] and any problems."""
    problems = []

    def bytes_from_hex1(lines, what):
        out = bytearray()
        for i, ln in enumerate(lines):
            v = int(ln, 16)
            if not 0 <= v <= 0xFF:
                problems.append(f"{what} line {i}: {ln} is not one byte")
                v &= 0xFF
            out.append(v)
        return bytes(out)

    def bytes_from_hex4(lines, what):
        out = bytearray()
        for i, ln in enumerate(lines):
            v = int(ln, 16) & 0xFFFFFFFF
            out += v.to_bytes(4, "little")
        if len(out) != 4 * len(lines):
            problems.append(f"{what}: packed {len(out)} bytes for {len(lines)} words")
        return bytes(out)

    blobs = [
        ("weights.bin",      bytes_from_hex1(wlines,   "weights")),
        ("params_b.bin",     bytes_from_hex4(b_lines,  "params_b")),
        ("params_m0.bin",    bytes_from_hex4(m0_lines, "params_m0")),
        ("params_shift.bin", bytes_from_hex1(sh_lines, "params_shift")),
        ("program.bin",      bytes_from_hex4(prog_words, "program")),
    ]

    #  Round-trip every one of them back to the text the simulation reads. This
    #  is the check that makes the .bin a derivation rather than a second
    #  encoding: if it ever stops matching, this fails at generation time rather
    #  than as a wrong answer on a board.
    for (name, blob), lines, width in (
            (blobs[0], wlines,     1),
            (blobs[1], b_lines,    4),
            (blobs[2], m0_lines,   4),
            (blobs[3], sh_lines,   1),
            (blobs[4], prog_words, 4)):
        if len(blob) != width * len(lines):
            problems.append(f"{name}: {len(blob)} bytes for {len(lines)} values "
                            f"of {width}")
            continue
        for i, ln in enumerate(lines):
            got = int.from_bytes(blob[i*width:(i+1)*width], "little")
            if got != (int(ln, 16) & ((1 << (8*width)) - 1)):
                problems.append(f"{name} value {i}: packed 0x{got:x}, "
                                f"hex says {ln}")
                break

    return blobs, problems


# --- the testbench's view of the program ------------------------------------
#  accel_tb walks all 64 ops and compares each against its golden vector. It
#  needs two things per op that the instruction word does not carry: the exact
#  output geometry in ELEMENTS (the instruction has tile counts) and which
#  golden file to compare against. Both are generated here rather than typed
#  into the testbench, because a hand-written table is a second source of truth
#  that silently stops matching the first one.
#
#  The golden file comes from golden_manifest.json, matched BY NAME, and the
#  shape it declares is cross-checked against the shape this compiler derived
#  independently by replaying the network. If those two ever disagree the build
#  stops - that disagreement would mean the RTL is being compared against the
#  wrong tensor, which is the one failure mode a bit-exact check cannot see.
def emit_tb_include(ops, golden_dir, manifest):
    with open(os.path.join(golden_dir, "golden_manifest.json"), encoding="utf-8") as fh:
        gm = json.load(fh)
    by_name = {f["name"]: f for f in gm["files"]}

    # The golden set and the weights must come from the SAME checkpoint. They
    # did not once: the model was retrained five weeks after software/export/
    # was committed, and regenerating the export alone moved the weights to the
    # new checkpoint while the goldens stayed on the old one. That showed up as
    # 4.4 million mismatches starting at op 0 - a diagnosis that cost an
    # afternoon, and which this one comparison would have made instant.
    ck_gold = gm.get("ckpt_sha256")
    ck_wgt  = manifest.get("ckpt_sha256")
    if ck_gold and ck_wgt and ck_gold != ck_wgt:
        sys.exit(
            f"CHECKPOINT MISMATCH - the golden set and the weights are from "
            f"different models:\n"
            f"  {os.path.relpath(golden_dir, ROOT)}: {ck_gold[:16]}...\n"
            f"  software/export/manifest.json:      {ck_wgt[:16]}...\n"
            f"Re-run export.py with --image to regenerate this golden set.")
    # ...and a MISSING sha is the same risk, not a lesser one. This used to be a
    # printed note, which left the guard above with a hole exactly where it was
    # needed: software/golden/image_1 has no ckpt_sha256 at all, because it was
    # exported before this field existed - i.e. before the retrain described
    # above - and it was also this script's DEFAULT golden set. So the check that
    # was added after losing an afternoon could be walked straight past by
    # running the script with no arguments. Verified: the C model scores 1/66
    # layers against image_1 and 66/66 against every golden set that carries a
    # sha. An unverifiable golden set is not usable evidence.
    if not (ck_gold and ck_wgt):
        sys.exit(
            f"UNVERIFIABLE GOLDEN SET - no ckpt_sha256 to compare:\n"
            f"  {os.path.relpath(golden_dir, ROOT)}: "
            f"{(ck_gold[:16] + '...') if ck_gold else 'MISSING'}\n"
            f"  software/export/manifest.json:      "
            f"{(ck_wgt[:16] + '...') if ck_wgt else 'MISSING'}\n"
            f"A golden set without a checkpoint hash predates the guard that "
            f"catches stale goldens, so it cannot be shown to match these "
            f"weights. Re-run export.py with --image to regenerate it.")

    # the whole-tensor goldens the testbench loads directly, not per op
    g_input = by_name.get("input")
    if g_input is None:
        sys.exit(f"golden set {golden_dir} has no 'input' entry")
    g_logits = None

    rows, problems = [], []
    for op in ops:
        g = by_name.get(op["name"])
        split = False
        if g is None:
            # the classifier's golden is split into int32 accumulators and the
            # int16 logits; the logits are what the hardware emits
            g = by_name.get(op["name"] + ".logits_int16")
            split = True
            if g is not None:
                g_logits = g
        if g is None:
            problems.append(f"op {op['idx']} ({op['name']}): no golden vector")
            continue
        if not split and g["seq"] != op["idx"] + 1:
            problems.append(
                f"op {op['idx']} ({op['name']}): golden seq {g['seq']}, "
                f"expected {op['idx'] + 1}")
        if not split:
            shape = g["shape"]           # [1, C, H, W] or [1, C]
            gc = shape[1]
            gh = shape[2] if len(shape) > 2 else 1
            gw = shape[3] if len(shape) > 3 else 1
            if (gc, gh, gw) != (op["out_c"], op["out_h"], op["out_w"]):
                problems.append(
                    f"op {op['idx']} ({op['name']}): golden is "
                    f"{gc}x{gh}x{gw}, compiler says "
                    f"{op['out_c']}x{op['out_h']}x{op['out_w']}")
        rows.append((op, g["file"]))

    if problems:
        print()
        print(f"GOLDEN TABLE INVALID - {len(problems)} problems:")
        for e in problems[:10]:
            print("  " + e)
        sys.exit(1)

    # the testbench runs from sim/xsim_<module>/, two levels below the root
    grel = os.path.relpath(golden_dir, ROOT).replace(os.sep, "/")
    gpath = f"../../{grel}"

    L = []
    L.append("// GENERATED by scripts/gen_program.py --emit -- DO NOT EDIT")
    L.append("// Per-op geometry and golden vectors for accel_tb.")
    L.append("//")
    L.append(f"// golden set : {grel}")
    L.append(f"// image      : {os.path.basename(gm.get('image', '?'))}")
    L.append(f"// predicted  : {gm.get('predicted_class', '?')}  "
             f"logits {gm.get('logits_int16', '?')}")
    L.append(f"// checkpoint : {ck_gold or 'unknown'}")
    L.append("//")
    L.append("// Include this INSIDE the module, after gold_mem is declared:")
    L.append("//     `include \"program_ops.svh\"")
    L.append("// then call load_op_table once before using the arrays.")
    L.append("")
    L.append(f"localparam integer N_PROG_OPS = {len(rows)};")
    L.append("")
    # The expected answer, from the golden set rather than typed into the
    # testbench - a hardcoded "class 1 = esca" survived a change of image and
    # reported the WRONG class as the failure.
    logits = gm.get("logits_int16") or []
    argmax = max(range(len(logits)), key=lambda i: logits[i]) if logits else 0
    L.append(f"localparam integer GOLDEN_ARGMAX = {argmax};")
    L.append(f'localparam string  GOLDEN_CLASS  = "{gm.get("predicted_class", "?")}";')
    L.append("")
    for nm in ("OP_OPCODE", "OP_OC", "OP_IC", "OP_OH", "OP_OW"):
        L.append(f"integer {nm} [0:N_PROG_OPS-1];")
    L.append("")
    L.append("task automatic load_op_table;")
    L.append("    begin")
    for op, _ in rows:
        L.append(f"        OP_OPCODE[{op['idx']}]={op['opcode']}; "
                 f"OP_OC[{op['idx']}]={op['out_c']}; "
                 f"OP_IC[{op['idx']}]={op['in_c']}; "
                 f"OP_OH[{op['idx']}]={op['out_h']}; "
                 f"OP_OW[{op['idx']}]={op['out_w']};"
                 f"  // {OPNAME[op['opcode']]} {op['name']}")
    L.append("    end")
    L.append("endtask")
    L.append("")
    L.append("// $readmemh needs a literal, so this is a case rather than a string array.")
    L.append("task automatic load_golden(input integer k);")
    L.append("    begin")
    L.append("        case (k)")
    for op, fname in rows:
        L.append(f'        {op["idx"]}: $readmemh("{gpath}/{fname}", gold_mem);')
    L.append("        default: $display(\"  [ERR] no golden vector for op %0d\", k);")
    L.append("        endcase")
    L.append("    end")
    L.append("endtask")
    L.append("")
    # The input image and the final logits belong to the same golden set as the
    # per-op vectors, so they are emitted here too rather than typed into the
    # testbench. Tasks, not string parameters, because $readmemh wants a literal.
    L.append("// The input image and the expected logits, from the same golden set.")
    L.append("task automatic load_input;")
    L.append(f'    $readmemh("{gpath}/{g_input["file"]}", img_mem);')
    L.append("endtask")
    L.append("")
    L.append("task automatic load_gold_logits;")
    if g_logits is None:
        L.append('    $display("  [ERR] golden set has no int16 logits");')
    else:
        L.append(f'    $readmemh("{gpath}/{g_logits["file"]}", gold_log);')
    L.append("endtask")
    L.append("")

    with open(TB_INCLUDE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print(f"wrote {TB_INCLUDE} ({len(rows)} ops)")


def emit_tb_scalars(manifest):
    """The per-tensor requantize scalars, for the layer testbenches that drive one.

    The res_add and gap rescales live in manifest.json itself, not in a .hex the
    testbenches can $readmemh, so four of them carried the numbers typed in:
    avgpool_layer_tb and gap_datapath_tb the avgpool m0, res_datapath_tb and
    residual_layer_tb the features.3.add m0. The leaf-split redeploy (DD-036)
    changed both, and three of the four failed with the RTL unchanged and
    accel_tb still bit-exact (the fourth had stopped on a file lock first) -
    DD-019's lesson once more, in a testbench. Generated here, in the
    same run as the weights and from the same manifest, they cannot drift.
    """
    def ident(name):
        return "".join(ch if ch.isalnum() else "_" for ch in name).upper()

    L = [
        "// GENERATED by scripts/gen_program.py --emit -- DO NOT EDIT",
        "// The per-tensor requantize scalars of every res_add and gap op, from",
        "// software/export/manifest.json, for the layer testbenches that drive one.",
        "//",
        f"// checkpoint : {manifest.get('ckpt_sha256')}",
        "//",
        "// Include this INSIDE the module:",
        '//     `include "model_scalars.svh"',
        "",
    ]
    n = 0
    for op in manifest["ops"]:
        if op["kind"] not in ("res_add", "gap"):
            continue
        m0, shift = int(op["m0"]), int(op["shift"])
        assert 0 < m0 < (1 << 31) and 0 < shift < 64, (op["name"], m0, shift)
        L.append(f"localparam integer MS_{ident(op['name'])}_M0    = {m0};")
        L.append(f"localparam integer MS_{ident(op['name'])}_SHIFT = {shift};")
        n += 1
    L.append("")
    with open(TB_SCALARS, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print(f"wrote {TB_SCALARS} ({n} ops)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit", action="store_true", help="write program.hex and program.txt")
    ap.add_argument("--pool", type=int, default=None, help="pool size in entries to check against")
    ap.add_argument("--golden-dir", default=DEFAULT_GOLDEN_DIR,
                    help="golden set the testbench compares against "
                         "(default: software/golden/image_1)")
    args = ap.parse_args()

    if not os.path.isdir(args.golden_dir):
        sys.exit(f"golden dir not found: {args.golden_dir}")

    if not os.path.exists(MANIFEST):
        sys.exit(f"manifest not found: {MANIFEST}")
    with open(MANIFEST, encoding="utf-8") as fh:
        manifest = json.load(fh)

    ops, tensors = build_ops(manifest)

    # weight blob offsets, in manifest order
    off = 0
    for op in ops:
        op["wgt_off"] = off
        off += op["wbytes"]
    wgt_total = off

    peak = allocate(ops, tensors)
    errs = verify(ops, tensors)

    # ---- T-1: the program must fit the sequencer's instruction ceiling ----
    #  Before any listing, because a program that cannot be fetched is not worth
    #  reporting an allocation for.
    if len(ops) > MAX_INSTR:
        sys.exit(
            f"PROGRAM TOO LONG - {len(ops)} instructions, the sequencer can "
            f"fetch {MAX_INSTR}.\n"
            f"  top_seq's fetch_addr is {{pc, fw}} with PGA_W={PGA_W}, so "
            f"instruction {MAX_INSTR} would fetch instruction 0's words and\n"
            f"  execute it. The run would COMPLETE and the answer would be "
            f"wrong.\n"
            f"  Fix: raise PGA_W and PROG_DEPTH together in accel_top.v and "
            f"top_seq.v, and here.")

    # ---- C-6: every pointwise layer must fit the weight buffer ------------
    too_big = [(o, o["n_oc"] * o["n_ic"]) for o in ops
               if o["opcode"] in (OP_PW, OP_LINEAR)
               and o["n_oc"] * o["n_ic"] > PW_WDEPTH]
    if too_big:
        msg = [f"WEIGHT BUFFER TOO SMALL - {len(too_big)} layer(s) need more than "
               f"{PW_WDEPTH} entries:"]
        for o, need in too_big:
            msg.append(f"  {o['name']}: n_oc={o['n_oc']} x n_ic={o['n_ic']} = {need} "
                       f"entries ({o['in_c']} -> {o['out_c']} channels)")
        msg.append(f"  pw_feeder's w_addr is {PW_WA_W} bits, so it would WRAP and "
                   f"re-read the start of the rectangle.")
        msg.append(f"  Fix: raise PW_WDEPTH/PW_WA_W together in accel_top.v, and here.")
        sys.exit("\n".join(msg))

    # ---- listing ----------------------------------------------------------
    lines = []
    lines.append(f"{'#':>3} {'op':<8} {'name':<24} {'out':>14} "
                 f"{'in@':>7} {'out@':>7} {'sv@':>7} {'ent':>7}")
    lines.append("-" * 96)
    for op in ops:
        t = tensors[op["t_out"]]
        ia = "-" if op["t_in"] is None else str(tensors[op["t_in"]]["addr"])
        sa = "-" if op["t_saved"] is None else str(tensors[op["t_saved"]]["addr"])
        lines.append(f"{op['idx']:>3} {OPNAME[op['opcode']]:<8} {op['name']:<24} "
                     f"{f'{op['out_h']}x{op['out_w']}x{op['out_c']}':>14} "
                     f"{ia:>7} {t['addr']:>7} {sa:>7} {t['entries']:>7}")
    listing = "\n".join(lines)

    print(listing)
    print()
    print(f"instructions        : {len(ops)}  "
          f"({sum(1 for o in ops if o['opcode']==OP_PW)} PW, "
          f"{sum(1 for o in ops if o['opcode']==OP_DW)} DW, "
          f"{sum(1 for o in ops if o['opcode']==OP_STEM)} STEM, "
          f"{sum(1 for o in ops if o['opcode']==OP_RES)} RES, "
          f"{sum(1 for o in ops if o['opcode']==OP_GAP)} GAP, "
          f"{sum(1 for o in ops if o['opcode']==OP_LINEAR)} LINEAR)")
    print(f"save ops folded away: {sum(1 for o in manifest['ops'] if o['kind']=='save')}"
          "  (lifetime only, no data movement, no instruction)")
    # Print the ceiling even when it is met, so it is a number someone sees
    # rather than a check that is only ever silent (T-1).
    print(f"sequencer ceiling   : {len(ops)}/{MAX_INSTR} instructions "
          f"({MAX_INSTR - len(ops)} spare, PGA_W={PGA_W})")
    # Same reasoning: print the weight-buffer headroom even when it is met, so
    # the 78% is a number someone sees rather than a check that is only silent.
    wmax = max((o["n_oc"] * o["n_ic"], o["name"]) for o in ops
               if o["opcode"] in (OP_PW, OP_LINEAR))
    print(f"weight buffer       : {wmax[0]}/{PW_WDEPTH} entries worst case "
          f"({100.0*wmax[0]/PW_WDEPTH:.0f}%, {wmax[1]}, WA_W={PW_WA_W})")
    print(f"weight blob         : {wgt_total:,} B ({wgt_total/1e6:.2f} MB)")
    print(f"program memory      : {len(ops)*32:,} B")
    print()
    print(f"ACTIVATION POOL PEAK: {peak:,} entries x {ENTRY_BYTES} B "
          f"= {peak*ENTRY_BYTES/1024/1024:.2f} MB")
    print(f"  largest single tensor: "
          f"{max(t['entries'] for t in tensors.values()):,} entries "
          f"= {max(t['entries'] for t in tensors.values())*ENTRY_BYTES/1024/1024:.2f} MB")
    print(f"  stem input (separate): {224*224*3:,} B = {224*224*3/1024:.0f} KB")

    if args.pool:
        ok = "OK" if peak <= args.pool else "TOO SMALL"
        print(f"  against --pool {args.pool:,} entries: {ok}")

    print()
    if errs:
        print(f"ALLOCATION INVALID - {len(errs)} problems:")
        for e in errs[:10]:
            print("  " + e)
        sys.exit(1)
    print(f"allocation verified: no two simultaneously live tensors overlap, "
          f"and no op writes where it reads ({len(tensors)} tensors)")

    if args.emit:
        hexpath = os.path.join(OUT_DIR, "program.hex")
        txtpath = os.path.join(OUT_DIR, "program.txt")
        with open(hexpath, "w", encoding="utf-8") as fh:
            for op in ops:
                for word in encode(op, tensors):
                    fh.write(f"{word:08x}\n")
        with open(txtpath, "w", encoding="utf-8") as fh:
            fh.write(listing + "\n")
        print(f"wrote {hexpath} ({len(ops)*8} words)")
        print(f"wrote {txtpath}")

        wlines, b_lines, m0_lines, sh_lines, problems = emit_blobs(ops)
        if problems:
            print()
            print(f"BLOBS INVALID - {len(problems)} problems:")
            for e in problems[:10]:
                print("  " + e)
            sys.exit(1)
        for name, lines in (("weights.hex",      wlines),
                            ("params_b.hex",     b_lines),
                            ("params_m0.hex",    m0_lines),
                            ("params_shift.hex", sh_lines)):
            path = os.path.join(OUT_DIR, name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            print(f"wrote {path} ({len(lines):,} lines)")

        # ---- and the same data packed for the PS (firmware/) -------------
        #  Re-encoded from the same ops/tensors the .hex was written from, so
        #  the two cannot disagree about the program either.
        prog_words = [f"{w:08x}" for op in ops for w in encode(op, tensors)]
        bins, bin_problems = emit_bins(wlines, b_lines, m0_lines, sh_lines,
                                       prog_words)
        if bin_problems:
            print()
            print(f"PACKED BLOBS INVALID - {len(bin_problems)} problems:")
            for e in bin_problems[:10]:
                print("  " + e)
            sys.exit(1)
        print()
        total = 0
        for name, blob in bins:
            path = os.path.join(OUT_DIR, name)
            with open(path, "wb") as fh:
                fh.write(blob)
            total += len(blob)
            print(f"wrote {path} ({len(blob):,} bytes)")
        print(f"  packed total {total:,} bytes "
              f"- what the PS copies to DDR (firmware/README.md)")

        qh = os.path.join(os.path.dirname(os.path.dirname(
                 os.path.abspath(__file__))), "firmware", "include",
                 "quant_params.h")
        n = emit_quant_header(manifest, qh)
        print(f"wrote {qh} ({n} lines)")

        emit_tb_include(ops, args.golden_dir, manifest)
        emit_tb_scalars(manifest)


if __name__ == "__main__":
    main()
