"""Shared by prepare_edge.py (on the PC) and the edge-device runs (DD-036).

Only numpy and Pillow are imported here, so a Raspberry Pi runs it without
torch. Three things live here because the PC and the device must do them
identically:

  preprocess()      the evaluation transform of software/train/dataset.py
                    (Resize(256), CenterCrop(224), ToTensor, Normalize with the
                    ImageNet mean and std), rebuilt with Pillow and numpy.
                    prepare_edge.py compares it with torchvision on every test
                    image, and the manifest carries each tensor's hash, so a run
                    on the device proves it saw the tensors the PC saw;
  quantize_input()  export.quantize_input(): the C model's int8 input;
  metrics()         evaluate.py's metrics() and wilson(), copied because
                    evaluate.py imports torch. prepare_edge.py checks that the
                    copy gives the committed test reports back exactly.

The rest records the conditions of a run (board, OS, clocks, temperature,
throttling, software versions) and writes the reports.
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time

import numpy as np
import PIL
from PIL import Image

MANIFEST = "manifest.json"
SPLITS = ("gvlid_test", "pv_test")   # each scored on its own, never pooled (DD-037)
MIN_TIMED_RUNS = 500                 # DD-036: warm-up, then at least 500 timed runs
Z95 = 1.959964


# ----------------------------------------------------------------- hashing
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_list_sha256(names) -> str:
    """evaluate.py's file_list_sha256 over "<class>/<file name>" strings."""
    return sha256_bytes("\n".join(sorted(names)).encode())


# ----------------------------------------------------------- preprocessing
def load_image(path) -> Image.Image:
    """torchvision's default ImageFolder loader (pil_loader), unchanged."""
    with open(path, "rb") as fh:
        img = Image.open(fh)
        return img.convert("RGB")


def resize_short(img: Image.Image, size: int) -> Image.Image:
    """transforms.Resize(size) on a PIL image: the short side becomes `size`,
    the long side int(size * long / short), bilinear. An image already at that
    size is returned untouched, as torchvision returns it (every test image is
    256 x 256, so this is a no-op on all of them)."""
    w, h = img.size
    short, long_ = (w, h) if w <= h else (h, w)
    new_short, new_long = size, int(size * long_ / short)
    new_w, new_h = (new_short, new_long) if w <= h else (new_long, new_short)
    if (new_w, new_h) == (w, h):
        return img
    return img.resize((new_w, new_h), Image.BILINEAR)


def center_crop(arr: np.ndarray, size: int) -> np.ndarray:
    """transforms.CenterCrop(size) on an H x W x C array, same rounding."""
    h, w = arr.shape[:2]
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return arr[top:top + size, left:left + size]


def preprocess(img: Image.Image, img_size: int, mean, std) -> np.ndarray:
    """dataset._eval_tf on one image -> float32 (1, 3, S, S), C-contiguous.
    Same operations in the same float32 order as ToTensor (x / 255) and
    Normalize ((x - mean) / std), so the result is bit-identical, not close."""
    resize = int(round(img_size * 256 / 224))
    arr = np.asarray(resize_short(img, resize), dtype=np.uint8)
    arr = center_crop(arr, img_size)
    x = arr.astype(np.float32) / np.float32(255)
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def quantize_input(x: np.ndarray, s_in: float) -> np.ndarray:
    """export.quantize_input: clamp(rint(x / s_in), -128, 127) as int8, NCHW.
    x is float32 and s_in a plain Python float, so numpy divides in float32 as
    export.py does; a numpy float64 scale would divide in float64 and could
    round some pixel the other way."""
    assert x.dtype == np.float32 and type(s_in) is float, (x.dtype, type(s_in))
    return np.clip(np.rint(x / s_in), -128, 127).astype(np.int8)


def nhwc_bytes(q: np.ndarray) -> bytes:
    """int8 (1, C, H, W) -> the bytes the C model reads: NHWC, row-major."""
    return np.ascontiguousarray(q.transpose(0, 2, 3, 1)).tobytes()


# -------------------------------------------- metrics, as evaluate.py has them
def wilson(p, n, z=Z95):
    """95% Wilson score interval for a proportion p seen over n observations.
    Unlike p +/- 1.96 sigma it stays inside [0,1] and is not zero-width at p = 1."""
    if n == 0:
        return [float("nan"), float("nan")]
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def metrics(y_true, y_pred, classes, names, groups):
    n = len(classes)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    total, correct = int(cm.sum()), int(np.trace(cm))
    acc = correct / total
    per, f1s = {}, []
    for c in range(n):
        tp, support, predicted = int(cm[c, c]), int(cm[c].sum()), int(cm[:, c].sum())
        prec = tp / predicted if predicted else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per[classes[c]] = {"precision": prec, "recall": rec, "f1": f1, "support": support,
                           "groups": len({g for g, t in zip(groups, y_true) if t == c})}
    return {
        "accuracy": acc, "correct": correct, "images": total,
        "ci95_per_image": wilson(acc, total),
        "ci95_per_leaf": wilson(acc, len(set(groups))),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per,
        "confusion": cm.tolist(),   # rows = true class, columns = predicted
        "errors": [{"file": names[i], "true": classes[t], "pred": classes[p]}
                   for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p],
    }


def agreement(preds, ref, names):
    """How many predictions equal a reference platform's, and which differ."""
    differ = [names[i] for i, (a, b) in enumerate(zip(preds, ref)) if a != b]
    return {"agree": len(preds) - len(differ), "of": len(preds), "differ": differ}


# --------------------------------------------------------------- timings
def stats(ms) -> dict:
    """Median and p95 are what DD-036 reports; the rest shows the spread."""
    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "mean": float(a.mean()), "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def ms_since(t0_ns: int) -> float:
    return (time.perf_counter_ns() - t0_ns) / 1e6


# ------------------------------------------------------------ conditions
THROTTLE_BITS = {0: "under-voltage now", 1: "arm frequency capped now",
                 2: "throttled now", 3: "soft temperature limit now",
                 16: "under-voltage has occurred", 17: "arm frequency capping has occurred",
                 18: "throttling has occurred", 19: "soft temperature limit has occurred"}


def _read(path):
    try:
        with open(path, "rb") as fh:
            return fh.read().decode("utf-8", "replace").replace("\x00", "").strip()
    except OSError:
        return None


def run_text(*args):
    """stdout of a command, or None when it is missing or fails."""
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _vc(*args):
    """vcgencmd's answer after the '=' ("temp=45.2'C" -> "45.2'C"); None off a Pi."""
    out = run_text("vcgencmd", *args)
    return out.split("=", 1)[1] if out and "=" in out else out


def throttled():
    """vcgencmd get_throttled as (hex string, named flags); (None, []) off a Pi."""
    raw = _vc("get_throttled")
    if not raw:
        return None, []
    v = int(raw, 16)
    return raw, [name for bit, name in THROTTLE_BITS.items() if v >> bit & 1]


def governors() -> dict:
    out = {}
    for d in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*")):
        g = _read(os.path.join(d, "cpufreq", "scaling_governor"))
        if g is not None:
            out[os.path.basename(d)] = g
    return out


def governor_problem():
    """None when every CPU runs the performance governor (or there is no cpufreq)."""
    bad = {c: g for c, g in governors().items() if g != "performance"}
    if not bad:
        return None
    return (f"CPU governor is not 'performance' ({bad}). DD-036 fixes the clocks:\n"
            "    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")


def board_name():
    return _read("/proc/device-tree/model")


def platform_label():
    """rpi4 on a Raspberry Pi 4, else a file-name-safe host name."""
    b = board_name() or ""
    if "Raspberry Pi 4" in b:
        return "rpi4"
    if "Raspberry Pi 5" in b:
        return "rpi5"
    return re.sub(r"[^A-Za-z0-9_-]+", "-", platform.node() or "host").lower()


def _temp_c():
    t = _vc("measure_temp")                       # "45.2'C"
    if t:
        m = re.match(r"([-0-9.]+)", t)
        if m:
            return float(m.group(1))
    s = _read("/sys/class/thermal/thermal_zone0/temp")
    return int(s) / 1000.0 if s and s.lstrip("-").isdigit() else None


def conditions() -> dict:
    """What decides the numbers, read now. Fields that do not exist on this
    machine (vcgencmd off a Pi, /proc on Windows) are None."""
    osr = {}
    for line in (_read("/etc/os-release") or "").splitlines():
        k, _, v = line.partition("=")
        osr[k] = v.strip('"')
    cpuinfo = _read("/proc/cpuinfo") or ""
    rev = re.search(r"^Revision\s*:\s*(\S+)", cpuinfo, re.M)
    mem = re.search(r"^MemTotal:\s*(\d+) kB", _read("/proc/meminfo") or "", re.M)
    raw, flags = throttled()

    def khz(name):
        s = _read(f"/sys/devices/system/cpu/cpu0/cpufreq/{name}")
        return int(s) if s and s.isdigit() else None

    clock = _vc("measure_clock", "arm")           # "frequency(48)=1800457088" -> after '='
    return {
        "time": now_iso(),
        "host": platform.node(),
        "board": board_name(),
        "board_revision": rev.group(1) if rev else None,
        "os": osr.get("PRETTY_NAME") or platform.platform(),
        "os_image": _read("/etc/rpi-issue"),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "userland": run_text("dpkg", "--print-architecture"),
        "cpus": os.cpu_count(),
        "mem_total_kb": int(mem.group(1)) if mem else None,
        "governor": governors() or None,
        "cpu0_khz": {"cur": khz("scaling_cur_freq"), "min": khz("scaling_min_freq"),
                     "max": khz("scaling_max_freq")},
        "arm_clock_hz": int(clock) if clock and clock.isdigit() else None,
        "arm_freq_config_mhz": _vc("get_config", "arm_freq"),
        "temp_c": _temp_c(),
        "throttled": raw,
        "throttled_flags": flags,
        "firmware": run_text("vcgencmd", "version"),
        "loadavg": _read("/proc/loadavg"),
    }


def versions() -> dict:
    v = {"python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__}
    try:
        import onnxruntime
        v["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        v["onnxruntime"] = None
    return v


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


# -------------------------------------------------------- bundle and reports
def load_manifest(bundle) -> dict:
    with open(os.path.join(bundle, MANIFEST), encoding="utf-8") as fh:
        return json.load(fh)


def verify_files(bundle, man, prefixes) -> list:
    """Files under the given bundle prefixes whose hash differs from the
    manifest's (or that are missing). An empty list means all are intact."""
    bad = []
    for rel, sha in man["files"].items():
        if not rel.startswith(tuple(prefixes)):
            continue
        p = os.path.join(bundle, *rel.split("/"))
        if not os.path.exists(p):
            bad.append(f"missing: {rel}")
        elif sha256_file(p) != sha:
            bad.append(f"changed: {rel}")
    return bad


def ckpt_stem(man) -> str:
    """mobilenetv2_grape_pv_gvlid: reports are named after their checkpoint,
    as software/runs/ names the test reports."""
    return os.path.splitext(os.path.basename(man["ckpt"]))[0]


def select_images(man, split, limit=0):
    rows = [e for e in man["images"] if e["split"] == split]
    return rows[:limit] if limit else rows


def _dumps(obj, level=0, indent=2):
    """json with lists of plain numbers kept on one line (timings, logits,
    confusion rows), so a report stays readable and diffs stay small."""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(str(k))}: {_dumps(v, level + 1, indent)}"
                 for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)):
        if not obj:
            return "[]"
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            return "[" + ", ".join(json.dumps(x) for x in obj) + "]"
        items = [inner + _dumps(x, level + 1, indent) for x in obj]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(obj)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_dumps(obj) + "\n")


def ask_watts(prompt):
    """A meter reading typed in at the moment it is read; Enter skips it."""
    while True:
        s = input(prompt).strip().replace(",", ".")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            print("  a number in watts, e.g. 3.4 (or Enter to skip)")


def power_phase(seconds, start, is_running, finish, idle_seconds=30, settle=30):
    """The wall-plug meter, idle and under load (DD-036; one meter for every board).

    start() begins a steady inference loop that runs for `seconds`;
    is_running() says whether it still does; finish() waits for it and returns
    (timed runs, elapsed seconds). Each reading is typed in when the meter is
    read, so it lands in the report and is never copied by hand afterwards.
    A load reading typed after the loop has ended is discarded, since by then
    the meter shows an idle board."""
    meter = input("wall-plug meter, make and model as printed on it (Enter to skip): ").strip()
    print(f"\nPOWER 1/2 - IDLE: nothing runs for {idle_seconds} s, then read the meter.")
    time.sleep(idle_seconds)
    idle_w = ask_watts("  meter reading now, IDLE (W): ")
    print(f"\nPOWER 2/2 - LOAD: inference runs for {seconds} s. Read the meter after "
          f"{settle} s, when asked, and type it in before the {seconds} s are up.")
    start()
    time.sleep(settle)
    load_w = ask_watts("  meter reading now, UNDER LOAD (W): ")
    late = not is_running()
    if late and load_w is not None:
        print("  the load had already ended when the reading was typed: reading discarded")
        load_w = None
    runs, elapsed = finish()
    per_s = runs / elapsed if elapsed > 0 else float("nan")
    out = {"meter": meter or None,
           "source": "wall-plug meter, read by eye and typed in during the run",
           "idle_w": idle_w, "idle_seconds": idle_seconds,
           "load_w": load_w, "load_seconds": elapsed, "load_runs": runs,
           "load_reading_discarded_late": late,
           "inferences_per_s": per_s}
    if load_w is not None and per_s > 0:
        out["mj_per_inference_board"] = load_w / per_s * 1000.0
        if idle_w is not None:
            out["mj_per_inference_above_idle"] = (load_w - idle_w) / per_s * 1000.0
    return out
