"""Clean GVLiD and split it train/val/test by look-alike GROUP, at 256x256.

GVLiD (Mendeley Data wkymf8bhcg, v5, CC BY 4.0) holds 3,477 field photographs of
grape leaves in the same four classes as PlantVillage. As downloaded it cannot be
split file by file:

  copies       1,068 files are byte-identical to another file. Black rot has 808
               files but only 99 distinct ones (black rot001..008 are one photo).
  two labels   182 photographs sit in two class folders, 178 of them in both
               esca and leaf blight. Neither label can be trusted, so every copy
               is dropped. Relabelling is for someone who can judge symptoms.
  bursts       healthy was shot in bursts: consecutive healthy files are often
               the same leaf a step away.
  metadata     metadata.json contradicts the folders for 1,344 images. Nothing
               here reads it; the folders are the labels.

(Measured on the archive on 2026-11-27 and 2026-11-30. This script is the record:
quote its printout and <dst>/prepare_gvlid.json, not those notes.)

So, as resplit_dataset.py does for PlantVillage (DD-034), the unit of splitting is
not the file:

  1. Fingerprint every file: the MD5 of its bytes, and a 64-bit difference hash
     (dHash) of a 64x64 greyscale copy under all 8 rotations and flips. The
     distance between two files is the fewest differing bits over the 8.
  2. SAME PHOTOGRAPH: identical bytes, or at most SAME_PHOTO_BITS apart. Pairs at
     1-4 bits were checked by eye and are one photograph re-saved, rotated or
     flipped; at 5-8 bits most are different photos. A photograph found in two
     class folders is dropped, all its copies (dropped.csv). Otherwise one file
     is kept, the one with the lowest file number.
  3. SPLIT GROUP: photographs at most LOOKALIKE_BITS apart, or with consecutive
     file numbers in one folder and at most BURST_BITS apart, go to the same
     split, and so does anything joined to them through a chain of such pairs.
       - 10 bits: groups stay small at that threshold, so they don't chain
         across the dataset (the script prints the largest: 4 photographs on
         2026-11-30).
       - consecutive and 16 bits: in healthy, 16.3% of consecutive pairs are
         within 16 bits, against 0.5% of random pairs; at 17-20 bits the rates
         are 8.7% and 7.0%, which is chance (measured 2026-11-30). The diseased
         classes show no such excess.
  4. 70/15/15 within each class, seed 42, whole groups only. The groups are
     shuffled, then fill test, then val, then train, each up to its share of the
     class's photographs. A group that spans two classes (photographs alike but
     not the same) is split as a unit in a stratum of its own.
  5. Every kept photograph is resized to 256x256 with Image.resize(BILINEAR) and
     saved as PNG. On a square photo that is exactly torchvision's Resize(256),
     the resize camfront.c reproduces on the board. Afterwards Resize(256) does
     nothing and CenterCrop(224) is an integer crop: the only input
     gen_preproc_vectors.py and preproc_rgb accept. Checked for every image as it
     is written: dataset.py's eval transform gives the PNG exactly the tensor it
     gives the original JPEG. PNG, because a second JPEG pass changes pixels.
     (Training changes in one way: RandomResizedCrop now crops from 256 pixels,
     not 1080, as it always has for PlantVillage.)
  6. Folders take the checkpoint's class names, which ImageFolder sorts into
     Black Rot, ESCA, Healthy, Leaf Blight (= QP_CLASS_NAMES). Files are named
     gvlid_<class>_<NNNN>.png: they can't collide with PlantVillage names when the
     two sets are merged, and a golden set made from one (export.py names a set
     after its image) reads like the existing ones, e.g. gvlid_healthy_0412.

Writes <dst>/{train,val,test}/<class>/*.png and
  split.csv            split, class, file, group: the columns evaluate.py reads.
                       Groups are "gvlid N", so they can't clash with
                       PlantVillage's "leaf N" when the two files are joined.
  sources.csv          the original file each PNG came from, and its copies
  dropped.csv          every file dropped for carrying two labels
  prepare_gvlid.json   counts, thresholds, seed, versions, source fingerprint

The fingerprints read JPEGs through Pillow's reduced-size decode (Image.draft),
which is deterministic for a given Pillow build; the report names the version.

Run from software/:
    python train/prepare_gvlid.py --src ../data/gvlid_raw/DATA --dst ../data/gvlid_split --dry-run
    python train/prepare_gvlid.py --src ../data/gvlid_raw/DATA --dst ../data/gvlid_split
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
from collections import Counter, defaultdict

import numpy as np
import PIL
from PIL import Image

SPLITS = ("train", "val", "test")

# GVLiD's folder -> (our class name, file-name slug). Our names are the
# checkpoint's; the slugs match the existing golden-set names (blackrot_0346, ...).
SRC_CLASSES = {
    "Black rot": ("Black Rot", "blackrot"),
    "esca": ("ESCA", "esca"),
    "healthy": ("Healthy", "healthy"),
    "leaf blight": ("Leaf Blight", "blight"),
}
CLASSES = ("Black Rot", "ESCA", "Healthy", "Leaf Blight")   # = QP_CLASS_NAMES, in order
IMAGE_EXT = (".jpg", ".jpeg", ".png")

SAME_PHOTO_BITS = 4     # at most this many bits apart: the same photograph
LOOKALIKE_BITS = 10     # at most this many: same split
BURST_BITS = 16         # consecutive file numbers, at most this many: same split
OUT_SIZE = 256          # = QP_SRC_SIZE; Resize(256) of the eval transform
IMG_SIZE = 224          # the checkpoint's input; CenterCrop(224)

assert tuple(sorted(c for c, _ in SRC_CLASSES.values())) == CLASSES, \
    "ImageFolder would number the classes in a different order"


def file_number(name: str):
    """'black rot001.jpg' -> 1; None when the stem doesn't end in digits."""
    m = re.search(r"(\d+)$", os.path.splitext(name)[0])
    return int(m.group(1)) if m else None


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def dhash64(a: np.ndarray) -> int:
    """64-bit difference hash of a 2-D uint8 image: is each pixel of a 9x8
    thumbnail brighter than its left neighbour?"""
    x = np.asarray(Image.fromarray(a).resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (x[:, 1:] > x[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def fingerprint(path: str):
    """(size, mode, 8 hashes): the dHash under each rotation and flip. Index 0 is
    the image as stored."""
    with Image.open(path) as im:
        size, mode = im.size, im.mode
        im.draft("L", (128, 128))          # JPEG only: decode at 1/8 scale
        g = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR))
    hashes = []
    for k in range(4):
        r = np.rot90(g, k)
        for t in (r, np.fliplr(r)):
            hashes.append(dhash64(np.ascontiguousarray(t)))
    return size, mode, hashes


def popcount64(x: np.ndarray) -> np.ndarray:
    """Set bits of each uint64 (SWAR, so no numpy-2-only bitwise_count)."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int16)


def hash_distances(H: np.ndarray) -> np.ndarray:
    """N x N bit distances: any rotation/flip of i against j as stored, then the
    smaller of (i, j) and (j, i)."""
    n = len(H)
    D = np.full((n, n), 64, dtype=np.int16)
    stored = H[:, 0][None, :]
    for i0 in range(0, n, 512):              # in row blocks, to bound memory
        rows = D[i0:i0 + 512]
        for t in range(8):
            np.minimum(rows, popcount64(np.bitwise_xor(H[i0:i0 + 512, t][:, None], stored)), out=rows)
    return np.minimum(D, D.T)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list:
        """Components as sorted index lists, ordered by their smallest index."""
        out = defaultdict(list)
        for i in range(len(self.parent)):
            out[self.find(i)].append(i)
        return sorted(out.values(), key=lambda m: m[0])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, help="GVLiD root holding its four class folders")
    p.add_argument("--dst", required=True, help="output root (created fresh)")
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--test-split", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = p.parse_args()

    if os.path.exists(args.dst) and not args.dry_run:
        raise SystemExit(f"refusing to overwrite existing {args.dst!r} - remove it first")

    # ---- 1. inventory and fingerprints -----------------------------------------
    folders = sorted(d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d)))
    missing = [f for f in SRC_CLASSES if f not in folders]
    if missing:
        raise SystemExit(f"{args.src!r} has no class folder {missing}; found {folders}")
    ignored = [f for f in folders if f not in SRC_CLASSES]

    files, skipped = [], []      # files: dicts folder, cls, slug, name, num, path
    for folder in sorted(SRC_CLASSES):
        cls, slug = SRC_CLASSES[folder]
        d = os.path.join(args.src, folder)
        for name in sorted(os.listdir(d)):
            path = os.path.join(d, name)
            if not (os.path.isfile(path) and name.lower().endswith(IMAGE_EXT)):
                skipped.append(f"{folder}/{name}")
                continue
            files.append({"folder": folder, "cls": cls, "slug": slug, "name": name,
                          "num": file_number(name), "path": path})
    n = len(files)
    print(f"source: {n} images in {len(SRC_CLASSES)} class folders"
          + (f"; ignored folders {ignored}" if ignored else "")
          + (f"; skipped {len(skipped)} non-images, e.g. {skipped[:3]}" if skipped else ""))

    for folder in SRC_CLASSES:
        nums = Counter(f["num"] for f in files if f["folder"] == folder and f["num"] is not None)
        twice = sorted(k for k, v in nums.items() if v > 1)
        if twice:
            raise SystemExit(f"{folder}: file numbers used twice {twice[:5]} - names would collide")

    print("fingerprinting (MD5, and a dHash under 8 rotations/flips) ...")
    hashes = []
    for i, f in enumerate(files):
        f["md5"] = md5_file(f["path"])
        size, mode, h = fingerprint(f["path"])
        if size[0] != size[1]:
            raise SystemExit(f"{f['folder']}/{f['name']} is {size[0]}x{size[1]}: Resize(256) of a "
                             f"non-square image is not a 256x256 resize, so it can't be stored as one")
        f["size"], f["mode"] = size, mode
        hashes.append(h)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n}")
    D = hash_distances(np.array(hashes, dtype=np.uint64))

    src_fp = hashlib.sha256("".join(
        f"{f['folder']}/{f['name']} {f['md5']}\n"
        for f in sorted(files, key=lambda f: (f["folder"], f["name"]))).encode()).hexdigest()
    sizes = Counter(f"{f['size'][0]}x{f['size'][1]} {f['mode']}" for f in files)
    print(f"  sizes: {dict(sizes)}; Pillow {PIL.__version__}")
    print(f"  source fingerprint (sha256 over names + MD5s): {src_fp}")

    # ---- 2. same photograph: one file kept, or all dropped for two labels --------
    same = UnionFind(n)
    by_md5 = defaultdict(list)
    for i, f in enumerate(files):
        by_md5[f["md5"]].append(i)
    for idx in by_md5.values():
        for a in idx[1:]:
            same.union(idx[0], a)
    for a, b in zip(*np.nonzero(np.triu(D <= SAME_PHOTO_BITS, 1))):
        same.union(int(a), int(b))
    photos = same.groups()

    kept, conflicts = [], []     # kept: (index kept, all indices of the photograph)
    for members in photos:
        if len({files[i]["cls"] for i in members}) > 1:
            conflicts.append(members)
            continue
        keep = min(members, key=lambda i: (files[i]["num"] is None, files[i]["num"] or 0,
                                           files[i]["name"]))
        if files[keep]["num"] is None:
            raise SystemExit(f"no numbered file among {[files[i]['name'] for i in members]}")
        kept.append((keep, members))
    for keep, _ in kept:
        f = files[keep]
        f["out"] = f"gvlid_{f['slug']}_{f['num']:04d}.png"
    dropped = {i for members in conflicts for i in members}

    print(f"\n{'folder':12s} {'files':>6s} {'distinct':>9s} {'two-label':>10s} {'kept':>6s}"
          f"   (distinct = unique bytes; kept = photographs, one label)")
    table = {}
    for folder in sorted(SRC_CLASSES):
        mine = [i for i, f in enumerate(files) if f["folder"] == folder]
        row = {"files": len(mine),
               "distinct": len({files[i]["md5"] for i in mine}),
               "two_label_files": sum(1 for i in mine if i in dropped),
               "kept": sum(1 for keep, _ in kept if files[keep]["folder"] == folder)}
        table[folder] = row
        print(f"{folder:12s} {row['files']:6d} {row['distinct']:9d} "
              f"{row['two_label_files']:10d} {row['kept']:6d}")
    print(f"{'all':12s} {n:6d} {len(by_md5):9d} {len(dropped):10d} {len(kept):6d}")
    pairs = Counter(" + ".join(sorted({files[i]["cls"] for i in m})) for m in conflicts)
    print(f"\nsame photograph (identical bytes, or <= {SAME_PHOTO_BITS} bits): {len(photos)} photographs; "
          f"{len(conflicts)} under two labels, dropped ({len(dropped)} files):")
    for k, v in pairs.most_common():
        print(f"  {v:4d}  {k}")

    # ---- 3. split groups -------------------------------------------------------
    # Over ALL files, dropped ones included: a chain through a dropped copy still
    # joins the photographs either side of it. <= LOOKALIKE_BITS covers every
    # same-photograph pair (identical bytes hash identically).
    grp = UnionFind(n)
    for a, b in zip(*np.nonzero(np.triu(D <= LOOKALIKE_BITS, 1))):
        grp.union(int(a), int(b))
    bursts = Counter()           # per folder: pairs only the burst rule joins
    for folder in SRC_CLASSES:
        at = {f["num"]: i for i, f in enumerate(files) if f["folder"] == folder and f["num"] is not None}
        for num, i in at.items():
            j = at.get(num + 1)
            if j is not None and D[i, j] <= BURST_BITS:
                grp.union(i, j)
                bursts[folder] += int(D[i, j] > LOOKALIKE_BITS)

    units = defaultdict(list)                     # group root -> kept indices
    for keep, _ in kept:
        units[grp.find(keep)].append(keep)
    unit_list = sorted(units.values(),
                       key=lambda m: min((files[i]["cls"], files[i]["num"]) for i in m))
    group_name = {u: f"gvlid {u + 1}" for u in range(len(unit_list))}
    sizes = sorted((len(m) for m in unit_list), reverse=True)
    mixed = [m for m in unit_list if len({files[i]["cls"] for i in m}) > 1]
    print(f"\nsplit groups (<= {LOOKALIKE_BITS} bits, or consecutive and <= {BURST_BITS}): "
          f"{len(unit_list)} groups of kept photographs; largest {sizes[:8]}; "
          f"{len(mixed)} span two classes")
    print(f"  consecutive pairs {LOOKALIKE_BITS + 1}-{BURST_BITS} bits apart, joined by the burst rule: "
          f"{dict(bursts)}")

    # ---- 4. 70/15/15 within each class, whole groups -----------------------------
    rng = random.Random(args.seed)
    strata = defaultdict(list)
    for u, members in enumerate(unit_list):
        strata[tuple(sorted({files[i]["cls"] for i in members}))].append(u)
    split_of_unit = {}
    for key in sorted(strata):
        us = strata[key]                           # already in a fixed order
        rng.shuffle(us)
        total = sum(len(unit_list[u]) for u in us)
        want = {"test": round(total * args.test_split), "val": round(total * args.val_split)}
        have = Counter()
        for u in us:
            s = "test" if have["test"] < want["test"] else "val" if have["val"] < want["val"] else "train"
            split_of_unit[u] = s
            have[s] += len(unit_list[u])

    rows = []                                      # (split, class, out file, group, kept index)
    for u, members in enumerate(unit_list):
        for i in members:
            rows.append((split_of_unit[u], files[i]["cls"], files[i]["out"], group_name[u], i))
    rows.sort()
    assert len(rows) == len(kept) and len({r[2] for r in rows}) == len(rows)

    counts = {c: {s: 0 for s in SPLITS} for c in CLASSES}
    for s, c, *_ in rows:
        counts[c][s] += 1
    print(f"\n{'class':12s} {'groups':>7s}  {'train':>6s} {'val':>5s} {'test':>5s}")
    for c in CLASSES:
        g = len({r[3] for r in rows if r[1] == c})
        print(f"{c:12s} {g:7d}  {counts[c]['train']:6d} {counts[c]['val']:5d} {counts[c]['test']:5d}")
    tot = {s: sum(counts[c][s] for c in CLASSES) for s in SPLITS}
    print(f"{'TOTAL':12s} {'':7s}  {tot['train']:6d} {tot['val']:5d} {tot['test']:5d}  ({len(rows)} photographs)")

    # independent of the construction: no two kept photographs that were joined
    # (look-alike, or a consecutive burst) may sit in different splits
    split_of = {r[4]: r[0] for r in rows}
    k = np.array(sorted(split_of))
    leaks = [(int(k[a]), int(k[b])) for a, b in zip(*np.nonzero(np.triu(D[np.ix_(k, k)] <= LOOKALIKE_BITS, 1)))
             if split_of[int(k[a])] != split_of[int(k[b])]]
    by_num = {(files[i]["folder"], files[i]["num"]): i for i in split_of}
    leaks += [(i, by_num[(fo, nu + 1)]) for (fo, nu), i in by_num.items()
              if (fo, nu + 1) in by_num and D[i, by_num[(fo, nu + 1)]] <= BURST_BITS
              and split_of[i] != split_of[by_num[(fo, nu + 1)]]]
    assert not leaks, f"LEAK: {[(files[a]['name'], files[b]['name']) for a, b in leaks[:5]]}"
    print("checked: no look-alike pair and no burst pair of kept photographs crosses a split")

    if args.dry_run:
        return

    # ---- 5. write the PNGs, each checked against the original through the eval transform
    import torch                                   # only for the real run
    from dataset import _eval_tf                   # the transform evaluate.py and export.py use
    tf = _eval_tf(IMG_SIZE)

    print(f"\nwriting {len(rows)} PNGs to {args.dst} ...")
    for k_, (s, c, out, _, i) in enumerate(rows):
        d = os.path.join(args.dst, s, c)
        os.makedirs(d, exist_ok=True)
        with Image.open(files[i]["path"]) as im:
            src = im.convert("RGB")                # what ImageFolder's loader does
        path = os.path.join(d, out)
        src.resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR).save(path, format="PNG")
        with Image.open(path) as im:
            back = im.convert("RGB")
        if back.size != (OUT_SIZE, OUT_SIZE) or not torch.equal(tf(src), tf(back)):
            raise SystemExit(f"{path}: the eval transform does not give this PNG the original's tensor")
        if (k_ + 1) % 500 == 0:
            print(f"  {k_ + 1}/{len(rows)}")

    with open(os.path.join(args.dst, "split.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "file", "group"])
        for s, c, out, g, _ in rows:
            w.writerow([s, c, out, g])
    copies_of = {keep: members for keep, members in kept}
    with open(os.path.join(args.dst, "sources.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "split", "class", "group", "source", "source_md5", "copies"])
        for s, c, out, g, i in rows:
            copies = [f"{files[j]['folder']}/{files[j]['name']}" for j in copies_of[i] if j != i]
            w.writerow([out, s, c, g, f"{files[i]['folder']}/{files[i]['name']}", files[i]["md5"],
                        ";".join(copies)])
    with open(os.path.join(args.dst, "dropped.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "md5", "photograph", "classes"])
        for k_, members in enumerate(conflicts, 1):
            labels = ";".join(sorted({files[i]["cls"] for i in members}))
            for i in members:
                w.writerow([f"{files[i]['folder']}/{files[i]['name']}", files[i]["md5"],
                            f"conflict {k_}", labels])

    report = {
        "source": args.src, "source_fingerprint": src_fp, "images": n, "skipped": skipped,
        "thresholds_bits": {"same_photograph": SAME_PHOTO_BITS, "lookalike": LOOKALIKE_BITS,
                            "burst": BURST_BITS},
        "seed": args.seed, "val_split": args.val_split, "test_split": args.test_split,
        "out_size": OUT_SIZE, "folders": table,
        "photographs": len(photos), "two_label_photographs": len(conflicts),
        "two_label_files": len(dropped), "two_label_by_classes": dict(pairs),
        "kept": len(kept), "split_groups": len(unit_list), "largest_groups": sizes[:8],
        "groups_spanning_two_classes": len(mixed), "burst_pairs_joined": dict(bursts),
        "splits": counts, "totals": tot,
        "versions": {"python": platform.python_version(), "pillow": PIL.__version__,
                     "numpy": np.__version__, "torch": torch.__version__},
    }
    with open(os.path.join(args.dst, "prepare_gvlid.json"), "w", newline="") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")

    # ---- 6. verify from what actually landed on disk ----------------------------
    with open(os.path.join(args.dst, "split.csv"), newline="") as fh:
        listed = list(csv.DictReader(fh))
    on_disk = sorted((s, c, f) for s in SPLITS for c in CLASSES
                     if os.path.isdir(os.path.join(args.dst, s, c))
                     for f in os.listdir(os.path.join(args.dst, s, c)))
    assert on_disk == sorted((r["split"], r["class"], r["file"]) for r in listed), \
        "split.csv and the files on disk disagree"
    where = {}
    for r in listed:
        assert where.setdefault(r["group"], r["split"]) == r["split"], f"LEAK: {r['group']} in two splits"
    print(f"VERIFIED: {len(on_disk)} PNGs, each listed once in split.csv; no group in two splits;")
    print("          every PNG gives the eval transform exactly the original's tensor.")
    print(f"New dataset: {args.dst}  (+ split.csv, sources.csv, dropped.csv, prepare_gvlid.json)")


if __name__ == "__main__":
    main()
