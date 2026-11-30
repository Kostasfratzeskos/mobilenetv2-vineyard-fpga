# data/

Datasets live here but are **gitignored** (see `.gitignore`).

- The **PlantVillage grape subset**: Black Rot, ESCA, Healthy, Leaf Blight.
- **GVLiD** (Mendeley Data wkymf8bhcg v5, CC BY 4.0): field photographs of the same four classes,
  combined with PlantVillage for training (DD-037).

Do not commit large image sets. Keep them local, or use Git LFS / external storage and note the source here.

## What is here, and which one to use

| folder | what it is | use it? |
|---|---|---|
| `grape/` | the downloaded set: train/val split **per file**, with rotated/flipped copies of each image | source only - leaks copies across the split |
| `grape_clean/` | first fix: one original per image id, split 80/20 by id | **no** - PlantVillage photographed each leaf several times under different ids, so it still leaks whole leaves (532 of 910 diseased leaves on both sides) |
| `grape_leafsplit/` | train / val / test **by leaf**, 70/15/15, plus `split.csv` | input to `grape_pv_gvlid/`; its test/ is the PlantVillage test |
| `plantvillage_leaf_maps/` | PlantVillage's own leaf grouping for the three diseased classes | input to the split |
| `gvlid_raw/` | GVLiD v5 as downloaded, 3,477 files | source only - byte copies and double labels |
| `gvlid_split/` | GVLiD cleaned, 256×256 PNG, train / val / test 70/15/15 **by look-alike group**, plus `split.csv` | input to `grape_pv_gvlid/`; its test/ is the GVLiD test |
| `ood_gvlid/` | PlantVillage's val/ with GVLiD's test/ | the old model's baseline only - never train on it |
| `grape_pv_gvlid/` | PlantVillage + GVLiD train and val, GVLiD's test/, merged `split.csv` | **yes**, from DD-037 on - training, checkpoint selection, and the one GVLiD test evaluation |
| `grape_pv_gvlid_pvtest/` | the same val/ with PlantVillage's test/ | the one PlantVillage test evaluation of the combined model |

`grape_leafsplit/` is rebuilt from `grape/` and the leaf maps by
`software/train/resplit_dataset.py`, which also says how to fetch the maps (they are
not committed: the upstream repository declares no licence). Why each earlier split
was wrong, and how the healthy class - which has no leaf map - is cut: DD-034.

`gvlid_split/` is rebuilt from `gvlid_raw/` by `software/train/prepare_gvlid.py`, run from
`software/` as `python train/prepare_gvlid.py --src ../data/gvlid_raw/DATA --dst ../data/gvlid_split`.
How it cleans and groups the photographs, and the hashes of the run: the lab notebook, 2026-11-30.

The two combined roots are plain copies. Build them from the repository root:

```
for s in train val; do
  mkdir -p data/grape_pv_gvlid/$s
  cp -r data/grape_leafsplit/$s/. data/grape_pv_gvlid/$s/
  cp -r data/gvlid_split/$s/.     data/grape_pv_gvlid/$s/
done
cp -r data/gvlid_split/test data/grape_pv_gvlid/test
cat data/grape_leafsplit/split.csv > data/grape_pv_gvlid/split.csv
tail -n +2 data/gvlid_split/split.csv >> data/grape_pv_gvlid/split.csv
mkdir -p data/grape_pv_gvlid_pvtest
cp -r data/grape_pv_gvlid/val     data/grape_pv_gvlid_pvtest/val
cp -r data/grape_leafsplit/test   data/grape_pv_gvlid_pvtest/test
cp data/grape_pv_gvlid/split.csv  data/grape_pv_gvlid_pvtest/
```

Both share one val/, so `evaluate.py` and `export.py` calibrate the same logit scale from either.
Both `split.csv` files must have sha256 `ea9de0bb32dd5f36227994a6334736e025ae330ecaf5046e0cc33c7ce634d037`
(6,108 lines). Merge with the two plain redirects above, not with a `{ ...; } > file` group: in VS
Code's terminal the group also writes the terminal's shell-integration markers into the file
(2026-11-30, 170 bytes at the start of the header).
