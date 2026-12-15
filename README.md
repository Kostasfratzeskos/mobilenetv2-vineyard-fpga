# MobileNetV2 → Vineyard Disease Detection on Zynq UltraScale+

Hardware-accelerated MobileNetV2 inference on a Zynq UltraScale+ MPSoC for classifying vineyard
leaf diseases, written in **Verilog-2001** and tested in **Vivado**. A software int8 model is the
source of truth; the accelerator is built and verified against it, layer by layer, until the full
network matches.

## Success tiers
- **Core (committee bar):** image loaded from the SD card → FPGA → disease class.
- **Foundation:** full MobileNetV2 running bit-exact against the software model in simulation.
- **Stretch:** live camera → disease result, in real time. A USB webcam on the board, under
  Linux, with the same accelerator and preprocessing: `firmware/linux/README.md` (DD-035).

Status: Foundation reached; Core reached on 2026-10-07 (the bare-metal app on the ZCU104,
bit-exact against the known answer); Stretch reached on 2026-10-22 (a USB webcam classified live
on the board under Linux). Those first board runs used an older model. Since 2026-12-01 the
repository holds a model trained on PlantVillage plus GVLiD's field photographs everywhere (DD-037,
`147d289792f2`). It is bit-exact in all 35 testbenches and, since 2026-12-15, on the board: the
known answers of all four classes, at 6.659 ms per image (mean of 1000 runs). The live camera loop
ran at 30 frames per second, which is the camera's own rate, with no monitor attached. The model
scores 99.37% int8 on GVLiD's test split, where the previous model scored 21.94%, and 99.84% on
PlantVillage's.

The evaluation also runs **the same model on two edge devices** — a Raspberry Pi 4 (CPU) and a
Jetson Nano (GPU) — on the same test images, with the same measurements (DD-036). The data is two
datasets, each with its own test number: PlantVillage's grape leaves, split by leaf (DD-034), and,
since 2026-11-30, GVLiD's field photographs, split by look-alike group (DD-037). The Raspberry Pi 4
ran `147d289792f2` on 2026-12-02 (DD-038, `software/runs/*_rpi4_*.json`). The C model there gives
the integer pipeline's logits on all 936 test images. ONNX Runtime's int8 takes 21.51 ms per
inference on four cores and FP32 43.99 ms (medians). Its power is not measured yet, and the Nano
hasn't run.

## The verification spine
The software int8 model produces the exact integer output of every layer — the *golden vectors*.
Every hardware block is checked against those numbers bit-for-bit before moving on, and the
assembled network is compared end-to-end. This thread keeps the whole project honest.
See `docs/design_decisions.md` (DD-006) and `software/golden/`.

## Layout
```
.
├── README.md
├── .gitignore
├── init_repo.sh            one-time git setup
├── docs/
│   ├── design_decisions.md why each non-trivial choice was made (start here)
│   ├── lab_notebook.md     running progress log
│   └── references/         papers + notes
├── software/               Phase 1: reference models (the source of truth)
│   ├── model/              MobileNetV2 definition (PyTorch)
│   ├── train/              fine-tune + quantize + export scripts
│   ├── cmodel/             bit-exact C reference model (Python ⇄ Verilog bridge)
│   ├── export/             quantized weights (hex) + per-layer scales for the RTL
│   ├── golden/             per-layer golden activation vectors
│   ├── predict.py          single-image inference
│   └── requirements.txt
├── data/                   datasets (gitignored)
├── hardware/               Phases 2–3: Verilog-2001 RTL
│   ├── rtl/ (axi/ kernels/ control/ top/)
│   ├── tb/                 testbenches, layer-by-layer verification
│   └── constraints/        .xdc files
├── vivado/                 project rebuild scripts (generated files gitignored)
├── firmware/               Phase 4: PS app (SD image → DDR → PL → result)
│   └── linux/              the live-camera app under Linux, and its PetaLinux image
├── sim/                    simulation + golden-vs-hardware logs (gitignored)
├── scripts/                helpers, e.g. compare_golden.py
└── thesis/                 manuscript — write as you go
```

## Getting started
1. `bash init_repo.sh` — initialize git and make the first commit.
2. Create an empty repository on GitHub or GitLab (no README), then:
   ```
   git remote add origin <your-repo-url>
   git push -u origin main
   ```
3. Software, Phase 1 → `software/README.md`
4. Hardware, Phases 2–3 → `hardware/README.md`
5. On-board, Phase 4 → `firmware/README.md`

## Pointers
- Week-by-week plan: drop a copy of your `thesis_plan` file in `docs/`.
- Design decisions: `docs/design_decisions.md` — add an entry whenever you make a choice you might defend.
- Progress: `docs/lab_notebook.md`.
