# edge/ - the same model on the edge devices (DD-036)

The evaluation runs one checkpoint on three platforms: the accelerator, a Raspberry Pi 4 and a
Jetson Nano. This folder holds the PC side, which makes the ONNX files and a bundle, and the
device side, which runs from that bundle and writes one JSON report per run.

| File | Runs on | What it does |
|:--|:--|:--|
| `prepare_edge.py` | the PC | Exports ONNX FP32 at opset 13. Checks it, and the preprocessing, on every test image. Makes ONNX Runtime's int8 model. Stages `build/edge/vine_edge/` and its `.tar.gz`, and writes `runs/<checkpoint>_onnx_check.json`. |
| `bench_ort.py` | the device | ONNX Runtime at FP32 or int8: accuracy on both test splits, latency, and power if a meter is read. |
| `bench_cmodel.py` | the device | The C model (`../cmodel`, `bench/bench.c`): the golden sets layer by layer, every test image's logits, latency, and power. |
| `edge_common.py` | both | Preprocessing, metrics, run conditions and reports, with numpy and Pillow only (no torch). |

## Commands

On the PC, from `software/`, with `onnx` and `onnxruntime` installed. Commit this folder first,
so the check report names a clean commit:

```
python edge/prepare_edge.py
```

On the device, from the unpacked bundle, in a venv with `requirements-pi.txt` installed:

```
python edge/bench_ort.py --model fp32
python edge/bench_ort.py --model int8
make -C cmodel all test bench && python edge/bench_cmodel.py
```

Each run writes `reports/<checkpoint>_<platform>_<runtime>_....json`. Copy the reports into
`software/runs/` unchanged. `--limit N` makes a smoke test on N images per split; its report is
marked `smoke` and named `..._smoke.json`, so it can't pass for a result.

## What the checks guarantee

- **One model.** `prepare_edge.py` stops unless the checkpoint, `export/`, both test reports and
  the golden sets name one checkpoint.
- **The same inputs.** `edge_common.preprocess` gives tensors equal to torchvision's on every test
  image, on the PC. On the device every tensor is hashed again and compared, so a different Pillow
  or numpy would show.
- **ONNX against PyTorch.** Argmax agreement and the largest logit difference on every test image,
  before any device sees the file.
- **The C model.** It is bit-exact on the device on every golden set, layer by layer, and on every
  test image's four logits against the integer pipeline.
- **The metrics.** `edge_common.metrics` is a copy of `evaluate.py`'s, because `evaluate.py`
  imports torch. `prepare_edge.py` checks that the copy gives back the committed test reports
  exactly.

## Fixed in advance

- **ONNX Runtime's int8:** QDQ, int8 weights per channel, int8 activations per tensor, MinMax
  calibration on 320 training images (seed 42). These are onnxruntime's defaults except
  per-channel weights, which DD-005 uses too. It is ONNX Runtime's quantiser, not this project's,
  so its accuracy gets its own line (DD-036). Tuning it would be done on val/, never on test/.
- **Latency:** batch 1, a warm-up, then at least 500 timed runs, reported as median and p95.
  Inference alone, and end to end from the decoded 256x256 image in memory. File decoding is timed
  apart. The FPGA's `vinecam --image` figure starts later, at a finished int8 tensor, and covers the
  image DMA and the accelerator run. The two "end to end" figures are therefore not the same
  measurement. DD-038 defines each one.
- **Conditions:** the runs refuse to start unless the governor is `performance`. They record
  `vcgencmd get_throttled` before and after, with clocks, temperature and every version.

Run so far: the Raspberry Pi 4, on 2026-12-02, from the bundle of commit 66348ef. Its three
reports are `software/runs/mobilenetv2_grape_pv_gvlid_rpi4_{ort_fp32_t4,ort_int8_t4,cmodel_int8}.json`,
next to the PC's `mobilenetv2_grape_pv_gvlid_onnx_check.json`. DD-038 has the results and the
latency definitions. Power wasn't measured (no meter).

Not here yet: the Jetson Nano (TensorRT FP32 and FP16, from the same ONNX file), and the live
webcam on the Pi and the Nano.
