# Measured Edge

Reproducible speed and temperature tests for AI models on small, low-cost boards such as the Raspberry Pi. Measured Edge is the benchmark section of [EdgeDhara](https://edgedhara.com).

Every number we publish comes from a raw result file in this repository. Raw files are never edited.

## Results so far

MobileNetV2 image classification, one 224 × 224 image at a time. Each figure is the median of 3 runs.

| Board | Runtime | Precision | Threads | Median ms |
|---|---|---|---|---|
| Raspberry Pi 5 (4 GB, no cooler) | LiteRT | INT8 | 4 | 3.34 |
| Raspberry Pi 5 (4 GB, no cooler) | LiteRT | FP32 | 4 | 10.72 |
| Raspberry Pi 5 (4 GB, no cooler) | ONNX Runtime | FP32 | 4 | 15.35 |
| Raspberry Pi 4 Model B (small heatsink) | LiteRT | INT8 | 4 | 16.89 |
| Raspberry Pi 4 Model B (small heatsink) | LiteRT | FP32 | 4 | 38.87 |
| Raspberry Pi 4 Model B (small heatsink) | ONNX Runtime | FP32 | 4 | 56.47 |
| Raspberry Pi 3 Model B (in an enclosure) | LiteRT | INT8 | 4 | 31.21 |
| Raspberry Pi 3 Model B (in an enclosure) | ONNX Runtime | FP32 | 4 | 101.31 |

The Pi 3 and Pi 5 hit their heat limits during these one-minute runs. The Pi 4 didn't. For the full tables, with p95, temperature and throttling:

```bash
python scripts/summarise.py --test T01 --board pi5 --md
python scripts/summarise.py --test T01 --board pi4b --md
python scripts/summarise.py --test T01 --board pi3b --md
```

### Small models on an ESP32

Four INT8 models from [MLPerf Tiny](https://github.com/mlcommons/tiny), one processor core, median time in ms. These use our own method and aren't official MLPerf results.

| Model | ESP32 (240 MHz) | Raspberry Pi 4 | Raspberry Pi 5 |
|---|---|---|---|
| Keyword spotting (DS-CNN) | 20.9 | 0.91 | 0.13 |
| Person detection (MobileNetV1 0.25) | 80.2 | 1.69 | 0.36 |
| Image classification (ResNet-8) | 113.9 | 1.94 | 0.27 |
| Machine sound anomaly (autoencoder) | 34.6 | 0.056 | 0.012 |

Code and instructions are in [`esp32/`](esp32/).

## Run it on your Raspberry Pi

You need 64-bit Raspberry Pi OS. Copy or clone this repository to the Pi, then:

```bash
bash scripts/setup_pi.sh
source .venv/bin/activate
python -m bench.run configs/smoke_dummy.json --board pi5 --cooling none
```

That last command is a 20-second check that needs no model. The result is saved in `results/raw/`.

## Run the MobileNetV2 test

**1. Build the model files on a laptop or desktop.** We don't redistribute them, because the ImageNet weights may carry their own terms. You need `torch`, `torchvision`, `onnx`, `onnxruntime`, `litert-torch` and `pillow`.

```bash
python scripts/export_mobilenetv2.py --out models/mobilenetv2.onnx
python scripts/export_mobilenetv2_litert.py --outdir models
python scripts/fetch_openimages_sample.py --out data/openimages --calib 300 --eval 1000 --seed 2026
python scripts/int8_calibrate_eval.py --images data/openimages --models models --out results/accuracy
```

The last two commands build the INT8 model from real photos and check how often it agrees with the FP32 model.

**2. Copy the `models/` folder to the Pi and run all the settings.** Use your own cooling label.

```bash
bash scripts/run_matrix.sh pi5 none-open-air 3 "4 1" \
  configs/T01_mobilenetv2_ort_fp32.json configs/T01_mobilenetv2_litert_fp32.json configs/T01_mobilenetv2_litert_int8.json
```

## What each result records

Latency (median, p95, p99 and more), temperature, the real processor clock, power and throttling flags, memory use, software versions, the full settings, and the individual inference times.

If the harness sees under-voltage, it warns you. Don't use that result: fix the power supply and run it again.

## Which results are used

[`results/run_status.csv`](results/run_status.csv) lists every run, whether we use it, and if not, why. Failed and withdrawn runs stay in the repository. `scripts/summarise.py` leaves them out.

## What's here

```
bench/                  the test runner, monitoring and runtime backends
configs/                one settings file per test
data/                   list of the calibration and evaluation photos (not the photos)
docs/METHOD.md          how we test
results/raw/            untouched result files
results/run_status.csv  which runs are used, and why others aren't
results/accuracy/       INT8 agreement and device checks
results/logs/           run logs
scripts/                setup, model export, run and summary scripts
```

## Licence

The code is under the [MIT licence](LICENSE). Model weights and photos are not included and keep their own terms. The photo list in `data/` credits the author of each Open Images photo (CC BY 2.0).

Questions or corrections: hello@edgedhara.com
