"""Calibrate MobileNetV2 INT8 on real photos and measure how closely INT8 matches FP32 (test T01).

No labels are needed: the reference is the FP32 model's own prediction on each photo, so this measures
what quantisation changes, not ImageNet accuracy. Photos: Open Images V4 validation sample (CC BY 2.0),
from scripts/fetch_openimages_sample.py. Reports top-1 agreement, "FP32 top-1 within INT8 top-5" and
mean softmax probability agreement, with Wilson 95% intervals.

Usage: python scripts/int8_calibrate_eval.py --images data/openimages --models models \
           --compare models/mobilenetv2_int8.tflite --out results/accuracy
"""
import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import torch
import torchvision
from PIL import Image


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def load(split, images, tf):
    with open(os.path.join(images, "manifest.csv")) as f:
        ids = [r["ImageID"] for r in csv.DictReader(f) if r["split"] == split and r["downloaded"] == "1"]
    return ids, [tf(Image.open(os.path.join(images, i + ".jpg")).convert("RGB")).unsqueeze(0) for i in ids]


class TFL:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.it = Interpreter(model_path=path, num_threads=2)
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def __call__(self, x):
        x = x.numpy()
        s, z = self.i["quantization"]
        if s:
            x = np.clip(np.round(x / s + z), np.iinfo(self.i["dtype"]).min, np.iinfo(self.i["dtype"]).max)
        self.it.set_tensor(self.i["index"], x.astype(self.i["dtype"]))
        self.it.invoke()
        y = self.it.get_tensor(self.o["index"]).astype(np.float32)
        s, z = self.o["quantization"]
        return (y - z) * s if s else y


def compare(ref_logits, logits):
    n = len(ref_logits)
    ref_top1 = ref_logits.argmax(1)
    top1 = int((logits.argmax(1) == ref_top1).sum())
    top5 = int(sum(ref_top1[i] in np.argsort(-logits[i])[:5] for i in range(n)))
    sm = lambda v: np.exp(v - v.max(1, keepdims=True)) / np.exp(v - v.max(1, keepdims=True)).sum(1, keepdims=True)
    p_ref, p = sm(ref_logits), sm(logits)
    conf = p_ref[np.arange(n), ref_top1] >= 0.5
    kc = int((logits.argmax(1)[conf] == ref_top1[conf]).sum())
    return {
        "n": n,
        "confident_n": int(conf.sum()),
        "top1_agreement_when_fp32_prob_ge_0.5": round(kc / max(1, int(conf.sum())), 4),
        "top1_agreement_when_fp32_prob_ge_0.5_ci95": wilson(kc, int(conf.sum())),
        "top1_agreement": round(top1 / n, 4), "top1_agreement_ci95": wilson(top1, n),
        "ref_top1_in_top5": round(top5 / n, 4), "ref_top1_in_top5_ci95": wilson(top5, n),
        "mean_abs_prob_diff_of_ref_class": round(float(np.mean(np.abs(p_ref[np.arange(n), ref_top1] - p[np.arange(n), ref_top1]))), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/openimages")
    ap.add_argument("--models", default="models")
    ap.add_argument("--compare", nargs="*", default=[], help="other INT8 .tflite files to score on the same photos")
    ap.add_argument("--out", default="results/accuracy")
    a = ap.parse_args()
    import litert_torch
    from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
    from litert_torch.quantize.quant_config import QuantConfig
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = torchvision.models.mobilenet_v2(weights=weights).eval()
    tf = weights.transforms()
    cal_ids, cal = load("calib", a.images, tf)
    ev_ids, ev = load("eval", a.images, tf)
    x0 = cal[0]

    qz = PT2EQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False))
    g = prepare_pt2e(torch.export.export(model, (x0,)).module(), qz)
    with torch.no_grad():
        for x in cal:
            g(x)
    g = convert_pt2e(g, fold_quantize=False)
    new = os.path.join(a.models, "mobilenetv2_int8_cal.tflite")
    litert_torch.convert(g, (x0,), quant_config=QuantConfig(pt2e_quantizer=qz)).export(new)

    with torch.no_grad():
        ref = np.concatenate([model(x).numpy() for x in ev])
    fp32_path = os.path.join(a.models, "mobilenetv2_fp32.tflite")
    scored = {"litert_fp32": fp32_path, "litert_int8_cal": new, **{os.path.basename(p): p for p in a.compare}}
    report = {
        "schema": "edge-ai-bench/accuracy/v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_id": "T01", "model": "mobilenetv2-224 (torchvision IMAGENET1K_V1)",
        "reference": "PyTorch FP32 top-1 on the same photo (no labels)",
        "photos": {"source": "Open Images V4 validation, CC BY 2.0, seed 2026 (scripts/fetch_openimages_sample.py)",
                   "calibration": len(cal_ids), "evaluation": len(ev_ids), "preprocessing": str(tf).replace("\n", " ")},
        "int8_calibration": f"PT2E per-channel symmetric, {len(cal_ids)} calibration photos (disjoint from evaluation)",
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "litert_torch": getattr(litert_torch, "__version__", "0.11.1"), "runtime": "ai-edge-litert (x86, 2 threads)"},
        "models": {},
    }
    for name, p in scored.items():
        m = TFL(p)
        logits = np.concatenate([m(x) for x in ev])
        report["models"][name] = {"path": os.path.basename(p), "sha256": sha(p), **compare(ref, logits)}
        print(name, report["models"][name])
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, datetime.now(timezone.utc).strftime("%Y%m%d") + "_T01_mobilenetv2_int8_agreement.json")
    json.dump(report, open(outp, "w"), indent=1)
    print("saved", outp)


if __name__ == "__main__":
    main()
