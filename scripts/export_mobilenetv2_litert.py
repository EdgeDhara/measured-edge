"""Convert torchvision MobileNetV2 (ImageNet weights) to LiteRT .tflite, FP32 and INT8, for test T01.

Run on a laptop/desktop (needs torch, torchvision, litert-torch, ai-edge-litert), then copy models/ to the Pi:
    python scripts/export_mobilenetv2_litert.py --outdir models
INT8 is full-integer PT2E (per-channel symmetric). Calibration uses random inputs, so the INT8 model is for
latency measurement only; do not publish accuracy from it. Weights are not redistributed (see model_registry.md).
"""
import argparse
import hashlib
import os

import numpy as np
import torch
import torchvision
import litert_torch
from litert_torch.quantize.pt2e_quantizer import PT2EQuantizer, get_symmetric_quantization_config
from litert_torch.quantize.quant_config import QuantConfig
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="models")
    ap.add_argument("--calib", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    torch.manual_seed(0)
    model = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    x = torch.randn(1, 3, 224, 224)

    p32 = os.path.join(a.outdir, "mobilenetv2_fp32.tflite")
    e = litert_torch.convert(model, (x,))
    e.export(p32)
    with torch.no_grad():
        ref = model(x).numpy()
    print(f"FP32 {p32} max_abs_diff={float(np.abs(ref - np.asarray(e(x))).max()):.2e} sha256={sha(p32)}")

    qz = PT2EQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_dynamic=False))
    g = prepare_pt2e(torch.export.export(model, (x,)).module(), qz)
    with torch.no_grad():
        for _ in range(a.calib):
            g(torch.randn(1, 3, 224, 224))
    g = convert_pt2e(g, fold_quantize=False)
    p8 = os.path.join(a.outdir, "mobilenetv2_int8.tflite")
    litert_torch.convert(g, (x,), quant_config=QuantConfig(pt2e_quantizer=qz)).export(p8)
    print(f"INT8 {p8} sha256={sha(p8)} (calibrated on {a.calib} random inputs: latency only)")
    print(f"torch={torch.__version__} torchvision={torchvision.__version__}")


if __name__ == "__main__":
    main()
