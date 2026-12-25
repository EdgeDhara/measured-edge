"""Export torchvision MobileNetV2 (ImageNet weights) to ONNX for test T01.

Run on a laptop/desktop (needs torch + torchvision + onnx), then copy models/ to the Pi:
    python scripts/export_mobilenetv2.py --out models/mobilenetv2.onnx
Record the weights' licence in 02_method/model_registry.md before publishing any result.
"""
import argparse
import os

import torch
import torchvision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/mobilenetv2.onnx")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = torchvision.models.mobilenet_v2(weights=weights).eval()
    x = torch.randn(1, 3, 224, 224)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.onnx.export(model, x, a.out, input_names=["input"], output_names=["logits"],
                      opset_version=a.opset, dynamo=False)

    # Parity check: PyTorch vs ONNX Runtime on the same input.
    import numpy as np
    import onnxruntime as ort
    with torch.no_grad():
        ref = model(x).numpy()
    out = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    print(f"Saved {a.out} | weights={weights} | torch={torch.__version__} | opset={a.opset} | "
          f"max_abs_diff={float(np.max(np.abs(ref - out))):.2e}")


if __name__ == "__main__":
    main()
