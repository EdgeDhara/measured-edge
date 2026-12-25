"""Pack N evaluation photos (resized + centre-cropped, uint8) and the laptop's top-1 predictions, so a board
can confirm it gives the same answers: python scripts/make_device_check.py --n 200 -> data/device_check.npz
On the board: python scripts/device_check.py data/device_check.npz models/*.tflite
"""
import argparse, csv, os
import numpy as np
from PIL import Image
import torchvision.transforms as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/openimages")
    ap.add_argument("--models", nargs="+", default=["models/mobilenetv2_fp32.tflite", "models/mobilenetv2_int8_cal.tflite"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/device_check.npz")
    a = ap.parse_args()
    with open(os.path.join(a.images, "manifest.csv")) as f:
        ids = [r["ImageID"] for r in csv.DictReader(f) if r["split"] == "eval" and r["downloaded"] == "1"][: a.n]
    crop = T.Compose([T.Resize(256), T.CenterCrop(224)])  # same resize/crop as the weights' transforms (bilinear)
    x = np.stack([np.asarray(crop(Image.open(os.path.join(a.images, i + ".jpg")).convert("RGB")), dtype=np.uint8) for i in ids])
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    from device_check import predict
    preds = {os.path.basename(m): predict(m, x) for m in a.models}
    np.savez_compressed(a.out, x=x, ids=np.array(ids), **{"pred__" + k: v for k, v in preds.items()})
    print("saved", a.out, x.shape, {k: v[:5].tolist() for k, v in preds.items()})


if __name__ == "__main__":
    main()
