"""Download a fixed, seeded sample of Open Images V4 validation photos for INT8 calibration and accuracy checks.

Every Open Images validation image is listed as CC BY 2.0 (commercial use allowed). The images are used
locally only and are NOT redistributed; the manifest (image ID, licence, author, original URL) is kept so
anyone can rebuild the exact same set. Calibration and evaluation sets are disjoint.

Usage: python scripts/fetch_openimages_sample.py --out data/openimages --calib 300 --eval 1000 --seed 2026
"""
import argparse
import concurrent.futures as cf
import csv
import io
import os
import random
import urllib.request

CSV_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
IMG_URL = "https://s3.amazonaws.com/open-images-dataset/validation/{}.jpg"


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
        return True
    except Exception as e:  # noqa: BLE001
        print("failed", url, e)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/openimages")
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--eval", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with urllib.request.urlopen(CSV_URL, timeout=120) as r:
        rows = list(csv.DictReader(io.TextIOWrapper(r, encoding="utf-8")))
    rows = [x for x in rows if x["License"].rstrip("/").endswith("licenses/by/2.0")]
    rows.sort(key=lambda x: x["ImageID"])
    random.Random(a.seed).shuffle(rows)
    picks = [("calib", x) for x in rows[: a.calib]] + [("eval", x) for x in rows[a.calib: a.calib + a.eval]]
    with cf.ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda p: fetch(IMG_URL.format(p[1]["ImageID"]), os.path.join(a.out, p[1]["ImageID"] + ".jpg")), picks))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "ImageID", "License", "Author", "OriginalLandingURL", "downloaded"])
        for (split, x), good in zip(picks, ok):
            w.writerow([split, x["ImageID"], x["License"], x["Author"], x["OriginalLandingURL"], int(good)])
    print(f"{sum(ok)}/{len(picks)} images in {a.out} (seed {a.seed}); manifest.csv written")


if __name__ == "__main__":
    main()
