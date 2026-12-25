"""Build results/processed/results.csv from every raw result JSON (raw files are never modified).

Usage: python scripts/aggregate.py [--raw results/raw] [--out results/processed/results.csv]
"""
import argparse
import csv
import glob
import json
import os

FIELDS = [
    "run_id", "timestamp_utc", "test_id", "board", "board_model", "os", "model_name", "backend",
    "precision", "threads", "cooling", "ambient_c", "n", "median_ms", "p95_ms", "p99_ms", "mean_ms",
    "std_ms", "throughput_per_s", "temp_idle_c", "temp_max_c", "freq_min_mhz", "throttled_after",
    "rss_mb_after", "harness_version", "source",
]


def row(r):
    c, lat, th, sy = r["config"], r["latency"], r["thermal"], r["system"]
    return {
        "run_id": r["run_id"], "timestamp_utc": r["timestamp_utc"], "test_id": c.get("test_id"),
        "board": c.get("board"), "board_model": sy.get("board_model"), "os": sy.get("os"),
        "model_name": c.get("model_name"), "backend": c.get("backend"), "precision": c.get("precision"),
        "threads": c.get("threads"), "cooling": c.get("cooling"), "ambient_c": c.get("ambient_c"),
        **{k: lat.get(k) for k in ["n", "median_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "throughput_per_s"]},
        "temp_idle_c": th.get("temp_idle_c"), "temp_max_c": th.get("temp_max_c"),
        "freq_min_mhz": th.get("freq_min_mhz"), "throttled_after": r.get("throttled_after"),
        "rss_mb_after": r.get("rss_mb_after"), "harness_version": r.get("harness_version"),
        "source": c.get("source", "owner"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/processed/results.csv")
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.raw, "*.json"))):
        with open(p) as f:
            rows.append(row(json.load(f)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} results -> {a.out}")


if __name__ == "__main__":
    main()
