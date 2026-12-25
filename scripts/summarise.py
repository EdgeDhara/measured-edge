"""Summarise raw results per variant (backend, precision, threads) for a page table.

Reads results/raw/*.json (never modifies them). Each variant row is the median across its repeat runs.
"Cool start" = median latency of the first 10% of inferences; "sustained" = median of the last 50%.
Runs marked "excluded" in results/run_status.csv are left out; --include-excluded keeps them.
Runs with live under-voltage (thermal.undervoltage_seen) are left out and listed on stderr; --include-undervoltage keeps them.
Different model files (sha256) are never pooled into one row: the script stops and asks for a narrower --since/--until.
Usage: python scripts/summarise.py --test T01 --board pi5 --cooling none-open-air --since 20261216-05 --until 20261216-07 [--md]
"""
import argparse
import collections
import csv
import glob
import json
import os
import statistics as st
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--test", required=True)
    ap.add_argument("--board")
    ap.add_argument("--cooling")
    ap.add_argument("--since", default="", help="only run_ids >= this prefix, e.g. 20261216-05")
    ap.add_argument("--until", default="", help="only run_ids < this prefix, e.g. 20261216-07")
    ap.add_argument("--status", default="results/run_status.csv")
    ap.add_argument("--include-excluded", action="store_true")
    ap.add_argument("--include-undervoltage", action="store_true")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    excluded = {}
    if os.path.exists(a.status) and not a.include_excluded:
        excluded = {x["run_id"]: x["reason"] for x in csv.DictReader(open(a.status)) if x["status"] == "excluded"}
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.raw, "*.json"))):
        r = json.load(open(p))
        c = r["config"]
        if c.get("test_id") != a.test or r["run_id"] < a.since:
            continue
        if a.until and r["run_id"] >= a.until:
            continue
        if (a.board and c.get("board") != a.board) or (a.cooling and c.get("cooling") != a.cooling):
            continue
        if r["run_id"] in excluded:
            print(f'left out ({excluded[r["run_id"]]}): {r["run_id"]}', file=sys.stderr)
            continue
        if r["thermal"].get("undervoltage_seen") and not a.include_undervoltage:
            print(f'left out (under-voltage): {r["run_id"]}', file=sys.stderr)
            continue
        lat = r.get("latencies_ms") or []
        k = len(lat)
        clocks = [s[3] for s in (r.get("samples") or []) if len(s) > 3 and s[3]]
        # Throttled = below the board's own top clock (recorded by sysinfo; older Pi 5 files lack it -> 2400).
        fmax = r["system"].get("cpu_max_mhz") or (max(clocks) if clocks and "Pi 5" not in r["system"].get("board_model", "") else 2400)
        groups[(c["backend"], c["precision"], c["threads"])].append({
            "run_id": r["run_id"], "sha": c.get("model_sha256"), "median": r["latency"]["median_ms"], "p95": r["latency"]["p95_ms"],
            "cool": st.median(lat[: max(1, k // 10)]) if k else None, "sustained": st.median(lat[k // 2:]) if k else None,
            "tmax": r["thermal"]["temp_max_c"], "fmin": r["thermal"]["freq_min_mhz"],
            "throttled_pct": 100 * sum(x < fmax - 1 for x in clocks) / len(clocks) if clocks else None,
            "versions": r["system"]["packages"], "n": r["latency"]["n"],
        })
    rows = []
    for (be, prec, th), v in sorted(groups.items(), key=lambda kv: (-kv[0][2], st.median(x["median"] for x in kv[1]))):
        if len({x["sha"] for x in v}) > 1:
            raise SystemExit(f"{be} {prec} t{th}: runs use different model files; narrow --since/--until")
        med = st.median(x["median"] for x in v)
        rows.append({
            "runtime": be, "precision": prec, "threads": th, "runs": len(v),
            "median_ms": round(med, 2), "p95_ms": round(st.median(x["p95"] for x in v), 2),
            "per_s": round(1000 / med, 1),
            "cool_ms": round(st.median(x["cool"] for x in v), 2), "sustained_ms": round(st.median(x["sustained"] for x in v), 2),
            "spread_pct": round((max(x["median"] for x in v) - min(x["median"] for x in v)) / med * 100, 1),
            "max_temp_c": max(x["tmax"] for x in v), "min_clock_mhz": min(x["fmin"] for x in v),
            "throttled_pct": round(st.median(x["throttled_pct"] for x in v)),
            "inferences": sum(x["n"] for x in v), "run_ids": [x["run_id"] for x in v],
        })
    if a.md:
        print("| Runtime | Precision | Threads | Median ms | p95 ms | Images/s | Cool start ms | Sustained ms | Max °C | Throttled |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            name = {"litert": "LiteRT", "onnxruntime": "ONNX Runtime"}.get(r["runtime"], r["runtime"])
            print(f'| {name} | {r["precision"].upper()} | {r["threads"]} | {r["median_ms"]} | {r["p95_ms"]} | {r["per_s"]} | '
                  f'{r["cool_ms"]} | {r["sustained_ms"]} | {r["max_temp_c"]} | {r["throttled_pct"]}% of run |')
    else:
        print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
