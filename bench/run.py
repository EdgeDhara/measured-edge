"""Run one benchmark from a JSON config and write an untouched raw result file.

Usage:
    python -m bench.run configs/smoke_dummy.json [--board pi5] [--cooling active-cooler]
                        [--ambient 21.5] [--threads 4] [--out results/raw] [--idle 120]
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from . import __version__, sysinfo
from .backends import get_backend
from .monitor import Monitor, read_temp_c
from .stats import summarise_ms

try:
    import psutil
except ImportError:  # optional
    psutil = None


def _slug(text):
    return "".join(c if c.isalnum() or c in "-." else "-" for c in str(text)).strip("-").lower()


def _rss_mb():
    if psutil is None:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def run(cfg):
    backend_cls = get_backend(cfg["backend"])
    be = backend_cls(cfg.get("model_path"), cfg["threads"], cfg.get("options"))

    # Idle period so every run starts from a comparable thermal state.
    # Optional: keep idling until the SoC is below idle_until_c (checked every 5 s), up to idle_max_s.
    idle_s = int(cfg.get("idle_s", 0))
    until_c, idle_max = cfg.get("idle_until_c"), float(cfg.get("idle_max_s", 600))
    t_idle = time.perf_counter()
    if idle_s > 0:
        print(f"Idling {idle_s}s before the run...")
        time.sleep(idle_s)
    reached = None
    if until_c is not None:
        t = read_temp_c()
        while t is not None and t > until_c and (time.perf_counter() - t_idle) < idle_max:
            time.sleep(5)
            t = read_temp_c()
        reached = t is not None and t <= until_c
        print(f"Idle done at {t} C (target {until_c} C, reached={reached})")
    idle_done_s = round(time.perf_counter() - t_idle, 1)
    temp_idle = read_temp_c()
    throttled_before = sysinfo.throttled()

    t_load = time.perf_counter()
    be.load()
    load_s = time.perf_counter() - t_load
    x = be.make_input(seed=int(cfg.get("seed", 0)))

    # Warm-up (not recorded).
    warm_iters, warm_s = int(cfg.get("warmup_iters", 20)), float(cfg.get("warmup_s", 0))
    t0, i = time.perf_counter(), 0
    while i < warm_iters or (time.perf_counter() - t0) < warm_s:
        be.run(x)
        i += 1

    # Timed loop: at least min_iters AND at least min_seconds.
    min_iters, min_s = int(cfg.get("min_iters", 200)), float(cfg.get("min_seconds", 60))
    max_s = float(cfg.get("max_seconds", 1800))
    lat_ms = []
    mon = Monitor(interval_s=float(cfg.get("sample_interval_s", 0.5)))
    mon.start()
    t_start = time.perf_counter()
    while True:
        a = time.perf_counter_ns()
        be.run(x)
        lat_ms.append((time.perf_counter_ns() - a) / 1e6)
        elapsed = time.perf_counter() - t_start
        if (len(lat_ms) >= min_iters and elapsed >= min_s) or elapsed >= max_s:
            break
    mon.stop()

    now = datetime.now(timezone.utc)
    result = {
        "schema": "edge-ai-bench/result/v1",
        "harness_version": __version__,
        "timestamp_utc": now.isoformat(timespec="seconds"),
        "config": cfg,
        "system": sysinfo.collect(),
        "backend_info": be.describe(),
        "load_time_s": round(load_s, 3),
        "warmup_iters_done": i,
        "idle": {"seconds": idle_done_s, "until_c": until_c, "target_reached": reached},
        "timed_seconds": round(time.perf_counter() - t_start, 3),
        "latency": summarise_ms(lat_ms),
        "thermal": {"temp_idle_c": temp_idle, **mon.summary()},
        "throttled_before": throttled_before,
        "throttled_after": sysinfo.throttled(),
        "rss_mb_after": _rss_mb(),
        "samples": mon.samples if cfg.get("keep_samples", True) else None,
    }
    # Keep per-inference latencies for histograms, decimated so files stay small for fast models.
    if cfg.get("keep_latencies", True):
        max_keep = int(cfg.get("max_latencies_stored", 20000))
        step = max(1, -(-len(lat_ms) // max_keep))
        result["latencies_ms_stored_every"] = step
        result["latencies_ms"] = [round(v, 4) for v in lat_ms[::step]]
    run_id = "_".join(
        _slug(p)
        for p in [
            now.strftime("%Y%m%d-%H%M%S"),
            cfg.get("board", "board"),
            cfg.get("model_name", "model"),
            cfg["backend"],
            cfg.get("precision", "fp32"),
            f"t{cfg['threads']}",
            cfg.get("cooling", "unknown"),
        ]
    )
    result["run_id"] = run_id
    return result


def main():
    ap = argparse.ArgumentParser(description="Measured Edge benchmark runner")
    ap.add_argument("config", help="Path to a JSON test config")
    ap.add_argument("--board", help="Board label, e.g. pi5-8gb (overrides config)")
    ap.add_argument("--cooling", help="Cooling, e.g. none, active-cooler (overrides config)")
    ap.add_argument("--ambient", type=float, help="Room temperature in C (overrides config)")
    ap.add_argument("--threads", type=int, help="Thread count (overrides config)")
    ap.add_argument("--idle", type=int, help="Idle seconds before the run (overrides config)")
    ap.add_argument("--idle-until", type=float, help="Idle until SoC temp <= this C (overrides config idle_until_c)")
    ap.add_argument("--out", default="results/raw", help="Output folder for raw JSON")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    for key, val in [("board", args.board), ("cooling", args.cooling), ("ambient_c", args.ambient),
                     ("threads", args.threads), ("idle_s", args.idle), ("idle_until_c", args.idle_until)]:
        if val is not None:
            cfg[key] = val
    cfg.setdefault("threads", os.cpu_count() or 1)

    if sysinfo._run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"]) == "no":
        raise SystemExit("System clock not synced yet (Pi has no RTC battery); wait a minute and retry - clock not synced")
    result = run(cfg)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, result["run_id"] + ".json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    lat, th = result["latency"], result["thermal"]
    print(f"Saved {path}")
    print(f"median {lat['median_ms']} ms | p95 {lat['p95_ms']} ms | {lat['throughput_per_s']}/s | "
          f"n={lat['n']} | max temp {th['temp_max_c']} C | min freq {th['freq_min_mhz']} MHz | "
          f"throttled {result['throttled_after']}")
    if th.get("undervoltage_seen"):
        print("WARNING: under-voltage during this run. Do not use this result; fix the power supply and run it again.")


if __name__ == "__main__":
    main()
