"""Turn an ESP32 capture log into raw result files with the same layout as the Raspberry Pi ones.
  python esp32/tools/to_results.py capture.log fast|generic [results/raw]      (run from the 03_bench folder)
The log has no clock, so every run carries the capture's start time and its place in the sequence.
"""
import datetime as dt, hashlib, json, os, sys
sys.path.insert(0, ".")
from bench.stats import summarise_ms

log, build, out = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "results/raw"
lines = open(log, errors="ignore").read().splitlines()
start = dt.datetime.strptime(next(l for l in lines if l.startswith("# capture started"))[18:].strip(), "%Y-%m-%dT%H:%M:%S%z").astimezone(dt.timezone.utc)
rows = [json.loads(l[l.index("ME:") + 3:]) for l in lines if "ME:{" in l]
boot = next(r for r in rows if r["type"] == "boot"); runs = [r for r in rows if r["type"] == "run"]
assert any(r["type"] == "done" for r in rows) and not any(r["type"] == "error" for r in rows) and all(r["ok"] for r in runs) and len(runs) == 12
cfgs = {k: json.load(open(f"configs/T11_{k}.json")) for k in ("kws", "vww", "ic", "ad")}
kernels = {"fast": "ESP-NN 1.6.0, MAC16 kernels on", "generic": "ESP-NN 1.6.0, MAC16 kernels off"}[build]
for i, r in enumerate(runs, 1):
    c = dict(cfgs[r["model"]]); lat = [x / 1000 for x in r["latencies_us"]]
    assert len(lat) == r["n"] and hashlib.sha256(open(f"esp32/main/models/{r['model']}.tflite", "rb").read()).hexdigest() == c["model_sha256"]
    c.update(board="esp32", cooling="none-open-air", backend="tflite-micro", threads=1, options={"kernels": kernels, "build": build}, idle_s=0, idle_until_c=None,
             notes="LilyGO T-Beam V1.2. One core. Timed on the chip around Invoke() only. Wi-Fi, Bluetooth and LoRa were never started. " + ("Made-up input." if boot["firmware"].startswith("0.1") else "20 real inputs in turn."))
    for k in ("idle_max_s",): c.pop(k, None)
    rid = f"{start:%Y%m%d-%H%M%S}-{i:02d}_esp32_{c['model_name']}_tflite-micro-{build}_int8_t1_none-open-air"
    res = {"schema": "edge-ai-bench/result/v1", "harness_version": f"esp32-{boot['firmware']}", "timestamp_utc": start.isoformat(timespec="seconds"),
           "timestamp_note": f"start of the capture; this was run {i} of {len(runs)}", "config": c,
           "system": {"board_model": "LilyGO T-Beam V1.2 (ESP32-D0WDQ6-V3)", "os": f"ESP-IDF {boot['idf']}", "cpu_count": boot["cores"], "cpu_max_mhz": boot["cpu_hz"] / 1e6,
                      "flash_bytes": boot["flash_bytes"], "psram_bytes": boot["psram_bytes"], "chip_revision": boot["chip_revision"], "packages": {"esp-tflite-micro": "1.4.4", "esp-nn": "1.6.0"}},
           "backend_info": {"arena_used_bytes": r["arena_used_bytes"], "arena_in": r["arena_in"], "model_bytes": r["model_bytes"]},
           "warmup_iters_done": r["warmup_iters"], "timed_seconds": r["timed_seconds"], "latency": summarise_ms(lat),
           "thermal": {"note": "not measured: this chip has no calibrated temperature sensor", "temp_max_c": None, "freq_min_mhz": None, "undervoltage_seen": None},
           "latencies_ms_stored_every": 1, "latencies_ms": lat, "run_id": rid}
    p = f"{out}/{rid}.json"; assert not os.path.exists(p), p
    json.dump(res, open(p, "w")); print(rid, res["latency"]["median_ms"])
