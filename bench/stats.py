"""Latency statistics (pure Python so it runs anywhere)."""
import math


def percentile(sorted_vals, p):
    """Linear-interpolated percentile, p in [0, 100]."""
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarise_ms(latencies_ms):
    v = sorted(latencies_ms)
    n = len(v)
    mean = sum(v) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1)) if n > 1 else 0.0
    r = lambda x: round(x, 4)
    return {
        "n": n,
        "median_ms": r(percentile(v, 50)),
        "p95_ms": r(percentile(v, 95)),
        "p99_ms": r(percentile(v, 99)),
        "mean_ms": r(mean),
        "std_ms": r(std),
        "min_ms": r(v[0]),
        "max_ms": r(v[-1]),
        "throughput_per_s": r(1000.0 / mean) if mean > 0 else None,
    }
