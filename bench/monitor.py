"""Background sampler for SoC temperature and CPU frequency during a run."""
import functools
import operator
import shutil
import subprocess
import threading
import time

TEMP_PATH = "/sys/class/thermal/thermal_zone0/temp"
FREQ_PATH = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"


def read_temp_c():
    try:
        with open(TEMP_PATH) as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def read_freq_mhz():
    try:
        with open(FREQ_PATH) as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


_VCGENCMD = shutil.which("vcgencmd")


def read_arm_clock_mhz():
    """Actual ARM clock from the Pi firmware. scaling_cur_freq shows the requested clock and
    stays at the maximum while the firmware throttles, so this is the number to trust on a Pi."""
    if not _VCGENCMD:
        return None
    try:
        out = subprocess.run([_VCGENCMD, "measure_clock", "arm"], capture_output=True, text=True, timeout=2)
        return round(int(out.stdout.strip().split("=")[1]) / 1e6, 1)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def read_throttled_now():
    """Live Pi power/thermal flags (bits 0-3 of get_throttled): under-voltage, freq capped, throttled, soft temp limit."""
    if not _VCGENCMD:
        return None
    try:
        out = subprocess.run([_VCGENCMD, "get_throttled"], capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip().split("=")[1], 16) & 0xF
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Monitor:
    def __init__(self, interval_s=0.5):
        self.interval_s = interval_s
        self.samples = []  # (t_offset_s, temp_c, freq_requested_mhz, arm_clock_mhz, live_throttle_bits)
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None

    def _loop(self):
        while not self._stop.is_set():
            self.samples.append(
                (round(time.perf_counter() - self._t0, 3), read_temp_c(), read_freq_mhz(), read_arm_clock_mhz(), read_throttled_now())
            )
            self._stop.wait(self.interval_s)

    def start(self):
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def summary(self):
        temps = sorted(s[1] for s in self.samples if s[1] is not None)
        req = sorted(s[2] for s in self.samples if s[2] is not None)
        arm = sorted(s[3] for s in self.samples if len(s) > 3 and s[3] is not None)
        freqs = arm or req  # actual clock when available

        def med(v):
            return v[len(v) // 2] if v else None

        return {
            "temp_max_c": temps[-1] if temps else None,
            "temp_median_c": med(temps),
            "freq_min_mhz": freqs[0] if freqs else None,
            "freq_median_mhz": med(freqs),
            "freq_source": "vcgencmd measure_clock arm" if arm else "scaling_cur_freq",
            "freq_requested_min_mhz": req[0] if req else None,
            "undervoltage_seen": any(len(x) > 4 and x[4] is not None and x[4] & 0x1 for x in self.samples),
            "throttle_bits_seen": hex(functools.reduce(operator.or_, (x[4] for x in self.samples if len(x) > 4 and x[4] is not None), 0)),
            "n_samples": len(self.samples),
        }
