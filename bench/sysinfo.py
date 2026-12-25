"""Collect a reproducible description of the device and software environment."""
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata


def _read(path):
    try:
        with open(path, "r", errors="ignore") as f:
            return f.read().strip().strip("\x00")
    except OSError:
        return None


def _run(cmd):
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def os_release():
    text = _read("/etc/os-release") or ""
    info = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k] = v.strip('"')
    return info.get("PRETTY_NAME")


def mem_total_mb():
    text = _read("/proc/meminfo") or ""
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 1024)
    return None


def package_versions(names):
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


_MEM = {0: 256, 1: 512, 2: 1024, 3: 2048, 4: 4096, 5: 8192, 6: 16384}


def pi_revision():
    """Raspberry Pi revision code from /proc/cpuinfo (no serial number is read) and the RAM it encodes."""
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("Revision"):
            code = line.split(":", 1)[1].strip()
            try:
                v = int(code, 16)
            except ValueError:
                return {"revision": code}
            info = {"revision": code}
            if v & (1 << 23):  # new-style revision code
                info["ram_mb_from_revision"] = _MEM.get((v >> 20) & 0x7)
            return info
    return None


def psu_max_current_ma():
    """Pi 5 firmware reports the current the PSU negotiated (5000 = 5 A official PSU, 3000 = 3 A)."""
    try:
        with open("/proc/device-tree/chosen/power/max_current", "rb") as f:
            return int.from_bytes(f.read(4), "big")
    except (OSError, ValueError):
        return None


def desktop_running():
    """True if a graphical session (labwc, wayfire, Xorg) is running; it uses some CPU and RAM."""
    names = {"labwc", "wayfire", "Xorg", "Xwayland"}
    try:
        for pid in os.listdir("/proc"):
            if pid.isdigit() and (_read(f"/proc/{pid}/comm") or "") in names:
                return True
    except OSError:
        return None
    return False


def fan_rpm():
    """Pi 5 fan speed (Active Cooler / case fan) if a fan is connected, else None."""
    import glob
    for p in glob.glob("/sys/devices/platform/cooling_fan/hwmon/*/fan1_input"):
        v = _read(p)
        if v and v.isdigit():
            return int(v)
    return None


def throttled():
    """Raspberry Pi only: raw get_throttled value, e.g. 'throttled=0x0'."""
    return _run(["vcgencmd", "get_throttled"])


def collect():
    return {
        "board_model": _read("/proc/device-tree/model") or platform.machine(),
        "os": os_release(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "mem_total_mb": mem_total_mb(),
        "cpu_max_mhz": (lambda v: int(v) / 1000 if v and v.isdigit() else None)(_read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")),
        "cpu_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "python": sys.version.split()[0],
        "packages": package_versions(
            ["numpy", "onnxruntime", "ai-edge-litert", "tflite-runtime", "tensorflow", "torch", "psutil"]
        ),
        "throttled": throttled(),
        "pi_revision": pi_revision(),
        "psu_max_current_ma": psu_max_current_ma(),
        "firmware": _run(["vcgencmd", "version"]),
        "boot_target": _run(["systemctl", "get-default"]),
        "desktop_running": desktop_running(),
        "fan_rpm": fan_rpm(),
        "clock_synced": _run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"]),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(collect(), indent=2))
