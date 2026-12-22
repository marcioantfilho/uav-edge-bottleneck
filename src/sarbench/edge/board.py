from __future__ import annotations

import glob
import re
import shutil
import subprocess
import time
from pathlib import Path


def run_command(command: list[str], check: bool = False, timeout: int = 30) -> str:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=check)
        return (completed.stdout + completed.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return f"ERR {error}"


def thermal_zones() -> dict[str, float]:
    temperatures = {}
    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            name = Path(zone, "type").read_text().strip()
            temperatures[name] = int(Path(zone, "temp").read_text()) / 1000.0
        except (OSError, ValueError):
            continue
    return temperatures


def hottest() -> float:
    return max(thermal_zones().values(), default=0.0)


def gpu_freq() -> dict:
    for device in sorted(glob.glob("/sys/class/devfreq/*")):
        name = Path(device).name
        if "gpu" in name or "gv11b" in name or "ga10b" in name or name.startswith("17000000"):
            try:
                return {"devfreq": name, "cur_hz": int(Path(device, "cur_freq").read_text()),
                        "max_hz": int(Path(device, "max_freq").read_text())}
            except (OSError, ValueError):
                continue
    return {}


def power_modes() -> dict[str, int]:
    modes = {}
    conf_path = Path("/etc/nvpmodel.conf")
    if conf_path.exists():
        for match in re.finditer(r"<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=([^\s>]+)", conf_path.read_text()):
            modes[match.group(2)] = int(match.group(1))
    return modes


def current_mode() -> str:
    return run_command(["nvpmodel", "-q"])


def set_mode(name: str) -> str:
    modes = power_modes()
    if name not in modes:
        raise SystemExit(f"STOP: power mode {name} not in {sorted(modes)}")
    output = run_command(["nvpmodel", "-m", str(modes[name])], timeout=60)
    time.sleep(2)
    return output


def lock_clocks() -> str:
    """Locks clocks and runs the fan at full speed: with the default "quiet" fan profile the idle board sits above 50 C."""
    return run_command(["jetson_clocks", "--fan"], timeout=60)


def environment() -> dict:
    jetpack = run_command(["dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"])
    info = {"l4t": Path("/etc/nv_tegra_release").read_text().strip() if Path("/etc/nv_tegra_release").exists() else None,
           "jetpack": jetpack, "kernel": run_command(["uname", "-r"]), "nvpmodel": current_mode(),
           "clocks": run_command(["jetson_clocks", "--show"]), "hostname": run_command(["hostname"]),
           "thermal_c": thermal_zones(), "gpu": gpu_freq(), "fan": _fan()}
    try:
        import tensorrt
        info["tensorrt"] = tensorrt.__version__
    except ImportError:
        info["tensorrt"] = None
    info["trtexec"] = shutil.which("trtexec") or ("/usr/src/tensorrt/bin/trtexec"
                                                  if Path("/usr/src/tensorrt/bin/trtexec").exists() else None)
    return info


def _fan() -> dict:
    readings = {}
    for path in glob.glob("/sys/class/hwmon/hwmon*/pwm1") + glob.glob("/sys/devices/platform/pwm-fan/hwmon/hwmon*/pwm1"):
        try:
            readings[path] = int(Path(path).read_text())
        except (OSError, ValueError):
            pass
    return readings


def cool_down(cool_to: float, timeout_s: float) -> dict:
    if any(pwm < 255 for pwm in _fan().values()):
        lock_clocks()
    time_start = time.time()
    while (hottest_c := hottest()) > cool_to and time.time() - time_start < timeout_s:
        time.sleep(5)
    return {"cooldown_s": round(time.time() - time_start, 1), "start_max_temp_c": hottest_c, "cooled_ok": hottest_c <= cool_to,
            "fan_pwm": _fan()}
