from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path

POWER_PATTERN = re.compile(r"\b([A-Z][A-Z0-9_]+) (\d+)mW/(\d+)mW")
TEMP_PATTERN = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C\b")
RAM_PATTERN = re.compile(r"RAM (\d+)/(\d+)MB")
GPU_PATTERN = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+)\]?)?")
CPU_PATTERN = re.compile(r"CPU \[([^\]]*)\]")
TIMESTAMP_PATTERN = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})")


def parse_line(line: str) -> dict:
    sample: dict = {}
    match = TIMESTAMP_PATTERN.match(line)
    if match:
        sample["ts"] = match.group(1)
    for name, instant_mw, _average_mw in POWER_PATTERN.findall(line):
        sample[f"power_{name.lower()}_mw"] = int(instant_mw)
    for name, temperature in TEMP_PATTERN.findall(line):
        sample[f"temp_{name.lower()}_c"] = float(temperature)
    match = RAM_PATTERN.search(line)
    if match:
        sample["ram_used_mb"], sample["ram_total_mb"] = int(match.group(1)), int(match.group(2))
    match = GPU_PATTERN.search(line)
    if match:
        sample["gpu_util_pct"] = int(match.group(1))
        if match.group(2):
            sample["gpu_freq_mhz"] = int(match.group(2))
    match = CPU_PATTERN.search(line)
    if match:
        loads = [int(core.split("%")[0]) for core in match.group(1).split(",") if "%" in core]
        if loads:
            sample["cpu_util_mean_pct"] = sum(loads) / len(loads)
            sample["cpu_util_max_pct"] = max(loads)
    return sample


def energy_j(samples: list[dict], duration_s: float, rail: str = "power_vdd_in_mw") -> float | None:
    values = [sample[rail] for sample in samples if rail in sample]
    if not values:
        return None
    return sum(values) / len(values) / 1000.0 * duration_s


def read_log(path: Path) -> list[dict]:
    return [parse_line(line) for line in Path(path).read_text().splitlines() if line.strip()]


class Logger:
    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.process = None
        self.path: Path | None = None

    def start(self, path: Path) -> None:
        executable = shutil.which("tegrastats")
        if executable is None:
            raise RuntimeError("tegrastats not found (not a Jetson?)")
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen([executable, "--interval", str(self.interval_ms)], stdout=open(path, "w"),
                                     stderr=subprocess.DEVNULL)
        self.t_start = time.time()

    def stop(self) -> list[dict]:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.t_stop = time.time()
        if self.path is None or not self.path.exists():
            return []
        return read_log(self.path)
