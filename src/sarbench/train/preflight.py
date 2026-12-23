from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

PACKAGES = ("torch", "torchvision", "ultralytics", "rfdetr", "onnx", "onnxsim", "modelopt", "pycocotools", "cv2", "numpy",
            "PIL", "yaml")


class Report:

    def __init__(self):
        self.problems, self.warnings, self.facts = [], [], {}

    def problem(self, text: str) -> None:
        self.problems.append(text)
        print("PROBLEM:", text, flush=True)

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        print("WARNING:", text, flush=True)

    def fact(self, key: str, value) -> None:
        self.facts[key] = value
        print(f"{key}: {value}", flush=True)


def check_environment(report: Report, min_free_gb: float) -> None:
    for variable in ("SAR_DATA", "SAR_RUNS", "SAR_CODE"):
        value = os.environ.get(variable)
        if not value:
            report.problem(f"${variable} is not set")
        elif not Path(value).is_dir():
            report.problem(f"${variable}={value} is not a directory")
        else:
            report.fact(variable, value)
    runs = os.environ.get("SAR_RUNS")
    if runs and Path(runs).is_dir():
        free_gb = shutil.disk_usage(runs).free / 1e9
        report.fact("free_gb_at_SAR_RUNS", round(free_gb, 1))
        if free_gb < min_free_gb:
            report.problem(f"only {free_gb:.0f} GB free at $SAR_RUNS; the plan needs about {min_free_gb:.0f} GB")
    if Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists() and Path("/mnt/c").is_dir():
        host_free_gb = shutil.disk_usage("/mnt/c").free / 1e9
        report.fact("free_gb_on_windows_C", round(host_free_gb, 1))
        if host_free_gb < min_free_gb:
            report.problem(f"only {host_free_gb:.0f} GB free on the Windows C: drive that holds the WSL disk; "
                           f"the plan needs about {min_free_gb:.0f} GB")


def check_git(report: Report) -> None:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        report.problem("not inside the git checkout of the study")
        return
    report.fact("git_commit", commit)
    if dirty:
        report.problem("the checkout has uncommitted changes; runs would record a dirty state")


def check_gpu(report: Report, min_memory_gb: float, burn_in_s: float) -> None:
    try:
        smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                                      text=True).strip().splitlines()[0]
        name, memory_mib, driver = [field.strip() for field in smi.split(",")]
        report.fact("gpu", name)
        report.fact("gpu_driver", driver)
        if float(memory_mib) / 1024 < min_memory_gb:
            report.problem(f"GPU has {float(memory_mib) / 1024:.1f} GB; the batch sizes in configs assume {min_memory_gb:.0f} GB")
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        report.problem("nvidia-smi failed: no NVIDIA driver?")
        return
    try:
        import torch
    except ImportError:
        report.problem("torch is not installed")
        return
    report.fact("torch", f"{torch.__version__} (CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        report.problem("torch.cuda.is_available() is False")
        return
    major, minor = torch.cuda.get_device_capability(0)
    device_arch = f"sm_{major}{minor}"
    compiled = torch.cuda.get_arch_list()
    report.fact("gpu_arch", device_arch)
    if device_arch not in compiled and f"compute_{major}{minor}" not in compiled:
        report.problem(f"this torch build has no kernels for {device_arch} (it has {compiled}); "
                       "install a build for CUDA 12.8 or newer (README, section 6.1)")
        return
    try:
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(64, 64, 3, padding=1)).cuda()
        attention = torch.nn.MultiheadAttention(256, 8, batch_first=True).cuda()
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(attention.parameters()), lr=1e-4)
        images, tokens = torch.rand(8, 3, 640, 640, device="cuda"), torch.rand(8, 400, 256, device="cuda")
        steps, time_start = 0, time.time()
        while time.time() - time_start < burn_in_s:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(images).float().mean() + attention(tokens, tokens, tokens)[0].float().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps += 1
        torch.cuda.synchronize()
        if not torch.isfinite(loss):
            report.problem("the GPU burn-in produced a non-finite loss")
        report.fact("gpu_burn_in_steps", steps)
        report.fact("gpu_peak_memory_gb", round(torch.cuda.max_memory_allocated() / 1e9, 2))
    except Exception as error:
        report.problem(f"GPU burn-in failed: {error}")


def check_packages(report: Report) -> None:
    for package in PACKAGES:
        try:
            module = importlib.import_module(package)
            report.fact(f"package_{package}", getattr(module, "__version__", "ok"))
        except Exception as error:
            report.problem(f"cannot import {package}: {error}")


def check_models(report: Report, models_config: dict, train_config: dict, tiers: list[str]) -> None:
    from .run import expand, jobs
    needed = {job["model"] for job in jobs(train_config, tiers)}
    for name in sorted(needed):
        spec = models_config["models"][name]
        if "repo_dir" in spec:
            repo = expand(spec["repo_dir"])
            if not (repo / ".git").exists():
                report.problem(f"{name}: {repo} is not a git checkout")
            else:
                commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
                report.fact(f"{name}_repo_commit", commit)
                patch = spec.get("repo_patch")
                if patch and subprocess.run(["git", "-C", str(repo), "apply", "--reverse", "--check", str(Path(patch).resolve())],
                                            capture_output=True).returncode:
                    report.problem(f"{name}: {patch} is not applied in {repo} (git -C {repo} apply {Path(patch).resolve()})")
        weights = spec.get("weights")
        if weights and ("/" in weights or "$" in weights) and not expand(weights).exists():
            report.problem(f"{name}: weights {expand(weights)} not found")


def check_internet(report: Report) -> None:
    for host in ("github.com", "pypi.org"):
        try:
            socket.create_connection((host, 443), timeout=5).close()
        except OSError:
            report.warn(f"cannot reach {host}:443; Ultralytics and RF-DETR download COCO weights on first use")


def check_data(report: Report) -> None:
    from ..data.verify import main as verify_main
    print("-- datasets (sizes and existence; run `python -m sarbench.data.verify` for full hashes)", flush=True)
    if verify_main(["--quick"]):
        report.problem("datasets incomplete (see the lines above)")


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--tier", nargs="*", default=["A", "X", "B", "X2"])
    parser.add_argument("--min-free-gb", type=float, default=120)
    parser.add_argument("--min-gpu-memory-gb", type=float, default=11)
    parser.add_argument("--burn-in-s", type=float, default=60)
    parser.add_argument("--out", type=Path, default=Path("results/env/train_preflight.json"))
    args = parser.parse_args(argv)
    report = Report()
    check_git(report)
    check_environment(report, args.min_free_gb)
    check_packages(report)
    check_gpu(report, args.min_gpu_memory_gb, args.burn_in_s)
    check_models(report, yaml.safe_load(args.models.read_text()), yaml.safe_load(args.train.read_text()), args.tier)
    check_internet(report)
    check_data(report)
    if not Path("requirements/train.lock").exists():
        report.warn("requirements/train.lock missing; freeze it (pip freeze > requirements/train.lock) before tier A")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "problems": report.problems,
                                    "warnings": report.warnings, "facts": report.facts}, indent=2))
    print("OK" if not report.problems else f"{len(report.problems)} problem(s), {len(report.warnings)} warning(s)")
    return 1 if report.problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
