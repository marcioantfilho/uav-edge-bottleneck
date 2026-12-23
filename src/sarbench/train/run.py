from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


def expand(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def git_state() -> dict:
    def git(*git_args):
        try:
            return subprocess.check_output(["git", *git_args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def jobs(config: dict, tiers: list[str] | None) -> list[dict]:
    expanded = []
    for block in config["jobs"]:
        if tiers and block["tier"] not in tiers:
            continue
        for set_name in block["sets"]:
            for model in block["models"]:
                for seed in block["seeds"]:
                    expanded.append({"tier": block["tier"], "set": set_name, "model": model, "seed": seed,
                                "id": f"{set_name}/{model}/s{seed}"})
    seen, unique = set(), []
    for job in expanded:
        if job["id"] not in seen:
            seen.add(job["id"])
            unique.append(job)
    return unique


def estimate_hours(config: dict, job_list: list[dict]) -> float:
    estimates = config["estimates_gpu_h"]
    return sum(estimates["per_model_union"][job["model"]] * estimates["set_scale"].get(job["set"], 1.0) for job in job_list)


def train_ultralytics(job, model_config, train_config, set_dir: Path, run_dir: Path, smoke: bool) -> Path:
    from ultralytics import RTDETR, YOLO
    model_class = RTDETR if model_config.get("class") == "RTDETR" else YOLO
    model = model_class(model_config["weights"])
    hyperparams = {**train_config["defaults"], **model_config.get("train", {})}
    if smoke:
        hyperparams.update(epochs=1, fraction=0.02)
    model.train(data=str(set_dir / "yolo" / "data.yaml"), imgsz=model_config["input_size"], seed=job["seed"],
                deterministic=True, project=str(run_dir), name="train", exist_ok=False, **hyperparams)
    best = run_dir / "train" / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"no best.pt in {run_dir}")
    return best


def train_rfdetr(job, model_config, train_config, set_dir: Path, run_dir: Path, smoke: bool) -> Path:
    import rfdetr
    model_class = getattr(rfdetr, model_config["class"])
    hyperparams = dict(model_config.get("train", {}))
    if smoke:
        hyperparams.update(epochs=1)
    try:
        from rfdetr.config import TrainConfig
        has_seed = "seed" in getattr(TrainConfig, "model_fields", {})
    except ImportError:
        has_seed = False
    if has_seed:
        hyperparams["seed"] = job["seed"]
    else:
        import random as random_module

        import numpy as numpy_module
        import torch as torch_module
        random_module.seed(job["seed"])
        numpy_module.random.seed(job["seed"])
        torch_module.manual_seed(job["seed"])
    model = model_class(resolution=model_config["input_size"])
    model.train(dataset_dir=str(set_dir / "rfdetr"), output_dir=str(run_dir / "train"), **hyperparams)
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        checkpoint = run_dir / "train" / name
        if checkpoint.exists():
            return checkpoint
    raise RuntimeError(f"no best checkpoint in {run_dir / 'train'}")


def merge_nested(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_nested(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_repo_config(path: Path) -> dict:
    """A D-FINE/DEIM YAML with its __include__ chain resolved (includes are relative to the including file)."""
    import yaml
    config = yaml.safe_load(path.read_text()) or {}
    merged: dict = {}
    for include in config.pop("__include__", []):
        merged = merge_nested(merged, load_repo_config((path.parent / include).resolve()))
    return merge_nested(merged, config)


def scaled_schedule(base: dict, epochs: int) -> dict:
    """Overrides that move every epoch milestone of the repository's COCO recipe in proportion to the new length."""
    key = next((name for name in ("epochs", "epoches") if name in base), None)
    if key is None:
        raise SystemExit("STOP: the repository configuration has no epochs/epoches key")
    base_epochs = base[key]

    def scale(value):
        if isinstance(value, list):
            return [scale(item) for item in value]
        return max(0, min(epochs, round(value * epochs / base_epochs)))

    overrides: dict = {key: epochs}
    loader = base.get("train_dataloader", {})
    policy_epoch = loader.get("dataset", {}).get("transforms", {}).get("policy", {}).get("epoch")
    if policy_epoch is not None:
        overrides["train_dataloader"] = {"dataset": {"transforms": {"policy": {"epoch": scale(policy_epoch)}}}}
    collate = {name: scale(loader["collate_fn"][name]) for name in ("stop_epoch", "mixup_epochs", "copyblend_epochs")
               if name in loader.get("collate_fn", {})}
    if collate:
        overrides = merge_nested(overrides, {"train_dataloader": {"collate_fn": collate}})
    if "flat_epoch" in base:
        overrides["flat_epoch"] = scale(base["flat_epoch"])
    if "no_aug_epoch" in base:
        overrides["no_aug_epoch"] = epochs - collate["stop_epoch"] if "stop_epoch" in collate else scale(base["no_aug_epoch"])
    matcher_epoch = base.get("DEIMCriterion", {}).get("matcher", {}).get("matcher_change_epoch")
    if matcher_epoch is not None:
        overrides["DEIMCriterion"] = {"matcher": {"matcher_change_epoch": scale(matcher_epoch)}}
    return overrides


def train_dfine(job, model_config, train_config, set_dir: Path, run_dir: Path, smoke: bool) -> Path:
    import yaml
    repo = expand(model_config["repo_dir"])
    if not (repo / "train.py").exists():
        raise SystemExit(f"STOP: {repo} is not a D-FINE / DEIM checkout (see README, section 5.2)")
    hyperparams = dict(model_config.get("train", {}))
    epochs = 1 if smoke else hyperparams.get("epochs")
    dfine_config = {"__include__": [str(repo / model_config["base_config"])],
           "output_dir": str(run_dir / "train"),
           "num_classes": 1, "remap_mscoco_category": False,
           "train_dataloader": {"dataset": {"img_folder": "/", "ann_file": str(set_dir / "dfine" / "train.json")},
                                "total_batch_size": hyperparams.get("batch", 8)},
           "val_dataloader": {"dataset": {"img_folder": "/", "ann_file": str(set_dir / "dfine" / "val.json")},
                              "total_batch_size": hyperparams.get("batch", 8)},
           "find_unused_parameters": True}
    if epochs:
        dfine_config = merge_nested(dfine_config, scaled_schedule(load_repo_config(repo / model_config["base_config"]), epochs))
    for key in ("flat_epoch", "no_aug_epoch", "warmup_iter"):
        if key in hyperparams:
            dfine_config[key] = hyperparams[key]
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "dfine_config.yml"
    config_path.write_text(yaml.safe_dump(dfine_config, sort_keys=False))
    command = ["torchrun", "--master_port", str(29500 + job["seed"]), "--nproc_per_node", "1", "train.py",
           "-c", str(config_path), "--use-amp", "--seed", str(job["seed"]), "-t", str(expand(model_config["weights"]))]
    with open(run_dir / "train.log", "w") as handle:
        completed = subprocess.run(command, cwd=repo, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"D-FINE/DEIM training failed ({completed.returncode}); see {run_dir / 'train.log'}")
    best = run_dir / "train" / "best_stg2.pth"
    if not best.exists():
        best = run_dir / "train" / "best_stg1.pth"
    if not best.exists():
        raise RuntimeError(f"no best checkpoint in {run_dir / 'train'}")
    return best


def train_torchvision(job, model_config, train_config, set_dir: Path, run_dir: Path, smoke: bool) -> Path:
    from .tv_detection import train as tv_train
    hyperparams = dict(model_config.get("train", {}))
    if smoke:
        hyperparams.update(epochs=1, limit=64)
    return tv_train(set_dir / "coco", run_dir / "train", model_config, job["seed"], **hyperparams)


FRAMEWORKS = {"ultralytics": train_ultralytics, "rfdetr": train_rfdetr, "dfine": train_dfine,
              "torchvision": train_torchvision}


def env_versions() -> dict:
    versions = {"python": sys.version.split()[0], "host": platform.node()}
    for module in ("torch", "torchvision", "ultralytics", "rfdetr", "onnx", "onnxruntime"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:
            versions[module] = None
    try:
        import torch
        versions["cuda"] = torch.version.cuda
        versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return versions


def prune_checkpoints(train_dir: Path, keep: Path | None) -> int:
    """Deletes every .pt/.pth file under train_dir except keep; returns the bytes freed."""
    if not train_dir.is_dir():
        return 0
    keep_resolved = keep.resolve() if keep else None
    freed = 0
    for path in sorted(train_dir.rglob("*")):
        if path.suffix in (".pt", ".pth") and path.is_file() and not path.is_symlink() and path.resolve() != keep_resolved:
            freed += path.stat().st_size
            path.unlink()
    return freed


def run_job(job: dict, config: dict, models_config: dict, smoke: bool) -> dict:
    from ..export.export_onnx import export
    model_config = models_config["models"][job["model"]]
    tile = config["tile"]
    set_dir = expand(config["sets_root"]) / f"t{tile}" / job["set"]
    run_dir = expand(config["runs_root"]) / ("smoke" if smoke else "") / job["id"]
    if (run_dir / "DONE").exists():
        return json.loads((run_dir / "DONE").read_text())
    if run_dir.exists():
        stale = run_dir.with_name(run_dir.name + f"_interrupted_{time.strftime('%Y%m%dT%H%M%S')}")
        shutil.move(str(run_dir), stale)
        if config.get("keep_only_best_checkpoint", True):
            prune_checkpoints(stale / "train", None)
    run_dir.mkdir(parents=True)
    time_start = time.time()
    record = {**job, "framework": model_config["framework"], "smoke": smoke, "set_dir": str(set_dir),
           "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **git_state(), **env_versions()}
    (run_dir / "job.json").write_text(json.dumps(record, indent=2))
    best = FRAMEWORKS[model_config["framework"]](job, model_config, config, set_dir, run_dir, smoke)
    record["train_h"] = round((time.time() - time_start) / 3600, 3)
    record["best"] = str(best)
    onnx_path = export(job["model"], model_config, best, run_dir / "model.onnx")
    record["onnx"] = str(onnx_path)
    record["onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    from ..export.to_fp16 import convert
    fp16_path = run_dir / "model_fp16.onnx"
    record["onnx_fp16_precision"] = convert(onnx_path, fp16_path)["result"]
    record["onnx_fp16"] = str(fp16_path)
    import onnx
    from ..export.fold_preprocess import fold
    folded_path = run_dir / "model_fp16_u8.onnx"
    onnx.save(fold(onnx.load(str(fp16_path)), model_config.get("normalize", "unit")), str(folded_path))
    from ..export.sidecars import copy_layer_groups
    copy_layer_groups(onnx_path, fp16_path)
    copy_layer_groups(onnx_path, folded_path)
    record["onnx_fp16_u8"] = str(folded_path)
    if config.get("keep_only_best_checkpoint", True):
        record["pruned_checkpoints_gb"] = round(prune_checkpoints(run_dir / "train", best) / 1e9, 2)
    record["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (run_dir / "DONE").write_text(json.dumps(record, indent=2))
    runs_csv = expand(config["runs_root"]) / "runs.csv"
    is_new = not runs_csv.exists()
    with open(runs_csv, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record), extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(record)
    return record


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--tier", nargs="*")
    parser.add_argument("--only", nargs="*", help="job ids set/model/sSEED")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on a small fraction: checks the whole path")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    models_config = yaml.safe_load(args.models.read_text())
    job_list = jobs(config, args.tier)
    if args.only:
        job_list = [job for job in job_list if job["id"] in args.only] or [
            {"tier": "manual", "set": job_id.split("/")[0], "model": job_id.split("/")[1], "seed": int(job_id.split("/")[2][1:]),
             "id": job_id} for job_id in args.only]
    if args.list:
        for job in job_list:
            done = (expand(config["runs_root"]) / job["id"] / "DONE").exists()
            print(f"{'done' if done else 'todo'}  tier {job['tier']}  {job['id']}")
        pending = [job for job in job_list if not (expand(config["runs_root"]) / job["id"] / "DONE").exists()]
        print(f"{len(job_list)} jobs, {len(pending)} pending, estimated {estimate_hours(config, pending):.0f} GPU-h pending "
              f"(reference GPU: {config['estimates_gpu_h']['reference_gpu']})", file=sys.stderr)
        return 0
    if not git_state()["git_commit"] or (git_state()["git_dirty"] and not args.smoke):
        raise SystemExit("STOP: commit the repository first (training runs record the commit)")
    for job in job_list:
        print(f"=== {job['id']} (tier {job['tier']})", flush=True)
        record = run_job(job, config, models_config, args.smoke)
        print(json.dumps({key: record.get(key) for key in ("id", "train_h", "onnx")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
