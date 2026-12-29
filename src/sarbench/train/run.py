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


CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt")  # .ckpt: the periodic and last checkpoints of RF-DETR (PyTorch Lightning)


def prune_checkpoints(train_dir: Path, keep: Path | None) -> int:
    """Deletes every checkpoint (.pt, .pth, .ckpt) under train_dir except keep; returns the bytes freed."""
    if not train_dir.is_dir():
        return 0
    keep_resolved = keep.resolve() if keep else None
    freed = 0
    for path in sorted(train_dir.rglob("*")):
        if path.suffix in CHECKPOINT_SUFFIXES and path.is_file() and not path.is_symlink() and path.resolve() != keep_resolved:
            freed += path.stat().st_size
            path.unlink()
    return freed


def run_job(job: dict, config: dict, models_config: dict, smoke: bool) -> dict:
    model_config = models_config["models"][job["model"]]
    tile = model_config.get("tile", config["tile"])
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
    return finalize(record, model_config, config, run_dir, best)


def finalize(record: dict, model_config: dict, config: dict, run_dir: Path, best: Path) -> dict:
    """Export after training: FP32 ONNX, FP16 ONNX, FP16 with the preprocessing folded, then DONE and runs.csv.

    For models that do not run on the Jetson (jetson: false), only the FP32 ONNX is required: a failure of the
    FP16 steps is recorded in DONE and the job still completes.
    """
    from ..export.export_onnx import export
    record["best"] = str(best)
    onnx_path = export(record["model"], model_config, best, run_dir / "model.onnx")
    record["onnx"] = str(onnx_path)
    record["onnx_sha256"] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    try:
        record.update(edge_variants(onnx_path, model_config, run_dir))
    except (SystemExit, Exception) as error:
        if model_config.get("jetson", True):
            raise
        record["onnx_fp16_error"] = f"{type(error).__name__}: {error}"
        print(f"accuracy-only model: FP16 variants skipped ({record['onnx_fp16_error']})", flush=True)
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


def edge_variants(onnx_path: Path, model_config: dict, run_dir: Path) -> dict:
    """FP16 ONNX and FP16 with the input preprocessing folded (the Jetson engines are built from these)."""
    import onnx
    from ..export.fold_preprocess import fold
    from ..export.sidecars import copy_layer_groups
    from ..export.to_fp16 import convert
    record = {}
    fp16_path = run_dir / "model_fp16.onnx"
    record["onnx_fp16_precision"] = convert(onnx_path, fp16_path)["result"]
    record["onnx_fp16"] = str(fp16_path)
    folded_path = run_dir / "model_fp16_u8.onnx"
    onnx.save(fold(onnx.load(str(fp16_path)), model_config.get("normalize", "unit")), str(folded_path))
    copy_layer_groups(onnx_path, fp16_path)
    copy_layer_groups(onnx_path, folded_path)
    record["onnx_fp16_u8"] = str(folded_path)
    return record


def finish_job(job_id: str, config: dict, models_config: dict, best: Path) -> dict:
    """Completes a run whose training ended but whose export failed, without training again.

    Outputs of the failed export are moved to failed_export/; the training record (commit, start) is kept and the
    commit that did the export is added as finish_git_commit.
    """
    run_dir = expand(config["runs_root"]) / job_id
    if (run_dir / "DONE").exists():
        raise SystemExit(f"STOP: {job_id} is already done")
    if not (run_dir / "job.json").exists() or not best.is_file():
        raise SystemExit(f"STOP: {job_id} has no job.json or no checkpoint {best}")
    record = json.loads((run_dir / "job.json").read_text())
    model_config = models_config["models"][record["model"]]
    train_files = [path for path in (run_dir / "train").rglob("*") if path.is_file()]
    train_end = max(path.stat().st_mtime for path in train_files)
    from datetime import datetime
    start = datetime.strptime(record["start"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    record["train_h"] = round((train_end - start) / 3600, 3)
    failed = run_dir / "failed_export"
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "job.json":
            failed.mkdir(exist_ok=True)
            shutil.move(str(path), failed / path.name)
    state = git_state()
    record.update(finished_by="run.py --finish (export after a failed export)", finish_git_commit=state["git_commit"],
                  finish_git_dirty=state["git_dirty"])
    return finalize(record, model_config, config, run_dir, best)


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--tier", nargs="*")
    parser.add_argument("--only", nargs="*", help="job ids set/model/sSEED")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on a small fraction: checks the whole path")
    parser.add_argument("--finish", metavar="JOB_ID", help="export a run whose training ended but whose export failed")
    parser.add_argument("--best", type=Path, help="with --finish: the best checkpoint of that run")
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
    if args.finish:
        if not args.best:
            raise SystemExit("STOP: --finish needs --best")
        record = finish_job(args.finish, config, models_config, args.best)
        print(json.dumps({key: record.get(key) for key in ("id", "train_h", "onnx", "onnx_fp16_error")}), flush=True)
        return 0
    for job in job_list:
        print(f"=== {job['id']} (tier {job['tier']})", flush=True)
        record = run_job(job, config, models_config, args.smoke)
        print(json.dumps({key: record.get(key) for key in ("id", "train_h", "onnx")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
