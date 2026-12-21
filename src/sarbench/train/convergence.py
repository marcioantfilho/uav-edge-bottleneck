from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

from .run import jobs


def ultralytics_curve(path: Path) -> list[float]:
    with open(path, newline="") as handle:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(handle)]
    return [float(row["metrics/mAP50(B)"]) for row in rows if row.get("metrics/mAP50(B)") not in (None, "")]


def detr_log_curve(path: Path) -> list[float]:
    curve = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        entry = json.loads(line)
        coco_stats = entry.get("test_coco_eval_bbox")
        if coco_stats and len(coco_stats) > 1:
            curve.append(float(coco_stats[1]))
    return curve


def torchvision_curve(path: Path) -> list[float]:
    return [float(entry["val_ap50_tiles"]) for entry in json.loads(path.read_text())]


READERS = (("results.csv", ultralytics_curve), ("log.txt", detr_log_curve), ("log.json", torchvision_curve))


def find_curve(train_dir: Path) -> tuple[str, list[float]]:
    for file_name, reader in READERS:
        candidates = sorted(train_dir.rglob(file_name))
        if candidates:
            return str(candidates[0]), reader(candidates[0])
    raise FileNotFoundError(f"no validation curve under {train_dir}")


def check_curve(curve: list[float], window_fraction: float, min_gain: float) -> dict:
    if len(curve) < 2:
        return {"epochs": len(curve), "converged": None, "reason": "fewer than 2 validation points"}
    window = max(1, math.ceil(window_fraction * len(curve)))
    best_before = max(curve[:len(curve) - window])
    best_in_window = max(curve[len(curve) - window:])
    gain = best_in_window - best_before
    return {"epochs": len(curve), "window": window, "best_before_window": best_before, "best_in_window": best_in_window,
            "gain_in_window": gain, "converged": gain <= min_gain}


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--tier", nargs="*")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    rule = config["convergence"]
    runs_root = Path(os.path.expandvars(config["runs_root"]))
    report = []
    for job in jobs(config, args.tier):
        run_dir = runs_root / job["id"]
        if not (run_dir / "DONE").exists():
            continue
        try:
            source, curve = find_curve(run_dir / "train")
            result = {"id": job["id"], "source": source, **check_curve(curve, rule["window_fraction"], rule["min_gain_ap50"])}
        except FileNotFoundError as error:
            result = {"id": job["id"], "converged": None, "reason": str(error)}
        report.append(result)
        print(f"{job['id']}: converged={result['converged']} gain={result.get('gain_in_window')}", file=sys.stderr)
    out_path = runs_root / "convergence.json"
    out_path.write_text(json.dumps({"rule": rule, "runs": report}, indent=2))
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
