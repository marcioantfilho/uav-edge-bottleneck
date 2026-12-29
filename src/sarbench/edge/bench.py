from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import board
from .telemetry import Logger, energy_j


STAGES = ("decode_ms", "preprocess_ms", "h2d_ms", "compute_ms", "d2h_ms", "postprocess_ms")


def percentile_nearest_rank(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarise(rows: list[dict]) -> dict:
    summary = {}
    for stage in ("total_ms",) + STAGES + ("infer_ms",):
        values = [row[stage] for row in rows if row.get(stage) is not None]
        if values:
            summary[stage] = {"median": statistics.median(values), "mean": statistics.fmean(values),
                      "p95": percentile_nearest_rank(values, 0.95), "p99": percentile_nearest_rank(values, 0.99), "max": max(values)}
    medians = {stage: summary[stage]["median"] for stage in STAGES if stage in summary}
    if medians:
        bottleneck = max(medians, key=medians.get)
        summary["bottleneck_stage"] = bottleneck
        summary["bottleneck_share"] = medians[bottleneck] / sum(medians.values())
        summary["fps_sequential"] = 1000.0 / summary["total_ms"]["median"]
        summary["fps_pipelined_bound"] = 1000.0 / medians[bottleneck]
    return summary


class GpuClockWatch:

    def __init__(self):
        self.samples, self.stop_event = [], threading.Event()

    def __enter__(self):
        def loop():
            while not self.stop_event.is_set():
                self.samples.append((time.time(), board.gpu_freq().get("cur_hz"), board.hottest()))
                self.stop_event.wait(1.0)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc_info):
        self.stop_event.set()
        self.thread.join()


def load_frames(config: dict, limit: int | None) -> dict[str, list[tuple[str, bytes]]]:
    sets = {}
    for source in config["framesets"]:
        coco = json.loads(Path(os.path.expandvars(source["annotations"])).read_text())
        root = Path(os.path.expandvars(source["images_root"]))
        image_records = random.Random(config["seed"]).sample(coco["images"], min(source["frame_count"], len(coco["images"])))
        frames = [(image_record["file_name"], (root / image_record["file_name"]).read_bytes()) for image_record in image_records]
        sets[source["name"]] = frames[:limit] if limit else frames
    return sets


REPO = Path(__file__).resolve().parents[3]
_ENGINE_SHA256: dict[str, str] = {}


def provenance(engine: str) -> dict:
    """Commit and state of the repository, and the sha256 of the engine (hashed once per engine).

    The bench runs under sudo in a repository owned by the user, so git is told to trust it (safe.directory).
    """
    def git(*git_args):
        try:
            return subprocess.check_output(["git", "-c", f"safe.directory={REPO}", "-C", str(REPO), *git_args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    if engine not in _ENGINE_SHA256:
        _ENGINE_SHA256[engine] = hashlib.sha256(Path(engine).read_bytes()).hexdigest()
    commit = git("rev-parse", "HEAD")
    return {"git_commit": commit, "git_dirty": bool(git("status", "--porcelain")) if commit else None,
            "engine_sha256": _ENGINE_SHA256[engine]}


def run_one(item: dict, config: dict, models_config: dict, framesets: dict, out_dir: Path, dry_run: bool = False) -> dict:
    from ..infer.pipeline import ModelSpec, Pipeline, Strategy
    from .trt_runner import TrtRunner
    run_id = item["run_id"]
    if (out_dir / f"{run_id}.json").exists():
        return json.loads((out_dir / f"{run_id}.json").read_text())
    spec = ModelSpec.from_config(item["model"], models_config["models"][item["model"]])
    post_config = models_config["postprocess"]
    frames = framesets[item["frameset"]]
    if not dry_run:
        board.set_mode(item["power_mode"])
        board.lock_clocks()
    runner = TrtRunner(item["engine"])
    spec.max_batch, spec.input_size = runner.max_batch, runner.input_size
    pipeline = Pipeline(spec, runner, Strategy.parse(item["strategy"]), min_score=min_score_for(item, config), nms_iou=post_config["nms_iou"],
                    merge_iou=post_config["merge_iou"], merge_metric=post_config["merge_metric"], max_det_tile=post_config["max_det_tile"],
                    max_det=post_config["max_det"], batch=item["batch"], decoder=item.get("decoder", "cpu"))
    for index in range(config["warmup"]):
        pipeline.process(frames[index % len(frames)][1])
    cooling = board.cool_down(config["cool_to"], config["cool_timeout_s"]) if not dry_run else {"cooled_ok": True}
    locked_clock = board.gpu_freq()
    tegra_logger = Logger(config["tegrastats_ms"])
    if not dry_run:
        tegra_logger.start(out_dir / f"{run_id}_tegrastats.log")
    rows = []
    time_start = time.time()
    with GpuClockWatch() as watch:
        for frame_index in range(config["frames_per_run"]):
            name, data = frames[frame_index % len(frames)]
            boxes, scores, timings = pipeline.process(data)
            rows.append({"frame": frame_index, "image": name, "bytes": len(data), "n_boxes": len(boxes), **timings})
    wall_s = time.time() - time_start
    samples = tegra_logger.stop() if not dry_run else []
    runner.close()
    reference_hz = locked_clock.get("cur_hz") or 0
    slow_samples = [sample for sample in watch.samples if reference_hz and sample[1] is not None and sample[1] < 0.97 * reference_hz]
    reasons = []
    if not cooling.get("cooled_ok"):
        reasons.append(f"did not cool to {config['cool_to']} C")
    if slow_samples:
        reasons.append(f"{len(slow_samples)} samples with GPU clock < 97% of {reference_hz} Hz")
    energy = energy_j(samples, wall_s)
    summary = {"run_id": run_id, **item, "frames": len(rows), "wall_s": round(wall_s, 2), "valid": not reasons,
            "energy_method": "mean_power_times_wall_time",
            "reasons": reasons, "cool": cooling, "gpu_clock_ref": locked_clock,
            "energy_vdd_in_j": energy, "energy_per_frame_j": energy / len(rows) if energy and rows else None,
            "mean_power_vdd_in_w": (energy / wall_s) if energy else None,
            "peak_ram_mb": max((sample.get("ram_used_mb", 0) for sample in samples), default=None),
            "stats": summarise(rows), "env": board.environment() if not dry_run else {}, **provenance(item["engine"])}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{run_id}.csv", "w", newline="") as handle:
        keys = sorted({column for row in rows for column in row},
                      key=lambda column: (column not in ("frame", "image"), column))
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def idle_power(mode: str, seconds: int, out_dir: Path, interval_ms: int) -> dict:
    board.set_mode(mode)
    board.lock_clocks()
    tegra_logger = Logger(interval_ms)
    path = out_dir / f"idle_{mode}_{time.strftime('%Y%m%dT%H%M%S')}.log"
    tegra_logger.start(path)
    time.sleep(seconds)
    samples = tegra_logger.stop()
    energy = energy_j(samples, seconds)
    result = {"mode": mode, "seconds": seconds, "mean_power_vdd_in_w": energy / seconds if energy else None, "log": str(path),
              "energy_method": "mean_power_times_wall_time"}
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result


def recompute_energy(out_dir: Path) -> int:
    from .telemetry import read_log
    updated = 0
    for summary_path in sorted(out_dir.glob("*.json")):
        summary = json.loads(summary_path.read_text())
        if "energy_method" in summary:
            continue
        if summary_path.stem.startswith("idle_"):
            energy = energy_j(read_log(summary_path.with_suffix(".log")), summary["seconds"])
            summary["mean_power_vdd_in_w_nominal_interval"] = summary["mean_power_vdd_in_w"]
            summary["mean_power_vdd_in_w"] = energy / summary["seconds"] if energy else None
            summary["energy_method"] = "mean_power_times_wall_time"
            summary_path.write_text(json.dumps(summary, indent=2))
            updated += 1
            continue
        log_path = summary_path.with_name(summary_path.stem + "_tegrastats.log")
        if not log_path.exists():
            continue
        energy = energy_j(read_log(log_path), summary["wall_s"])
        summary["energy_vdd_in_j_nominal_interval"] = summary["energy_vdd_in_j"]
        summary["energy_vdd_in_j"] = energy
        summary["energy_per_frame_j"] = energy / summary["frames"] if energy and summary["frames"] else None
        summary["mean_power_vdd_in_w"] = energy / summary["wall_s"] if energy else None
        summary["energy_method"] = "mean_power_times_wall_time"
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        updated += 1
    return updated


def repeats_for(config: dict, mode: str) -> int:
    repeats = config.get("repeats", 1)
    return repeats.get(mode, 1) if isinstance(repeats, dict) else repeats


def operating_score(engine: dict, frameset: str) -> float | None:
    """The engine's threshold for this frameset: its own for a rescaled frameset when given, else the engine's."""
    by_frameset = engine.get("operating_min_score_by_frameset") or {}
    return by_frameset.get(frameset, engine.get("operating_min_score"))


def make_plan(config: dict) -> list[dict]:
    engines = {engine["tag"]: engine for engine in config["engines"] or []}
    items = []
    for mode in config["power_modes"]:
        for repeat in range(1, repeats_for(config, mode) + 1):
            seen, block = set(), []
            for campaign in config["campaigns"]:
                if mode not in campaign.get("power_modes", config["power_modes"]):
                    continue
                if repeat > campaign.get("max_repeats", repeat):
                    continue
                for tag in campaign["engines"] or list(engines):
                    engine = engines[tag]
                    for frameset in campaign["framesets"]:
                        for strategy in campaign["strategies"]:
                            for batch in campaign["batches"]:
                                if batch > engine["max_batch"] or (strategy.startswith("resize") and batch > 1):
                                    continue
                                for decoder in campaign["decoders"]:
                                    for score_mode in campaign.get("score_modes", ["floor"]):
                                        run_id = (f"{mode}_{tag}_{frameset}_{strategy.replace(':', '-')}_b{batch}_{decoder}"
                                                  f"_{score_mode}_r{repeat}")
                                        if run_id in seen:
                                            continue
                                        seen.add(run_id)
                                        block.append({"run_id": run_id, "campaign": campaign["name"], "power_mode": mode,
                                                      "repeat": repeat, "model": engine["model"], "engine": engine["engine"],
                                                      "precision": engine["precision"], "frameset": frameset,
                                                      "strategy": strategy, "batch": batch, "decoder": decoder,
                                                      "score_mode": score_mode,
                                                      "operating_min_score": operating_score(engine, frameset)})
            random.Random(f"{config['seed']}-{mode}-{repeat}").shuffle(block)
            items += block
    return items


def min_score_for(item: dict, config: dict) -> float:
    if item.get("score_mode", "floor") == "floor":
        return config["conf"]
    if item.get("operating_min_score") is None:
        raise SystemExit(f"STOP: {item['run_id']} needs operating_min_score for engine {item['engine']} "
                         "(the max-F1 threshold from the training set's validation, see README section 8.3)")
    return float(item["operating_min_score"])


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("configs/edge.yaml"))
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--list", action="store_true", help="print the run list and exit")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--only", nargs="*", help="run ids (or substrings) to run")
    parser.add_argument("--limit-frames", type=int)
    parser.add_argument("--dry", action="store_true", help="no power mode / tegrastats (functional test)")
    parser.add_argument("--recompute-energy", action="store_true", help="recompute energy of saved runs from their tegrastats logs")
    args = parser.parse_args()
    config = yaml.safe_load(args.plan.read_text())
    if args.recompute_energy:
        print(f"{recompute_energy(Path(config['out_dir']))} runs updated")
        return 0
    models_config = yaml.safe_load(args.models.read_text())
    plan = make_plan(config)
    if args.list:
        for item in plan:
            print(item["run_id"])
        print(f"{len(plan)} runs", file=sys.stderr)
        return 0
    selected = [item for item in plan if not args.only or any(pattern in item["run_id"] for pattern in args.only)]
    if not (args.run_all or args.only):
        parser.error("--run-all or --only")
    out_dir = Path(config["out_dir"])
    framesets = load_frames(config, args.limit_frames)
    done_idle = set()
    for index, item in enumerate(selected, 1):
        if not args.dry and item["power_mode"] not in done_idle:
            print(json.dumps(idle_power(item["power_mode"], config["idle_s"], out_dir, config["tegrastats_ms"])), flush=True)
            done_idle.add(item["power_mode"])
        summary = run_one(item, config, models_config, framesets, out_dir, args.dry)
        stats = summary["stats"]
        print(f"[{index}/{len(selected)}] {item['run_id']} valid={summary['valid']} total_med={stats.get('total_ms', {}).get('median')} "
              f"bottleneck={stats.get('bottleneck_stage')} J/frame={summary.get('energy_per_frame_j')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
