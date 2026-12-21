from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .common import to_coco, write_json
from .convert import CONVERTERS, Report
from .dedup import assign_groups, drop_exact
from .split import carve, group_split


def expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path)))


def leakage(items) -> dict:
    by_group = defaultdict(set)
    for item in items:
        by_group[item.group].add(item.split)
    crossing = {group: sorted(splits) for group, splits in by_group.items() if len(splits) > 1}
    return {"groups_crossing_splits": len(crossing),
            "images_in_crossing_groups": sum(1 for item in items if item.group in crossing),
            "examples": dict(list(crossing.items())[:20])}


def prepare(config_all: dict, name: str, overwrite: bool = False) -> dict:
    config = config_all["datasets"][name]
    root = expand(config["root"])
    out_dir = expand(config_all["derived_root"]) / name
    report: dict = {"dataset": name, "root": str(root), "policy": config["split_policy"]}
    converter_report = Report()
    items = CONVERTERS[config["converter"]](root, config, converter_report)
    report["converter"] = dict(converter_report)
    items = drop_exact(items, report)
    assign_groups(items, report, near=config.get("near_duplicates", True),
                  max_hamming=config.get("near_max_hamming", 6), window=config.get("near_window", 30))
    policy = config["split_policy"]
    seed = config_all["split_seed"]
    if policy == "official":
        report["leakage"] = leakage(items)
    elif policy == "official_carve_val":
        report["carve"] = carve(items, "train", "val", config["val_fraction"], seed)
        report["leakage"] = leakage(items)
    elif policy == "group":
        report["split"] = group_split(items, config["fractions"], seed)
        report["leakage"] = leakage(items)
        if report["leakage"]["groups_crossing_splits"]:
            raise SystemExit("STOP: a group crosses splits under the group policy (bug)")
    else:
        raise SystemExit(f"unknown split policy {policy}")
    stats = {}
    for split in sorted({item.split for item in items}):
        selected = [item for item in items if item.split == split]
        coco = to_coco(selected, name, {"split": split, "policy": policy, "split_seed": seed})
        write_json(coco, out_dir / f"{split}.json", overwrite)
        sizes = Counter(f"{item.width}x{item.height}" for item in selected)
        stats[split] = {"images": len(selected), "persons": sum(len(item.persons) for item in selected),
                        "ignores": sum(len(item.ignores) for item in selected),
                        "images_without_person": sum(1 for item in selected if not item.persons),
                        "groups": len({item.group for item in selected}), "top_sizes": sizes.most_common(5)}
    report["stats"] = stats
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists() and not overwrite:
        raise SystemExit(f"STOP: {manifest_path} exists")
    with open(manifest_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "sha256", "split", "group", "width", "height", "persons"])
        for item in sorted(items, key=lambda item: item.relative_path):
            writer.writerow([item.relative_path, item.meta.get("sha256"), item.split, item.group, item.width, item.height, len(item.persons)])
    write_json(report, out_dir / "report.json", overwrite=True)
    return report


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--dataset", nargs="+", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for name in args.dataset:
        result = prepare(config, name, args.overwrite)
        print(json.dumps({"dataset": name, "stats": result["stats"],
                          "exact_duplicates": len(result["exact_duplicates"]),
                          "near_duplicate_pairs": len(result["near_duplicate_pairs"]),
                          "merged_given_groups": result["merged_given_groups"][:10],
                          "leakage": {key: value for key, value in result.get("leakage", {}).items() if key != "examples"}},
                         indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
