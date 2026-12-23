from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from ..boxes import xywh_to_xyxy
from .bootstrap import bootstrap_ci
from .matching import Rule, match_image
from .metrics import at_threshold, average_precision, threshold_for_fa_macro, threshold_max_f1_macro


def parse_rule(text: str) -> Rule:
    if text.startswith("iou"):
        return Rule("iou", float(text[3:]))
    if text.startswith("point"):
        return Rule("point", 0.5, float(text[5:]))
    raise ValueError(f"rule must look like iou0.5 or point1.5, got {text}")


def load_gt(path: Path) -> tuple[dict, dict, dict]:
    coco = json.loads(path.read_text())
    images = {image_record["id"]: image_record for image_record in coco["images"]}
    ground_truths, ignores = defaultdict(list), defaultdict(list)
    for annotation in coco["annotations"]:
        (ignores if annotation.get("iscrowd") or annotation.get("ignore") else ground_truths)[annotation["image_id"]].append(xywh_to_xyxy(annotation["bbox"]))
    return images, ground_truths, ignores


def load_pred(path: Path, images: dict, min_score: float = 0.0) -> dict:
    payload = json.loads(path.read_text())
    preds = payload["predictions"] if isinstance(payload, dict) else payload
    by_image = defaultdict(lambda: ([], []))
    unknown = 0
    for prediction in preds:
        if prediction["image_id"] not in images:
            unknown += 1
            continue
        if prediction["score"] < min_score:
            continue
        by_image[prediction["image_id"]][0].append(xywh_to_xyxy(prediction["bbox"]))
        by_image[prediction["image_id"]][1].append(prediction["score"])
    if unknown:
        raise SystemExit(f"STOP: {unknown} predictions refer to images not in the ground truth ({path})")
    return by_image


def records(images, ground_truths, ignores, preds, rule: Rule):
    result = []
    for image_id in sorted(images):
        boxes, scores = preds.get(image_id, ([], []))
        result.append(match_image(image_id, str(images[image_id].get("group", image_id)), ground_truths.get(image_id, []), ignores.get(image_id, []),
                                boxes, scores, rule))
    return result


def validation_sets(val_gts: list[Path], val_preds: list[Path], rule: Rule) -> list[list]:
    """Records of each validation set (one per dataset of the training set), matched with the same rule."""
    if len(val_gts) != len(val_preds):
        raise SystemExit("STOP: give one --val-pred per --val-gt, in the same order")
    sets = []
    for gt_path, pred_path in zip(val_gts, val_preds):
        val_images, val_ground_truths, val_ignores = load_gt(gt_path)
        sets.append(records(val_images, val_ground_truths, val_ignores, load_pred(pred_path, val_images), rule))
    return sets


def validation_summary(val_sets: list[list], val_gts: list[Path], threshold: float) -> dict:
    """Each validation set at the threshold, and the mean over the sets (each set weighs the same)."""
    per_set = [{"gt": str(gt_path), **{key: value for key, value in at_threshold(val_records, threshold).items() if key != "recall_by_size"}}
               for gt_path, val_records in zip(val_gts, val_sets)]
    macro = {}
    for key in ("recall", "precision", "f1", "fa_per_frame"):
        values = [entry[key] for entry in per_set if entry[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
    return {"per_set": per_set, "macro": macro}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(args) -> dict:
    images, ground_truths, ignores = load_gt(args.gt)
    preds = load_pred(args.pred, images)
    result = {"gt": str(args.gt), "gt_sha256": sha256(args.gt), "pred": str(args.pred),
           "pred_sha256": sha256(args.pred), "val_gt": [str(path) for path in args.val_gt],
           "val_gt_sha256": [sha256(path) for path in args.val_gt], "val_pred": [str(path) for path in args.val_pred],
           "val_pred_sha256": [sha256(path) for path in args.val_pred],
           "threshold_selection": "macro: each validation set weighs the same (one set: the plain rule)",
           "n_boot": args.boot, "seed": args.seed, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rules": {}}
    for rule_text in args.rules:
        rule = parse_rule(rule_text)
        test_records = records(images, ground_truths, ignores, preds, rule)
        val_sets = validation_sets(args.val_gt, args.val_pred, rule)
        rule_result = {"ap": bootstrap_ci(test_records, average_precision, args.boot, args.seed) if args.boot
               else {"point": average_precision(test_records)}, "operating_points": {}}
        operating_points = {"max_f1": threshold_max_f1_macro(val_sets)}
        operating_points.update({f"fa{threshold:g}": threshold_for_fa_macro(val_sets, threshold) for threshold in args.fa_targets})
        for name, threshold in operating_points.items():
            point_result = at_threshold(test_records, threshold)
            point_result["val"] = validation_summary(val_sets, args.val_gt, threshold)
            if args.boot:
                point_result["recall_ci"] = bootstrap_ci(test_records, lambda sample, threshold=threshold: at_threshold(sample, threshold)["recall"], args.boot, args.seed)
                point_result["fa_per_frame_ci"] = bootstrap_ci(test_records, lambda sample, threshold=threshold: at_threshold(sample, threshold)["fa_per_frame"],
                                                    args.boot, args.seed)
            rule_result["operating_points"][name] = point_result
        result["rules"][rule.name] = rule_result
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--val-gt", type=Path, nargs="+", required=True,
                        help="validation ground truth of every dataset in the training set (4 for the union); thresholds weigh each set the same")
    parser.add_argument("--val-pred", type=Path, nargs="+", required=True, help="predictions on each --val-gt, in the same order")
    parser.add_argument("--rules", nargs="+", default=["iou0.5", "iou0.25", "point1.5"])
    parser.add_argument("--fa-targets", nargs="*", type=float, default=[0.5, 1.0])
    parser.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 = no intervals)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists; results are never overwritten")
    result = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    def format_number(value, digits=3):
        return "n/a" if value is None else f"{value:.{digits}f}"

    for name, rule_result in result["rules"].items():
        best_point = rule_result["operating_points"]["max_f1"]
        print(f"{name}: AP={format_number(rule_result['ap']['point'], 4)}  recall@F1*={format_number(best_point['recall'])}  "
              f"FA/frame={format_number(best_point['fa_per_frame'], 2)}  (t={format_number(best_point['threshold'])})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
