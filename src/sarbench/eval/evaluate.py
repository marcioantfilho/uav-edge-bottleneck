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
from .metrics import at_threshold, average_precision, threshold_for_fa, threshold_max_f1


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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(args) -> dict:
    images, ground_truths, ignores = load_gt(args.gt)
    preds = load_pred(args.pred, images)
    val_images, val_ground_truths, val_ignores = load_gt(args.val_gt)
    val_preds = load_pred(args.val_pred, val_images)
    result = {"gt": str(args.gt), "gt_sha256": sha256(args.gt), "pred": str(args.pred),
           "pred_sha256": sha256(args.pred), "val_gt": str(args.val_gt), "val_pred": str(args.val_pred),
           "n_boot": args.boot, "seed": args.seed, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rules": {}}
    for rule_text in args.rules:
        rule = parse_rule(rule_text)
        test_records = records(images, ground_truths, ignores, preds, rule)
        val_records = records(val_images, val_ground_truths, val_ignores, val_preds, rule)
        rule_result = {"ap": bootstrap_ci(test_records, average_precision, args.boot, args.seed) if args.boot
               else {"point": average_precision(test_records)}, "operating_points": {}}
        operating_points = {"max_f1": threshold_max_f1(val_records)}
        operating_points.update({f"fa{threshold:g}": threshold_for_fa(val_records, threshold) for threshold in args.fa_targets})
        for name, threshold in operating_points.items():
            point_result = at_threshold(test_records, threshold)
            point_result["val"] = {key: value for key, value in at_threshold(val_records, threshold).items() if key != "recall_by_size"}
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
    parser.add_argument("--val-gt", type=Path, required=True)
    parser.add_argument("--val-pred", type=Path, required=True)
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
