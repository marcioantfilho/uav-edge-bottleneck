from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .bootstrap import paired_bootstrap_diff
from .evaluate import load_gt, load_pred, parse_rule, records
from .metrics import at_threshold, average_precision, threshold_for_fa, threshold_max_f1


def operating_thresholds(val_records, fa_targets: list[float]) -> dict[str, float]:
    thresholds = {"max_f1": threshold_max_f1(val_records)}
    thresholds.update({f"fa{target:g}": threshold_for_fa(val_records, target) for target in fa_targets})
    return thresholds


def verdict(recall_diff: dict, fa_diff: dict) -> str:
    if recall_diff["lo"] > 0 and fa_diff["lo"] <= 0:
        return "b_better"
    if recall_diff["hi"] < 0 and fa_diff["hi"] >= 0:
        return "a_better"
    return "not_separable"


def model_records(test_truth, val_truth, pred_path: Path, val_pred_path: Path, rule):
    images, ground_truths, ignores = test_truth
    val_images, val_ground_truths, val_ignores = val_truth
    test = records(images, ground_truths, ignores, load_pred(pred_path, images), rule)
    val = records(val_images, val_ground_truths, val_ignores, load_pred(val_pred_path, val_images), rule)
    return test, val


def compare_seed(test_truth, val_truth, a_files: tuple[Path, Path], b_files: tuple[Path, Path], rule, fa_targets: list[float],
                 n_resamples: int, seed: int) -> dict:
    a_test, a_val = model_records(test_truth, val_truth, *a_files, rule)
    b_test, b_val = model_records(test_truth, val_truth, *b_files, rule)
    result = {"ap_diff": paired_bootstrap_diff(a_test, b_test, average_precision, n_resamples, seed), "operating_points": {}}
    a_thresholds, b_thresholds = operating_thresholds(a_val, fa_targets), operating_thresholds(b_val, fa_targets)
    for name in a_thresholds:
        a_threshold, b_threshold = a_thresholds[name], b_thresholds[name]

        def recall_of(threshold):
            return lambda sample: at_threshold(sample, threshold)["recall"]

        def fa_of(threshold):
            return lambda sample: at_threshold(sample, threshold)["fa_per_frame"]

        recall_diff = paired_bootstrap_diff(a_test, b_test, recall_of(a_threshold), n_resamples, seed, stat_b=recall_of(b_threshold))
        fa_diff = paired_bootstrap_diff(a_test, b_test, fa_of(a_threshold), n_resamples, seed, stat_b=fa_of(b_threshold))
        result["operating_points"][name] = {
            "threshold_a": a_threshold, "threshold_b": b_threshold,
            "recall_a": at_threshold(a_test, a_threshold)["recall"], "recall_b": at_threshold(b_test, b_threshold)["recall"],
            "fa_per_frame_a": at_threshold(a_test, a_threshold)["fa_per_frame"],
            "fa_per_frame_b": at_threshold(b_test, b_threshold)["fa_per_frame"],
            "recall_diff_b_minus_a": recall_diff, "fa_diff_b_minus_a": fa_diff,
            "verdict": verdict(recall_diff, fa_diff)}
    return result


def combine_seeds(per_seed: list[dict]) -> dict:
    combined = {}
    for name in per_seed[0]["operating_points"]:
        signs = {(point["operating_points"][name]["recall_b"] > point["operating_points"][name]["recall_a"]) -
                 (point["operating_points"][name]["recall_b"] < point["operating_points"][name]["recall_a"])
                 for point in per_seed}
        first_seed_verdict = per_seed[0]["operating_points"][name]["verdict"]
        order_holds = len(signs) == 1 and 0 not in signs
        combined[name] = {"seed0_verdict": first_seed_verdict, "order_holds_on_all_seeds": order_holds,
                          "claim": first_seed_verdict if order_holds and first_seed_verdict != "not_separable" else "no_claim"}
    return combined


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--val-gt", type=Path, required=True)
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--name-b", required=True)
    parser.add_argument("--pred-a", type=Path, nargs="+", required=True, help="test predictions of A, one file per seed (seed 0 first)")
    parser.add_argument("--val-pred-a", type=Path, nargs="+", required=True)
    parser.add_argument("--pred-b", type=Path, nargs="+", required=True)
    parser.add_argument("--val-pred-b", type=Path, nargs="+", required=True)
    parser.add_argument("--rules", nargs="+", default=["iou0.5", "point1.5"])
    parser.add_argument("--fa-targets", nargs="*", type=float, default=[0.5, 1.0])
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lengths = {len(args.pred_a), len(args.val_pred_a), len(args.pred_b), len(args.val_pred_b)}
    if len(lengths) != 1:
        parser.error("give the same number of seed files for every --pred/--val-pred option")
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists")
    test_truth, val_truth = load_gt(args.gt), load_gt(args.val_gt)
    result = {"model_a": args.name_a, "model_b": args.name_b, "gt": str(args.gt), "n_seeds": len(args.pred_a), "n_boot": args.boot,
              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rules": {}}
    for rule_text in args.rules:
        rule = parse_rule(rule_text)
        per_seed = [compare_seed(test_truth, val_truth, (args.pred_a[index], args.val_pred_a[index]), (args.pred_b[index], args.val_pred_b[index]),
                                 rule, args.fa_targets, args.boot if index == 0 else 200, args.seed)
                    for index in range(len(args.pred_a))]
        result["rules"][rule.name] = {"per_seed": per_seed, "combined": combine_seeds(per_seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for rule_name, rule_result in result["rules"].items():
        for point_name, combined in rule_result["combined"].items():
            print(f"{rule_name} {point_name}: {combined['claim']} (order on all seeds: {combined['order_holds_on_all_seeds']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
