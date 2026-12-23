from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .bootstrap import paired_bootstrap_diff
from .evaluate import load_gt, load_pred, parse_rule, records
from .metrics import at_threshold, average_precision, threshold_for_fa_macro, threshold_max_f1_macro


def operating_thresholds(val_sets, fa_targets: list[float]) -> dict[str, float]:
    """Thresholds from the validation sets of the training data, each set weighing the same."""
    thresholds = {"max_f1": threshold_max_f1_macro(val_sets)}
    thresholds.update({f"fa{target:g}": threshold_for_fa_macro(val_sets, target) for target in fa_targets})
    return thresholds


def verdict(recall_diff: dict, fa_diff: dict) -> str:
    if recall_diff["lo"] > 0 and fa_diff["lo"] <= 0:
        return "b_better"
    if recall_diff["hi"] < 0 and fa_diff["hi"] >= 0:
        return "a_better"
    return "not_separable"


def model_records(test_truth, val_truths, pred_path: Path, val_pred_paths: list[Path], rule):
    images, ground_truths, ignores = test_truth
    test = records(images, ground_truths, ignores, load_pred(pred_path, images), rule)
    val_sets = [records(val_images, val_ground_truths, val_ignores, load_pred(val_pred_path, val_images), rule)
                for (val_images, val_ground_truths, val_ignores), val_pred_path in zip(val_truths, val_pred_paths)]
    return test, val_sets


def compare_seed(test_truth, val_truths, a_files: tuple[Path, list[Path]], b_files: tuple[Path, list[Path]], rule, fa_targets: list[float],
                 n_resamples: int, seed: int) -> dict:
    a_test, a_val = model_records(test_truth, val_truths, *a_files, rule)
    b_test, b_val = model_records(test_truth, val_truths, *b_files, rule)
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
    parser.add_argument("--val-gt", type=Path, nargs="+", required=True,
                        help="validation ground truth of every dataset in the training set (4 for the union)")
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--name-b", required=True)
    parser.add_argument("--pred-a", type=Path, nargs="+", required=True, help="test predictions of A, one file per seed (seed 0 first)")
    parser.add_argument("--val-pred-a", type=Path, nargs="+", required=True,
                        help="validation predictions of A: for each seed (seed 0 first), one file per --val-gt in that order")
    parser.add_argument("--pred-b", type=Path, nargs="+", required=True)
    parser.add_argument("--val-pred-b", type=Path, nargs="+", required=True, help="as --val-pred-a, for B")
    parser.add_argument("--rules", nargs="+", default=["iou0.5", "point1.5"])
    parser.add_argument("--fa-targets", nargs="*", type=float, default=[0.5, 1.0])
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    n_seeds, n_val = len(args.pred_a), len(args.val_gt)
    if len(args.pred_b) != n_seeds or len(args.val_pred_a) != n_seeds * n_val or len(args.val_pred_b) != n_seeds * n_val:
        parser.error("give one --pred file per seed and, per seed, one --val-pred file per --val-gt")
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists")
    test_truth, val_truths = load_gt(args.gt), [load_gt(path) for path in args.val_gt]

    def val_files(paths: list[Path], index: int) -> list[Path]:
        return paths[index * n_val:(index + 1) * n_val]

    result = {"model_a": args.name_a, "model_b": args.name_b, "gt": str(args.gt), "val_gt": [str(path) for path in args.val_gt],
              "threshold_selection": "macro: each validation set weighs the same (one set: the plain rule)",
              "n_seeds": n_seeds, "n_boot": args.boot,
              "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rules": {}}
    for rule_text in args.rules:
        rule = parse_rule(rule_text)
        per_seed = [compare_seed(test_truth, val_truths, (args.pred_a[index], val_files(args.val_pred_a, index)),
                                 (args.pred_b[index], val_files(args.val_pred_b, index)),
                                 rule, args.fa_targets, args.boot if index == 0 else 200, args.seed)
                    for index in range(n_seeds)]
        result["rules"][rule.name] = {"per_seed": per_seed, "combined": combine_seeds(per_seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for rule_name, rule_result in result["rules"].items():
        for point_name, combined in rule_result["combined"].items():
            print(f"{rule_name} {point_name}: {combined['claim']} (order on all seeds: {combined['order_holds_on_all_seeds']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
