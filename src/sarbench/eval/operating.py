"""Operating threshold of one engine from its validation predictions (the value written as operating_min_score).

Same rule as evaluate.py: max-F1 by the macro rule over the validation sets (each set weighs the same; one set: the
plain rule), with the main matching rule (IoU >= 0.5). No test data is read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import parse_rule, validation_sets, validation_summary
from .metrics import threshold_max_f1_macro


def operating_threshold(val_gts: list[Path], val_preds: list[Path], rule_text: str = "iou0.5") -> dict:
    val_sets = validation_sets(val_gts, val_preds, parse_rule(rule_text))
    threshold = threshold_max_f1_macro(val_sets)
    return {"rule": rule_text, "threshold": threshold, "val": validation_summary(val_sets, val_gts, threshold),
            "val_gt": [str(path) for path in val_gts], "val_pred": [str(path) for path in val_preds]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-gt", type=Path, nargs="+", required=True)
    parser.add_argument("--val-pred", type=Path, nargs="+", required=True, help="predictions on each --val-gt, in the same order")
    parser.add_argument("--rule", default="iou0.5")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = operating_threshold(args.val_gt, args.val_pred, args.rule)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
    macro = result["val"]["macro"]
    print(json.dumps({"threshold": round(result["threshold"], 6), "val_macro_f1": macro["f1"], "val_macro_recall": macro["recall"],
                      "val_macro_fa_per_frame": macro["fa_per_frame"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
