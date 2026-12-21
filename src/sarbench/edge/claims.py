from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

CELL_KEYS = ("power_mode", "frameset", "precision", "strategy", "batch", "decoder", "score_mode")


def assign_size_classes(params_by_model: dict[str, int], size_config: dict) -> dict[str, str]:
    references = {}
    for class_name, spec in size_config["classes"].items():
        reference = spec.get("reference_params") or params_by_model.get(spec["reference_model"])
        if reference:
            references[class_name] = reference
    tolerance = size_config["tolerance"]
    classes = {}
    for model, params in params_by_model.items():
        fits = [name for name, reference in references.items() if abs(params - reference) <= tolerance * reference]
        classes[model] = min(fits, key=lambda name: abs(params - references[name])) if fits else "unmatched"
    return classes


def resolve_pair(comparison: dict, classes: dict[str, str], size_config: dict) -> tuple[str | None, str, str | None]:
    model_a, model_b = comparison["model_a"], comparison["model_b"]
    if model_a == "auto":
        reference_by_class = {name: spec["reference_model"] for name, spec in size_config["classes"].items()}
        model_a = reference_by_class.get(classes.get(model_b, "unmatched"))
        if model_a is None:
            return None, model_b, f"{model_b} is in no size class; it is reported on the Pareto plot only"
    if comparison.get("requires_same_size_class") and classes.get(model_a) != classes.get(model_b):
        return model_a, model_b, f"size classes differ ({model_a}: {classes.get(model_a)}, {model_b}: {classes.get(model_b)}); no matched claim"
    return model_a, model_b, None


def latency_claim(a_medians: list[float], b_medians: list[float], min_relative_difference: float) -> str:
    if not a_medians or not b_medians:
        return "missing"
    if max(a_medians) < min(b_medians) and (min(b_medians) - max(a_medians)) >= min_relative_difference * min(b_medians):
        return "a_faster"
    if max(b_medians) < min(a_medians) and (min(a_medians) - max(b_medians)) >= min_relative_difference * min(a_medians):
        return "b_faster"
    return "no_claim"


def cell_of(summary: dict) -> tuple:
    return tuple(summary.get(key) for key in CELL_KEYS)


def collect(summaries: list[dict]) -> dict:
    table = defaultdict(lambda: defaultdict(list))
    for summary in summaries:
        if not summary.get("valid"):
            continue
        total = summary.get("stats", {}).get("total_ms", {}).get("median")
        if total is not None:
            table[cell_of(summary)][summary["model"]].append({"total_ms": total, "bottleneck": summary["stats"].get("bottleneck_stage"),
                                                              "energy_per_frame_j": summary.get("energy_per_frame_j")})
    return table


def compare_latency(comparisons: dict, summaries: list[dict], classes: dict[str, str]) -> list[dict]:
    table = collect(summaries)
    rule = comparisons["latency_claim"]
    results = []
    for comparison in comparisons["comparisons"]:
        model_a, model_b, blocked = resolve_pair(comparison, classes, comparisons["size_classes"])
        entry = {"id": comparison["id"], "factor": comparison["factor"], "model_a": model_a, "model_b": model_b, "blocked": blocked, "cells": []}
        if not blocked:
            for cell, by_model in sorted(table.items(), key=lambda item: str(item[0])):
                if model_a in by_model or model_b in by_model:
                    a_runs, b_runs = by_model.get(model_a, []), by_model.get(model_b, [])
                    entry["cells"].append({
                        **dict(zip(CELL_KEYS, cell)),
                        "a_total_ms": [run["total_ms"] for run in a_runs], "b_total_ms": [run["total_ms"] for run in b_runs],
                        "a_bottleneck": sorted({run["bottleneck"] for run in a_runs}),
                        "b_bottleneck": sorted({run["bottleneck"] for run in b_runs}),
                        "claim": latency_claim([run["total_ms"] for run in a_runs], [run["total_ms"] for run in b_runs],
                                               rule["min_relative_difference"])})
        results.append(entry)
    return results


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparisons", type=Path, default=Path("configs/comparisons.yaml"))
    parser.add_argument("--results", type=Path, default=Path("results/edge"))
    parser.add_argument("--sizes", type=Path, nargs="+", required=True, help="model.size.json files written at export")
    parser.add_argument("--out", type=Path, default=Path("results/edge/claims.json"))
    args = parser.parse_args(argv)
    comparisons = yaml.safe_load(args.comparisons.read_text())
    params_by_model = {}
    for path in args.sizes:
        record = json.loads(path.read_text())
        model = record.get("model") or json.loads((path.parent / "job.json").read_text())["model"]
        params_by_model[model] = record["params"]
    classes = assign_size_classes(params_by_model, comparisons["size_classes"])
    summaries = [json.loads(path.read_text()) for path in sorted(args.results.glob("*.json"))
                 if not path.name.startswith(("idle_", "claims"))]
    result = {"params": params_by_model, "size_classes": classes,
              "comparisons": compare_latency(comparisons, summaries, classes)}
    args.out.write_text(json.dumps(result, indent=2, default=str))
    for entry in result["comparisons"]:
        claims = [cell["claim"] for cell in entry["cells"]]
        print(f"{entry['id']} {entry['model_a']} vs {entry['model_b']}: " +
              (entry["blocked"] or ", ".join(f"{claim}={claims.count(claim)}" for claim in sorted(set(claims)))))
    print(os.fspath(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
