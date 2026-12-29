from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from .trt_build import shapes_spec, trtexec

REFORMAT_RULE = ("reformat", r"[Rr]eformat|CopyNode|Reformatter")
PREPROCESS_RULE = ("preprocess", r"/sar_preprocess/")
INPUT_QUANTIZE_RULE = ("input_quantize", r"(?:^|\s)[^/\s\]:]+_QuantizeLinear(?=$|[\s\]])")
FP32_TYPES = {"Float", "FP32", "kFLOAT", "float32"}


def ultralytics_rules(n_backbone: int, n_modules: int) -> list[tuple[str, str]]:
    def indices(values):
        return "|".join(str(value) for value in values)
    backbone = indices(range(n_backbone))
    neck = indices(range(n_backbone, n_modules - 1))
    rules = [("backbone", rf"/model\.(?:{backbone})/")]
    if neck:
        rules.append(("neck_encoder", rf"/model\.(?:{neck})/"))
    rules.append(("head_decoder", rf"/model\.{n_modules - 1}/"))
    return rules


def matching_groups(name: str, rules: list[tuple[str, str]]) -> list[str]:
    return [group for group, pattern in rules if re.search(pattern, name)]


def per_inference_ms(entry: dict) -> float:
    if "averageMs" in entry:
        return float(entry["averageMs"])
    return float(entry.get("timeMs", 0.0)) / max(1, int(entry.get("count", 1)))


def layer_details(layer_info: dict | None) -> dict[str, dict]:
    details = {}
    for layer in (layer_info or {}).get("Layers", []):
        if not isinstance(layer, dict):
            continue
        outputs = layer.get("Outputs", [])
        datatypes = {str(output.get("Datatype", output.get("Format/Datatype", ""))) for output in outputs if isinstance(output, dict)}
        details[layer.get("Name", "")] = {"datatypes": datatypes, "origin": str(layer.get("Metadata", ""))}
    return details


def is_fp32(datatypes: set[str]) -> bool:
    return any(any(fp32_type in datatype for fp32_type in FP32_TYPES) for datatype in datatypes)


def group_profile(entries: list[dict], rules: list[tuple[str, str]], layer_info: dict | None = None) -> dict:
    rules = [REFORMAT_RULE, PREPROCESS_RULE] + list(rules) + [INPUT_QUANTIZE_RULE]
    details = layer_details(layer_info)
    groups: dict[str, dict] = {}
    total_ms = mixed_ms = fp32_ms = 0.0
    for entry in entries:
        name = entry.get("name")
        if name is None:
            continue
        layer_ms = per_inference_ms(entry)
        detail = details.get(name, {})
        found = matching_groups(name + " " + detail.get("origin", ""), rules)
        group = found[0] if found else "unassigned"
        if len(set(found) - {"reformat", "preprocess", "input_quantize"}) > 1:
            mixed_ms += layer_ms
        if is_fp32(detail.get("datatypes", set())):
            fp32_ms += layer_ms
        bucket = groups.setdefault(group, {"ms": 0.0, "layers": 0})
        bucket["ms"] += layer_ms
        bucket["layers"] += 1
        total_ms += layer_ms
    for bucket in groups.values():
        bucket["share"] = bucket["ms"] / total_ms if total_ms else None
    share = (lambda value: value / total_ms if total_ms else None)
    return {"total_ms": total_ms, "groups": groups,
            "unassigned_share": share(groups.get("unassigned", {}).get("ms", 0.0)),
            "mixed_share": share(mixed_ms), "fp32_share": share(fp32_ms) if details else None,
            "largest_group": max(groups, key=lambda group: groups[group]["ms"]) if groups else None}


def load_rules(meta: dict, model_config: dict) -> list[tuple[str, str]]:
    onnx_path = Path(meta["onnx"])
    sidecar = onnx_path.with_suffix(".groups.json")
    for candidate in (sidecar, onnx_path.parent / "model.groups.json"):
        if candidate.exists():
            return [tuple(rule) for rule in json.loads(candidate.read_text())["rules"]]
    if "layer_groups" in model_config:
        return [(group, pattern) for group, pattern in model_config["layer_groups"].items()]
    raise SystemExit(f"STOP: no layer groups for {meta['model']} ({sidecar} missing and no layer_groups in models.yaml)")


def profile_layers(engine: Path, meta: dict, model_config: dict, batch: int, iterations: int) -> dict:
    shapes = shapes_spec(meta["inputs"], batch, meta.get("input_size", model_config["input_size"]), model_config.get("orig_size_input"))
    stem = engine.with_name(f"{engine.stem}_layers_b{batch}")
    profile_path, info_path = stem.with_suffix(".profile.json"), stem.with_suffix(".info.json")
    if stem.with_suffix(".json").exists():
        raise SystemExit(f"STOP: {stem.with_suffix('.json')} exists")
    command = [trtexec(), f"--loadEngine={engine}", f"--shapes={shapes}", f"--iterations={iterations}", "--warmUp=2000",
               "--duration=0", "--dumpProfile",
               f"--exportProfile={profile_path}", f"--exportLayerInfo={info_path}", "--profilingVerbosity=detailed"]
    completed = subprocess.run(command, capture_output=True, text=True)
    stem.with_suffix(".log").write_text(" ".join(command) + "\n" + completed.stdout + completed.stderr)
    if completed.returncode or not profile_path.exists():
        raise SystemExit(f"STOP: trtexec layer profile failed; see {stem.with_suffix('.log')}")
    entries = json.loads(profile_path.read_text())
    layer_info = json.loads(info_path.read_text()) if info_path.exists() else None
    result = {"engine": str(engine), "model": meta["model"], "precision": meta["precision"], "batch": batch,
              **group_profile(entries, load_rules(meta, model_config), layer_info)}
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--engine", type=Path, nargs="+", required=True)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    models_config = yaml.safe_load(args.models.read_text())["models"]
    for engine in args.engine:
        meta = json.loads(engine.with_suffix(".json").read_text())
        for batch in args.batch:
            if batch > meta["max_batch"]:
                continue
            result = profile_layers(engine, meta, models_config[meta["model"]], batch, args.iters)
            shares = {group: round(bucket["share"] or 0, 3) for group, bucket in result["groups"].items()}
            print(f"{engine.name} b{batch}: {shares} unassigned={result['unassigned_share']} fp32={result['fp32_share']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
