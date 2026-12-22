from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .sidecars import copy_layer_groups

FLOAT_TYPES = {1: "fp32", 10: "fp16", 16: "bf16"}


def precision_summary(onnx_path: Path) -> dict:
    import onnx
    model = onnx.load(str(onnx_path), load_external_data=False)
    initializer_counts = Counter(FLOAT_TYPES.get(tensor.data_type, "other") for tensor in model.graph.initializer)
    float_values = Counter()
    for tensor in model.graph.initializer:
        if tensor.data_type in FLOAT_TYPES:
            size = 1
            for dim in tensor.dims:
                size *= dim
            float_values[FLOAT_TYPES[tensor.data_type]] += size
    total_float = sum(float_values.values())
    op_counts = Counter(node.op_type for node in model.graph.node)
    return {"onnx": str(onnx_path), "initializers": dict(initializer_counts), "float_weight_values": dict(float_values),
            "fp16_weight_share": float_values["fp16"] / total_float if total_float else None,
            "quantize_nodes": op_counts.get("QuantizeLinear", 0), "dequantize_nodes": op_counts.get("DequantizeLinear", 0),
            "cast_nodes": op_counts.get("Cast", 0), "nodes": sum(op_counts.values())}


def classify(summary: dict) -> str:
    if summary["quantize_nodes"] and summary["dequantize_nodes"]:
        return "int8"
    if summary["fp16_weight_share"] is not None and summary["fp16_weight_share"] >= 0.5:
        return "fp16"
    return "fp32"


def convert(onnx_path: Path, out_path: Path) -> dict:
    if out_path.exists():
        raise SystemExit(f"STOP: {out_path} exists")
    command = [sys.executable, "-m", "modelopt.onnx.autocast", f"--onnx_path={onnx_path}", f"--output_path={out_path}",
               "--low_precision_type=fp16", "--keep_io_types"]
    completed = subprocess.run(command, capture_output=True, text=True)
    out_path.with_suffix(".autocast.log").write_text(" ".join(command) + "\n" + completed.stdout + completed.stderr)
    if completed.returncode or not out_path.exists():
        raise SystemExit(f"STOP: AutoCast failed; see {out_path.with_suffix('.autocast.log')}")
    summary = {"command": command, "source": precision_summary(onnx_path), "result": precision_summary(out_path)}
    out_path.with_suffix(".precision.json").write_text(json.dumps(summary, indent=2))
    copy_layer_groups(onnx_path, out_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = convert(args.onnx, args.out)
    print(json.dumps(summary["result"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
