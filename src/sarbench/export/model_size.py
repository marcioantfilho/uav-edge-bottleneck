from __future__ import annotations

import json
import math
from pathlib import Path


def parameter_count(initializer_dims: list[list[int]]) -> int:
    return sum(math.prod(dims) for dims in initializer_dims)


def onnx_parameter_count(onnx_path: Path) -> int:
    import onnx
    model = onnx.load(str(onnx_path))
    return parameter_count([list(tensor.dims) for tensor in model.graph.initializer])


def size_class(params: int, classes: dict[str, dict], tolerance: float) -> str:
    for name, reference in classes.items():
        if abs(params - reference["reference_params"]) <= tolerance * reference["reference_params"]:
            return name
    return "unmatched"


def write_size(onnx_path: Path) -> dict:
    params = onnx_parameter_count(onnx_path)
    record = {"onnx": str(onnx_path), "params": params, "params_m": round(params / 1e6, 2)}
    onnx_path.with_suffix(".size.json").write_text(json.dumps(record, indent=2))
    return record
