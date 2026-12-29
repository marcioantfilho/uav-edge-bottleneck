from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

TRTEXEC_FALLBACK = "/usr/src/tensorrt/bin/trtexec"


def trtexec() -> str:
    executable = shutil.which("trtexec") or (TRTEXEC_FALLBACK if Path(TRTEXEC_FALLBACK).exists() else None)
    if not executable:
        raise SystemExit("STOP: trtexec not found (JetPack's TensorRT samples package?)")
    return executable


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def onnx_inputs(onnx_path: Path) -> dict[str, list]:
    import onnx
    model = onnx.load(str(onnx_path), load_external_data=False)
    initializer_names = {tensor.name for tensor in model.graph.initializer}
    inputs = {}
    for tensor in model.graph.input:
        if tensor.name in initializer_names:
            continue
        inputs[tensor.name] = [dim.dim_param or dim.dim_value for dim in tensor.type.tensor_type.shape.dim]
    return inputs


def spatial_size(dims: list) -> int | None:
    """Height of an NCHW or NHWC image input when it is fixed in the graph, else None."""
    height = dims[1] if dims[-1] == 3 else dims[2]
    return height if isinstance(height, int) and height > 0 else None


def input_size_of(inputs: dict, spec: dict) -> int:
    image_dims = next(dims for dims in inputs.values() if len(dims) == 4)
    return spatial_size(image_dims) or spec["input_size"]


def image_shape(dims: list, batch: int, input_size: int) -> str:
    if dims[-1] == 3:
        return f"{batch}x{input_size}x{input_size}x3"
    return f"{batch}x3x{input_size}x{input_size}"


def shapes_spec(inputs: dict, batch: int, input_size: int, orig_size_input: str | None) -> str:
    image_input = next(name for name, dims in inputs.items() if len(dims) == 4)
    spec = f"{image_input}:{image_shape(inputs[image_input], batch, input_size)}"
    if orig_size_input and orig_size_input in inputs:
        spec += f",{orig_size_input}:{batch}x2"
    return spec


def shape_args(inputs: dict, input_size: int, max_batch: int, orig_size_input: str | None) -> list[str]:
    image_input = next(name for name, dims in inputs.items() if len(dims) == 4)
    dynamic = isinstance(inputs[image_input][0], str) or inputs[image_input][0] in (0, -1)
    if not dynamic:
        if max_batch > 1:
            raise SystemExit(f"STOP: {image_input} has a fixed batch of {inputs[image_input][0]}; "
                             f"export the ONNX with a dynamic batch axis to build a batch-{max_batch} engine")
        return []
    def shape_spec(batch):
        return shapes_spec(inputs, batch, input_size, orig_size_input)
    return [f"--minShapes={shape_spec(1)}", f"--optShapes={shape_spec(max_batch)}", f"--maxShapes={shape_spec(max_batch)}"]


def build(args, spec: dict) -> dict:
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.tag or args.onnx.stem}_{args.precision}_b{args.max_batch}"
    engine = out_dir / f"{stem}.engine"
    if engine.exists():
        raise SystemExit(f"STOP: {engine} exists")
    inputs = onnx_inputs(args.onnx)
    command = [trtexec(), f"--onnx={args.onnx}", f"--saveEngine={engine}", "--skipInference",
           f"--memPoolSize=workspace:{args.workspace_mib}M", f"--builderOptimizationLevel={args.opt_level}",
           f"--timingCacheFile={out_dir / 'timing.cache'}", f"--exportLayerInfo={out_dir / (stem + '_layers.json')}",
           "--profilingVerbosity=detailed"]
    input_size = input_size_of(inputs, spec)
    command += shape_args(inputs, input_size, args.max_batch, spec.get("orig_size_input"))
    from ..export.to_fp16 import classify, precision_summary
    onnx_precision = precision_summary(args.onnx)
    if classify(onnx_precision) != args.precision:
        raise SystemExit(f"STOP: {args.onnx} looks {classify(onnx_precision)}, not {args.precision}. TensorRT 11 builds strongly "
                         "typed networks, so the precision comes from the ONNX: use sarbench.export.to_fp16 for fp16 and "
                         "sarbench.export.quantize for int8 (README, section 5.3)")
    time_start = time.time()
    log = out_dir / f"{stem}_build.log"
    with open(log, "w") as handle:
        handle.write(" ".join(command) + "\n")
        handle.flush()
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0 or not engine.exists():
        raise SystemExit(f"STOP: trtexec failed ({completed.returncode}); see {log}")
    record = {"engine": str(engine.resolve()), "engine_sha256": sha256(engine), "onnx": str(args.onnx.resolve()),
           "onnx_sha256": sha256(args.onnx), "precision": args.precision, "max_batch": args.max_batch,
           "build_s": round(time.time() - time_start, 1), "cmd": command, "inputs": inputs, "model": args.model,
           "input_size": input_size,
           "onnx_precision": onnx_precision}
    (out_dir / f"{stem}.json").write_text(json.dumps(record, indent=2))
    return record


def profile(engine: Path, batch: int, input_size: int, inputs: dict, orig_size_input: str | None, iterations: int, out_path: Path) -> dict:
    shapes = shapes_spec(inputs, batch, input_size, orig_size_input)
    times = out_path.with_suffix(".times.json")
    command = [trtexec(), f"--loadEngine={engine}", f"--shapes={shapes}", f"--iterations={iterations}",
           "--warmUp=2000", "--duration=0", f"--exportTimes={times}", "--percentile=50,95,99"]
    completed = subprocess.run(command, capture_output=True, text=True)
    output = completed.stdout + completed.stderr
    out_path.with_suffix(".log").write_text(" ".join(command) + "\n" + output)
    result = {"engine": str(engine), "batch": batch, "cmd": command, "ok": completed.returncode == 0}
    match = re.search(r"GPU Compute Time: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, "
                  r"median = ([\d.]+) ms(?:, percentile\(50%\) = [\d.]+ ms)?, percentile\(95%\) = ([\d.]+) ms, "
                  r"percentile\(99%\) = ([\d.]+) ms", output)
    if match:
        result["gpu_compute_ms"] = dict(zip(["min", "max", "mean", "median", "p95", "p99"], map(float, match.groups())))
    match = re.search(r"Throughput: ([\d.]+) qps", output)
    if match:
        result["throughput_qps"] = float(match.group(1))
        result["images_per_s"] = float(match.group(1)) * batch
    out_path.write_text(json.dumps(result, indent=2))
    return result


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model")
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    parser.add_argument("--max-batch", type=int, default=1)
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--opt-level", type=int, default=3)
    parser.add_argument("--tag", help="engine file stem (default: ONNX stem)")
    parser.add_argument("--out", type=Path, default=Path("engines"))
    parser.add_argument("--profile", type=Path, help="engine to profile instead of building")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--iters", type=int, default=1000)
    args = parser.parse_args()
    models_config = yaml.safe_load(args.models.read_text())["models"]
    if args.profile:
        meta = json.loads(args.profile.with_suffix(".json").read_text())
        spec = models_config[meta["model"]]
        result = profile(args.profile, args.batch, meta.get("input_size", spec["input_size"]), meta["inputs"], spec.get("orig_size_input"), args.iters,
                      args.profile.with_name(args.profile.stem + f"_profile_b{args.batch}.json"))
    else:
        if not (args.model and args.onnx):
            parser.error("--model and --onnx are needed to build")
        result = build(args, models_config[args.model])
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
