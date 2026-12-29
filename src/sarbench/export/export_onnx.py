from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

OPSET = 17


def expand(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def _ultralytics(model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    from ultralytics import RTDETR, YOLO
    model_class = RTDETR if model_config.get("class") == "RTDETR" else YOLO
    model = model_class(str(checkpoint))
    export_options = dict(format="onnx", imgsz=model_config["input_size"], opset=OPSET, simplify=True,
              dynamic=model_config.get("max_batch", 1) > 1, batch=model_config.get("max_batch", 1))
    if "export_nms" in model_config:
        export_options["nms"] = model_config["export_nms"]
    path = Path(model.export(**export_options))
    shutil.move(str(path), out_path)
    pin_spatial_dims(out_path, model_config["input_size"])
    write_ultralytics_groups(model, out_path)
    return out_path


def pin_spatial_dims(onnx_path: Path, input_size: int) -> None:
    """Ultralytics' dynamic export also frees height and width; only the batch axis may stay dynamic."""
    import onnx
    model = onnx.load(str(onnx_path))
    for graph_input in model.graph.input:
        dims = graph_input.type.tensor_type.shape.dim
        if len(dims) == 4:
            for axis in (2, 3):
                dims[axis].Clear()
                dims[axis].dim_value = input_size
    onnx.save(model, str(onnx_path))


def check_batch_axis(onnx_path: Path, max_batch: int) -> None:
    import onnx
    model = onnx.load(str(onnx_path), load_external_data=False)
    initializer_names = {tensor.name for tensor in model.graph.initializer}
    for graph_input in model.graph.input:
        dims = graph_input.type.tensor_type.shape.dim
        if graph_input.name in initializer_names or len(dims) != 4:
            continue
        if max_batch > 1 and not dims[0].dim_param and dims[0].dim_value > 0:
            raise SystemExit(f"STOP: {onnx_path} input {graph_input.name} has a fixed batch of {dims[0].dim_value}, "
                             f"but the model is configured for max_batch {max_batch}")
        return


def _probe_inputs(model, input_size: int):
    import numpy as np
    from onnx import TensorProto
    initializer_names = {tensor.name for tensor in model.graph.initializer}
    image_input = next(tensor for tensor in model.graph.input if tensor.name not in initializer_names)
    if image_input.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise SystemExit("STOP: inline_static_ifs expects a float32 image input")
    shape = [dim.dim_value or 1 for dim in image_input.type.tensor_type.shape.dim]
    shape[-2:] = [input_size, input_size]
    random = np.random.RandomState(0)
    return image_input.name, [np.zeros(shape, np.float32), random.rand(*shape).astype(np.float32),
                              (random.rand(*shape) * 0.5 + 0.25).astype(np.float32)]


def _run(model, feeds: dict, extra_outputs: list[str] = ()):
    import onnx
    import onnxruntime
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    for name in extra_outputs:
        probe.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    session = onnxruntime.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


def _inline_branch(graph, if_node, branch, prefix: str) -> list:
    """The nodes of one If branch, renamed into the enclosing graph, ending in Identities onto the If outputs."""
    import onnx
    local = {tensor.name for tensor in branch.initializer}
    local |= {output for node in branch.node for output in node.output if output}
    rename = {name: f"{prefix}/{name}" for name in local}
    for tensor in branch.initializer:
        moved = onnx.TensorProto()
        moved.CopyFrom(tensor)
        moved.name = rename[tensor.name]
        graph.initializer.append(moved)
    nodes = []
    for index, node in enumerate(branch.node):
        if any(attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for attribute in node.attribute):
            raise SystemExit(f"STOP: {if_node.name} has a nested subgraph; inline it by hand")
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        copy.name = f"{prefix}/{node.name or node.op_type + str(index)}"
        copy.input[:] = [rename.get(name, name) for name in node.input]
        copy.output[:] = [rename.get(name, name) for name in node.output]
        nodes.append(copy)
    for branch_output, if_output in zip(branch.output, if_node.output):
        nodes.append(onnx.helper.make_node("Identity", [rename.get(branch_output.name, branch_output.name)], [if_output],
                                           name=f"{prefix}/output_{if_output}"))
    return nodes


def inline_static_ifs(onnx_path: Path, input_size: int) -> int:
    """Replaces top-level If nodes whose condition is fixed for the fixed input size by the branch they always take.

    ModelOpt AutoCast cannot convert graphs with If subgraphs (torchvision's RPN exports two). The rewrite is checked:
    every condition must be the same for three different inputs, and the outputs must be identical afterwards.
    """
    import numpy as np
    import onnx
    model = onnx.load(str(onnx_path))
    if_nodes = [node for node in model.graph.node if node.op_type == "If"]
    if not if_nodes:
        return 0
    image_name, probes = _probe_inputs(model, input_size)
    conditions = [_run(model, {image_name: probe}, [node.input[0] for node in if_nodes])[-len(if_nodes):] for probe in probes]
    taken = []
    for index, node in enumerate(if_nodes):
        values = {bool(np.asarray(run[index]).item()) for run in conditions}
        if len(values) != 1:
            raise SystemExit(f"STOP: the condition of {node.name} depends on the input; it cannot be inlined")
        taken.append(values.pop())
    reference = [_run(model, {image_name: probe}) for probe in probes]
    rewritten = []
    for node in model.graph.node:
        if node.op_type == "If":
            branch_name = "then_branch" if taken[if_nodes.index(node)] else "else_branch"
            branch = next(attribute.g for attribute in node.attribute if attribute.name == branch_name)
            rewritten.extend(_inline_branch(model.graph, node, branch, f"/inlined/{node.name}"))
        else:
            rewritten.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    onnx.checker.check_model(model)
    for probe, expected in zip(probes, reference):
        for got, want in zip(_run(model, {image_name: probe}), expected):
            if got.shape != want.shape or not np.array_equal(got, want):
                raise SystemExit(f"STOP: inlining the If nodes of {onnx_path} changed the outputs")
    onnx.save(model, str(onnx_path))
    onnx_path.with_suffix(".inlined_ifs.json").write_text(json.dumps(
        {"inlined": [{"node": node.name, "branch": "then" if flag else "else"} for node, flag in zip(if_nodes, taken)],
         "outputs_identical_on_probes": len(probes)}, indent=2))
    return len(if_nodes)


def write_ultralytics_groups(model, out_path: Path) -> None:
    from ..edge.layer_profile import ultralytics_rules
    n_backbone = len(model.model.yaml["backbone"])
    n_modules = len(model.model.model)
    record = {"source": "ultralytics model yaml", "n_backbone": n_backbone, "n_modules": n_modules,
              "rules": ultralytics_rules(n_backbone, n_modules)}
    out_path.with_suffix(".groups.json").write_text(json.dumps(record, indent=2))


def _rfdetr(model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    import rfdetr
    model_class = getattr(rfdetr, model_config["class"])
    model = model_class(pretrain_weights=str(checkpoint), resolution=model_config["input_size"])
    export_dir = out_path.parent / "rfdetr_export"
    model.export(output_dir=str(export_dir), dynamic_batch=model_config.get("max_batch", 1) > 1)
    exported = next(export_dir.glob("*.onnx"))
    shutil.move(str(exported), out_path)
    return out_path


def dfine_size_config(config_path: Path, input_size: int, out_dir: Path) -> Path:
    """A D-FINE/DEIM config that includes the training config and only changes eval_spatial_size.

    The encoder's positional embedding and the decoder's anchors are precomputed for eval_spatial_size, so an
    export at another input size must change it rather than only the traced input.
    """
    import yaml
    size_config = out_dir / f"dfine_config_{input_size}.yml"
    size_config.write_text(yaml.safe_dump({"__include__": [str(config_path.resolve())],
                                           "eval_spatial_size": [input_size, input_size]}))
    return size_config


def _dfine(model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    repo = expand(model_config["repo_dir"])
    config_path = checkpoint.parent.parent / "dfine_config.yml"
    if model_config.get("trained_input_size", model_config["input_size"]) != model_config["input_size"]:
        config_path = dfine_size_config(config_path, model_config["input_size"], out_path.parent)
    command = [sys.executable, "tools/deployment/export_onnx.py", "-c", str(config_path), "-r", str(checkpoint), "--check"]
    completed = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    (out_path.parent / "export.log").write_text(" ".join(command) + "\n" + completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"D-FINE/DEIM export failed; see {out_path.parent / 'export.log'}")
    exported = checkpoint.with_suffix(".onnx")
    if not exported.exists():
        candidates = sorted(checkpoint.parent.glob("*.onnx"), key=lambda path: path.stat().st_mtime)
        if not candidates:
            raise RuntimeError("D-FINE/DEIM export wrote no .onnx")
        exported = candidates[-1]
    shutil.move(str(exported), out_path)
    return out_path


def _torchvision(model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    import torch

    from ..train.tv_detection import build_model

    class BatchOneWrapper(torch.nn.Module):

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, images):
            prediction = self.model([images[0]])[0]
            return prediction["boxes"], prediction["labels"], prediction["scores"]

    model = build_model(model_config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"])
    model.eval()
    input_size = model_config["input_size"]
    torch.onnx.export(BatchOneWrapper(model), torch.rand(1, 3, input_size, input_size), str(out_path), opset_version=OPSET,
                      input_names=["images"], output_names=["boxes", "labels", "scores"],
                      dynamic_axes={"boxes": {0: "n"}, "labels": {0: "n"}, "scores": {0: "n"}}, dynamo=False)
    try:
        inline_static_ifs(out_path, input_size)
    except (SystemExit, Exception) as error:
        if model_config.get("jetson", True):
            raise
        # accuracy-only model: ONNX Runtime runs the If nodes as they are, so the FP32 graph stays unchanged
        out_path.with_suffix(".inlined_ifs.json").write_text(json.dumps({"inlined": [], "skipped": str(error)}, indent=2))
    return out_path


EXPORTERS = {"ultralytics": _ultralytics, "rfdetr": _rfdetr, "dfine": _dfine, "torchvision": _torchvision}


def export(name: str, model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    if out_path.exists():
        raise SystemExit(f"STOP: {out_path} exists")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    path = EXPORTERS[model_config["framework"]](model_config, Path(checkpoint), out_path)
    import onnx
    onnx.checker.check_model(str(path))
    check_batch_axis(path, model_config.get("max_batch", 1))
    from .model_size import write_size
    print(json.dumps(write_size(path)))
    return path


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input-size", type=int, help="export at another input size than the one trained")
    parser.add_argument("--max-batch", type=int, help="override the configured max_batch")
    parser.add_argument("--edge-variants", action="store_true", help="also write the FP16 and FP16-uint8 ONNX")
    args = parser.parse_args()
    model_config = dict(yaml.safe_load(args.models.read_text())["models"][args.model])
    if args.input_size:
        model_config.update(trained_input_size=model_config["input_size"], input_size=args.input_size)
    if args.max_batch:
        model_config["max_batch"] = args.max_batch
    onnx_path = export(args.model, model_config, args.ckpt, args.out)
    print(onnx_path)
    if args.edge_variants:
        from ..train.run import edge_variants
        print(json.dumps(edge_variants(onnx_path, model_config, args.out.parent)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
