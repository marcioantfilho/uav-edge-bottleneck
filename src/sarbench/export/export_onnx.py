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


def _dfine(model_config: dict, checkpoint: Path, out_path: Path) -> Path:
    repo = expand(model_config["repo_dir"])
    config_path = checkpoint.parent.parent / "dfine_config.yml"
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
    args = parser.parse_args()
    model_config = yaml.safe_load(args.models.read_text())["models"][args.model]
    print(export(args.model, model_config, args.ckpt, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
