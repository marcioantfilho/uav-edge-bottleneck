from __future__ import annotations

from pathlib import Path


def copy_layer_groups(source_onnx: Path, out_onnx: Path) -> None:
    source = Path(source_onnx).with_suffix(".groups.json")
    if source.exists():
        Path(out_onnx).with_suffix(".groups.json").write_text(source.read_text())
