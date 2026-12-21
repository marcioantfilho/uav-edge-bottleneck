from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PREFIX = "/sar_preprocess/"


def fold(model, normalize: str):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper
    graph = model.graph
    initializer_names = {tensor.name for tensor in graph.initializer}
    image_inputs = [tensor for tensor in graph.input if tensor.name not in initializer_names and len(tensor.type.tensor_type.shape.dim) == 4]
    if len(image_inputs) != 1:
        raise SystemExit(f"STOP: expected one 4-D image input, found {[tensor.name for tensor in image_inputs]}")
    original = image_inputs[0]
    if original.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise SystemExit("STOP: the image input is not float32; fold before any change of input type")
    dims = original.type.tensor_type.shape.dim
    batch = dims[0].dim_param or dims[0].dim_value
    channels, height, width = (dim.dim_value for dim in dims[1:])
    if channels != 3:
        raise SystemExit(f"STOP: image input has {channels} channels, expected NCHW with 3")
    new_input = helper.make_tensor_value_info(original.name + "_u8", TensorProto.UINT8, [batch, height, width, 3])
    scale = numpy_helper.from_array(np.array(1.0 / 255.0, np.float32), PREFIX + "scale")
    constants = [scale]
    nodes = [helper.make_node("Cast", [new_input.name], [PREFIX + "float"], name=PREFIX + "Cast", to=TensorProto.FLOAT),
             helper.make_node("Transpose", [PREFIX + "float"], [PREFIX + "nchw"], name=PREFIX + "Transpose", perm=[0, 3, 1, 2])]
    if normalize == "imagenet":
        mean = numpy_helper.from_array(np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1) * 255.0, PREFIX + "mean")
        inverse_std = numpy_helper.from_array(1.0 / (np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1) * 255.0), PREFIX + "inverse_std")
        constants += [mean, inverse_std]
        nodes += [helper.make_node("Sub", [PREFIX + "nchw", mean.name], [PREFIX + "centred"], name=PREFIX + "Sub"),
                  helper.make_node("Mul", [PREFIX + "centred", inverse_std.name], [original.name], name=PREFIX + "Mul")]
    else:
        nodes.append(helper.make_node("Mul", [PREFIX + "nchw", scale.name], [original.name], name=PREFIX + "Mul"))
    position = list(graph.input).index(original)
    graph.input.remove(original)
    graph.input.insert(position, new_input)
    graph.initializer.extend(constants)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + existing)
    return model


def main() -> int:
    import onnx
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists")
    spec = yaml.safe_load(args.models.read_text())["models"][args.model]
    model = fold(onnx.load(str(args.onnx)), spec.get("normalize", "unit"))
    onnx.checker.check_model(model)
    onnx.save(model, str(args.out))
    for suffix in (".groups.json",):
        source = args.onnx.with_suffix(suffix)
        if source.exists():
            args.out.with_suffix(suffix).write_text(source.read_text())
    record = {"source": str(args.onnx), "out": str(args.out), "normalize": spec.get("normalize", "unit"), "input": "uint8 NHWC"}
    args.out.with_suffix(".fold.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
