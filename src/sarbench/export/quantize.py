from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def calibration_batch(tiles_json: Path, n_tiles: int, size: int, normalize: str, seed: int) -> np.ndarray:
    from PIL import Image
    coco = json.loads(tiles_json.read_text())
    image_records = random.Random(seed).sample(coco["images"], min(n_tiles, len(coco["images"])))
    pixels = np.full((len(image_records), size, size, 3), 114, np.uint8)
    for index, image_record in enumerate(image_records):
        with Image.open(image_record["file_name"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        height, width = min(rgb.shape[0], size), min(rgb.shape[1], size)
        pixels[index, :height, :width] = rgb[:height, :width]
    tensor = pixels.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    if normalize == "imagenet":
        tensor = (tensor - np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)) / \
            np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
    return tensor


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--tiles", type=Path, required=True, help="coco/train.json of the training set")
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", default="entropy", choices=["entropy", "max"])
    parser.add_argument("--high-precision", default="fp16", choices=["fp16", "fp32"],
                        help="type of the layers left unquantized (TensorRT 11 runs them in the type the ONNX gives)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists")
    spec = yaml.safe_load(args.models.read_text())["models"][args.model]
    calibration = calibration_batch(args.tiles, args.n, spec["input_size"], spec.get("normalize", "unit"), args.seed)
    from modelopt.onnx.quantization import quantize
    options = dict(onnx_path=str(args.onnx), quantize_mode="int8", calibration_method=args.method,
              output_path=str(args.out), high_precision_dtype=args.high_precision)
    if spec.get("orig_size_input"):
        input_size = spec["input_size"]
        options["calibration_data"] = {"images": calibration, spec["orig_size_input"]: np.tile(np.array([[input_size, input_size]], np.int64), (len(calibration), 1))}
    else:
        options["calibration_data"] = calibration
    quantize(**options)
    meta = {"model": args.model, "onnx": str(args.onnx), "tiles": str(args.tiles), "n": len(calibration), "seed": args.seed,
            "method": args.method, "high_precision": args.high_precision, "out": str(args.out)}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    from .sidecars import copy_layer_groups
    copy_layer_groups(args.onnx, args.out)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
