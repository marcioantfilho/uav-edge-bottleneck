from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

from .pipeline import ModelSpec, OnnxRunner, Pipeline, Strategy


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model", required=True, help="key under models: in the config")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path)
    source.add_argument("--engine", type=Path)
    parser.add_argument("--gt", type=Path, required=True, help="harmonised COCO JSON of the split")
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--strategy", default="tile:640:128")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--limit", type=int, help="first N images only (smoke tests)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"STOP: {args.out} exists")

    models_config = yaml.safe_load(args.models.read_text())
    spec = ModelSpec.from_config(args.model, models_config["models"][args.model])
    post_config = models_config["postprocess"]
    if args.onnx:
        runner, model_file = OnnxRunner(str(args.onnx)), args.onnx
    else:
        from ..edge.trt_runner import TrtRunner
        runner, model_file = TrtRunner(str(args.engine)), args.engine
        spec.input_size = runner.input_size
    strategy = Strategy.parse(args.strategy)
    pipeline = Pipeline(spec, runner, strategy, min_score=args.conf, nms_iou=post_config["nms_iou"], merge_iou=post_config["merge_iou"],
                    merge_metric=post_config["merge_metric"], max_det_tile=post_config["max_det_tile"],
                    max_det=post_config["max_det"], batch=args.batch)

    coco = json.loads(args.gt.read_text())
    images = coco["images"][:args.limit] if args.limit else coco["images"]
    preds, times = [], []
    start_time = time.time()
    for index, image_record in enumerate(images, 1):
        data = (args.images_root / image_record["file_name"]).read_bytes()
        boxes, scores, timings = pipeline.process(data)
        times.append(timings["total_ms"])
        for box, score in zip(boxes.tolist(), scores.tolist()):
            preds.append({"image_id": image_record["id"], "bbox": [round(box[0], 2), round(box[1], 2),
                                                         round(box[2] - box[0], 2), round(box[3] - box[1], 2)],
                          "score": round(score, 5)})
        if index % 100 == 0:
            print(f"{index}/{len(images)} images, {len(preds)} boxes", flush=True)
    result = {"model": args.model, "model_file": str(model_file), "model_sha256": sha256(model_file),
           "gt": str(args.gt), "gt_sha256": sha256(args.gt), "strategy": str(strategy), "batch": args.batch,
           "conf": args.conf, "postprocess": post_config, "n_images": len(images), "limited": bool(args.limit),
           "wall_s": round(time.time() - start_time, 1), "host": platform.node(),
           "note": "per-frame times here are not the latency measurement (see edge/bench.py)",
           "predictions": preds}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"} | {"n_boxes": len(preds)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
