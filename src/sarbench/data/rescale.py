from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path


def expand(path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def scaled_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    if target_height > height:
        raise ValueError(f"target height {target_height} is above the native {height}: frames are never upscaled")
    return round(width * target_height / height), target_height


def scale_annotation(annotation: dict, scale_x: float, scale_y: float) -> dict:
    left, top, width, height = annotation["bbox"]
    bbox = [left * scale_x, top * scale_y, width * scale_x, height * scale_y]
    return {**annotation, "bbox": [round(value, 2) for value in bbox], "area": round(bbox[2] * bbox[3], 2)}


def encode_jpeg(image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=2)
    return buffer.getvalue()


def rescale_split(coco: dict, images_root: Path, target_height: int, quality: int, out_dir: Path) -> dict:
    """Copy of a split with every frame resized to target_height (aspect kept) and re-encoded as JPEG at quality.

    The native height is re-encoded too, so that every level goes through the same encoder.
    """
    from PIL import Image
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    images, scales = [], {}
    for image_record in coco["images"]:
        new_width, new_height = scaled_size(image_record["width"], image_record["height"], target_height)
        with Image.open(images_root / image_record["file_name"]) as source:
            image = source.convert("RGB")
            if image.size != (image_record["width"], image_record["height"]):
                raise SystemExit(f"STOP: {image_record['file_name']} is {image.size}, annotations say "
                                 f"{image_record['width']}x{image_record['height']}")
            if (new_width, new_height) != image.size:
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            data = encode_jpeg(image, quality)
        file_name = f"images/{image_record['id']:06d}_{Path(image_record['file_name']).stem}.jpg"
        if (out_dir / file_name).exists():
            raise SystemExit(f"STOP: {out_dir / file_name} exists")
        (out_dir / file_name).write_bytes(data)
        images.append({**image_record, "file_name": file_name, "width": new_width, "height": new_height,
                       "source_file": image_record["file_name"], "bytes": len(data),
                       "sha256": hashlib.sha256(data).hexdigest()})
        scales[image_record["id"]] = (new_width / image_record["width"], new_height / image_record["height"])
    annotations = [scale_annotation(annotation, *scales[annotation["image_id"]]) for annotation in coco["annotations"]]
    info = {**coco.get("info", {}), "rescaled_height": target_height, "jpeg_quality": quality,
            "resampling": "PIL Lanczos", "chroma_subsampling": "4:2:0"}
    return {"info": info, "images": images, "annotations": annotations, "categories": coco["categories"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True, help="harmonised COCO JSON of the split")
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--heights", type=int, nargs="+", required=True)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--out-root", type=Path, required=True, help="one folder per height is made here")
    args = parser.parse_args()
    coco = json.loads(args.gt.read_text())
    split = args.gt.stem
    for target_height in args.heights:
        out_dir = args.out_root / f"h{target_height}"
        out_json = out_dir / f"{split}.json"
        if out_json.exists():
            raise SystemExit(f"STOP: {out_json} exists")
        result = rescale_split(coco, args.images_root, target_height, args.quality, out_dir)
        out_json.write_text(json.dumps(result))
        sizes = sorted(image_record["bytes"] for image_record in result["images"])
        print(json.dumps({"height": target_height, "split": split, "images": len(result["images"]),
                          "median_bytes": sizes[len(sizes) // 2]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
