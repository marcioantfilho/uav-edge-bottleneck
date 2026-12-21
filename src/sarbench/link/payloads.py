from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
from pathlib import Path


def parse_variant(variant: str) -> tuple[float, int | None]:
    if variant == "native_orig":
        return 1.0, None
    scale_text, quality_text = variant.split("_")
    scale = 1.0 if scale_text == "native" else int(scale_text[1:]) / 100
    return scale, int(quality_text[1:])


def main() -> int:
    from PIL import Image
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", nargs="+", default=["native_orig", "native_q85", "s50_q85"])
    parser.add_argument("--out", type=Path, default=Path("payloads"))
    args = parser.parse_args()
    coco = json.loads(args.gt.read_text())
    image_records = sorted(random.Random(args.seed).sample(coco["images"], min(args.n, len(coco["images"]))),
                 key=lambda image_record: image_record["id"])
    image_ids = {image_record["id"] for image_record in image_records}
    annotations = [annotation for annotation in coco["annotations"] if annotation["image_id"] in image_ids]
    manifest_path = args.out / "manifest.csv"
    is_new = not manifest_path.exists()
    args.out.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["payload", "file", "sha256", "bytes", "width", "height", "source_file"])
        for variant in args.variants:
            name = f"{args.dataset}_{variant}"
            variant_dir = args.out / name
            if variant_dir.exists():
                raise SystemExit(f"STOP: {variant_dir} exists")
            variant_dir.mkdir()
            scale, quality = parse_variant(variant)
            variant_images = []
            for image_record in image_records:
                source_path = args.images_root / image_record["file_name"]
                file_name = f"{image_record['id']:06d}.jpg"
                if quality is None:
                    shutil.copyfile(source_path, variant_dir / file_name)
                    width, height = image_record["width"], image_record["height"]
                else:
                    with Image.open(source_path) as image:
                        image = image.convert("RGB")
                        if scale != 1.0:
                            image = image.resize((round(image.width * scale), round(image.height * scale)),
                                             Image.Resampling.LANCZOS)
                        width, height = image.size
                        buffer = io.BytesIO()
                        image.save(buffer, format="JPEG", quality=quality, subsampling=2)
                    (variant_dir / file_name).write_bytes(buffer.getvalue())
                data = (variant_dir / file_name).read_bytes()
                writer.writerow([name, file_name, hashlib.sha256(data).hexdigest(), len(data), width, height, image_record["file_name"]])
                variant_images.append({**image_record, "file_name": file_name, "width": width, "height": height})
            scale_x = {image_record["id"]: variant_record["width"] / image_record["width"] for image_record, variant_record in zip(image_records, variant_images)}
            scale_y = {image_record["id"]: variant_record["height"] / image_record["height"] for image_record, variant_record in zip(image_records, variant_images)}
            variant_annotations = [{**annotation, "bbox": [annotation["bbox"][0] * scale_x[annotation["image_id"]], annotation["bbox"][1] * scale_y[annotation["image_id"]],
                                      annotation["bbox"][2] * scale_x[annotation["image_id"]], annotation["bbox"][3] * scale_y[annotation["image_id"]]]}
                       for annotation in annotations]
            (args.out / f"{name}.json").write_text(json.dumps(
                {"info": {"payload": name, "source_gt": str(args.gt), "seed": args.seed},
                 "images": variant_images, "annotations": variant_annotations, "categories": coco["categories"]}))
            print(f"{name}: {len(image_records)} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
