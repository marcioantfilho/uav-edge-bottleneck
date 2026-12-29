from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from ..boxes import xywh_to_xyxy
from ..tiling import boxes_in_tile, tile_grid
from .common import PERSON, write_json

GREY = (114, 114, 114)


def expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path)))


def plan_tiles(coco: dict, tile: int, overlap: int, min_visible: float):
    boxes_by_image: dict[int, tuple[list, list]] = {image_record["id"]: ([], []) for image_record in coco["images"]}
    for annotation in coco["annotations"]:
        boxes_by_image[annotation["image_id"]][1 if annotation.get("iscrowd") else 0].append(xywh_to_xyxy(annotation["bbox"]))
    plans = []
    for image_record in coco["images"]:
        persons, ignores = boxes_by_image[image_record["id"]]
        for tile_box in tile_grid(image_record["width"], image_record["height"], tile, overlap):
            kept, dropped = boxes_in_tile(tile_box, persons, min_visible)
            ignore_parts, _ = boxes_in_tile(tile_box, ignores, 0.0)
            plans.append({"image": image_record, "tile": tile_box, "kept": kept, "grey": dropped + ignore_parts})
    return plans


def select(plans: list, empty_ratio: float, max_positive: int | None, seed: int) -> tuple[list, dict]:
    random_generator = random.Random(seed)
    positive = [plan for plan in plans if plan["kept"]]
    background = [plan for plan in plans if not plan["kept"] and not plan["grey"]]
    n_positive_available = len(positive)
    if max_positive and len(positive) > max_positive:
        positive = random_generator.sample(positive, max_positive)
    n_background = min(len(background), round(empty_ratio * len(positive)))
    chosen_background = random_generator.sample(background, n_background)
    selected = sorted(positive + chosen_background, key=lambda plan: (plan["image"]["id"], plan["tile"][1], plan["tile"][0]))
    return selected, {"positive_available": n_positive_available, "positive_kept": len(positive), "background_available": len(background),
                 "background_kept": n_background, "greyed_only_tiles_skipped": sum(1 for plan in plans if not plan["kept"] and plan["grey"])}


def write_tiles(chosen: list, source_root: Path, out_dir: Path, quality: int, dataset: str, info: dict) -> dict:
    from PIL import Image, ImageDraw
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    open_image_id, open_image = None, None
    annotation_id = 1
    for tile_id, plan in enumerate(chosen, start=1):
        image_record = plan["image"]
        if image_record["id"] != open_image_id:
            if open_image is not None:
                open_image.close()
            open_image = Image.open(source_root / image_record["file_name"]).convert("RGB")
            if open_image.size != (image_record["width"], image_record["height"]):
                raise SystemExit(f"STOP: {image_record['file_name']} is {open_image.size}, annotations say "
                                 f"{image_record['width']}x{image_record['height']}")
            open_image_id = image_record["id"]
        left, top, right, bottom = plan["tile"]
        crop = open_image.crop((left, top, right, bottom))
        if plan["grey"]:
            draw = ImageDraw.Draw(crop)
            for grey_box in plan["grey"]:
                draw.rectangle([grey_box[0], grey_box[1], grey_box[2], grey_box[3]], fill=GREY)
        name = f"{image_record['id']:06d}_{Path(image_record['file_name']).stem}_x{left}_y{top}.jpg"
        crop.save(image_dir / name, quality=quality, subsampling=0)
        images.append({"id": tile_id, "file_name": f"images/{name}", "width": right - left, "height": bottom - top,
                       "source_image_id": image_record["id"], "source_file": image_record["file_name"], "tile": [left, top, right, bottom],
                       "dataset": dataset, "group": image_record.get("group", "")})
        for box in plan["kept"]:
            width, height = box[2] - box[0], box[3] - box[1]
            annotations.append({"id": annotation_id, "image_id": tile_id, "category_id": 1, "iscrowd": 0,
                         "bbox": [round(box[0], 2), round(box[1], 2), round(width, 2), round(height, 2)], "area": round(width * height, 2)})
            annotation_id += 1
    if open_image is not None:
        open_image.close()
    coco = {"info": info, "images": images, "annotations": annotations, "categories": [PERSON]}
    write_json(coco, out_dir / "tiles.json", overwrite=False)
    return coco


def override_tile(tile_config: dict, tile: int | None, overlap: int | None) -> dict:
    if tile is None:
        return tile_config
    if overlap is None:
        raise SystemExit("STOP: --tile needs --overlap")
    return {**tile_config, "tile": tile, "overlap": overlap}


def scaled_cap(positive_cap: int | None, base_tile: int, tile: int) -> int | None:
    """Cap on positive tiles for another tile side, keeping the same image area as the configured cap."""
    if positive_cap is None:
        return None
    return round(positive_cap * (base_tile / tile) ** 2)


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", nargs="+", default=["train", "val"])
    parser.add_argument("--tile", type=int, help="tile side other than the configured one")
    parser.add_argument("--overlap", type=int, help="with --tile: overlap in pixels")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    tile_config = override_tile(config["training_tiles"], args.tile, args.overlap)
    dataset_config = config["datasets"][args.dataset]
    source_root = expand(dataset_config["root"])
    for split in args.split:
        coco = json.loads((expand(config["derived_root"]) / args.dataset / f"{split}.json").read_text())
        plans = plan_tiles(coco, tile_config["tile"], tile_config["overlap"], tile_config["min_visible"])
        positive_cap = scaled_cap(dataset_config.get("max_positive_tiles", {}).get(split), config["training_tiles"]["tile"],
                                  tile_config["tile"])
        chosen, stats = select(plans, tile_config["empty_ratio"], positive_cap, config["split_seed"])
        out_dir = expand(config["tiles_root"]) / f"t{tile_config['tile']}" / args.dataset / split
        if (out_dir / "tiles.json").exists():
            raise SystemExit(f"STOP: {out_dir} already has tiles")
        info = {"dataset": args.dataset, "split": split, **tile_config, "seed": config["split_seed"], **stats}
        result = write_tiles(chosen, source_root, out_dir, tile_config["jpeg_quality"], args.dataset, info)
        print(json.dumps({"dataset": args.dataset, "split": split, "tiles": len(result["images"]),
                          "persons": len(result["annotations"]), **stats}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
