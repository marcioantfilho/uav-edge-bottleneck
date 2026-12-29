from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from .common import write_json

SPLIT_DIR = {"train": "train", "val": "valid"}


def expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path)))


def merge(sources: list[str], tiles_root: Path, split: str) -> dict:
    images, annotations, source_info = [], [], {}
    image_id = annotation_id = 0
    for source in sources:
        source_dir = tiles_root / source / split
        coco = json.loads((source_dir / "tiles.json").read_text())
        source_info[source] = coco.get("info", {})
        remap = {}
        for image_record in coco["images"]:
            image_id += 1
            remap[image_record["id"]] = image_id
            images.append({**image_record, "id": image_id, "file_name": str((source_dir / image_record["file_name"]).resolve())})
        for annotation in coco["annotations"]:
            annotation_id += 1
            annotations.append({**annotation, "id": annotation_id, "image_id": remap[annotation["image_id"]]})
    return {"info": {"sources": sources, "split": split, "per_source": source_info},
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person", "supercategory": "person"}]}


def unique_name(image_record: dict) -> str:
    return f"{image_record['dataset']}__{Path(image_record['file_name']).name}"


def write_ultralytics(coco: dict, out_dir: Path, split: str) -> None:
    image_dir, label_dir = out_dir / "images" / split, out_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    boxes_by_image: dict[int, list] = {}
    for annotation in coco["annotations"]:
        boxes_by_image.setdefault(annotation["image_id"], []).append(annotation["bbox"])
    for image_record in coco["images"]:
        name = unique_name(image_record)
        link = image_dir / name
        if not link.exists():
            link.symlink_to(image_record["file_name"])
        image_width, image_height = image_record["width"], image_record["height"]
        lines = [f"0 {(left + width / 2) / image_width:.6f} {(top + height / 2) / image_height:.6f} {width / image_width:.6f} {height / image_height:.6f}"
                 for left, top, width, height in boxes_by_image.get(image_record["id"], [])]
        (label_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))


def write_rfdetr(coco: dict, out_dir: Path, split: str) -> None:
    split_dir = out_dir / SPLIT_DIR[split]
    split_dir.mkdir(parents=True, exist_ok=True)
    renamed = copy.deepcopy(coco)
    for image_record in renamed["images"]:
        name = unique_name(image_record)
        link = split_dir / name
        if not link.exists():
            link.symlink_to(image_record["file_name"])
        image_record["file_name"] = name
    write_json(renamed, split_dir / "_annotations.coco.json", overwrite=True)


def write_dfine(coco: dict, out_dir: Path, split: str) -> None:
    relabelled = copy.deepcopy(coco)
    for annotation in relabelled["annotations"]:
        annotation["category_id"] = 0
    relabelled["categories"] = [{"id": 0, "name": "person", "supercategory": "person"}]
    write_json(relabelled, out_dir / f"{split}.json", overwrite=True)


def build(config: dict, set_name: str, tile: int | None = None) -> Path:
    sources = config["training_sets"][set_name]
    tile = tile or config["training_tiles"]["tile"]
    tiles_root = expand(config["tiles_root"]) / f"t{tile}"
    out_dir = expand(config["sets_root"]) / f"t{tile}" / set_name
    for split in ("train", "val"):
        coco = merge(sources, tiles_root, split)
        write_json(coco, out_dir / "coco" / f"{split}.json", overwrite=True)
        write_ultralytics(coco, out_dir / "yolo", split)
        write_rfdetr(coco, out_dir / "rfdetr", split)
        write_dfine(coco, out_dir / "dfine", split)
        print(json.dumps({"set": set_name, "split": split, "tiles": len(coco["images"]),
                          "persons": len(coco["annotations"])}))
    (out_dir / "yolo" / "data.yaml").write_text(
        f"path: {(out_dir / 'yolo').resolve()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [person]\n")
    test_dir = out_dir / "rfdetr" / "test"
    if not test_dir.exists():
        test_dir.symlink_to((out_dir / "rfdetr" / "valid").resolve())
    return out_dir


def main() -> int:
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/datasets.yaml"))
    parser.add_argument("--set", nargs="+", required=True, help="names under training_sets in the config")
    parser.add_argument("--tile", type=int, help="tile side other than the configured one")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for set_name in args.set:
        build(config, set_name, args.tile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
