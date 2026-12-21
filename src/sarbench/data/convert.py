from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .common import Item, clean_boxes, exif_orientation, image_size, list_images, read_voc, read_yolo


class Report(Counter):
    pass


def _check_orientation(path: Path, report: Report) -> None:
    orientation = exif_orientation(path)
    if orientation not in (0, 1):
        report["exif_rotated"] += 1
        raise SystemExit(f"STOP: {path} has EXIF orientation {orientation}; boxes refer to the stored grid. "
                         "Check the dataset before converting (do not auto-rotate silently).")


VISDRONE_SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val",
                   "test": "VisDrone2019-DET-test-dev"}


def visdrone(root: Path, config: dict, report: Report) -> list[Item]:
    items = []
    for split, folder in VISDRONE_SPLITS.items():
        image_dir, annotation_dir = root / folder / "images", root / folder / "annotations"
        if not image_dir.is_dir():
            raise SystemExit(f"STOP: {image_dir} not found")
        for image_path in list_images(image_dir):
            width, height = image_size(image_path)
            persons, ignores = [], []
            for line in (annotation_dir / (image_path.stem + ".txt")).read_text().splitlines():
                values = [int(field) for field in line.strip().rstrip(",").split(",")[:8] if field != ""]
                if len(values) < 6:
                    continue
                left, top, box_width, box_height, score, category = values[:6]
                box = (left, top, left + box_width, top + box_height)
                if category in (1, 2):
                    (persons if score == 1 else ignores).append(box)
                    report["person" if score == 1 else "person_score0_to_ignore"] += 1
                elif category == 0:
                    ignores.append(box)
                    report["ignored_region"] += 1
            persons, n_degenerate = clean_boxes(persons, width, height)
            ignores, _ = clean_boxes(ignores, width, height)
            report["degenerate_dropped"] += n_degenerate
            items.append(Item(image_path, str(image_path.relative_to(root)), width, height, persons, ignores,
                              group="vd_" + image_path.stem.split("_")[0], split=split))
            report[f"images_{split}"] += 1
    return items


def tinyperson(root: Path, config: dict, report: Report) -> list[Item]:
    items = []
    for split, ann_name in config["annotation_files"].items():
        coco = json.loads((root / ann_name).read_text())
        category_names = {category["id"]: category["name"].lower() for category in coco["categories"]}
        annotations_by_image: dict[int, list] = {}
        for annotation in coco["annotations"]:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
        image_root = root / config["image_dirs"][split]
        for image_record in coco["images"]:
            path = image_root / image_record["file_name"]
            if not path.exists():
                report["missing_image"] += 1
                continue
            width, height = image_record.get("width") or 0, image_record.get("height") or 0
            if not width or not height:
                width, height = image_size(path)
            persons, ignores = [], []
            for annotation in annotations_by_image.get(image_record["id"], []):
                left, top, box_width, box_height = annotation["bbox"]
                box = (left, top, left + box_width, top + box_height)
                flagged = annotation.get("ignore") or annotation.get("uncertain") or annotation.get("logo") or annotation.get("iscrowd")
                name = category_names.get(annotation["category_id"], "")
                if flagged or name not in config["person_categories"]:
                    ignores.append(box)
                    report["to_ignore"] += 1
                else:
                    persons.append(box)
                    report["person"] += 1
            persons, n_degenerate = clean_boxes(persons, width, height)
            ignores, _ = clean_boxes(ignores, width, height)
            report["degenerate_dropped"] += n_degenerate
            video_match = re.search(r"V\d+", image_record["file_name"])
            items.append(Item(path, str(path.relative_to(root)), width, height, persons, ignores,
                              group="tp_" + (video_match.group(0) if video_match else Path(image_record["file_name"]).stem), split=split))
            report[f"images_{split}"] += 1
    return items


def _voc_folder(root: Path, config: dict, report: Report, prefix: str) -> list[Item]:
    person_names = {name.lower() for name in config["person_names"]}
    ignore_names = {name.lower() for name in config.get("ignore_names", [])}
    group_pattern = re.compile(config["group_regex"]) if config.get("group_regex") else None
    aliases = config.get("group_aliases", {})
    items = []
    for image_path in list_images(root / config.get("image_dir", ".")):
        if config.get("exclude_regex") and re.search(config["exclude_regex"], str(image_path)):
            continue
        _check_orientation(image_path, report)
        xml_path = _find_label(image_path, root, config, ".xml")
        txt_path = _find_label(image_path, root, config, ".txt")
        width, height = image_size(image_path)
        if xml_path is not None:
            xml_width, xml_height, persons, ignores, _, unknown = read_voc(xml_path, person_names, ignore_names)
            if (xml_width, xml_height) != (width, height) and xml_width and xml_height:
                report["xml_size_mismatch"] += 1
            for class_name in unknown:
                report[f"unknown_class:{class_name}"] += 1
        elif txt_path is not None:
            persons, ignores = read_yolo(txt_path, width, height, set(config.get("yolo_person_ids", [0]))), []
        else:
            report["no_label_file"] += 1
            if config.get("skip_unlabeled"):
                continue
            persons, ignores = [], []
        persons, n_degenerate = clean_boxes(persons, width, height)
        ignores, _ = clean_boxes(ignores, width, height)
        report["degenerate_dropped"] += n_degenerate
        report["person"] += len(persons)
        group = ""
        if group_pattern:
            group_match = group_pattern.search(image_path.name)
            group = group_match.group(1) if group_match else ""
            group = aliases.get(group, group)
        items.append(Item(image_path, str(image_path.relative_to(root)), width, height, persons, ignores,
                          group=f"{prefix}_{group}" if group else "", split="",
                          meta={"source_split": _source_split(image_path, root)}))
        report["images"] += 1
    return items


def _find_label(image_path: Path, root: Path, config: dict, suffix: str) -> Path | None:
    candidates = [image_path.with_suffix(suffix)]
    if config.get("label_dir"):
        candidates.append(root / config["label_dir"] / (image_path.stem + suffix))
    for name in ("labels", "annotations", "Annotations", "xml"):
        candidates.append(image_path.parent.parent / name / (image_path.stem + suffix))
    return next((candidate for candidate in candidates if candidate.exists()), None)


def _source_split(image_path: Path, root: Path) -> str:
    parts = [part.lower() for part in image_path.relative_to(root).parts]
    for split in ("train", "val", "valid", "test"):
        if any(split == part or part.startswith(split) for part in parts):
            return split
    return ""


def heridal(root: Path, config: dict, report: Report) -> list[Item]:
    return _voc_folder(root, config, report, "he")


def sard(root: Path, config: dict, report: Report) -> list[Item]:
    return _voc_folder(root, config, report, "sd")


def seadronessee(root: Path, config: dict, report: Report) -> list[Item]:
    items = []
    for split, ann_name in config["annotation_files"].items():
        coco = json.loads((root / ann_name).read_text())
        category_names = {category["id"]: category["name"].lower() for category in coco["categories"]}
        annotations_by_image: dict[int, list] = {}
        for annotation in coco["annotations"]:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
        image_root = root / config["image_dirs"][split]
        for image_record in coco["images"]:
            path = image_root / image_record["file_name"]
            if not path.exists():
                report["missing_image"] += 1
                continue
            width, height = image_record.get("width") or 0, image_record.get("height") or 0
            if not width or not height:
                width, height = image_size(path)
            persons, ignores = [], []
            for annotation in annotations_by_image.get(image_record["id"], []):
                left, top, box_width, box_height = annotation["bbox"]
                name = category_names.get(annotation["category_id"], "")
                if name in config["person_categories"]:
                    persons.append((left, top, left + box_width, top + box_height))
                elif name in config.get("ignore_categories", []):
                    ignores.append((left, top, left + box_width, top + box_height))
            persons, _ = clean_boxes(persons, width, height)
            ignores, _ = clean_boxes(ignores, width, height)
            report["person"] += len(persons)
            source = image_record.get("source") or {}
            video = str(source.get("video") or image_record.get("video_id") or "")
            items.append(Item(path, str(path.relative_to(root)), width, height, persons, ignores,
                              group=f"sds_{video}" if video else "", split=config["split_map"][split]))
    return items


CONVERTERS = {"visdrone": visdrone, "tinyperson": tinyperson, "heridal": heridal, "sard": sard,
              "seadronessee": seadronessee}
