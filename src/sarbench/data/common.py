from __future__ import annotations

import hashlib
import json
import struct
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
PERSON = {"id": 1, "name": "person", "supercategory": "person"}


@dataclass
class Item:
    file: Path
    relative_path: str
    width: int
    height: int
    persons: list = field(default_factory=list)
    ignores: list = field(default_factory=list)
    group: str = ""
    split: str = ""
    meta: dict = field(default_factory=dict)


def image_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as handle:
        head = handle.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            width, height = struct.unpack(">II", head[16:24])
            return int(width), int(height)
        if head[:2] != b"\xff\xd8":
            raise ValueError(f"{path}: not a JPEG or PNG")
        handle.seek(2)
        while True:
            byte = handle.read(1)
            while byte and byte != b"\xff":
                byte = handle.read(1)
            while byte == b"\xff":
                byte = handle.read(1)
            if not byte:
                break
            marker = byte[0]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            segment_length = struct.unpack(">H", handle.read(2))[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                handle.read(1)
                height, width = struct.unpack(">HH", handle.read(4))
                return int(width), int(height)
            handle.seek(segment_length - 2, 1)
    raise ValueError(f"{path}: no SOF marker found")


def exif_orientation(path: Path) -> int:
    try:
        with open(path, "rb") as handle:
            data = handle.read(65536)
    except OSError:
        return 1
    exif_start = data.find(b"Exif\x00\x00")
    if exif_start < 0:
        return 1
    tiff = data[exif_start + 6:]
    if len(tiff) < 8:
        return 1
    byte_order = "<" if tiff[:2] == b"II" else ">"
    try:
        ifd_offset = struct.unpack(byte_order + "I", tiff[4:8])[0]
        n_entries = struct.unpack(byte_order + "H", tiff[ifd_offset:ifd_offset + 2])[0]
        for entry_index in range(n_entries):
            entry = tiff[ifd_offset + 2 + 12 * entry_index: ifd_offset + 14 + 12 * entry_index]
            tag, value_type, value_count = struct.unpack(byte_order + "HHI", entry[:8])
            if tag == 0x0112:
                return struct.unpack(byte_order + "H", entry[8:10])[0]
    except struct.error:
        return 1
    return 1


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def read_voc(xml_path: Path, person_names: set[str], ignore_names: set[str] = frozenset()):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(float(size.findtext("width"))) if size is not None else 0
    height = int(float(size.findtext("height"))) if size is not None else 0
    persons, ignores, unknown = [], [], set()
    for element in root.iter("object"):
        name = (element.findtext("name") or "").strip().lower()
        bndbox = element.find("bndbox")
        box = tuple(float(bndbox.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
        difficult = (element.findtext("difficult") or "0").strip() == "1"
        if name in person_names:
            (ignores if difficult else persons).append(box)
        elif name in ignore_names:
            ignores.append(box)
        else:
            unknown.add(name)
    return width, height, persons, ignores, (root.findtext("filename") or "").strip(), unknown


def read_yolo(txt_path: Path, width: int, height: int, person_ids: set[int]):
    persons = []
    for line in txt_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id, center_x, center_y, box_width, box_height = int(parts[0]), *map(float, parts[1:5])
        if class_id in person_ids:
            persons.append(((center_x - box_width / 2) * width, (center_y - box_height / 2) * height,
                            (center_x + box_width / 2) * width, (center_y + box_height / 2) * height))
    return persons


def clean_boxes(boxes: Iterable, width: int, height: int, min_side: float = 1.0) -> tuple[list, int]:
    kept, dropped = [], 0
    for box in boxes:
        left, top, right, bottom = max(0.0, box[0]), max(0.0, box[1]), min(float(width), box[2]), min(float(height), box[3])
        if right - left < min_side or bottom - top < min_side:
            dropped += 1
            continue
        kept.append((left, top, right, bottom))
    return kept, dropped


def to_coco(items: list[Item], dataset: str, info: dict | None = None, start_id: int = 1) -> dict:
    images, annotations = [], []
    annotation_id = 1
    for index, item in enumerate(items):
        image_id = start_id + index
        images.append({"id": image_id, "file_name": item.relative_path, "width": item.width, "height": item.height,
                       "dataset": dataset, "group": item.group, "split": item.split, **item.meta})
        for boxes, crowd in ((item.persons, 0), (item.ignores, 1)):
            for box in boxes:
                width, height = box[2] - box[0], box[3] - box[1]
                annotations.append({"id": annotation_id, "image_id": image_id, "category_id": 1, "iscrowd": crowd,
                             "bbox": [round(box[0], 2), round(box[1], 2), round(width, 2), round(height, 2)],
                             "area": round(width * height, 2)})
                annotation_id += 1
    return {"info": {"dataset": dataset, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(info or {})},
            "images": images, "annotations": annotations, "categories": [PERSON]}


def write_json(payload: dict, path: Path, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise SystemExit(f"STOP: {path} exists (pass --overwrite to replace a derived file)")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


def list_images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*") if path.suffix in IMAGE_SUFFIXES and path.is_file())
