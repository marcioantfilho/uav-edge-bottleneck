from __future__ import annotations

import math
from typing import Iterable, Sequence

Box = Sequence[float]


def xywh_to_xyxy(box: Box) -> tuple[float, float, float, float]:
    left, top, width, height = box
    return (left, top, left + width, top + height)


def xyxy_to_xywh(box: Box) -> tuple[float, float, float, float]:
    left, top, right, bottom = box
    return (left, top, right - left, bottom - top)


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(box_a: Box, box_b: Box) -> float:
    overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    return overlap_width * overlap_height if overlap_width > 0 and overlap_height > 0 else 0.0


def iou(box_a: Box, box_b: Box) -> float:
    overlap_area = intersection(box_a, box_b)
    if overlap_area == 0.0:
        return 0.0
    return overlap_area / (area(box_a) + area(box_b) - overlap_area)


def intersection_over_smaller(box_a: Box, box_b: Box) -> float:
    overlap_area = intersection(box_a, box_b)
    if overlap_area == 0.0:
        return 0.0
    return overlap_area / min(area(box_a), area(box_b))


def fraction_inside(detection: Box, region: Box) -> float:
    detection_area = area(detection)
    return intersection(detection, region) / detection_area if detection_area > 0 else 0.0


def center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def contains_point(box: Box, point_x: float, point_y: float, margin: float = 0.0) -> bool:
    return box[0] - margin <= point_x <= box[2] + margin and box[1] - margin <= point_y <= box[3] + margin


def clip(box: Box, width: float, height: float) -> tuple[float, float, float, float]:
    return (min(max(box[0], 0.0), width), min(max(box[1], 0.0), height), min(max(box[2], 0.0), width), min(max(box[3], 0.0), height))


def size_px(box: Box) -> float:
    return math.sqrt(area(box))


SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("tiny1", 2.0, 8.0),
    ("tiny2", 8.0, 12.0),
    ("tiny3", 12.0, 20.0),
    ("small", 20.0, 32.0),
    ("medium", 32.0, 96.0),
    ("large", 96.0, math.inf),
)


def size_bucket(box: Box) -> str:
    size = size_px(box)
    for name, lower, upper in SIZE_BUCKETS:
        if lower <= size < upper:
            return name
    return "below_tiny" if size < SIZE_BUCKETS[0][1] else "large"


def nms(boxes: Sequence[Box], scores: Sequence[float], threshold: float, metric: str = "iou") -> list[int]:
    overlap_fn = iou if metric == "iou" else intersection_over_smaller
    order = sorted(range(len(boxes)), key=lambda index: -scores[index])
    keep: list[int] = []
    for index in order:
        if all(overlap_fn(boxes[index], boxes[kept_index]) <= threshold for kept_index in keep):
            keep.append(index)
    return keep


def union_bounds(boxes: Iterable[Box]) -> tuple[float, float, float, float] | None:
    box_list = list(boxes)
    if not box_list:
        return None
    return (min(box[0] for box in box_list), min(box[1] for box in box_list), max(box[2] for box in box_list), max(box[3] for box in box_list))
