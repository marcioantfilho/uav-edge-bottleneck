from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..boxes import Box, center, contains_point, fraction_inside, iou, size_bucket

TP, FP, IGNORED = 1, 0, -1


@dataclass
class ImageRecord:
    image_id: int
    group: str
    detections: list = field(default_factory=list)
    ground_truths: list = field(default_factory=list)


@dataclass(frozen=True)
class Rule:
    kind: str = "iou"
    threshold: float = 0.5
    margin: float = 1.5

    @property
    def name(self) -> str:
        return f"iou{self.threshold:g}" if self.kind == "iou" else f"point{self.margin:g}"


def match_image(image_id: int, group: str, gt_boxes: Sequence[Box], ignore_boxes: Sequence[Box],
                det_boxes: Sequence[Box], det_scores: Sequence[float], rule: Rule) -> ImageRecord:
    order = sorted(range(len(det_boxes)), key=lambda index: -det_scores[index])
    matched = [-1.0] * len(gt_boxes)
    taken = [False] * len(gt_boxes)
    record = ImageRecord(image_id, group)
    for index in order:
        det_box, score = det_boxes[index], float(det_scores[index])
        if rule.kind == "iou":
            best_gt, best_iou = -1, rule.threshold
            for gt_index, gt_box in enumerate(gt_boxes):
                if taken[gt_index]:
                    continue
                overlap = iou(det_box, gt_box)
                if overlap >= best_iou:
                    best_gt, best_iou = gt_index, overlap
            if best_gt >= 0:
                taken[best_gt] = True
                matched[best_gt] = score
                record.detections.append((score, TP))
            elif any(fraction_inside(det_box, region) >= rule.threshold for region in ignore_boxes):
                record.detections.append((score, IGNORED))
            else:
                record.detections.append((score, FP))
        elif rule.kind == "point":
            center_x, center_y = center(det_box)
            best_gt, best_distance = -1, float("inf")
            duplicate = False
            for gt_index, gt_box in enumerate(gt_boxes):
                if not contains_point(gt_box, center_x, center_y, rule.margin):
                    continue
                if taken[gt_index]:
                    duplicate = True
                    continue
                gt_center_x, gt_center_y = center(gt_box)
                distance = (gt_center_x - center_x) ** 2 + (gt_center_y - center_y) ** 2
                if distance < best_distance:
                    best_gt, best_distance = gt_index, distance
            if best_gt >= 0:
                taken[best_gt] = True
                matched[best_gt] = score
                record.detections.append((score, TP))
            elif duplicate or any(contains_point(region, center_x, center_y) for region in ignore_boxes):
                record.detections.append((score, IGNORED))
            else:
                record.detections.append((score, FP))
        else:
            raise ValueError(f"unknown rule {rule.kind}")
    record.ground_truths = [(matched[gt_index], size_bucket(gt_box)) for gt_index, gt_box in enumerate(gt_boxes)]
    return record
