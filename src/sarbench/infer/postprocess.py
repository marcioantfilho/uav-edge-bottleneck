from __future__ import annotations

import numpy as np


def nms_np(boxes: np.ndarray, scores: np.ndarray, threshold: float, metric: str = "iou") -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    left, top, right, bottom = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best = order[0]
        keep.append(best)
        rest = order[1:]
        overlap_width = np.clip(np.minimum(right[best], right[rest]) - np.maximum(left[best], left[rest]), 0, None)
        overlap_height = np.clip(np.minimum(bottom[best], bottom[rest]) - np.maximum(top[best], top[rest]), 0, None)
        overlap_area = overlap_width * overlap_height
        if metric == "iou":
            denominator = areas[best] + areas[rest] - overlap_area
        else:
            denominator = np.minimum(areas[best], areas[rest])
        overlap = np.where(denominator > 0, overlap_area / np.maximum(denominator, 1e-12), 0.0)
        order = rest[overlap <= threshold]
    return np.asarray(keep, dtype=np.int64)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def decode(layout: str, outputs: dict, input_hw: tuple[int, int], min_score: float, nms_iou: float,
           max_det: int, person_class: int = 0, nc_logits: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    input_height, input_width = input_hw
    per_image = []
    if layout == "yolo_auto":
        output = next(iter(outputs.values()))
        layout = "yolo_e2e" if output.ndim == 3 and output.shape[2] == 6 and output.shape[1] > output.shape[2] else "yolo_raw"
    if layout == "yolo_raw":
        output = next(iter(outputs.values())) if len(outputs) == 1 else outputs["output0"]
        for batch_index in range(output.shape[0]):
            prediction = output[batch_index]
            person_scores = prediction[4 + person_class]
            mask = person_scores >= min_score
            cxcywh, kept_scores = prediction[:4, mask].T, person_scores[mask]
            boxes = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                              cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1)
            keep = nms_np(boxes, kept_scores, nms_iou)[:max_det]
            per_image.append((boxes[keep], kept_scores[keep]))
    elif layout == "yolo_e2e":
        output = next(iter(outputs.values()))
        for batch_index in range(output.shape[0]):
            prediction = output[batch_index]
            mask = (prediction[:, 4] >= min_score) & (prediction[:, 5].round() == person_class)
            per_image.append((prediction[mask, :4], prediction[mask, 4]))
    elif layout == "detr_norm":
        if "dets" in outputs:
            normalised_boxes, logits = outputs["dets"], outputs["labels"]
            scores_all = sigmoid(logits) if nc_logits else logits
        else:
            output = next(iter(outputs.values()))
            normalised_boxes, scores_all = output[..., :4], output[..., 4:]
        for batch_index in range(normalised_boxes.shape[0]):
            kept_scores = scores_all[batch_index][:, person_class] if scores_all.shape[-1] > 1 else scores_all[batch_index][:, 0]
            mask = kept_scores >= min_score
            kept_boxes = normalised_boxes[batch_index][mask]
            boxes = np.stack([(kept_boxes[:, 0] - kept_boxes[:, 2] / 2) * input_width, (kept_boxes[:, 1] - kept_boxes[:, 3] / 2) * input_height,
                              (kept_boxes[:, 0] + kept_boxes[:, 2] / 2) * input_width, (kept_boxes[:, 1] + kept_boxes[:, 3] / 2) * input_height], 1)
            order = np.argsort(-kept_scores[mask], kind="stable")[:max_det]
            per_image.append((boxes[order], kept_scores[mask][order]))
    elif layout == "detr_post":
        labels, boxes, scores = outputs["labels"], outputs["boxes"], outputs["scores"]
        for batch_index in range(boxes.shape[0]):
            mask = (scores[batch_index] >= min_score) & (labels[batch_index] == person_class)
            order = np.argsort(-scores[batch_index][mask], kind="stable")[:max_det]
            per_image.append((boxes[batch_index][mask][order], scores[batch_index][mask][order]))
    elif layout == "tv_post":
        boxes, labels, scores = outputs["boxes"], outputs["labels"], outputs["scores"]
        mask = (scores >= min_score) & (labels == person_class)
        order = np.argsort(-scores[mask], kind="stable")[:max_det]
        per_image.append((boxes[mask][order], scores[mask][order]))
    else:
        raise ValueError(f"unknown output layout {layout}")
    return per_image


def merge_tiles(per_tile: list[tuple[np.ndarray, np.ndarray]], offsets: list[tuple[int, int]],
                nms_iou: float, metric: str, max_det: int) -> tuple[np.ndarray, np.ndarray]:
    box_parts, score_parts = [], []
    for (tile_boxes, tile_scores), (offset_x, offset_y) in zip(per_tile, offsets):
        if len(tile_boxes):
            box_parts.append(tile_boxes + np.array([offset_x, offset_y, offset_x, offset_y], dtype=tile_boxes.dtype))
            score_parts.append(tile_scores)
    if not box_parts:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    boxes, scores = np.concatenate(box_parts), np.concatenate(score_parts)
    if len(per_tile) > 1:
        keep = nms_np(boxes, scores, nms_iou, metric)
    else:
        keep = np.argsort(-scores, kind="stable")
    keep = keep[:max_det]
    return boxes[keep].astype(np.float32), scores[keep].astype(np.float32)
