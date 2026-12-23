from __future__ import annotations

from bisect import bisect_right
from typing import Iterable, Sequence

from ..boxes import SIZE_BUCKETS
from .matching import FP, TP, ImageRecord


def _sorted_detections(records: Iterable[ImageRecord]) -> list[tuple[float, int]]:
    detections = [detection for record in records for detection in record.detections if detection[1] != -1]
    detections.sort(key=lambda detection: -detection[0])
    return detections


def count_ground_truths(records: Iterable[ImageRecord]) -> int:
    return sum(len(record.ground_truths) for record in records)


def average_precision(records: Sequence[ImageRecord]) -> float | None:
    n_positive = count_ground_truths(records)
    if n_positive == 0:
        return None
    detections = _sorted_detections(records)
    true_pos = false_pos = 0
    recalls, precisions = [], []
    for _, kind in detections:
        if kind == TP:
            true_pos += 1
        else:
            false_pos += 1
        recalls.append(true_pos / n_positive)
        precisions.append(true_pos / (true_pos + false_pos))
    for index in range(len(precisions) - 2, -1, -1):
        if precisions[index] < precisions[index + 1]:
            precisions[index] = precisions[index + 1]
    total, cursor = 0.0, 0
    for step in range(101):
        recall_level = step / 100
        while cursor < len(recalls) and recalls[cursor] < recall_level:
            cursor += 1
        total += precisions[cursor] if cursor < len(recalls) else 0.0
    return total / 101


def at_threshold(records: Sequence[ImageRecord], threshold: float) -> dict:
    true_pos = sum(1 for record in records for score, kind in record.detections if kind == TP and score >= threshold)
    false_pos = sum(1 for record in records for score, kind in record.detections if kind == FP and score >= threshold)
    n_positive = count_ground_truths(records)
    found = sum(1 for record in records for match_score, _ in record.ground_truths if match_score >= threshold and match_score >= 0)
    assert found == true_pos, "every TP detection matches exactly one ground-truth box"
    recall = true_pos / n_positive if n_positive else None
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else None
    f1 = (2 * recall * precision / (recall + precision)
          if recall is not None and precision and recall + precision > 0 else 0.0)
    buckets = {}
    for name, _, _ in SIZE_BUCKETS:
        bucket_scores = [match_score for record in records for match_score, bucket in record.ground_truths if bucket == name]
        buckets[name] = {"n": len(bucket_scores),
                         "recall": (sum(1 for match_score in bucket_scores if match_score >= threshold and match_score >= 0) / len(bucket_scores)) if bucket_scores else None}
    n_images = len(records)
    return {"threshold": threshold, "n_images": n_images, "n_gt": n_positive, "tp": true_pos, "fp": false_pos,
            "recall": recall, "precision": precision, "f1": f1,
            "fa_per_frame": false_pos / n_images if n_images else None,
            "frames_with_fa": sum(1 for record in records if any(kind == FP and score >= threshold for score, kind in record.detections)) / n_images
            if n_images else None,
            "recall_by_size": buckets}


def _candidates(records: Sequence[ImageRecord]) -> list[float]:
    return sorted({score for record in records for score, kind in record.detections if kind != -1}, reverse=True)


def threshold_max_f1(records: Sequence[ImageRecord]) -> float:
    n_positive = count_ground_truths(records)
    detections = _sorted_detections(records)
    best_threshold, best_f1 = 1.0, -1.0
    true_pos = false_pos = 0
    index = 0
    while index < len(detections):
        score = detections[index][0]
        while index < len(detections) and detections[index][0] == score:
            true_pos += detections[index][1] == TP
            false_pos += detections[index][1] == FP
            index += 1
        if n_positive == 0:
            break
        recall, precision = true_pos / n_positive, true_pos / (true_pos + false_pos)
        f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = score, f1
    return best_threshold


def threshold_for_fa(records: Sequence[ImageRecord], target_fa_per_frame: float) -> float:
    n_images = len(records)
    detections = _sorted_detections(records)
    best_threshold = float("inf")
    false_pos = 0
    index = 0
    while index < len(detections):
        score = detections[index][0]
        while index < len(detections) and detections[index][0] == score:
            false_pos += detections[index][1] == FP
            index += 1
        if false_pos / n_images <= target_fa_per_frame:
            best_threshold = score
        else:
            break
    return best_threshold


# Several validation sets (a model trained on the union of datasets): each set weighs the same ("macro"), so the
# threshold is not decided by whichever dataset has the most annotated people. With one set these reduce to the
# single-set rules above.

def _set_counts(records: Sequence[ImageRecord]) -> tuple[list[float], list[int], list[int], int, int]:
    """Negated scores in ascending order and the TP/FP counts at or above each score, plus the set's people and frames."""
    negated, true_pos_counts, false_pos_counts = [], [], []
    true_pos = false_pos = 0
    for score, kind in _sorted_detections(records):
        true_pos += kind == TP
        false_pos += kind == FP
        negated.append(-score)
        true_pos_counts.append(true_pos)
        false_pos_counts.append(false_pos)
    return negated, true_pos_counts, false_pos_counts, count_ground_truths(records), len(records)


def _counts_at(counts, threshold: float) -> tuple[int, int]:
    negated, true_pos_counts, false_pos_counts = counts[:3]
    kept = bisect_right(negated, -threshold)
    return (true_pos_counts[kept - 1], false_pos_counts[kept - 1]) if kept else (0, 0)


def _macro_candidates(record_sets: Sequence[Sequence[ImageRecord]]) -> list[float]:
    return sorted({score for records in record_sets for score in _candidates(records)}, reverse=True)


def macro_f1_at(record_sets: Sequence[Sequence[ImageRecord]], threshold: float) -> float:
    """Mean over the sets of each set's F1 at the threshold."""
    return sum(at_threshold(records, threshold)["f1"] for records in record_sets) / len(record_sets)


def threshold_max_f1_macro(record_sets: Sequence[Sequence[ImageRecord]]) -> float:
    """Threshold that maximises the mean of the per-set F1 scores; the highest one on ties."""
    if len(record_sets) == 1:
        return threshold_max_f1(record_sets[0])
    counts = [_set_counts(records) for records in record_sets]
    if any(set_counts[3] == 0 for set_counts in counts):
        raise ValueError("every validation set needs at least one person")
    best_threshold, best_f1 = 1.0, -1.0
    for threshold in _macro_candidates(record_sets):
        total = 0.0
        for set_counts in counts:
            true_pos, false_pos = _counts_at(set_counts, threshold)
            if true_pos:
                recall, precision = true_pos / set_counts[3], true_pos / (true_pos + false_pos)
                total += 2 * recall * precision / (recall + precision)
        if total / len(counts) > best_f1:
            best_threshold, best_f1 = threshold, total / len(counts)
    return best_threshold


def threshold_for_fa_macro(record_sets: Sequence[Sequence[ImageRecord]], target_fa_per_frame: float) -> float:
    """Lowest threshold whose mean over the sets of false alarms per frame stays within the target."""
    if len(record_sets) == 1:
        return threshold_for_fa(record_sets[0], target_fa_per_frame)
    counts = [_set_counts(records) for records in record_sets]
    best_threshold = float("inf")
    for threshold in _macro_candidates(record_sets):
        mean_fa = sum(_counts_at(set_counts, threshold)[1] / set_counts[4] for set_counts in counts) / len(counts)
        if mean_fa <= target_fa_per_frame:
            best_threshold = threshold
        else:
            break
    return best_threshold
