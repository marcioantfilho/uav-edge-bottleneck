from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Sequence

from .matching import ImageRecord


def by_group(records: Sequence[ImageRecord]) -> list[list[ImageRecord]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.group].append(record)
    return [groups[group] for group in sorted(groups)]


def percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("empty")
    position = (len(sorted_values) - 1) * fraction
    lower, upper = int(position), min(int(position) + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def bootstrap_ci(records: Sequence[ImageRecord], stat: Callable[[list[ImageRecord]], float | None],
                 n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    groups = by_group(records)
    random_generator = random.Random(seed)
    values = []
    for _ in range(n_resamples):
        sample = [record for _ in range(len(groups)) for record in groups[random_generator.randrange(len(groups))]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    values.sort()
    return {"point": stat(list(records)), "lo": percentile(values, alpha / 2), "hi": percentile(values, 1 - alpha / 2),
            "n_boot": len(values), "n_groups": len(groups), "seed": seed}


def paired_bootstrap_diff(records_a: Sequence[ImageRecord], records_b: Sequence[ImageRecord],
                          stat: Callable[[list[ImageRecord]], float | None],
                          n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05,
                          stat_b: Callable[[list[ImageRecord]], float | None] | None = None) -> dict:
    stat_a = stat
    stat_b = stat_b or stat
    groups_a = {group: members for group, members in zip(sorted({record.group for record in records_a}), by_group(records_a))}
    groups_b = {group: members for group, members in zip(sorted({record.group for record in records_b}), by_group(records_b))}
    if set(groups_a) != set(groups_b):
        raise ValueError("the two record sets do not cover the same groups")
    keys = sorted(groups_a)
    random_generator = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        picked = [keys[random_generator.randrange(len(keys))] for _ in keys]
        value_a = stat_a([record for group in picked for record in groups_a[group]])
        value_b = stat_b([record for group in picked for record in groups_b[group]])
        if value_a is not None and value_b is not None:
            diffs.append(value_b - value_a)
    diffs.sort()
    point_a, point_b = stat_a(list(records_a)), stat_b(list(records_b))
    return {"point": None if point_a is None or point_b is None else point_b - point_a,
            "lo": percentile(diffs, alpha / 2), "hi": percentile(diffs, 1 - alpha / 2),
            "n_boot": len(diffs), "n_groups": len(keys), "seed": seed}
