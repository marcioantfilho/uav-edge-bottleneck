from __future__ import annotations

import random
from collections import defaultdict

from .common import Item


def group_split(items: list[Item], fractions: dict[str, float], seed: int, tries: int = 4000) -> dict:
    names = list(fractions)
    fraction_sum = sum(fractions.values())
    target = {split_index: value / fraction_sum for split_index, value in fractions.items()}
    weight = defaultdict(int)
    for item in items:
        weight[item.group] += len(item.persons)
    groups = sorted(weight)
    if len(groups) < len(names):
        raise SystemExit(f"STOP: {len(groups)} groups cannot fill {len(names)} splits")
    total = sum(weight.values()) or 1
    random_generator = random.Random(seed)
    best, best_error = None, float("inf")
    for _ in range(tries):
        order = groups[:]
        random_generator.shuffle(order)
        assignment, filled = {}, {split_index: 0 for split_index in names}
        split_index = 0
        for group in order:
            while split_index < len(names) - 1 and filled[names[split_index]] / total >= target[names[split_index]]:
                split_index += 1
            assignment[group] = names[split_index]
            filled[names[split_index]] += weight[group]
        counts = {split: sum(1 for group in assignment if assignment[group] == split) for split in names}
        if any(counts[split] == 0 or filled[split] == 0 for split in names):
            continue
        error = sum((filled[split] / total - target[split]) ** 2 for split in names)
        if error < best_error:
            best, best_error = dict(assignment), error
    if best is None:
        raise SystemExit("STOP: no assignment gave every split a group with people")
    for item in items:
        item.split = best[item.group]
    persons = {split: sum(weight[group] for group in best if best[group] == split) for split in names}
    return {"seed": seed, "tries": tries, "target": target,
            "achieved": {split: persons[split] / total for split in names},
            "persons": persons, "groups": {split: sorted(group for group in best if best[group] == split) for split in names}}


def carve(items: list[Item], source: str, new: str, fraction: float, seed: int) -> dict:
    pool = [item for item in items if item.split == source]
    result = group_split(pool, {source: 1 - fraction, new: fraction}, seed)
    return result
