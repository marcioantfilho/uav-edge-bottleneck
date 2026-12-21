from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .common import Item, sha256_file


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, node: int) -> int:
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, node_a: int, node_b: int) -> None:
        root_a, root_b = self.find(node_a), self.find(node_b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def dhash(path: Path, size: int = 8) -> int:
    from PIL import Image
    with Image.open(path) as image:
        grey = image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
        pixels = list(grey.getdata())
    bits = 0
    for row_index in range(size):
        row = pixels[row_index * (size + 1):(row_index + 1) * (size + 1)]
        for column in range(size):
            bits = (bits << 1) | (row[column] > row[column + 1])
    return bits


def hamming(hash_a: int, hash_b: int) -> int:
    return (hash_a ^ hash_b).bit_count()


def drop_exact(items: list[Item], report: dict) -> list[Item]:
    seen: dict[str, Item] = {}
    kept, pairs = [], []
    for item in sorted(items, key=lambda item: item.relative_path):
        digest = sha256_file(item.file)
        item.meta["sha256"] = digest
        if digest in seen:
            pairs.append([seen[digest].relative_path, item.relative_path])
            continue
        seen[digest] = item
        kept.append(item)
    report["exact_duplicates"] = pairs
    return kept


def assign_groups(items: list[Item], report: dict, near: bool = True, max_hamming: int = 6,
                  window: int = 30) -> None:
    n_items = len(items)
    union_find = UnionFind(n_items)
    by_given = defaultdict(list)
    for index, item in enumerate(items):
        if item.group:
            by_given[item.group].append(index)
    for indices in by_given.values():
        for other in indices[1:]:
            union_find.union(indices[0], other)
    near_pairs = []
    if near:
        order = sorted(range(n_items), key=lambda index: items[index].relative_path)
        hashes = {}
        for index in order:
            hashes[index] = dhash(items[index].file)
            items[index].meta["dhash"] = f"{hashes[index]:016x}"
        for position, index in enumerate(order):
            for other in order[position + 1:position + 1 + window]:
                if hamming(hashes[index], hashes[other]) <= max_hamming:
                    union_find.union(index, other)
                    near_pairs.append([items[index].relative_path, items[other].relative_path])
        same = defaultdict(list)
        for index, image_hash in hashes.items():
            same[image_hash].append(index)
        for indices in same.values():
            for other in indices[1:]:
                if union_find.find(indices[0]) != union_find.find(other):
                    near_pairs.append([items[indices[0]].relative_path, items[other].relative_path])
                union_find.union(indices[0], other)
    components = defaultdict(list)
    for index in range(n_items):
        components[union_find.find(index)].append(index)
    merged = []
    for members in components.values():
        given = sorted({items[index].group for index in members if items[index].group})
        name = "+".join(given) if given else "img_" + Path(items[min(members, key=lambda member: items[member].relative_path)].relative_path).stem
        if len(given) > 1:
            merged.append(given)
        for index in members:
            items[index].meta["given_group"] = items[index].group
            items[index].group = name
    report["near_duplicate_pairs"] = near_pairs
    report["merged_given_groups"] = merged
    report["n_groups"] = len(components)
