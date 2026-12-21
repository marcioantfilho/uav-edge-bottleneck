from __future__ import annotations

import math
from typing import Sequence

from .boxes import Box, area, clip, intersection


def axis_starts(length: int, tile: int, overlap: int) -> list[int]:
    if tile <= 0 or overlap < 0 or overlap >= tile:
        raise ValueError(f"invalid tile={tile} overlap={overlap}")
    if length <= tile:
        return [0]
    stride = tile - overlap
    n_steps = math.ceil((length - tile) / stride) + 1
    starts = [step * stride for step in range(n_steps - 1)] + [length - tile]
    return sorted(set(starts))


def tile_grid(width: int, height: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    x_starts = axis_starts(width, tile, overlap)
    y_starts = axis_starts(height, tile, overlap)
    return [(left, top, min(left + tile, width), min(top + tile, height)) for top in y_starts for left in x_starts]


def n_tiles(width: int, height: int, tile: int, overlap: int) -> int:
    return len(axis_starts(width, tile, overlap)) * len(axis_starts(height, tile, overlap))


def boxes_in_tile(tile_xyxy: Sequence[int], boxes: Sequence[Box], min_visible: float = 0.5):
    tile_left, tile_top, tile_right, tile_bottom = tile_xyxy
    tile_width, tile_height = tile_right - tile_left, tile_bottom - tile_top
    kept, dropped = [], []
    for box in boxes:
        box_area = area(box)
        if box_area <= 0:
            continue
        overlap_area = intersection(box, tile_xyxy)
        if overlap_area <= 0:
            continue
        shifted = clip((box[0] - tile_left, box[1] - tile_top, box[2] - tile_left, box[3] - tile_top), tile_width, tile_height)
        (kept if overlap_area / box_area >= min_visible else dropped).append(shifted)
    return kept, dropped


def shift_to_frame(tile_xyxy: Sequence[int], boxes: Sequence[Box]) -> list[tuple[float, float, float, float]]:
    offset_x, offset_y = tile_xyxy[0], tile_xyxy[1]
    return [(box[0] + offset_x, box[1] + offset_y, box[2] + offset_x, box[3] + offset_y) for box in boxes]
