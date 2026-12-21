from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..tiling import tile_grid
from .postprocess import decode, merge_tiles

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


@dataclass
class ModelSpec:
    name: str
    layout: str
    input_size: int
    normalize: str = "unit"
    orig_size_input: str | None = None
    person_class: int = 0
    nc_logits: bool = True
    max_batch: int = 1
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, name: str, entry: dict) -> "ModelSpec":
        known = {key: entry[key] for key in ("layout", "input_size", "normalize", "orig_size_input", "person_class",
                                   "nc_logits", "max_batch") if key in entry}
        return cls(name=name, extra={key: value for key, value in entry.items() if key not in known}, **known)


@dataclass
class Strategy:
    kind: str
    tile: int = 640
    overlap: int = 128
    size: int = 640

    @classmethod
    def parse(cls, text: str) -> "Strategy":
        parts = text.split(":")
        if parts[0] == "tile":
            return cls("tile", tile=int(parts[1]), overlap=int(parts[2]))
        if parts[0] == "resize":
            return cls("resize", size=int(parts[1]))
        raise ValueError(f"strategy must be tile:T:O or resize:N, got {text}")

    def __str__(self) -> str:
        return f"tile:{self.tile}:{self.overlap}" if self.kind == "tile" else f"resize:{self.size}"


def decode_jpeg_cpu(data: bytes) -> np.ndarray:
    import cv2
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("JPEG could not be decoded")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_jpeg_gpu(data: bytes) -> np.ndarray:
    import torch
    from torchvision.io import decode_jpeg
    tensor = decode_jpeg(torch.frombuffer(bytearray(data), dtype=torch.uint8), device="cuda")
    return tensor.permute(1, 2, 0).contiguous().cpu().numpy()


class Pipeline:
    def __init__(self, spec: ModelSpec, runner, strategy: Strategy, min_score: float = 0.001,
                 nms_iou: float = 0.6, merge_iou: float = 0.5, merge_metric: str = "iou",
                 max_det_tile: int = 300, max_det: int = 1000, batch: int = 1, decoder: str = "cpu"):
        if strategy.kind == "tile" and strategy.tile > spec.input_size:
            raise ValueError(f"tile {strategy.tile} larger than the network input {spec.input_size}")
        if batch > spec.max_batch:
            raise ValueError(f"batch {batch} > max_batch {spec.max_batch} of {spec.name}")
        self.spec, self.runner, self.strategy = spec, runner, strategy
        self.min_score, self.nms_iou, self.merge_iou, self.merge_metric = min_score, nms_iou, merge_iou, merge_metric
        self.max_det_tile, self.max_det, self.batch = max_det_tile, max_det, batch
        self.decode_fn = decode_jpeg_gpu if decoder == "gpu" else decode_jpeg_cpu
        input_dtypes = getattr(runner, "dtypes", {})
        self.uint8_input = input_dtypes.get(getattr(runner, "image_input", None)) == np.uint8

    def _normalise(self, batch_u8: np.ndarray) -> np.ndarray:
        tensor = batch_u8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        if self.spec.normalize == "imagenet":
            tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(tensor)

    def _crops(self, image: np.ndarray):
        input_size = self.spec.input_size
        height, width = image.shape[:2]
        if self.strategy.kind == "tile":
            for left, top, right, bottom in tile_grid(width, height, self.strategy.tile, self.strategy.overlap):
                crop = image[top:bottom, left:right]
                if crop.shape[0] != input_size or crop.shape[1] != input_size:
                    pad = np.full((input_size, input_size, 3), 114, np.uint8)
                    pad[:crop.shape[0], :crop.shape[1]] = crop
                    crop = pad
                yield crop, (left, top), 1.0
        else:
            import cv2
            scale = min(input_size / width, input_size / height)
            new_width, new_height = round(width * scale), round(height * scale)
            canvas = np.full((input_size, input_size, 3), 114, np.uint8)
            canvas[:new_height, :new_width] = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            yield canvas, (0, 0), scale

    def process(self, data: bytes | None = None, image: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
        timings = {}
        time_start = time.perf_counter()
        frame = self.decode_fn(data) if image is None else image
        time_decoded = time.perf_counter()
        timings["decode_ms"] = (time_decoded - time_start) * 1e3
        crops = list(self._crops(frame))
        offsets = [crop[1] for crop in crops]
        scale = crops[0][2]
        batches = []
        for start in range(0, len(crops), self.batch):
            stacked = np.stack([crop[0] for crop in crops[start:start + self.batch]])
            batches.append(stacked if self.uint8_input else self._normalise(stacked))
        time_preprocessed = time.perf_counter()
        timings["preprocess_ms"] = (time_preprocessed - time_decoded) * 1e3
        raw_outputs, runner_times = [], {}
        for batch_input in batches:
            feeds = {"images": batch_input}
            if self.spec.orig_size_input:
                input_size = self.spec.input_size
                feeds[self.spec.orig_size_input] = np.tile(np.array([[input_size, input_size]], np.int64), (batch_input.shape[0], 1))
            output, stage_times = self.runner.run(feeds)
            raw_outputs.append(output)
            for stage, ms in stage_times.items():
                runner_times[stage] = runner_times.get(stage, 0.0) + ms
        time_inferred = time.perf_counter()
        timings["infer_ms"] = (time_inferred - time_preprocessed) * 1e3
        timings.update(runner_times)
        per_tile = []
        input_hw = (self.spec.input_size, self.spec.input_size)
        for output in raw_outputs:
            per_tile.extend(decode(self.spec.layout, output, input_hw, self.min_score, self.nms_iou, self.max_det_tile,
                                   self.spec.person_class, self.spec.nc_logits))
        boxes, scores = merge_tiles(per_tile, offsets, self.merge_iou, self.merge_metric, self.max_det)
        if scale != 1.0:
            boxes = boxes / scale
        height, width = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        time_done = time.perf_counter()
        timings["postprocess_ms"] = (time_done - time_inferred) * 1e3
        timings["total_ms"] = (time_done - time_start) * 1e3
        timings["n_tiles"] = len(crops)
        timings["n_batches"] = len(batches)
        return boxes, scores, timings


class OnnxRunner:

    def __init__(self, onnx_path: str, providers: list[str] | None = None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, options, providers=providers or
                                         ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.inputs = {input_info.name: input_info for input_info in self.sess.get_inputs()}
        self.outputs = [output_info.name for output_info in self.sess.get_outputs()]

    def run(self, feeds: dict) -> tuple[dict, dict]:
        feeds = {self._input_name(name): array for name, array in feeds.items()}
        results = self.sess.run(self.outputs, feeds)
        return dict(zip(self.outputs, results)), {}

    def _input_name(self, requested: str) -> str:
        if requested in self.inputs:
            return requested
        if requested == "images" and len(self.inputs) >= 1:
            return next(input_name for input_name, info in self.inputs.items() if len(info.shape) == 4)
        raise KeyError(f"input {requested} not in the graph ({list(self.inputs)})")
