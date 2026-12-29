from __future__ import annotations

import argparse
import csv
import json
import queue
import socket
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..edge import board
from ..edge.bench import GpuClockWatch, percentile_nearest_rank
from .protocol import FLAG_WARMUP, FRAME_HEADER, LENGTH_PREFIX, MAX_FRAME, REPLY_HEADER, read_exact


@dataclass
class Frame:
    frame_id: int
    flags: int
    data: bytes
    t_first: float
    t_arrive: float


class Receiver:
    def __init__(self, pipeline, provenance: dict, out_dir: Path, cool_to: float, cool_timeout: float, thermal: bool):
        self.pipeline, self.provenance, self.out_dir = pipeline, provenance, out_dir
        self.cool_to, self.cool_timeout, self.thermal = cool_to, cool_timeout, thermal

    def serve(self, conn: socket.socket, peer) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        header_size = LENGTH_PREFIX.unpack(read_exact(conn, LENGTH_PREFIX.size))[0]
        if header_size > 65536:
            raise ValueError("run header too large")
        hello = json.loads(read_exact(conn, header_size).decode())
        run_id = str(hello.get("run_id", "run"))
        cooling = board.cool_down(self.cool_to, self.cool_timeout) if self.thermal else {"cooled_ok": None}
        reference_hz = board.gpu_freq().get("cur_hz") if self.thermal else None
        conn.sendall(LENGTH_PREFIX.pack(0))
        frames: queue.Queue = queue.Queue()
        rows, errors = [], []
        time_start, start = time.perf_counter(), time.time()
        reader_thread = threading.Thread(target=self._read, args=(conn, frames, errors), daemon=True)
        reader_thread.start()
        with GpuClockWatch() as watch:
            self._work(conn, frames, rows, time_start, errors)
        reader_thread.join()
        duration_s = time.perf_counter() - time_start
        reasons = []
        if self.thermal and not cooling["cooled_ok"]:
            reasons.append(f"did not cool to {self.cool_to} C")
        slow_samples = [sample for sample in watch.samples if reference_hz and sample[1] is not None and sample[1] < 0.97 * reference_hz]
        if slow_samples:
            reasons.append(f"{len(slow_samples)} samples with GPU clock < 97% of {reference_hz}")
        self._write(run_id, hello, peer, rows, errors, start, duration_s, cooling, reasons)

    def _read(self, conn, frames, errors):
        try:
            while True:
                t_first = None
                header = read_exact(conn, FRAME_HEADER.size, allow_eof=True)
                if header is None:
                    break
                t_first = time.perf_counter()
                frame_id, flags, size = FRAME_HEADER.unpack(header)
                if size > MAX_FRAME:
                    raise ValueError(f"frame {frame_id}: size {size}")
                data = read_exact(conn, size)
                frames.put(Frame(frame_id, flags, data, t_first, time.perf_counter()))
        except Exception as exc:
            errors.append(f"reader: {type(exc).__name__}: {exc}")
        finally:
            frames.put(None)

    def _work(self, conn, frames, rows, time_start, errors):
        while (frame := frames.get()) is not None:
            time_begin = time.perf_counter()
            try:
                boxes, scores, timings = self.pipeline.process(frame.data)
                status = 0
            except ValueError:
                boxes, scores, timings, status = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), {}, 1
            time_end = time.perf_counter()
            queue_us, proc_us = round((time_begin - frame.t_arrive) * 1e6), round((time_end - time_begin) * 1e6)
            payload = np.concatenate([boxes, scores[:, None]], 1).astype(">f4").tobytes() if len(boxes) else b""
            try:
                conn.sendall(REPLY_HEADER.pack(frame.frame_id, status, queue_us, proc_us, len(boxes)) + payload)
            except OSError as exc:
                errors.append(f"reply {frame.frame_id}: {exc}")
            rows.append({"frame_id": frame.frame_id, "warmup": int(frame.flags & FLAG_WARMUP), "bytes": len(frame.data),
                         "t_first": round(frame.t_first - time_start, 6), "t_arrive": round(frame.t_arrive - time_start, 6),
                         "t_start": round(time_begin - time_start, 6), "t_end": round(time_end - time_start, 6),
                         "recv_ms": round((frame.t_arrive - frame.t_first) * 1e3, 3),
                         "queue_ms": round((time_begin - frame.t_arrive) * 1e3, 3), "proc_ms": round((time_end - time_begin) * 1e3, 3),
                         **{stage: round(ms, 3) for stage, ms in timings.items() if isinstance(ms, float)},
                         "n_tiles": timings.get("n_tiles"), "n_boxes": len(boxes), "status": status})

    def _write(self, run_id, hello, peer, rows, errors, start, duration_s, cooling, reasons):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem, dup_index = self.out_dir / f"{run_id}_edge", 1
        while Path(f"{stem}.json").exists():
            stem, dup_index = self.out_dir / f"{run_id}_edge_dup{dup_index}", dup_index + 1
        if rows:
            keys = sorted({column for row in rows for column in row}, key=lambda column: (column != "frame_id", column))
            with open(f"{stem}.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
        measured = [row for row in rows if not row["warmup"] and row["status"] == 0]
        proc = [row["proc_ms"] for row in measured]
        queue = [row["queue_ms"] for row in measured]
        summary = {"run_id": run_id, "file": stem.name, "hello": hello, "peer": f"{peer[0]}:{peer[1]}",
                "window": {"t_start_epoch": start, "t_end_epoch": start + duration_s},
                "n_frames": len(rows), "n_measured": len(measured), "n_decode_errors": sum(row["status"] == 1 for row in rows),
                "errors": errors, "valid": (not reasons) and not errors, "reasons": reasons, "cool": cooling,
                "proc_ms_median": statistics.median(proc) if proc else None, "proc_ms_p95": percentile_nearest_rank(proc, .95),
                "queue_ms_median": statistics.median(queue) if queue else None, "queue_ms_p95": percentile_nearest_rank(queue, .95),
                **self.provenance}
        Path(f"{stem}.json").write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps({key: summary[key] for key in ("run_id", "valid", "n_measured", "proc_ms_median",
                                                "queue_ms_median", "errors", "reasons")}), flush=True)


def main() -> int:
    import yaml

    from ..edge.trt_runner import TrtRunner
    from ..infer.pipeline import ModelSpec, Pipeline, Strategy
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--strategy", default="tile:640:128")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.001,
                    help="score floor of the boxes sent back (the operating point is applied in analysis)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--warmup-images", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--out-dir", type=Path, default=Path("results/link/edge"))
    parser.add_argument("--cool-to", type=float, default=50.0)
    parser.add_argument("--cool-timeout", type=float, default=1200.0)
    parser.add_argument("--no-thermal", action="store_true", help="functional tests off the board only")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    models_config = yaml.safe_load(args.models.read_text())
    spec = ModelSpec.from_config(args.model, models_config["models"][args.model])
    runner = TrtRunner(str(args.engine))
    spec.max_batch, spec.input_size = runner.max_batch, runner.input_size
    post_config = models_config["postprocess"]
    pipeline = Pipeline(spec, runner, Strategy.parse(args.strategy), min_score=args.conf, nms_iou=post_config["nms_iou"],
                    merge_iou=post_config["merge_iou"], merge_metric=post_config["merge_metric"], max_det_tile=post_config["max_det_tile"],
                    max_det=post_config["max_det"], batch=args.batch)
    warmup_files = sorted(path for path in args.warmup_images.iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
    if not warmup_files:
        raise SystemExit(f"STOP: no JPEG in {args.warmup_images}")
    warmup_start = time.perf_counter()
    for index in range(args.warmup):
        pipeline.process(warmup_files[index % len(warmup_files)].read_bytes())
    provenance = {"model": args.model, "engine": str(args.engine), "strategy": args.strategy, "batch": args.batch,
            "conf": args.conf, "startup_warmup": args.warmup, "startup_warmup_s": round(time.perf_counter() - warmup_start, 2),
            "env": board.environment() if not args.no_thermal else {}}
    receiver = Receiver(pipeline, provenance, args.out_dir, args.cool_to, args.cool_timeout, not args.no_thermal)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)
        print(f"READY {args.host}:{args.port} model={args.model} engine={args.engine} strategy={args.strategy}",
              flush=True)
        while True:
            conn, peer = server.accept()
            with conn:
                try:
                    receiver.serve(conn, peer)
                except Exception as exc:
                    print(f"RUN FAILED from {peer}: {type(exc).__name__}: {exc}", flush=True)
            if args.once:
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
