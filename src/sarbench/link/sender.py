from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import socket
import statistics
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sarbench.link.protocol import BOX_BYTES, FLAG_WARMUP, FRAME_HEADER, LENGTH_PREFIX, REPLY_HEADER, read_exact


def read_reply(sock):
    frame_id, status, queue_us, proc_us, n_boxes = REPLY_HEADER.unpack(read_exact(sock, REPLY_HEADER.size))
    if n_boxes:
        read_exact(sock, n_boxes * BOX_BYTES)
    return frame_id, status, queue_us, proc_us, n_boxes


def load_payload(folder: Path, payload: str, manifest: Path | None, limit: int | None):
    files = sorted(path for path in folder.iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"STOP: no JPEG in {folder}")
    data = [path.read_bytes() for path in files]
    if manifest:
        expected = {}
        with open(manifest, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["payload"] == payload:
                    expected[row["file"]] = row["sha256"]
        mismatched = [path.name for path, content in zip(files, data) if expected.get(path.name) != hashlib.sha256(content).hexdigest()]
        if mismatched or (not limit and len(files) != len(expected)):
            raise SystemExit(f"STOP: {len(mismatched)} files differ from the manifest; {len(files)} vs {len(expected)}")
    digest = hashlib.sha256()
    for path, content in zip(files, data):
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(content).digest())
    return files, data, digest.hexdigest()


def percentile_nearest_rank(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def run_closed(sock, files, data, sequence):
    rows = []
    for frame_id, (file_index, is_warmup) in enumerate(sequence):
        payload = data[file_index]
        t_send = time.perf_counter()
        sock.sendall(FRAME_HEADER.pack(frame_id, FLAG_WARMUP if is_warmup else 0, len(payload)) + payload)
        reply_frame_id, status, queue_us, proc_us, n_boxes = read_reply(sock)
        t_reply = time.perf_counter()
        if reply_frame_id != frame_id:
            raise RuntimeError(f"reply for {reply_frame_id} while waiting for {frame_id}")
        rows.append((frame_id, files[file_index].name, is_warmup, len(payload), t_send, t_reply, status, queue_us, proc_us, n_boxes))
    sock.shutdown(socket.SHUT_WR)
    return rows, 0


def run_open(sock, files, data, sequence, rate):
    sent, replies, failure = {}, {}, []

    def reader():
        try:
            for _ in range(len(sequence)):
                frame_id, status, queue_us, proc_us, n_boxes = read_reply(sock)
                replies[frame_id] = (time.perf_counter(), status, queue_us, proc_us, n_boxes)
        except Exception as exc:
            failure.append(f"{type(exc).__name__}: {exc}")

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()
    period, time_start, late = 1.0 / rate, time.perf_counter(), 0
    for frame_id, (file_index, is_warmup) in enumerate(sequence):
        due_at = time_start + frame_id * period
        now = time.perf_counter()
        if now < due_at:
            time.sleep(due_at - now)
        elif now - due_at > period:
            late += 1
        payload = data[file_index]
        sent[frame_id] = (files[file_index].name, is_warmup, len(payload), time.perf_counter())
        sock.sendall(FRAME_HEADER.pack(frame_id, FLAG_WARMUP if is_warmup else 0, len(payload)) + payload)
    sock.shutdown(socket.SHUT_WR)
    reader_thread.join()
    if failure:
        raise RuntimeError("reading replies failed: " + failure[0])
    rows = [(frame_id, file_name, warmup_flag, size, sent_at, *replies[frame_id]) for frame_id, (file_name, warmup_flag, size, sent_at) in sent.items()]
    return rows, late


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.250.2")
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--payload", required=True, help="payload name as in the manifest")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--meta", nargs="*", default=[])
    parser.add_argument("--mode", choices=["closed", "open"], default="closed")
    parser.add_argument("--rate", type=float, help="frames/s (open loop)")
    parser.add_argument("--duration", type=float, help="seconds of measured frames (open loop)")
    parser.add_argument("--frames", type=int, help="measured frames (closed loop; default: all files once)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--deadline-s", type=float, nargs="*", default=[], help="deadlines to report (s)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", type=Path, default=Path("results/link/sender"))
    args = parser.parse_args()
    if args.mode == "open" and not (args.rate and args.duration):
        parser.error("open loop needs --rate and --duration")
    if "." in args.run_id:
        parser.error("run ids must not contain dots")
    files, data, payload_sha256 = load_payload(args.images, args.payload, args.manifest, args.limit)
    n_measured_frames = round(args.rate * args.duration) if args.mode == "open" else (args.frames or len(files))
    sequence = [(index % len(files), True) for index in range(args.warmup)] + [(index % len(files), False) for index in range(n_measured_frames)]
    meta = dict(pair.split("=", 1) for pair in args.meta)
    hello = {"run_id": args.run_id, "payload": args.payload, "mode": args.mode, "rate": args.rate,
             "n_frames": len(sequence), "n_warmup": args.warmup, "images_sha256": payload_sha256, **meta}
    start = time.time()
    with socket.create_connection((args.host, args.port), timeout=30) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        hello_bytes = json.dumps(hello).encode()
        sock.sendall(LENGTH_PREFIX.pack(len(hello_bytes)) + hello_bytes)
        wait_start = time.time()
        if LENGTH_PREFIX.unpack(read_exact(sock, LENGTH_PREFIX.size))[0] != 0:
            raise SystemExit("STOP: receiver did not answer ready")
        ready_wait = round(time.time() - wait_start, 1)
        rows, late = (run_closed(sock, files, data, sequence) if args.mode == "closed"
                      else run_open(sock, files, data, sequence, args.rate))
    duration_s = time.time() - start
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"{args.run_id}_sender"
    dup_index = 1
    while Path(f"{stem}.csv").exists():
        stem = args.out_dir / f"{args.run_id}_sender_dup{dup_index}"
        dup_index += 1
    time_base = min(row[4] for row in rows)
    frame_rows = []
    for frame_id, name, warm, size, sent_at, replied_at, status, queue_us, proc_us, n_boxes in sorted(rows):
        response = (replied_at - sent_at) * 1e3
        frame_rows.append({"frame_id": frame_id, "image": name, "warmup": int(warm), "bytes": size,
                    "t_send": round(sent_at - time_base, 6), "t_reply": round(replied_at - time_base, 6),
                    "response_ms": round(response, 3), "queue_ms": round(queue_us / 1e3, 3), "proc_ms": round(proc_us / 1e3, 3),
                    "network_ms": round(response - (queue_us + proc_us) / 1e3, 3), "n_boxes": n_boxes, "status": status})
    with open(f"{stem}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)
    measured = [row for row in frame_rows if not row["warmup"] and row["status"] == 0]
    response = [row["response_ms"] for row in measured]
    network = [row["network_ms"] for row in measured]
    summary = {"run_id": args.run_id, "file": stem.name, "hello": hello, "mode": args.mode, "rate": args.rate,
            "window": {"t_start_epoch": start, "t_end_epoch": start + duration_s},
            "n_frames": len(frame_rows), "n_measured": len(measured), "n_errors": sum(row["status"] != 0 for row in frame_rows),
            "late_sends": late, "ready_wait_s": ready_wait,
            "response_ms": {"median": statistics.median(response) if response else None, "p95": percentile_nearest_rank(response, .95),
                            "p99": percentile_nearest_rank(response, .99)},
            "network_ms": {"median": statistics.median(network) if network else None, "p95": percentile_nearest_rank(network, .95)},
            "goodput_app_mbps": (sum(row["bytes"] for row in measured) * 8 / 1e6 / (sum(network) / 1e3)) if network and sum(network) > 0 else None,
            "within_deadline": {str(deadline_s): (sum(response_ms <= deadline_s * 1e3 for response_ms in response) / len(response) if response else None)
                                for deadline_s in args.deadline_s},
            "python": sys.version.split()[0], "platform": platform.platform(), "host": socket.gethostname()}
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in ("run_id", "n_measured", "n_errors", "response_ms", "network_ms")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
