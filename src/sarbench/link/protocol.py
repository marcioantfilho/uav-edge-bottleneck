from __future__ import annotations

import socket
import struct

FRAME_HEADER = struct.Struct("!III")
REPLY_HEADER = struct.Struct("!IIIII")
LENGTH_PREFIX = struct.Struct("!I")
BOX_BYTES = 5 * 4
FLAG_WARMUP = 1
MAX_FRAME = 64 * 1024 * 1024


def read_exact(sock: socket.socket, n_bytes: int, allow_eof: bool = False):
    buffer = bytearray(n_bytes)
    view = memoryview(buffer)
    received = 0
    while received < n_bytes:
        chunk = sock.recv_into(view[received:], n_bytes - received)
        if chunk == 0:
            if received == 0 and allow_eof:
                return None
            raise ConnectionError(f"peer closed after {received} of {n_bytes} bytes")
        received += chunk
    return bytes(buffer)
