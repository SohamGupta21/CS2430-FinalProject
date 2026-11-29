"""Length-prefixed TCP frames between agents.

Frame: [u64 header_len][u64 payload_len][header JSON][payload bytes].
Receiver replies 1 ack byte after the full payload lands, so the sender's
t_xfer = first byte out -> ack in. Same-clock measurement (no cross-machine
clock skew); overestimates one-way time by ~RTT/2.
"""

import json
import socket
import struct
import time

_LENS = struct.Struct("!QQ")
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 2 << 30  # 2 GiB; full KV at 2k tokens is ~0.25 GB (fp16) / ~0.5 GB (fp32)


def listen(port: int, host: str = "127.0.0.1") -> socket.socket:
    """No auth/encryption: bind non-loopback only inside a locked-down security group."""
    return socket.create_server((host, port))  # SO_REUSEADDR (create_server's default): a stale listener fails loudly


def keepalive(sock: socket.socket) -> socket.socket:
    """TCP keepalive (idle 60 s, then a probe every 15 s, 8 lost probes = dead): a peer that vanishes without a reset
    (a machine that died) ends a blocked recv with an error in ~3 min instead of hanging a long unattended run."""
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPALIVE", 60), ("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 8)):  # Linux, macOS
        if hasattr(socket, name):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
    return sock


def connect(host: str, port: int, timeout_s: float = 600.0) -> socket.socket:  # the receiver may still be loading 8B
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            sock = socket.create_connection((host, port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return keepalive(sock)
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def send(sock: socket.socket, header: dict, payload: bytes) -> float:
    """Send one frame, block until acked. Returns t_xfer seconds."""
    h = json.dumps(header).encode()
    t0 = time.perf_counter()
    sock.sendall(_LENS.pack(len(h), len(payload)) + h)
    sock.sendall(payload)
    if sock.recv(1) != b"\x01":
        raise ConnectionError("no ack")
    return time.perf_counter() - t0


def recv(sock: socket.socket) -> tuple[dict, bytes]:
    """Receive one frame and ack it. Raises ConnectionError on clean close."""
    h_len, p_len = _LENS.unpack(_recv_exact(sock, _LENS.size))
    if h_len > MAX_HEADER or p_len > MAX_PAYLOAD:
        raise ConnectionError(f"frame too large: header {h_len}, payload {p_len}")
    header = json.loads(_recv_exact(sock, h_len))
    payload = _recv_exact(sock, p_len)
    sock.sendall(b"\x01")
    return header, payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    # grow as bytes arrive: a lying length prefix can't force a big allocation up front
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(min(n - got, 1 << 20))
        if not chunk:
            raise ConnectionError(f"closed after {got}/{n} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)
