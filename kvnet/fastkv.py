"""Low-copy KV hand-off: pinned host buffers, send from memory, receive into memory, optional multi-stream TCP.

The agents' path (codec.encode -> transport.send/recv -> codec.decode) moves a cache through host memory about five
times: GPU -> pageable host (.cpu()), tensor -> bytes (tobytes), received chunks -> one bytes object (join),
bytes -> bytearray (decode), host -> GPU. At 16k tokens on a T4 that is ~4.7 s against ~0.6 s of PCIe copies.
This path copies twice, both over PCIe: each layer GPU -> one reusable pinned host buffer, sent straight from that
buffer, received straight into the peer's buffer (recv_into), one copy -> GPU. With stripes > 1 the payload is split
over that many extra TCP connections, to go past one stream's rate (~3.3 Gbps on the testbed).

Frames reuse transport's [u64 header_len][u64 payload_len][header JSON] prefix on the control socket, so one reader
(recv_frame) serves both paths. kv_fast header: {"fmt": "kv_fast", "shape", "dtype", "nbytes", "stripes"}. With
stripes == 1 the payload follows on the control socket; otherwise payload_len is 0 and slice i goes over data socket
i. Every socket that carried payload acks with one byte, so t_xfer = first byte out -> last ack in, as in transport.

  sender  : pool = HostPool(); data = connect_stripes(host, port, k)      # right after the control connection
            header, buf, t_pack = pack(cache, pool); t_xfer = send(ctrl, data, header, buf)
  receiver: stripes = Stripes(srv)                                        # accepts the k data sockets lazily
            header, payload = recv_frame(ctrl, pool, stripes); cache, t_unpack = unpack(header, payload, device)
Like transport: no auth or encryption; bind non-loopback only inside a locked-down security group.
"""

import json
import math
import struct
import threading
import time

import torch
from transformers import DynamicCache

from kvnet import codec, transport

HELLO = struct.Struct("!4sII")  # magic, stripe count, stripe index: first bytes on each data connection
MAGIC = b"KVst"
MAX_FAST = 4 << 30  # 4 GiB: no single bytes object, so the transport's 2 GiB frame cap does not apply
MAX_STRIPES = 64


class HostPool:
    """One reusable host buffer, pinned when CUDA is available, grown as needed. Pinning GBs costs far more than
    copying them, so a long-lived agent keeps the buffer; benchmarks discard the first rep, which pays for it."""

    def __init__(self):
        self.buf = None

    def get(self, nbytes):
        if self.buf is None or self.buf.numel() < nbytes:
            self.buf = None  # free the smaller buffer before pinning the larger one
            self.buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        return self.buf[:nbytes]


def sync(device):
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def pack(cache, pool):
    """Each layer's K and V -> one host buffer (L, 2, B, H, T, D). Returns (header, uint8 host tensor, seconds)."""
    t0 = time.perf_counter()
    layers = cache.to_legacy_cache() if isinstance(cache, DynamicCache) else cache
    k0 = layers[0][0]
    shape = [len(layers), 2, *k0.shape]
    nbytes = math.prod(shape) * k0.element_size()
    buf = pool.get(nbytes)
    host = buf.view(k0.dtype).view(shape)
    for i, (k, v) in enumerate(layers):
        host[i, 0].copy_(k, non_blocking=True)
        host[i, 1].copy_(v, non_blocking=True)
    sync(k0.device)
    header = {"fmt": "kv_fast", "shape": shape, "dtype": str(k0.dtype).removeprefix("torch."), "nbytes": nbytes}
    return header, buf, time.perf_counter() - t0


def unpack(header, payload, device):
    """payload: uint8 host tensor from recv_frame. One copy to `device`, then a cache of views into it."""
    t0 = time.perf_counter()
    dtype, shape = _check(header, payload.numel())
    kv = payload.view(dtype).view(shape).to(device, non_blocking=True)
    cache = DynamicCache.from_legacy_cache(tuple((kv[i, 0], kv[i, 1]) for i in range(shape[0])))
    sync(device)
    return cache, time.perf_counter() - t0


def _check(header, nbytes):
    dtype = codec.DTYPES[header["dtype"]]  # KeyError on anything else
    shape = header["shape"]
    if not (len(shape) == 6 and all(type(d) is int and d > 0 for d in shape)) or math.prod(shape) * dtype.itemsize != nbytes:
        raise ValueError(f"bad kv_fast header: shape {shape}, dtype {header['dtype']}, {nbytes} bytes")
    return dtype, shape


def _slices(n, k):
    step = -(-n // k)
    return [(i * step, min(n, (i + 1) * step)) for i in range(k)]


def connect_stripes(host, port, k):
    """k data connections for striped payloads (none for k == 1). Open them right after the control connection,
    before sending anything: the receiver accepts them, in order, on the first striped frame."""
    socks = []
    for i in range(k if k > 1 else 0):
        s = transport.connect(host, port)
        s.sendall(HELLO.pack(MAGIC, k, i))
        socks.append(s)
    return socks


class Stripes:
    """Receiver side: accepts the sender's k data connections on first use (they wait in the listen backlog).
    Assumes one sender at a time, as in the benchmark."""

    def __init__(self, srv):
        self.srv, self.socks = srv, {}

    def get(self, k):
        if k not in self.socks:
            got = {}
            while len(got) < k:
                conn, _ = self.srv.accept()
                magic, kk, i = HELLO.unpack(transport._recv_exact(conn, HELLO.size))
                if magic != MAGIC or kk != k or not 0 <= i < k or i in got:
                    conn.close()
                    raise ConnectionError(f"bad stripe hello: {magic!r} k={kk} i={i}")
                got[i] = conn
            self.socks[k] = [got[i] for i in range(k)]
        return self.socks[k]

    def close(self):
        for socks in self.socks.values():
            for s in socks:
                s.close()
        self.socks = {}


def send(ctrl, data, header, payload):
    """Send one kv_fast frame (payload: uint8 host tensor from pack) over ctrl, or striped over `data` sockets.
    Blocks until every socket that carried payload has acked. Returns t_xfer seconds."""
    k = max(1, len(data))
    view = memoryview(payload.numpy())
    h = json.dumps({**header, "stripes": k}).encode()
    t0 = time.perf_counter()
    if k == 1:
        ctrl.sendall(transport._LENS.pack(len(h), len(view)) + h)
        ctrl.sendall(view)
        _ack(ctrl)
    else:
        ctrl.sendall(transport._LENS.pack(len(h), 0) + h)
        _parallel([lambda s=s, a=a, b=b: (s.sendall(view[a:b]), _ack(s)) for s, (a, b) in zip(data, _slices(len(view), k))])
    return time.perf_counter() - t0


def recv_frame(ctrl, pool, stripes=None):
    """Read one frame from the control socket. A kv_fast payload lands in pool's buffer (returned as a uint8 tensor,
    valid until the next frame); any other frame is read and acked exactly as transport.recv does.
    Raises ConnectionError on clean close."""
    h_len, p_len = transport._LENS.unpack(transport._recv_exact(ctrl, transport._LENS.size))
    if h_len > transport.MAX_HEADER or p_len > MAX_FAST:
        raise ConnectionError(f"frame too large: header {h_len}, payload {p_len}")
    header = json.loads(transport._recv_exact(ctrl, h_len))
    if header.get("fmt") != "kv_fast":
        if p_len > transport.MAX_PAYLOAD:
            raise ConnectionError(f"frame too large: payload {p_len}")
        payload = transport._recv_exact(ctrl, p_len)
        ctrl.sendall(b"\x01")
        return header, payload
    n, k = header.get("nbytes"), header.get("stripes")
    if type(n) is not int or not 0 < n <= MAX_FAST or type(k) is not int or not 1 <= k <= MAX_STRIPES or p_len != (n if k == 1 else 0):
        raise ValueError(f"bad kv_fast frame: nbytes {n}, stripes {k}, payload_len {p_len}")
    _check(header, n)
    buf = pool.get(n)
    view = memoryview(buf.numpy())
    if k == 1:
        _recv_into(ctrl, view)
        ctrl.sendall(b"\x01")
    else:
        if stripes is None:
            raise ValueError("striped kv_fast frame but no Stripes to receive it")
        socks = stripes.get(k)
        _parallel([lambda s=s, a=a, b=b: (_recv_into(s, view[a:b]), s.sendall(b"\x01")) for s, (a, b) in zip(socks, _slices(n, k))])
    return header, buf


def _ack(sock):
    if sock.recv(1) != b"\x01":
        raise ConnectionError("no ack")


def _recv_into(sock, view):
    got = 0
    while got < len(view):
        r = sock.recv_into(view[got:], min(len(view) - got, 4 << 20))
        if not r:
            raise ConnectionError(f"closed after {got}/{len(view)} bytes")
        got += r


def _parallel(fns):
    """Run fns in threads (socket I/O releases the GIL); re-raise the first error after all finish."""
    errs = []

    def run(fn):
        try:
            fn()
        except BaseException as e:  # noqa: BLE001  (re-raised below)
            errs.append(e)

    threads = [threading.Thread(target=run, args=(fn,)) for fn in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
