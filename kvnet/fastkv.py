"""Low-copy KV hand-off: pinned host buffers, send from memory, receive into memory, optional multi-stream TCP.

The agents' path (codec.encode -> transport.send/recv -> codec.decode) moves a cache through host memory about five
times: GPU -> pageable host (.cpu()), tensor -> bytes (tobytes), received chunks -> one bytes object (join),
bytes -> bytearray (decode), host -> GPU. At 16k tokens on a T4 that is ~4.7 s against ~0.6 s of PCIe copies.
This path copies twice, both over PCIe: each layer GPU -> one reusable pinned host buffer, sent straight from that
buffer, received straight into the peer's buffer (recv_into), one copy -> GPU (plus the copy transformers makes when it
builds the cache, on the GPU). With stripes > 1 the payload is split over that many extra TCP connections, to go past
one flow's rate (AWS caps a single flow at ~5 Gbps outside a placement group; the codec path tops out near 3.3 Gbps).

Frames reuse transport's [u64 header_len][u64 payload_len][header JSON] prefix on the control socket, so one reader
(recv_frame) serves both paths. kv_fast header: {"fmt": "kv_fast", "shape", "dtype", "nbytes", "stripes"}. With
stripes == 1 the payload follows on the control socket; otherwise payload_len is 0 and slice i goes over data socket
i. Every socket that carried payload acks with one byte, so t_xfer = first byte out -> last ack in, as in transport.

  sender  : pool = HostPool(); data = connect_stripes(host, port, k)      # right after the control connection
            header, buf, t_pack = pack(cache, pool); t_xfer = send(ctrl, data, header, buf)
  receiver: stripes = Stripes(srv)                                        # accepts the k data sockets lazily
            header, payload = recv_frame(ctrl, pool, stripes); cache, t_unpack = unpack(header, payload, device)

Pipelined (CUDA; the frame on the wire is the same, so either side can pipeline alone):
  sender  : header, buf, t_launch, ready = pack_pipelined(cache, pool)   # per-layer async GPU -> host copies + events
            t_xfer = send(ctrl, data, header, buf, ready)                # each 4 MB chunk waits for its layers' copies
  receiver: header, up = recv_frame(ctrl, pool, stripes, device)         # each layer -> GPU as soon as its bytes land
            cache, t_tail = unpack(header, up, device)                   # waits for the copies still in flight
So the copies hide behind the wire instead of adding to it: t_encode becomes the launch, the sender's waits (if the
copies ever fall behind the wire) land in t_xfer, and t_decode is only the tail after the last byte. The ack still
goes when every byte has landed in host memory, so t_xfer measures the same thing either way.

Quantized (doc_kv_int8, doc_kv_int4; header "quant": [bits, group]):
  sender  : header, buf, t_pack = pack_quantized(cache, pool, bits, group)  # codec.quantize on the GPU, layer by layer
  receiver: cache, t_unpack = unpack(header, payload, device)               # one copy of the codes, dequantized there
The payload is byte for byte the codec's kv_int8 / kv_int4 payload (every layer's codes, then every layer's fp16
scales), only built where the cache is: the codec path quantizes on the host, ~7 float32 copies of the cache there
(a 16k-token document's 1.9 GB cache would not fit a T4 host's 16 GB) and seconds of CPU. Not pipelined (the scales of
a layer arrive after every layer's codes); "shape"/"dtype" describe the dequantized cache.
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
CHUNK = 4 << 20  # pipelined sends and every receive go in pieces of this size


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


def quant_layout(shape, bits, group):
    """Bytes per layer of a quantized frame: (codes, fp16 scales), as codec.quantize lays them out (group None: one
    scale per head vector)."""
    n, g = math.prod(shape[1:]), group or shape[-1]
    return n * bits // 8, n // g * 2


def pack_quantized(cache, pool, bits, group=None):
    """codec.quantize on the cache's own device, one layer at a time (one layer's float32 temporaries), into the pinned
    buffer: every layer's codes, then every layer's scales, the codec's own payload layout. Returns (header, uint8 host
    tensor, seconds)."""
    t0 = time.perf_counter()
    layers = cache.to_legacy_cache() if isinstance(cache, DynamicCache) else cache
    k0 = layers[0][0]
    shape, L = [len(layers), 2, *k0.shape], len(layers)
    code_b, scale_b = quant_layout(shape, bits, group)
    buf = pool.get(L * (code_b + scale_b))
    layer = torch.empty((2, *k0.shape), dtype=k0.dtype, device=k0.device)
    for i, (k, v) in enumerate(layers):  # stream-ordered: reusing `layer` waits for the copies out of the last one
        layer[0].copy_(k)
        layer[1].copy_(v)
        q, scale = codec.quantize(layer, bits, group)
        buf[i * code_b : (i + 1) * code_b].copy_(q, non_blocking=True)
        buf[L * code_b + i * scale_b : L * code_b + (i + 1) * scale_b].copy_(scale.flatten().view(torch.uint8), non_blocking=True)
    sync(k0.device)
    header = {"fmt": "kv_fast", "shape": shape, "dtype": str(k0.dtype).removeprefix("torch."), "nbytes": buf.numel(),
              "quant": [bits, group], "pipeline": False}  # fmt: skip
    return header, buf, time.perf_counter() - t0


def _unpack_quantized(header, payload, device):
    """The frame's codes and scales to `device` in one copy, dequantized there a layer at a time into the cache."""
    t0 = time.perf_counter()
    dtype, shape = _check(header, payload.numel())
    bits, group = header["quant"]
    code_b, scale_b = quant_layout(shape, bits, group)
    L = shape[0]
    dev = payload.to(device, non_blocking=True)
    cache = DynamicCache()
    for i in range(L):
        scale = dev[L * code_b + i * scale_b : L * code_b + (i + 1) * scale_b].view(torch.float16)
        layer = codec.dequantize(dev[i * code_b : (i + 1) * code_b], scale.reshape(*shape[1:-1], -1, 1), bits, shape[1:], dtype)
        cache.update(layer[0], layer[1], i)  # copies the layer in (as from_legacy_cache does); this one is freed next
    sync(device)
    return cache, time.perf_counter() - t0


def pack_pipelined(cache, pool):
    """pack() without waiting: each layer's K and V go GPU -> host asynchronously (pinned buffer), an event after each
    layer. Returns (header, uint8 host tensor, seconds to launch, Ready); send(..., ready) sends each part of the
    buffer once its layers have landed. On a non-CUDA cache this is pack() (copies are synchronous there; Ready None)."""
    layers = cache.to_legacy_cache() if isinstance(cache, DynamicCache) else cache
    if layers[0][0].device.type != "cuda":
        return (*pack(cache, pool), None)
    t0 = time.perf_counter()
    k0 = layers[0][0]
    shape = [len(layers), 2, *k0.shape]
    nbytes = math.prod(shape) * k0.element_size()
    buf = pool.get(nbytes)
    host = buf.view(k0.dtype).view(shape)
    events = []
    for i, (k, v) in enumerate(layers):
        host[i, 0].copy_(k, non_blocking=True)
        host[i, 1].copy_(v, non_blocking=True)
        events.append(torch.cuda.Event())
        events[-1].record()
    header = {"fmt": "kv_fast", "shape": shape, "dtype": str(k0.dtype).removeprefix("torch."), "nbytes": nbytes}
    return header, buf, time.perf_counter() - t0, Ready(events, nbytes // len(layers))


class Ready:
    """Sender side of a pipelined pack: wait(end) returns once bytes [0, end) are on the host. Layer i's copy finishing
    means every earlier one has (one stream, in order). t_wait = seconds spent waiting, summed over threads."""

    def __init__(self, events, layer_bytes):
        self.events, self.layer_bytes, self.done, self.t_wait = events, layer_bytes, 0, 0.0
        self.lock = threading.Lock()

    def wait(self, end):
        need = min(len(self.events), -(-end // self.layer_bytes))
        if need > self.done:
            t0 = time.perf_counter()
            self.events[need - 1].synchronize()
            with self.lock:
                self.done, self.t_wait = max(self.done, need), self.t_wait + time.perf_counter() - t0


class Upload:
    """Receiver side of a pipelined frame: a layer is copied host -> `device` (asynchronously from pinned memory) as soon
    as every one of its bytes has landed, while later bytes are still arriving. progress(j, end) says slice j has
    received up to byte `end`; finish() waits for the copies in flight and builds the cache."""

    def __init__(self, header, host, device, k):
        dtype, shape = _check(header, host.numel())
        self.host, self.device = host.view(dtype).view(shape), device
        self.dev = torch.empty(shape, dtype=dtype, device=device)
        self.layer_bytes, self.slices = host.numel() // shape[0], _slices(host.numel(), k)
        self.got = [a for a, _ in self.slices]  # received up to, per slice
        self.copied = [False] * shape[0]
        self.lock = threading.Lock()

    def _landed(self, i):
        lo, hi = i * self.layer_bytes, (i + 1) * self.layer_bytes
        return all(g >= min(b, hi) for g, (a, b) in zip(self.got, self.slices) if a < hi and b > lo)

    def progress(self, j, end):
        lb, (a, b) = self.layer_bytes, self.slices[j]
        with self.lock:
            old, self.got[j] = self.got[j], end
            # only a layer whose part in this slice just finished can have landed: O(1) per piece, not per layer
            for i in range(max(old, a) // lb, min(len(self.copied) - 1, end // lb) + 1):
                if not self.copied[i] and old < min((i + 1) * lb, b) <= end and self._landed(i):
                    self.dev[i].copy_(self.host[i], non_blocking=True)
                    self.copied[i] = True

    def finish(self):
        t0 = time.perf_counter()
        with self.lock:
            for i, done in enumerate(self.copied):  # every byte has landed by now; normally nothing is left
                if not done:
                    self.dev[i].copy_(self.host[i], non_blocking=True)
                    self.copied[i] = True
        sync(self.device)  # the host buffer is reused by the next frame: every copy out of it must be done
        cache = DynamicCache.from_legacy_cache(tuple((self.dev[i, 0], self.dev[i, 1]) for i in range(self.dev.shape[0])))
        sync(self.device)  # from_legacy_cache copies each layer (transformers 4.57): that copy counts here, in t_decode
        self.dev = None  # the cache has its own copy: free the shipped one now, not when the Upload is dropped
        return cache, time.perf_counter() - t0


def unpack(header, payload, device):
    """payload: uint8 host tensor from recv_frame, or its Upload (pipelined). One copy to `device`, then the cache
    (from_legacy_cache copies each layer again; the first copy is freed on return); for an Upload, only the copies
    still in flight."""
    if isinstance(payload, Upload):
        return payload.finish()
    if header.get("quant"):
        return _unpack_quantized(header, payload, device)
    t0 = time.perf_counter()
    dtype, shape = _check(header, payload.numel())
    kv = payload.view(dtype).view(shape).to(device, non_blocking=True)
    cache = DynamicCache.from_legacy_cache(tuple((kv[i, 0], kv[i, 1]) for i in range(shape[0])))
    sync(device)
    return cache, time.perf_counter() - t0


def _check(header, nbytes):
    dtype = codec.DTYPES[header["dtype"]]  # KeyError on anything else
    shape, quant = header["shape"], header.get("quant")
    ok = len(shape) == 6 and all(type(d) is int and d > 0 for d in shape)
    if ok and quant:  # [bits, group]: the codec's int8 (group None) or int4 (group 32) layouts only
        ok = quant in ([8, None], [4, 32]) and shape[-1] % (quant[1] or shape[-1]) == 0 and sum(quant_layout(shape, *quant)) * shape[0] == nbytes
    elif ok:
        ok = math.prod(shape) * dtype.itemsize == nbytes
    if not ok:
        raise ValueError(f"bad kv_fast header: shape {shape}, dtype {header['dtype']}, quant {quant}, {nbytes} bytes")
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
                transport.keepalive(conn)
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


def send(ctrl, data, header, payload, ready=None):
    """Send one kv_fast frame (payload: uint8 host tensor from pack) over ctrl, or striped over `data` sockets.
    ready (pack_pipelined): send each chunk once its layers' copies have landed. Blocks until every socket that carried
    payload has acked. Returns t_xfer seconds."""
    k = max(1, len(data))
    view = memoryview(payload.numpy())
    h = json.dumps({**header, "stripes": k}).encode()
    t0 = time.perf_counter()
    if k == 1:
        ctrl.sendall(transport._LENS.pack(len(h), len(view)) + h)
        _send_part(ctrl, view, 0, len(view), ready)
        _ack(ctrl)
    else:
        ctrl.sendall(transport._LENS.pack(len(h), 0) + h)
        _parallel([lambda s=s, a=a, b=b: (_send_part(s, view, a, b, ready), _ack(s)) for s, (a, b) in zip(data, _slices(len(view), k))])
    return time.perf_counter() - t0


def _send_part(sock, view, a, b, ready):
    if ready is None:
        sock.sendall(view[a:b])
        return
    for lo in range(a, b, CHUNK):
        hi = min(b, lo + CHUNK)
        ready.wait(hi)
        sock.sendall(view[lo:hi])


def recv_frame(ctrl, pool, stripes=None, device=None):
    """Read one frame from the control socket. A kv_fast payload lands in pool's buffer (returned as a uint8 tensor,
    valid until the next frame); with `device`, pipelined: returned as an Upload that has been copying each layer to
    `device` as it landed (probes are never uploaded). Any other frame is read and acked exactly as transport.recv
    does. Raises ConnectionError on clean close."""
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
    # a frame may opt out ("pipeline": false: handoff_bench's non-pipelined hand-offs); probes are never uploaded
    up = None
    if device is not None and not header.get("probe") and header.get("pipeline", True) and not header.get("quant"):
        try:
            up = Upload(header, buf, device, k)
        except torch.cuda.OutOfMemoryError:  # no room for the cache on the GPU: read into the host buffer as unpipelined
            up = None  # frames are; the receiver's own copy to the GPU then fails inside its out-of-memory handling
    on = (lambda j: (lambda end: up.progress(j, end))) if up else (lambda j: None)  # noqa: E731
    if k == 1:
        _recv_into(ctrl, view, 0, on(0))
        ctrl.sendall(b"\x01")
    else:
        if stripes is None:
            raise ValueError("striped kv_fast frame but no Stripes to receive it")
        socks = stripes.get(k)
        _parallel([lambda j=j, s=s, a=a, b=b: (_recv_into(s, view[a:b], a, on(j)), s.sendall(b"\x01"))
                   for j, (s, (a, b)) in enumerate(zip(socks, _slices(n, k)))])  # fmt: skip
    return header, (up or buf)


def _ack(sock):
    if sock.recv(1) != b"\x01":
        raise ConnectionError("no ack")


def _recv_into(sock, view, base=0, progress=None):
    """Fill view; progress(base + bytes received so far) after each piece, when given."""
    got = 0
    while got < len(view):
        r = sock.recv_into(view[got:], min(len(view) - got, CHUNK))
        if not r:
            raise ConnectionError(f"closed after {got}/{len(view)} bytes")
        got += r
        if progress is not None:
            progress(base + got)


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
