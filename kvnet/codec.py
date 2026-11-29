"""Message <-> bytes for each wire format.

text            utf-8 string; receiver re-prefills it.
kv_full         every layer's K/V, native dtype (bf16 on CUDA, fp32 on CPU/MPS).
kv_int8         int8 per (token, head) absmax scale + fp16 scale (HW1 quantize()).
kv_int4         int4 in groups of 32 along head_dim + fp16 scale, 2 values/byte.
kv_latent_only  first N_SINK + last `latent_steps` positions (the final agent's latent thoughts;
                LatentMAS --latent_only minus the sinks, which it needs to stay coherent).
kv_topk         sinks + most-attended + recent positions, `keep_ratio` of the cache.
kv_text         sender writes text (as `text`), then prefills the Judger's text prompt and ships that
                cache (native dtype) + the prompt's last token ids; Judger skips prefill. Same
                reasoning as `text` -> isolates send-state vs recompute (CacheGen/Mooncake question).
Dropping positions re-rotates kept keys (RoPE) to contiguous 0..T'-1: the judger continues at
position T', so stale rotations would scramble every relative distance (StreamingLLM does the same).
<kv fmt>+zstd   lossless zstd over the payload.
"""

import math
import time
from dataclasses import dataclass

import torch
import zstandard
from transformers import DynamicCache

from kvnet.transport import MAX_PAYLOAD

BASE = ("text", "kv_full", "kv_int8", "kv_int4", "kv_latent_only", "kv_topk", "kv_text")
FORMATS = BASE + tuple(f"{f}+zstd" for f in BASE if f != "text")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
QUANT = {"kv_int8": (8, None), "kv_int4": (4, 32)}  # bits, group size along head_dim (None = whole head)
N_SINK, WINDOW = 4, 8  # kv_topk: always keep first N_SINK and last WINDOW positions
MAX_TAIL = 64  # kv_text: tail token ids carried in the header


@dataclass
class TextKV:
    """kv_text message: cache of the Judger prompt's first T-len(tail) tokens + the remaining token ids."""

    cache: object  # DynamicCache or legacy ((k, v), ...)
    tail_ids: list[int]


def encode(msg, fmt: str, latent_steps: int = 10, keep_ratio: float = 0.25, rope_theta: float | None = None):
    """msg: str for text, TextKV for kv_text, DynamicCache or legacy ((k, v), ...) for other kv_*.
    rope_theta: model.config.rope_theta, needed by kv_latent_only/kv_topk (None skips re-rotation).
    Returns (header, payload, t_encode seconds)."""
    t0 = time.perf_counter()
    base = _base(fmt)
    if base == "text":
        header, payload = {"fmt": fmt}, msg.encode()
    else:
        extra = {}
        if base == "kv_text":
            extra, msg = {"tail_ids": list(msg.tail_ids)}, msg.cache
        layers = msg.to_legacy_cache() if isinstance(msg, DynamicCache) else msg
        kv = torch.stack([torch.stack(layer) for layer in layers]).cpu()  # (L, 2, B, H, T, D)
        T = kv.shape[-2]
        if base == "kv_latent_only" and N_SINK + latent_steps < T:
            kv = _compact(kv, torch.cat([torch.arange(N_SINK), torch.arange(T - latent_steps, T)]), rope_theta)
        elif base == "kv_topk":
            kv = _topk(kv, keep_ratio, rope_theta)
        header = {"fmt": fmt, "shape": list(kv.shape), "dtype": str(kv.dtype).removeprefix("torch."), **extra}
        if base in QUANT:
            q, scale = quantize(kv, *QUANT[base])
            payload = _bytes(q) + _bytes(scale)
        else:
            payload = _bytes(kv)
    if fmt.endswith("+zstd"):
        payload = zstandard.ZstdCompressor(level=3).compress(payload)
    return header, payload, time.perf_counter() - t0


def decode(header: dict, payload: bytes, device="cpu") -> tuple[object, float]:
    """Returns (str, TextKV or DynamicCache, t_decode seconds). Rejects malformed headers."""
    t0 = time.perf_counter()
    fmt = header["fmt"]
    base = _base(fmt)
    if fmt.endswith("+zstd"):
        if not 0 <= zstandard.frame_content_size(payload) <= MAX_PAYLOAD:
            raise ValueError("zstd frame size missing or too large")
        payload = zstandard.ZstdDecompressor().decompress(payload)
    if base == "text":
        return payload.decode(), time.perf_counter() - t0

    dtype = DTYPES[header["dtype"]]  # KeyError on anything else
    shape = header["shape"]
    bits, group = QUANT.get(base, (None, None))
    if not (len(shape) == 6 and all(type(d) is int and d > 0 for d in shape)):
        raise ValueError(f"bad kv shape {shape}")
    if base == "kv_text":
        tail = header.get("tail_ids")
        if not (isinstance(tail, list) and 0 < len(tail) <= MAX_TAIL and all(type(t) is int and t >= 0 for t in tail)):
            raise ValueError(f"bad kv_text tail_ids {str(tail)[:80]}")
    n = math.prod(shape)
    if bits:
        group = group or shape[-1]
        n_q = n * bits // 8
        if shape[-1] % group or len(payload) != n_q + n // group * 2:
            raise ValueError(f"bad quantized payload: shape {shape}, {len(payload)} bytes")
        q = torch.frombuffer(bytearray(payload[:n_q]), dtype=torch.uint8)
        scale = torch.frombuffer(bytearray(payload[n_q:]), dtype=torch.float16).reshape(*shape[:-1], -1, 1)
        kv = dequantize(q, scale, bits, shape, dtype)
    else:
        if len(payload) != n * dtype.itemsize:
            raise ValueError(f"bad kv payload: shape {shape}, {len(payload)} bytes")
        kv = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(dtype).reshape(shape)
    kv = kv.to(device)
    out = DynamicCache.from_legacy_cache(tuple((layer[0], layer[1]) for layer in kv))
    if base == "kv_text":
        out = TextKV(out, tail)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def quantize(x, bits, group=None):
    """Symmetric absmax per group along the last dim. Returns (uint8 codes, fp16 scales)."""
    qmax = 2 ** (bits - 1) - 1
    g = group or x.shape[-1]
    xg = x.float().reshape(*x.shape[:-1], -1, g)
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = (torch.round(xg / scale) + qmax + 1).to(torch.uint8).flatten()  # offset to unsigned
    if bits == 4:
        q = (q[0::2] << 4) | q[1::2]
    return q, scale.half()


def dequantize(q, scale, bits, shape, dtype):
    if bits == 4:
        q = torch.stack([q >> 4, q & 0xF], dim=-1).flatten()
    x = q.float().reshape(*scale.shape[:-1], -1) - 2 ** (bits - 1)
    return (x * scale.float()).reshape(shape).to(dtype)


def _topk(kv, keep_ratio, rope_theta):
    # ponytail: the last WINDOW keys stand in for queries (sender never sees the judger's queries);
    # true SnapKV scores with real observation-window queries. Same positions kept for all heads of a layer.
    L, _, B, H, T, D = kv.shape
    budget = max(N_SINK + WINDOW, math.ceil(keep_ratio * T))
    if budget >= T:
        return kv
    out = []
    for layer in kv:  # (2, B, H, T, D)
        k = layer[0].float()
        attn = torch.softmax(k[:, :, -WINDOW:] @ k.transpose(-1, -2) / math.sqrt(D), dim=-1).sum(dim=(0, 1, 2))
        mid = attn[N_SINK : T - WINDOW].topk(budget - N_SINK - WINDOW).indices.sort().values + N_SINK
        keep = torch.cat([torch.arange(N_SINK), mid, torch.arange(T - WINDOW, T)])
        out.append(_compact(layer, keep, rope_theta))
    return torch.stack(out)


def _compact(kv, keep, rope_theta):
    """Keep positions `keep` (sorted) of (..., 2, B, H, T, D) and re-rotate K from keep -> 0..len(keep)-1."""
    kv = kv[..., keep, :].clone()
    if rope_theta is not None:
        k = kv.select(kv.ndim - 5, 0)
        k.copy_(rope_rotate(k, torch.arange(len(keep)) - keep, rope_theta))
    return kv


def rope_rotate(x, delta, theta):
    """Rotate post-RoPE vectors x (..., T, D) by delta[T] positions (HF rotate_half convention)."""
    D = x.shape[-1]
    inv_freq = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D)
    ang = delta.float()[:, None] * inv_freq  # (T, D/2)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()
    xf = x.float()
    rot_half = torch.cat([-xf[..., D // 2 :], xf[..., : D // 2]], -1)
    return (xf * cos + rot_half * sin).to(x.dtype)


def _base(fmt):
    if fmt not in FORMATS:
        raise ValueError(f"unknown fmt {fmt!r}; have {FORMATS}")
    return fmt.removesuffix("+zstd")


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()  # uint8 view: numpy lacks bf16
