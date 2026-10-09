"""Message <-> bytes for each wire format.

text     : utf-8 string; receiver re-prefills it.
kv_full  : every layer's K/V, native dtype (bf16 on CUDA, fp32 on CPU/MPS), raw bytes.
Compressed formats (kv_int8, kv_int4, kv_latent_only, kv_topk) land in T5.
"""

import math
import time

import torch
from transformers import DynamicCache

FORMATS = ("text", "kv_full")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def encode(msg, fmt: str) -> tuple[dict, bytes, float]:
    """msg: str for text, DynamicCache or legacy ((k, v), ...) for kv_*.
    Returns (header, payload, t_encode seconds)."""
    t0 = time.perf_counter()
    if fmt == "text":
        header, payload = {"fmt": fmt}, msg.encode()
    elif fmt == "kv_full":
        layers = msg.to_legacy_cache() if isinstance(msg, DynamicCache) else msg
        # one tensor (L, 2, B, H, T, D) -> raw bytes; uint8 view handles bf16, which numpy lacks
        kv = torch.stack([torch.stack(layer) for layer in layers]).cpu().contiguous()
        header = {"fmt": fmt, "shape": list(kv.shape), "dtype": str(kv.dtype).removeprefix("torch.")}
        payload = kv.view(torch.uint8).numpy().tobytes()
    else:
        raise ValueError(f"unknown fmt {fmt!r}; have {FORMATS}")
    return header, payload, time.perf_counter() - t0


def decode(header: dict, payload: bytes, device="cpu") -> tuple[object, float]:
    """Returns (str or DynamicCache, t_decode seconds)."""
    t0 = time.perf_counter()
    fmt = header["fmt"]
    if fmt == "text":
        out = payload.decode()
    elif fmt == "kv_full":
        dtype = DTYPES[header["dtype"]]  # KeyError on anything else
        shape = header["shape"]
        if not (len(shape) == 6 and all(type(d) is int and d > 0 for d in shape)
                and math.prod(shape) * dtype.itemsize == len(payload)):  # fmt: skip
            raise ValueError(f"bad kv shape {shape} for {len(payload)} bytes")
        kv = torch.frombuffer(bytearray(payload), dtype=torch.uint8).view(dtype).reshape(shape)
        kv = kv.to(device)
        out = DynamicCache.from_legacy_cache(tuple((layer[0], layer[1]) for layer in kv))
    else:
        raise ValueError(f"unknown fmt {fmt!r}; have {FORMATS}")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0
