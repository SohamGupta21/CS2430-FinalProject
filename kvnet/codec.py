"""Message <-> bytes for each wire format.

text            utf-8 string; receiver re-prefills it.
kv_full         every layer's K/V in the model's dtype (fp16 on CUDA, bf16 for kvnet.agent's BF16_MODELS; fp32 on CPU).
kv_int8         int8 per (token, head) absmax scale + fp16 scale (HW1 quantize()).
kv_int4         int4 in groups of 32 along head_dim + fp16 scale, 2 values/byte.
kv_latent_only  first N_SINK + last `latent_steps` positions (the final agent's latent thoughts;
                LatentMAS --latent_only minus the sinks, which it needs to stay coherent).
kv_topk         sinks + most-attended + recent positions, `keep_ratio` of the cache.
Dropping positions re-rotates kept keys (RoPE) to contiguous 0..T'-1: the judger continues at
position T', so stale rotations would scramble every relative distance (StreamingLLM does the same).
<kv fmt>+zstd   lossless zstd over the payload.

KV-of-text (sender writes text into one shared cache, see agent.chain_message): same reasoning, two hand-offs.
chain_text      the cache's token ids (int32); receiver re-prefills them.
chain_kv        the cache itself, as kv_full.
chain_kv_int8   the cache itself, as kv_int8.

Causal test of the Judger copying the Critic's answer template. The sender's latent cache is, per agent in order
(Planner, Critic, Refiner), [prompt_i: P_i tokens][latent_steps positions]; these need prompt_lens = [P_0, P_1, P_2]:
kv_drop_critic   the Critic's prompt span removed.
kv_drop_planner  control: the Planner's prompt span removed except its first N_SINK positions (the attention sinks).
kv_drop_prompts  every prompt span removed except those first N_SINK positions: sinks + all agents' latent steps.
Size-matched controls: as many positions as the Critic's prompt (P_1), from the other agents' prompts (never the
Critic's, the sinks or any latent step), chosen by a seeded generator (kvnet.agent seeds per item):
kv_drop_random   that many positions, scattered (a uniform sample).
kv_drop_randspan one contiguous run of them, in the order the droppable positions appear (it can run from the
                 Planner's prompt into the Refiner's; the Critic's block between them stays).

Long-context QA (kvnet.longqa; the sender read a document): notes = utf-8 text; doc_text = the sender's prompt token
ids (receiver re-prefills); doc_kv = their cache, as kv_full; doc_kv_noinstr = doc_kv without the sender's
instruction span [N_SINK, prompt_lens[0]), keys re-rotated.
The lossy methods of GSM8K, on the document's cache (KV_ALIAS: the same codecs, so the same bytes as on GSM8K):
doc_kv_int8 = doc_kv as kv_int8; doc_kv_int4 = as kv_int4; doc_kv_topk = as kv_topk (the last WINDOW keys, the end of
the question, stand in for the receiver's queries: SnapKV's observation window). kv_latent_only has no document
counterpart (the document sender takes no latent steps); notes is the documents' compressed-text method. Under
kvnet.agent's fast transport these are built on the cache's own GPU, not the host (select(device=...),
kvnet.fastkv.pack_quantized): a document's cache is up to ~2 GB, where the host path costs seconds and, quantizing, ~7
copies of the cache in host memory.
"""

import math
import time

import torch
import zstandard
from transformers import DynamicCache

from kvnet.constants import DOC_LOSSY, DROP, RANDOM_DROP
from kvnet.transport import MAX_PAYLOAD

DOC = ("notes", "doc_text", "doc_kv", "doc_kv_noinstr", *DOC_LOSSY)
TEXT, IDS = ("text", "notes"), ("chain_text", "doc_text")  # utf-8 strings; token ids the receiver re-prefills
BASE = ("text", "kv_full", "kv_int8", "kv_int4", "kv_latent_only", "kv_topk", "chain_text", "chain_kv", "chain_kv_int8", *DROP, *DOC)
FORMATS = BASE + tuple(f"{f}+zstd" for f in BASE if f not in TEXT + IDS)
KV_ALIAS = {"chain_kv": "kv_full", "chain_kv_int8": "kv_int8", "doc_kv": "kv_full", "doc_kv_noinstr": "kv_full",
            "doc_kv_int8": "kv_int8", "doc_kv_int4": "kv_int4", "doc_kv_topk": "kv_topk"}  # same KV codecs  # fmt: skip
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
QUANT = {"kv_int8": (8, None), "kv_int4": (4, 32)}  # bits, group size along head_dim (None = whole head)
N_SINK, WINDOW = 4, 8  # kv_topk: always keep first N_SINK and last WINDOW positions


def encode(msg, fmt: str, latent_steps: int = 10, keep_ratio: float = 0.25, rope_theta: float | None = None, prompt_lens=None,
           seed=0):  # fmt: skip
    """msg: str for text, token ids (1, T) for chain_text, DynamicCache or legacy ((k, v), ...) for kv_*/chain_kv*.
    rope_theta: model.config.rope_theta, needed by kv_latent_only/kv_topk/kv_drop_* (None skips re-rotation).
    prompt_lens: the sender agents' prompt lengths (kv_drop_*), or [instruction length] (doc_kv_noinstr).
    seed: the positions kv_drop_random / kv_drop_randspan remove. Returns (header, payload, t_encode seconds)."""
    t0 = time.perf_counter()
    base = _base(fmt)
    if base in TEXT:
        header, payload = {"fmt": fmt}, msg.encode()
    elif base in IDS:
        header, payload = {"fmt": fmt}, _bytes(msg.to(torch.int32).cpu())
    else:
        base = KV_ALIAS.get(base, base)
        kv = select(msg, fmt, latent_steps, keep_ratio, rope_theta, prompt_lens, seed)
        header = {"fmt": fmt, "shape": list(kv.shape), "dtype": str(kv.dtype).removeprefix("torch.")}
        if base in QUANT:
            q, scale = quantize(kv, *QUANT[base])
            payload = _bytes(q) + _bytes(scale)
        else:
            payload = _bytes(kv)
    if fmt.endswith("+zstd"):
        payload = zstandard.ZstdCompressor(level=3).compress(payload)
    return header, payload, time.perf_counter() - t0


def select(msg, fmt, latent_steps=10, keep_ratio=0.25, rope_theta=None, prompt_lens=None, seed=0, device="cpu"):
    """The (L, 2, B, H, T', D) tensor a KV format ships, before serialization: the cache stacked, then the format's
    positions kept and their keys re-rotated (kv_latent_only, kv_topk, kv_drop_*, doc_kv_noinstr, doc_kv_topk). encode
    serializes it; kvnet.agent's fast transport packs it into a pinned buffer instead. device: where it is built, the
    host (the default; every GSM8K format) or, None, the cache's own device (doc_kv_topk under the fast transport: a
    document's cache is ~30x a GSM8K one, and choosing and re-rotating its positions on the host takes seconds)."""
    name = _base(fmt)
    layers = msg.to_legacy_cache() if isinstance(msg, DynamicCache) else msg
    k0 = layers[0][0]
    device = k0.device if device is None else device
    T = k0.shape[-2]
    keep = None
    if name == "kv_latent_only" and N_SINK + latent_steps < T:
        keep = torch.cat([torch.arange(N_SINK), torch.arange(T - latent_steps, T)])
    elif name in DROP or name == "doc_kv_noinstr":
        keep = drop_keep(name, T, prompt_lens, latent_steps, seed)
    topk = KV_ALIAS.get(name, name) == "kv_topk" and _topk_budget(T, keep_ratio) < T
    if keep is not None or topk:  # compacted one layer at a time: the same values as compacting the stacked cache, but
        # only one layer's float32 temporaries (the whole cache at once took ~6 copies of it: a 15k-token document's
        # 1.75 GB cache ran the T4 host's 16 GB out, HotpotQA's doc_kv_noinstr)
        kv = None
        layer = torch.empty((2, *k0.shape), dtype=k0.dtype, device=device)
        for i, (k, v) in enumerate(layers):
            layer[0].copy_(k)
            layer[1].copy_(v)
            c = _compact(layer, _topk_keep(layer[0], keep_ratio) if topk else keep.to(layer.device), rope_theta)
            if kv is None:
                kv = torch.empty((len(layers), *c.shape), dtype=c.dtype, device=device)
            kv[i] = c
        return kv
    kv = torch.empty((len(layers), 2, *k0.shape), dtype=k0.dtype, device=device)  # (L, 2, B, H, T, D)
    for i, (k, v) in enumerate(layers):  # layer by layer: no stacked copy of the whole cache on the GPU first
        kv[i, 0].copy_(k)
        kv[i, 1].copy_(v)
    return kv


def decode(header: dict, payload: bytes, device="cpu") -> tuple[object, float]:
    """Returns (message, t_decode seconds): a str (text), token ids (chain_text, doc_text) or a DynamicCache. Rejects
    malformed headers."""
    t0 = time.perf_counter()
    fmt = header["fmt"]
    base = _base(fmt)
    if fmt.endswith("+zstd"):
        if not 0 <= zstandard.frame_content_size(payload) <= MAX_PAYLOAD:
            raise ValueError("zstd frame size missing or too large")
        payload = zstandard.ZstdDecompressor().decompress(payload)
    if base in TEXT:
        return payload.decode(), time.perf_counter() - t0
    if base in IDS:
        if not payload or len(payload) % 4:
            raise ValueError(f"bad token-id payload: {len(payload)} bytes")
        ids = torch.frombuffer(bytearray(payload), dtype=torch.int32).long().reshape(1, -1)
        return ids.to(device), time.perf_counter() - t0

    base = KV_ALIAS.get(base, base)
    dtype = DTYPES[header["dtype"]]  # KeyError on anything else
    shape = header["shape"]
    bits, group = QUANT.get(base, (None, None))
    if not (len(shape) == 6 and all(type(d) is int and d > 0 for d in shape)):
        raise ValueError(f"bad kv shape {shape}")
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


def _topk_budget(T, keep_ratio):
    return max(N_SINK + WINDOW, math.ceil(keep_ratio * T))


def _topk_keep(k, keep_ratio):
    """kv_topk's positions (sorted) of one layer's keys k (B, H, T, D): the sinks, the last WINDOW, and between them the
    most attended. ponytail: the last WINDOW keys stand in for queries (the sender never sees the judger's queries);
    true SnapKV scores with real observation-window queries. Same positions for all heads of a layer."""
    T, D = k.shape[-2:]
    k = k.float()
    attn = torch.softmax(k[:, :, -WINDOW:] @ k.transpose(-1, -2) / math.sqrt(D), dim=-1).sum(dim=(0, 1, 2))
    mid = attn[N_SINK : T - WINDOW].topk(_topk_budget(T, keep_ratio) - N_SINK - WINDOW).indices.sort().values + N_SINK
    return torch.cat([torch.arange(N_SINK, device=k.device), mid, torch.arange(T - WINDOW, T, device=k.device)])


def drop_keep(fmt, T, prompt_lens, latent_steps, seed=0):
    """Positions (sorted) a drop format keeps of a T-position sender cache. kv_drop_*: laid out as, per agent,
    [prompt_i: prompt_lens[i] tokens][latent_steps positions]; doc_kv_noinstr: [instruction: prompt_lens[0]][rest].
    seed: kv_drop_random / kv_drop_randspan only. Raises on a missing or mismatched layout."""
    if prompt_lens is None:
        raise ValueError(f"{fmt} needs prompt_lens, the sender's prompt layout")
    if fmt == "doc_kv_noinstr":
        if not N_SINK < prompt_lens[0] < T:
            raise ValueError(f"{fmt}: instruction length {prompt_lens[0]} outside ({N_SINK}, {T})")
        return torch.cat([torch.arange(N_SINK), torch.arange(prompt_lens[0], T)])
    if sum(prompt_lens) + len(prompt_lens) * latent_steps != T:
        raise ValueError(f"{fmt}: prompt_lens {list(prompt_lens)} + {len(prompt_lens)} x {latent_steps} latent steps != cache length {T}")
    starts = [sum(prompt_lens[:i]) + i * latent_steps for i in range(len(prompt_lens))]
    keep = torch.ones(T, dtype=torch.bool)
    if fmt in RANDOM_DROP:  # size-matched to the Critic's span, from the other agents' prompts
        pool = torch.cat([torch.arange(max(s, N_SINK), s + n) for i, (s, n) in enumerate(zip(starts, prompt_lens)) if i != 1])
        if len(pool) < prompt_lens[1]:
            raise ValueError(f"{fmt}: {len(pool)} droppable positions outside the Critic's prompt, fewer than its {prompt_lens[1]}")
        g = torch.Generator().manual_seed(int(seed))
        if fmt == "kv_drop_random":
            drop = pool[torch.randperm(len(pool), generator=g)[: prompt_lens[1]]]
        else:
            a = int(torch.randint(len(pool) - prompt_lens[1] + 1, (1,), generator=g))
            drop = pool[a : a + prompt_lens[1]]
        keep[drop] = False
        return keep.nonzero().flatten()
    spans = {
        "kv_drop_critic": [(starts[1], starts[1] + prompt_lens[1])],
        "kv_drop_planner": [(N_SINK, prompt_lens[0])],  # keep the sinks: dropping them would confound the control
        "kv_drop_prompts": [(max(s, N_SINK), s + n) for s, n in zip(starts, prompt_lens)],
    }[fmt]
    for a, b in spans:
        keep[a:b] = False
    return keep.nonzero().flatten()


def drop_counts(fmt, T, prompt_lens, latent_steps, seed=0):
    """Positions a kv_drop_* format removes from each sender agent's [prompt][latent steps] block, in agent order."""
    keep = torch.zeros(T, dtype=torch.bool)
    keep[drop_keep(fmt, T, prompt_lens, latent_steps, seed)] = True
    starts = [sum(prompt_lens[:i]) + i * latent_steps for i in range(len(prompt_lens))]
    return [int((~keep[s : s + n + latent_steps]).sum()) for s, n in zip(starts, prompt_lens)]


def _compact(kv, keep, rope_theta):
    """Keep positions `keep` (sorted) of (..., 2, B, H, T, D) and re-rotate K from keep -> 0..len(keep)-1."""
    kv = kv[..., keep, :].clone()
    if rope_theta is not None:
        k = kv.select(kv.ndim - 5, 0)
        k.copy_(rope_rotate(k, torch.arange(len(keep), device=keep.device) - keep, rope_theta))
    return kv


def rope_rotate(x, delta, theta):
    """Rotate post-RoPE vectors x (..., T, D) by delta[T] positions (HF rotate_half convention)."""
    D = x.shape[-1]
    inv_freq = 1.0 / theta ** (torch.arange(0, D, 2, dtype=torch.float32, device=x.device) / D)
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
