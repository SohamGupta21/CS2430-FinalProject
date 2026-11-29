"""Self-check for transport + codec. Run: uv run python -m kvnet.test_transport_codec"""

import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvnet import codec, transport


def roundtrip(msg, fmt):
    return codec.decode(*codec.encode(msg, fmt)[:2])[0]


def test_codec():
    assert roundtrip("héllo 42", "text") == "héllo 42"
    for dtype in (torch.bfloat16, torch.float32):
        layers = tuple((torch.randn(1, 8, 64, 128, dtype=dtype), torch.randn(1, 8, 64, 128, dtype=dtype)) for _ in range(3))
        full = torch.stack([torch.stack(layer) for layer in layers]).float()
        for fmt in codec.FORMATS[1:]:
            base = fmt.removesuffix("+zstd")
            msg = DynamicCache.from_legacy_cache(layers)
            msg = codec.TextKV(msg, [151644, 7]) if base == "kv_text" else msg
            header, payload, _ = codec.encode(msg, fmt, latent_steps=10, keep_ratio=0.25)
            out = codec.decode(header, payload)[0]
            if base == "kv_text":
                assert isinstance(out, codec.TextKV) and out.tail_ids == [151644, 7], fmt
                out = out.cache
            got = torch.stack([torch.stack(layer) for layer in out.to_legacy_cache()]).float()
            if base in ("kv_full", "kv_text"):
                assert torch.equal(got, full), fmt
            elif base in codec.QUANT:  # relative error of the reconstruction
                err = ((got - full).norm() / full.norm()).item()
                assert err < {"kv_int8": 0.01, "kv_int4": 0.15}[base], (fmt, err)
            elif base == "kv_latent_only":  # no rope_theta -> no re-rotation, positions copied verbatim
                assert torch.equal(got, torch.cat([full[..., :4, :], full[..., -10:, :]], -2)), fmt
            elif base == "kv_topk":
                assert got.shape[-2] == 16 and torch.equal(got[..., :4, :], full[..., :4, :]) and torch.equal(got[..., -8:, :], full[..., -8:, :]), fmt
            if dtype == torch.bfloat16 and "+zstd" not in fmt:
                print(f"  {fmt:15s} {len(payload) / 1e3:7.1f} KB  zstd {len(codec.encode(msg, fmt + '+zstd')[1]) / len(payload):.2f}x")
    for bad in ({"fmt": "kv_full", "dtype": "int64", "shape": [1] * 6}, {"fmt": "kv_int4", "dtype": "float32", "shape": [1] * 6},
                {"fmt": "kv_text", "dtype": "float32", "shape": [1] * 5 + [2]}, {"fmt": "kv_text", "dtype": "float32", "shape": [1] * 5 + [2], "tail_ids": [-1]}):  # fmt: skip
        try:
            codec.decode(bad, b"\0" * 8)
            raise AssertionError(f"accepted {bad}")
        except (KeyError, ValueError):
            pass


def test_rope_rotate():
    # RoPE vs HF's own apply_rotary_pos_emb: rotating a key at p by (q - p) == embedding it at q
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
    rope = Qwen3RotaryEmbedding(cfg)
    x = torch.randn(1, 8, 6, cfg.head_dim)
    old, new = torch.tensor([3, 50, 51, 200, 400, 401]), torch.arange(6)
    at = lambda pos: apply_rotary_pos_emb(x, x, *rope(x, pos[None]))[1]
    assert torch.allclose(codec.rope_rotate(at(old), new - old, cfg.rope_theta), at(new), atol=1e-4)


def test_transport():
    srv = transport.listen(0, "127.0.0.1")
    port = srv.getsockname()[1]
    payload = bytes(range(256)) * (200 << 10)  # 50 MB
    got = {}

    def serve():
        conn, _ = srv.accept()
        got["h"], got["p"] = transport.recv(conn)
        conn.close()

    th = threading.Thread(target=serve)
    th.start()
    t = transport.send(transport.connect("127.0.0.1", port), {"fmt": "kv_full", "n": 1}, payload)
    th.join()
    assert got["h"] == {"fmt": "kv_full", "n": 1} and got["p"] == payload
    print(f"  50 MB loopback in {t * 1000:.0f} ms ({len(payload) * 8 / t / 1e9:.1f} Gbps)")


def test_real_cache(model_name="Qwen/Qwen3-0.6B"):
    # greedy continuation from a shipped cache must equal continuation from the original
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).eval()
    ids = tok("Natalia sold clips to 48 of her friends in April, and then", return_tensors="pt").input_ids
    with torch.no_grad():
        cache = model(ids[:, :-1], use_cache=True).past_key_values
        header, payload, _ = codec.encode(cache, "kv_full")
        shipped = codec.decode(header, payload)[0]
        a = model.generate(ids, past_key_values=cache, max_new_tokens=20, do_sample=False)
        b = model.generate(ids, past_key_values=shipped, max_new_tokens=20, do_sample=False)
    assert torch.equal(a, b)
    print(f"  {model_name}: {len(payload) / 1e6:.2f} MB for {ids.shape[1] - 1} tokens, continuation identical")


if __name__ == "__main__":
    for t in (test_codec, test_rope_rotate, test_transport, test_real_cache):
        t()
        print(f"ok {t.__name__}")
