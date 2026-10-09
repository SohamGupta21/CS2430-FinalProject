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
        layers = tuple((torch.randn(1, 8, 5, 128, dtype=dtype), torch.randn(1, 8, 5, 128, dtype=dtype)) for _ in range(3))
        out = roundtrip(DynamicCache.from_legacy_cache(layers), "kv_full").to_legacy_cache()
        assert all(torch.equal(a, b) for la, lb in zip(layers, out) for a, b in zip(la, lb)), dtype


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
    for t in (test_codec, test_transport, test_real_cache):
        t()
        print(f"ok {t.__name__}")
