"""Self-check for transport + codec. Run: uv run python -m kvnet.tests.test_transport_codec"""

import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvnet import codec, transport


def roundtrip(msg, fmt):
    return codec.decode(*codec.encode(msg, fmt)[:2])[0]


def test_codec():
    assert roundtrip("héllo 42", "text") == "héllo 42" and roundtrip("notes: x", "notes") == "notes: x"
    ids = torch.randint(0, 151_936, (1, 50))
    assert torch.equal(roundtrip(ids, "chain_text"), ids) and torch.equal(roundtrip(ids, "doc_text"), ids)
    for dtype in (torch.bfloat16, torch.float32):
        layers = tuple((torch.randn(1, 8, 64, 128, dtype=dtype), torch.randn(1, 8, 64, 128, dtype=dtype)) for _ in range(3))
        full = torch.stack([torch.stack(layer) for layer in layers]).float()
        for fmt in codec.FORMATS[1:]:
            name = fmt.removesuffix("+zstd")
            if name in codec.TEXT + codec.IDS or name in codec.DROP or name == "doc_kv_noinstr":  # drops: test_drop_spans
                continue
            header, payload, _ = codec.encode(DynamicCache.from_legacy_cache(layers), fmt, latent_steps=10, keep_ratio=0.25)
            out = codec.decode(header, payload)[0].to_legacy_cache()
            got = torch.stack([torch.stack(layer) for layer in out]).float()
            base = fmt.removesuffix("+zstd")
            base = codec.KV_ALIAS.get(base, base)
            if base == "kv_full":
                assert torch.equal(got, full), fmt
            elif base in codec.QUANT:  # relative error of the reconstruction
                err = ((got - full).norm() / full.norm()).item()
                assert err < {"kv_int8": 0.01, "kv_int4": 0.15}[base], (fmt, err)
            elif base == "kv_latent_only":  # no rope_theta -> no re-rotation, positions copied verbatim
                assert torch.equal(got, torch.cat([full[..., :4, :], full[..., -10:, :]], -2)), fmt
            elif base == "kv_topk":
                assert got.shape[-2] == 16 and torch.equal(got[..., :4, :], full[..., :4, :]) and torch.equal(got[..., -8:, :], full[..., -8:, :]), fmt
            if dtype == torch.bfloat16 and "+zstd" not in fmt:
                print(f"  {fmt:15s} {len(payload) / 1e3:7.1f} KB  zstd {len(codec.encode(layers, fmt + '+zstd')[1]) / len(payload):.2f}x")
    for bad in ({"fmt": "kv_full", "dtype": "int64", "shape": [1] * 6}, {"fmt": "kv_int4", "dtype": "float32", "shape": [1] * 6}):
        try:
            codec.decode(bad, b"\0" * 8)
            raise AssertionError(f"accepted {bad}")
        except (KeyError, ValueError):
            pass


def test_drop_spans():
    # kv_drop_*: the right positions kept (each V carries its position), kept keys re-rotated to 0..T'-1
    lens, steps, theta = [7, 5, 6], 3, 1e6  # Planner [0,7)+[7,10), Critic [10,15)+[15,18), Refiner [18,24)+[24,27)
    T = sum(lens) + len(lens) * steps
    k = torch.randn(2, 1, 2, T, 8)
    v = torch.arange(T, dtype=torch.float32).view(1, 1, 1, T, 1).expand(2, 1, 2, T, 8).contiguous()
    cache = lambda: DynamicCache.from_legacy_cache(tuple((k[i], v[i]) for i in range(2)))  # noqa: E731
    want = {"kv_drop_critic": [*range(10), *range(15, 27)], "kv_drop_planner": [*range(4), *range(7, 27)],
            "kv_drop_prompts": [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 25, 26],
            "doc_kv_noinstr": [*range(4), *range(9, 27)]}  # instruction span [0, 9): sinks kept  # fmt: skip
    for fmt, keep in want.items():
        layout = [9] if fmt == "doc_kv_noinstr" else lens
        header, payload, _ = codec.encode(cache(), fmt, steps, rope_theta=theta, prompt_lens=layout)
        got = torch.stack([torch.stack(layer) for layer in codec.decode(header, payload)[0].to_legacy_cache()])
        keep = torch.tensor(keep)
        assert torch.equal(got[:, 1, ..., 0], keep.float().expand_as(got[:, 1, ..., 0])), fmt
        assert torch.allclose(got[:, 0], codec.rope_rotate(k[..., keep, :], torch.arange(len(keep)) - keep, theta), atol=1e-6), fmt
    for bad in (None, [7, 5, 5]):  # no layout, or one that doesn't add up to the cache: refuse, don't guess
        try:
            codec.encode(cache(), "kv_drop_critic", steps, rope_theta=theta, prompt_lens=bad)
            raise AssertionError(f"accepted prompt_lens={bad}")
        except ValueError:
            pass
    # size-matched controls: exactly the Critic's 5 positions, from the Planner's [4, 7) and the Refiner's [18, 24) only
    droppable = {4, 5, 6, *range(18, 24)}
    assert codec.drop_counts("kv_drop_critic", T, lens, steps) == [0, 5, 0]
    seen = set()
    for fmt in codec.RANDOM_DROP:
        for seed in range(40):
            keep = codec.drop_keep(fmt, T, lens, steps, seed)
            dropped = sorted(set(range(T)) - set(keep.tolist()))
            assert len(dropped) == 5 and set(dropped) <= droppable, (fmt, seed, dropped)
            assert torch.equal(keep, codec.drop_keep(fmt, T, lens, steps, seed))  # reproducible
            counts = codec.drop_counts(fmt, T, lens, steps, seed)
            assert counts[1] == 0 and sum(counts) == 5
            if fmt == "kv_drop_randspan":  # contiguous in the droppable order: Planner tail, then Refiner head
                order = sorted(droppable)
                at = order.index(dropped[0])
                assert dropped == order[at : at + 5], dropped
            seen.add((fmt, tuple(dropped)))
        header, payload, _ = codec.encode(cache(), fmt, steps, rope_theta=theta, prompt_lens=lens, seed=7)
        got = torch.stack([torch.stack(layer) for layer in codec.decode(header, payload)[0].to_legacy_cache()])
        keep = codec.drop_keep(fmt, T, lens, steps, 7)
        assert torch.equal(got[:, 1, ..., 0], keep.float().expand_as(got[:, 1, ..., 0])), fmt
        assert torch.allclose(got[:, 0], codec.rope_rotate(k[..., keep, :], torch.arange(len(keep)) - keep, theta), atol=1e-6), fmt
    assert len({d for f, d in seen if f == "kv_drop_random"}) > 20 and len({d for f, d in seen if f == "kv_drop_randspan"}) == 5
    try:  # a Critic's prompt longer than everything else that may go: refuse rather than drop less
        codec.drop_keep("kv_drop_random", 5 + 20 + 6 + 3 * steps, [5, 20, 6], steps)
        raise AssertionError("accepted an unmatched size")
    except ValueError:
        pass


def test_rope_rotate():
    # RoPE vs HF's own apply_rotary_pos_emb: rotating a key at p by (q - p) == embedding it at q
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
    rope = Qwen3RotaryEmbedding(cfg)
    x = torch.randn(1, 8, 6, cfg.head_dim)
    old, new = torch.tensor([3, 50, 51, 200, 400, 401]), torch.arange(6)
    at = lambda pos: apply_rotary_pos_emb(x, x, *rope(x, pos[None]))[1]  # noqa: E731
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


def test_fastkv():
    # low-copy path, one stream and 4 stripes, then an agents' frame through the same reader: exact bytes back
    from kvnet import fastkv

    srv = transport.listen(0, "127.0.0.1")
    port = srv.getsockname()[1]
    layers = tuple((torch.randn(1, 8, 301, 128), torch.randn(1, 8, 301, 128)) for _ in range(3))  # 301: uneven stripes
    want = torch.stack([torch.stack(layer) for layer in layers])
    got = {"kv": []}

    def serve():
        conn, _ = srv.accept()
        pool, stripes = fastkv.HostPool(), fastkv.Stripes(srv)
        with conn:
            for _ in range(3):
                header, payload = fastkv.recv_frame(conn, pool, stripes)
                if header["fmt"] == "kv_fast":
                    cache = fastkv.unpack(header, payload, "cpu")[0]
                    got["kv"].append(torch.stack([torch.stack(layer) for layer in cache.to_legacy_cache()]))
                else:
                    got["text"] = codec.decode(header, payload)[0]
        stripes.close()

    th = threading.Thread(target=serve)
    th.start()
    ctrl = transport.connect("127.0.0.1", port)
    data = fastkv.connect_stripes("127.0.0.1", port, 4)
    header, buf, _ = fastkv.pack(DynamicCache.from_legacy_cache(layers), fastkv.HostPool())
    t1 = fastkv.send(ctrl, [], header, buf)
    t4 = fastkv.send(ctrl, data, header, buf)
    transport.send(ctrl, *codec.encode("hi", "text")[:2])
    th.join()
    for s in [ctrl, *data]:
        s.close()
    assert len(got["kv"]) == 2 and all(torch.equal(kv, want) for kv in got["kv"]) and got["text"] == "hi"
    print(f"  kv_fast {len(buf) / 1e6:.1f} MB: 1 stream {t1 * 1e3:.0f} ms, 4 stripes {t4 * 1e3:.0f} ms, exact")


def test_fastkv_pipelined():
    # pipelined both ways, 1 stream and 5 stripes (slices that cut layers mid-way): every layer uploaded by progress()
    # before the frame ends, the sender waited on every layer in order, bytes exact. CPU stands in for CUDA here: the
    # receiver's copies run synchronously and the sender's events are fakes recording which layer was awaited.
    from kvnet import fastkv

    class FakeEvent:
        def __init__(self, i, log):
            self.i, self.log = i, log

        def synchronize(self):
            self.log.append(self.i)

    srv = transport.listen(0, "127.0.0.1")
    port = srv.getsockname()[1]
    layers = tuple((torch.randn(1, 8, 1001, 128), torch.randn(1, 8, 1001, 128)) for _ in range(6))  # 4.1 MB per layer
    want = torch.stack([torch.stack(layer) for layer in layers])
    got = []

    def serve():
        conn, _ = srv.accept()
        pool, stripes = fastkv.HostPool(), fastkv.Stripes(srv)
        with conn:
            for _ in range(2):
                header, up = fastkv.recv_frame(conn, pool, stripes, device="cpu")
                assert isinstance(up, fastkv.Upload) and all(up.copied), "a layer was left for finish()"
                cache = fastkv.unpack(header, up, "cpu")[0]
                got.append(torch.stack([torch.stack(layer) for layer in cache.to_legacy_cache()]))
            header, buf = fastkv.recv_frame(conn, pool, stripes, device="cpu")  # a probe: never uploaded
            assert header.get("probe") and not isinstance(buf, fastkv.Upload)
        stripes.close()

    th = threading.Thread(target=serve)
    th.start()
    ctrl = transport.connect("127.0.0.1", port)
    data = fastkv.connect_stripes("127.0.0.1", port, 5)
    header, buf, _ = fastkv.pack(DynamicCache.from_legacy_cache(layers), fastkv.HostPool())
    logs = []
    for socks in ([], data):
        logs.append([])
        ready = fastkv.Ready([FakeEvent(i, logs[-1]) for i in range(6)], header["nbytes"] // 6)
        fastkv.send(ctrl, socks, header, buf, ready)
        assert ready.done == 6
    n = 1 << 20
    fastkv.send(ctrl, data, {"fmt": "kv_fast", "shape": [1, 1, 1, 1, 1, n // 2], "dtype": "float16", "nbytes": n, "probe": True},
                fastkv.HostPool().get(n))  # fmt: skip
    th.join()
    for s in [ctrl, *data]:
        s.close()
    assert len(got) == 2 and all(torch.equal(kv, want) for kv in got)
    assert logs[0] == sorted(logs[0]) and logs[0][-1] == 5  # one stream: layers awaited in order, the last one too
    assert max(logs[1]) == 5
    print(f"  pipelined kv_fast {header['nbytes'] / 1e6:.1f} MB, 1 stream and 5 stripes: exact, every layer uploaded on arrival")


def test_upload_oom_falls_back():
    """No room on the GPU for a pipelined frame's cache (Upload's allocation fails): the frame is still read whole into
    the host buffer, so the connection stays in step and the next frame arrives intact; the receiver's own copy to the
    GPU then fails inside its out-of-memory handling (agent.serve), which records the row instead of dying."""
    from kvnet import fastkv

    srv = transport.listen(0, "127.0.0.1")
    port = srv.getsockname()[1]
    layers = tuple((torch.randn(1, 8, 300, 128), torch.randn(1, 8, 300, 128)) for _ in range(3))
    want = torch.stack([torch.stack(layer) for layer in layers])
    got, real_init, calls = [], fastkv.Upload.__init__, []

    def no_room(self, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.80 GiB")
        real_init(self, *a, **k)

    def serve():
        conn, _ = srv.accept()
        pool = fastkv.HostPool()
        with conn:
            for _ in range(2):
                header, payload = fastkv.recv_frame(conn, pool, None, device="cpu")
                cache = fastkv.unpack(header, payload, "cpu")[0]
                got.append((isinstance(payload, fastkv.Upload), torch.stack([torch.stack(layer) for layer in cache.to_legacy_cache()])))

    fastkv.Upload.__init__ = no_room
    try:
        th = threading.Thread(target=serve)
        th.start()
        ctrl = transport.connect("127.0.0.1", port)
        header, buf, _ = fastkv.pack(DynamicCache.from_legacy_cache(layers), fastkv.HostPool())
        for _ in range(2):
            fastkv.send(ctrl, [], header, buf)
        th.join(10)
        ctrl.close()
    finally:
        fastkv.Upload.__init__ = real_init
    assert [up for up, _ in got] == [False, True], got  # the first fell back to the host buffer, the second pipelined
    assert all(torch.equal(kv, want) for _, kv in got)


def test_fastkv_cuda(n_layers=28, tokens=4096, device=None):
    # the CUDA path for real (skipped without CUDA): pack_pipelined's events, Upload's async copies to the GPU, over 1
    # stream and 4 stripes on loopback, against the unpipelined path on the same cache; exact bytes either way. Run it
    # on a GPU host before trusting --pipeline: ~1 s for a Qwen3-1.7B-shaped cache of 4k tokens (470 MB)
    import time

    from kvnet import fastkv

    if device is None and not torch.cuda.is_available():
        print("  skipped: no CUDA")
        return
    dev = torch.device(device or "cuda")  # device="cpu": a dry run of this harness (pack_pipelined then packs plainly)
    layers = tuple((torch.randn(1, 8, tokens, 128, device=dev, dtype=torch.float16),
                    torch.randn(1, 8, tokens, 128, device=dev, dtype=torch.float16)) for _ in range(n_layers))  # fmt: skip
    want = torch.stack([torch.stack(layer) for layer in layers])
    srv = transport.listen(0, "127.0.0.1")
    port = srv.getsockname()[1]
    got, times = [], {}

    def serve():
        conn, _ = srv.accept()
        pool, stripes = fastkv.HostPool(), fastkv.Stripes(srv)
        with conn:
            for _ in range(4):
                header, payload = fastkv.recv_frame(conn, pool, stripes, dev)
                cache, t_tail = fastkv.unpack(header, payload, dev)
                got.append((isinstance(payload, fastkv.Upload), torch.stack([torch.stack(layer) for layer in cache.to_legacy_cache()])))
                conn.sendall(b"\x01")  # handed off: the sender's clock stops here
        stripes.close()

    th = threading.Thread(target=serve)
    th.start()
    ctrl = transport.connect("127.0.0.1", port)
    data = fastkv.connect_stripes("127.0.0.1", port, 4)
    pool = fastkv.HostPool()
    for socks in ([], data):
        for piped in (False, True):
            t0 = time.perf_counter()
            if piped:
                header, buf, _, ready = fastkv.pack_pipelined(layers, pool)
                assert ready is not None or dev.type != "cuda"
            else:
                header, buf, _ = fastkv.pack(layers, pool)
                header, ready = {**header, "pipeline": False}, None
            fastkv.send(ctrl, socks, header, buf, ready)
            assert ctrl.recv(1) == b"\x01"
            times[(max(1, len(socks)), piped)] = time.perf_counter() - t0
            if ready is not None:
                assert ready.done == n_layers
    th.join()
    for s in [ctrl, *data]:
        s.close()
    assert [p for p, _ in got] == [False, True, False, True] and all(torch.equal(kv, want) for _, kv in got)
    print(f"  {dev.type.upper()} {want.numel() * 2 / 1e6:.0f} MB, pack + send + unpack: "
          + ", ".join(f"{k} stream{'s' if k > 1 else ''} {times[(k, False)] * 1e3:.0f} -> {times[(k, True)] * 1e3:.0f} ms pipelined" for k in (1, 4))
          + "; exact")  # fmt: skip


def test_upload_order():
    # Upload without sockets: bytes arrive per slice in random pieces, slices interleaved at random; unfilled bytes hold
    # a sentinel, so a layer copied before all its bytes landed would carry it into the result
    import random

    from kvnet import fastkv

    rng = random.Random(0)
    for trial in range(30):
        L, k, T = rng.randint(1, 7), rng.randint(1, 9), rng.randint(1, 40)
        shape = [L, 2, 1, 2, T, 4]
        n = L * 2 * 2 * T * 4 * 2  # float16
        final = torch.randint(0, 255, (n,), dtype=torch.uint8)
        host = torch.full((n,), 0xFF, dtype=torch.uint8)  # 0xFFFF = fp16 NaN: never equal, so an early copy fails below
        up = fastkv.Upload({"shape": shape, "dtype": "float16"}, host, "cpu", k)
        todo = [[a, b] for a, b in up.slices]
        while any(a < b for a, b in todo):
            j = rng.choice([i for i, (a, b) in enumerate(todo) if a < b])
            a, b = todo[j]
            end = min(b, a + rng.randint(1, max(1, n // 7)))
            host[a:end] = final[a:end]
            todo[j][0] = end
            up.progress(j, end)
        assert all(up.copied), trial
        got = torch.stack([torch.stack(layer) for layer in up.finish()[0].to_legacy_cache()])
        assert torch.equal(got.view(torch.uint8).flatten(), final), trial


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
    for t in (test_codec, test_drop_spans, test_rope_rotate, test_transport, test_fastkv, test_fastkv_pipelined, test_upload_oom_falls_back,
              test_fastkv_cuda, test_upload_order, test_real_cache):
        t()
        print(f"ok {t.__name__}")
