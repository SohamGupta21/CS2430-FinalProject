"""Send state vs recompute, per context length: the receiver either re-prefills n tokens of text or loads their
KV cache. Loading the KV of n tokens is numerically equivalent to re-prefilling them (test_kv_of_text: ~3e-5
relative KV difference in fp32; identical answers on its 2-question, 64-token check), so this compares time only.
Token content doesn't change prefill or codec cost, so random ids stand in for agent text.

  local (one GPU host):  uv run python -m kvnet.handoff_bench --out results/bench.jsonl
  link (two hosts):      b: uv run python -m kvnet.handoff_bench --role sink --bind 0.0.0.0
                         a: uv run python -m kvnet.handoff_bench --role source --host <B> --bw_mbps 0 --rtt_ms 2 --out results/bench_link.jsonl
  scripts/bench_pass.sh runs both on AWS, plus an iperf3 multi-stream ceiling.

local rows, per context length n and rep (analyze takes medians):
  t_prefill           receiver re-prefill of n tokens (agent.prefill, the agents' receiver path)
  t_encode/t_decode   codec kv_full, the agents' wire path (GPU -> host -> bytes and back)
  bd_*                that path step by step: stack on GPU, GPU -> pageable host, tensor -> bytes | bytes -> bytearray,
                      host -> GPU, cache rebuild (the transport's receive join adds one more copy, inside t_xfer)
  t_fast_pack/unpack  the low-copy path (kvnet.fastkv): layers -> one reusable pinned buffer, and back to the GPU
  t_d2h/t_h2d         the stacked fp16 KV through pinned host memory: the PCIe part of the floor (CUDA only)
  q8_*                int8 quantized on the GPU before the copy (a GPU-side kv_int8); q8_rel_err = ||kv' - kv|| / ||kv||
  load                --load label (e.g. prefill-loop) when kvnet.gpu_load ran on the same GPU; absent = unloaded
link rows: the same hand-off across machines on the real (netem-shaped) link.
  text = token ids over TCP + receiver re-prefill; kv = encode + transfer + decode (the agents' codec);
  fast = pack + one stream from/into pinned buffers + unpack; striped = the same over --stripes connections;
  pipe = the same pipelined (fastkv.pack_pipelined / Upload: copies overlap the wire on both sides), over --stripes
  connections (one stream with --stripes <= 1): launch + transfer + the tail after the last byte. pipe_wait = seconds
  the sender waited on copies inside the transfer.
"""

import argparse
import gc
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import torch
import transformers
from transformers import DynamicCache

from kvnet import agent, codec, fastkv, records, transport

VOCAB = 150_000  # below Qwen3's special-token ids
Q8 = codec.QUANT["kv_int8"]


def git_commit():
    """Code version for each row (aws.sh sync copies .git along with the tree)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
        return out.stdout.strip() or None
    except OSError:
        return None


def timed(fn, dev):
    agent.sync(dev)
    t0 = time.perf_counter()
    out = fn()
    agent.sync(dev)
    return out, time.perf_counter() - t0


def q8_encode(kv):
    """codec kv_int8, quantized on kv's device before the copy. Per layer: same bytes, a fraction of the memory."""
    parts = [codec.quantize(layer, *Q8) for layer in kv]
    return codec._bytes(torch.cat([q for q, _ in parts]).cpu()) + codec._bytes(torch.cat([s.flatten() for _, s in parts]).cpu())


def q8_decode(payload, shape, dtype, dev):
    n = math.prod(shape)
    q = torch.frombuffer(bytearray(payload[:n]), dtype=torch.uint8).to(dev).view(shape[0], -1)
    scale = torch.frombuffer(bytearray(payload[n:]), dtype=torch.float16).to(dev).view(shape[0], *shape[1:-1], -1, 1)
    return torch.stack([codec.dequantize(q[i], scale[i], Q8[0], shape[1:], dtype) for i in range(shape[0])])


def rel_err(a, b):  # per layer: a float copy of the whole cache does not fit on a T4 at 32k tokens
    num = sum(((x.float() - y.float()) ** 2).sum().item() for x, y in zip(a, b))
    return math.sqrt(num / sum((y.float() ** 2).sum().item() for y in b))


def codec_breakdown(cache, dev):
    """The agents' kv_full path step by step (codec.encode / codec.decode do this same work in one call each)."""
    rec = {}
    layers = cache.to_legacy_cache()
    kv, rec["bd_stack"] = timed(lambda: torch.stack([torch.stack(layer) for layer in layers]), dev)
    host, rec["bd_d2h"] = timed(lambda: kv.cpu(), dev)  # noqa: F821  GPU -> pageable host
    del kv
    payload, rec["bd_tobytes"] = timed(lambda: codec._bytes(host), dev)  # noqa: F821  tensor -> bytes
    shape, dtype = host.shape, host.dtype
    del host
    buf, rec["bd_bytearray"] = timed(lambda: bytearray(payload), dev)  # noqa: F821  decode: bytes -> writable buffer
    del payload
    back = torch.frombuffer(buf, dtype=torch.uint8).view(dtype).reshape(shape)
    gpu, rec["bd_h2d"] = timed(lambda: back.to(dev), dev)  # noqa: F821  pageable host -> GPU
    del back, buf
    _, rec["bd_build"] = timed(lambda: DynamicCache.from_legacy_cache(tuple((g[0], g[1]) for g in gpu)), dev)
    return rec


# host memory a local-bench size holds at its peak, in cache sizes: the pinned pool, a pinned PCIe copy and the
# codec's byte copies (measured ~4.0x on a T4 host at 32k tokens; 0.6B: 15 GB of 16, killed by the kernel)
HOST_COPIES = 4.5


def host_mem_available():
    """Bytes the kernel can hand out without swapping (MemAvailable); None where there is no /proc/meminfo."""
    try:
        with open("/proc/meminfo") as m:
            return next(int(line.split()[1]) * 1024 for line in m if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return None


def run_local(model, args, gen, meta, f):
    dev = model.device
    pool = fastkv.HostPool()
    per_token = None  # cache bytes per token, from the first size measured
    for n in args.sizes:
        free = host_mem_available()
        if per_token and free is not None and HOST_COPIES * per_token * n > free:
            # the kernel's out-of-memory killer ends the process outright (no exception, nothing flushed): skip instead,
            # recorded like a GPU out-of-memory
            need = HOST_COPIES * per_token * n
            print(f"n={n}: host memory: needs ~{need / 1e9:.1f} GB, {free / 1e9:.1f} GB available; stopping (larger sizes would too)", flush=True)
            f.write(json.dumps({**meta, "mode": "local", "n_tokens": n, "oom": True, "host_mem": True,
                                "oom_error": f"host memory: needs ~{need / 1e9:.1f} GB, {free / 1e9:.1f} GB available"}) + "\n")  # fmt: skip
            break
        ids = torch.randint(0, VOCAB, (1, n), generator=gen).to(dev)
        try:
            for rep in range(args.reps + 1):  # rep 0 warms up kernels (and pins the fast path's buffer) for this shape
                cache, t_prefill = timed(lambda: agent.prefill(model, ids), dev)
                bd = codec_breakdown(cache, dev)
                fh, fbuf, t_fast_pack = fastkv.pack(cache, pool)
                out, t_fast_unpack = fastkv.unpack(fh, fbuf, dev)
                del out
                header, payload, t_encode = codec.encode(cache, "kv_full")
                kv = torch.stack([torch.stack(layer) for layer in cache.to_legacy_cache()])  # (L, 2, B, H, T, D)
                del cache
                out, t_decode = codec.decode(header, payload, dev)
                rec = {**meta, "mode": "local", "n_tokens": n, "rep": rep, "ts": time.time(), "payload_bytes": len(payload),
                       "t_prefill": t_prefill, "t_encode": t_encode, "t_decode": t_decode, **bd,
                       "t_fast_pack": t_fast_pack, "t_fast_unpack": t_fast_unpack}  # fmt: skip
                del out, payload
                if dev.type == "cuda":
                    try:  # GBs of page-locked memory can be refused; then this size has no PCIe row
                        host = torch.empty(kv.shape, dtype=kv.dtype, pin_memory=True)
                        _, rec["t_d2h"] = timed(lambda: host.copy_(kv, non_blocking=True), dev)  # noqa: F821
                        _, rec["t_h2d"] = timed(lambda: kv.copy_(host, non_blocking=True), dev)  # noqa: F821
                        del host
                    except RuntimeError as e:
                        print(f"n={n}: pinned copy skipped ({e})")
                payload, rec["t_q8_encode"] = timed(lambda: q8_encode(kv), dev)  # noqa: F821
                kv8, rec["t_q8_decode"] = timed(lambda: q8_decode(payload, kv.shape, kv.dtype, dev), dev)  # noqa: F821
                rec["q8_bytes"], rec["q8_rel_err"] = len(payload), rel_err(kv8, kv)
                del kv, kv8, payload
                if rep:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
            per_token = rec["payload_bytes"] / n
            print(f"n={n:6d}  {rec['payload_bytes'] / 1e6:8.1f} MB  prefill {rec['t_prefill'] * 1e3:7.0f} ms  "
                  f"codec {(rec['t_encode'] + rec['t_decode']) * 1e3:6.0f} ms  fast {(t_fast_pack + t_fast_unpack) * 1e3:5.0f} ms  "
                  f"int8 {(rec['t_q8_encode'] + rec['t_q8_decode']) * 1e3:6.0f} ms (err {rec['q8_rel_err']:.4f})", flush=True)  # fmt: skip
        except RuntimeError as e:  # GPU OOM, or pinning GBs of host memory refused (a plain RuntimeError)
            if not isinstance(e, torch.OutOfMemoryError) and "out of memory" not in str(e).lower():
                raise
            print(f"n={n}: out of memory ({type(e).__name__}); stopping (larger sizes would too)")
            f.write(json.dumps({**meta, "mode": "local", "n_tokens": n, "oom": True, "oom_error": str(e)[:200]}) + "\n")
            break
        finally:
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()


def run_source(model, args, gen, meta, f):
    """Per size and rep, four hand-offs of the same n tokens: text (ids -> sink re-prefills), the agents' KV codec,
    the low-copy path on one stream, and the low-copy path over --stripes connections."""
    dev = model.device
    pool = fastkv.HostPool()
    with transport.connect(args.host, args.port) as sock:
        data = fastkv.connect_stripes(args.host, args.port, args.stripes)  # before any frame: the sink accepts them in order
        try:
            for n in args.sizes:
                ids = torch.randint(0, VOCAB, (1, n), generator=gen).to(dev)
                for rep in range(args.reps + 1):  # rep 0 warms up both hosts (and pins both buffers) for this shape
                    header, text, t_text_encode = codec.encode(ids, "chain_text")
                    t_text_xfer = transport.send(sock, header, text)
                    rt = transport.recv(sock)[0]
                    # the sender's cache: a free by-product of writing, not timed. Sync before encode: CUDA/MPS run the
                    # prefill asynchronously, and without it the prefill's tail lands in t_encode (the agents sync too)
                    cache, _ = timed(lambda: agent.prefill(model, ids), dev)
                    header, payload, t_encode = codec.encode(cache, "kv_full")
                    fh, fbuf, t_pack = fastkv.pack(cache, pool)
                    fh["pipeline"] = False  # the sink would otherwise upload on arrival: these measure the plain path
                    if len(payload) > transport.MAX_PAYLOAD:
                        print(f"n={n}: {len(payload) / 1e9:.1f} GB exceeds the transport's frame cap; stopping")
                        return
                    t_xfer = transport.send(sock, header, payload)
                    rk = transport.recv(sock)[0]
                    # ts: wall clock, to spot EC2 burst-credit drift (g4dn.xlarge is "up to" 25 Gbps, lower sustained)
                    rec = {**meta, "mode": "link", "n_tokens": n, "rep": rep, "ts": time.time(), "bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms,
                           "text_bytes": len(text), "payload_bytes": len(payload),
                           "t_text_encode": t_text_encode, "t_text_xfer": t_text_xfer, "t_text_decode": rt["t_decode"], "t_recv_prefill": rt["t_prefill"],
                           "t_encode": t_encode, "t_xfer": t_xfer, "t_decode": rk["t_decode"],
                           "handoff_text": t_text_encode + t_text_xfer + rt["t_decode"] + rt["t_prefill"],
                           "handoff_kv": t_encode + t_xfer + rk["t_decode"]}  # fmt: skip
                    del payload
                    t_fast = fastkv.send(sock, [], fh, fbuf)
                    rf = transport.recv(sock)[0]
                    rec |= {"t_fast_pack": t_pack, "t_xfer_fast": t_fast, "t_fast_unpack": rf["t_decode"],
                            "handoff_fast": t_pack + t_fast + rf["t_decode"]}  # fmt: skip
                    if data:
                        t_striped = fastkv.send(sock, data, fh, fbuf)
                        rs = transport.recv(sock)[0]
                        rec |= {"stripes": len(data), "t_xfer_striped": t_striped, "t_striped_unpack": rs["t_decode"],
                                "handoff_striped": t_pack + t_striped + rs["t_decode"]}  # fmt: skip
                    ph, pbuf, t_launch, ready = fastkv.pack_pipelined(cache, pool)  # the same buffer: those sends are done
                    del cache
                    t_pipe = fastkv.send(sock, data, ph, pbuf, ready)
                    rp = transport.recv(sock)[0]
                    rec |= {"pipe_stripes": max(1, len(data)), "pipe_sender": ready is not None, "pipe_receiver": rp.get("pipelined"),
                            "t_pipe_launch": t_launch, "t_xfer_pipe": t_pipe, "t_pipe_tail": rp["t_decode"],
                            "pipe_wait": ready.t_wait if ready else None, "handoff_pipe": t_launch + t_pipe + rp["t_decode"]}  # fmt: skip
                    if rep:
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                striped = f"  striped x{rec['stripes']} {rec['handoff_striped'] * 1e3:7.0f} ms" if data else ""
                print(f"n={n:6d} bw={args.bw_mbps}  text {rec['handoff_text'] * 1e3:7.0f} ms  kv {rec['handoff_kv'] * 1e3:7.0f} ms  "
                      f"fast {rec['handoff_fast'] * 1e3:7.0f} ms{striped}  pipelined x{rec['pipe_stripes']} "
                      f"{rec['handoff_pipe'] * 1e3:7.0f} ms  (xfer {rec['t_xfer'] * 1e3:.0f} ms)")  # fmt: skip
        finally:
            for s in data:
                s.close()


def serve_sink(model, args):
    """Receiver for run_source: decode each frame (agents' codec or kvnet.fastkv); re-prefill token ids; reply with
    timings. Ctrl-C to stop."""
    srv = transport.listen(args.port, args.bind)
    pool = fastkv.HostPool()
    while True:
        conn, _ = srv.accept()
        transport.keepalive(conn)
        stripes = fastkv.Stripes(srv)
        with conn:
            try:
                while True:
                    header, payload = fastkv.recv_frame(conn, pool, stripes, model.device)  # uploads frames that allow it
                    if header["fmt"] == "kv_fast":
                        msg, t_decode = fastkv.unpack(header, payload, model.device)
                    else:
                        msg, t_decode = codec.decode(header, payload, model.device)
                    reply = {"t_decode": t_decode, "pipelined": isinstance(payload, fastkv.Upload)}
                    if header["fmt"] == "chain_text":
                        cache, reply["t_prefill"] = timed(lambda: agent.prefill(model, msg), model.device)
                        del cache
                    del msg, payload
                    transport.send(conn, reply, b"")
            except ConnectionError:
                pass
            finally:
                stripes.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["local", "source", "sink"], default="local")
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768])
    p.add_argument("--reps", type=int, default=5, help="timed reps per size, after one warmup")
    p.add_argument("--host", default="127.0.0.1", help="source: sink address")
    p.add_argument("--bind", default="127.0.0.1", help="sink: use 0.0.0.0 on AWS (security group limits peers)")
    p.add_argument("--port", type=int, default=5800)
    p.add_argument("--bw_mbps", type=float, default=None, help="source: label only; set the link with scripts/netem.sh")
    p.add_argument("--rtt_ms", type=float, default=None, help="source: label only")
    p.add_argument("--stripes", type=int, default=8, help="source: connections for the striped hand-off (<= 1: skip it)")
    p.add_argument("--load", default=None, help="local: label for rows measured next to a GPU stressor (kvnet.gpu_load)")
    p.add_argument("--out", default="results/bench.jsonl")
    args, rest = p.parse_known_args()
    margs = agent.parse_args(["--role", "receiver", *rest])  # --model_name/--device/--dtype, same defaults as the agents
    model = agent.load_model(margs)
    if args.role == "sink":
        return serve_sink(model, args)
    dev = model.device
    meta = {"model": margs.model_name, "dtype": margs.dtype, "attn": model.model.config._attn_implementation,
            "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else dev.type, "host": platform.node(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "commit": git_commit(), **({"load": args.load} if args.load else {})}  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with records.open_append(args.out) as f:
        (run_local if args.role == "local" else run_source)(model, args, torch.Generator().manual_seed(margs.seed), meta, f)


if __name__ == "__main__":
    main()
