"""Agents over both transports: codec frames vs kvnet.fastkv (pinned buffer, 3 stripes) on real loopback TCP, and fastkv
again with --pipeline on. Same model and seeds, so every format's Judger answer must match across all three; fp16 KV
formats must go fast with the same payload and positions, the rest must fall back to the codec. Pipelined: the
receiver uploads each layer as it lands; the sender pipelines only from a CUDA cache (elsewhere it packs as before).

Run: uv run python -m kvnet.tests.test_agent_transport [--device mps]
"""

import sys
import threading
from itertools import islice

from kvnet import agent, transport
from data import load_gsm8k

FMTS = ["text", "kv_full", "kv_latent_only", "kv_int8", "kv_drop_critic"]


def run(model, args, items):
    srv = transport.listen(0)
    args.host, args.port = "127.0.0.1", srv.getsockname()[1]  # stripe connections go to the same listener
    th = threading.Thread(target=agent.serve, args=(model, args, srv))
    th.start()
    with transport.connect(args.host, args.port) as sock:
        wire = agent.Wire(sock, args)
        recs = list(agent.run_sender(model, args, wire, enumerate(items)))
        wire.close()
    th.join()
    srv.close()
    return {(r["fmt"], r["item_id"]): r for r in recs}


def main():
    args = agent.parse_args(["--role", "sender", "--fmt", *FMTS, "--max_new_tokens", "48", "--judge_tokens", "48", *sys.argv[1:]])
    model = agent.load_model(args)
    items = list(islice(load_gsm8k(split="test"), 2))
    args.transport, args.stripes = "codec", 1
    by_codec = run(model, args, items)
    args.transport, args.stripes, args.pipeline = "fast", 3, "off"
    by_fast = run(model, args, items)
    args.pipeline = "on"
    by_pipe = run(model, args, items)
    cuda = str(args.device).startswith("cuda")
    for key, c in sorted(by_codec.items(), key=lambda kv: (kv[0][1], FMTS.index(kv[0][0]))):
        f, pp = by_fast[key], by_pipe[key]
        want = ("fast", 3) if key[0] in agent.FAST_FMTS else ("codec", 1)
        assert (c["transport"], c["stripes"]) == ("codec", 1) and (f["transport"], f["stripes"]) == want, (key, f["transport"], f["stripes"])
        assert f["answer"] == c["answer"] == pp["answer"], f"{key}: answers differ across transports"
        assert c["pipeline"] is None and (f["pipeline"] is None) == (want[0] == "codec"), key
        if want[0] == "fast":
            assert f["pipeline"] == {"send": False, "recv": False}, (key, f["pipeline"])
            assert pp["pipeline"] == {"send": cuda and key[0] == "kv_full", "recv": True}, (key, pp["pipeline"])
        if key[0] in agent.FAST_FMTS:
            assert (f["payload_bytes"], f["kv_positions"]) == (c["payload_bytes"], c["kv_positions"]), key
        print(f"ok item {key[1]} {key[0]:15s} {f['transport']} x{f['stripes']}  {f['payload_bytes'] / 1e6:6.2f} MB  "
              f"xfer codec {c['t_xfer'] * 1e3:4.0f} ms, fast {f['t_xfer'] * 1e3:4.0f} ms, pipelined {pp['t_xfer'] * 1e3:4.0f} ms  "
              "same answer")  # fmt: skip


if __name__ == "__main__":
    main()
