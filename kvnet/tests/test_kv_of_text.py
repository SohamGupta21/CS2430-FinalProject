"""KV-of-text gate: the shipped chain cache is the KV of exactly the shipped ids, and the text and KV hand-offs
give the Judger the same state (same answer).

Run: uv run python -m kvnet.tests.test_kv_of_text [--device mps]   (float32 by default; --dtype to change it)
"""

import sys
import threading
from itertools import islice

import torch

from kvnet import agent, transport
from data import load_gsm8k


def main():
    fmts = ["chain_text", "chain_kv", "chain_kv_int8"]
    # float32 unless --dtype says otherwise: this checks the hand-off's logic (the cache is the KV of exactly the shipped
    # ids), and in fp16 or bf16 incremental decoding and one batched prefill differ by rounding alone (~3% of the largest
    # value on a T4 in fp16), which no tolerance can tell from an off-by-one. The fp16 GPU paths are covered by
    # test_agent_parity and test_agent_transport.
    args = agent.parse_args(["--role", "sender", "--fmt", *fmts, "--max_new_tokens", "64", "--judge_tokens", "64",
                             "--dtype", "float32", *sys.argv[1:]])  # fmt: skip
    model = agent.load_model(args)
    items = list(islice(load_gsm8k(split="test"), 2))

    # cache == KV of ids: re-prefilling the ids from scratch reproduces it
    torch.manual_seed(args.seed)
    ids, cache = agent.chain_message(model, args, items[0]["question"])
    assert cache.get_seq_length() == ids.shape[-1], (cache.get_seq_length(), ids.shape)
    ref = agent.prefill(model, ids)
    pairs = [(a, b) for la, lb in zip(cache.to_legacy_cache(), ref.to_legacy_cache()) for a, b in zip(la, lb)]
    err = max(((a - b).abs().max() / b.abs().max()).item() for a, b in pairs)
    assert err < 1e-3, err  # fp32 tolerance; not bit-exact (incremental decode vs one batched prefill)
    print(f"ok cache == KV(ids): {ids.shape[-1]} tokens, max relative diff {err:.1e}")

    # both hand-offs over real loopback TCP, receiver in a thread
    srv = transport.listen(0)
    th = threading.Thread(target=agent.serve, args=(model, args, srv))
    th.start()
    with transport.connect("127.0.0.1", srv.getsockname()[1]) as sock:
        recs = list(agent.run_sender(model, args, sock, enumerate(items)))
    th.join()

    by = {(r["fmt"], r["item_id"]): r for r in recs}
    for i in range(len(items)):
        text, kv = by[("chain_text", i)], by[("chain_kv", i)]
        assert text["t_sender_gen"] == kv["t_sender_gen"], "formats must share one sender generation"
        assert text["answer"] == kv["answer"], f"item {i} differs:\n--- chain_text\n{text['answer']}\n--- chain_kv\n{kv['answer']}"
        for f in fmts:
            r = by[(f, i)]
            print(f"ok item {i} {f:13s} {r['n_ctx_tokens']} tokens  {r['payload_bytes'] / 1e6:6.2f} MB  "
                  f"encode {r['t_encode'] * 1e3:4.0f} ms  decode {r['t_decode'] * 1e3:4.0f} ms  "
                  f"re-prefill {r['t_recv_prefill'] * 1e3:5.0f} ms  same answer as chain_text: {r['answer'] == text['answer']}")  # fmt: skip


if __name__ == "__main__":
    main()
