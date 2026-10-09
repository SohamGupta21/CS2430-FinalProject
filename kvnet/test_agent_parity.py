"""T4 gate: networked kv_full answer == upstream in-process LatentMAS answer (same seed).

Run: uv run python -m kvnet.test_agent_parity [--device mps]
"""

import sys
import threading
from itertools import islice

import torch

from kvnet import agent, transport
from data import load_gsm8k
from methods.latent_mas import LatentMASMethod
from models import ModelWrapper


def main():
    args = agent.parse_args(["--role", "sender", "--fmt", "kv_full", "--max_new_tokens", "256", *sys.argv[1:]])
    model = ModelWrapper(args.model_name, torch.device(args.device), args=args)
    items = list(islice(load_gsm8k(split="test"), 2))

    # upstream reference, in-process
    args.device2, args.latent_only, args.sequential_info_only, args.method = args.device, False, False, "latent_mas"
    upstream = LatentMASMethod(model, latent_steps=args.latent_steps, judger_max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_p=args.top_p, generate_bs=1, args=args)  # fmt: skip
    ref = []
    for item in items:
        torch.manual_seed(args.seed)
        ref.append(upstream.run_batch([item])[0]["raw_prediction"])

    # same model, real loopback TCP, receiver in a thread
    srv = transport.listen(0)
    th = threading.Thread(target=agent.serve, args=(model, args, srv))
    th.start()
    with transport.connect("127.0.0.1", srv.getsockname()[1]) as sock:
        recs = list(agent.run_sender(model, args, sock, enumerate(items)))
    th.join()

    for want, rec in zip(ref, recs):
        assert rec["answer"] == want, f"item {rec['item_id']} differs:\n--- upstream\n{want}\n--- networked\n{rec['answer']}"
        print(f"ok item {rec['item_id']}: {rec['payload_bytes'] / 1e6:.1f} MB, {rec['n_ctx_tokens']} tokens, "
              f"xfer {rec['t_xfer'] * 1000:.0f} ms, pred={rec['pred']} gold={rec['gold']}")  # fmt: skip


if __name__ == "__main__":
    main()
