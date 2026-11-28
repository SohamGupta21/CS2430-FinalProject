"""GPU stressor for the receiver-load measurement: another Judger request, in a loop, on the same GPU.

Loads the agents' model (kvnet.agent's --model_name/--device/--dtype defaults) and repeats until killed: prefill
--prompt_tokens random tokens, then decode exactly --decode_tokens greedily. Every --report_s seconds it appends its
own throughput to --out, so the analysis can say how loaded the GPU was while handoff_bench --load ran next to it.

  uv run python -m kvnet.gpu_load --out results/stress_a.jsonl        # in the background; stop with SIGTERM (pkill)
"""

import argparse
import json
import platform
import signal
import sys
import time
from pathlib import Path

import torch

from kvnet import agent, records

VOCAB = 150_000  # below Qwen3's special-token ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt_tokens", type=int, default=2048)
    p.add_argument("--decode_tokens", type=int, default=128)
    p.add_argument("--report_s", type=float, default=10.0)
    p.add_argument("--out", default="results/stress.jsonl")
    args, rest = p.parse_known_args()
    margs = agent.parse_args(["--role", "receiver", *rest])  # same model and dtype defaults as the agents
    model = agent.load_model(margs)
    dev = model.device
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # pkill: leave through the `with`, file closed
    ids = torch.randint(0, VOCAB, (1, args.prompt_tokens), generator=torch.Generator().manual_seed(margs.seed)).to(dev)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with records.open_append(args.out) as f, torch.no_grad():
        t_last, done = time.time(), 0
        while True:
            model.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.decode_tokens,
                                 min_new_tokens=args.decode_tokens, do_sample=False, pad_token_id=model.tokenizer.pad_token_id)  # fmt: skip
            agent.sync(dev)
            done += 1
            if (now := time.time()) - t_last >= args.report_s:
                rec = {"ts": now, "host": platform.node(), "model": margs.model_name, "interval_s": now - t_last,
                       "requests": done, "requests_per_s": done / (now - t_last),
                       "tokens_per_s": done * (args.prompt_tokens + args.decode_tokens) / (now - t_last),
                       "prompt_tokens": args.prompt_tokens, "decode_tokens": args.decode_tokens}  # fmt: skip
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"stress {rec['requests_per_s']:.2f} req/s, {rec['tokens_per_s']:.0f} tokens/s", flush=True)
                t_last, done = now, 0


if __name__ == "__main__":
    main()
