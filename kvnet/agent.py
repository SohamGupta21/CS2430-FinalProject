"""LatentMAS split across a TCP link: two agents, two machines.

sender  : Planner/Critic/Refiner -> message (latent KV, text, or KV of text) -> codec -> TCP;
          gets the Judger's reply, writes one JSONL record per item.
receiver: TCP -> codec -> Judger answers -> reply (answer + timings).

  uv run python -m kvnet.agent --role receiver --port 5555 --device mps
  uv run python -m kvnet.agent --role sender --host 127.0.0.1 --port 5555 --fmt kv_full --max_samples 5 --device mps
"""

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import torch

from kvnet import codec, lm, transport  # noqa: F401  (lm puts LatentMAS on sys.path)
from data import load_gsm8k
from methods import default_agents
from models import ModelWrapper
from prompts import build_agent_message_sequential_latent_mas as latent_prompt
from prompts import build_agent_messages_sequential_text_mas as text_prompt
from utils import extract_gsm8k_answer, normalize_answer

*SENDERS, JUDGER = default_agents()  # Planner, Critic, Refiner | Judger


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def tokenize(model, args, messages, think):
    prompt = model.render_chat(messages, add_generation_prompt=True) + ("<think>" if think and args.think else "")
    enc = model.tokenizer([prompt], return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"].to(model.device), enc["attention_mask"].to(model.device)


def sender_message(model, args, question, fmt):
    """Planner/Critic/Refiner. Returns context str (text), TextKV (kv_text), or DynamicCache (other kv_*)."""
    if fmt.removesuffix("+zstd") == "kv_text":
        return prefill_judger(model, args, question, sender_message(model, args, question, "text"))
    if fmt == "text":
        context = ""
        for agent in SENDERS:
            ids, mask = tokenize(model, args, text_prompt(agent.role, question, context, "text_mas", args), think=False)
            out, _ = model.generate_text_batch(
                ids, mask, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p
            )
            context += f"[{agent.name}]:\n{out[0].strip()}\n\n"
        return context
    past = None
    for agent in SENDERS:
        ids, mask = tokenize(model, args, latent_prompt(agent.role, question, "", "latent_mas", args), think=True)
        past = model.generate_latent_batch(ids, attention_mask=mask, latent_steps=args.latent_steps, past_key_values=past)
    return past


def judger_text_inputs(model, args, question, context):
    return tokenize(model, args, text_prompt("judger", question, context, "text_mas", args), think=False)


@torch.no_grad()
def prefill_judger(model, args, question, context, n_tail=1):
    """kv_text: prefill the exact prompt the text-mode Judger would see, all but the last n_tail tokens.
    The Judger feeds those tokens on top of the shipped cache, so its first logits match text mode."""
    ids, mask = judger_text_inputs(model, args, question, context)
    past = model.model(input_ids=ids[:, :-n_tail], attention_mask=mask[:, :-n_tail], use_cache=True).past_key_values
    return codec.TextKV(past, ids[0, -n_tail:].tolist())


def judge(model, args, question, msg):
    if isinstance(msg, codec.TextKV):
        ids = torch.tensor([msg.tail_ids], device=model.device)
        mask, past = torch.ones_like(ids), msg.cache
    elif isinstance(msg, str):
        ids, mask = judger_text_inputs(model, args, question, msg)
        past = None
    else:
        ids, mask = tokenize(model, args, latent_prompt("judger", question, "", "latent_mas", args), think=True)
        past = msg
    torch.manual_seed(args.seed)  # judger samples (upstream hardcodes do_sample=True); seed for reproducibility
    out, _ = model.generate_text_batch(
        ids, mask, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, past_key_values=past
    )
    return out[0].strip()


def serve(model, args, srv):
    """Receiver loop: one connection, one reply per message, until the sender closes."""
    conn, _ = srv.accept()
    with conn:
        while True:
            try:
                header, payload = transport.recv(conn)
            except ConnectionError:
                return
            msg, t_decode = codec.decode(header, payload, model.device)
            t0 = time.perf_counter()
            answer = judge(model, args, header["question"], msg)
            sync(model.device)
            transport.send(conn, {"answer": answer, "t_decode": t_decode, "t_recv_gen": time.perf_counter() - t0}, b"")


def run_sender(model, args, sock, items):
    """Yields one record per item (the shared JSONL contract)."""
    for i, item in items:
        torch.manual_seed(args.seed)
        t0 = time.perf_counter()
        msg = sender_message(model, args, item["question"], args.fmt)
        sync(model.device)
        t_sender_gen = time.perf_counter() - t0
        if isinstance(msg, str):
            n_ctx = len(model.tokenizer(msg).input_ids)
        else:
            n_ctx = (msg.cache if isinstance(msg, codec.TextKV) else msg).get_seq_length()
        header, payload, t_encode = codec.encode(msg, args.fmt, args.latent_steps, args.keep_ratio, model.model.config.rope_theta)
        t_xfer = transport.send(sock, {**header, "question": item["question"]}, payload)
        reply = transport.recv(sock)[0]
        pred = normalize_answer(extract_gsm8k_answer(reply["answer"]))
        yield {
            "item_id": i, "task": args.task, "model": args.model_name, "fmt": args.fmt, "keep_ratio": args.keep_ratio, "latent_steps": args.latent_steps,
            "bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms, "n_ctx_tokens": n_ctx, "payload_bytes": len(payload),
            "t_sender_gen": t_sender_gen, "t_encode": t_encode, "t_xfer": t_xfer,
            "t_decode": reply["t_decode"], "t_recv_gen": reply["t_recv_gen"],
            "t_e2e": t_sender_gen + t_encode + t_xfer + reply["t_decode"] + reply["t_recv_gen"],
            "correct": bool(pred and pred == item["gold"]), "pred": pred, "gold": item["gold"],
            "answer": reply["answer"], "controller": None,
        }  # fmt: skip


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["sender", "receiver"], required=True)
    p.add_argument("--host", default="127.0.0.1", help="sender: receiver address")
    p.add_argument("--bind", default="127.0.0.1", help="receiver: use 0.0.0.0 on AWS (security group limits peers)")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--fmt", choices=codec.FORMATS, default="kv_full")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None,
                   help="default float16 on CUDA (T4 emulates bf16: 7x slower prefill), float32 elsewhere")
    p.add_argument("--max_samples", type=int, default=5)
    p.add_argument("--max_new_tokens", type=int, default=2048, help="LatentMAS gsm8k setting; 512 truncates judger thinking")
    p.add_argument("--latent_steps", type=int, default=10)
    p.add_argument("--keep_ratio", type=float, default=0.25, help="kv_topk: fraction of positions kept")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--think", action="store_true")
    p.add_argument("--bw_mbps", type=float, default=None, help="label only; set the link with scripts/netem.sh")
    p.add_argument("--rtt_ms", type=float, default=None, help="label only")
    p.add_argument("--out", default="results/run.jsonl")
    args = p.parse_args(argv)
    args.dtype = args.dtype or ("float16" if args.device.startswith("cuda") else "float32")
    # fields LatentMAS prompts/methods read
    args.task, args.prompt, args.text_mas_context_length, args.latent_space_realign = "gsm8k", "sequential", -1, False
    return args


def load_model(args):
    model = ModelWrapper(args.model_name, torch.device(args.device), args=args)  # upstream: bf16 on CUDA
    model.model.to(getattr(torch, args.dtype))
    return model


def main():
    args = parse_args()
    model = load_model(args)
    if args.role == "receiver":
        srv = transport.listen(args.port, args.bind)
        while True:  # one sender connection at a time; Ctrl-C to stop
            serve(model, args, srv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()  # resume: skip (fmt, item) pairs already in --out
    if Path(args.out).exists():
        done = {(r["fmt"], r["item_id"]) for r in map(json.loads, open(args.out))}
    items = ((i, it) for i, it in enumerate(islice(load_gsm8k(split="test"), args.max_samples)) if (args.fmt, i) not in done)
    with transport.connect(args.host, args.port) as sock, open(args.out, "a") as f:
        for rec in run_sender(model, args, sock, items):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {rec['item_id']} {rec['fmt']} {rec['payload_bytes'] / 1e6:.1f} MB  "
                  f"e2e {rec['t_e2e']:.1f}s (xfer {rec['t_xfer'] * 1000:.0f} ms)  correct={rec['correct']}")  # fmt: skip


if __name__ == "__main__":
    main()
