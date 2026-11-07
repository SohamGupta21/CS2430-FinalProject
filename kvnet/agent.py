"""LatentMAS split across a TCP link: two agents, two machines.

sender  : Planner/Critic/Refiner -> message (latent KV or text) -> codec -> TCP;
          gets the Judger's reply, writes one JSONL record per item.
receiver: TCP -> codec -> Judger answers -> reply (answer + timings).

  uv run python -m kvnet.agent --role receiver --port 5555 --device mps
  uv run python -m kvnet.agent --role sender --host 127.0.0.1 --port 5555 --fmt kv_full --max_samples 5 --device mps

Several --fmt values run in one pass; formats that need the same sender reasoning share one generation
(e.g. --fmt chain_text chain_kv hands the Judger identical state two ways).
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


def sender_mode(fmt):
    """Which sender reasoning a format ships: written text (text_mas), latent steps (latent_mas), or KV-of-text."""
    return "text" if fmt == "text" else "chain" if fmt.startswith("chain_") else "latent"


@torch.no_grad()
def chain_message(model, args, question):
    """KV-of-text: Planner/Critic/Refiner write text, but into one shared cache (latent_mas prompts and cache
    layout, decoded text instead of latent steps). Returns (ids, cache) with cache = KV of exactly ids, so the
    KV is a free by-product of writing: chain_kv ships it, chain_text makes the Judger rebuild it from ids."""
    ids_all, past = [], None
    for agent in SENDERS:
        ids, _ = tokenize(model, args, latent_prompt(agent.role, question, "", "latent_mas", args), think=True)
        past_len = past.get_seq_length() if past is not None else 0
        out = model.model.generate(  # upstream generate_text_batch, keeping token ids instead of decoded text
            input_ids=ids,
            attention_mask=torch.ones(1, past_len + ids.shape[-1], dtype=torch.long, device=ids.device),
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, do_sample=True,
            pad_token_id=model.tokenizer.pad_token_id, return_dict_in_generate=True, past_key_values=past,
            cache_position=None if past is None else torch.arange(past_len, past_len + ids.shape[-1], device=ids.device),
        )  # fmt: skip
        gen = out.sequences[:, ids.shape[-1] :]
        # generate() never feeds its last sampled token; feed it so the cache covers every token in ids_all
        past = model.model(input_ids=gen[:, -1:], past_key_values=out.past_key_values, use_cache=True).past_key_values
        ids_all += [ids, gen]
    return torch.cat(ids_all, dim=-1), past


@torch.no_grad()
def prefill(model, ids):
    """chain_text receiver: recompute the sender's cache from its token ids. logits_to_keep=1 as in generate():
    full-sequence logits (T x 152k vocab) would add ~20% to prefill and bias the comparison toward KV."""
    return model.model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values


def sender_message(model, args, question, fmt):
    """Planner/Critic/Refiner. Returns context str (text), DynamicCache (kv_*) or (ids, DynamicCache) (chain_*)."""
    if sender_mode(fmt) == "chain":
        return chain_message(model, args, question)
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


def judge(model, args, question, msg):
    if isinstance(msg, str):
        ids, mask = tokenize(model, args, text_prompt("judger", question, msg, "text_mas", args), think=False)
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
            if header["fmt"] == "chain_text":
                msg = prefill(model, msg)
                sync(model.device)
            t_prefill = time.perf_counter() - t0
            answer = judge(model, args, header["question"], msg)
            sync(model.device)
            reply = {"answer": answer, "t_decode": t_decode, "t_recv_prefill": t_prefill, "t_recv_gen": time.perf_counter() - t0}
            transport.send(conn, reply, b"")


def run_sender(model, args, sock, items, done=frozenset()):
    """Yields one record per (item, fmt) (the shared JSONL contract), skipping (fmt, item) pairs in `done`.
    Formats with the same sender_mode share one generation (and its t_sender_gen)."""
    for i, item in items:
        groups = {}
        for f in args.fmt:
            if (f, i) not in done:
                groups.setdefault(sender_mode(f), []).append(f)
        for fmts in groups.values():
            torch.manual_seed(args.seed)
            t0 = time.perf_counter()
            msg = sender_message(model, args, item["question"], fmts[0])
            sync(model.device)
            t_sender_gen = time.perf_counter() - t0
            for fmt in fmts:
                yield send_one(model, args, sock, i, item, fmt, msg, t_sender_gen)


def send_one(model, args, sock, i, item, fmt, msg, t_sender_gen):
    if isinstance(msg, tuple):  # chain_*: (ids, cache); chain_text ships the ids, chain_kv* the cache
        n_ctx, msg = msg[0].shape[-1], msg[0] if fmt == "chain_text" else msg[1]
    else:
        n_ctx = len(model.tokenizer(msg).input_ids) if isinstance(msg, str) else msg.get_seq_length()
    header, payload, t_encode = codec.encode(msg, fmt, args.latent_steps, args.keep_ratio, model.model.config.rope_theta)
    t_xfer = transport.send(sock, {**header, "question": item["question"]}, payload)
    reply = transport.recv(sock)[0]
    pred = normalize_answer(extract_gsm8k_answer(reply["answer"]))
    return {
        "item_id": i, "task": args.task, "model": args.model_name, "fmt": fmt, "keep_ratio": args.keep_ratio, "latent_steps": args.latent_steps,
        "bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms, "n_ctx_tokens": n_ctx, "payload_bytes": len(payload),
        "t_sender_gen": t_sender_gen, "t_encode": t_encode, "t_xfer": t_xfer,
        "t_decode": reply["t_decode"], "t_recv_prefill": reply["t_recv_prefill"], "t_recv_gen": reply["t_recv_gen"],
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
    p.add_argument("--fmt", nargs="+", choices=codec.FORMATS, default=["kv_full"], help="one or more; see module doc")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None,
                   help="default float16 on CUDA (T4 emulates bf16: 7x slower prefill), float32 elsewhere")
    p.add_argument("--max_samples", type=int, default=5, help="run GSM8K test items [--first, --max_samples)")
    p.add_argument("--first", type=int, default=0, help="first item id; splits one pass across machines")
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
    items = islice(enumerate(load_gsm8k(split="test")), args.first, args.max_samples)
    with transport.connect(args.host, args.port) as sock, open(args.out, "a") as f:
        for rec in run_sender(model, args, sock, items, done):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"item {rec['item_id']} {rec['fmt']} {rec['payload_bytes'] / 1e6:.1f} MB  "
                  f"e2e {rec['t_e2e']:.1f}s (xfer {rec['t_xfer'] * 1000:.0f} ms)  correct={rec['correct']}")  # fmt: skip


if __name__ == "__main__":
    main()
