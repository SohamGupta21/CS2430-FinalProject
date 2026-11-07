"""LatentMAS split across a TCP link: two agents, two machines.

sender  : Planner/Critic/Refiner -> message (latent KV or text) -> codec -> TCP;
          gets the Judger's reply, writes one JSONL record per item.
receiver: TCP -> codec -> Judger answers -> reply (answer + timings).

  uv run python -m kvnet.agent --role receiver --port 5555 --device mps
  uv run python -m kvnet.agent --role sender --host 127.0.0.1 --port 5555 --fmt kv_full --max_samples 5 --device mps

Several --fmt values run in one pass; formats that need the same sender reasoning share one generation
(e.g. --fmt chain_text chain_kv hands the Judger identical state two ways).

--policy cost: kvnet.controller picks one format per message instead, before the sender reasons, from the profile
(--profile), this question's exact KV length, and the link (--link online: probed at connect, then updated from every
transfer; --link given: the profile's bwpass fit at --bw_mbps/--rtt_ms). Its decision time counts in t_e2e.
  uv run python -m kvnet.agent --role sender --policy cost --parity odd --max_samples 21 --out results/live.jsonl
"""

import argparse
import json
import time
from itertools import islice
from pathlib import Path

import torch

from kvnet import codec, lm, transport  # noqa: F401  (lm puts LatentMAS on sys.path)
from kvnet import controller as ctl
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


def latent_prompt_lens(model, args, question):
    """Each sender agent's prompt length (Planner, Critic, Refiner): in the latent cache, agent i spans [prompt_i]
    [latent_steps positions] (generate_latent_batch adds exactly that). codec's kv_drop_* formats need these."""
    return [tokenize(model, args, latent_prompt(a.role, question, "", "latent_mas", args), think=True)[0].shape[-1] for a in SENDERS]


def latent_ctx_len(model, args, question):
    """Length of the cache a latent format ships for this question. The controller needs it before the sender reasons."""
    return sum(latent_prompt_lens(model, args, question)) + len(SENDERS) * args.latent_steps


def probe_link(sock, link, target_s=0.05, max_bytes=32 << 20):
    """Seed an OnlineLink at connect: one empty frame (latency), then 256 KB, 1 MB, 4 MB, ... until one transfer
    takes target_s or reaches max_bytes (goodput). The receiver only acks probes. Returns seconds spent."""
    t0 = time.perf_counter()
    link.observe(0, transport.send(sock, {"fmt": "probe"}, b""))
    n = 256 << 10
    while True:
        t = transport.send(sock, {"fmt": "probe"}, bytes(n))
        if t >= target_s or n >= max_bytes:
            link.seed(n, t)
            return time.perf_counter() - t0
        n *= 4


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
            if header.get("fmt") == "probe":  # controller link probe: transport.recv's ack is the whole reply
                continue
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


def run_sender(model, args, sock, items, done=frozenset(), controller=None):
    """Yields one record per (item, fmt) (the shared JSONL contract), skipping (fmt, item) pairs in `done`.
    Formats with the same sender_mode share one generation (and its t_sender_gen). With a controller, each item gets
    the one format it picks ("cost" in `done` marks finished items), and every transfer updates its link estimate."""
    for i, item in items:
        decision = None
        if controller is not None:
            if ("cost", i) in done:
                continue
            t0 = time.perf_counter()
            fmt, decision = controller.choose(latent_ctx_len(model, args, item["question"]))
            decision["t_decide"] = time.perf_counter() - t0  # tokenizing the prompts + the choice itself
            groups = {sender_mode(fmt): [fmt]}
        else:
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
                rec = send_one(model, args, sock, i, item, fmt, msg, t_sender_gen, decision)
                if controller is not None:
                    controller.observe(rec["payload_bytes"], rec["t_xfer"])
                yield rec


def send_one(model, args, sock, i, item, fmt, msg, t_sender_gen, decision=None):
    if isinstance(msg, tuple):  # chain_*: (ids, cache); chain_text ships the ids, chain_kv* the cache
        n_ctx, msg = msg[0].shape[-1], msg[0] if fmt == "chain_text" else msg[1]
    else:
        n_ctx = len(model.tokenizer(msg).input_ids) if isinstance(msg, str) else msg.get_seq_length()
    lens = latent_prompt_lens(model, args, item["question"]) if fmt.removesuffix("+zstd") in codec.DROP else None
    header, payload, t_encode = codec.encode(msg, fmt, args.latent_steps, args.keep_ratio, model.model.config.rope_theta, lens)
    t_xfer = transport.send(sock, {**header, "question": item["question"]}, payload)
    reply = transport.recv(sock)[0]
    pred = normalize_answer(extract_gsm8k_answer(reply["answer"]))
    t_decide = decision["t_decide"] if decision else 0.0
    return {
        "item_id": i, "task": args.task, "model": args.model_name, "fmt": fmt, "keep_ratio": args.keep_ratio, "latent_steps": args.latent_steps,
        "bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms, "n_ctx_tokens": n_ctx, "payload_bytes": len(payload),
        "kv_positions": header["shape"][-2] if "shape" in header else None,  # shipped: n_ctx_tokens minus dropped
        "t_decide": t_decide, "t_sender_gen": t_sender_gen, "t_encode": t_encode, "t_xfer": t_xfer,
        "t_decode": reply["t_decode"], "t_recv_prefill": reply["t_recv_prefill"], "t_recv_gen": reply["t_recv_gen"],
        "t_e2e": t_decide + t_sender_gen + t_encode + t_xfer + reply["t_decode"] + reply["t_recv_gen"],
        "correct": bool(pred and pred == item["gold"]), "pred": pred, "gold": item["gold"],
        "answer": reply["answer"], "controller": decision,
    }  # fmt: skip


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["sender", "receiver"], required=True)
    p.add_argument("--host", default="127.0.0.1", help="sender: receiver address")
    p.add_argument("--bind", default="127.0.0.1", help="receiver: use 0.0.0.0 on AWS (security group limits peers)")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--fmt", nargs="+", choices=codec.FORMATS, default=["kv_full"], help="one or more; see module doc")
    p.add_argument("--policy", choices=["fixed", "cost"], default="fixed",
                   help="fixed: every --fmt; cost: kvnet.controller picks one format per message (uses --profile)")
    p.add_argument("--profile", default="profiles/qwen3-1.7b_t4.json", help="cost: python -m kvnet.controller fit output")
    p.add_argument("--acc_tol", type=float, default=0.2, help="cost: allow formats within this of the best profiled accuracy")
    p.add_argument("--link", choices=["online", "given"], default="online",
                   help="cost: estimate the link from own transfers, or use the profile's bwpass fit at --bw_mbps/--rtt_ms")
    p.add_argument("--parity", choices=["all", "even", "odd"], default="all",
                   help="items to run (item 0 always, as warmup); odd = the half the profile did not see")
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
    done = set()  # resume: skip (fmt, item) pairs already in --out; ("cost", item) for controller runs
    if Path(args.out).exists():
        done = {("cost" if r.get("controller") else r["fmt"], r["item_id"]) for r in map(json.loads, open(args.out))}
    controller = None
    if args.policy == "cost":
        profile, link_model, _ = ctl.load_profile(args.profile)
        if args.link == "given" and (args.bw_mbps, args.rtt_ms) not in link_model.fit:
            raise SystemExit(f"--link given: profile has no link fit for bw={args.bw_mbps}, rtt={args.rtt_ms}")
        link = ctl.OnlineLink() if args.link == "online" else link_model
        ref = {"path": args.profile, "sha256": ctl.file_sha256(args.profile)}  # analyze loads exactly this profile
        controller = ctl.Controller(profile, link, args.acc_tol, args.bw_mbps, args.rtt_ms, ref)
    keep = {"all": lambda i: True, "even": lambda i: i % 2 == 0, "odd": lambda i: i % 2 == 1}[args.parity]
    items = ((i, it) for i, it in islice(enumerate(load_gsm8k(split="test")), args.first, args.max_samples) if i == 0 or keep(i))
    with transport.connect(args.host, args.port) as sock, open(args.out, "a") as f:
        if controller is not None and args.link == "online":
            controller.t_probe = probe_link(sock, controller.link)
            print(f"probe {controller.t_probe * 1e3:.0f} ms: {controller.link.describe()}")
        for rec in run_sender(model, args, sock, items, done, controller):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            picked = f" (cost, n_ctx pred {rec['controller']['n_ctx_pred']})" if rec["controller"] else ""
            print(f"item {rec['item_id']} {rec['fmt']}{picked} {rec['payload_bytes'] / 1e6:.1f} MB  "
                  f"e2e {rec['t_e2e']:.1f}s (xfer {rec['t_xfer'] * 1000:.0f} ms)  correct={rec['correct']}")  # fmt: skip


if __name__ == "__main__":
    main()
