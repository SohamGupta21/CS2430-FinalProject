"""LatentMAS split across a TCP link: two agents, two machines.

sender  : Planner/Critic/Refiner -> message (latent KV or text) -> codec -> TCP;
          gets the Judger's reply, writes one JSONL record per item.
receiver: TCP -> codec -> Judger answers -> reply (answer + timings).

  uv run python -m kvnet.agent --role receiver --port 5555 --device mps
  uv run python -m kvnet.agent --role sender --host 127.0.0.1 --port 5555 --fmt kv_full --max_samples 5 --device mps

Several --fmt values run in one pass; formats that need the same sender reasoning share one generation
(e.g. --fmt chain_text chain_kv hands the Judger identical state two ways).

--transport fast (the default): fp16 KV formats (FAST_FMTS) go through kvnet.fastkv (one pinned buffer, sent from
memory, optional --stripes connections) after the codec's own position selection and RoPE re-rotation; quantized,
zstd and text formats keep the codec path, and so does --transport codec everywhere (every midterm result; the scripts
that reproduce those pass it). The receiver reads every frame with fastkv.recv_frame, which handles both. --pipeline
(auto: on CUDA) overlaps the GPU <-> host copies with the wire on each side that has it: the sender sends each layer
once copied (formats that ship the cache as is), the receiver copies each layer to the GPU as it lands. Rows record
the transport, stripes and pipelining each message used. --pipeline off on both hosts (the document scripts' PIPELINE=off)
leaves the plain striped low-copy path, kvnet.handoff_bench's "striped": on the final run's L40S it moved a 16k-token
Qwen3-1.7B cache at 16.7 Gbps over 8 streams against 8.8 pipelined (the sender waited 0.48 s on its per-layer copies),
a 1.25 s hand-off against 1.72, and won from ~4k tokens; on the T4 pipelining won (0.89 s against 1.31), on the L4 the
two tied. So auto stays the default, and the L40S's document runs can opt out.

--task longqa: kvnet.longqa's long-document QA instead of GSM8K (formats notes, doc_text, doc_kv, doc_kv_noinstr, and
GSM8K's lossy methods on the document's cache, doc_kv_int8 / doc_kv_int4 / doc_kv_topk): the sender reads a document
plus the question, the receiver gets only the question and the hand-off. --lq_subset picks the LongBench-E set
(multifieldqa_en_e, or the multi-passage hotpotqa_e / 2wikimqa_e); the receiver reads it from the header, and replies
report its confidence in the answer (rows: answer_logprob, answer_min_prob). Under --transport fast the lossy document
formats are built on the sender's GPU (a document's cache is ~30x a GSM8K one): fastkv.pack_quantized quantizes each
layer there into the pinned buffer (byte for byte the codec's kv_int8 / kv_int4 payload) and the receiver dequantizes
on its GPU; doc_kv_topk picks and re-rotates positions there (codec.select(device=None)). Neither is pipelined.

--policy cost: kvnet.controller picks one format per message instead, before the sender reasons, from the profile
(--profile), this question's exact KV length (--task longqa: the document's tokens, with a by-length profile), and the
link (--link online: probed at connect, then updated from every transfer; --link given: the profile's bwpass fit at
--bw_mbps/--rtt_ms). Its decision time counts in t_e2e. Options: --recv_load online|<factor> (receiver load, by-length
profiles; every reply but the run's first, a warmup, updates the estimate), --reprobe_s (re-probe the link when no
transfer has measured it for that long), --link_jump (restart the link estimate after a change), --choices (formats it
may pick). --parity splits like the profile fit (kvnet.controller.folds; for longqa, alternating within length buckets).
  uv run python -m kvnet.agent --role sender --policy cost --parity odd --max_samples 21 --out results/live.jsonl
--online_sender (with --recv_load online) also corrects each format's sender parts from its own messages
(kvnet.controller.OnlineLoad). --calibrate K, for a profile measured on other machines: at connect, before the first
real message, hand off K of the profile's own fit-half items in every format the controller may pick (after item 0, a
warmup), and rescale the profile's time parts to what they took (kvnet.controller.calibrated; quality stays the
profile's). Those rows go to --calib_out, not --out (a restart reuses them); every decision records the factors and
the calibration's seconds, which no row's t_e2e includes.

--schedule "n:bw_mbps:load,...": changing conditions, by message (scripts/longqa_dynamic.sh). The run's items after the
warmup (item 0, which runs under the first segment's conditions) take the segments in order; items past the schedule
are not run. Between messages, never inside one: the link with --netem on this host (its egress carries the payload;
the receiver's netem stays delay-only, so RTT holds at --rtt_ms), and the receiver's load with a control frame: the
receiver (--allow_load_control) starts or stops kvnet.gpu_load and replies once it is running. load: none or
prefill-loop (smoke: a tiny one, for loopback tests). Rows carry bw_mbps, load, segment and the schedule; the change itself is in no row's time.
"""

import argparse
import json
import subprocess
import sys
import time
from itertools import chain, islice
from pathlib import Path

import torch

from kvnet import codec, fastkv, grading, lm, longqa, records, transport  # noqa: F401  (lm puts LatentMAS on sys.path)
from kvnet import controller as ctl
from data import load_gsm8k
from methods import default_agents
from models import ModelWrapper
from prompts import build_agent_message_sequential_latent_mas as latent_prompt
from prompts import build_agent_messages_sequential_text_mas as text_prompt

*SENDERS, JUDGER = default_agents()  # Planner, Critic, Refiner | Judger
FAST_FMTS = ("kv_full", "kv_latent_only", "kv_topk", "chain_kv", *codec.DROP, "doc_kv", "doc_kv_noinstr")  # fp16 KV: fastkv under --transport fast
# documents' lossy methods: fastkv under --transport fast too, built on the cache's GPU (a document's cache is ~30x a
# GSM8K one): quantized (fastkv.pack_quantized: the codec's bytes) or top-k (codec.select on the GPU, then fastkv.pack)
DOC_QUANT = {f: codec.QUANT[codec.KV_ALIAS[f]] for f in codec.DOC_LOSSY if codec.KV_ALIAS[f] in codec.QUANT}
ON_DEVICE = tuple(f for f in codec.DOC_LOSSY if f not in DOC_QUANT)


sync = fastkv.sync  # wait for the device's queued work (CUDA, MPS) before reading a clock


def tokenize(model, messages):
    prompt = model.render_chat(messages, add_generation_prompt=True)
    enc = model.tokenizer([prompt], return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"].to(model.device), enc["attention_mask"].to(model.device)


def sender_mode(fmt):
    """Which sender reasoning a format ships: written text (text_mas), latent steps (latent_mas), KV-of-text, or for
    --task longqa the read document (doc_*) or notes written about it."""
    if fmt in ("doc_text", "doc_kv", "doc_kv_noinstr", *codec.DOC_LOSSY):
        return "doc"
    if fmt == "notes":
        return "notes"
    return "text" if fmt == "text" else "chain" if fmt.startswith("chain_") else "latent"


@torch.no_grad()
def chain_message(model, args, question):
    """KV-of-text: Planner/Critic/Refiner write text, but into one shared cache (latent_mas prompts and cache
    layout, decoded text instead of latent steps). Returns (ids, cache) with cache = KV of exactly ids, so the
    KV is a free by-product of writing: chain_kv ships it, chain_text makes the Judger rebuild it from ids."""
    ids_all, past = [], None
    for agent in SENDERS:
        ids, _ = tokenize(model, latent_prompt(agent.role, question, "", "latent_mas", args))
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


@torch.no_grad()
def doc_message(model, args, item, mode):
    """--task longqa sender: read the document, i.e. prefill instruction + document + question. doc: returns (ids, cache,
    [instruction length]), the cache a by-product of reading; notes: goes on to write notes and returns them."""
    ids, instr = longqa.sender_ids(model.tokenizer, item, notes=mode == "notes", subset=args.lq_subset)
    ids = ids.to(model.device)
    if mode == "notes":
        return longqa.generate(model, ids, None, args.notes_tokens)
    return ids, prefill(model, ids), [instr]


def latent_prompt_lens(model, args, question):
    """Each sender agent's prompt length (Planner, Critic, Refiner): in the latent cache, agent i spans [prompt_i]
    [latent_steps positions] (generate_latent_batch adds exactly that). codec's kv_drop_* formats need these."""
    return [tokenize(model, latent_prompt(a.role, question, "", "latent_mas", args))[0].shape[-1] for a in SENDERS]


def latent_ctx_len(model, args, question):
    """Length of the cache a latent format ships for this question. The controller needs it before the sender reasons."""
    return sum(latent_prompt_lens(model, args, question)) + len(SENDERS) * args.latent_steps


def ctx_len(model, args, item):
    """The context length the controller is told (kvnet.controller.ctx_tokens fits profiles on the same quantity):
    the document's tokens for --task longqa, else the latent cache's length."""
    return item["doc_tokens"] if args.task == "longqa" else latent_ctx_len(model, args, item["question"])


def pipeline_on(args):
    """--pipeline auto: on for CUDA, the only device where the copies run asynchronously next to the socket."""
    return args.pipeline == "on" or (args.pipeline == "auto" and str(args.device).startswith("cuda"))


class Wire:
    """Sender side of the link (see the module doc). send() returns (header, payload bytes, t_encode, t_xfer, path) with
    path = (transport, stripes, pipelined) actually used; probe() sends n bytes through the same path the messages take."""

    def __init__(self, sock, args):
        self.sock, self.args, self.fast = sock, args, args.transport == "fast"
        self.pool = fastkv.HostPool() if self.fast else None
        self.data = None  # stripe connections, opened on the first fast frame (the receiver accepts them then)
        self.rope_theta = None  # model.config.rope_theta, for formats that drop positions (run_sender sets it)

    def _stripes(self):
        if self.data is None:
            self.data = fastkv.connect_stripes(self.args.host, self.args.port, self.args.stripes)
        return self.data

    def send(self, msg, fmt, extra, prompt_lens=None, seed=0):
        """-> (header, payload bytes, t_encode, t_xfer, (transport, stripes, pipelined))"""
        a = self.args
        if self.fast and (fmt in FAST_FMTS or fmt in codec.DOC_LOSSY):
            t0 = time.perf_counter()
            ready = None
            if fmt in ("kv_full", "chain_kv", "doc_kv"):  # the cache as is: GPU layers straight into the pinned buffer
                if pipeline_on(a):  # each layer sent once its copy lands (CUDA; elsewhere this is pack, ready None)
                    header, buf, _, ready = fastkv.pack_pipelined(msg, self.pool)
                else:
                    header, buf, _ = fastkv.pack(msg, self.pool)
            elif fmt in DOC_QUANT:  # quantized where the cache is, into the pinned buffer (the codec's payload bytes)
                header, buf, _ = fastkv.pack_quantized(msg, self.pool, *DOC_QUANT[fmt])
            else:  # the codec's position selection and re-rotation (on the host; ON_DEVICE: the cache's GPU), then the buffer
                dev = None if fmt in ON_DEVICE else "cpu"  # None: the cache's own device
                kv = codec.select(msg, fmt, a.latent_steps, a.keep_ratio, self.rope_theta, prompt_lens, seed, dev)
                header, buf, _ = fastkv.pack(tuple((kv[i, 0], kv[i, 1]) for i in range(kv.shape[0])), self.pool)
            t_encode = time.perf_counter() - t0
            data = self._stripes()
            t_xfer = fastkv.send(self.sock, data, {**header, **extra, "wire_fmt": fmt}, buf, ready)
            return header, header["nbytes"], t_encode, t_xfer, ("fast", max(1, len(data)), ready is not None)
        header, payload, t_encode = codec.encode(msg, fmt, a.latent_steps, a.keep_ratio, self.rope_theta, prompt_lens, seed)
        return header, len(payload), t_encode, transport.send(self.sock, {**header, **extra}, payload), ("codec", 1, False)

    def control(self, load):
        """--schedule: ask the receiver to change its load; its reply (after any stressor is running)."""
        transport.send(self.sock, {"fmt": "control", "load": load}, b"")
        return transport.recv(self.sock)[0]

    def probe(self, nbytes):
        if self.fast and nbytes:  # a kv_fast frame the receiver only acks; contents irrelevant
            header = {"fmt": "kv_fast", "shape": [1, 1, 1, 1, 1, nbytes // 2], "dtype": "float16", "nbytes": nbytes, "probe": True}
            return fastkv.send(self.sock, self._stripes(), header, self.pool.get(nbytes))
        return transport.send(self.sock, {"fmt": "probe"}, bytes(nbytes))

    def close(self):
        for s in self.data or []:
            s.close()


def sender_message(model, args, question, fmt, item=None):
    """Planner/Critic/Refiner. Returns context str (text), DynamicCache (kv_*) or (ids, DynamicCache) (chain_*); with
    --task longqa (item = the document item), notes str or (ids, DynamicCache, layout) (doc_*)."""
    if sender_mode(fmt) in ("doc", "notes"):
        return doc_message(model, args, item, sender_mode(fmt))
    if sender_mode(fmt) == "chain":
        return chain_message(model, args, question)
    if fmt == "text":
        context = ""
        for agent in SENDERS:
            ids, mask = tokenize(model, text_prompt(agent.role, question, context, "text_mas", args))
            out, _ = model.generate_text_batch(
                ids, mask, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p
            )
            context += f"[{agent.name}]:\n{out[0].strip()}\n\n"
        return context
    past = None
    for agent in SENDERS:
        ids, mask = tokenize(model, latent_prompt(agent.role, question, "", "latent_mas", args))
        past = model.generate_latent_batch(ids, attention_mask=mask, latent_steps=args.latent_steps, past_key_values=past)
    return past


def judge(model, args, question, msg, seed=None):
    """The Judger's answer. It samples (temperature, top_p: LatentMAS's GSM8K setting), seeded per message with the
    sender's --seed (it comes in the header), so a run is reproducible and another seed is another draw."""
    if isinstance(msg, str):
        ids, mask = tokenize(model, text_prompt("judger", question, msg, "text_mas", args))
        past = None
    else:
        ids, mask = tokenize(model, latent_prompt("judger", question, "", "latent_mas", args))
        past = msg
    torch.manual_seed(args.seed if seed is None else seed)  # judger samples (upstream hardcodes do_sample=True)
    out, _ = model.generate_text_batch(
        ids, mask, max_new_tokens=args.judge_tokens, temperature=args.temperature, top_p=args.top_p, past_key_values=past
    )
    return out[0].strip()


STRESSORS = {  # --schedule load label -> kvnet.gpu_load arguments
    "prefill-loop": [],  # its defaults: the midterm's stressor (2048-token prefill + 128-token decode, in a loop)
    "smoke": ["--prompt_tokens", "32", "--decode_tokens", "4", "--report_s", "1"],  # loopback tests on a CPU
}


class Stressor:
    """Receiver side of --schedule's load changes: kvnet.gpu_load next to this receiver, started or stopped on a control
    frame. Only with --allow_load_control, and only the commands in STRESSORS: a frame names a label, never a command.
    set() replies once the stressor has reported throughput (it has loaded and is running), so the next message is
    measured under load; it is stopped when the sender's connection ends."""

    def __init__(self, args):
        self.args, self.proc, self.label = args, None, "none"

    def set(self, label, timeout_s=600):
        a = self.args
        if not a.allow_load_control:
            return {"ok": False, "error": "this receiver was started without --allow_load_control"}
        if label != "none" and label not in STRESSORS:
            return {"ok": False, "error": f"unknown load {label!r}; have none, {', '.join(STRESSORS)}"}
        t0 = time.perf_counter()
        if label != self.label:
            self.stop()
            if label != "none":
                out = Path(a.stress_out)
                out.parent.mkdir(parents=True, exist_ok=True)
                n0 = self._lines(out)
                cmd = [sys.executable, "-m", "kvnet.gpu_load", *STRESSORS[label], "--out", str(out),
                       "--model_name", a.model_name, "--device", a.device, "--dtype", a.dtype]  # fmt: skip
                with open(out.with_suffix(".log"), "a") as log:
                    self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                while self._lines(out) <= n0:  # its first throughput report: loaded and running
                    if self.proc.poll() is not None or time.perf_counter() - t0 > timeout_s:
                        self.stop()
                        return {"ok": False, "error": f"kvnet.gpu_load did not start; see {out.with_suffix('.log')}"}
                    time.sleep(1)
            self.label = label
        return {"ok": True, "load": label, "t_change": time.perf_counter() - t0}

    @staticmethod
    def _lines(path):
        return sum(1 for _ in open(path)) if path.exists() else 0

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        self.label = "none"


def serve(model, args, srv):
    """Receiver loop: one connection, one reply per message, until the sender closes. fastkv.recv_frame reads codec
    frames exactly as transport.recv does and kv_fast frames into a reusable buffer (striped ones over the sender's
    data connections, accepted from srv on first use). Control frames (--schedule) change the receiver's load."""
    conn, _ = srv.accept()
    transport.keepalive(conn)
    pool, stripes = fastkv.HostPool(), fastkv.Stripes(srv)
    stressor = Stressor(args)
    with conn:
        try:
            while True:
                msg = payload = None  # the previous message's cache is free before the next one arrives (GPU peak: one)
                try:
                    header, payload = fastkv.recv_frame(conn, pool, stripes, model.device if pipeline_on(args) else None)
                except ConnectionError:
                    return
                if header.get("fmt") == "probe" or header.get("probe"):  # link probe: recv_frame's ack is the reply
                    continue
                if header.get("fmt") == "control":
                    transport.send(conn, stressor.set(header.get("load", "none")), b"")
                    continue
                pipelined = isinstance(payload, fastkv.Upload)
                oom = None
                try:
                    if header["fmt"] == "kv_fast":
                        msg, t_decode = fastkv.unpack(header, payload, model.device)
                    else:
                        msg, t_decode = codec.decode(header, payload, model.device)
                    t0 = time.perf_counter()
                    if header.get("wire_fmt", header["fmt"]) in codec.IDS:  # chain_text, doc_text: rebuild the cache
                        msg = prefill(model, msg)
                        sync(model.device)
                    t_prefill = time.perf_counter() - t0
                    conf = None
                    if header.get("task") == "longqa":
                        answer, conf = longqa.solve(model, header["question"], msg, header.get("max_new_tokens", 64),
                                                    header.get("lq_subset", longqa.SUBSET))  # fmt: skip
                    else:
                        answer = judge(model, args, header["question"], msg, header.get("seed", args.seed))
                    sync(model.device)
                    t_recv_gen = time.perf_counter() - t0
                    cap = header.get("max_new_tokens", 64) if header.get("task") == "longqa" else args.judge_tokens
                    reply = {"answer": answer, "t_decode": t_decode, "t_recv_prefill": t_prefill, "t_recv_gen": t_recv_gen,
                             "pipelined": pipelined, "answer_cap": cap,
                             "n_answer_tokens": len(model.tokenizer(answer, add_special_tokens=False).input_ids),
                             **({"answer_logprob": conf["mean_logprob"], "answer_min_prob": conf["min_prob"]} if conf else {})}  # fmt: skip
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # e.g. a 16k-token document next to kvnet.gpu_load
                    text = str(e)
                    if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in text.lower() and "ALLOC_FAILED" not in text:
                        raise  # a real error, not memory: let it surface
                    oom = text.split("\n")[0][:200]  # the message is lost, not the run; the sender records it and moves on
                if oom is not None:  # out of the except block, so its traceback no longer holds the failed tensors
                    msg = payload = None
                    torch.cuda.empty_cache()
                    reply = {"oom": True, "error": oom, "pipelined": pipelined}
                transport.send(conn, reply, b"")
        finally:
            stripes.close()
            stressor.stop()


def parse_schedule(spec):
    """--schedule 'n:bw_mbps:load,...' -> [(n_messages, bw Mbps, load label)]; bw 0 = unshaped (netem delay only)."""
    segs = []
    for part in spec.split(","):
        n, bw, load = part.split(":")
        if int(n) < 1 or float(bw) < 0 or (load != "none" and load not in STRESSORS):
            raise ValueError(f"bad --schedule segment {part!r}: want n >= 1, bw >= 0, load none or one of {list(STRESSORS)}")
        segs.append((int(n), float(bw), load))
    return segs


class Conditions:
    """Sender side of --schedule (module doc): at(position) puts the link and the receiver's load where that message's
    segment says, if they are not there already, and returns the fields its rows get. position -1 = the warmup."""

    def __init__(self, spec, args, wire):
        self.spec, self.segs, self.args, self.wire = spec, parse_schedule(spec), args, wire
        self.total = sum(n for n, _, _ in self.segs)
        self.bw, self.load = None, "none"  # a fresh receiver runs unloaded
        self.t_change = 0.0  # seconds spent changing conditions (between messages, in no row)

    def at(self, pos):
        k, left = 0, max(pos, 0)
        while left >= self.segs[k][0]:
            left -= self.segs[k][0]
            k += 1
        _, bw, load = self.segs[k]
        t0 = time.perf_counter()
        if bw != self.bw:
            subprocess.run([self.args.netem, f"{bw:g}", f"{self.args.rtt_ms:g}"], check=True, capture_output=True)
            self.bw = bw
        if load != self.load:
            reply = self.wire.control(load)
            if not reply.get("ok"):
                raise RuntimeError(f"receiver refused load {load!r}: {reply.get('error')}")
            self.load = load
        self.t_change += time.perf_counter() - t0
        return {"bw_mbps": bw, "segment": k, "schedule": self.spec, **({"load": load} if load != "none" else {})}


def run_sender(model, args, sock, items, done=frozenset(), controller=None, conditions=None, rewarm=False):
    """Yields one record per (item, fmt) (the shared JSONL contract), skipping (fmt, item) pairs in `done`.
    Formats with the same sender_mode share one generation (and its t_sender_gen). With a controller, each item gets
    the one format it picks ("cost" in `done` marks finished items), and every transfer updates its link estimate (every
    reply but the run's first, a warmup, its load estimate). With --reprobe_s, a stale link estimate is re-probed before
    the choice, and the probe counts in that message's t_decide. conditions(i) (--schedule): set the link and load for
    item i before anything of it runs; returns fields for its rows. rewarm (a restart: item 0 is in `done`): item 0 runs
    again, as the warmup, and only its rows not in `done` are yielded.
    sock: a Wire, or a connected socket (wrapped in one built from args.transport)."""
    wire = sock if isinstance(sock, Wire) else Wire(sock, args)
    wire.rope_theta = model.model.config.rope_theta
    first = True
    for i, item in items:
        decision = None
        again = rewarm and i == 0  # after a restart the warmup runs again (main does not record it twice)
        if controller is not None:
            if ("cost", i) in done and not again:
                continue
            cond = conditions(i) if conditions else {}
            t0 = time.perf_counter()
            t_reprobe = controller.reprobe(wire, getattr(args, "reprobe_s", 0))
            fmt, decision = controller.choose(ctx_len(model, args, item))
            decision["t_decide"] = time.perf_counter() - t0  # tokenizing the prompts (GSM8K), any re-probe, the choice
            if t_reprobe is not None:
                decision["t_reprobe"] = t_reprobe
            groups = {sender_mode(fmt): [fmt]}
        else:
            groups = {}
            for f in args.fmt:
                if (f, i) not in done or again:
                    groups.setdefault(sender_mode(f), []).append(f)
            if not groups:
                continue
            cond = conditions(i) if conditions else {}
        for fmts in groups.values():
            msg = None  # the previous message's cache is free before the next is built (GPU peak: one, as the receiver;
            # two 4B caches of a 15k-token document do not fit a T4 next to the weights: the smoke run's docs_long_4b)
            torch.manual_seed(args.seed)
            t0 = time.perf_counter()
            msg = sender_message(model, args, item["question"], fmts[0], item)
            sync(model.device)
            t_sender_gen = time.perf_counter() - t0
            for fmt in fmts:
                rec = send_one(model, args, wire, i, item, fmt, msg, t_sender_gen, decision)
                if cond:
                    rec.pop("load", None)  # the segment's load replaces --load_label
                    rec |= cond
                if controller is not None:
                    controller.observe(rec["payload_bytes"], rec["t_xfer"], None if first or rec.get("oom") else rec)
                first = False
                if again and ("cost" if controller is not None else fmt, i) in done:
                    print(f"item 0 {fmt}: warmup again after a restart (recorded before, not again)")
                    continue
                yield rec


def calibrate(model, args, wire, controller, data, fold):
    """--calibrate K: hand off K fit-half items (kvnet.controller.calibration_items, items --first..--max_samples) in
    every format the controller may pick, item 0 first in each as a warmup, through the ordinary fixed path; rescale the
    controller's profile by them (kvnet.controller.calibrated). Returns the record every decision then carries (None
    when the controller may pick only one format: nothing to choose between): the factors, and its cost two ways,
    t_items (the K items' hand-offs, a shared reasoning once: what kvnet.dynsim.calibration_time charges) and t_calib
    (wall clock in this process, warmup included; less after a restart). A --calib_out that already has every row (an
    earlier run of the same session, scripts/session.sh) is reused as it is, without a hand-off or warmup: reused is
    true, t_calib ~0, and the analysis charges the calibration once."""
    allowed = controller.profile.allowed(controller.acc_tol, controller.choices)
    if len(allowed) < 2:
        return None
    longqa_task = args.task == "longqa"
    n = min(args.max_samples, len(data)) if longqa_task else args.max_samples
    # from --first (GSM8K's held-out runs: 101; the T4 profile measured 101-200, and kvnet.simgrid replays its first fit
    # items, 102 and 104), never item 0 (the warmup)
    fit = [(i, data[i]["doc_tokens"] if longqa_task else None) for i in range(max(1, args.first), n) if fold(i) == 0]
    ids = ctl.calibration_items(fit, args.calibrate)
    src = data if longqa_task else list(islice(load_gsm8k(split="test"), max(ids) + 1))
    out = args.calib_out or str(Path(args.out).with_suffix(".calib.jsonl"))
    rows = records.read(out) if Path(out).exists() else []  # a restart: only what is missing runs
    done = {(r["fmt"], r["item_id"]) for r in rows}
    cargs = argparse.Namespace(**{**vars(args), "fmt": list(allowed), "policy": "fixed"})
    t0 = time.perf_counter()
    reused = all((f, i) in done for f in allowed for i in ids)
    if not reused:
        with records.open_append(out) as f:
            for rec in run_sender(model, cargs, wire, [(i, src[i]) for i in (0, *ids)], done, rewarm=any(i == 0 for _, i in done)):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                rows.append(rec)
    measured = [r for r in rows if r["item_id"] in ids and r["fmt"] in allowed and not r.get("oom")]
    controller.profile, factors = ctl.calibrated(controller.profile, measured)
    reads = {(r["item_id"], sender_mode(r["fmt"])): r["t_sender_gen"] for r in measured}  # one per shared generation
    controller.calibration = {"factors": factors, "items": ids, "fmts": list(allowed), "rows": len(measured),
                              "t_items": sum(r["t_e2e"] - r["t_sender_gen"] for r in measured) + sum(reads.values()),
                              "t_calib": time.perf_counter() - t0, "out": out, "reused": reused}  # fmt: skip
    return controller.calibration


def send_one(model, args, wire, i, item, fmt, msg, t_sender_gen, decision=None):
    base = fmt.removesuffix("+zstd")
    lens = latent_prompt_lens(model, args, item["question"]) if base in codec.DROP else None
    if isinstance(msg, tuple):  # chain_* / doc_*: (ids, cache[, layout]); *_text ships the ids, the rest the cache
        lens = msg[2] if len(msg) > 2 else lens
        n_ctx, msg = msg[0].shape[-1], msg[0] if fmt in codec.IDS else msg[1]
    else:
        n_ctx = len(model.tokenizer(msg).input_ids) if isinstance(msg, str) else msg.get_seq_length()
    extra = {"question": item["question"], "seed": args.seed}  # the receiver's Judger samples with this seed
    if args.task == "longqa":
        extra |= {"task": "longqa", "max_new_tokens": args.answer_tokens, "lq_subset": args.lq_subset}
    drop = {}
    if base in codec.DROP:  # which agents' blocks lost positions; the random controls' seed
        seed = args.seed * 1_000_003 + i
        drop = {"dropped_by_agent": codec.drop_counts(base, n_ctx, lens, args.latent_steps, seed),
                **({"drop_seed": seed} if base in codec.RANDOM_DROP else {})}  # fmt: skip
    header, nbytes, t_encode, t_xfer, (path, stripes, piped) = wire.send(msg, fmt, extra, lens, drop.get("drop_seed", 0))
    reply = transport.recv(wire.sock)[0]
    row = {"item_id": i, "task": args.task, "model": args.model_name, "gpu": getattr(args, "gpu", None), "ts": round(time.time(), 3),
           "fmt": fmt, "seed": args.seed, "bw_mbps": args.bw_mbps, "rtt_ms": args.rtt_ms, "n_ctx_tokens": n_ctx,
           "payload_bytes": nbytes, "transport": path, "stripes": stripes, "t_encode": t_encode, "t_xfer": t_xfer,
           "controller": decision, **({"load": args.load_label} if getattr(args, "load_label", None) else {})}  # fmt: skip
    if reply.get("oom"):  # the receiver ran out of GPU memory on this message: no answer or receiver timings
        doc = {"doc_tokens": item["doc_tokens"], "lb_id": item["lb_id"], "lq_subset": args.lq_subset} if args.task == "longqa" else {}
        return {**row, "oom": True, "error": reply.get("error"), **doc}
    if args.task == "longqa":  # LongBench scoring; n_ctx_tokens = what was shipped (after any drop)
        f1, em = longqa.score(reply["answer"], item["answers"])
        row["n_ctx_tokens"] = header["shape"][-2] if "shape" in header else n_ctx
        grade = {"correct": em == 1.0, "f1": f1, "em": em, "pred": reply["answer"], "gold": item["answers"],
                 "doc_tokens": item["doc_tokens"], "lb_id": item["lb_id"], "lq_subset": args.lq_subset,
                 "answer_logprob": reply.get("answer_logprob"), "answer_min_prob": reply.get("answer_min_prob")}  # fmt: skip
    else:
        pred, correct, exact = grading.grade(reply["answer"], item["gold"])  # numbers compared (kvnet.grading)
        grade = {"correct": correct, "correct_exact": exact, "pred": pred, "gold": item["gold"]}
    t_decide = decision["t_decide"] if decision else 0.0
    return {
        **row, "keep_ratio": args.keep_ratio, "latent_steps": args.latent_steps,
        "pipeline": {"send": piped, "recv": bool(reply.get("pipelined"))} if path == "fast" else None,
        "kv_positions": header["shape"][-2] if "shape" in header else None,  # shipped: n_ctx_tokens minus dropped
        "t_decide": t_decide, "t_sender_gen": t_sender_gen,
        "t_decode": reply["t_decode"], "t_recv_prefill": reply["t_recv_prefill"], "t_recv_gen": reply["t_recv_gen"],
        "n_answer_tokens": reply.get("n_answer_tokens"), "answer_cap": reply.get("answer_cap"),
        "t_e2e": t_decide + t_sender_gen + t_encode + t_xfer + reply["t_decode"] + reply["t_recv_gen"],
        **grade, "answer": reply["answer"], **drop,
    }  # fmt: skip


# run in their native bfloat16, not float16: fp16's narrower range is a risk for the larger model, and the only GPU that
# runs it (the L40S) computes bf16 natively. Smaller models stay fp16, which every GPU here runs at full speed.
BF16_MODELS = {"Qwen/Qwen3-8B"}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["sender", "receiver"], required=True)
    p.add_argument("--host", default="127.0.0.1", help="sender: receiver address")
    p.add_argument("--bind", default="127.0.0.1", help="receiver: use 0.0.0.0 on AWS (security group limits peers)")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--fmt", nargs="+", choices=codec.FORMATS, default=["kv_full"], help="one or more; see module doc")
    p.add_argument("--transport", choices=["codec", "fast"], default="fast",
                   help="fast: fp16 KV formats through kvnet.fastkv (see module doc); codec: every format through the codec "
                        "(the midterm's path)")  # fmt: skip
    p.add_argument("--pipeline", choices=["auto", "on", "off"], default="auto",
                   help="fast: overlap GPU <-> host copies with the wire, on this side (auto: on when --device is CUDA)")
    p.add_argument("--stripes", type=int, default=1, help="fast: TCP connections per KV message (1 = the control socket)")
    p.add_argument("--policy", choices=["fixed", "cost"], default="fixed",
                   help="fixed: every --fmt; cost: kvnet.controller picks one format per message (uses --profile)")
    p.add_argument("--profile", default="profiles/qwen3-1.7b_t4.json", help="cost: python -m kvnet.controller fit output")
    p.add_argument("--acc_tol", type=float, default=0.2, help="cost: allow formats within this of the best profiled accuracy")
    p.add_argument("--link", choices=["online", "given"], default="online",
                   help="cost: estimate the link from own transfers, or use the profile's bwpass fit at --bw_mbps/--rtt_ms")
    p.add_argument("--recv_load", default="none",
                   help="cost, by-length profiles: receiver load factor; none (as profiled), online (estimated from the "
                        "replies), or a number (given slowdown)")  # fmt: skip
    p.add_argument("--explore", type=int, default=20,
                   help="--recv_load online: after this many messages without a re-prefill, pick the fastest re-prefilling "
                        "format once if it is predicted within --explore_gap of the choice, to refresh that estimate (0 = never)")
    p.add_argument("--explore_gap", type=float, default=0.25)
    p.add_argument("--online_sender", action="store_true",
                   help="--recv_load online: also correct each format's sender parts from its own messages (see module doc)")
    p.add_argument("--calibrate", type=int, default=0,
                   help="cost: at connect, hand off this many fit-half items in every allowed format and rescale the "
                        "profile's times to them (kvnet.controller.CALIBRATE: 2; 0 = off; see module doc)")
    p.add_argument("--calib_out", default=None, help="--calibrate: its rows (default: --out with .calib.jsonl)")
    p.add_argument("--reprobe_s", type=float, default=0.0,
                   help="cost, --link online: re-probe when no transfer has measured goodput for this many seconds (0: never)")
    p.add_argument("--link_jump", type=float, default=0.0,
                   help="cost, --link online: a goodput sample this many times off the estimate replaces it (0: EWMA only)")
    p.add_argument("--choices", nargs="+", default=None, help="cost: formats the controller may pick (default: all profiled)")
    p.add_argument("--parity", choices=["all", "even", "odd"], default="all",
                   help="items to run (item 0 always, as warmup); odd = the half the profile did not see "
                        "(kvnet.controller.folds: item parity for GSM8K, alternating within length buckets for longqa)")  # fmt: skip
    p.add_argument("--task", choices=["gsm8k", "longqa"], default="gsm8k", help="longqa: kvnet.longqa (formats notes, doc_*)")
    p.add_argument("--doc_tokens", type=int, nargs=2, default=[1000, 16000], help="longqa: document length range, tokens")
    p.add_argument("--notes_tokens", type=int, default=256, help="longqa notes: tokens the sender may write")
    p.add_argument("--lq_subset", choices=list(longqa.SUBSETS), default=longqa.SUBSET,
                   help="longqa: the LongBench-E set (multi-passage: hotpotqa_e, 2wikimqa_e)")
    p.add_argument("--answer_tokens", type=int, default=None, help="longqa: receiver answer cap (default: LongBench's for the set)")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None,
                   help="default on CUDA: float16 (a T4 emulates bf16: 7x slower prefill), except bfloat16 for the models "
                        "in BF16_MODELS; float32 elsewhere")
    p.add_argument("--max_samples", type=int, default=5, help="run GSM8K test items [--first, --max_samples)")
    p.add_argument("--first", type=int, default=0, help="first item id; splits one pass across machines")
    p.add_argument("--warmup", action="store_true", help="with --first > 0: run item 0 first (analysis drops it as warmup)")
    p.add_argument("--max_new_tokens", type=int, default=2048, help="each sender agent's writing cap (LatentMAS's GSM8K setting)")
    p.add_argument("--judge_tokens", type=int, default=4096,
                   help="the GSM8K Judger's answer cap: above LatentMAS's 2048, at which the midterm's Judger left 2-10%% of "
                        "answers unfinished, more for some formats than others (512 truncates its thinking)")
    p.add_argument("--latent_steps", type=int, default=10)
    p.add_argument("--keep_ratio", type=float, default=0.25, help="kv_topk: fraction of positions kept")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42,
                   help="sender generation and (sent in each header) the receiver's Judger sampling; another seed = another draw")
    p.add_argument("--bw_mbps", type=float, default=None, help="label only; set the link with scripts/netem.sh")
    p.add_argument("--rtt_ms", type=float, default=None, help="label only")
    p.add_argument("--load_label", default=None, help="label only: what loads the receiver (e.g. prefill-loop for kvnet.gpu_load); rows get it as load")
    p.add_argument("--schedule", default=None,
                   help="sender: n:bw_mbps:load,... changing link and receiver load by message, e.g. 14:3000:prefill-loop (load: none or a stressor; module doc; needs --rtt_ms). kvnet.dynsim's simulated schedules use Gbps and load factors instead")
    p.add_argument("--netem", default="scripts/netem.sh", help="sender, --schedule: the script that shapes this host's link")
    p.add_argument("--allow_load_control", action="store_true",
                   help="receiver: accept --schedule's control frames (start/stop kvnet.gpu_load next to this receiver)")
    p.add_argument("--stress_out", default="results/stress_dynamic.jsonl", help="receiver: the stressor's throughput log")
    p.add_argument("--out", default="results/run.jsonl")
    args = p.parse_args(argv)
    if args.dtype is None:
        args.dtype = ("bfloat16" if args.model_name in BF16_MODELS else "float16") if args.device.startswith("cuda") else "float32"
    if (args.calibrate or args.online_sender) and args.policy != "cost":
        p.error("--calibrate and --online_sender need --policy cost")
    if args.online_sender and args.recv_load != "online":
        p.error("--online_sender needs --recv_load online")
    args.answer_tokens = args.answer_tokens or longqa.SUBSETS[args.lq_subset]["answer_tokens"]  # 64 single-doc, 32 multi
    # fields LatentMAS prompts/methods read
    args.prompt, args.text_mas_context_length, args.latent_space_realign = "sequential", -1, False
    args.think = False  # LatentMAS's methods read it (the parity test runs them); these agents never add <think>
    return args


def load_model(args):
    model = ModelWrapper(args.model_name, torch.device(args.device), args=args)  # upstream: bf16 on CUDA
    model.model.to(getattr(torch, args.dtype))
    return model


def main():
    args = parse_args()
    model = load_model(args)
    args.gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else args.device  # rows say which hardware
    if args.role == "receiver":
        srv = transport.listen(args.port, args.bind)
        while True:  # one sender connection at a time; Ctrl-C to stop
            serve(model, args, srv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    done, prior = set(), []  # resume: skip (fmt, item) pairs already in --out; ("cost", item) for controller runs
    if Path(args.out).exists():
        prior = records.read(args.out)
        done = {("cost" if r.get("controller") else r["fmt"], r["item_id"]) for r in prior}
        mine = {"model": args.model_name, "task": args.task, "seed": args.seed}  # rows from before a field existed match
        if clash := {k: sorted({str(r[k]) for r in prior if k in r and r[k] != v}) for k, v in mine.items() if any(k in r and r[k] != v for r in prior)}:
            raise SystemExit(f"--out {args.out} has rows from another run ({clash}); resuming would mix them: use another --out")
    rewarm = any(i == 0 for _, i in done)  # a restart: item 0 runs again as the warmup, not recorded twice
    controller = None
    if args.policy == "cost":
        profile, link_model, meta = ctl.load_profile(args.profile)
        if meta.get("model") and meta["model"] != args.model_name:
            raise SystemExit(f"--profile {args.profile} was fit on {meta['model']}, not --model_name {args.model_name}")
        if args.link == "given" and (args.bw_mbps, args.rtt_ms) not in link_model.fit:
            raise SystemExit(f"--link given: profile has no link fit for bw={args.bw_mbps}, rtt={args.rtt_ms}")
        task_fmts = set(codec.DOC) if args.task == "longqa" else set(codec.FORMATS) - set(codec.DOC)
        if foreign := sorted(f for f in (args.choices or profile.fmts) if f not in task_fmts or f not in profile.fmts):
            raise SystemExit(f"--policy cost: {foreign} not in both the profile and --task {args.task}'s formats (--profile, --choices)")
        if args.recv_load != "none" and not any(p.parts for p in profile.fmts.values()):
            raise SystemExit("--recv_load needs a by-length profile (python -m kvnet.controller fit on --task longqa records)")
        if args.calibrate and not all(p.parts for p in profile.fmts.values()):
            raise SystemExit("--calibrate needs time parts for every format (python -m kvnet.controller fit --deg 0 for GSM8K)")
        link = ctl.OnlineLink(jump=args.link_jump or None) if args.link == "online" else link_model
        online = args.recv_load == "online"
        load = ctl.OnlineLoad(sender=args.online_sender) if online else None if args.recv_load == "none" else float(args.recv_load)
        ref = {"path": args.profile, "sha256": ctl.file_sha256(args.profile)}  # analyze loads exactly this profile
        controller = ctl.Controller(profile, link, args.acc_tol, args.bw_mbps, args.rtt_ms, ref, load, args.choices,
                                    args.explore, args.explore_gap)
    data = longqa.load(model.tokenizer, *args.doc_tokens, subset=args.lq_subset) if args.task == "longqa" else load_gsm8k(split="test")
    if args.task == "longqa" and prior:  # resuming: item ids must still name the same documents (--doc_tokens, --lq_subset)
        moved = [r["item_id"] for r in prior if r.get("lb_id") and (r["item_id"] >= len(data) or data[r["item_id"]]["lb_id"] != r["lb_id"])]
        if moved:
            raise SystemExit(f"{args.out}: items {moved[:5]} name other documents now (was --doc_tokens or --lq_subset changed?); "
                             "use a new --out, or the settings that wrote it")  # fmt: skip
    if args.task == "longqa":  # a list; GSM8K's loader is a generator, and its folds are item parity
        fold = ctl.folds([(i, it["doc_tokens"]) for i, it in enumerate(data)]).__getitem__
    else:
        fold = lambda i: i % 2  # noqa: E731
    keep = {"all": lambda i: True, "even": lambda i: fold(i) == 0, "odd": lambda i: fold(i) == 1}[args.parity]
    items = ((i, it) for i, it in islice(enumerate(data), args.first, args.max_samples) if i == 0 or keep(i))
    if args.warmup and args.first > 0:  # item 0 first, as in a pass from 0: its cold run (CUDA init, allocator) is dropped
        first = data[0] if args.task == "longqa" else next(iter(load_gsm8k(split="test")))
        items = chain([(0, first)], items)
    if args.schedule and args.rtt_ms is None:
        raise SystemExit("--schedule needs --rtt_ms (netem keeps that RTT while the rate changes)")
    pos = {}
    if args.schedule:  # positions after the warmup; items past the schedule's end are not run
        items = list(items)
        pos = {i: k for k, i in enumerate(i for i, _ in items if i != 0)}
        total = sum(n for n, _, _ in parse_schedule(args.schedule))
        if len(pos) < total:
            print(f"--schedule: {total} messages, only {len(pos)} items (raise --max_samples); the last segment runs short")
        items = [(i, it) for i, it in items if pos.get(i, -1) < total]
    with transport.connect(args.host, args.port) as sock, records.open_append(args.out) as f:
        wire = Wire(sock, args)
        cond = Conditions(args.schedule, args, wire) if args.schedule else None
        if cond:  # the first segment's conditions before anything is measured, the connect probe included
            cond.at(-1)
        if controller is not None and args.link == "online":
            controller.t_probe = ctl.probe_link(wire, controller.link)
            print(f"probe {controller.t_probe * 1e3:.0f} ms: {controller.link.describe()}")
        if controller is not None and args.calibrate and (c := calibrate(model, args, wire, controller, data, fold)):
            print(f"calibrated in {c['t_calib']:.0f} s on items {c['items']}: {json.dumps(c['factors'])}")
        for rec in run_sender(model, args, wire, items, done, controller, (lambda i: cond.at(pos.get(i, -1))) if cond else None, rewarm):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            picked = f" (cost, n_ctx pred {rec['controller']['n_ctx_pred']})" if rec["controller"] else ""
            if rec.get("oom"):
                print(f"item {rec['item_id']} {rec['fmt']}{picked}: receiver out of GPU memory, recorded as oom ({rec['error']})")
                continue
            print(f"item {rec['item_id']} {rec['fmt']}{picked} {rec['payload_bytes'] / 1e6:.1f} MB  "
                  f"e2e {rec['t_e2e']:.1f}s (xfer {rec['t_xfer'] * 1000:.0f} ms)  correct={rec['correct']}")  # fmt: skip
        wire.close()


if __name__ == "__main__":
    main()
