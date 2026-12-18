"""Per-message wire-format choice.

The cost policy: the fastest predicted format among those it may pick (choices) within `acc_tol` of the best
profiled accuracy among them. (Fixed formats and the oracle are baselines in the analysis and kvnet.dynsim.)
Profile = per-format times from a compute pass; LinkModel = t_xfer(bytes) fit per (bw, rtt) from bwpass. A decision is
O(#formats) arithmetic; live, t_decide (~ms) is dominated by tokenizing the prompts whose length it needs.

Live (kvnet.agent --policy cost): Controller decides each message before the sender reasons, since text and KV formats
run different sender reasoning. Inputs: the Profile, this message's KV length (exact: its prompts' tokens + latent
steps), and the link: "given" = the bwpass fit for the labeled (bw, rtt); "online" = OnlineLink, estimated from the
sender's own transfers (probes at connect, then every message), with no label at all.

  uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
      --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4.json      # even items only: odd ones stay held out
  uv run python -m kvnet.controller fit --compute results/aws/a/longqa_bw0.jsonl,results/aws/a/longqa_bw1000.jsonl \
      --out profiles/qwen3-1.7b_t4_longqa.json                           # by length (--task longqa records)
  uv run python -m kvnet.controller fit --compute results/final_raw/a/gsm8k_a.jsonl,results/final_raw/b/gsm8k_b.jsonl \
      --deg 0 --bw results/final_raw/a/bw.jsonl --out profiles/qwen3-1.7b_t4_gsm8k_parts.json   # GSM8K, time parts

A format found in several --compute files (kv_full is in the midterm and the causal pass) is fit from the first file
that has it, in --compute order; meta records each format's source and count.
Live decisions record the profile's path and sha256, so analyze can load exactly the profile that decided.

By length (--task longqa, where documents run 1k-16k tokens): the profile predicts each part of a message's time from
the context length the controller knows up front (the document's tokens, ctx_tokens): the sender's generation (reading
the document), encode, decode, the receiver's re-prefill and its answer (PARTS), each a + b k + c k^2 with k = tokens /
1000 and every coefficient >= 0 (time
never falls as the context grows), and the payload a + b k. Quality is mean F1 there. GSM8K profiles keep one mean
compute time per format, as before: its hand-offs all have about the same length.

Receiver load: the receiver's parts of a by-length prediction are scaled, given (one factor for both) or estimated
online (OnlineLoad: one factor for the re-prefill, compute-bound, and one for the answer, decoding, memory-bound; they
move differently under load and across GPUs). Decode is not scaled: next to kvnet.gpu_load, re-prefill slowed 1.9x and
the low-copy floor 1.03-1.06x (analyze, receiver-under-load section).

Changing links (both opt-in; the defaults behave as before): OnlineLink(jump=J) restarts its goodput estimate from a
well-measured transfer more than J times off it instead of averaging toward it, and stale(s) says when no transfer has
measured goodput for s seconds, so the sender can re-probe (Controller.reprobe, kvnet.agent --reprobe_s) instead of
trusting an estimate a run of small messages (text, notes) never refreshes. kvnet.dynsim replays these estimators
against a schedule of link and load changes.

Other machines (both opt-in): a profile measured on one GPU misjudges another (the T4's predicted the L40S re-reading
~7.7x slower than it does), and the online factors learn a part only from the formats that get picked (OnlineLoad's
doc). Self-calibration (calibrated; kvnet.agent --calibrate K) hands off K of the profile's own fit-half items in every
format it may pick at connect, and rescales each format's time parts by what they took; quality stays the profile's (a
property of the model and method, not the GPU). OnlineLoad(sender=True) (--online_sender) then raises a format's
sender-side estimate when its own messages run slower than predicted. Replayed (kvnet.simgrid), two documents (~20 s)
made the T4's profile choose as well as the L4's and L40S's own; within a 150-message session that saved less time
than it took, as the online factors already recover within ~20 messages (results/ext/sim/summary.md).
GSM8K profiles for either: fit with --deg 0 (one mean per time part).
"""

import argparse
import hashlib
import itertools
import json
import statistics as st
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from kvnet import grading, records
from kvnet.constants import LONGQA_BUCKETS

# a by-length profile's time parts (seconds). sender_gen apart from encode: formats that share one sender generation
# (doc_text, doc_kv) then get identical sender_gen fits, so fit noise in it cannot tip the choice between them
PARTS = ("sender_gen", "encode", "decode", "recv_prefill", "recv_answer")


def folds(items):
    """Held-out split, item_id -> 0 (fit on it) or 1 (held out); items = (item_id, doc_tokens or None) pairs. GSM8K:
    item parity. Long-document QA: alternate within each document-length bucket in item order, so both halves span
    every length; kvnet.longqa interleaves the buckets, so parity would put whole buckets on one side (in the 20-item
    pilot: 1-2k and 4-8k even, 2-4k and 8-16k odd)."""
    out, seen = {}, {}
    for i, n in sorted(items, key=lambda x: x[0]):
        if n is None:
            out[i] = i % 2
        else:
            b = next((j for j, (lo, hi) in enumerate(LONGQA_BUCKETS) if lo <= n < hi), -1)
            out[i], seen[b] = seen.get(b, 0) % 2, seen.get(b, 0) + 1
    return out


KNOWN_DOCS = {}  # LongBench-E set -> {(item_id, doc_tokens)}: see register_docs


def register_docs(records):
    """Remember every long document these records name, the warmup (item 0) and oom rows included: an analysis drops
    those rows, but the agent's --parity counts every item, so record_folds adds them back (same set only)."""
    for r in records:
        if r.get("task") == "longqa":
            KNOWN_DOCS.setdefault(r.get("lq_subset") or "multifieldqa_en_e", set()).add((r["item_id"], r.get("doc_tokens")))


def record_folds(records):
    pairs = {(r["item_id"], r.get("doc_tokens") if r.get("task") == "longqa" else None) for r in records}
    for subset in {r.get("lq_subset") or "multifieldqa_en_e" for r in records if r.get("task") == "longqa"}:
        pairs |= KNOWN_DOCS.get(subset, set())
    return folds(pairs)


def ctx_tokens(r):
    """The context length the controller is told before the sender works: the document's tokens (--task longqa), else
    n_ctx_tokens (the latent cache for KV formats; the profile has always used it)."""
    return r["doc_tokens"] if r.get("task") == "longqa" else r["n_ctx_tokens"]


def part_times(r):
    """A record's time as PARTS; they sum to t_e2e - t_decide - t_xfer."""
    pre = r.get("t_recv_prefill", 0.0)
    return {"sender_gen": r["t_sender_gen"], "encode": r["t_encode"], "decode": r["t_decode"], "recv_prefill": pre,
            "recv_answer": r["t_recv_gen"] - pre}  # fmt: skip


def poly(coef, n):
    """coef[0] + coef[1] k + coef[2] k^2 + ..., k = n / 1000 tokens."""
    k = n / 1e3
    return sum(c * k**j for j, c in enumerate(coef))


def fit_nonneg(xs, ys, deg=2):
    """Least squares y ~ poly(coef, x) with every coefficient >= 0, so the curve never falls as x grows: the best
    of the fits on each subset of terms whose unconstrained solution is nonnegative (exact NNLS for this size)."""
    X = np.stack([(np.asarray(xs, float) / 1e3) ** j for j in range(deg + 1)], 1)
    y = np.asarray(ys, float)
    best, best_err = np.zeros(deg + 1), float(y @ y)
    for mask in itertools.product((False, True), repeat=deg + 1):
        cols = [j for j, keep in enumerate(mask) if keep]
        if not cols:
            continue
        coef = np.linalg.lstsq(X[:, cols], y, rcond=None)[0]
        err = float(np.sum((X[:, cols] @ coef - y) ** 2))
        if (coef >= 0).all() and err < best_err:
            best, best_err = np.zeros(deg + 1), err
            best[cols] = coef
    return [float(c) for c in best]


@dataclass
class FmtProfile:
    acc: float  # accuracy (GSM8K) or mean F1 (by-length longqa profiles): Profile.quality says which
    t_compute: float  # sender gen + encode + decode + judger, mean seconds (objective is mean e2e)
    bytes_per_ctx_token: float  # payload scales with the shipped context (text: ~4 B/token)
    parts: dict | None = None  # by length: PARTS + "bytes" -> poly coefficients; None: t_compute, bytes_per_ctx_token
    answer_tokens: float | None = None  # mean answer tokens, when records carry n_answer_tokens (OnlineLoad uses it)

    def compute(self, n, load=1.0):
        """Seconds outside the link for a context of n tokens (by length only: `load` scales the receiver's parts, one
        factor for both or a (re-prefill, answer) pair, optionally a third for the sender's parts: OnlineLoad's)."""
        if self.parts is None:
            return self.t_compute
        f_pre, f_ans, f_snd = (*load, 1.0)[:3] if isinstance(load, tuple) else (load, load, 1.0)
        p = {k: poly(self.parts[k], n) for k in PARTS}
        return f_snd * (p["sender_gen"] + p["encode"] + p["decode"]) + f_pre * p["recv_prefill"] + f_ans * p["recv_answer"]

    def payload(self, n):
        return self.bytes_per_ctx_token * n if self.parts is None else poly(self.parts["bytes"], n)

    def receiver_parts(self, n, answer_tokens=None):
        """Unloaded (re-prefill, answer) seconds, the answer scaled to answer_tokens when both counts are known."""
        answer = poly(self.parts["recv_answer"], n)
        if answer_tokens and self.answer_tokens:
            answer *= answer_tokens / self.answer_tokens
        return poly(self.parts["recv_prefill"], n), answer

    def receiver(self, n, answer_tokens=None):
        """Unloaded receiver time (re-prefill + answer)."""
        return sum(self.receiver_parts(n, answer_tokens))


class Profile:
    def __init__(self, records, by_length=None, deg=2):
        """by_length: None = on for --task longqa records (see the module doc). Quality is mean F1 by length.
        deg: the by-length time fits' degree in k; 0 = one mean per part (kvnet.dynsim: GSM8K, whose hand-offs all have
        about the same length, and the length-blind ablation), the payload still a + b k."""
        by = {}
        for r in records:
            by.setdefault(r["fmt"], []).append(r)
        if by_length is None:
            by_length = bool(records) and all(r.get("task") == "longqa" for r in records)
        self.quality = "f1" if by_length and all("f1" in r for r in records) else "accuracy"
        q = (lambda r: r["f1"]) if self.quality == "f1" else (lambda r: r["correct"])
        self.fmts = {
            f: FmtProfile(
                acc=sum(q(r) for r in rs) / len(rs),
                t_compute=st.mean(r["t_sender_gen"] + r["t_encode"] + r["t_decode"] + r["t_recv_gen"] for r in rs),
                bytes_per_ctx_token=st.median(r["payload_bytes"] / ctx_tokens(r) for r in rs),
                **(self._by_length(rs, deg) if by_length else {}),
            )
            for f, rs in by.items()
        }

    @staticmethod
    def _by_length(rs, deg=2):
        xs = [ctx_tokens(r) for r in rs]
        parts = {k: fit_nonneg(xs, [part_times(r)[k] for r in rs], deg) for k in PARTS}
        parts["bytes"] = fit_nonneg(xs, [r["payload_bytes"] for r in rs], deg=1)
        answer = [r.get("n_answer_tokens") for r in rs]
        return {"parts": parts, "answer_tokens": st.mean(answer) if all(a is not None for a in answer) else None}

    @classmethod
    def from_dict(cls, d, quality="accuracy"):
        p = cls([])
        p.fmts = {f: FmtProfile(**v) for f, v in d.items()}
        p.quality = quality
        return p

    def to_dict(self):  # GSM8K profiles keep their old keys (no parts)
        return {f: {k: v for k, v in asdict(p).items() if v is not None} for f, p in self.fmts.items()}

    def allowed(self, acc_tol, choices=None):
        """The formats among choices (default: every profiled one) within acc_tol of the best accuracy among them."""
        cand = {f: p for f, p in self.fmts.items() if choices is None or f in choices}
        best = max(p.acc for p in cand.values())
        return [f for f, p in cand.items() if p.acc >= best - acc_tol]


class LinkModel:
    """t_xfer(bytes) = latency + bytes / goodput, least-squares per (bw, rtt) over bwpass probes."""

    def __init__(self, probes):
        self.fit = {}
        groups = {}
        for r in probes:
            groups.setdefault((r["bw_mbps"], r["rtt_ms"]), []).append((r["bytes"], r["t_xfer"]))
        for key, pts in groups.items():
            x, y = np.array(pts, dtype=float).T
            slope, intercept = np.polyfit(x, y, 1)
            self.fit[key] = (max(intercept, 0.0), slope)

    @classmethod
    def from_list(cls, rows):  # [[bw, rtt, latency_s, s_per_byte], ...]
        m = cls([])
        m.fit = {(bw, rtt): (a, s) for bw, rtt, a, s in rows}
        return m

    @classmethod
    def ideal(cls, gbps, rtt_s):
        """A link of exactly gbps goodput and rtt_s latency, keyed (gbps, 0): replays and kvnet.dynsim pass bw=gbps, rtt=0."""
        return cls.from_list([[gbps, 0, rtt_s, 8 / (gbps * 1e9)]])

    def to_list(self):
        return [[bw, rtt, a, s] for (bw, rtt), (a, s) in sorted(self.fit.items())]

    def t(self, nbytes, bw, rtt):
        a, s = self.fit[(bw, rtt)]
        return a + s * nbytes

    def goodput_mbps(self, bw, rtt):
        return 8 / self.fit[(bw, rtt)][1] / 1e6

    def describe(self, bw, rtt):
        a, _ = self.fit[(bw, rtt)]
        return {"mode": "given", "bw_mbps": bw, "rtt_ms": rtt, "latency_s": a, "goodput_mbps": self.goodput_mbps(bw, rtt)}


class OnlineLink:
    """t_xfer(bytes) = latency + bytes / goodput, estimated from this sender's own transfers, with no link label.
    Tiny transfers (< 64 KB) update the latency, large ones (>= min_bytes) the goodput, each an EWMA; in between are
    ignored (they mix both). Seed it with probe_link at connect. Same t() signature as LinkModel.
    jump (None = off): a goodput sample more than `jump` times above or below the estimate, from a transfer that spent
    at least min_s on the wire (short ones are mostly latency), replaces the estimate: the link changed.
    clock: seconds, for stale() (kvnet.dynsim passes its simulated time)."""

    def __init__(self, alpha=0.3, min_bytes=1 << 20, jump=None, min_s=0.02, clock=time.monotonic):
        self.alpha, self.min_bytes, self.jump, self.min_s, self.clock = alpha, min_bytes, jump, min_s, clock
        self.latency, self.goodput = None, None  # seconds, bytes/s
        self.n_obs, self.n_jumps = 0, 0
        self.t_goodput = None  # clock() at the last goodput update (stale())

    def _ewma(self, old, new):
        return new if old is None else (1 - self.alpha) * old + self.alpha * new

    def seed(self, nbytes, t_xfer):
        """Set goodput from one probe of any size (observe() ignores mid-size transfers)."""
        self.n_obs += 1
        self.goodput = nbytes / max(t_xfer - (self.latency or 0.0), 1e-6)
        self.t_goodput = self.clock()

    def observe(self, nbytes, t_xfer):
        self.n_obs += 1
        if nbytes < 64 << 10:
            self.latency = self._ewma(self.latency, t_xfer)
        elif nbytes >= self.min_bytes:
            t_wire = max(t_xfer - (self.latency or 0.0), 1e-6)
            g = nbytes / t_wire
            if self.jump and self.goodput and t_wire >= self.min_s and not 1 / self.jump <= g / self.goodput <= self.jump:
                self.goodput, self.n_jumps = g, self.n_jumps + 1
            else:
                self.goodput = self._ewma(self.goodput, g)
            self.t_goodput = self.clock()

    def stale(self, max_age_s):
        """True when no transfer has measured goodput for max_age_s seconds (or none ever has)."""
        return self.t_goodput is None or self.clock() - self.t_goodput > max_age_s

    def t(self, nbytes, bw=None, rtt=None):
        if self.goodput is None:
            raise RuntimeError("OnlineLink has no goodput estimate yet: probe the link first")
        return (self.latency or 0.0) + nbytes / self.goodput

    def describe(self, bw=None, rtt=None):
        return {"mode": "online", "latency_s": self.latency, "goodput_mbps": None if self.goodput is None else self.goodput * 8 / 1e6,
                "n_obs": self.n_obs, **({"n_jumps": self.n_jumps} if self.jump else {})}  # fmt: skip


def probe_link(wire, link, target_s=0.05, max_bytes=32 << 20):
    """Seed an OnlineLink at connect: one empty frame (latency), then 256 KB, 1 MB, 4 MB, ... until one transfer
    takes target_s or reaches max_bytes (goodput), through the same transport as the messages (wire.probe(nbytes) ->
    seconds; the receiver only acks probes). Returns seconds spent."""
    t0 = time.perf_counter()
    link.observe(0, wire.probe(0))
    n = 256 << 10
    while True:
        t = wire.probe(n)
        if t >= target_s or n >= max_bytes:
            link.seed(n, t)
            return time.perf_counter() - t0
        n = min(n * 4, max_bytes)


class OnlineLoad:
    """Receiver slowdowns against the profile, one per part: the answer (decoding, memory-bound) and the re-prefill
    (compute-bound). They move differently: next to kvnet.gpu_load and across GPUs (a T4 profile on an L40S: decoding
    ~2.7x faster, prefill more). Each starts at 1 (the receiver as profiled) and after each message moves toward
    observed / predicted, an EWMA of samples clipped to [lo, hi]. Every message measures the answer (scaled to its own
    length when the reply counts tokens, so a long answer does not read as load); only a re-prefill (doc_text) measures
    the re-prefill. The re-prefill factor is ratio x the answer factor: ratio starts at 1 (the two move together); a
    re-prefill message measures both parts at once, and their slowdowns' ratio in that one message sets it (the first
    sample) or moves it (an EWMA), free of the two estimates' lag. Between samples a load change the answers see still
    moves the re-prefill estimate, at the last measured proportion. since_prefill counts messages since the last re-prefill sample:
    Controller(explore=N) tries a re-prefilling format after N without one, if it is predicted within explore_gap of
    the choice, so a stale ratio cannot keep that format out for good. Needs a by-length profile. lo = 0.1 follows a
    receiver up to 10x faster than profiled, not only a slower, loaded one.

    Why this was not enough with the T4's profile on an L40S (the final run's live controller, 9-12% slower than always
    re-reading): the profile predicted re-reading ~7.7x slower than the L40S does it, so the controller sent the cache,
    and a cache hand-off has no re-prefill to measure. Its answers did move the answer factor, but only to 0.9-1.7
    (decoding is memory-bound and sped up far less than prefill), and the re-prefill estimate, ratio 1 x answer,
    followed it: re-reading kept losing on paper. Only exploration, at message 21, sampled a re-prefill; the ratio fell
    to 0.16 at once and every later document was re-read. The sender's parts are not estimated at all (on the L40S its
    reading took 0.14x the profile's, doc_kv's decode 0.35x). An estimator learns a part only from the formats it picks,
    so a prior wrong enough to exclude a format stays wrong until something forces a sample; calibrated() measures every
    part of every format at connect, before the first choice.

    sender=True (kvnet.agent --online_sender): also a factor per format on its sender's parts (its reading or writing,
    encode and decode): an EWMA of observed / predicted over that format's own messages, used only where above 1, so a
    format that runs slower than predicted (a calibration that caught one short notes) stops looking cheap once picked,
    while noise averages out (clipping each sample at 1 instead biased every picked format upward). Replayed
    (kvnet.dynsim) the other ways lost: one factor shared by the formats, as the receiver's are, learned reading's 7x speedup from doc_text
    and applied it to notes' writing (+39% time on the L40S from the T4's profile); allowed to fall, doc_kv's learned its
    fast read while doc_text, sharing that read but no longer picked, kept the profile's slow one (+19% at 10-20 Gbps):
    a speedup learned only from the format picked makes the pick look ever cheaper."""

    def __init__(self, alpha=0.3, lo=0.1, hi=4.0, sender=False):
        self.alpha, self.lo, self.hi = alpha, lo, hi
        self.answer, self.ratio = 1.0, 1.0
        self.n_obs = self.n_prefill = self.since_prefill = 0
        self.sender = {} if sender else None  # format -> EWMA of its sender's parts' observed / predicted (sender=True)

    @property
    def factors(self):
        """(re-prefill, answer) factors: FmtProfile.compute's load."""
        return self.ratio * self.answer, self.answer

    def factors_for(self, fmt):
        """factors, plus this format's sender factor (its EWMA, at least 1) with sender=True: FmtProfile.compute's load."""
        return self.factors if self.sender is None else (*self.factors, max(1.0, self.sender.get(fmt, 1.0)))

    @property
    def factor(self):
        """The re-prefill factor (the one that decides between re-reading and loading a cache)."""
        return self.factors[0]

    def _ewma(self, old, ratio):
        return (1 - self.alpha) * old + self.alpha * min(max(ratio, self.lo), self.hi)

    def observe(self, obs_prefill, pred_prefill, obs_answer, pred_answer, fmt=None, obs_sender=0.0, pred_sender=0.0):
        """One reply: the receiver's parts observed and predicted unloaded; with sender=True, also fmt's sender parts
        (its reading or writing, encode and decode, seconds)."""
        if self.sender is not None and fmt is not None and pred_sender > 1e-3 and obs_sender > 0:
            self.sender[fmt] = self._ewma(self.sender.get(fmt, 1.0), obs_sender / pred_sender)
        ans = obs_answer / pred_answer if pred_answer > 0 and obs_answer > 0 else None
        if ans is not None:
            self.answer = self._ewma(self.answer, ans)
            self.n_obs += 1
        if ans is not None and pred_prefill > 1e-3 and obs_prefill > 0:  # a re-prefill (doc_kv's receiver has none)
            sample = min(max(obs_prefill / pred_prefill / ans, 0.1), 10.0)
            self.ratio = sample if self.n_prefill == 0 else (1 - self.alpha) * self.ratio + self.alpha * sample
            self.n_prefill, self.since_prefill = self.n_prefill + 1, 0
        else:
            self.since_prefill += 1

    def describe(self):
        return {"mode": "online", "factor": self.factor, "answer": self.answer, "ratio": self.ratio, "n_obs": self.n_obs,
                "n_prefill": self.n_prefill, **({"sender": dict(self.sender)} if self.sender is not None else {})}


CALIBRATE = {"longqa": 2, "gsm8k": 2}  # items a calibration measures by default, each in every allowed format


def calibration_items(items, k):
    """The k items a calibration measures (kvnet.agent --calibrate; kvnet.simgrid replays it), from the fit half's
    (item_id, length or None) pairs: documents, the k closest to lengths spread evenly on a log scale from the shortest
    to the median (longer ones add the most seconds, notes written and caches sent, but no accuracy: a part's factor is
    flat in length); GSM8K, the first k (its hand-offs are all about the same length). Replayed on the L4 and L40S, two
    documents (~1.6k and ~7.4k tokens, ~20 s) chose as well as each GPU's own profile, four over the full range took
    ~45 s for the same choices."""
    items = sorted(items)
    if k >= len(items):
        return [i for i, _ in items]
    if any(n is None for _, n in items):
        return [i for i, _ in items[:k]]
    ns = [n for _, n in items]
    out = []
    for t in np.geomspace(min(ns), np.median(ns), k):
        out.append(min((x for x in items if x[0] not in out), key=lambda x: (abs(np.log(x[1] / t)), x[0]))[0])
    return sorted(out)


def calibration_factors(prior, rows):
    """Self-calibration (kvnet.agent --calibrate): how fast this pair of machines runs each part (PARTS) of each format
    against the prior profile, from a few messages measured at connect: format -> part -> that format's observed
    seconds over the prior's predicted, summed over its rows (the answer's prediction scaled to the tokens answered). A
    factor per part, not a new curve: a GPU changes how fast each kind of work runs, not how it grows with the context
    (on the final run's L4 and L40S each part's ratio to the T4's profile was flat from 1k to 16k tokens: re-prefill
    0.13x on the L40S in every length bucket), so a few messages pin it, where refitting every curve needs many per
    format (GSM8K's take minutes each). Per format, not shared: formats do different work in the same part (notes'
    sender writes while doc_kv's only reads; GSM8K's text writes for a minute, its latent formats take 10 steps), which
    a GPU speeds up differently (on the L40S, reading 7x, writing ~2x); one shared factor made notes look free. Sums,
    not a median of per-message ratios: a part varies most per message where it is short (how long notes run), and sums
    weight the long messages, where the prior's curve is surest; replayed on the L4 and L40S, four documents put every
    factor within 13% of what the whole fit half gives, the median up to 50% off. A factor still off (one short notes
    making notes look cheap) is what OnlineLoad(sender=True) corrects once that format is picked."""
    obs_s, pred_s = {}, {}
    for r in rows:
        p = prior.fmts.get(r["fmt"])
        if p is None or p.parts is None:
            continue
        n, obs = ctx_tokens(r), part_times(r)
        for k in PARTS:
            pred = poly(p.parts[k], n)
            if k == "recv_answer" and r.get("n_answer_tokens") and p.answer_tokens:
                pred *= r["n_answer_tokens"] / p.answer_tokens
            if pred > 1e-3 and obs[k] > 0:
                obs_s[(r["fmt"], k)] = obs_s.get((r["fmt"], k), 0.0) + obs[k]
                pred_s[(r["fmt"], k)] = pred_s.get((r["fmt"], k), 0.0) + pred
    out = {}
    for (f, k), o in obs_s.items():
        out.setdefault(f, {})[k] = o / pred_s[(f, k)]
    return out


def scaled(prior, factors):
    """The prior with each format's part curves x their factors (format -> part -> factor; missing: 1). Quality, payload
    sizes and answer lengths stay the prior's: they depend on the model and the method, not the GPU (three GSM8K draws
    on a T4 and an L40S agreed within noise)."""
    if not all(p.parts for p in prior.fmts.values()):
        raise ValueError("calibration needs a profile with time parts (fit on --task longqa records, or with --deg)")
    out = Profile.from_dict(prior.to_dict(), prior.quality)  # a copy
    for f, p in out.fmts.items():
        p.parts |= {k: [c * factors.get(f, {}).get(k, 1.0) for c in p.parts[k]] for k in PARTS}
    return out


def calibrated(prior, rows):
    """(the prior rescaled to the rows' machines, the factors): calibration_factors, then scaled."""
    factors = calibration_factors(prior, rows)
    return scaled(prior, factors), factors


def predict(profile, link, fmt, n_ctx, bw, rtt, load=1.0):
    p = profile.fmts[fmt]
    return p.compute(n_ctx, load) + link.t(p.payload(n_ctx), bw, rtt)


ACC_TOL = 0.2  # the live default (scripts/controller_check.sh); the replays show 0, 0.1, 0.2 and 1


def _rank_formats(profile, link, n_ctx, bw, rtt, acc_tol, load, choices):
    """Fastest eligible format and its alternatives' predicted seconds, in profile order for ties."""
    times = {}
    for fmt in profile.allowed(acc_tol, choices):
        factors = load.factors_for(fmt) if isinstance(load, OnlineLoad) else load
        times[fmt] = predict(profile, link, fmt, n_ctx, bw, rtt, factors)
    return min(times, key=times.get), times


def choose_cost(profile, link, n_ctx, bw, rtt, acc_tol=ACC_TOL, load=1.0, choices=None):
    fmt, _ = _rank_formats(profile, link, n_ctx, bw, rtt, acc_tol, load, choices)
    return fmt


class Controller:
    """The cost policy for live runs: choose(n_ctx) -> (format, decision record); observe() after each transfer.
    load: None = the receiver as profiled; a number = a given slowdown; OnlineLoad = estimated from the replies.
    choices: formats it may pick (default: every profiled one), before the accuracy tolerance."""

    def __init__(self, profile, link, acc_tol=ACC_TOL, bw=None, rtt=None, profile_ref=None, load=None, choices=None,
                 explore=0, explore_gap=0.25):
        self.profile, self.link, self.acc_tol, self.bw, self.rtt = profile, link, acc_tol, bw, rtt
        self.profile_ref = profile_ref  # {"path", "sha256"} of the profile file, recorded with every decision
        self.t_probe = 0.0  # set by the caller after probing an OnlineLink (once per connection)
        self.calibration = None  # set by the caller after --calibrate: its factors (scaled(prior, factors) decides)
        self.load, self.choices = load, choices
        self.explore, self.explore_gap = explore, explore_gap  # OnlineLoad only: see its doc

    def load_factor(self):
        """None: 1; OnlineLoad: its (re-prefill, answer) pair; given: a number, or a (re-prefill, answer) pair."""
        if self.load is None:
            return 1.0
        if isinstance(self.load, OnlineLoad):
            return self.load.factors
        return self.load if isinstance(self.load, tuple) else float(self.load)

    def choose(self, n_ctx):
        t0 = time.perf_counter()
        load = self.load if isinstance(self.load, OnlineLoad) else self.load_factor()
        fmt, pred = _rank_formats(self.profile, self.link, n_ctx, self.bw, self.rtt, self.acc_tol, load, self.choices)
        explored = False
        if self.explore and isinstance(self.load, OnlineLoad) and self.load.since_prefill >= self.explore:
            pre = [f for f in pred if self.profile.fmts[f].parts and poly(self.profile.fmts[f].parts["recv_prefill"], n_ctx) > 1e-3]
            alt = min(pre, key=pred.get) if pre else None
            if alt and alt != fmt and pred[alt] <= (1 + self.explore_gap) * pred[fmt]:
                fmt, explored = alt, True  # a fresh re-prefill sample; costs at most explore_gap on this message
        t_decide = time.perf_counter() - t0
        rec = {"policy": "cost", "acc_tol": self.acc_tol, "choice": fmt, "n_ctx_pred": n_ctx, "pred_e2e": pred,
               "link": self.link.describe(self.bw, self.rtt), "t_decide": t_decide, "t_probe": self.t_probe,
               "profile": self.profile_ref}  # fmt: skip
        if self.load is not None:
            rec["load"] = self.load.describe() if isinstance(self.load, OnlineLoad) else {"mode": "given", "factor": load}
        if self.choices is not None:
            rec["choices"] = list(self.choices)
        if explored:
            rec["explore"] = True
        if self.calibration is not None:
            rec["calibration"] = self.calibration
        return fmt, rec

    def reprobe(self, wire, max_age_s):
        """Before a choice: re-probe an OnlineLink that no transfer has measured for max_age_s seconds (0 = never).
        Seconds spent, or None when no probe was due."""
        if max_age_s and isinstance(self.link, OnlineLink) and self.link.stale(max_age_s):
            return probe_link(wire, self.link)
        return None

    def observe(self, nbytes, t_xfer, rec=None):
        """After each message: the transfer updates an OnlineLink; the record (kvnet.agent's row; pass None for a warmup
        message) updates an OnlineLoad, for formats the profile has by length."""
        if isinstance(self.link, OnlineLink):
            self.link.observe(nbytes, t_xfer)
        p = self.profile.fmts.get(rec["fmt"]) if rec is not None else None
        if isinstance(self.load, OnlineLoad) and p is not None and p.parts is not None:
            n = ctx_tokens(rec)
            pre, ans = p.receiver_parts(n, rec.get("n_answer_tokens"))
            obs_pre = rec.get("t_recv_prefill", 0.0)
            snd = ("sender_gen", "encode", "decode")
            obs_snd = sum(rec.get(f"t_{k}", 0.0) for k in snd) if self.load.sender is not None else 0.0
            self.load.observe(obs_pre, pre, rec["t_recv_gen"] - obs_pre, ans, rec["fmt"], obs_snd,
                              sum(poly(p.parts[k], n) for k in snd))  # fmt: skip


def save_profile(path, profile, link, meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "formats": profile.to_dict(), "link": link.to_list()}, indent=1) + "\n")


def load_profile(path):
    d = json.loads(Path(path).read_text())
    return Profile.from_dict(d["formats"], d["meta"].get("quality", "accuracy")), LinkModel.from_list(d["link"]), d["meta"]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(*paths):
    """Rows for fitting and analysis: a truncated row is skipped with a warning, not fatal; GSM8K rows from before
    kvnet.grading are graded again by number (correct; LatentMAS's string grade stays as correct_exact)."""
    return [grading.regrade(r) for r in records.read(*paths)]


def main():
    p = argparse.ArgumentParser(description="fit a controller profile from a compute pass + bwpass")
    p.add_argument("cmd", choices=["fit"])
    p.add_argument("--compute", nargs="+", required=True,
                   help="compute passes, one argument each; a pass split across hosts is comma-joined (a.jsonl,b.jsonl). "
                        "A format in several passes comes from the first listed")  # fmt: skip
    p.add_argument("--bw", default=None, help="bwpass output: the link fits --link given uses (online runs need none)")
    p.add_argument("--train", choices=["even", "all"], default="even",
                   help="even: fit on fold 0, fold 1 stays held out (folds(): item parity for GSM8K, alternate within "
                        "each length bucket for longqa)")  # fmt: skip
    p.add_argument("--deg", type=int, default=None,
                   help="fit time parts by length with this degree for any task (0: one mean per part, e.g. GSM8K, so "
                        "--recv_load online and --calibrate can use the profile); default: by length for longqa only")  # fmt: skip
    p.add_argument("--out", required=True)
    args = p.parse_args()
    # one pass = one argument, its comma-joined files pooled (e.g. the two hosts' halves of one causal pass)
    loaded = {arg: [r for path in arg.split(",") for r in load_jsonl(path)] for arg in args.compute}
    fold = record_folds([r for rs in loaded.values() for r in rs])  # GSM8K: item parity, as before
    keep = lambda r: r["item_id"] > 0 and not r.get("oom") and (args.train == "all" or fold[r["item_id"]] == 0)  # noqa: E731
    by_pass = {arg: [r for r in rs if keep(r)] for arg, rs in loaded.items()}
    source = {}  # format -> the one pass it is fit from
    for arg in args.compute:
        for f in dict.fromkeys(r["fmt"] for r in by_pass[arg]):
            source.setdefault(f, arg)
    recs = [r for arg, rs in by_pass.items() for r in rs if source[r["fmt"]] == arg]
    profile = Profile(recs) if args.deg is None else Profile(recs, by_length=True, deg=args.deg)
    link = LinkModel(load_jsonl(args.bw) if args.bw else [])
    by_length = any(fp.parts for fp in profile.fmts.values())
    meta = {"model": recs[0]["model"], "train": args.train, "n_items": len({r["item_id"] for r in recs}),
            "sources": [*args.compute, *([args.bw] if args.bw else [])], "format_source": source,
            "format_counts": {f: sum(r["fmt"] == f for r in recs) for f in source}}  # fmt: skip
    if by_length:  # GSM8K profiles keep their old meta keys
        xs = [ctx_tokens(r) for r in recs]
        meta |= {"task": recs[0].get("task"), "quality": profile.quality, "by_length": True, "ctx_tokens": [min(xs), max(xs)],
                 **({"deg": args.deg} if args.deg is not None else {})}  # fmt: skip
    save_profile(args.out, profile, link, meta)
    q = "F1" if profile.quality == "f1" else "acc"
    for f, fp in profile.fmts.items():
        if fp.parts:  # predicted compute and payload across the fitted range
            ns = (1000, 4000, 16000)
            at = "  ".join(f"{n // 1000}k {fp.compute(n):.2f} s/{fp.payload(n) / 1e6:.0f} MB" for n in ns)
            print(f"{f:16s} {q} {fp.acc:.2f}  {at}  ({meta['format_counts'][f]} records from {source[f]})")
        else:
            print(f"{f:16s} {q} {fp.acc:.2f}  compute {fp.t_compute:5.1f} s  {fp.bytes_per_ctx_token / 1e3:6.1f} KB/ctx token  "
                  f"({meta['format_counts'][f]} records from {source[f]})")  # fmt: skip
    print(f"wrote {args.out} ({meta['n_items']} items, {len(link.fit)} link settings"
          + (f", by length over {meta['ctx_tokens'][0]}-{meta['ctx_tokens'][1]} tokens)" if by_length else ")"))


if __name__ == "__main__":
    main()
