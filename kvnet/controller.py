"""Per-message wire-format choice.

Policies:
  fixed:<fmt>  always <fmt>
  cost         fastest predicted format among those within `acc_tol` of the best profiled accuracy
  oracle       (replay only) fastest realized format among those that answered correctly, else fastest
Profile = per-format medians from a compute pass; LinkModel = t_xfer(bytes) fit per (bw, rtt) from bwpass.
A decision is O(#formats) arithmetic, so the controller adds ~microseconds per message.

Live (kvnet.agent --policy cost): Controller decides each message before the sender reasons, since text and KV formats
run different sender reasoning. Inputs: the Profile, this message's KV length (exact: its prompts' tokens + latent
steps), and the link: "given" = the bwpass fit for the labeled (bw, rtt); "online" = OnlineLink, estimated from the
sender's own transfers (probes at connect, then every message), with no label at all.

  uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
      --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4.json      # even items only: odd ones stay held out
  uv run python -m kvnet.controller fit --compute results/aws/a/longqa_bw0.jsonl,results/aws/a/longqa_bw1000.jsonl \
      --out profiles/qwen3-1.7b_t4_longqa.json                           # by length (--task longqa records)

A format found in several --compute files (kv_full is in the midterm and the causal pass) is fit from the first file
that has it, in --compute order, or from --prefer when that file has it; meta records each format's source and count.
Live decisions record the profile's path and sha256, so analyze can load exactly the profile that decided.

By length (--task longqa, where documents run 1k-16k tokens): the profile predicts each part of a message's time from
the context length the controller knows up front (the document's tokens, ctx_tokens): the sender's generation (reading
the document), encode, decode, the receiver's re-prefill and its answer (PARTS), each a + b k + c k^2 with k = tokens /
1000 and every coefficient >= 0 (time
never falls as the context grows), and the payload a + b k. Quality is mean F1 there. GSM8K profiles keep one mean
compute time per format, as before: its hand-offs all have about the same length.

Receiver load: the receiver's part of a by-length prediction (re-prefill + answer) is multiplied by a load factor,
given or estimated online (OnlineLoad). Decode is not scaled: next to kvnet.gpu_load, re-prefill slowed 1.9x and the
low-copy floor 1.03-1.06x (analyze, receiver-under-load section).

Changing links (both opt-in; the defaults behave as before): OnlineLink(jump=J) restarts its goodput estimate from a
well-measured transfer more than J times off it instead of averaging toward it, and stale(s) says when no transfer has
measured goodput for s seconds, so the sender can re-probe (Controller.reprobe, kvnet.agent --reprobe_s) instead of
trusting an estimate a run of small messages (text, notes) never refreshes. kvnet.dynsim replays these estimators
against a schedule of link and load changes.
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
        """Seconds outside the link for a context of n tokens; `load` scales the receiver's part (by length only)."""
        if self.parts is None:
            return self.t_compute
        p = {k: poly(self.parts[k], n) for k in PARTS}
        return p["sender_gen"] + p["encode"] + p["decode"] + load * (p["recv_prefill"] + p["recv_answer"])

    def payload(self, n):
        return self.bytes_per_ctx_token * n if self.parts is None else poly(self.parts["bytes"], n)

    def receiver(self, n, answer_tokens=None):
        """Unloaded receiver time (re-prefill + answer), the answer scaled to answer_tokens when both counts are known."""
        answer = poly(self.parts["recv_answer"], n)
        if answer_tokens and self.answer_tokens:
            answer *= answer_tokens / self.answer_tokens
        return poly(self.parts["recv_prefill"], n) + answer


class Profile:
    def __init__(self, records, by_length=None):
        """by_length: None = on for --task longqa records (see the module doc). Quality is mean F1 by length."""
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
                **(self._by_length(rs) if by_length else {}),
            )
            for f, rs in by.items()
        }

    @staticmethod
    def _by_length(rs):
        xs = [ctx_tokens(r) for r in rs]
        parts = {k: fit_nonneg(xs, [part_times(r)[k] for r in rs]) for k in PARTS}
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

    def allowed(self, acc_tol):
        best = max(p.acc for p in self.fmts.values())
        return [f for f, p in self.fmts.items() if p.acc >= best - acc_tol]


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
        n *= 4


class OnlineLoad:
    """Receiver load as a slowdown factor on the receiver's part of a message (re-prefill + answer): starts at 1 (the
    receiver as profiled) and after each message moves toward observed / predicted receiver time, an EWMA of samples
    clipped to [lo, hi]. The prediction uses the answer's own length when the reply reports it (n_answer_tokens), so a
    long answer does not read as load. Without that count a sample also carries answer-length noise: it matters only
    near the break-even, where either choice costs about the same. Needs a by-length profile. lo = 0.1 lets the factor
    follow a receiver up to 10x faster than profiled (a T4 profile on an L40S), not only a slower, loaded one."""

    def __init__(self, alpha=0.3, lo=0.1, hi=4.0):
        self.alpha, self.lo, self.hi = alpha, lo, hi
        self.factor, self.n_obs = 1.0, 0

    def observe(self, t_obs, t_pred):
        if t_pred > 0:
            self.factor = (1 - self.alpha) * self.factor + self.alpha * min(max(t_obs / t_pred, self.lo), self.hi)
            self.n_obs += 1

    def describe(self):
        return {"mode": "online", "factor": self.factor, "n_obs": self.n_obs}


def predict(profile, link, fmt, n_ctx, bw, rtt, load=1.0):
    p = profile.fmts[fmt]
    return p.compute(n_ctx, load) + link.t(p.payload(n_ctx), bw, rtt)


def choose_cost(profile, link, n_ctx, bw, rtt, acc_tol=0.03, load=1.0):
    return min(profile.allowed(acc_tol), key=lambda f: predict(profile, link, f, n_ctx, bw, rtt, load))


class Controller:
    """The cost policy for live runs: choose(n_ctx) -> (format, decision record); observe() after each transfer.
    load: None = the receiver as profiled; a number = a given slowdown; OnlineLoad = estimated from the replies.
    choices: formats it may pick (default: every profiled one), before the accuracy tolerance."""

    def __init__(self, profile, link, acc_tol=0.2, bw=None, rtt=None, profile_ref=None, load=None, choices=None):
        self.profile, self.link, self.acc_tol, self.bw, self.rtt = profile, link, acc_tol, bw, rtt
        self.profile_ref = profile_ref  # {"path", "sha256"} of the profile file, recorded with every decision
        self.t_probe = 0.0  # set by the caller after probing an OnlineLink (once per connection)
        self.load, self.choices = load, choices

    def load_factor(self):
        return 1.0 if self.load is None else self.load.factor if isinstance(self.load, OnlineLoad) else float(self.load)

    def choose(self, n_ctx):
        t0 = time.perf_counter()
        allowed = [f for f in self.profile.allowed(self.acc_tol) if self.choices is None or f in self.choices]
        load = self.load_factor()
        pred = {f: predict(self.profile, self.link, f, n_ctx, self.bw, self.rtt, load) for f in allowed}
        fmt = min(pred, key=pred.get)
        t_decide = time.perf_counter() - t0
        rec = {"policy": "cost", "acc_tol": self.acc_tol, "choice": fmt, "n_ctx_pred": n_ctx, "pred_e2e": pred,
               "link": self.link.describe(self.bw, self.rtt), "t_decide": t_decide, "t_probe": self.t_probe,
               "profile": self.profile_ref}  # fmt: skip
        if self.load is not None:
            rec["load"] = self.load.describe() if isinstance(self.load, OnlineLoad) else {"mode": "given", "factor": load}
        if self.choices is not None:
            rec["choices"] = list(self.choices)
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
            self.load.observe(rec["t_recv_gen"], p.receiver(ctx_tokens(rec), rec.get("n_answer_tokens")))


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
    p.add_argument("--prefer", default=None, help="one of the --compute arguments: wins for every format it contains")
    p.add_argument("--bw", default=None, help="bwpass output: the link fits --link given uses (online runs need none)")
    p.add_argument("--train", choices=["even", "all"], default="even",
                   help="even: fit on fold 0, fold 1 stays held out (folds(): item parity for GSM8K, alternate within "
                        "each length bucket for longqa)")  # fmt: skip
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.prefer and args.prefer not in args.compute:
        raise SystemExit("--prefer must be one of the --compute arguments")
    # one pass = one argument, its comma-joined files pooled (e.g. the two hosts' halves of one causal pass)
    loaded = {arg: [r for path in arg.split(",") for r in load_jsonl(path)] for arg in args.compute}
    fold = record_folds([r for rs in loaded.values() for r in rs])  # GSM8K: item parity, as before
    keep = lambda r: r["item_id"] > 0 and not r.get("oom") and (args.train == "all" or fold[r["item_id"]] == 0)  # noqa: E731
    by_pass = {arg: [r for r in rs if keep(r)] for arg, rs in loaded.items()}
    source = {}  # format -> the one pass it is fit from
    for arg in ([args.prefer] if args.prefer else []) + [x for x in args.compute if x != args.prefer]:
        for f in dict.fromkeys(r["fmt"] for r in by_pass[arg]):
            source.setdefault(f, arg)
    recs = [r for arg, rs in by_pass.items() for r in rs if source[r["fmt"]] == arg]
    profile, link = Profile(recs), LinkModel(load_jsonl(args.bw) if args.bw else [])
    by_length = any(fp.parts for fp in profile.fmts.values())
    meta = {"model": recs[0]["model"], "train": args.train, "n_items": len({r["item_id"] for r in recs}),
            "sources": [*args.compute, *([args.bw] if args.bw else [])], "prefer": args.prefer, "format_source": source,
            "format_counts": {f: sum(r["fmt"] == f for r in recs) for f in source}}  # fmt: skip
    if by_length:  # GSM8K profiles keep their old meta keys
        xs = [ctx_tokens(r) for r in recs]
        meta |= {"task": recs[0].get("task"), "quality": profile.quality, "by_length": True, "ctx_tokens": [min(xs), max(xs)]}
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
