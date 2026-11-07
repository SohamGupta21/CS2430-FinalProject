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

A format found in several --compute files (kv_full is in the midterm and the causal pass) is fit from the first file
that has it, in --compute order, or from --prefer when that file has it; meta records each format's source and count.
Live decisions record the profile's path and sha256, so analyze can load exactly the profile that decided.
"""

import argparse
import hashlib
import json
import statistics as st
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class FmtProfile:
    acc: float
    t_compute: float  # sender gen + encode + decode + judger, mean seconds (objective is mean e2e)
    bytes_per_ctx_token: float  # payload scales with the shipped context (text: ~4 B/token)


class Profile:
    def __init__(self, records):
        by = {}
        for r in records:
            by.setdefault(r["fmt"], []).append(r)
        self.fmts = {
            f: FmtProfile(
                acc=sum(r["correct"] for r in rs) / len(rs),
                t_compute=st.mean(r["t_sender_gen"] + r["t_encode"] + r["t_decode"] + r["t_recv_gen"] for r in rs),
                bytes_per_ctx_token=st.median(r["payload_bytes"] / r["n_ctx_tokens"] for r in rs),
            )
            for f, rs in by.items()
        }

    @classmethod
    def from_dict(cls, d):
        p = cls([])
        p.fmts = {f: FmtProfile(**v) for f, v in d.items()}
        return p

    def to_dict(self):
        return {f: asdict(p) for f, p in self.fmts.items()}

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
    ignored (they mix both). Seed it with kvnet.agent.probe_link at connect. Same t() signature as LinkModel."""

    def __init__(self, alpha=0.3, min_bytes=1 << 20):
        self.alpha, self.min_bytes = alpha, min_bytes
        self.latency, self.goodput = None, None  # seconds, bytes/s
        self.n_obs = 0

    def _ewma(self, old, new):
        return new if old is None else (1 - self.alpha) * old + self.alpha * new

    def seed(self, nbytes, t_xfer):
        """Set goodput from one probe of any size (observe() ignores mid-size transfers)."""
        self.n_obs += 1
        self.goodput = nbytes / max(t_xfer - (self.latency or 0.0), 1e-6)

    def observe(self, nbytes, t_xfer):
        self.n_obs += 1
        if nbytes < 64 << 10:
            self.latency = self._ewma(self.latency, t_xfer)
        elif nbytes >= self.min_bytes:
            self.goodput = self._ewma(self.goodput, nbytes / max(t_xfer - (self.latency or 0.0), 1e-6))

    def t(self, nbytes, bw=None, rtt=None):
        if self.goodput is None:
            raise RuntimeError("OnlineLink has no goodput estimate yet: probe the link first")
        return (self.latency or 0.0) + nbytes / self.goodput

    def describe(self, bw=None, rtt=None):
        return {"mode": "online", "latency_s": self.latency, "goodput_mbps": None if self.goodput is None else self.goodput * 8 / 1e6,
                "n_obs": self.n_obs}  # fmt: skip


def predict(profile, link, fmt, n_ctx, bw, rtt):
    p = profile.fmts[fmt]
    return p.t_compute + link.t(p.bytes_per_ctx_token * n_ctx, bw, rtt)


def choose_cost(profile, link, n_ctx, bw, rtt, acc_tol=0.03):
    return min(profile.allowed(acc_tol), key=lambda f: predict(profile, link, f, n_ctx, bw, rtt))


class Controller:
    """The cost policy for live runs: choose(n_ctx) -> (format, decision record); observe() after each transfer."""

    def __init__(self, profile, link, acc_tol=0.2, bw=None, rtt=None, profile_ref=None):
        self.profile, self.link, self.acc_tol, self.bw, self.rtt = profile, link, acc_tol, bw, rtt
        self.profile_ref = profile_ref  # {"path", "sha256"} of the profile file, recorded with every decision
        self.t_probe = 0.0  # set by the caller after probing an OnlineLink (once per connection)

    def choose(self, n_ctx):
        t0 = time.perf_counter()
        pred = {f: predict(self.profile, self.link, f, n_ctx, self.bw, self.rtt) for f in self.profile.allowed(self.acc_tol)}
        fmt = min(pred, key=pred.get)
        t_decide = time.perf_counter() - t0
        return fmt, {"policy": "cost", "acc_tol": self.acc_tol, "choice": fmt, "n_ctx_pred": n_ctx, "pred_e2e": pred,
                     "link": self.link.describe(self.bw, self.rtt), "t_decide": t_decide, "t_probe": self.t_probe,
                     "profile": self.profile_ref}  # fmt: skip

    def observe(self, nbytes, t_xfer):
        if isinstance(self.link, OnlineLink):
            self.link.observe(nbytes, t_xfer)


def save_profile(path, profile, link, meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "formats": profile.to_dict(), "link": link.to_list()}, indent=1) + "\n")


def load_profile(path):
    d = json.loads(Path(path).read_text())
    return Profile.from_dict(d["formats"]), LinkModel.from_list(d["link"]), d["meta"]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(*paths):
    return [json.loads(line) for p in paths for line in open(p)]


def main():
    p = argparse.ArgumentParser(description="fit a controller profile from a compute pass + bwpass")
    p.add_argument("cmd", choices=["fit"])
    p.add_argument("--compute", nargs="+", required=True,
                   help="compute passes, one argument each; a pass split across hosts is comma-joined (a.jsonl,b.jsonl). "
                        "A format in several passes comes from the first listed")  # fmt: skip
    p.add_argument("--prefer", default=None, help="one of the --compute arguments: wins for every format it contains")
    p.add_argument("--bw", required=True)
    p.add_argument("--train", choices=["even", "all"], default="even", help="even: odd items stay held out (as in the replay)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.prefer and args.prefer not in args.compute:
        raise SystemExit("--prefer must be one of the --compute arguments")
    keep = lambda r: r["item_id"] > 0 and (args.train == "all" or r["item_id"] % 2 == 0)  # noqa: E731
    # one pass = one argument, its comma-joined files pooled (e.g. the two hosts' halves of one causal pass)
    by_pass = {arg: [r for path in arg.split(",") for r in load_jsonl(path) if keep(r)] for arg in args.compute}
    source = {}  # format -> the one pass it is fit from
    for arg in ([args.prefer] if args.prefer else []) + [x for x in args.compute if x != args.prefer]:
        for f in dict.fromkeys(r["fmt"] for r in by_pass[arg]):
            source.setdefault(f, arg)
    recs = [r for arg, rs in by_pass.items() for r in rs if source[r["fmt"]] == arg]
    profile, link = Profile(recs), LinkModel(load_jsonl(args.bw))
    meta = {"model": recs[0]["model"], "train": args.train, "n_items": len({r["item_id"] for r in recs}),
            "sources": [*args.compute, args.bw], "prefer": args.prefer, "format_source": source,
            "format_counts": {f: sum(r["fmt"] == f for r in recs) for f in source}}  # fmt: skip
    save_profile(args.out, profile, link, meta)
    for f, fp in profile.fmts.items():
        print(f"{f:16s} acc {fp.acc:.2f}  compute {fp.t_compute:5.1f} s  {fp.bytes_per_ctx_token / 1e3:6.1f} KB/ctx token  "
              f"({meta['format_counts'][f]} records from {source[f]})")  # fmt: skip
    print(f"wrote {args.out} ({meta['n_items']} items, {len(link.fit)} link settings)")


if __name__ == "__main__":
    main()
