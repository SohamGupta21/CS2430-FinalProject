"""Per-message wire-format choice.

Policies:
  fixed:<fmt>  always <fmt>
  cost         fastest predicted format among those within `acc_tol` of the best profiled accuracy
  oracle       (replay only) fastest realized format among those that answered correctly, else fastest
Profile = per-format medians from a compute pass; LinkModel = t_xfer(bytes) fit per (bw, rtt) from bwpass.
A decision is O(#formats) arithmetic, so the controller adds ~microseconds per message.
"""

import json
import statistics as st
from dataclasses import dataclass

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

    def t(self, nbytes, bw, rtt):
        a, s = self.fit[(bw, rtt)]
        return a + s * nbytes

    def goodput_mbps(self, bw, rtt):
        return 8 / self.fit[(bw, rtt)][1] / 1e6


def predict(profile, link, fmt, n_ctx, bw, rtt):
    p = profile.fmts[fmt]
    return p.t_compute + link.t(p.bytes_per_ctx_token * n_ctx, bw, rtt)


def choose_cost(profile, link, n_ctx, bw, rtt, acc_tol=0.03):
    return min(profile.allowed(acc_tol), key=lambda f: predict(profile, link, f, n_ctx, bw, rtt))


def load_jsonl(*paths):
    return [json.loads(line) for p in paths for line in open(p)]
