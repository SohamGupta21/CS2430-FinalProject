"""Shared by every section: series styles, statistics, number formatting, axis styling."""

import functools
import math
import random
import re
import traceback

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

# fixed slot per entity (validated categorical order); marker = secondary encoding (3 slots < 3:1 contrast)
STYLE = {
    "text": ("#2a78d6", "o", "text"),
    "kv_full": ("#eb6834", "s", "KV full"),
    "kv_int8": ("#1baf7a", "^", "KV int8"),
    "kv_int4": ("#eda100", "v", "KV int4"),
    "kv_topk": ("#e87ba4", "D", "KV top-k 25%"),
    "kv_latent_only": ("#008300", "P", "KV latent-only"),
    "cost": ("#4a3aa7", "*", "cost-model controller"),
}
CHAIN_STYLE = {  # same slots as their text / kv_full / kv_int8 counterparts
    "chain_text": ("#2a78d6", "o", "tokens, receiver re-prefills"),
    "chain_kv": ("#eb6834", "s", "KV cache, fp16"),
    "chain_kv_int8": ("#1baf7a", "^", "KV cache, int8"),
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
N_SENDERS = 3  # Planner, Critic, Refiner
CRITIC = re.compile(r"^\s*(\*\*)?Original Plan:", re.M)  # the answer template the Critic's prompt asks for
ESCALATE_FROM = ("kv_topk", "kv_latent_only")  # compressed caches whose unboxed answers flag likely errors (midterm)


def boxed(r):
    """The Judger's answer has a \\boxed{...} (graded from it; else from the last number: kvnet.grading)."""
    return "\\boxed{" in r["answer"]


def holm(ps):
    """Holm-Bonferroni adjusted p-values, in the order given: a family of tests read together (one section's)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def wilson95(k, n):  # 95% Wilson interval of a proportion k / n
    if n == 0:
        return (0, 0)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


N_BOOT = 2000  # bootstrap resamples, everywhere but boot_ci


def boot_idx(n, n_boot=N_BOOT, seed=0):
    """n_boot resamples of n items with replacement, as an (n_boot, n) index array: every format and statistic sharing
    the same draws keeps paired differences paired."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def pct95(vals):
    """95% percentile interval of bootstrap statistics."""
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def boot95(stat, n, n_boot=N_BOOT, seed=0):
    """95% percentile interval of stat(index array) over n_boot resamples of n items (boot_idx's draws)."""
    vals = np.sort([stat(ix) for ix in boot_idx(n, n_boot, seed)])
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def link_name(bw, rtt):  # a netem setting: "4000 Mbps, RTT 2 ms" / "unshaped, RTT 2 ms"
    return f"{'unshaped' if bw == 0 else f'{bw:g} Mbps'}, RTT {rtt:g} ms"


def auc(scores, labels):  # P(score of a positive > score of a negative), ties = 1/2
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def compute_s(r):
    return r["t_sender_gen"] + r["t_encode"] + r["t_decode"] + r["t_recv_gen"]


def handoff_s(r, xfer_s):  # the part of e2e a hand-off format changes (KV-of-text shares sender gen and judger)
    return r["t_encode"] + xfer_s + r["t_decode"] + r["t_recv_prefill"]


def style_axes(ax, title, xlabel, ylabel):
    for axis in (ax.xaxis, ax.yaxis):  # plain numbers on log axes (10, 100, 1000), not 10^n
        if axis.get_scale() == "log":
            fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            axis.set_major_formatter(fmt)
            axis.set_minor_formatter(fmt if axis is ax.yaxis else matplotlib.ticker.NullFormatter())
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def boot_ci(rows, stat, n_boot=1000, seed=0):
    """90% bootstrap interval of stat(rows): n_boot resamples of the rows (reps and hosts) with replacement. stat may
    return inf (no break-even); then the interval reaches inf."""
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(rows) for _ in rows]) for _ in range(n_boot))
    return vals[int(0.05 * n_boot)], vals[int(0.95 * n_boot) - 1]


def cut_off(r):
    """The answer stopped at (or within 2 tokens of) its token cap, so it may be unfinished; None for rows from before
    the receiver reported its cap (answer_cap)."""
    cap, n = r.get("answer_cap"), r.get("n_answer_tokens")
    return None if cap is None or n is None else n >= cap - 2


def short(model):
    return str(model).rsplit("/", 1)[-1]


def gbps(bps):
    return "-" if bps is None else "never" if math.isinf(bps) else f"{bps / 1e9:.1f} Gbps"


def ms(s):
    return "-" if s is None else f"{s * 1e3:.0f} ms"


def ntok(n):
    return f"{n // 1024}k" if n >= 1024 else str(n)


def gpu_short(name):
    """'Tesla T4' -> 'T4', 'NVIDIA L40S' -> 'L40S'; None (rows from before the GPU was recorded) -> '?'."""
    return str(name or "?").replace("NVIDIA ", "").replace("Tesla ", "").split(" ")[0]


FAILED = []  # sections that raised; __main__ lists them and exits nonzero


def section(fn):
    """Isolate a section: an exception becomes a note in summary.md (and a traceback on stderr) instead of ending the
    whole analysis, so one unexpected record cannot cost every other table and figure."""

    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 (any failure: report it, keep going)
            FAILED.append(fn.__name__)
            traceback.print_exc()
            plt.close("all")
            if a and isinstance(a[0], list):  # md
                a[0].append(f"\n> **{fn.__name__} failed** ({type(e).__name__}: {e}); the other sections are unaffected "
                            "(traceback on stderr).")  # fmt: skip
            return None

    return run
