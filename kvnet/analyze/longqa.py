"""Long-document QA (kvnet.agent --task longqa): by length bucket and link (fig10), the controller replayed
on it, escalation on low receiver confidence (fig15b), simulated under changing link and load (kvnet.dynsim, fig13),
receiver load, the controller live, and live under changing link and load (fig14)."""

import random
import statistics as st
from itertools import groupby
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from kvnet import dynsim
from kvnet.analyze.common import INK, INK2, STYLE, cut_off, gpu_short, section, short, style_axes
from kvnet.analyze.handoff import link_name
from kvnet.constants import LONGQA_BUCKETS
from kvnet.controller import (
    PARTS,
    LinkModel,
    Profile,
    choose_cost,
    ctx_tokens,
    file_sha256,
    load_jsonl,
    load_profile,
    part_times,
    predict,
    record_folds,
    register_docs,
)  # fmt: skip

DATASETS = {  # LongBench-E set -> (name in titles, what the sender reads)
    "multifieldqa_en_e": ("MultiFieldQA, single document", "multifieldqa_en document"),
    "hotpotqa_e": ("HotpotQA, multi-passage", "hotpotqa set of passages"),
    "2wikimqa_e": ("2WikiMQA, multi-passage", "2wikimqa set of passages"),
}


def subset_of(r):  # rows from before --lq_subset are MultiFieldQA
    return r.get("lq_subset") or "multifieldqa_en_e"


LQ_STYLE = {"notes": (STYLE["text"][0], "o"), "doc_text": (STYLE["kv_int4"][0], "v"), "doc_kv": (STYLE["kv_full"][0], "s"),
            "doc_kv_noinstr": (STYLE["cost"][0], "*")}  # fmt: skip


N_BOOT = 2000


def boot_idx(n, n_boot=N_BOOT, seed=0):
    """n_boot resamples of n documents with replacement, as an (n_boot, n) index array: every format and statistic
    shares the same draws, so paired differences keep their pairing."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def ci95(vals):
    """95% percentile interval of bootstrap statistics."""
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def tradeoff_ci(md, recs, fmts, links, base="doc_text"):
    """The latency / F1 trade-off with uncertainty: per link, each format's mean e2e and F1 over the documents every
    format on that link finished, with 95% bootstrap intervals (resampling documents), and paired against doc_text (the
    receiver re-reads the document): the F1 difference and the e2e ratio, from the same resamples."""
    md.append(f"\nLatency / F1 trade-off with 95% intervals ({N_BOOT} resamples of the documents; paired = against {base} on the "
              "same documents and resamples):\n\n"
              f"| link | documents | format | mean e2e | mean F1 | paired: F1 - {base} | paired: e2e / {base} |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for bw, rtt in links:
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        by = {(r["fmt"], r["item_id"]): r for r in rs}
        lf = [f for f in fmts if any(r["fmt"] == f for r in rs)]
        ids = sorted({i for (_, i) in by if all((f, i) in by for f in lf)})
        if len(ids) < 2:
            continue
        idx = boot_idx(len(ids))
        t = {f: np.array([by[(f, i)]["t_e2e"] for i in ids]) for f in lf}
        f1 = {f: np.array([by[(f, i)]["f1"] for i in ids]) for f in lf}
        tb, fb = {f: t[f][idx].mean(1) for f in lf}, {f: f1[f][idx].mean(1) for f in lf}
        for f in lf:
            (tl, th), (fl, fh) = ci95(tb[f]), ci95(fb[f])
            paired = "- | -"
            if base in lf and f != base:
                (dl, dh), (rl, rh) = ci95(fb[f] - fb[base]), ci95(tb[f] / tb[base])
                paired = (f"{f1[f].mean() - f1[base].mean():+.3f} [{dl:+.3f}, {dh:+.3f}] | "
                          f"{t[f].mean() / t[base].mean():.2f}x [{rl:.2f}, {rh:.2f}]")  # fmt: skip
            md.append(f"| {link_name(bw, rtt)} | {len(ids)} | {f} | {t[f].mean():.2f} s [{tl:.2f}, {th:.2f}] | "
                      f"{f1[f].mean():.3f} [{fl:.3f}, {fh:.3f}] | {paired} |")  # fmt: skip
    kv = [f for f in ("doc_kv", "doc_kv_noinstr") if f in fmts]
    if base not in fmts or not kv:
        return
    md.append(f"\nPer document length: KV time / {base} time on the same documents (below 1: sending the cache wins), with 95% "
              "intervals:\n\n"
              f"| link | doc tokens | documents | {' | '.join(f'{f} / {base}' for f in kv)} |\n|---|---|---|{'---|' * len(kv)}")  # fmt: skip
    for bw, rtt in links:
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        by = {(r["fmt"], r["item_id"]): r for r in rs}
        for a, b in LONGQA_BUCKETS:
            ids = sorted({r["item_id"] for r in rs if r["fmt"] == base and a <= r["doc_tokens"] < b})
            cells = []
            for f in kv:
                both = [i for i in ids if (f, i) in by]
                if len(both) < 2:
                    cells.append("-")
                    continue
                idx = boot_idx(len(both))
                tf, tb = np.array([by[(f, i)]["t_e2e"] for i in both]), np.array([by[(base, i)]["t_e2e"] for i in both])
                lo, hi = ci95(tf[idx].mean(1) / tb[idx].mean(1))
                cells.append(f"{tf.mean() / tb.mean():.2f}x [{lo:.2f}, {hi:.2f}] (n={len(both)})")
            if any(c != "-" for c in cells):
                md.append(f"| {link_name(bw, rtt)} | {a // 1000}-{b // 1000}k | {len(ids)} | {' | '.join(cells)} |")


@section
def longqa_section(md, out, recs, f1_tol, label=None):
    """Long-document QA (kvnet.longqa): the sender read the document, the receiver has only the question. Per link and
    document-length bucket: each format's mean end-to-end time, F1 and EM, the fastest and the best-F1 format. Then a
    per-message choice, fit on fold 0 and scored on fold 1 (kvnet.controller.folds: alternating within each length
    bucket, so both halves span every length): per link and format, e2e ~ a + b * doc tokens (least squares on fold 0);
    per message, the fastest predicted format among those whose fold-0 F1 is within f1_tol of the best; compared with
    the best fixed format (fastest on fold 1 among those within f1_tol), and the latency / F1 trade-off with 95%
    intervals (tradeoff_ci) (fig10). label (--longqa_extra): name the dataset and model in the title, own figure file."""
    fmts = [f for f in LQ_STYLE if any(r["fmt"] == f for r in recs)]
    links = sorted({(r["bw_mbps"], r["rtt_ms"]) for r in recs}, key=lambda k: (k[1] or 0, k[0] or 0))
    if not fmts:
        return
    bucket = lambda n: next((f"{a // 1000}-{b // 1000}k" for a, b in LONGQA_BUCKETS if a <= n < b), "other")  # noqa: E731
    title, reads = (DATASETS[subset_of(recs[0])][0] + ", ", DATASETS[subset_of(recs[0])][1]) if label else ("", "multifieldqa_en document")
    if label and gpu_short(recs[0].get("gpu")) != "?":
        title += gpu_short(recs[0].get("gpu")) + ", "
    md.append(f"\n## Long-document QA: which hand-off wins per document length ({title}{len({r['item_id'] for r in recs})} items, "
              f"{short(recs[0]['model'])})\n\n"
              f"The sender reads a LongBench-E {reads} plus the question; the receiver gets only the question and "
              "the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; "
              "doc_kv_noinstr = without the sender's instruction span. Mean per bucket, on the documents every format measured "
              "on that link finished (n); F1 / EM as LongBench scores them.\n\n"
              f"| link | doc tokens | n | {' | '.join(f'{f}: e2e, F1' for f in fmts)} | fastest | best F1 |\n"
              f"|---|---|---|{'---|' * (len(fmts) + 2)}")  # fmt: skip
    common = {}  # link -> the documents every format measured on it finished (a format that ran out of memory on long
    for bw, rtt in links:  # documents, or stopped early, must not look faster by averaging over shorter ones)
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        have = {(r["fmt"], r["item_id"]) for r in rs}
        common[(bw, rtt)] = {i for _, i in have if all((f, i) in have for f, _ in have)}
        for a, b in LONGQA_BUCKETS:
            cell = {f: [r for r in rs if r["fmt"] == f and a <= r["doc_tokens"] < b and r["item_id"] in common[(bw, rtt)]] for f in fmts}
            if not any(cell.values()):
                continue
            e2e = {f: st.mean(r["t_e2e"] for r in x) for f, x in cell.items() if x}
            f1 = {f: st.mean(r["f1"] for r in x) for f, x in cell.items() if x}
            n = max(len(x) for x in cell.values())
            cells = " | ".join(f"{e2e[f]:.1f} s, {f1[f]:.2f}" if f in e2e else "-" for f in fmts)
            md.append(f"| {link_name(bw, rtt)} | {bucket(a)} | {n} | {cells} | {min(e2e, key=e2e.get)} | {max(f1, key=f1.get)} |")
    got = {lk: [r["payload_bytes"] * 8 / r["t_xfer"] / 1e9 for r in recs if (r["bw_mbps"], r["rtt_ms"]) == lk and r["fmt"] == "doc_kv"
                and r.get("t_xfer", 0) > 0] for lk in links}  # fmt: skip
    if any(got.values()):  # the label is what netem was set to; a multi-Gbps setting it cannot hold delivers less
        md.append("\nThe links as the cache transfers saw them (doc_kv: payload bytes x 8 / transfer time, median; a setting "
                  "netem cannot hold delivers less than its label):\n\n| link | transfers | goodput | of set |\n|---|---|---|---|")  # fmt: skip
        for (bw, rtt), gs in got.items():
            if gs:
                md.append(f"| {link_name(bw, rtt)} | {len(gs)} | {st.median(gs):.2f} Gbps | {f'{st.median(gs) * 1000 / bw:.0%}' if bw else '-'} |")
    md.append(f"\nPer-message choice (fit on half the items, scored on the other half, alternating within each length bucket; "
              f"formats within {f1_tol:g} F1 of the best on the fitted half):\n\n"
              "| link | held-out items | allowed | per-message: e2e, F1, picks | best fixed: e2e, F1 | per-message vs best fixed |\n|---|---|---|---|---|---|")  # fmt: skip
    fold = record_folds(recs)
    for bw, rtt in links:
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        by = {(r["fmt"], r["item_id"]): r for r in rs}
        lf = [f for f in fmts if any(r["fmt"] == f for r in rs)]  # formats measured on this link
        ids = sorted({r["item_id"] for r in rs if all((f, r["item_id"]) in by for f in lf)})
        even, odd = [i for i in ids if fold[i] == 0], [i for i in ids if fold[i] == 1]  # fit half, held-out half
        if len(even) < 2 or not odd:
            md.append(f"| {link_name(bw, rtt)} | {len(odd)} | - | too few items to fit and test | - | - |")
            continue
        fit = {f: np.polyfit([by[(f, i)]["doc_tokens"] for i in even], [by[(f, i)]["t_e2e"] for i in even], 1) for f in lf}
        f1e = {f: st.mean(by[(f, i)]["f1"] for i in even) for f in lf}
        allowed = [f for f in lf if f1e[f] >= max(f1e.values()) - f1_tol]
        pick = {i: min(allowed, key=lambda f: np.polyval(fit[f], by[(f, i)]["doc_tokens"])) for i in odd}
        fixed = {f: (st.mean(by[(f, i)]["t_e2e"] for i in odd), st.mean(by[(f, i)]["f1"] for i in odd)) for f in allowed}
        best = min(fixed, key=lambda f: fixed[f][0])
        per = (st.mean(by[(pick[i], i)]["t_e2e"] for i in odd), st.mean(by[(pick[i], i)]["f1"] for i in odd))
        counts = {f: list(pick.values()).count(f) for f in allowed if f in pick.values()}
        idx = boot_idx(len(odd))
        t_per, t_best = (np.array([by[(pick[i], i)]["t_e2e"] for i in odd]), np.array([by[(best, i)]["t_e2e"] for i in odd]))
        lo, hi = ci95(t_per[idx].mean(1) / t_best[idx].mean(1) - 1)
        md.append(f"| {link_name(bw, rtt)} | {len(odd)} | {', '.join(allowed)} | {per[0]:.1f} s, {per[1]:.2f}, {counts} | "
                  f"{best} {fixed[best][0]:.1f} s, {fixed[best][1]:.2f} | {per[0] / fixed[best][0] - 1:+.0%} e2e [{lo:+.0%}, {hi:+.0%}], "
                  f"{per[1] - fixed[best][1]:+.2f} F1 |")  # fmt: skip
    md.append(f"\n(Brackets: 95% interval over {N_BOOT} resamples of the held-out documents.)")
    tradeoff_ci(md, recs, fmts, links)
    fig, axes = plt.subplots(1, len(links), figsize=(7.5, 3.4), dpi=200, squeeze=False, sharey=True)
    for ax, (bw, rtt) in zip(axes[0], links):
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        for f in fmts:
            col, mk = LQ_STYLE[f]
            pts = sorted((r["doc_tokens"], r["t_e2e"]) for r in rs if r["fmt"] == f)
            if not pts:  # not measured on this link (the full run measures notes etc. unshaped only)
                continue
            ax.scatter(*zip(*pts), color=col, marker=mk, s=12, alpha=0.6, label=f)
            on = sorted((r["doc_tokens"], r["t_e2e"]) for r in rs if r["fmt"] == f and r["item_id"] in common[(bw, rtt)])
            mids = [(st.mean(x for x, _ in grp), st.mean(y for _, y in grp)) for a, b in LONGQA_BUCKETS if (grp := [p for p in on if a <= p[0] < b])]
            ax.plot(*zip(*mids), color=col, linewidth=1.5)
        ax.set_xscale("log", base=2)
        style_axes(ax, link_name(bw, rtt), "document tokens", "end-to-end time (s)")
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, color=INK, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(fmts))
    fig.suptitle("Long-document QA: end-to-end time per hand-off format (points: items; lines: bucket means)", x=0.02, ha="left",
                 fontsize=10, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / (f"fig10_longqa_{label}.png" if label else "fig10_longqa.png"), bbox_inches="tight")
    plt.close(fig)


LQ_CHOICE = ("doc_text", "doc_kv")  # the same state two ways (identical answers): the receiver recomputes it, or loads it


@section
def load_name(load):
    """A receiver load: one factor for both parts, or (re-prefill, answer) slowdowns."""
    return f"re-prefill {load[0]:g}x, answer {load[1]:g}x" if isinstance(load, tuple) else f"{load:g}x"


def answer_s(r):  # the answer's seconds per token when the reply counts them, else seconds
    t = r["t_recv_gen"] - r.get("t_recv_prefill", 0.0)
    return t / r["n_answer_tokens"] if r.get("n_answer_tokens") else t


def load_pairs(base, loaded):
    """(link, load label, format) -> [(unloaded row, loaded row)] of the same document."""
    look = {(r["bw_mbps"], r["rtt_ms"], r["fmt"], r["item_id"]): r for r in base}
    pairs = {}
    for r in loaded:
        b = look.get((r["bw_mbps"], r["rtt_ms"], r["fmt"], r["item_id"]))
        if b is not None:
            pairs.setdefault((r["bw_mbps"], r["rtt_ms"], r.get("load"), r["fmt"]), []).append((b, r))
    return pairs


def measured_slowdown(base, loaded):
    """(re-prefill, answer) median loaded / unloaded ratios over every pair, the replay's measured receiver load; None
    without loaded rows that pair up."""
    ps = [p for x in load_pairs(base, loaded).values() for p in x]
    pre = [r["t_recv_prefill"] / b["t_recv_prefill"] for b, r in ps if b.get("t_recv_prefill", 0) > 1e-3]
    ans = [answer_s(r) / answer_s(b) for b, r in ps if answer_s(b) > 0]
    return (round(st.median(pre), 2), round(st.median(ans), 2)) if pre and ans else None


def longqa_controller_section(md, recs, gbps_pts, loads, rtt_s=0.002, label=None, foreign=None, loads_note=None):
    """The controller on long-document QA, replayed on held-out documents. Its choice here is doc_text (the receiver
    re-prefills the document) vs doc_kv (it loads the sender's cache): the same state, so the same answers, and only
    time differs. Profiles fit on fold 0 (kvnet.controller.folds), scored on fold 1. A held-out item's outcome = its
    measured parts (mean over the runs that measured it: compute does not depend on the link) + a modeled link
    (rtt_s + bytes / goodput) under a receiver load (the receiver's part x load; decode is not scaled, as measured).
    Policies: each fixed format; length-blind (one mean compute time per format, the midterm's profile); by length
    (assumes load 1); by length + load (told the load); oracle (the faster per item, known afterwards). loads: factors
    for both receiver parts or (re-prefill, answer) pairs; loads_note says where they come from.
    foreign = (name, records): also by length + load with a profile fit on another set's fold 0 (another dataset or
    model), to test whether a profile carries over; label names this set in the title (--longqa_extra)."""
    loads_note = loads_note or "as given (--lq_loads)"
    by = {}
    for r in recs:
        if r["fmt"] in LQ_CHOICE:
            by.setdefault((r["fmt"], r["item_id"]), []).append(r)
    ids = sorted({i for (_, i) in by if all((f, i) in by for f in LQ_CHOICE)})
    fold = record_folds([r for rs in by.values() for r in rs])
    fit_ids, test = [i for i in ids if fold[i] == 0], [i for i in ids if fold[i] == 1]
    if len(fit_ids) < 3 or not test:
        return
    train = [r for f in LQ_CHOICE for i in fit_ids for r in by[(f, i)]]
    aware, blind = Profile(train, by_length=True), Profile(train, by_length=False)
    other = Profile(foreign[1], by_length=True) if foreign else None
    other_name = f"profile from {foreign[0]}" if foreign else None
    meas = {(f, i): {k: st.mean(part_times(r)[k] for r in by[(f, i)]) for k in PARTS} | {"bytes": st.mean(r["payload_bytes"] for r in by[(f, i)])}
            for f in LQ_CHOICE for i in test}  # fmt: skip
    n = {i: by[("doc_kv", i)][0]["doc_tokens"] for i in test}

    def realized(f, i, g, load):
        m, (lp, la) = meas[(f, i)], (load if isinstance(load, tuple) else (load, load))
        return (m["sender_gen"] + m["encode"] + m["decode"] + lp * m["recv_prefill"] + la * m["recv_answer"] + rtt_s
                + m["bytes"] * 8 / (g * 1e9))  # fmt: skip

    def kv_wins(link, g, load):  # document lengths (1k-16k) the by-length profile would ship as KV, as intervals
        grid = list(range(1000, 16001, 100))
        win = [predict(aware, link, "doc_kv", x, g, 0, load) < predict(aware, link, "doc_text", x, g, 0, load) for x in grid]
        if all(win) or not any(win):
            return "every length" if all(win) else "never"
        runs = []
        for w, grp in groupby(zip(grid, win), key=lambda p: p[1]):
            xs = [x for x, _ in grp]
            if w:
                runs.append(f"{xs[0] / 1e3:.1f}k+" if xs[-1] == grid[-1] else f"{xs[0] / 1e3:.1f}-{xs[-1] / 1e3:.1f}k")
        return ", ".join(runs)

    names = ("always doc_text", "always doc_kv", "length-blind", "by length", "by length + load", "oracle")
    if other:
        names = (*names[:5], other_name, names[5])
    where_set = f"{DATASETS[subset_of(train[0])][0]}, {short(train[0]['model'])}, {gpu_short(train[0].get('gpu'))}; " if label else ""
    md.append(f"\n## Controller on long-document QA: recompute or send, per document (replay, {where_set}{len(test)} held-out documents)\n\n"
              f"Held out: {len(test)} documents of {min(n[i] for i in test)}-{max(n[i] for i in test)} tokens; profiles fit on the "
              f"other {len(fit_ids)} (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv "
              "(it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + "
              f"modeled link ({rtt_s * 1e3:g} ms + bytes / goodput) + receiver load (its re-prefill and answer, each x its "
              f"slowdown: {loads_note}). "
              "Length-blind = one mean compute time per format (the midterm's profile); by length = the by-length profile at "
              "load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document "
              "lengths the by-length + load profile would send as KV."
              + (f" {other_name} = by length + load with the profile fit on that set's fit half: does a profile carry over?" if other else "")
              + "\n\n"
              f"| goodput | receiver load | {' | '.join(names)} | doc_kv wins at | by length + load: picks | vs best fixed |\n"
              f"|---|---|{'---|' * len(names)}---|---|---|")  # fmt: skip
    gains, regret = [], {k: [] for k in names}  # regret: each policy vs the best fixed format, per setting
    for g in gbps_pts:
        link = LinkModel.from_list([[g, 0, rtt_s, 8 / (g * 1e9)]])
        for load in loads:
            pick = {
                "always doc_text": {i: "doc_text" for i in test},
                "always doc_kv": {i: "doc_kv" for i in test},
                "length-blind": {i: choose_cost(blind, link, n[i], g, 0, 1.0) for i in test},
                "by length": {i: choose_cost(aware, link, n[i], g, 0, 1.0) for i in test},
                "by length + load": {i: choose_cost(aware, link, n[i], g, 0, 1.0, load) for i in test},
                "oracle": {i: min(LQ_CHOICE, key=lambda f: realized(f, i, g, load)) for i in test},
            }
            if other:
                pick[other_name] = {i: choose_cost(other, link, n[i], g, 0, 1.0, load) for i in test}
            t = {k: st.mean(realized(p[i], i, g, load) for i in test) for k, p in pick.items()}
            best_fixed = min(t["always doc_text"], t["always doc_kv"])
            for k in names:
                regret[k].append(t[k] / best_fixed - 1)
            gains.append((g, load, regret["by length + load"][-1]))
            counts = {f: list(pick["by length + load"].values()).count(f) for f in LQ_CHOICE}
            md.append(f"| {g:g} Gbps | {load_name(load)} | {' | '.join(f'{t[k]:.2f} s' for k in names)} | {kv_wins(link, g, load)} | "
                      f"{counts} | {gains[-1][2]:+.1%} |")  # fmt: skip
    better, worse = [x for x in gains if x[2] < -0.01], [x for x in gains if x[2] > 0.01]
    where = lambda xs: ", ".join(f"{g:g} Gbps at {load_name(ld)}" for g, ld, _ in xs)  # noqa: E731
    md.append(f"\nBy length + load vs the better fixed format of each setting: more than 1% faster at {len(better)} of {len(gains)} "
              f"settings{f' ({where(better)})' if better else ''}, more than 1% slower at {len(worse)}"
              f"{f' ({where(worse)}, up to {max(x[2] for x in worse):+.1%})' if worse else ''}, within 1% elsewhere. "
              f"Each policy against the best fixed format of each setting (which fixed format that is changes), over all {len(gains)} "
              "settings:\n\n| policy | worst | mean |\n|---|---|---|")  # fmt: skip
    for k in names:
        md.append(f"| {k} | {max(regret[k]):+.1%} | {st.mean(regret[k]):+.1%} |")


DYN_STYLE = {  # policy -> (color, linestyle); validated with every pair adjacent (lines cross); told = neutral reference
    "always doc_text": ("#1baf7a", "-"),
    "static (starting conditions)": ("#eb6834", "-"),
    "online": ("#2a78d6", "-"),
    "online + jump + reprobe": (STYLE["cost"][0], "-"),
    "told": (INK2, "--"),
}


@section
def longqa_dynamic_section(md, out, recs, schedule, tokenizer=None, n_random=20):
    """The controller when the link and the receiver's load change during a run, simulated (kvnet.dynsim): the live
    estimators replayed on the held-out documents' measured parts, per policy and segment of `schedule`; the same over
    n_random random schedules; fig13 (estimates against the truth, time lost to the oracle)."""
    if tokenizer:
        recs = dynsim.count_answer_tokens(recs, tokenizer)
    try:
        world, rows, summ = dynsim.compare(recs, dynsim.parse_schedule(schedule))
    except ValueError:
        return
    docs = world.test.values()
    counted = all(d[f]["answer_tokens"] for d in docs for f in dynsim.CHOICE)
    md.append(f"\n## Controller under changing link and load (simulated, {len(world.test)} held-out documents)\n\n"
              f"kvnet.dynsim: the live controller code (OnlineLink, OnlineLoad, probes) through {len(world.msgs)} messages on the "
              f"held-out documents ({min(d['n'] for d in docs)}-{max(d['n'] for d in docs)} tokens, a seeded shuffled cycle), "
              "the link and the receiver's load following the schedule below, changed between messages. Each message costs "
              f"its document's measured parts, the receiver's x the load, plus {world.rtt_s * 1e3:g} ms + bytes / goodput on "
              f"the wire (x lognormal noise, sigma {world.noise:g}, the same draws for every policy). Profile: fit on the other "
              f"half. Static = told the starting link and load, never updated; online = estimated from its own transfers and "
              f"replies; + jump = restarts the link estimate after a {dynsim.DEFAULT_JUMP:g}x change; + reprobe = probes the "
              f"link when nothing has measured it for {dynsim.DEFAULT_REPROBE_S:g} s; told = told the true link and load before "
              f"each message. Answer tokens {'known' if counted else 'unknown (these replies predate n_answer_tokens): load samples carry answer-length noise'}. "
              "Mean end-to-end time per message, per segment:\n")  # fmt: skip
    md += dynsim.table(world, summ)
    scheds = dynsim.schedules(world.schedule, n_random)
    rob = dynsim.robustness(recs, scheds)
    md.append(f"\nOver {len(scheds)} schedules (this one and {n_random} random: 5 segments of 15-40 messages, goodput 1-20 "
              "Gbps, load 1x or 1.9x), total time over the told policy's:\n\n| policy | mean | worst |\n|---|---|---|")  # fmt: skip
    for name, xs in rob.items():
        if name != "told":
            md.append(f"| {name} | {st.mean(xs):+.1%} | {max(xs):+.1%} |")
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1, 0.8, 1.4]})
    x = np.arange(len(world.msgs))
    edges = np.cumsum([0] + [n for n, _, _ in world.schedule])
    for ax in axes:
        for k in range(1, len(edges) - 1):
            ax.axvline(edges[k] - 0.5, color=INK2, linewidth=0.8, linestyle=":")
    for k, (n, g, load) in enumerate(world.schedule):
        axes[0].text((edges[k] + edges[k + 1]) / 2 - 0.5, 1.02, f"{g:g} Gbps, {load:g}x", transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=7.5, color=INK2)  # fmt: skip
    truth = rows["told"]
    axes[0].step(x, [r["gbps"] for r in truth], where="mid", color=INK, linewidth=1.5, label="true")
    axes[1].step(x, [r["load"] for r in truth], where="mid", color=INK, linewidth=1.5, label="true")
    for name in ("online", "online + jump + reprobe"):
        col, ls = DYN_STYLE[name]
        rs = rows[name]
        axes[0].plot(x, [r["g_est"] for r in rs], color=col, linestyle=ls, linewidth=1.5, label=f"{name}: estimate")
        axes[1].plot(x, [r["load_est"] for r in rs], color=col, linestyle=ls, linewidth=1.5, label=f"{name}: estimate")
    probes = [r for r in rows["online + jump + reprobe"] if r["t_probe"] > 0]
    axes[0].scatter([r["j"] for r in probes], [r["g_est"] for r in probes], marker="o", s=22, color=DYN_STYLE["online + jump + reprobe"][0],
                    edgecolor="white", linewidth=0.8, zorder=3, label="re-probe")  # fmt: skip
    style_axes(axes[0], "Link goodput: true vs estimated", "", "Gbps")
    style_axes(axes[1], "Receiver load: true vs estimated", "", "slowdown (x)")
    axes[0].set_ylim(0, max(g for _, g, _ in world.schedule) * 1.25)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
    oracle = [r["t_e2e"] for r in rows["oracle"]]
    ends = []
    for name, (col, ls) in DYN_STYLE.items():
        lost = np.cumsum([r["t_e2e"] - o for r, o in zip(rows[name], oracle)])
        axes[2].plot(x, lost, color=col, linestyle=ls, linewidth=2 if name == "online + jump + reprobe" else 1.5, label=name)
        ends.append((lost[-1], name))
    lo, hi = axes[2].get_ylim()
    placed = []  # direct labels at the right end, bottom up, each at least 6% of the axis above the last
    for y, name in sorted(ends):
        placed.append(max(y, placed[-1] + (hi - lo) * 0.06) if placed else y)
        axes[2].annotate(f"{name} {y:.0f} s", (x[-1], placed[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                         color=INK2, va="center")  # fmt: skip
    style_axes(axes[2], "Time lost to the per-message oracle (cumulative)", "message", "seconds")
    axes[2].legend(frameon=False, fontsize=7, loc="upper left")
    for ax in axes:
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, color=INK, fontweight="bold", pad=14 if ax is axes[0] else 6)
    fig.tight_layout()
    fig.savefig(out / "fig13_controller_dynamic.png", bbox_inches="tight")
    plt.close(fig)


@section
def longqa_load_section(md, base, loaded, label=None):
    """Receiver load on long documents, measured: rows next to kvnet.gpu_load (--load_label) paired with unloaded rows
    of the same link, format and document. Per part, the median loaded / unloaded ratio: re-prefill (doc_text), answer
    (per answer token when both replies count them), decode, and the sender's read as a check (its host is not loaded).
    The controller's replay uses these medians (measured_slowdown)."""
    pairs = load_pairs(base, loaded)
    if not pairs:
        return
    med = lambda xs: f"{st.median(xs):.2f}x" if xs else "-"  # noqa: E731

    md.append(f"\n## Receiver load on long documents (measured{', ' + label if label else ''})\n\n"
              "Rows next to kvnet.gpu_load paired with unloaded rows of the same link, format and document; median loaded / "
              "unloaded ratio per part (answer: per answer token when the replies count them). The sender's read runs on the "
              "other host, so its ratio is a check (~1x).\n\n"
              "| link | load | format | n | re-prefill | answer | decode | sender read (check) | e2e unloaded | e2e loaded |\n"
              "|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for (bw, rtt, load, f), ps in sorted(pairs.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0] or 0, kv[0][2], kv[0][3])):
        pre = [r["t_recv_prefill"] / b["t_recv_prefill"] for b, r in ps if b.get("t_recv_prefill", 0) > 1e-3]  # doc_kv: none
        dec = [r["t_decode"] / b["t_decode"] for b, r in ps if b["t_decode"] > 1e-3]
        per_tok = all(b.get("n_answer_tokens") and r.get("n_answer_tokens") for b, r in ps)
        ans = [answer_s(r) / answer_s(b) for b, r in ps if answer_s(b) > 0]
        md.append(f"| {link_name(bw, rtt)} | {load} | {f} | {len(ps)} | {med(pre)} | {med(ans)}{'' if per_tok else ' (per answer)'} | "
                  f"{med(dec)} | {med([r['t_sender_gen'] / b['t_sender_gen'] for b, r in ps])} | "
                  f"{st.mean(b['t_e2e'] for b, _ in ps):.2f} s | {st.mean(r['t_e2e'] for _, r in ps):.2f} s |")  # fmt: skip


@section
def longqa_dynamic_live_section(md, out, rows, rtt_s=0.002):
    """scripts/longqa_dynamic.sh: the controller live while the link and the receiver's load change between messages
    (kvnet.agent --schedule), on held-out documents. Per segment, mean end-to-end time of: always doc_text, always
    doc_kv and the per-document oracle (the fixed pass: both hand-offs of every document, under its message's
    conditions); the controller told each segment's conditions, and one tuned for the first segment's (static), both
    replayed on the fixed pass with the live controller's profile (told: goodput = the segment's measured doc_kv
    transfers, load = its median observed / predicted receiver time, what a perfect online estimate converges to); and
    the live controller (the cost pass: same documents and schedule, a separate run, told nothing). fig14: its
    estimates against the measured conditions, and time lost to the oracle per message."""
    rows = [r for r in rows if r.get("schedule") and r["item_id"] > 0]
    for sched in sorted({r["schedule"] for r in rows}):
        fx = {(r["fmt"], r["item_id"]): r for r in rows if r["schedule"] == sched and not r.get("controller")}
        lv = {r["item_id"]: r for r in rows if r["schedule"] == sched and r.get("controller")}
        ids = sorted(i for i in lv if ("doc_text", i) in fx and ("doc_kv", i) in fx)
        if not ids:
            md.append(f"\n(--longqa_dynamic: schedule {sched} needs a fixed pass with doc_text + doc_kv and a cost pass on the "
                      "same documents: section skipped)")  # fmt: skip
            continue
        segs = [(int(n), float(bw), load) for n, bw, load in (x.split(":") for x in sched.split(","))]
        seg_of = {i: fx[("doc_kv", i)]["segment"] for i in ids}
        ref = lv[ids[0]]["controller"].get("profile") or {}
        prof = load_profile(ref["path"])[0] if ref.get("path") and Path(ref["path"]).exists() else None
        if prof is not None and ref.get("sha256") and file_sha256(ref["path"]) != ref["sha256"]:
            prof = None  # not the profile that decided: no replay rather than a wrong one
        cond = {}  # segment -> (goodput Gbps, load factor) as measured on the fixed pass
        for k in sorted(set(seg_of.values())):
            ks = [i for i in ids if seg_of[i] == k]
            g = st.median(fx[("doc_kv", i)]["payload_bytes"] * 8 / fx[("doc_kv", i)]["t_xfer"] for i in ks) / 1e9
            ld = None
            if prof is not None:
                ratios = [fx[(f, i)]["t_recv_gen"] / prof.fmts[f].receiver(ctx_tokens(fx[(f, i)]), fx[(f, i)].get("n_answer_tokens"))
                          for f in LQ_CHOICE for i in ks if f in prof.fmts and prof.fmts[f].parts]  # fmt: skip
                ld = st.median(ratios) if ratios else None
            cond[k] = (g, ld)

        def pick(i, g, ld):  # the by-length profile's choice at goodput g (Gbps) and load factor ld
            link = LinkModel.from_list([[g, 0, rtt_s, 8 / (g * 1e9)]])
            return min(LQ_CHOICE, key=lambda f: predict(prof, link, f, ctx_tokens(fx[(f, i)]), g, 0, ld))

        t = lambda f, i: fx[(f, i)]["t_e2e"]  # noqa: E731
        series = {"always doc_text": {i: t("doc_text", i) for i in ids}, "always doc_kv": {i: t("doc_kv", i) for i in ids}}
        if prof is not None and all(ld is not None for _, ld in cond.values()):
            g0, l0 = cond[seg_of[ids[0]]]
            series["static (starting conditions)"] = {i: t(pick(i, g0, l0), i) for i in ids}
            series["told"] = {i: t(pick(i, *cond[seg_of[i]]), i) for i in ids}
        series["live controller"] = {i: lv[i]["t_e2e"] for i in ids}
        series["oracle"] = {i: min(t("doc_text", i), t("doc_kv", i)) for i in ids}
        names = list(series)
        md.append(f"\n## Controller live under changing link and load ({len(ids)} held-out documents, schedule {sched})\n\n"
                  "Conditions changed between messages (scripts/longqa_dynamic.sh). Fixed pass: doc_text and doc_kv for every "
                  "document; static / told: the live controller's profile replayed on the fixed pass, told the first segment's "
                  "/ each segment's conditions as measured there (goodput from the doc_kv transfers, load = observed / "
                  "predicted receiver time); live controller: a separate run on the same documents and schedule, told "
                  "nothing. Mean end-to-end time per message.\n\n"
                  f"| segment | n | measured goodput | load factor | {' | '.join(names)} | live picks: doc_kv | live estimates: goodput, load (median) |\n"
                  f"|---|---|---|---|{'---|' * len(names)}---|---|")  # fmt: skip
        for k, (n, bw, load) in enumerate(segs):
            ks = [i for i in ids if seg_of[i] == k]
            if not ks:
                continue
            g, ld = cond[k]
            est_g = [lv[i]["controller"]["link"].get("goodput_mbps") for i in ks if lv[i]["controller"]["link"].get("goodput_mbps")]
            est_l = [lv[i]["controller"]["load"]["factor"] for i in ks if lv[i]["controller"].get("load")]
            name = f"{k}: {'unshaped' if bw == 0 else f'{bw / 1e3:g} Gbps'}, {load}"
            md.append(f"| {name} | {len(ks)} | {g:.2f} Gbps | {'-' if ld is None else f'{ld:.2f}x'} | "
                      + " | ".join(f"{st.mean(series[x][i] for i in ks):.2f} s" for x in names)
                      + f" | {sum(lv[i]['fmt'] == 'doc_kv' for i in ks)} | "
                      f"{f'{st.median(est_g) / 1e3:.2f} Gbps' if est_g else '-'}, {f'{st.median(est_l):.2f}x' if est_l else '-'} |")  # fmt: skip
        tot = {x: sum(series[x].values()) for x in names}
        md.append(f"| total | {len(ids)} | | | " + " | ".join(f"{tot[x]:.0f} s ({tot[x] / tot['oracle'] - 1:+.1%})" for x in names) + " | | |")
        reprobes = [lv[i]["controller"]["t_reprobe"] for i in ids if lv[i]["controller"].get("t_reprobe") is not None]
        md.append(f"\nLive controller: {len(reprobes)} re-probes ({sum(reprobes) * 1e3:.0f} ms in all), median decision "
                  f"{st.median(lv[i]['t_decide'] for i in ids) * 1e3:.1f} ms. Totals in brackets: over the oracle.")  # fmt: skip
        fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.6), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1, 0.8, 1.4]})
        x = np.arange(len(ids))
        edges = [j for j in range(1, len(ids)) if seg_of[ids[j]] != seg_of[ids[j - 1]]]
        for ax in axes:
            for e in edges:
                ax.axvline(e - 0.5, color=INK2, linewidth=0.8, linestyle=":")
        live_col = DYN_STYLE["online + jump + reprobe"][0]
        axes[0].step(x, [cond[seg_of[i]][0] for i in ids], where="mid", color=INK, linewidth=1.5, label="measured (fixed pass)")
        axes[0].plot(x, [(lv[i]["controller"]["link"].get("goodput_mbps") or np.nan) / 1e3 for i in ids], color=live_col, linewidth=1.5,
                     label="live estimate")  # fmt: skip
        rp = [j for j, i in enumerate(ids) if lv[i]["controller"].get("t_reprobe") is not None]
        if rp:
            axes[0].scatter(rp, [(lv[ids[j]]["controller"]["link"].get("goodput_mbps") or np.nan) / 1e3 for j in rp], marker="o", s=22,
                            color=live_col, edgecolor="white", linewidth=0.8, zorder=3, label="re-probe")  # fmt: skip
        axes[2].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if all(ld is not None for _, ld in cond.values()):
            axes[1].step(x, [cond[seg_of[i]][1] for i in ids], where="mid", color=INK, linewidth=1.5, label="measured")
        axes[1].plot(x, [lv[i]["controller"]["load"]["factor"] if lv[i]["controller"].get("load") else np.nan for i in ids],
                     color=live_col, linewidth=1.5, label="live estimate")  # fmt: skip
        style_axes(axes[0], "Link goodput: measured vs the live controller's estimate", "", "Gbps")
        style_axes(axes[1], "Receiver load (observed / profiled receiver time)", "", "factor (x)")
        axes[0].legend(frameon=False, fontsize=7, loc="upper right", ncol=3)
        cols = {"always doc_text": DYN_STYLE["always doc_text"], "always doc_kv": ("#e87ba4", "-"),
                "static (starting conditions)": DYN_STYLE["static (starting conditions)"], "told": DYN_STYLE["told"],
                "live controller": (live_col, "-")}  # fmt: skip
        oracle = [series["oracle"][i] for i in ids]
        for name, (col, ls) in cols.items():
            if name in series:
                lost = np.cumsum([series[name][i] - o for i, o in zip(ids, oracle)])
                axes[2].plot(x, lost, color=col, linestyle=ls, linewidth=2 if name == "live controller" else 1.5, label=name)
        style_axes(axes[2], "Time lost to the per-document oracle (cumulative)", "message", "seconds")
        axes[2].legend(frameon=False, fontsize=7, loc="upper left")
        for ax in axes:
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, color=INK, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out / "fig14_controller_dynamic_live.png", bbox_inches="tight")
        plt.close(fig)


@section
def longqa_live_section(md, live, fixed, oom_rows=()):
    """The controller live on long documents (scripts/longqa_controller.sh): per link and receiver load, its picks,
    end-to-end time and F1, against every format it could pick measured on the same documents in a fixed-format run
    (--longqa, same GPU, model and dataset) at the same link and load, when there is one: the best fixed format and the
    per-document oracle, on the documents both measured (n paired; the live e2e and F1 there too). Also what it believed
    (link estimate, load factor: median over its decisions, and at the last one) and what deciding cost (decision
    time, re-probes). live - best fixed: per paired document, with a 95% bootstrap interval over documents; the best
    fixed format is picked afterwards on these documents and the oracle takes each document's faster of two noisy
    measurements from another run, so both are optimistic baselines (the oracle a lower bound). oom: documents whose
    live pick the receiver could not fit (oom_rows), left out of the paired numbers. Item 0 is warmup."""
    rows = [r for r in live if r.get("controller") and r.get("task") == "longqa" and r["item_id"] > 0 and not r.get("oom")]
    if not rows:
        return
    key = lambda r: (gpu_short(r.get("gpu")), r["model"], subset_of(r), r["bw_mbps"], r["rtt_ms"], r.get("load") or "none")  # noqa: E731
    look = {(*key(r), r["fmt"], r["item_id"]): r for r in fixed if not r.get("controller") and not r.get("oom")}
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    med = lambda xs: st.median(xs) if xs else None  # noqa: E731
    md.append("\n## Controller live on long-document QA (held-out documents)\n\n"
              "Per link and receiver load: the controller's picks and mean end-to-end time and F1; best fixed / oracle = the "
              "formats it could pick, measured on the same documents in a fixed-format run at the same link and load (- when "
              "there is none); link and load = its own estimates (median over decisions, last decision); decision = median "
              "per message, re-probes included.\n\n"
              "| link | receiver | n | oom | picks | live: e2e, F1 | paired n: live e2e, F1 | best fixed: e2e | live - best fixed (95% CI) | "
              "oracle (lower bound): e2e | link estimate | re-prefill load factor (median, last) | decision | re-probes |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    several = len({k[:3] for k in groups}) > 1
    for k, rs in sorted(groups.items(), key=lambda kv: (kv[0][:3], kv[0][4] or 0, kv[0][3] or 0, kv[0][5])):
        gpu, model, subset, bw, rtt, load = k
        rs = sorted(rs, key=lambda r: r["item_id"])
        choices = rs[0]["controller"].get("choices") or sorted({r["fmt"] for r in rs})
        picks = {f: sum(r["fmt"] == f for r in rs) for f in choices if any(r["fmt"] == f for r in rs)}
        paired = [r for r in rs if all((*k, f, r["item_id"]) in look for f in choices)]  # documents the fixed run measured too
        best = oracle = both = gap = "-"
        if paired:
            ids = [r["item_id"] for r in paired]
            e2e = {f: st.mean(look[(*k, f, i)]["t_e2e"] for i in ids) for f in choices}
            f = min(e2e, key=e2e.get)
            both = f"{len(paired)}: {st.mean(r['t_e2e'] for r in paired):.2f} s, {st.mean(r['f1'] for r in paired):.2f}"
            best = f"{f} {e2e[f]:.2f} s"
            d = np.array([r["t_e2e"] - look[(*k, f, r["item_id"])]["t_e2e"] for r in paired])
            lo, hi = ci95(d[boot_idx(len(d))].mean(1))
            gap = f"{d.mean():+.2f} s ({lo:+.2f} to {hi:+.2f})"
            oracle = f"{st.mean(min(look[(*k, f, i)]['t_e2e'] for f in choices) for i in ids):.2f} s"
        g = med([r["controller"]["link"].get("goodput_mbps") for r in rs if r["controller"]["link"].get("goodput_mbps")])
        lf = [r["controller"]["load"]["factor"] for r in rs if r["controller"].get("load")]
        reprobes = [r["controller"]["t_reprobe"] for r in rs if r["controller"].get("t_reprobe") is not None]
        name = "unlabeled" if bw is None or rtt is None else link_name(bw, rtt)
        if several:
            name = f"{gpu}, {short(model)}, {DATASETS.get(subset, (subset,))[0].split(',')[0]}: {name}"
        n_oom = sum(key(r) == k for r in oom_rows)
        md.append(f"| {name} | {load} | {len(rs)} | {n_oom} | {picks} | {st.mean(r['t_e2e'] for r in rs):.2f} s, {st.mean(r['f1'] for r in rs):.2f} | "
                  f"{both} | {best} | {gap} | {oracle} | {'-' if g is None else f'{g / 1e3:.2f} Gbps'} | "
                  f"{f'{st.median(lf):.2f}, {lf[-1]:.2f}' if lf else '-'} | {st.median(r['t_decide'] for r in rs) * 1e3:.1f} ms | "
                  f"{f'{len(reprobes)}, {sum(reprobes) * 1e3:.0f} ms total' if reprobes else '0'} |")  # fmt: skip


@section
def drift_section(md, drift, fixed):
    """Drift check (session.sh drift): 20 documents run again, text and cache at the live controller's link, just before
    it, against the same documents, format and link in the fixed run hours earlier (same pair and model). Per format: the
    median again / first ratio of end-to-end and of transfer time (a NIC's burst credits running out would show there)
    with 95% bootstrap intervals over documents, and how often the answer is identical (greedy decoding: it should
    be). A ratio near 1 bounds how much of a live-vs-fixed gap the machines' own drift could explain."""
    key = lambda r: (gpu_short(r.get("gpu")), r["model"], subset_of(r), r["bw_mbps"], r["rtt_ms"], r["fmt"], r["item_id"])  # noqa: E731
    look = {key(r): r for r in fixed if not r.get("load") and not r.get("controller")}
    groups = {}
    for r in drift:
        if (b := look.get(key(r))) is not None:
            groups.setdefault(key(r)[:6], []).append((b, r))
    if not groups:
        return
    md.append("\n## Drift check: the same documents again, just before the live controller\n\n"
              "Again / first = the drift run over the fixed run hours earlier, same documents, format, link and machines; median "
              "of per-document ratios, 95% bootstrap interval over documents.\n\n"
              "| pair | model | link | format | n | e2e: again / first (95% CI) | transfer: again / first (95% CI) | identical answers |\n"
              "|---|---|---|---|---|---|---|---|")  # fmt: skip
    for (gpu, model, _, bw, rtt, f), ps in sorted(groups.items()):
        def ratio(k):
            x = np.array([r[k] / b[k] for b, r in ps if b[k] > 0])
            if not len(x):
                return "-"
            lo, hi = ci95(np.median(x[boot_idx(len(x))], axis=1))
            return f"{np.median(x):.3f} ({lo:.3f}-{hi:.3f})"
        same = st.mean(b["answer"] == r["answer"] for b, r in ps)
        md.append(f"| {gpu} | {short(model)} | {link_name(bw, rtt)} | {f} | {len(ps)} | {ratio('t_e2e')} | {ratio('t_xfer')} | {same:.0%} |")


@section
def sections(md, out, args):
    """Every long-document section, from --longqa, --longqa_live and --longqa_dynamic (see __main__)."""
    oom = {}  # rows the receiver could not process (out of GPU memory): counted, then left out of every section

    def rows(paths):  # every input is read first: its documents set the folds (register_docs) before any section runs
        raw = load_jsonl(*paths)
        register_docs(raw)
        rs = [r for r in raw if r["item_id"] > 0]
        for r in rs:
            if r.get("oom"):
                key = (gpu_short(r.get("gpu")), short(r["model"]), subset_of(r), r["fmt"], r.get("bw_mbps"), r.get("load") or "none")
                oom.setdefault(key, []).append(r.get("doc_tokens"))
        return [r for r in rs if not r.get("oom")]

    lq_all = rows(args.longqa)
    extra_all = rows(getattr(args, "longqa_extra", []))
    live = rows(args.longqa_live) if args.longqa_live else []
    dyn = rows(args.longqa_dynamic) if args.longqa_dynamic else []
    if len(models := sorted({r["model"] for r in lq_all})) > 1:
        raise ValueError(f"--longqa mixes models {models}: other models go in --longqa_extra")
    if len(gpus := sorted({gpu_short(r.get("gpu")) for r in lq_all})) > 1:
        raise ValueError(f"--longqa mixes GPUs {gpus}: other machine pairs go in --longqa_extra")
    lq = [r for r in lq_all if not r.get("load")]  # rows next to kvnet.gpu_load get their own section
    slow = measured_slowdown(lq, [r for r in lq_all if r.get("load")])  # the primary set's, measured next to gpu_load
    assumed = (args.lq_loads, f"{max(args.lq_loads):g}x, the midterm's re-prefill slowdown next to kvnet.gpu_load, "
               "applied to the answer too (assumed: no loaded pass here)")  # fmt: skip

    def loads_for(own):  # a set's measured slowdowns, else the primary set's, else the assumed factors
        if own:
            return [1.0, own], "measured on this set's loaded passes (median loaded / unloaded, per part)"
        if slow:
            return [1.0, slow], "the primary set's, measured on its loaded passes (this set has none)"
        return assumed

    if lq:
        longqa_section(md, out, lq, args.f1_tol)
        loads, note = loads_for(slow)
        longqa_controller_section(md, lq, args.lq_gbps, loads, loads_note=note)
        escalation_docs_section(md, out, lq)
        longqa_dynamic_section(md, out, lq, args.lq_schedule, args.lq_tokenizer)
    if any(r.get("load") for r in lq_all):
        longqa_load_section(md, lq, [r for r in lq_all if r.get("load")])
    extra = [r for r in extra_all if not r.get("load")]
    if extra:
        primary = None  # the primary set's fit half: the profile the other sets are replayed with too
        if lq:
            fold = record_folds(lq)
            primary = (f"{DATASETS[subset_of(lq[0])][0]}, {short(lq[0]['model'])}, {gpu_short(lq[0].get('gpu'))}",
                       [r for r in lq if r["fmt"] in LQ_CHOICE and fold[r["item_id"]] == 0])  # fmt: skip
        for gpu, model, subset in sorted({(gpu_short(r.get("gpu")), r["model"], subset_of(r)) for r in extra}):
            rs = [r for r in extra if (gpu_short(r.get("gpu")), r["model"], subset_of(r)) == (gpu, model, subset)]
            label = f"{subset.split('_')[0]}_{short(model).lower().replace('qwen3-', '')}"  # e.g. hotpotqa_1.7b, _l4 on an L4
            label += f"_{gpu.lower()}" if gpu != "?" else ""
            longqa_section(md, out, rs, args.f1_tol, label)
            loaded = [r for r in extra_all if r.get("load") and (gpu_short(r.get("gpu")), r["model"], subset_of(r)) == (gpu, model, subset)]
            loads, note = loads_for(measured_slowdown(rs, loaded))
            longqa_controller_section(md, rs, args.lq_gbps, loads, label=label, foreign=primary, loads_note=note)
            escalation_docs_section(md, out, rs, label)
            if loaded:  # the other pairs' loaded passes, against their own unloaded rows
                longqa_load_section(md, rs, loaded, label)
    if live:
        live_oom = [r for r in load_jsonl(*args.longqa_live) if r.get("oom") and r["item_id"] > 0 and r.get("controller")]
        longqa_live_section(md, live, lq_all + extra_all, live_oom)
    if dyn:
        longqa_dynamic_live_section(md, out, dyn)
    if getattr(args, "longqa_drift", None):
        drift_section(md, rows(args.longqa_drift), lq_all + extra_all)
    agreement_section(md, lq_all + extra_all + live)
    if oom:
        md.append("\n## Long documents the receiver could not process (out of GPU memory)\n\nLeft out of every long-document "
                  "section above.\n\n| GPU | model | dataset | format | link | receiver load | documents | their lengths (tokens) |\n"
                  "|---|---|---|---|---|---|---|---|")  # fmt: skip
        for (gpu, model, subset, f, bw, load), ns in sorted(oom.items(), key=lambda kv: tuple(map(str, kv[0]))):
            name = "unlabeled" if bw is None else ("unshaped" if bw == 0 else f"{bw:g} Mbps")
            md.append(f"| {gpu} | {model} | {DATASETS.get(subset, (subset,))[0]} | {f} | {name} | {load} | {len(ns)} | "
                      f"{', '.join(str(n) for n in sorted(x for x in ns if x))} |")  # fmt: skip


AGREE = (  # (comparison, what varies, the rows on each side, what to expect)
    ("cache vs re-read: doc_kv vs doc_text", "fmt", lambda r: r["fmt"] == "doc_kv", lambda r: r["fmt"] == "doc_text", "identical"),
    ("each shaped link vs unshaped", "bw", lambda r: (r["bw_mbps"] or 0) > 0, lambda r: r["bw_mbps"] == 0, "identical"),
    ("receiver under GPU load vs alone", "load", lambda r: r.get("load"), lambda r: not r.get("load"), "identical"),
    ("controller live vs the fixed run", "live", lambda r: r.get("controller"), lambda r: not r.get("controller"), "identical"),
    ("L4 / L40S vs T4", "gpu", lambda r: gpu_short(r.get("gpu")) not in ("T4", "?"), lambda r: gpu_short(r.get("gpu")) == "T4",
     "close (other GPU kernels round differently)"),
)


def agreement_section(md, rows):
    """What a document's answer depends on. The receiver answers greedily, so the same state gives the same answer: the
    cache and the re-read document (the same state two ways), any link, any receiver load and the live controller must
    all reproduce the fixed run's answer exactly; another GPU model computes in a different order and may differ
    slightly. Pairs = the same document, model, dataset and everything else but the one thing compared. Then: how often
    an answer stopped at its token cap."""
    def key(r, vary):
        k = {"gpu": gpu_short(r.get("gpu")), "model": r["model"], "subset": subset_of(r), "bw": r["bw_mbps"],
             "load": r.get("load") or "none", "fmt": r["fmt"], "item": r["item_id"], "live": bool(r.get("controller"))}  # fmt: skip
        k.pop(vary)
        return tuple(k.items())

    rows = [r for r in rows if r["fmt"] in LQ_CHOICE]  # the two lossless hand-offs of the same state
    out = []
    for name, vary, left, right, expect in AGREE:
        base = {key(r, vary): r for r in rows if right(r)}
        ps = [(r, base[key(r, vary)]) for r in rows if left(r) and key(r, vary) in base]
        if vary == "fmt":  # doc_kv vs doc_text: the fixed runs (the live controller picks one per document)
            ps = [(a, b) for a, b in ps if not a.get("controller")]
        if ps:
            same = sum(a["answer"] == b["answer"] for a, b in ps)
            df = [abs(a["f1"] - b["f1"]) for a, b in ps]
            out.append(f"| {name} | {expect} | {len(ps)} | {same} ({same / len(ps):.0%}) | {st.mean(d < 1e-9 for d in df):.0%} | "
                       f"{st.mean(df):.3f} |")  # fmt: skip
    if out:
        md.append("\n## What a document's answer depends on\n\nThe receiver answers greedily, so the same state must give the "
                  "same answer: pairs of the same document (model, dataset, link, load, GPU) differing only in the thing "
                  "compared.\n\n| comparison | expected | pairs | identical answers | same F1 | mean F1 change |\n"
                  "|---|---|---|---|---|---|\n" + "\n".join(out))  # fmt: skip
    caps = {}
    for r in rows:
        if not r.get("controller") and not r.get("load") and r["bw_mbps"] == 0 and cut_off(r) is not None:  # each document once
            caps.setdefault((short(r["model"]), DATASETS.get(subset_of(r), (subset_of(r),))[0], r["fmt"]), []).append(cut_off(r))
    if caps:
        md.append("\nAnswers at the token cap (the receiver's answer limit; such an answer may be cut short):\n\n"
                  "| model | dataset | format | answers | at the cap |\n|---|---|---|---|---|")  # fmt: skip
        for (m, ds, f), cs in sorted(caps.items()):
            md.append(f"| {m} | {ds} | {f} | {len(cs)} | {st.mean(cs):.1%} |")


SIGNALS = {"answer_min_prob": "least likely answer token", "answer_logprob": "mean log-probability of the answer"}


@section
def escalation_docs_section(md, out, recs, label=None, qs=(0.1, 0.25, 0.5), n_draws=2000, seed=0):
    """Answer quality and latency on documents: send the cache (doc_kv); when the receiver's confidence in its answer is
    low, the sender's notes follow (higher F1 on the pilot, at about twice the time). Confidence = SIGNALS (from the
    receiver's own token probabilities, free). Thresholds = fit-half quantiles (escalate the q least confident), scored
    on the held-out half (kvnet.controller.folds). An escalated document costs doc_kv's e2e plus notes' whole e2e (the
    notes prompt is a different read, so nothing is shared: conservative). Notes are KB-size, so a link that did not
    measure them takes them from the unshaped run. Against always doc_kv, always notes, the oracle (escalate exactly
    where notes score higher) and random escalation of as many documents (n_draws draws). fig15b: quality vs latency
    of these policies on the unshaped link, with 95% intervals."""
    kv = [r for r in recs if r["fmt"] == "doc_kv" and r.get("answer_min_prob") is not None]
    notes = {(r["bw_mbps"], r["item_id"]): r for r in recs if r["fmt"] == "notes"}
    if not kv or not notes:
        return  # records from before replies carried the receiver's confidence (the pilot), or no notes measured
    fold = record_folds(recs)
    where = f"{DATASETS[subset_of(recs[0])][0]}, {short(recs[0]['model'])}, {gpu_short(recs[0].get('gpu'))}; " if label else ""
    md.append(f"\n## Escalate on low receiver confidence: answer quality and latency on documents ({where}held-out half)\n\n"
              "Send the cache; when the receiver's confidence in its answer is below a threshold set on the fit half (escalate "
              "the q least confident there), the sender's notes follow and the receiver answers from them; an escalated "
              "document pays for both. Random = escalating as many held-out documents at random "
              f"({n_draws} draws: mean F1, 5-95% range); P = share of random draws with at least the policy's F1.\n\n"
              "| link | signal | q | escalated | mean F1 | mean e2e | random escalation: F1 | P |\n|---|---|---|---|---|---|---|---|")  # fmt: skip
    rng = random.Random(seed)
    curves = {}
    for bw, rtt in sorted({(r["bw_mbps"], r["rtt_ms"]) for r in kv}, key=lambda k: (k[1] or 0, k[0] or 0)):
        at = {r["item_id"]: r for r in kv if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)}
        nt = {i: notes.get((bw, i)) or notes.get((0.0, i)) or notes.get((0, i)) for i in at}
        ids = [i for i in at if nt[i] is not None]
        fit, test = [i for i in ids if fold[i] == 0], [i for i in ids if fold[i] == 1]
        if len(fit) < 3 or len(test) < 2:
            continue
        name = link_name(bw, rtt)

        def outcome(esc):  # (mean F1, mean e2e) on the held-out half
            return (st.mean(nt[i]["f1"] if i in esc else at[i]["f1"] for i in test),
                    st.mean(at[i]["t_e2e"] + (nt[i]["t_e2e"] if i in esc else 0) for i in test))  # fmt: skip

        base = {"always doc_kv": set(), "always notes": set(test), "oracle": {i for i in test if nt[i]["f1"] > at[i]["f1"]}}
        for k, esc in base.items():
            f1, t = outcome(esc)
            md.append(f"| {name} | {k} | - | {len(esc) / len(test):.0%} | {f1:.3f} | {t:.2f} s | - | - |")
            curves.setdefault((bw, rtt), {})[k] = (esc, f1, t)
        for sig, sig_name in SIGNALS.items():
            for q in qs:
                thr = float(np.quantile([at[i][sig] for i in fit], q))
                esc = {i for i in test if at[i][sig] < thr}
                f1, t = outcome(esc)
                rand = p = "-"
                if esc and len(esc) < len(test):
                    draws = sorted(outcome(set(rng.sample(test, len(esc))))[0] for _ in range(n_draws))
                    rand = f"{st.mean(draws):.3f} ({draws[n_draws // 20]:.3f}-{draws[-n_draws // 20 - 1]:.3f})"
                    p = f"{sum(d >= f1 for d in draws) / n_draws:.3f}"
                md.append(f"| {name} | {sig_name} | {q:g} | {len(esc) / len(test):.0%} | {f1:.3f} | {t:.2f} s | {rand} | {p} |")
                if sig == "answer_min_prob":
                    curves[(bw, rtt)][f"escalate {q:.0%}"] = (esc, f1, t)  # the q least confident (fit half)
    unshaped = next((k for k in curves if k[0] == 0), next(iter(curves), None))
    if unshaped is None:
        return
    bw, rtt = unshaped
    at = {r["item_id"]: r for r in kv if (r["bw_mbps"], r["rtt_ms"]) == unshaped}
    test = [i for i in at if fold[i] == 1 and (notes.get((bw, i)) or notes.get((0.0, i)) or notes.get((0, i)))]
    nt = {i: notes.get((bw, i)) or notes.get((0.0, i)) or notes.get((0, i)) for i in test}
    idx = boot_idx(len(test))
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=200)
    for k, (esc, f1, t) in curves[unshaped].items():
        fs = np.array([nt[i]["f1"] if i in esc else at[i]["f1"] for i in test])
        ts = np.array([at[i]["t_e2e"] + (nt[i]["t_e2e"] if i in esc else 0) for i in test])
        (fl, fh), (tl, th) = ci95(fs[idx].mean(1)), ci95(ts[idx].mean(1))
        col, mk = (LQ_STYLE["doc_kv"] if k == "always doc_kv" else LQ_STYLE["notes"] if k == "always notes"
                   else (INK2, "o") if k == "oracle" else (STYLE["cost"][0], "X"))  # fmt: skip
        ax.errorbar([t], [f1], xerr=[[t - tl], [th - t]], yerr=[[f1 - fl], [fh - f1]], color=col, marker=mk, capsize=2,
                    linewidth=1.2, linestyle="none", markersize=8 if mk == "X" else 6,
                    markerfacecolor="white" if k == "oracle" else col)  # fmt: skip
        ax.annotate(k, (t, f1), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK2)
    style_axes(ax, f"Answer quality vs latency on documents, held-out half ({link_name(bw, rtt)}; escalate q = the q least confident)",
               "mean end-to-end time (s; 95% bootstrap)", "mean F1 (95% bootstrap)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / (f"fig15b_quality_latency_docs_{label}.png" if label else "fig15b_quality_latency_docs.png"))
    plt.close(fig)
