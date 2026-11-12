"""Compute pass + bandwidth pass -> midterm tables and figures.

  uv run python -m kvnet.analyze --compute results/compute_*.jsonl --bw results/bw.jsonl --out results/midterm

e2e(item, fmt, link) = measured compute (sender gen + encode + decode + judger) + LinkModel.t(measured payload bytes).
Controller replay: profile fit on even item ids, evaluated on odd ones (no in-sample numbers).
chain_* records in --compute add the KV-of-text section (fig5): same reasoning, text vs KV hand-off.
--bench (kvnet.handoff_bench) adds send-state vs recompute per context length (fig6), measured hand-offs across
machines (fig7) and the two-panel midterm figure (fig_midterm.png/.pdf); --iperf adds a multi-stream ceiling.
--causal (a kv_full + kv_drop_* pass) adds the causal test of Critic-template copying; keep those records out of
--compute, which would change the figures and every section above. Bench rows with a "load" label (handoff_bench
--load, next to kvnet.gpu_load) feed only the receiver-under-load section; --stress adds the stressor's throughput.
--sustain (iperf3 -t 300 -i 10 -J) adds whether the multi-stream rate holds or was burst credit (fig9).
--longqa (kvnet.agent --task longqa) adds the long-document workload by length bucket and link (fig10), the controller
replayed on it, and the controller under a schedule of link and load changes, simulated (kvnet.dynsim, fig13).
--longqa_dynamic (scripts/longqa_dynamic.sh) adds the same live: link and receiver load changed between messages (fig14).
"""

import argparse
import json
import math
import random
import re
import statistics as st
from itertools import groupby
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from kvnet import dynsim  # noqa: E402
from kvnet.controller import (  # noqa: E402
    PARTS, Controller, LinkModel, Profile, choose_cost, ctx_tokens, file_sha256, load_jsonl, load_profile, part_times, predict,
    record_folds,
)  # fmt: skip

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


def ci95(k, n):  # Wilson interval
    if n == 0:
        return (0, 0)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compute", nargs="+", required=True)
    p.add_argument("--bw", required=True)
    p.add_argument("--jev", default=None, help="kvnet.jev output: per-item P(needs full fidelity) + call latency")
    p.add_argument("--spot", nargs="*", default=[], help="spot_check.sh outputs: measured e2e under netem")
    p.add_argument("--bench", nargs="*", default=[], help="kvnet.handoff_bench outputs (local and link rows, any hosts)")
    p.add_argument("--live", nargs="*", default=[], help="kvnet.agent --policy cost outputs (scripts/controller_check.sh)")
    p.add_argument("--profile", default=None, help="live section: controller profile to re-check against (default: the one the live records name)")
    p.add_argument("--iperf", nargs="*", default=[], help="iperf3 -J outputs: unshaped multi-stream goodput")
    p.add_argument("--causal", nargs="*", default=[], help="compute_pass.sh outputs of kv_full,kv_drop_* (one comma group)")
    p.add_argument("--stress", nargs="*", default=[], help="kvnet.gpu_load throughput logs (receiver-under-load section)")
    p.add_argument("--sustain", default=None, help="iperf3 -P 8 -t 300 -i 10 -J output: does the multi-stream rate hold?")
    p.add_argument("--longqa", nargs="*", default=[], help="kvnet.agent --task longqa outputs (long-document workload)")
    p.add_argument("--f1_tol", type=float, default=0.05, help="longqa per-message choice: formats within this F1 of the best")
    p.add_argument("--longqa_live", nargs="*", default=[], help="scripts/longqa_controller.sh outputs (controller live, long documents)")
    p.add_argument("--longqa_dynamic", nargs="*", default=[],
                   help="scripts/longqa_dynamic.sh outputs (fixed + cost passes under one --schedule)")
    p.add_argument("--lq_gbps", type=float, nargs="+", default=[1, 2, 3, 5, 10, 20], help="longqa controller replay: link goodputs")
    p.add_argument("--lq_loads", type=float, nargs="+", default=[1.0, 1.9],
                   help="longqa controller replay: receiver slowdowns (1.9 = re-prefill next to kvnet.gpu_load, measured)")  # fmt: skip
    p.add_argument("--lq_schedule", default=dynsim.DEFAULT_SCHEDULE,
                   help="longqa: link and load changes for the simulated run, n:gbps:load,... (kvnet.dynsim)")
    p.add_argument("--lq_tokenizer", default=None,
                   help="longqa simulation: count answer tokens for records without n_answer_tokens (e.g. Qwen/Qwen3-0.6B)")
    p.add_argument("--out", default="results/midterm")
    p.add_argument("--acc_tol", type=float, nargs="+", default=[0.0, 0.1, 0.2, 1.0], help="replay each; figure uses the 3rd")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs = [r for r in load_jsonl(*args.compute) if r["item_id"] > 0]  # item 0 = CUDA warmup
    link = LinkModel(load_jsonl(args.bw))
    fmts = [f for f in STYLE if f in {r["fmt"] for r in recs}]
    by = {(r["fmt"], r["item_id"]): r for r in recs}
    items = sorted({i for (_, i) in by if all((f, i) in by for f in fmts)})  # items every format finished
    rtts = sorted({rtt for (_, rtt) in link.fit})
    bws = sorted({bw for (bw, _) in link.fit if bw > 0})
    md = [f"# Midterm results\n\nQwen3-1.7B fp16, 2x g4dn.xlarge (T4), GSM8K test items 1-{max(items)} "
          f"({len(items)} items finished by every format; item 0 dropped as warmup).\n"]  # fmt: skip

    # 1. per-format summary
    md.append("## Per-format summary (medians)\n\n| format | acc (95% CI) | payload | sender gen | encode | decode | judger | compute total |\n|---|---|---|---|---|---|---|---|")
    for f in fmts:
        rs = [by[(f, i)] for i in items]
        k = sum(r["correct"] for r in rs)
        lo, hi = ci95(k, len(rs))
        m = lambda key: st.median(r[key] for r in rs)  # noqa: E731
        md.append(f"| {f} | {k / len(rs):.2f} ({lo:.2f}-{hi:.2f}) | {m('payload_bytes') / 1e6:.2f} MB | {m('t_sender_gen'):.1f} s | "
                  f"{m('t_encode') * 1e3:.0f} ms | {m('t_decode') * 1e3:.0f} ms | {m('t_recv_gen'):.1f} s | {st.median(map(compute_s, rs)):.1f} s |")  # fmt: skip

    # 2. link model
    md.append("\n## Measured link (tc netem, a->b)\n\n| set bw | rtt | latency term | goodput |\n|---|---|---|---|")
    for (bw, rtt), (a, _) in sorted(link.fit.items()):
        md.append(f"| {'unshaped' if bw == 0 else f'{bw:g} Mbps'} | {rtt:g} ms | {a * 1e3:.1f} ms | {link.goodput_mbps(bw, rtt):.0f} Mbps |")

    # 3. crossover: KV fmt beats text when 8*(B_f - B_text)/bw < C_text - C_f
    prof_all = Profile([by[(f, i)] for f in fmts for i in items])
    md.append("\n## Crossover vs text (ideal link: transfer = bytes*8/bw)\n\nKV format f beats text above bw* = 8(B_f - B_text) / (C_text - C_f).\n\n| format | median payload | compute saved vs text | bw* |\n|---|---|---|---|")
    c_text = prof_all.fmts["text"].t_compute
    b_text = st.median(by[("text", i)]["payload_bytes"] for i in items)
    for f in fmts:
        if f == "text":
            continue
        b = st.median(by[(f, i)]["payload_bytes"] for i in items)
        saved = c_text - prof_all.fmts[f].t_compute
        bw_star = 8 * (b - b_text) / saved / 1e6 if saved > 0 else float("inf")
        md.append(f"| {f} | {b / 1e6:.2f} MB | {saved:.1f} s | {bw_star:.1f} Mbps |")

    # 4. e2e vs bw (figure 1)
    for rtt in rtts:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
        for f in fmts:
            col, mk, lab = STYLE[f]
            ys = [st.mean(compute_s(by[(f, i)]) + link.t(by[(f, i)]["payload_bytes"], bw, rtt) for i in items) for bw in bws]
            acc = st.mean(by[(f, i)]["correct"] for i in items)
            ax.plot(bws, ys, color=col, marker=mk, markersize=5, linewidth=2, label=f"{lab} (acc {acc:.2f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        style_axes(ax, f"End-to-end latency per question vs bandwidth (RTT {rtt:g} ms)", "link bandwidth (Mbps, tc netem)", "mean end-to-end time (s, log)")
        ax.legend(frameon=False, fontsize=8, loc="center right")
        fig.tight_layout()
        fig.savefig(out / f"fig1_latency_vs_bw_rtt{rtt:g}.png")
        plt.close(fig)

    # 5. accuracy vs payload (figure 2)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    for f in fmts:
        col, mk, lab = STYLE[f]
        rs = [by[(f, i)] for i in items]
        k = sum(r["correct"] for r in rs)
        lo, hi = ci95(k, len(rs))
        x = st.median(r["payload_bytes"] for r in rs) / 1e6
        ax.errorbar([x], [k / len(rs)], yerr=[[k / len(rs) - lo], [hi - k / len(rs)]], color=col, marker=mk, markersize=8, capsize=3, linewidth=2, linestyle="none")
        ax.annotate(f"{lab}  {k / len(rs):.2f}", (x, k / len(rs)), xytext=(8, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    style_axes(ax, "GSM8K accuracy vs message size (95% CI)", "median message size (MB, log)", "accuracy")
    fig.tight_layout()
    fig.savefig(out / "fig2_accuracy_vs_size.png")
    plt.close(fig)

    # 6. time breakdown at one bw (figure 3)
    bw0 = 100 if 100 in bws else bws[len(bws) // 2]
    rtt0 = rtts[0]
    parts = [("sender gen", "t_sender_gen", "#2a78d6"), ("encode+decode", None, "#52514e"), ("network", "xfer", "#eb6834"), ("judger", "t_recv_gen", "#1baf7a")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    for row, f in enumerate(fmts):
        rs = [by[(f, i)] for i in items]
        vals = [st.mean(r["t_sender_gen"] for r in rs), st.mean(r["t_encode"] + r["t_decode"] for r in rs),
                st.mean(link.t(r["payload_bytes"], bw0, rtt0) for r in rs), st.mean(r["t_recv_gen"] for r in rs)]  # fmt: skip
        left = 0
        for (lab, _, col), v in zip(parts, vals):
            ax.barh(row, v, left=left, color=col, height=0.6, edgecolor="#fcfcfb", linewidth=2, label=lab if row == 0 else None)
            left += v
        ax.annotate(f"{left:.0f} s", (left, row), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(fmts)), [STYLE[f][2] for f in fmts])
    ax.invert_yaxis()
    style_axes(ax, f"Where the time goes at {bw0:g} Mbps, RTT {rtt0:g} ms (mean per question)", "seconds", "")
    ax.grid(False, axis="y")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.22), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(out / "fig3_breakdown.png")
    plt.close(fig)

    # 7. controller replay (figure 4): fit on even ids, evaluate on odd ids
    train = [by[(f, i)] for f in fmts for i in items if i % 2 == 0]
    test = [i for i in items if i % 2 == 1]
    prof = Profile(train)
    jev = {r["item_id"]: r for r in load_jsonl(args.jev)} if args.jev else {}
    if jev:
        md.append("\n## Jev fidelity signal\n\nAUC of Jev P(needs full fidelity) for predicting a wrong answer (all items):\n\n| format | AUC | error rate |\n|---|---|---|")
        for f in fmts:
            ys = [not by[(f, i)]["correct"] for i in items if i in jev]
            md.append(f"| {f} | {auc([jev[i]['p_full'] for i in items if i in jev], ys):.2f} | {st.mean(ys):.2f} |")
        md.append(f"\nJev latency: median {st.median(r['t_jev'] for r in jev.values()) * 1e3:.0f} ms (charged to every jev@ decision).")
        train_p = sorted(jev[i]["p_full"] for i in items if i % 2 == 0 and i in jev)
        jev_thr = {q: train_p[int(len(train_p) * (1 - q))] for q in (0.2, 0.4)}  # route top-q hardest (train quantile)
    tols = {f"cost@{t:g}": t for t in args.acc_tol}
    fig_tol = list(tols)[min(2, len(tols) - 1)]
    allowed = "; ".join(f"{k}: {', '.join(prof.allowed(t))}" for k, t in tols.items())
    md.append(f"\n## Controller replay (profile: {len(items) - len(test)} even items; eval: {len(test)} odd items)\n\n"
              f"cost@tol keeps formats within tol of the best profiled accuracy, then picks the fastest predicted. Allowed: {allowed}.\n\n"
              "| rtt | bw | policy | mean e2e | accuracy | mean MB | picks |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for rtt in rtts:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
        series = {f: [] for f in fmts + ["cost"]}
        for bw in bws:
            e2e = lambda f, i: compute_s(by[(f, i)]) + link.t(by[(f, i)]["payload_bytes"], bw, rtt)  # noqa: E731
            policies = {f"fixed:{f}": {i: f for i in test} for f in fmts}
            for k, tol in tols.items():
                policies[k] = {i: choose_cost(prof, link, by[("kv_full", i)]["n_ctx_tokens"], bw, rtt, tol) for i in test}
            if jev:
                accurate = {i: choose_cost(prof, link, by[("kv_full", i)]["n_ctx_tokens"], bw, rtt, 0.0) for i in test}
                fast = {i: choose_cost(prof, link, by[("kv_full", i)]["n_ctx_tokens"], bw, rtt, 1.0) for i in test}
                rng = random.Random(0)
                for q, thr in jev_thr.items():
                    policies[f"jev@top{q:.0%}"] = {i: accurate[i] if jev[i]["p_full"] >= thr else fast[i] for i in test}
                    hard = set(rng.sample(test, round(q * len(test))))
                    policies[f"random@top{q:.0%}"] = {i: accurate[i] if i in hard else fast[i] for i in test}
            policies["oracle"] = {i: min([f for f in fmts if by[(f, i)]["correct"]] or fmts, key=lambda f: e2e(f, i)) for i in test}
            for name, pick in policies.items():
                t = st.mean(e2e(pick[i], i) + (jev[i]["t_jev"] if name.startswith("jev@") else 0) for i in test)
                acc = st.mean(by[(pick[i], i)]["correct"] for i in test)
                mb = st.mean(by[(pick[i], i)]["payload_bytes"] for i in test) / 1e6
                counts = {f: list(pick.values()).count(f) for f in fmts if f in pick.values()}
                adaptive = not name.startswith("fixed:")
                if adaptive or name.removeprefix("fixed:") in ("text", "kv_full", "kv_int8"):
                    md.append(f"| {rtt:g} | {bw:g} | {name} | {t:.1f} s | {acc:.2f} | {mb:.1f} | {counts if adaptive else ''} |")
                key = "cost" if name == fig_tol else name.removeprefix("fixed:")
                if key in series:
                    series[key].append(t)
        for key, ys in series.items():
            col, mk, lab = STYLE[key]
            emph = key == "cost"
            ax.plot(bws, ys, color=col, marker=mk, markersize=8 if emph else 4, linewidth=3 if emph else 1.5, alpha=1 if emph else 0.55, label=lab, zorder=3 if emph else 2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        style_axes(ax, f"Adaptive controller ({fig_tol}) vs fixed formats, held-out items (RTT {rtt:g} ms)", "link bandwidth (Mbps)", "mean end-to-end time (s, log)")
        ax.legend(frameon=False, fontsize=8, loc="center right")
        fig.tight_layout()
        fig.savefig(out / f"fig4_controller_rtt{rtt:g}.png")
        plt.close(fig)

    # 8. validation: measured e2e (real runs under netem) vs composed prediction for the same item
    spot = [r for r in load_jsonl(*args.spot) if r["item_id"] > 0]
    if spot:
        md.append("\n## Validation: measured e2e vs compute-pass + link model\n\n| fmt | bw | n | measured mean | predicted mean | error | measured xfer | predicted xfer |\n|---|---|---|---|---|---|---|---|")
        groups = {}
        for r in spot:
            if (r["fmt"], r["item_id"]) in by:
                groups.setdefault((r["fmt"], r["bw_mbps"]), []).append(r)
        for (f, bw), rs in sorted(groups.items()):
            meas = st.mean(r["t_e2e"] for r in rs)
            pred = st.mean(compute_s(by[(f, r["item_id"])]) + link.t(by[(f, r["item_id"])]["payload_bytes"], bw, r["rtt_ms"]) for r in rs)
            mx, px = st.mean(r["t_xfer"] for r in rs), st.mean(link.t(r["payload_bytes"], bw, r["rtt_ms"]) for r in rs)
            md.append(f"| {f} | {bw:g} | {len(rs)} | {meas:.1f} s | {pred:.1f} s | {(pred - meas) / meas * 100:+.0f}% | {mx:.2f} s | {px:.2f} s |")

    # 9. KV-of-text (figure 5)
    chain = [f for f in CHAIN_STYLE if f in {r["fmt"] for r in recs}]
    if {"chain_text", "chain_kv"} <= set(chain):
        kv_of_text(md, out, by, chain, link, rtts)

    # 10. accuracy audit: where the KV formats lose points
    accuracy_audit(md, by, fmts, items)

    # 11. send state vs recompute per context length (figures 6, 7) + two-panel midterm figure
    model = recs[0]["model"]
    bench_all = load_jsonl(*args.bench)
    bench = [r for r in bench_all if r.get("model") == model]  # panel (a)'s model; others add lines to panel (b)
    if args.bench and not bench:
        md.append(f"\n(--bench has no {model} rows: send-state vs recompute skipped)")
    if bench:
        unloaded = lambda r: r.get("mode", "local") == "local" and not r.get("load")  # noqa: E731  (load rows: their own section)
        local = [r for r in bench if unloaded(r)]
        links = [r for r in bench if r.get("mode") == "link"]
        rows = breakeven(local)
        others = sorted({r.get("model") for r in bench_all if unloaded(r)} - {model, None})
        extra = {m: breakeven([r for r in bench_all if r.get("model") == m and unloaded(r)]) for m in others}
        extra = {m: r for m, r in extra.items() if r}
        top = max(link.fit, key=lambda k: link.goodput_mbps(*k))
        # bwpass sends through the agents' transport, whose receive side joins and copies every payload: its
        # single-stream ceiling is that transport's, not the NIC's (iperf3 with 1 stream measures the NIC's)
        ceilings = [(link.goodput_mbps(*top) / 1e3, f"agents' original transport, 1 stream (RTT {top[1]:g} ms)")]
        runs = iperf_runs(args.iperf)
        iperfs = [(g, k) for _, g, k, lk in runs if lk is None or lk[0] == 0]  # runs on a shaped link are no ceiling
        ceilings += [(g, "NIC, 1 TCP stream (iperf3)") for g, k in iperfs if k == 1]
        if striped := [r for r in links if r.get("bw_mbps") == 0 and "t_xfer_striped" in r]:
            n_max = max(r["n_tokens"] for r in striped)
            g = st.median(r["payload_bytes"] * 8 / r["t_xfer_striped"] for r in striped if r["n_tokens"] == n_max) / 1e9
            ceilings.append((g, f"low-copy KV, {striped[0]['stripes']} TCP streams (measured)"))
        else:  # no striped hand-offs measured: the multi-stream iperf3 run is the best multi-stream ceiling we have
            ceilings += [(g, f"iperf3, {k} TCP streams (unshaped link)") for g, k in iperfs if k > 1]
        # a KV-of-text hand-off carries the sender prompts plus their writing; prompts = latent cache - latent steps
        ctx = [by[("text", i)]["n_ctx_tokens"] + by[("kv_full", i)]["n_ctx_tokens"] - N_SENDERS * by[("kv_full", i)]["latent_steps"] for i in items]
        breakeven_section(md, out, rows, local, ceilings, ctx, extra, model)
        if args.iperf:  # all runs, including single-stream ones (a cross-check on the bwpass link model)
            md.append("\niperf3 a -> b, on the same netem setting as the hand-offs: "
                      + "; ".join(f"{Path(p).stem} {g:.2f} Gbps ({k} stream{'s' * (k > 1)})" for p in args.iperf for g, k in [iperf_gbps(p)]) + ".")
        breakdown_section(md, local)
        if links:
            link_section(md, out, links, rows, link, runs)
            if any("handoff_pipe" in r for r in links):
                pipeline_section(md, links)
            replay_section(md, links, rows, link, runs)
        marks = [(g, f"{link_name(*lk)}, 1 stream") for (lk, streams), g in sorted(iperf_goodput(runs).items()) if streams == 1]
        marks += [(g, lab) for g, lab in ceilings if lab.startswith("low-copy KV, ")]
        modeled_sweep(md, out, rows, link, marks)
        if loaded := [r for r in bench if r.get("mode", "local") == "local" and r.get("load")]:
            one = next(((g, lab.split(" (")[0]) for g, lab in ceilings if lab.startswith("NIC, 1 TCP stream")), None)
            load_section(md, rows, loaded, load_jsonl(*args.stress), out, one)
        midterm_figure(out, by, items, fmts, link, bws, rtts[0], rows, ceilings, ctx, extra, model)

    # 12. how much of each format's end-to-end time is the network
    network_share(md, by, items, fmts, link, rtts[0])

    # 13. the controller live (per-message choice inside kvnet.agent) vs its replay on the same items
    causal = [r for r in load_jsonl(*args.causal) if r["item_id"] > 0]  # also replay lookups for kv_drop_* picks
    if args.live:
        controller_live_section(md, load_jsonl(*args.live), by, link, fmts, prof, causal, args.profile)

    # 14. sustained multi-stream bandwidth: EC2 "up to" rates can be burst credit
    if args.sustain:
        sustain_section(md, out, args.sustain)

    # 15. causal test of the Critic-template copying (kv_drop_* pass), paired within its own run
    if args.causal:
        causal_section(md, causal, by, out)

    # 16. long-document QA: which hand-off wins per document length and link
    lq_all = [r for r in load_jsonl(*args.longqa) if r["item_id"] > 0]
    if len(models := sorted({r["model"] for r in lq_all})) > 1:
        raise SystemExit(f"--longqa mixes models {models}: analyze one model per run (its own --out)")
    lq = [r for r in lq_all if not r.get("load")]  # rows next to kvnet.gpu_load get their own section
    if lq:
        longqa_section(md, out, lq, args.f1_tol)
        longqa_controller_section(md, lq, args.lq_gbps, args.lq_loads)
        longqa_dynamic_section(md, out, lq, args.lq_schedule, args.lq_tokenizer)
    if any(r.get("load") for r in lq_all):
        longqa_load_section(md, lq, [r for r in lq_all if r.get("load")])
    if args.longqa_live:
        longqa_live_section(md, load_jsonl(*args.longqa_live), lq_all)
    if args.longqa_dynamic:
        longqa_dynamic_live_section(md, out, load_jsonl(*args.longqa_dynamic))

    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def kv_of_text(md, out, by, chain, link, rtts):
    """One sender generation handed off as token ids (Judger re-prefills) or as its KV cache: the pure
    send-state vs recompute trade-off. Medians (robust to each machine's warmup item)."""
    items = sorted({i for (f, i) in by if f == "chain_text" and all((g, i) in by for g in chain)})
    rs = {f: [by[(f, i)] for i in items] for f in chain}
    med = lambda f, key: st.median(r[key] for r in rs[f])  # noqa: E731
    md.append(f"\n## KV-of-text: same reasoning, token vs KV hand-off ({len(items)} items, medians)\n\n"
              "The sender agents write text into one shared cache. `chain_text` ships its token ids and the Judger "
              "re-prefills them; `chain_kv*` ship the cache itself.\n\n"
              "| format | acc (95% CI) | identical output | same final answer | tokens | payload | encode | decode | re-prefill | sender gen | judger |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for f in chain:
        k = sum(r["correct"] for r in rs[f])
        lo, hi = ci95(k, len(items))
        same_out = st.mean(by[(f, i)]["answer"] == by[("chain_text", i)]["answer"] for i in items)
        same_pred = st.mean(by[(f, i)]["pred"] == by[("chain_text", i)]["pred"] for i in items)
        md.append(f"| {f} | {k / len(items):.2f} ({lo:.2f}-{hi:.2f}) | {same_out:.2f} | {same_pred:.2f} | {med(f, 'n_ctx_tokens'):.0f} | "
                  f"{med(f, 'payload_bytes') / 1e6:.2f} MB | {med(f, 't_encode') * 1e3:.0f} ms | {med(f, 't_decode') * 1e3:.0f} ms | "
                  f"{med(f, 't_recv_prefill') * 1e3:.0f} ms | {med(f, 't_sender_gen'):.1f} s | {st.median(r['t_recv_gen'] - r['t_recv_prefill'] for r in rs[f]):.1f} s |")  # fmt: skip

    p_text = med("chain_text", "t_recv_prefill")
    md.append("\nKV beats tokens above bw* = 8 (B_kv - B_text) / (P - (E + D)): P = re-prefill the KV saves, "
              "E + D = encode + decode, the hand-off floor at infinite bandwidth (ideal link).\n\n"
              "| format | floor E + D | re-prefill saved | bw* |\n|---|---|---|---|")  # fmt: skip
    for f in chain[1:]:
        floor = st.median(r["t_encode"] + r["t_decode"] for r in rs[f])
        saved = p_text - med(f, "t_recv_prefill")
        b = med(f, "payload_bytes") - med("chain_text", "payload_bytes")
        bw_star = f"{8 * b / (saved - floor) / 1e9:.1f} Gbps" if saved > floor else "never: floor > re-prefill"
        md.append(f"| {f} | {floor * 1e3:.0f} ms | {saved * 1e3:.0f} ms | {bw_star} |")

    md.append("\nMedian hand-off time (encode + transfer + decode + re-prefill) on the measured link:\n\n"
              f"| rtt | goodput | {' | '.join(chain)} | fastest |\n|---|---|{'---|' * (len(chain) + 1)}")  # fmt: skip
    for rtt in rtts:
        keys = sorted((k for k in link.fit if k[1] == rtt), key=lambda k: link.goodput_mbps(*k))
        xs = [link.goodput_mbps(*k) for k in keys]
        ys = {f: [st.median(handoff_s(r, link.t(r["payload_bytes"], *k)) for r in rs[f]) for k in keys] for f in chain}
        for j, x in enumerate(xs):
            md.append(f"| {rtt:g} | {x:.0f} Mbps | {' | '.join(f'{ys[f][j] * 1e3:.0f} ms' for f in chain)} | {min(chain, key=lambda f: ys[f][j])} |")

        # figure 5: measured link up to the testbed's goodput, then an ideal link (bytes*8/bw) out to 100 Gbps
        ext = [x for x in (5e3, 1e4, 2.5e4, 5e4, 1e5) if x > xs[-1]]
        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
        for f in chain:
            col, mk, lab = CHAIN_STYLE[f]
            ideal = [st.median(handoff_s(r, r["payload_bytes"] * 8 / (x * 1e6)) for r in rs[f]) for x in ext]
            acc = st.mean(r["correct"] for r in rs[f])
            ax.plot(xs, ys[f], color=col, marker=mk, markersize=5, linewidth=2, label=f"{lab} (acc {acc:.2f})")
            ax.plot(xs[-1:] + ext, ys[f][-1:] + ideal, color=col, linewidth=2, linestyle="--")
        if ext:
            ax.axvspan(xs[-1], ext[-1], color=GRID, alpha=0.6, zorder=0, linewidth=0)
            ax.annotate("beyond testbed:\nideal-link model", (xs[-1], 1), xycoords=("data", "axes fraction"),
                        xytext=(6, -6), textcoords="offset points", va="top", fontsize=8, color=INK2)  # fmt: skip
        ax.set_xscale("log")
        ax.set_yscale("log")
        style_axes(ax, f"Handing off the same reasoning: tokens vs KV cache (RTT {rtt:g} ms)",
                   "achieved goodput (Mbps)", "median hand-off time (s, log)")  # fmt: skip
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())  # spans decades; major labels suffice
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / f"fig5_kv_of_text_rtt{rtt:g}.png")
        plt.close(fig)


def network_share(md, by, items, fmts, link, rtt, bws=(10, 100, 1000)):
    """Transport (encode + transfer + decode) against end-to-end time per format: compute pass + bwpass link model,
    the composition validated by the spot check. Share = mean transport / mean e2e over the items."""
    bws = [bw for bw in bws if (bw, rtt) in link.fit]
    if not bws:
        return
    md.append(f"\n## Network share of end-to-end time (compute pass + bwpass link model, RTT {rtt:g} ms)\n\n"
              "Transport = encode + transfer + decode, mean per question; share = mean transport / mean end-to-end.\n\n"
              f"| format | payload | {' | '.join(f'{bw:g} Mbps: transport of e2e' for bw in bws)} |\n|---|---|{'---|' * len(bws)}")  # fmt: skip
    for f in fmts:
        rs = [by[(f, i)] for i in items]
        cells = []
        for bw in bws:
            net = st.mean(r["t_encode"] + link.t(r["payload_bytes"], bw, rtt) + r["t_decode"] for r in rs)
            e2e = st.mean(compute_s(r) + link.t(r["payload_bytes"], bw, rtt) for r in rs)
            cells.append(f"{net:.1f} s of {e2e:.1f} s ({net / e2e:.0%})")
        md.append(f"| {f} | {st.median(r['payload_bytes'] for r in rs) / 1e6:.1f} MB | {' | '.join(cells)} |")


def controller_live_section(md, live, by, link, fmts, prof, causal=(), profile_path=None):
    """Live runs of the cost controller (kvnet.agent --policy cost) against the replay of the same items: realized vs
    replay-predicted e2e for the formats it picked, agreement with the choice a known link gives, the best fixed
    format on the same items, and the controller's own overhead (decision per message, link probe per connection).
    Item 0 is warmup. Agreement re-runs the decisions with the profile the live runs recorded (path + sha256), or
    --profile; failing both, one fit on the compute pass's even items. Replay lookups use the compute pass, then the
    causal pass for formats the compute pass lacks (kv_drop_*), which never enter fmts or figures 1-4. Accuracy is
    shown only with its Wilson interval: ~10 items per link cannot rank formats on accuracy."""
    rows = [r for r in live if r.get("controller") and r["item_id"] > 0]
    if not rows:
        return
    ref = next((r["controller"].get("profile") for r in rows if r["controller"].get("profile")), None)
    path = profile_path or (ref or {}).get("path")
    plink = link
    if path and Path(path).exists():
        prof, plink, _ = load_profile(path)
        stale = ref and not profile_path and file_sha256(path) != ref["sha256"]
        source = f"profile `{path}`" + (" (WARNING: its sha256 differs from the one the live runs recorded)" if stale else "")
    else:
        source = "a profile fit on the compute pass's even items (no recorded or --profile file found)"
    look = {**{(r["fmt"], r["item_id"]): r for r in causal if r["fmt"] not in fmts}, **by}  # compute pass first
    order = list(dict.fromkeys([*fmts, *DROP, *(f for f, _ in look)]))
    groups = {}
    for r in rows:
        groups.setdefault((r["bw_mbps"], r["rtt_ms"]), []).append(r)
    md.append("\n## Controller, live (per-message choice inside kvnet.agent, held-out items)\n\n"
              "The sender asks the controller before reasoning; the link is estimated online (probe at connect, then every "
              "transfer), not given. Replay = compute pass (causal pass for kv_drop_* picks) + bwpass link model for the same "
              "items and picks; agreement = same pick as with the link known, re-run with " + source + "; best fixed = fastest "
              "fixed format on these items (replay). Results here are latency, picks, agreement and overhead; accuracy carries "
              "its Wilson 95% interval and, at ~10 items per link, cannot compare formats.\n\n"
              "| link | n | link estimate | picks | live e2e | replay e2e | live acc (95% CI) | agreement | best fixed (replay) | decision | probe |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    acc_ci = lambda xs: f"{st.mean(xs):.2f} [{ci95(sum(xs), len(xs))[0]:.2f}-{ci95(sum(xs), len(xs))[1]:.2f}]"  # noqa: E731
    for (bw, rtt), rs in sorted(groups.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0] or 0)):
        if bw is None or rtt is None:
            name = "unlabeled"  # run without --bw_mbps/--rtt_ms: no replay to compare against
        else:
            name = f"{'unshaped' if bw == 0 else f'{bw:g} Mbps'}, RTT {rtt:g} ms"
        picks = {f: sum(r["fmt"] == f for r in rs) for f in order if any(r["fmt"] == f for r in rs)}
        est = [r["controller"]["link"].get("goodput_mbps") for r in rs if r["controller"]["link"].get("goodput_mbps")]
        est_s = f"{st.median(est):.0f} Mbps" if est else "-"
        known = (bw, rtt) in link.fit
        same = [r for r in rs if (r["fmt"], r["item_id"]) in look]
        replay = st.mean(compute_s(look[(r["fmt"], r["item_id"])]) + link.t(look[(r["fmt"], r["item_id"])]["payload_bytes"], bw, rtt)
                         for r in same) if known and same else None  # fmt: skip
        agree, best = "-", "-"
        if known and (bw, rtt) in plink.fit:
            tol = rs[0]["controller"]["acc_tol"]
            ctl = Controller(prof, plink, tol, bw, rtt)
            agree = f"{st.mean(ctl.choose(r['controller']['n_ctx_pred'])[0] == r['fmt'] for r in rs):.0%}"
            ids = [r["item_id"] for r in rs]
            cands = [f for f in order if all((f, i) in look for i in ids)]
            if cands:
                e2e = {f: st.mean(compute_s(look[(f, i)]) + link.t(look[(f, i)]["payload_bytes"], bw, rtt) for i in ids) for f in cands}
                f = min(e2e, key=e2e.get)
                best = f"{f} {e2e[f]:.1f} s, acc {acc_ci([look[(f, i)]['correct'] for i in ids])}"
        md.append(f"| {name} | {len(rs)} | {est_s} | {picks} | {st.mean(r['t_e2e'] for r in rs):.1f} s | "
                  f"{'-' if replay is None else f'{replay:.1f} s'} | {acc_ci([r['correct'] for r in rs])} | {agree} | {best} | "
                  f"{st.median(r['t_decide'] for r in rs) * 1e3:.1f} ms | {rs[0]['controller'].get('t_probe', 0) * 1e3:.0f} ms |")  # fmt: skip


DROP = ("kv_drop_critic", "kv_drop_planner", "kv_drop_prompts", "kv_drop_random", "kv_drop_randspan")  # codec.DROP (not
RANDOM_DROP = ("kv_drop_random", "kv_drop_randspan")  # imported: keeps analyze torch-free); size-matched controls
CRITIC = re.compile(r"^\s*(\*\*)?Original Plan:", re.M)  # the answer template the Critic's prompt asks for


def mcnemar(b, c):  # exact two-sided McNemar test: binomial(b + c, 1/2) on the discordant pairs
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


PLAN = re.compile(r"^\s*(#{1,6}\s*|\*\*)?\s*(refined plan|plan\b|planner|refiner|step\s*1\b|1\.\s)", re.M | re.I)
UNBOXED = ("Critic template", "plan-style", "unfinished", "other")


def unboxed_kind(answer):
    """Why an answer has no \\boxed{}: it copied the Critic's template (anywhere); it never closed its thinking (hit the
    token cap); after </think> it wrote a plan (Planner/Refiner-style headings or a step list) instead of an answer;
    else other. Reasoning that ran out of tokens is 'unfinished', not 'plan-style', even if it numbers its steps."""
    if CRITIC.search(answer):
        return "Critic template"
    if "</think>" not in answer:
        return "unfinished"
    return "plan-style" if PLAN.search(answer.split("</think>", 1)[1]) else "other"


CAUSAL_NAMES = {"kv_full": "full cache", "kv_drop_critic": "drop Critic's\nprompt", "kv_drop_planner": "drop Planner's\nprompt (control)",
                "kv_drop_prompts": "latent steps\n+ sinks only", "kv_drop_random": "random\npositions*",
                "kv_drop_randspan": "random\nspan*"}  # * size-matched to the Critic's prompt  # fmt: skip


def causal_figure(out, fmts, box_share, share, acc, ci):
    """fig11 (one ICML column): per shipped format, boxed share, Critic-template share and accuracy (95% Wilson CI)."""
    fig, ax = plt.subplots(figsize=(3.4 if len(fmts) <= 4 else 7.0, 2.5), dpi=300)  # one column, or two with the controls
    x, w = np.arange(len(fmts)), 0.26
    bars = [("boxed answers", box_share, STYLE["text"][0]), ("Critic template", share, "#9a9893"), ("accuracy", acc, INK)]
    for j, (lab, vals, col) in enumerate(bars):
        ys = [vals[f] for f in fmts]
        kw = {}
        if lab == "accuracy":
            kw = {"yerr": np.array([[acc[f] - ci[f][0] for f in fmts], [ci[f][1] - acc[f] for f in fmts]]), "capsize": 2, "error_kw": {"lw": 0.8}}
        ax.bar(x + (j - 1) * w, ys, w, color=col, label=lab, **kw)
    ax.set_xticks(x, [CAUSAL_NAMES.get(f, f) for f in fmts])
    ax.set_ylim(0, 1.05)
    style_axes(ax, "", "", "share of 100 questions")
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_fontsize(6.5)
    ax.yaxis.label.set_fontsize(6.5)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig11_causal.{ext}", bbox_inches="tight")
    plt.close(fig)


def load_figure(out, label, ns, base, lrows, ceiling=None):
    """fig12 (one ICML column): low-copy break-even goodput idle vs with the receiver loaded, per context length, against
    the single-stream link rate when one was measured."""
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
    x, w = np.arange(len(ns)), 0.34
    for j, (lab, src, col) in enumerate([("receiver idle", base, "#9a9893"), (f"receiver loaded ({label})", lrows, STYLE["text"][0])]):
        ys = [src[n]["lowcopy"] / 1e9 for n in ns]
        ax.bar(x + (j - 0.5) * w, ys, w, color=col, label=lab)
        for xi, yv in zip(x + (j - 0.5) * w, ys):
            ax.annotate(f"{yv:.1f}", (xi, yv), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6, color=INK2)
    if ceiling:  # in the legend: an in-plot label would sit on the bars
        g, clab = ceiling
        ax.axhline(g, color=INK2, linestyle=":", linewidth=1, label=f"{clab}: {g:.1f} Gbps")
    ax.set_xticks(x, [ntok(n) + " tokens" for n in ns])
    style_axes(ax, "", "", "break-even goodput (Gbps)")
    ax.tick_params(labelsize=6)
    ax.yaxis.label.set_fontsize(6.5)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))  # above the axes: no bar or label under it
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig12_receiver_load.{ext}", bbox_inches="tight")
    plt.close(fig)


def causal_section(md, recs, by, out=None):
    """kv_full vs kv_drop_* on the same items. Each item's formats share one sender generation (one comma group per
    host in compute_pass.sh) and the Judger is seeded per message, so a difference comes from the dropped span.
    Main outcome: boxed share and accuracy among boxed answers; standard accuracy second; each paired against kv_full
    from the same run with an exact McNemar test (accuracy among boxed: on the items boxed under both formats).
    Every unboxed answer is classified (unboxed_kind), so copying another agent's format shows up even if it is not
    the Critic's."""
    rb = {(r["fmt"], r["item_id"]): r for r in recs}
    fmts = [f for f in ("kv_full", *DROP) if any(k[0] == f for k in rb)]
    if "kv_full" not in fmts or len(fmts) < 2:
        md.append("\n(--causal needs kv_full and at least one kv_drop_* format from the same run: section skipped)")
        return
    items = sorted({i for _, i in rb if all((f, i) in rb for f in fmts)})
    boxed = lambda r: "\\boxed" in r["answer"]  # noqa: E731
    tmpl = lambda r: bool(CRITIC.search(r["answer"]))  # noqa: E731
    model = rb[("kv_full", items[0])]["model"]
    full = [rb[("kv_full", i)] for i in items]

    def paired(outcome, rs, base=full):  # "lost/gained (p)": kv_full yes and this format no / the reverse
        lost = sum(outcome(a) and not outcome(b) for a, b in zip(base, rs))
        gained = sum(outcome(b) and not outcome(a) for a, b in zip(base, rs))
        return f"{lost}/{gained} (p = {mcnemar(lost, gained):.3g})", mcnemar(lost, gained)

    md.append(f"\n## Causal test: does the Critic's prompt make the Judger copy its template? ({len(items)} items, {short(model)})\n\n"
              "The sender's latent cache is [prompt][latent steps] per agent (Planner, Critic, Refiner). kv_drop_critic removes "
              "the Critic's prompt span; kv_drop_planner (control) removes the Planner's except the first 4 attention-sink "
              "positions; kv_drop_prompts keeps only the sinks and the latent steps. "
              + ("kv_drop_random / kv_drop_randspan (size-matched controls) remove as many positions as kv_drop_critic, scattered / "
                 "as one run, from the Planner's and Refiner's prompts (never sinks or latent steps; seeded per item). "
                 if any(f in fmts for f in RANDOM_DROP) else "")
              + "Kept keys are re-rotated. All formats of an item share one sender generation. Main outcome: boxed share and accuracy among boxed answers; accuracy second. "
              "lost/gained = kv_full yes and this format no / the reverse; p = exact McNemar (accuracy among boxed: on the items "
              "boxed under both).\n\n"
              "| format | n | boxed | boxed: lost/gained (p) | acc among boxed | acc among boxed: lost/gained (p) | acc (95% CI) | "
              "acc: lost/gained (p) | payload | positions kept | dropped |\n|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    p_box, p_tmpl, share, box_share, kinds, drops, acc, ci = {}, {}, {}, {}, {}, {}, {}, {}
    for f in fmts:
        rs = [rb[(f, i)] for i in items]
        k = sum(r["correct"] for r in rs)
        lo, hi = ci95(k, len(rs))
        acc[f], ci[f] = k / len(rs), (lo, hi)
        bx = [r for r in rs if boxed(r)]
        acc_boxed = f"{st.mean(r['correct'] for r in bx):.2f}" if bx else "-"
        box_share[f], share[f] = len(bx) / len(rs), st.mean(map(tmpl, rs))
        kinds[f] = [unboxed_kind(r["answer"]) for r in rs if not boxed(r)]
        kept = [r["kv_positions"] for r in rs if r.get("kv_positions") is not None]
        drops[f] = [r["n_ctx_tokens"] - r["kv_positions"] for r in rs if r.get("kv_positions") is not None]
        cells = ["-"] * 3
        if f != "kv_full":
            cells[0], p_box[f] = paired(boxed, rs)
            both = [(a, b) for a, b in zip(full, rs) if boxed(a) and boxed(b)]
            cells[1] = paired(lambda r: r["correct"], [b for _, b in both], [a for a, _ in both])[0] if both else "-"
            cells[2] = paired(lambda r: r["correct"], rs)[0]
            p_tmpl[f] = paired(tmpl, rs)[1]
        md.append(f"| {f} | {len(rs)} | {box_share[f]:.2f} | {cells[0]} | {acc_boxed} | {cells[1]} | {k / len(rs):.2f} ({lo:.2f}-{hi:.2f}) | "
                  f"{cells[2]} | {st.median(r['payload_bytes'] for r in rs) / 1e6:.1f} MB | "
                  f"{st.median(kept) if kept else '-'} | {st.median(drops[f]) if drops[f] else '-'} |")  # fmt: skip

    md.append("\nWhy answers are unboxed: Critic template anywhere in the answer; unfinished = thinking never closed (token cap); "
              "plan-style = after </think>, Planner/Refiner-style headings or a step list instead of an answer.\n\n"
              f"| format | unboxed | {' | '.join(UNBOXED)} | Critic template, all answers | template: dropped/added (p) |\n"
              f"|---|---|{'---|' * len(UNBOXED)}---|---|")  # fmt: skip
    for f in fmts:
        counts = " | ".join(str(kinds[f].count(c)) for c in UNBOXED)
        tm = "-" if f == "kv_full" else paired(tmpl, [rb[(f, i)] for i in items])[0]
        md.append(f"| {f} | {len(kinds[f])} | {counts} | {share[f]:.2f} | {tm} |")

    notes = []
    for f in [x for x in RANDOM_DROP if x in fmts and "kv_drop_critic" in fmts]:  # the size-matched controls, paired with
        crit, rs = [rb[("kv_drop_critic", i)] for i in items], [rb[(f, i)] for i in items]  # kv_drop_critic itself
        same = sum(a == b for a, b in zip(drops["kv_drop_critic"], drops[f])) if drops[f] else 0
        by_agent = [r["dropped_by_agent"] for r in rs if r.get("dropped_by_agent")]
        where = (f" (median {st.median(a[0] for a in by_agent):.0f} from the Planner's block, {st.median(a[2] for a in by_agent):.0f} "
                 "from the Refiner's)" if by_agent else "")  # fmt: skip
        box_cmp, p_b = paired(boxed, rs, crit)
        tmpl_cmp, p_t = paired(tmpl, rs, crit)
        how = "scattered positions" if f == "kv_drop_random" else "one contiguous run"
        tv = ("removing the Critic's prompt ends the copying beyond what removing as many other prompt positions does: specific to "
              "its content" if p_t < 0.05 and share[f] > share["kv_drop_critic"] else
              "a size-matched removal elsewhere changes it as much: not specific to the Critic's prompt")  # fmt: skip
        bv = ("no different from the size-matched removal: consistent with a size effect" if p_b >= 0.05 else
              "higher than after the size-matched removal: specific to the Critic's prompt" if box_share["kv_drop_critic"] > box_share[f] else
              "lower than after the size-matched removal")  # fmt: skip
        notes.append(f"Size-matched control {f}: as many positions as kv_drop_critic drops (equal on {same} of {len(items)} items), {how} "
                     f"from the other agents' prompts{where}. Paired with kv_drop_critic (kv_drop_critic yes and {f} no / the reverse): "
                     f"boxed share {box_share['kv_drop_critic']:.0%} vs {box_share[f]:.0%}, {box_cmp}; Critic template "
                     f"{share['kv_drop_critic']:.0%} vs {share[f]:.0%}, {tmpl_cmp}. Template: {tv}. Boxed share after kv_drop_critic: {bv}.")  # fmt: skip
    if "kv_drop_critic" in drops and "kv_drop_planner" in drops and drops["kv_drop_critic"] and drops["kv_drop_planner"]:
        dc, dp = st.median(drops["kv_drop_critic"]), st.median(drops["kv_drop_planner"])
        ctl_ran = any(f in fmts for f in RANDOM_DROP)  # without them, the midterm's wording
        notes.append(f"{'kv_drop_planner' if ctl_ran else 'The control'} is not size-matched: kv_drop_critic drops a median {dc:.0f} "
                     f"positions, kv_drop_planner {dp:.0f} ({dc / dp:.2f}x); a pure size effect would show up in both, scaled"
                     + ("; kv_drop_random / kv_drop_randspan are." if ctl_ran else "."))  # fmt: skip
    if "kv_drop_critic" in kinds:
        pc, pf = kinds["kv_drop_critic"].count("plan-style"), kinds["kv_full"].count("plan-style")
        notes.append(f"After kv_drop_critic the Judger falls back to plan-style output: {pc} of its {len(kinds['kv_drop_critic'])} unboxed "
                     f"answers (kv_full: {pf}). It copies another agent's format instead of the Critic's." if pc > pf else
                     f"No fallback to plan-style output after kv_drop_critic: {pc} plan-style unboxed answers (kv_full: {pf}).")  # fmt: skip
    crit, ctrl = p_box.get("kv_drop_critic"), p_box.get("kv_drop_planner")
    if crit is not None and ctrl is not None:
        moved = lambda f, x, pv: f"{x['kv_full']:.0%} -> {x[f]:.0%}, p = {pv[f]:.3g}"  # noqa: E731
        verdict = {(True, False): "consistent with the Critic's prompt causing the copying",
                   (True, True): "the effect is not specific to the Critic's prompt",
                   (False, False): "no evidence here that the Critic's prompt causes it",
                   (False, True): "only the control changes it, so the Critic's prompt is not supported as the cause"}[(crit < 0.05, ctrl < 0.05)]  # fmt: skip
        notes.append(f"Boxed share, kv_full -> drop: Critic's prompt {moved('kv_drop_critic', box_share, p_box)}; Planner's prompt "
                     f"(control) {moved('kv_drop_planner', box_share, p_box)}. Critic-template share: "
                     f"{moved('kv_drop_critic', share, p_tmpl)} vs {moved('kv_drop_planner', share, p_tmpl)}. At p < 0.05 on the "
                     f"boxed share: {verdict}.")  # fmt: skip
    mid = [i for i in items if ("kv_full", i) in by]
    if mid and by[("kv_full", mid[0])]["model"] == model:
        same = sum(rb[("kv_full", i)]["answer"] == by[("kv_full", i)]["answer"] for i in mid)
        pred = sum(rb[("kv_full", i)]["pred"] == by[("kv_full", i)]["pred"] for i in mid)
        notes.append(f"Reproducibility: this run's kv_full vs the compute pass's kv_full on the same {len(mid)} items: identical "
                     f"answer on {same}, same final answer on {pred}.")  # fmt: skip
    else:
        notes.append("Reproducibility vs the compute pass: skipped (no shared items, or a different model).")
    md.extend(f"\n{n}" for n in notes)
    if out is not None:
        causal_figure(out, fmts, box_share, share, acc, ci)


def accuracy_audit(md, by, fmts, items):
    """With the whole cache the Judger often finishes reasoning, then answers in the Critic's 'Original Plan: /
    Feedback:' template (that prompt is in the cache) instead of \\boxed{}. Unboxed answers are graded by their
    last number (extract_gsm8k_answer), which is right less often than a boxed answer."""
    critic = re.compile(r"^\s*(\*\*)?Original Plan:", re.M)
    acc = lambda rs: f"{st.mean(r['correct'] for r in rs):.2f}" if rs else "-"  # noqa: E731
    md.append("\n## Accuracy audit: answers without \\boxed{}\n\nWithout \\boxed{} the grader takes the last number in the answer.\n\n"
              "| format | acc | boxed | acc among boxed | acc among unboxed | unboxed in Critic template |\n|---|---|---|---|---|---|")  # fmt: skip
    for f in fmts:
        rs = [by[(f, i)] for i in items]
        boxed = [r for r in rs if "\\boxed" in r["answer"]]
        unboxed = [r for r in rs if "\\boxed" not in r["answer"]]
        md.append(f"| {f} | {st.mean(r['correct'] for r in rs):.2f} | {len(boxed) / len(rs):.2f} | "
                  f"{acc(boxed)} | {acc(unboxed)} | "
                  f"{sum(bool(critic.search(r['answer'])) for r in unboxed)}/{len(unboxed)} |")  # fmt: skip


def boot_ci(rows, stat, n_boot=1000, seed=0):
    """90% bootstrap interval of stat(rows): n_boot resamples of the rows (reps and hosts) with replacement. stat may
    return inf (no break-even); then the interval reaches inf."""
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(rows) for _ in rows]) for _ in range(n_boot))
    return vals[int(0.05 * n_boot)], vals[int(0.95 * n_boot) - 1]


CI_PATHS = ("host", "lowcopy", "zero_copy")  # break-even columns that get a bootstrap interval


def breakeven(bench):
    """Per context length n (medians over reps and hosts): KV bytes B, re-prefill P, and the goodput (bit/s)
    above which shipping KV beats re-prefilling n tokens of text (token ids, 4 B each): 8 (B - 4n) / (P - F)
    for a hand-off floor F (time spent outside the link):
      host       F = codec encode + decode, the agents' path (GPU -> host -> bytes and back)
      lowcopy    F = kvnet.fastkv pack + unpack: per-layer copies into one pinned buffer and back (measured)
      pinned     F = PCIe copies of the stacked cache through pinned host memory only
      zero_copy  F = 0 (e.g. GPUDirect RDMA)
      q8         int8 quantized on the GPU: fewer bytes, its own floor
      busy2x     host path with a receiver twice as slow (P doubled)
    A floor that was not measured (older rows, or no CUDA for pinned copies) gives None. ci[key] = 90% bootstrap
    interval of that break-even (boot_ci over the rows at this length) for the CI_PATHS that were measured."""
    be = lambda bits, p, f: bits / (p - f) if p > f else math.inf  # noqa: E731
    ok = [r for r in bench if not r.get("oom")]
    rows = []
    for n in sorted({r["n_tokens"] for r in ok}):
        rs = [r for r in ok if r["n_tokens"] == n]
        med = lambda key: st.median(r[key] for r in rs)  # noqa: E731
        b, p, c = med("payload_bytes"), med("t_prefill"), st.median(r["t_encode"] + r["t_decode"] for r in rs)
        pin = st.median(r["t_d2h"] + r["t_h2d"] for r in rs) if all("t_d2h" in r for r in rs) else None
        fast = st.median(r["t_fast_pack"] + r["t_fast_unpack"] for r in rs) if all("t_fast_pack" in r for r in rs) else None
        b8, c8 = med("q8_bytes"), st.median(r["t_q8_encode"] + r["t_q8_decode"] for r in rs)
        bits, bits8 = 8 * (b - 4 * n), 8 * (b8 - 4 * n)
        rows.append({"n": n, "bytes": b, "prefill": p, "codec": c, "fast": fast, "pcie": pin, "q8_bytes": b8, "q8_codec": c8,
                     "q8_err": med("q8_rel_err"), "host": be(bits, p, c), "lowcopy": None if fast is None else be(bits, p, fast),
                     "pinned": None if pin is None else be(bits, p, pin), "zero_copy": be(bits, p, 0), "q8": be(bits8, p, c8),
                     "busy2x": be(bits, 2 * p, c)})  # fmt: skip
        floors = {"host": lambda r: r["t_encode"] + r["t_decode"], "zero_copy": lambda r: 0.0}
        if fast is not None:
            floors["lowcopy"] = lambda r: r["t_fast_pack"] + r["t_fast_unpack"]
        stat = lambda f: lambda xs: be(8 * (st.median(x["payload_bytes"] for x in xs) - 4 * n), st.median(x["t_prefill"] for x in xs), st.median(map(f, xs)))  # noqa: E731
        rows[-1]["ci"] = {key: boot_ci(rs, stat(f)) for key, f in floors.items()}
    return rows


PATHS = {  # break-even key -> (label, plotted style or None = table only)
    "host": ("agents' codec (measured)", ("kv_full", "-")),
    "lowcopy": ("low-copy path (measured)", ("cost", "-")),
    "pinned": ("fp16 KV, pinned PCIe copies only", None),
    "zero_copy": ("zero-copy bound (no host copies)", ("cost", "--")),  # dashed in its low-copy line's color
    "q8": ("int8 KV quantized on GPU (timing only)", None),
}
EXTRA_PATHS = ("lowcopy", "zero_copy")  # lines drawn for the additional models
EXTRA_COLORS = ("#008300", "#e87ba4")
CEILING_STYLES = (":", "-.", (0, (5, 2, 1, 2, 1, 2)))


def short(model):
    return str(model).rsplit("/", 1)[-1]


def gbps(bps):
    return "-" if bps is None else "never" if math.isinf(bps) else f"{bps / 1e9:.1f} Gbps"


def gbps_ci(r, key):  # break-even with its 90% bootstrap interval: "6.4 Gbps [5.9-7.1]"
    ci = r.get("ci", {}).get(key)
    g = lambda v: "inf" if math.isinf(v) else f"{v / 1e9:.1f}"  # noqa: E731
    return gbps(r[key]) + (f" [{g(ci[0])}-{g(ci[1])}]" if ci and not math.isinf(ci[0]) else "")  # never [inf-inf] -> never


def ms(s):
    return "-" if s is None else f"{s * 1e3:.0f} ms"


def iperf_gbps(path):  # iperf3 -J output: (received Gbps, parallel streams)
    d = json.load(open(path))
    return d["end"]["sum_received"]["bits_per_second"] / 1e9, d["start"]["test_start"]["num_streams"]


IPERF_LINK = re.compile(r"bw(\d+)_P(\d+)")


def iperf_runs(paths):
    """iperf3 runs as (path, Gbps, streams, link). link = (bw, rtt) from a bw<Mbps>_P<streams> file name (bench_pass.sh
    runs iperf3 on the hand-offs' netem setting, RTT 2 ms); None for other names, which are taken as unshaped."""
    runs = []
    for p in paths:
        g, k = iperf_gbps(p)
        m = IPERF_LINK.search(Path(p).stem)
        runs.append((p, g, k, (float(m.group(1)), 2.0) if m else None))
    return runs


def wins_cell(rows, key, g):
    if all(r[key] is None for r in rows):
        return "-"  # not measured (pinned copies exist on CUDA only; older rows lack the low-copy path)
    wins = [r["n"] for r in rows if r[key] is not None and r[key] <= g * 1e9]
    return f"n >= {min(wins)} ({len(wins)}/{len(rows)})" if wins else "none"


def cost_model(rows, name):
    n = np.array([r["n"] for r in rows], dtype=float)
    if len(n) < 3:
        return f"{name}: too few context lengths to fit"
    pc = np.polyfit(n, [r["prefill"] for r in rows], 2)[::-1]
    fit = lambda key: np.polyfit(n, [r[key] for r in rows], 1)[::-1]  # noqa: E731
    cc = fit("codec")
    fast = f"; low-copy(n) = {fit('fast')[0] * 1e3:.1f} ms + {fit('fast')[1] * 1e6:.1f} ms/k * n" if all(r["fast"] is not None for r in rows) else ""
    return (f"{name}: re-prefill(n) = {pc[0] * 1e3:.1f} ms + {pc[1] * 1e6:.1f} ms/k * n + {pc[2] * 1e9:.3f} ms/k^2 * n^2; "
            f"codec(n) = {cc[0] * 1e3:.1f} ms + {cc[1] * 1e6:.1f} ms/k * n{fast}; "
            f"KV = {st.median(r['bytes'] / r['n'] for r in rows) / 1e3:.1f} KB/token fp16, "
            f"{st.median(r['q8_bytes'] / r['n'] for r in rows) / 1e3:.1f} KB/token int8")  # fmt: skip


def breakeven_section(md, out, rows, local, ceilings, ctx, extra, model):
    md.append(f"\n## Send state vs recompute, per context length ({rows[0]['n']}-{rows[-1]['n']} tokens, medians, {short(model)})\n\n"
              "Receiver either re-prefills n tokens of text or loads their KV cache: numerically equivalent state (test_kv_of_text: "
              "~3e-5 relative KV difference in fp32; identical answers on its 2-question, 64-token check). Break-even = goodput "
              "above which sending KV is faster, 8 (B - 4n) / (P - F) for a floor F spent outside the link; [brackets] = 90% bootstrap "
              "interval over reps and hosts (1000 resamples). Ceilings: "
              + "; ".join(f"{lab} {g:.1f} Gbps" for g, lab in ceilings) + ".\n\n"
              "| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | PCIe copies | int8 KV | int8 E+D | int8 error | "
              "break-even: codec | low-copy | pinned | zero-copy | int8 | receiver 2x slower |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for r in rows:
        md.append(f"| {r['n']} | {r['bytes'] / 1e6:.0f} MB | {ms(r['prefill'])} | {ms(r['codec'])} | {ms(r['fast'])} | {ms(r['pcie'])} | "
                  f"{r['q8_bytes'] / 1e6:.0f} MB | {ms(r['q8_codec'])} | {r['q8_err']:.4f} | {gbps_ci(r, 'host')} | {gbps_ci(r, 'lowcopy')} | "
                  f"{gbps(r['pinned'])} | {gbps_ci(r, 'zero_copy')} | {gbps(r['q8'])} | {gbps(r['busy2x'])} |")  # fmt: skip
    for m, mrows in extra.items():
        md.append(f"\n{short(m)}, same method (the agents run {short(model)}):\n\n"
                  "| tokens | KV fp16 | re-prefill P | codec E+D | low-copy E+D | break-even: codec | low-copy | zero-copy |\n"
                  "|---|---|---|---|---|---|---|---|")  # fmt: skip
        for r in mrows:
            md.append(f"| {r['n']} | {r['bytes'] / 1e6:.0f} MB | {ms(r['prefill'])} | {ms(r['codec'])} | {ms(r['fast'])} | "
                      f"{gbps_ci(r, 'host')} | {gbps_ci(r, 'lowcopy')} | {gbps_ci(r, 'zero_copy')} |")  # fmt: skip

    md.append(f"\nWhere sending KV wins (break-even at or below a ceiling), out of the context lengths measured per model:\n\n"
              f"| path | {' | '.join(f'{g:.1f} Gbps ceiling' for g, _ in ceilings)} |\n|---|{'---|' * len(ceilings)}")  # fmt: skip
    pre = lambda m: f"{short(m)}: " if extra else ""  # noqa: E731
    for key, (lab, _) in PATHS.items():
        md.append(f"| {pre(model)}{lab} | {' | '.join(wins_cell(rows, key, g) for g, _ in ceilings)} |")
    for m, mrows in extra.items():
        for key in EXTRA_PATHS:
            md.append(f"| {short(m)}: {PATHS[key][0]} | {' | '.join(wins_cell(mrows, key, g) for g, _ in ceilings)} |")

    md.append("\nCost model for a controller (least squares over the medians; n in tokens, k = 1000 tokens):\n\n"
              + "\n".join(f"- {cost_model(r, short(m))}" for m, r in [(model, rows), *extra.items()]))  # fmt: skip
    hosts = sorted({r.get("host") for r in local})
    if len(hosts) > 1:
        dev = max(abs(st.median(x["t_prefill"] for x in local if x.get("host") == h and x["n_tokens"] == r["n"]) / r["prefill"] - 1)
                  for r in rows for h in hosts if any(x.get("host") == h and x["n_tokens"] == r["n"] for x in local))  # fmt: skip
        md.append(f"\nAcross {len(hosts)} hosts ({', '.join(map(str, hosts))}), per-host re-prefill medians are within "
                  f"{dev * 100:.1f}% of the pooled median at every context length.")  # fmt: skip

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    plot_breakeven(ax, rows, ceilings, ctx, extra, model)
    style_axes(ax, "Bandwidth sending KV needs to beat recomputing it", "context length (tokens)", "break-even goodput (Gbps, log; KV faster above)")
    breakeven_ticks(ax, rows)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)  # below: data and labels move
    fig.tight_layout()
    fig.savefig(out / "fig6_breakeven_vs_ctx.png", bbox_inches="tight")  # tight: the legend sits outside the axes
    plt.close(fig)


def ntok(n):
    return f"{n // 1024}k" if n >= 1024 else str(n)


def finite_runs(rows, key):
    """Consecutive rows with a finite break-even, as (n, Gbps) segments: a 'never' row breaks the line, so the plot
    never bridges context lengths where KV cannot win."""
    runs = [[]]
    for r in rows:
        if math.isinf(r[key]):
            runs.append([])
        else:
            runs[-1].append((r["n"], r[key] / 1e9))
    return [run for run in runs if run]


def never_label(rows, key):
    idx = [i for i, r in enumerate(rows) if math.isinf(r[key])]
    if not idx:
        return ""
    span = len(idx) > 2 and idx == list(range(idx[0], idx[-1] + 1))
    names = f"{ntok(rows[idx[0]]['n'])}-{ntok(rows[idx[-1]]['n'])}" if span else ", ".join(ntok(rows[i]["n"]) for i in idx)
    return f"\n  never at {names} tokens"


def plot_breakeven(ax, rows, ceilings, ctx, extra=None, model=None):
    """Ceilings and the GSM8K band are legend entries rather than in-plot labels, so no text sits on the data.
    Additional models (extra: model -> rows) get their low-copy and zero-copy lines in their own color."""
    extra = extra or {}
    series = [(model, rows, None, PATHS)] + [(m, r, EXTRA_COLORS[j % len(EXTRA_COLORS)], EXTRA_PATHS) for j, (m, r) in enumerate(extra.items())]
    for name, srows, color, keys in series:
        for key in keys:
            lab, plotted = PATHS[key]
            rs = [r for r in srows if r[key] is not None]  # None: not measured for these rows
            if plotted is None or not rs:
                continue
            col, mk, _ = STYLE[plotted[0]]
            col, mk = (color, "D") if color else (col, mk)
            label = (f"{short(name)}: " if extra else "") + lab + never_label(rs, key)
            cis = {r["n"]: r.get("ci", {}).get(key) for r in rs}
            for j, run in enumerate(finite_runs(rs, key) or [[]]):
                xy = zip(*run) if run else ([], [])
                ax.plot(*xy, color=col, marker=mk if plotted[1] == "-" or len(run) == 1 else None, markersize=4, linewidth=2,
                        linestyle=plotted[1], label=label if j == 0 else None)  # fmt: skip
                for x, y in run:  # thin 90% bootstrap bars; an interval reaching "never" has no top to draw
                    if (ci := cis.get(x)) and not math.isinf(ci[1]):
                        ax.errorbar([x], [y], yerr=[[max(y - ci[0] / 1e9, 0)], [max(ci[1] / 1e9 - y, 0)]], fmt="none",
                                    ecolor=col, elinewidth=0.8, capsize=0, alpha=0.8)  # fmt: skip
    for j, (g, lab) in enumerate(ceilings):
        ax.axhline(g, color=INK2, linestyle=CEILING_STYLES[j % len(CEILING_STYLES)], linewidth=1.2, label=f"{lab}: {g:.1f} Gbps")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    lo, hi = sorted(ctx)[len(ctx) // 10], sorted(ctx)[len(ctx) * 9 // 10]
    ax.axvspan(lo, hi, color=GRID, alpha=0.6, linewidth=0, zorder=0, label="GSM8K hand-off lengths as text (10th-90th pct.)")


def breakeven_ticks(ax, rows):  # after style_axes, whose log-axis formatters would replace these
    ax.set_xticks([r["n"] for r in rows], [f"{r['n'] // 1024}k" if r["n"] >= 1024 else str(r["n"]) for r in rows])
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 3, 5)))  # labels even within one decade
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def breakdown_section(md, local):
    """Where the agents' codec time goes, step by step, against the low-copy path and bare pinned PCIe copies."""
    ok = [r for r in local if not r.get("oom") and "bd_d2h" in r]
    if not ok:
        return
    steps = [("bd_stack", "stack on GPU"), ("bd_d2h", "GPU -> host"), ("bd_tobytes", "-> bytes"),
             ("bd_bytearray", "-> bytearray"), ("bd_h2d", "host -> GPU"), ("bd_build", "rebuild cache")]  # fmt: skip
    md.append("\n## Where the codec's time goes (medians)\n\n"
              "The agents' kv_full path step by step (encode: stack, GPU -> pageable host, tensor -> bytes; decode: bytes -> "
              "bytearray, pageable host -> GPU, cache rebuild; the transport's receive join adds one more copy, inside t_xfer), "
              "against the low-copy path (kvnet.fastkv: per-layer copies into one pinned buffer, and back) and bare pinned "
              "PCIe copies of the stacked cache.\n\n"
              f"| tokens | {' | '.join(lab for _, lab in steps)} | steps total | codec E+D | low-copy E+D | PCIe copies |\n"
              f"|---|{'---|' * (len(steps) + 4)}")  # fmt: skip
    for n in sorted({r["n_tokens"] for r in ok}):
        rs = [r for r in ok if r["n_tokens"] == n]
        med = lambda f: st.median(f(r) for r in rs)  # noqa: E731
        vals = [med(lambda r, k=k: r[k]) for k, _ in steps]
        pcie = med(lambda r: r["t_d2h"] + r["t_h2d"]) if all("t_d2h" in r for r in rs) else None
        md.append(f"| {n} | {' | '.join(ms(v) for v in vals)} | {ms(sum(vals))} | {ms(med(lambda r: r['t_encode'] + r['t_decode']))} | "
                  f"{ms(med(lambda r: r['t_fast_pack'] + r['t_fast_unpack']))} | {ms(pcie)} |")  # fmt: skip


HANDOFFS = {  # link-row key -> (label, color, marker)
    "handoff_text": ("text, receiver re-prefills", STYLE["text"][0], "o"),
    "handoff_kv": ("KV, agents' codec", STYLE["kv_full"][0], "s"),
    "handoff_fast": ("KV, low-copy, 1 stream", STYLE["cost"][0], "*"),
    "handoff_striped": ("KV, low-copy, striped", "#e87ba4", "P"),
}


LINK_KEYS = (*HANDOFFS, "t_xfer_striped", "text_bytes", "payload_bytes")


def link_groups(links):  # (bw, rtt) -> n_tokens -> rows
    groups = {}
    for r in links:
        groups.setdefault((r["bw_mbps"], r["rtt_ms"]), {}).setdefault(r["n_tokens"], []).append(r)
    return groups


def link_medians(rs):  # None for a key some row lacks (e.g. no striped hand-off measured)
    return {key: st.median(r[key] for r in rs) if all(key in r for r in rs) else None for key in LINK_KEYS}


def iperf_goodput(runs):  # ((bw, rtt), streams) -> Gbps, for iperf3 runs whose file name names their link
    return {(lk, streams): g for _, g, streams, lk in runs if lk}


def handoff_pred(loc, link, goodput, k, bw, rtt, text_bytes, kv_bytes):
    """Predicted hand-off times at one context length on one link, composed from separate measurements. Text and the
    agents' codec: local bench medians (loc) + the bwpass link model (bwpass sends through the agents' transport, so it
    models that transport, not the NIC). Low-copy and striped: local pack + unpack + the bwpass latency term + bytes /
    iperf3 goodput on the same link: the 1-stream run, or for striped on the unshaped link the run with k streams (on a
    shaped link the netem rate caps the aggregate, so striped uses the 1-stream run too). None where unmeasured."""
    if loc is None or (bw, rtt) not in link.fit:
        return dict.fromkeys(HANDOFFS)
    lat, g1 = link.fit[(bw, rtt)][0], goodput.get(((bw, rtt), 1))
    gs = goodput.get(((bw, rtt), k)) if bw == 0 else g1
    via = lambda g: loc["fast"] + lat + kv_bytes * 8 / (g * 1e9) if g and loc["fast"] is not None else None  # noqa: E731
    return {"handoff_text": loc["prefill"] + link.t(text_bytes, bw, rtt), "handoff_kv": loc["codec"] + link.t(kv_bytes, bw, rtt),
            "handoff_fast": via(g1), "handoff_striped": via(gs)}  # fmt: skip


def link_name(bw, rtt):
    return f"{'unshaped' if bw == 0 else f'{bw:g} Mbps'}, RTT {rtt:g} ms"


def link_section(md, out, links, rows, link, runs):
    """Hand-offs measured across machines vs predictions composed from separate measurements (handoff_pred)."""
    local = {r["n"]: r for r in rows}
    groups = link_groups(links)
    k = next((r["stripes"] for r in links if "stripes" in r), None)
    goodput = iperf_goodput(runs)
    md.append("\n## Measured hand-offs across machines (medians)\n\n"
              "text = token ids over TCP + receiver re-prefill; kv = the agents' codec (encode + transfer + decode); low-copy = "
              f"kvnet.fastkv pack + one stream + unpack; striped = the same over {k or '-'} streams. a -> b on the netem-shaped link. "
              "Predicted: text and kv = local bench medians + bwpass link model (the agents' transport); low-copy and striped = "
              "local pack + unpack + bwpass latency term + bytes / iperf3 goodput on that link (1 stream; striped on the unshaped "
              f"link: {k or '-'} streams; striped on a shaped link: 1 stream, as netem's rate caps the aggregate). [brackets] = 90% "
              "bootstrap interval of the measured median over reps (1000 resamples; with 3 reps it is close to their range).\n\n"
              "| link | tokens | text measured | text predicted | kv measured | kv predicted | low-copy measured | low-copy predicted | "
              "striped measured | striped predicted | striped goodput | fastest |\n|---|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    errs, notes = {h: [] for h in HANDOFFS}, []
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    for j, ((bw, rtt), by_n) in enumerate(sorted(groups.items())):
        name, ns = link_name(bw, rtt), sorted(by_n)
        med = {n: link_medians(by_n[n]) for n in ns}
        for n in ns:
            m = med[n]
            pred = handoff_pred(local.get(n), link, goodput, k, bw, rtt, m["text_bytes"], m["payload_bytes"])
            if m["handoff_striped"] is None:
                pred["handoff_striped"] = None
            for h, v in pred.items():
                if v is not None and m[h] and n >= 1024:  # below 1k, ms-scale noise dominates the ratio
                    errs[h].append(abs(v - m[h]) / m[h])
            rate = f"{m['payload_bytes'] * 8 / m['t_xfer_striped'] / 1e9:.1f} Gbps" if m["t_xfer_striped"] else "-"
            fastest = min((h for h in HANDOFFS if m[h] is not None), key=lambda h: m[h])
            meas = {h: ms(m[h]) if m[h] is None else f"{ms(m[h])} [{'-'.join(f'{v * 1e3:.0f}' for v in boot_ci(by_n[n], lambda xs, h=h: st.median(x[h] for x in xs)))}]"
                    for h in HANDOFFS}  # fmt: skip
            md.append(f"| {name} | {n} | {meas['handoff_text']} | {ms(pred['handoff_text'])} | {meas['handoff_kv']} | "
                      f"{ms(pred['handoff_kv'])} | {meas['handoff_fast']} | {ms(pred['handoff_fast'])} | "
                      f"{meas['handoff_striped']} | {ms(pred['handoff_striped'])} | {rate} | {HANDOFFS[fastest][0]} |")  # fmt: skip
        g1 = goodput.get(((bw, rtt), 1))
        for (lk, streams), g in sorted(goodput.items()):  # a multi-stream run below the link's 1-stream run is suspect
            if lk == (bw, rtt) and bw > 0 and streams > 1 and g1 and g < g1:
                at = [n for n in ns if med[n]["t_xfer_striped"]]  # largest striped hand-off on this link
                got = f"; the striped hand-offs reached {med[at[-1]]['payload_bytes'] * 8 / med[at[-1]]['t_xfer_striped'] / 1e9:.2f} Gbps there" if at else ""
                notes.append(f"iperf3 with {streams} streams on the {name} link measured {g:.2f} Gbps, below its 1-stream "
                             f"{g1:.2f} Gbps{got}: treated as anomalous and not used.")  # fmt: skip
        style = ("-", "--", ":", "-.")[j % 4]
        for h, (lab, col, mk) in HANDOFFS.items():
            pts = [(n, med[n][h]) for n in ns if med[n][h] is not None]
            if pts:
                ax.plot(*zip(*pts), color=col, marker=mk, markersize=4, linewidth=2, linestyle=style, label=f"{lab}, {name}")
    big = sorted({n for by_n in groups.values() for n in by_n if n >= 1024})
    if big:
        worst = {"handoff_text": "text", "handoff_kv": "agents' codec", "handoff_fast": "low-copy", "handoff_striped": "striped"}
        md.append(f"\nPrediction error |predicted - measured| / measured, worst over links at {ntok(big[0])}-{ntok(big[-1])} tokens: "
                  + ", ".join(f"{lab} {max(errs[h]) * 100:.0f}%" if errs[h] else f"{lab} -" for h, lab in worst.items()) + ".")  # fmt: skip
    md.extend(f"\n{note}" for note in notes)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    style_axes(ax, "Measured hand-off across machines: re-prefill text vs send KV", "context length (tokens)", "median hand-off time (s, log)")
    ns = sorted({n for by_n in groups.values() for n in by_n})
    ax.set_xticks(ns, [f"{n // 1024}k" if n >= 1024 else str(n) for n in ns])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig7_link_handoffs.png", bbox_inches="tight")  # tight: the legend sits outside the axes
    plt.close(fig)


def pipeline_section(md, links):
    """handoff_bench's pipelined hand-off (fastkv.pack_pipelined + Upload: the GPU <-> host copies overlap the wire) vs
    the same path unpipelined on the same rep: striped when the bench striped, else one stream. Medians per link and
    length; the gain; where the pipelined time goes (launch, transfer, tail after the last byte); the sender's waits
    on copies inside the transfer (0 when the copies keep ahead of the wire)."""
    rs = [r for r in links if "handoff_pipe" in r]
    md.append("\n## Pipelined hand-off (measured, medians)\n\n"
              "Pipelined = layers copied GPU -> host and sent as each lands, and copied to the receiver's GPU as each arrives; "
              "unpipelined = the same path and streams with every copy before / after the transfer. Same cache, same rep. "
              "Sender waits = time the sender spent waiting on its copies inside the transfer.\n\n"
              "| link | tokens | streams | unpipelined | pipelined | gain | launch / transfer / tail | sender waits | pipelined on |\n"
              "|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for (bw, rtt), by_n in sorted(link_groups(rs).items()):
        for n, xs in sorted(by_n.items()):
            k = xs[0]["pipe_stripes"]
            base_key = "handoff_striped" if k > 1 else "handoff_fast"
            pairs = [(r[base_key], r["handoff_pipe"]) for r in xs if r.get(base_key) is not None]
            if not pairs:
                continue
            base, pipe = st.median(a for a, _ in pairs), st.median(b for _, b in pairs)
            waits = [r["pipe_wait"] for r in xs if r.get("pipe_wait") is not None]
            sides = [side for side, key in (("sender", "pipe_sender"), ("receiver", "pipe_receiver")) if all(r.get(key) for r in xs)]
            md.append(f"| {link_name(bw, rtt)} | {ntok(n)} | {k} | {ms(base)} | {ms(pipe)} | {1 - pipe / base:+.0%} | "
                      f"{ms(st.median(r['t_pipe_launch'] for r in xs))} / {ms(st.median(r['t_xfer_pipe'] for r in xs))} / "
                      f"{ms(st.median(r['t_pipe_tail'] for r in xs))} | {ms(st.median(waits)) if waits else '-'} | "
                      f"{' + '.join(sides) or 'neither'} |")  # fmt: skip


MIXES = {  # per-message replay: mixes of hand-off context lengths, n_tokens -> share of messages
    "uniform 256/1k/4k/16k": {256: 0.25, 1024: 0.25, 4096: 0.25, 16384: 0.25},
    "mostly short + long tail (35% 1k, 35% 4k, 30% 16k)": {1024: 0.35, 4096: 0.35, 16384: 0.30},
}
MENUS = {"1 stream": ("handoff_text", "handoff_kv", "handoff_fast"), "with striping": tuple(HANDOFFS)}  # paths to pick from
SHORT = {"handoff_text": "text", "handoff_kv": "codec KV", "handoff_fast": "low-copy KV", "handoff_striped": "striped KV"}


def picks_str(pick):  # {n: path} -> "1k, 4k: text; 16k: low-copy KV"
    out = {}
    for n in sorted(pick):
        out.setdefault(SHORT[pick[n]], []).append(ntok(n))
    return "; ".join(f"{', '.join(ns)}: {lab}" for lab, ns in out.items())


def replay_section(md, links, rows, link, runs):
    """Per-message choice over context lengths, replayed on the measured hand-offs. A fixed policy sends every message
    one way; per-message picks, for each message, the path with the lowest PREDICTED time at its length (handoff_pred:
    local floors + link models, never the measurement it is scored on); the oracle takes the lowest measured time.
    Score = mean measured hand-off time over a mix of context lengths (MIXES), per link and menu of paths (MENUS)."""
    local, goodput = {r["n"]: r for r in rows}, iperf_goodput(runs)
    k = next((r["stripes"] for r in links if "stripes" in r), None)
    md.append("\n## Per-message choice over context lengths (replay on the measured hand-offs)\n\n"
              "Mean measured hand-off time per message over a mix of context lengths. Fixed = every message one way; per-message = "
              "for each message the path with the lowest predicted time at its length (local floors + link models, as in the "
              "table above); oracle = the lowest measured time. Mixes: " + "; ".join(MIXES) + ".\n\n"
              "| link | paths | mix | always text | always codec KV | always low-copy KV | always striped KV | per-message | oracle | "
              "per-message vs best fixed | per-message picks |\n|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    findings = []
    for (bw, rtt), by_n in sorted(link_groups(links).items()):
        med = {n: link_medians(rs) for n, rs in by_n.items()}
        pred = {n: handoff_pred(local.get(n), link, goodput, k, bw, rtt, m["text_bytes"], m["payload_bytes"]) for n, m in med.items()}
        for menu, paths in MENUS.items():
            for mix_name, mix in MIXES.items():
                if not all(n in med and all(med[n][h] is not None for h in paths) for n in mix):
                    continue  # a length or a path (e.g. striped) not measured on this link
                mean = lambda t: sum(w * t(n) for n, w in mix.items())  # noqa: E731
                fixed = {h: mean(lambda n: med[n][h]) for h in paths}
                pick = {n: min(paths, key=lambda h: math.inf if pred[n][h] is None else pred[n][h]) for n in mix}
                per, oracle = mean(lambda n: med[n][pick[n]]), mean(lambda n: min(med[n][h] for h in paths))
                best = min(fixed, key=fixed.get)
                gain = per / fixed[best] - 1
                vs = f"= {SHORT[best]}" if abs(gain) < 0.005 else f"{gain:+.0%} vs {SHORT[best]}"
                cells = " | ".join(f"{fixed[h]:.2f} s" if h in fixed else "-" for h in HANDOFFS)
                md.append(f"| {link_name(bw, rtt)} | {menu} | {mix_name} | {cells} | {per:.2f} s | {oracle:.2f} s | {vs} | {picks_str(pick)} |")
                where = f"{link_name(bw, rtt)}, {menu}, {mix_name.split(' (')[0]}"
                if gain < -0.01:
                    findings.append(f"{where}: per-message beats the best fixed path ({SHORT[best]}) by {-gain:.0%}")
                elif gain > 0.01:
                    findings.append(f"{where}: per-message is {gain:.0%} slower than {SHORT[best]} (a prediction picked the wrong path)")
                elif len(set(pick.values())) == 1:
                    findings.append(f"{where}: one path ({SHORT[best]}) wins at every length, so per-message equals it")
                else:
                    findings.append(f"{where}: per-message mixes paths but ties {SHORT[best]} (within 1%)")
    md.append("\n" + "\n".join(f"- {x}." for x in findings))


def modeled_sweep(md, out, rows, link, marks, gbps_pts=(1, 2, 5, 10, 25)):
    """Per-message choice vs fixed paths across single-path goodput g (fig8, modeled): text(n) = re-prefill + latency;
    low-copy(n, g) = pack + unpack + latency + KV bytes * 8 / g; per-message = the faster of the two at each length.
    Latency = the bwpass latency term of the unshaped link. Local bench medians, same mixes as the replay."""
    local = {r["n"]: r for r in rows}
    mixes = {name: mix for name, mix in MIXES.items() if all(n in local and local[n]["fast"] is not None for n in mix)}
    if not mixes:
        return
    lat = link.fit.get((0, 2), (0.0, 0.0))[0]
    text_t = lambda n: local[n]["prefill"] + lat  # noqa: E731
    kv_t = lambda n, g: local[n]["fast"] + lat + local[n]["bytes"] * 8 / (g * 1e9)  # noqa: E731
    mean = lambda mix, t: sum(w * t(n) for n, w in mix.items())  # noqa: E731
    md.append("\n## Per-message choice vs fixed paths across link goodput (modeled, fig8)\n\n"
              "text = re-prefill + latency; low-copy KV = pack + unpack + latency + bytes / goodput; per-message = the faster per "
              "length. Local bench medians; mean hand-off time per message.\n\n"
              "| mix | goodput | always text | always low-copy KV | per-message | per-message vs best fixed |\n|---|---|---|---|---|---|")  # fmt: skip
    for name, mix in mixes.items():
        for g in gbps_pts:
            t, kv, per = mean(mix, text_t), mean(mix, lambda n: kv_t(n, g)), mean(mix, lambda n: min(text_t(n), kv_t(n, g)))
            md.append(f"| {name} | {g:g} Gbps | {t:.2f} s | {kv:.2f} s | {per:.2f} s | {per / min(t, kv) - 1:+.0%} |")
    gs = np.geomspace(1, 25, 80)
    for name, mix in mixes.items():  # where on the sweep per-message beats both fixed paths, and by how much at most
        gain = [mean(mix, lambda n: min(text_t(n), kv_t(n, g))) / min(mean(mix, text_t), mean(mix, lambda n: kv_t(n, g))) - 1 for g in gs]
        band = [g for g, x in zip(gs, gain) if x < -0.01]
        md.append(f"\n{name.split(' (')[0]}: per-message beats both fixed paths by more than 1% only at "
                  + (f"{band[0]:.1f}-{band[-1]:.1f} Gbps, by at most {-min(gain):.0%} (at {gs[int(np.argmin(gain))]:.1f} Gbps)." if band else "no goodput in 1-25 Gbps."))  # fmt: skip
    fig, axes = plt.subplots(1, len(mixes), figsize=(7.5, 3.4), dpi=200, squeeze=False)
    for ax, (name, mix) in zip(axes[0], mixes.items()):
        ax.plot(gs, [mean(mix, text_t)] * len(gs), color=STYLE["text"][0], linewidth=2, label="always text (re-prefill)")
        ax.plot(gs, [mean(mix, lambda n: kv_t(n, g)) for g in gs], color=STYLE["cost"][0], linewidth=2, label="always low-copy KV")
        ax.plot(gs, [mean(mix, lambda n: min(text_t(n), kv_t(n, g))) for g in gs], color=INK, linewidth=1.5, linestyle="--",
                label="per-message (faster path per length)")  # fmt: skip
        for j, (g, lab) in enumerate(marks):
            ax.axvline(g, color=INK2, linestyle=CEILING_STYLES[j % len(CEILING_STYLES)], linewidth=0.9, label=f"{lab}: {g:.1f} Gbps")
        ax.set_xscale("log")
        style_axes(ax, name.split(" (")[0], "goodput (Gbps)", "mean hand-off time (s)")
        ax.title.set_fontsize(9)
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, color=INK, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.suptitle("Modeled: per-message choice vs fixed paths across link goodput", x=0.02, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig8_per_message_sweep.png", bbox_inches="tight")  # tight: the legend sits below the panels
    plt.close(fig)


LQ_BUCKETS = ((1000, 2000), (2000, 4000), (4000, 8000), (8000, 16001))  # kvnet.longqa.BUCKETS (keeps analyze torch-free)
LQ_STYLE = {"notes": (STYLE["text"][0], "o"), "doc_text": (STYLE["kv_int4"][0], "v"), "doc_kv": (STYLE["kv_full"][0], "s"),
            "doc_kv_noinstr": (STYLE["cost"][0], "*")}  # fmt: skip


def longqa_section(md, out, recs, f1_tol):
    """Long-document QA (kvnet.longqa): the sender read the document, the receiver has only the question. Per link and
    document-length bucket: each format's mean end-to-end time, F1 and EM, the fastest and the best-F1 format. Then a
    per-message choice, fit on fold 0 and scored on fold 1 (kvnet.controller.folds: alternating within each length
    bucket, so both halves span every length): per link and format, e2e ~ a + b * doc tokens (least squares on fold 0);
    per message, the fastest predicted format among those whose fold-0 F1 is within f1_tol of the best; compared with
    the best fixed format (fastest on fold 1 among those within f1_tol) (fig10)."""
    fmts = [f for f in LQ_STYLE if any(r["fmt"] == f for r in recs)]
    links = sorted({(r["bw_mbps"], r["rtt_ms"]) for r in recs}, key=lambda k: (k[1] or 0, k[0] or 0))
    if not fmts:
        return
    bucket = lambda n: next((f"{a // 1000}-{b // 1000}k" for a, b in LQ_BUCKETS if a <= n < b), "other")  # noqa: E731
    md.append(f"\n## Long-document QA: which hand-off wins per document length ({len({r['item_id'] for r in recs})} items, "
              f"{short(recs[0]['model'])})\n\n"
              "The sender reads a LongBench-E multifieldqa_en document plus the question; the receiver gets only the question and "
              "the hand-off. notes = the sender's written notes; doc_text = its prompt tokens, re-prefilled; doc_kv = their cache; "
              "doc_kv_noinstr = without the sender's instruction span. Mean per bucket; F1 / EM as LongBench scores them.\n\n"
              f"| link | doc tokens | n | {' | '.join(f'{f}: e2e, F1' for f in fmts)} | fastest | best F1 |\n"
              f"|---|---|---|{'---|' * (len(fmts) + 2)}")  # fmt: skip
    for bw, rtt in links:
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        for a, b in LQ_BUCKETS:
            cell = {f: [r for r in rs if r["fmt"] == f and a <= r["doc_tokens"] < b] for f in fmts}
            if not any(cell.values()):
                continue
            e2e = {f: st.mean(r["t_e2e"] for r in x) for f, x in cell.items() if x}
            f1 = {f: st.mean(r["f1"] for r in x) for f, x in cell.items() if x}
            n = max(len(x) for x in cell.values())
            cells = " | ".join(f"{e2e[f]:.1f} s, {f1[f]:.2f}" if f in e2e else "-" for f in fmts)
            md.append(f"| {link_name(bw, rtt)} | {bucket(a)} | {n} | {cells} | {min(e2e, key=e2e.get)} | {max(f1, key=f1.get)} |")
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
        md.append(f"| {link_name(bw, rtt)} | {len(odd)} | {', '.join(allowed)} | {per[0]:.1f} s, {per[1]:.2f}, {counts} | "
                  f"{best} {fixed[best][0]:.1f} s, {fixed[best][1]:.2f} | {per[0] / fixed[best][0] - 1:+.0%} e2e, {per[1] - fixed[best][1]:+.2f} F1 |")  # fmt: skip
    fig, axes = plt.subplots(1, len(links), figsize=(7.5, 3.4), dpi=200, squeeze=False, sharey=True)
    for ax, (bw, rtt) in zip(axes[0], links):
        rs = [r for r in recs if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)]
        for f in fmts:
            col, mk = LQ_STYLE[f]
            pts = sorted((r["doc_tokens"], r["t_e2e"]) for r in rs if r["fmt"] == f)
            if not pts:  # not measured on this link (the full run measures notes etc. unshaped only)
                continue
            ax.scatter(*zip(*pts), color=col, marker=mk, s=12, alpha=0.6, label=f)
            mids = [(st.mean(x for x, _ in grp), st.mean(y for _, y in grp)) for a, b in LQ_BUCKETS if (grp := [p for p in pts if a <= p[0] < b])]
            ax.plot(*zip(*mids), color=col, linewidth=1.5)
        ax.set_xscale("log", base=2)
        style_axes(ax, link_name(bw, rtt), "document tokens", "end-to-end time (s)")
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=9, color=INK, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(fmts))
    fig.suptitle("Long-document QA: end-to-end time per hand-off format (points: items; lines: bucket means)", x=0.02, ha="left",
                 fontsize=10, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fig10_longqa.png", bbox_inches="tight")
    plt.close(fig)


LQ_CHOICE = ("doc_text", "doc_kv")  # the same state two ways (identical answers): the receiver recomputes it, or loads it


def longqa_controller_section(md, recs, gbps_pts, loads, rtt_s=0.002):
    """The controller on long-document QA, replayed on held-out documents. Its choice here is doc_text (the receiver
    re-prefills the document) vs doc_kv (it loads the sender's cache): the same state, so the same answers, and only
    time differs. Profiles fit on fold 0 (kvnet.controller.folds), scored on fold 1. A held-out item's outcome = its
    measured parts (mean over the runs that measured it: compute does not depend on the link) + a modeled link
    (rtt_s + bytes / goodput) under a receiver load (the receiver's part x load; decode is not scaled, as measured).
    Policies: each fixed format; the midterm controller (one mean compute time per format, so blind to length); by
    length (assumes load 1); by length + load (told the load); oracle (the faster per item, known afterwards)."""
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
    meas = {(f, i): {k: st.mean(part_times(r)[k] for r in by[(f, i)]) for k in PARTS} | {"bytes": st.mean(r["payload_bytes"] for r in by[(f, i)])}
            for f in LQ_CHOICE for i in test}  # fmt: skip
    n = {i: by[("doc_kv", i)][0]["doc_tokens"] for i in test}

    def realized(f, i, g, load):
        m = meas[(f, i)]
        return (m["sender_gen"] + m["encode"] + m["decode"] + load * (m["recv_prefill"] + m["recv_answer"]) + rtt_s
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

    names = ("always doc_text", "always doc_kv", "midterm controller", "by length", "by length + load", "oracle")
    md.append(f"\n## Controller on long-document QA: recompute or send, per document (replay, {len(test)} held-out documents)\n\n"
              f"Held out: {len(test)} documents of {min(n[i] for i in test)}-{max(n[i] for i in test)} tokens; profiles fit on the "
              f"other {len(fit_ids)} (the other half of each length bucket). Choice: doc_text (the receiver re-prefills) or doc_kv "
              "(it loads the cache): the same state, so the same answers. Mean end-to-end time per document = measured compute + "
              f"modeled link ({rtt_s * 1e3:g} ms + bytes / goodput) + receiver load (its re-prefill and answer x load; "
              f"{max(loads):g}x = re-prefill's slowdown measured next to kvnet.gpu_load, applied to the answer too, an assumption). "
              "Midterm controller = one mean compute time per format (blind to length); by length = the by-length profile at "
              "load 1; + load = told the load; oracle = the faster per document, known afterwards. 'doc_kv wins at' = document "
              "lengths the by-length + load profile would send as KV.\n\n"
              f"| goodput | receiver load | {' | '.join(names)} | doc_kv wins at | by length + load: picks | vs best fixed |\n"
              f"|---|---|{'---|' * len(names)}---|---|---|")  # fmt: skip
    gains, regret = [], {k: [] for k in names}  # regret: each policy vs the best fixed format, per setting
    for g in gbps_pts:
        link = LinkModel.from_list([[g, 0, rtt_s, 8 / (g * 1e9)]])
        for load in loads:
            pick = {
                "always doc_text": {i: "doc_text" for i in test},
                "always doc_kv": {i: "doc_kv" for i in test},
                "midterm controller": {i: choose_cost(blind, link, n[i], g, 0, 1.0) for i in test},
                "by length": {i: choose_cost(aware, link, n[i], g, 0, 1.0) for i in test},
                "by length + load": {i: choose_cost(aware, link, n[i], g, 0, 1.0, load) for i in test},
                "oracle": {i: min(LQ_CHOICE, key=lambda f: realized(f, i, g, load)) for i in test},
            }
            t = {k: st.mean(realized(p[i], i, g, load) for i in test) for k, p in pick.items()}
            best_fixed = min(t["always doc_text"], t["always doc_kv"])
            for k in names:
                regret[k].append(t[k] / best_fixed - 1)
            gains.append((g, load, regret["by length + load"][-1]))
            counts = {f: list(pick["by length + load"].values()).count(f) for f in LQ_CHOICE}
            md.append(f"| {g:g} Gbps | {load:g}x | {' | '.join(f'{t[k]:.2f} s' for k in names)} | {kv_wins(link, g, load)} | "
                      f"{counts} | {gains[-1][2]:+.1%} |")  # fmt: skip
    better, worse = [x for x in gains if x[2] < -0.01], [x for x in gains if x[2] > 0.01]
    where = lambda xs: ", ".join(f"{g:g} Gbps at {ld:g}x" for g, ld, _ in xs)  # noqa: E731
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


def longqa_load_section(md, base, loaded):
    """Receiver load on long documents, measured: rows next to kvnet.gpu_load (--load_label) paired with unloaded rows
    of the same link, format and document. Per part, the median loaded / unloaded ratio: re-prefill (doc_text), answer
    (per answer token when both replies count them), decode, and the sender's read as a check (its host is not loaded).
    The controller's replay assumes the answer slows as much as re-prefill; this measures both."""
    look = {(r["bw_mbps"], r["rtt_ms"], r["fmt"], r["item_id"]): r for r in base}
    pairs = {}
    for r in loaded:
        b = look.get((r["bw_mbps"], r["rtt_ms"], r["fmt"], r["item_id"]))
        if b is not None:
            pairs.setdefault((r["bw_mbps"], r["rtt_ms"], r.get("load"), r["fmt"]), []).append((b, r))
    if not pairs:
        return
    med = lambda xs: f"{st.median(xs):.2f}x" if xs else "-"  # noqa: E731

    def answer(r):  # seconds per answer token when counted, else seconds
        t = r["t_recv_gen"] - r.get("t_recv_prefill", 0.0)
        return t / r["n_answer_tokens"] if r.get("n_answer_tokens") else t

    md.append("\n## Receiver load on long documents (measured)\n\n"
              "Rows next to kvnet.gpu_load paired with unloaded rows of the same link, format and document; median loaded / "
              "unloaded ratio per part (answer: per answer token when the replies count them). The sender's read runs on the "
              "other host, so its ratio is a check (~1x).\n\n"
              "| link | load | format | n | re-prefill | answer | decode | sender read (check) | e2e unloaded | e2e loaded |\n"
              "|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for (bw, rtt, load, f), ps in sorted(pairs.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0] or 0, kv[0][2], kv[0][3])):
        pre = [r["t_recv_prefill"] / b["t_recv_prefill"] for b, r in ps if b.get("t_recv_prefill", 0) > 1e-3]  # doc_kv: none
        dec = [r["t_decode"] / b["t_decode"] for b, r in ps if b["t_decode"] > 1e-3]
        per_tok = all(b.get("n_answer_tokens") and r.get("n_answer_tokens") for b, r in ps)
        ans = [answer(r) / answer(b) for b, r in ps if answer(b) > 0]
        md.append(f"| {link_name(bw, rtt)} | {load} | {f} | {len(ps)} | {med(pre)} | {med(ans)}{'' if per_tok else ' (per answer)'} | "
                  f"{med(dec)} | {med([r['t_sender_gen'] / b['t_sender_gen'] for b, r in ps])} | "
                  f"{st.mean(b['t_e2e'] for b, _ in ps):.2f} s | {st.mean(r['t_e2e'] for _, r in ps):.2f} s |")  # fmt: skip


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


def longqa_live_section(md, live, fixed):
    """The controller live on long documents (scripts/longqa_controller.sh): per link and receiver load, its picks,
    end-to-end time and F1, against every format it could pick measured on the same documents in a fixed-format run
    (--longqa) at the same link and load, when there is one: the best fixed format and the per-document oracle. Also
    what it believed (link estimate, load factor: median over its decisions, and at the last one) and what deciding
    cost (decision time, re-probes). Item 0 is warmup."""
    rows = [r for r in live if r.get("controller") and r.get("task") == "longqa" and r["item_id"] > 0]
    if not rows:
        return
    key = lambda r: (r["bw_mbps"], r["rtt_ms"], r.get("load") or "none")  # noqa: E731
    look = {(*key(r), r["fmt"], r["item_id"]): r for r in fixed}
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    med = lambda xs: st.median(xs) if xs else None  # noqa: E731
    md.append("\n## Controller live on long-document QA (held-out documents)\n\n"
              "Per link and receiver load: the controller's picks and mean end-to-end time and F1; best fixed / oracle = the "
              "formats it could pick, measured on the same documents in a fixed-format run at the same link and load (- when "
              "there is none); link and load = its own estimates (median over decisions, last decision); decision = median "
              "per message, re-probes included.\n\n"
              "| link | receiver | n | picks | live: e2e, F1 | best fixed: e2e | oracle: e2e | link estimate | load factor (median, last) | decision | re-probes |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for (bw, rtt, load), rs in sorted(groups.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0] or 0, kv[0][2])):
        rs = sorted(rs, key=lambda r: r["item_id"])
        choices = rs[0]["controller"].get("choices") or sorted({r["fmt"] for r in rs})
        picks = {f: sum(r["fmt"] == f for r in rs) for f in choices if any(r["fmt"] == f for r in rs)}
        ids = [r["item_id"] for r in rs]
        best = oracle = "-"
        if all((bw, rtt, load, f, i) in look for f in choices for i in ids):
            e2e = {f: st.mean(look[(bw, rtt, load, f, i)]["t_e2e"] for i in ids) for f in choices}
            f = min(e2e, key=e2e.get)
            best = f"{f} {e2e[f]:.2f} s"
            oracle = f"{st.mean(min(look[(bw, rtt, load, f, i)]['t_e2e'] for f in choices) for i in ids):.2f} s"
        g = med([r["controller"]["link"].get("goodput_mbps") for r in rs if r["controller"]["link"].get("goodput_mbps")])
        lf = [r["controller"]["load"]["factor"] for r in rs if r["controller"].get("load")]
        reprobes = [r["controller"]["t_reprobe"] for r in rs if r["controller"].get("t_reprobe") is not None]
        name = "unlabeled" if bw is None or rtt is None else link_name(bw, rtt)
        md.append(f"| {name} | {load} | {len(rs)} | {picks} | {st.mean(r['t_e2e'] for r in rs):.2f} s, {st.mean(r['f1'] for r in rs):.2f} | "
                  f"{best} | {oracle} | {'-' if g is None else f'{g / 1e3:.2f} Gbps'} | "
                  f"{f'{st.median(lf):.2f}, {lf[-1]:.2f}' if lf else '-'} | {st.median(r['t_decide'] for r in rs) * 1e3:.1f} ms | "
                  f"{f'{len(reprobes)}, {sum(reprobes) * 1e3:.0f} ms total' if reprobes else '0'} |")  # fmt: skip


def sustain_section(md, out, path, floor=10.0):
    """g4dn.xlarge is rated "up to 25 Gbps": the ~20 Gbps striped result may ride on burst credits. Per-interval rate of
    a long multi-stream iperf3 run; the first interval below `floor` Gbps, if any, and the rate after it (fig9)."""
    d = json.load(open(path))
    iv = [(x["sum"]["start"], x["sum"]["end"], x["sum"]["bits_per_second"] / 1e9) for x in d["intervals"]]
    if not iv:
        return
    rates, dur, k = [g for *_, g in iv], iv[-1][1], d["start"]["test_start"]["num_streams"]
    md.append(f"\n## Sustained bandwidth ({Path(path).stem}: iperf3 a -> b, {k} streams, {dur:.0f} s)\n\n"
              f"Per {iv[0][1] - iv[0][0]:.0f} s interval: min {min(rates):.1f} / median {st.median(rates):.1f} / max {max(rates):.1f} Gbps "
              f"(whole run {d['end']['sum_received']['bits_per_second'] / 1e9:.1f} Gbps).")  # fmt: skip
    drop = next((j for j, g in enumerate(rates) if g < floor), None)
    if drop is None:
        md.append(f"\nSustained for {dur / 60:.1f} min at a median {st.median(rates):.1f} Gbps, never below {floor:g} Gbps.")
    else:
        after = rates[drop:]
        md.append(f"\nFirst interval below {floor:g} Gbps starts at t = {iv[drop][0]:.0f} s ({rates[drop]:.1f} Gbps); median "
                  f"{st.median(after):.1f} Gbps from there to the end, vs {st.median(rates[:drop]):.1f} Gbps before it."
                  if drop else f"\nBelow {floor:g} Gbps from the first interval: median {st.median(rates):.1f} Gbps.")  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.5, 2.8), dpi=200)
    ax.stairs(rates, [iv[0][0]] + [e for _, e, _ in iv], baseline=None, color=STYLE["cost"][0], linewidth=2,
              label=f"iperf3, {k} TCP streams")  # baseline=None: no edges down to 0 at the run's ends (no data there)
    ax.axhline(floor, color=INK2, linestyle=":", linewidth=1.2, label=f"{floor:g} Gbps")
    ax.set_ylim(0, max(rates) * 1.15)
    style_axes(ax, "Multi-stream goodput over time (does it hold, or is it burst credit?)", "time (s)", "goodput (Gbps)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig9_sustained_bandwidth.png")
    plt.close(fig)


def load_section(md, rows, loaded, stress, out=None, ceiling=None):
    """Receiver under load: handoff_bench --load next to kvnet.gpu_load (another Judger request in a loop on the same GPU)
    vs the unloaded rows, per context length; [2x model] = the break-even if re-prefill were simply twice as slow (the
    old modeled column), next to the measured one. Stressor throughput: its own log, inside each host's loaded window."""
    for label in sorted({r["load"] for r in loaded}):
        lr = [r for r in loaded if r["load"] == label]
        lrows, base = {r["n"]: r for r in breakeven(lr)}, {r["n"]: r for r in rows}
        ns = sorted(set(lrows) & set(base))
        if not ns:
            continue
        if out is not None and all(base[n]["lowcopy"] and lrows[n]["lowcopy"] and not math.isinf(base[n]["lowcopy"]) and not math.isinf(lrows[n]["lowcopy"]) for n in ns):
            load_figure(out, label, ns, base, lrows, ceiling)
        md.append(f"\n## Receiver under load ({label}: kvnet.gpu_load on the same GPU, medians)\n\n"
                  "unloaded -> loaded (ratio). Break-even = goodput above which sending KV beats re-prefill; [2x model] = the "
                  "break-even if re-prefill were simply twice as slow, as the earlier modeled column assumed.\n\n"
                  "| tokens | re-prefill | low-copy floor | codec floor | break-even, low-copy | break-even, zero-copy |\n|---|---|---|---|---|---|")  # fmt: skip
        moved = []  # (n, re-prefill slowdown, low-copy floor slowdown, loaded / unloaded low-copy break-even)
        for n in ns:
            u, lo = base[n], lrows[n]
            bits = 8 * (u["bytes"] - 4 * n)
            twice = lambda f: gbps(bits / (2 * u["prefill"] - f) if 2 * u["prefill"] > f else math.inf)  # noqa: E731
            ratio = lambda k: f"{ms(u[k])} -> {ms(lo[k])} ({lo[k] / u[k]:.2f}x)" if u[k] and lo[k] else "-"  # noqa: E731
            if u["fast"] and lo["fast"] and not math.isinf(u["lowcopy"]) and not math.isinf(lo["lowcopy"]):
                moved.append((n, lo["prefill"] / u["prefill"], lo["fast"] / u["fast"], lo["lowcopy"] / u["lowcopy"]))
            md.append(f"| {n} | {ratio('prefill')} | {ratio('fast')} | {ratio('codec')} | "
                      f"{gbps(u['lowcopy'])} -> {gbps(lo['lowcopy'])} [2x model {twice(u['fast']) if u['fast'] is not None else '-'}] | "
                      f"{gbps(u['zero_copy'])} -> {gbps(lo['zero_copy'])} [2x model {twice(0)}] |")  # fmt: skip
        for host in sorted({r.get("host") for r in lr}):
            ts = [r["ts"] for r in lr if r.get("host") == host and "ts" in r]
            log = [x for x in stress if x.get("host") == host]
            during = [x for x in log if ts and min(ts) <= x["ts"] <= max(ts) + x["interval_s"]]
            alone = [x for x in log if ts and x["ts"] < min(ts)]
            if during:
                md.append(f"\nStressor on {host}: {st.median(x['requests_per_s'] for x in during):.2f} requests/s "
                          f"({st.median(x['tokens_per_s'] for x in during):.0f} tokens/s) during the loaded bench"
                          + (f", {st.median(x['requests_per_s'] for x in alone):.2f} requests/s before it." if alone else "."))  # fmt: skip
        if moved:  # direction from the break-even itself: absolute time saved decides it, not the slowdown ratios
            lower = sum(b < 1 for *_, b in moved)
            span = lambda j: f"{min(m[j] for m in moved):.2f}-{max(m[j] for m in moved):.2f}x"  # noqa: E731
            md.append(f"\nUnder this load re-prefill slowed {span(1)} and the low-copy floor {span(2)}; the low-copy break-even "
                      f"fell at {lower} of {len(moved)} lengths (loaded / unloaded {span(3)}), "
                      + ("so load moves the break-even toward sending KV." if lower == len(moved) else
                         "so load moves the break-even toward recomputing." if lower == 0 else "so load does not move it consistently."))  # fmt: skip


def midterm_figure(out, by, items, fmts, link, bws, rtt, rows, ceilings, ctx, extra=None, model=None):
    """Two panels at ICML figure* width: (a) e2e vs bandwidth, text marked as a different reasoning method;
    (b) send-state vs recompute break-even per context length."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.6), dpi=300)
    for f in fmts:
        col, mk, lab = STYLE[f]
        ys = [st.mean(compute_s(by[(f, i)]) + link.t(by[(f, i)]["payload_bytes"], bw, rtt) for i in items) for bw in bws]
        if f == "text":
            a.plot(bws, ys, color=INK2, linestyle="--", linewidth=1.2, label="text: written reasoning\n(different method)")
        else:
            a.plot(bws, ys, color=col, marker=mk, markersize=3, linewidth=1.5, label=lab)
    a.set_xscale("log")
    a.set_yscale("log")
    style_axes(a, "(a) Does the latent speedup survive the network?", f"link bandwidth (Mbps, RTT {rtt:g} ms)", "mean end-to-end time (s)")
    a.legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.93))  # under the text line, above the KV lines
    plot_breakeven(b, rows, ceilings, ctx, extra, model)
    style_axes(b, "(b) When does sending KV beat recomputing?", "context length (tokens)", "break-even goodput (Gbps)")
    breakeven_ticks(b, rows)
    # (b)'s legend spans the figure's width under both panels, so neither panel shrinks to make room for it
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               title="Panel (b): sending KV beats recomputing on links faster than a line", title_fontsize=6)  # fmt: skip
    for ax in (a, b):
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=8, color=INK, fontweight="bold")
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        ax.tick_params(labelsize=6.5, which="both")
        for t in ax.texts:
            t.set_fontsize(6)
    fig.tight_layout(w_pad=2, rect=(0, 0.21, 1, 1))  # bottom 21%: the shared legend
    fig.savefig(out / "fig_midterm.png", bbox_inches="tight")  # tight: panel (b)'s legend sits below the axes
    fig.savefig(out / "fig_midterm.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
