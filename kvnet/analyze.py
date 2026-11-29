"""Compute pass + bandwidth pass -> midterm tables and figures.

  uv run python -m kvnet.analyze --compute results/compute_*.jsonl --bw results/bw.jsonl --out results/midterm

e2e(item, fmt, link) = measured compute (sender gen + encode + decode + judger) + LinkModel.t(measured payload bytes).
Controller replay: profile fit on even item ids, evaluated on odd ones (no in-sample numbers).
"""

import argparse
import math
import random
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from kvnet.controller import LinkModel, Profile, choose_cost, load_jsonl  # noqa: E402

# fixed slot per entity (validated categorical order); marker = secondary encoding (3 slots < 3:1 contrast)
STYLE = {
    "text": ("#2a78d6", "o", "text"),
    "kv_full": ("#eb6834", "s", "KV full"),
    "kv_int8": ("#1baf7a", "^", "KV int8"),
    "kv_int4": ("#eda100", "v", "KV int4"),
    "kv_topk": ("#e87ba4", "D", "KV top-k 25%"),
    "kv_latent_only": ("#008300", "P", "KV latent-only"),
    "kv_text": ("#7a5c3e", "X", "KV of text"),
    "cost": ("#4a3aa7", "*", "cost-model controller"),
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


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
        fastest_fmt = lambda i: min(fmts, key=lambda f: compute_s(by[(f, i)]))  # noqa: E731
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

    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
