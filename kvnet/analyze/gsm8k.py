"""GSM8K sections: per-format summary, link model, crossover, latency/accuracy/breakdown figures (fig1-3),
the controller replay (fig4) and Jev, the spot check, KV-of-text (fig5), the accuracy audit, the network's
share of each format's time, the controller live, and escalation on an unboxed answer (fig15a: quality vs latency)."""

import random
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from kvnet.analyze.common import (
    CHAIN_STYLE, CRITIC, ESCALATE_FROM, GRID, INK2, STYLE, auc, boxed, ci95, compute_s, cut_off, gpu_short, handoff_s, section, short,
    style_axes,
)  # fmt: skip
from kvnet.constants import DROP, RANDOM_DROP
from kvnet.controller import Controller, Profile, choose_cost, file_sha256, load_jsonl, load_profile


@section
def summary_table(md, by, fmts, items):
    """Per-format summary: accuracy (95% CI), payload and every compute part (medians)."""
    md.append("## Per-format summary (medians)\n\n| format | acc (95% CI) | payload | sender gen | encode | decode | judger | compute total |\n|---|---|---|---|---|---|---|---|")
    for f in fmts:
        rs = [by[(f, i)] for i in items]
        k = sum(r["correct"] for r in rs)
        lo, hi = ci95(k, len(rs))
        m = lambda key: st.median(r[key] for r in rs)  # noqa: E731
        md.append(f"| {f} | {k / len(rs):.2f} ({lo:.2f}-{hi:.2f}) | {m('payload_bytes') / 1e6:.2f} MB | {m('t_sender_gen'):.1f} s | "
                  f"{m('t_encode') * 1e3:.0f} ms | {m('t_decode') * 1e3:.0f} ms | {m('t_recv_gen'):.1f} s | {st.median(map(compute_s, rs)):.1f} s |")  # fmt: skip


@section
def link_table(md, link):
    """The measured link model per netem setting: latency term and goodput."""
    md.append("\n## Measured link (tc netem, a->b)\n\n| set bw | rtt | latency term | goodput |\n|---|---|---|---|")
    for (bw, rtt), (a, _) in sorted(link.fit.items()):
        md.append(f"| {'unshaped' if bw == 0 else f'{bw:g} Mbps'} | {rtt:g} ms | {a * 1e3:.1f} ms | {link.goodput_mbps(bw, rtt):.0f} Mbps |")


@section
def crossover_table(md, by, fmts, items):
    """Crossover vs text on an ideal link: KV format f beats text when 8 (B_f - B_text) / bw < C_text - C_f."""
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


@section
def latency_figure(out, by, fmts, items, link, bws, rtts):
    """fig1: mean end-to-end time vs bandwidth per format, one figure per RTT."""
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


@section
def accuracy_figure(out, by, fmts, items):
    """fig2: accuracy (95% CI) vs median message size."""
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


@section
def breakdown_figure(out, by, fmts, items, link, bws, rtts):
    """fig3: where each format's time goes at one bandwidth (100 Mbps when measured)."""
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


@section
def controller_replay(md, out, by, fmts, items, link, bws, rtts, jev_path, acc_tol):
    """Controller replay (fig4): profile fit on even item ids, evaluated on odd ones, against fixed formats, the oracle
    and (with --jev) Jev and random routing of the same number of items. The controller and the oracle choose among
    the formats the live controller may pick (choices()): fmts plus the informed drops measured on every item. Returns
    the profile (the live section and fig15a use it)."""
    cands = choices(by, fmts, items)
    train = [by[(f, i)] for f in cands for i in items if i % 2 == 0]
    test = [i for i in items if i % 2 == 1]
    prof = Profile(train)
    jev = {r["item_id"]: r for r in load_jsonl(jev_path)} if jev_path else {}
    if jev and (miss := [i for i in items if i not in jev]):
        md.append(f"\n> Jev scores are missing for {len(miss)} of the {len(items)} items (e.g. {miss[:5]}): the Jev rows are left "
                  "out (score every item: kvnet.jev with --first/--max_samples covering them).")  # fmt: skip
        jev = {}
    if jev:
        md.append("\n## Jev fidelity signal\n\nAUC of Jev P(needs full fidelity) for predicting a wrong answer (all items):\n\n| format | AUC | error rate |\n|---|---|---|")
        for f in fmts:
            ys = [not by[(f, i)]["correct"] for i in items if i in jev]
            md.append(f"| {f} | {auc([jev[i]['p_full'] for i in items if i in jev], ys):.2f} | {st.mean(ys):.2f} |")
        md.append(f"\nJev latency: median {st.median(r['t_jev'] for r in jev.values()) * 1e3:.0f} ms (charged to every jev@ decision).")
        train_p = sorted(jev[i]["p_full"] for i in items if i % 2 == 0 and i in jev)
        jev_thr = {q: train_p[int(len(train_p) * (1 - q))] for q in (0.2, 0.4)}  # route top-q hardest (train quantile)
    tols = {f"cost@{t:g}": t for t in acc_tol}
    fig_tol = list(tols)[min(2, len(tols) - 1)]
    allowed = "; ".join(f"{k}: {', '.join(prof.allowed(t))}" for k, t in tols.items())
    md.append(f"\n## Controller replay (profile: {len(items) - len(test)} even items; eval: {len(test)} odd items)\n\n"
              f"cost@tol keeps formats within tol of the best profiled accuracy, then picks the fastest predicted. Allowed: {allowed}.\n\n"
              "| rtt | bw | policy | mean e2e | accuracy | mean MB | picks |\n|---|---|---|---|---|---|---|")  # fmt: skip
    equal = []  # Jev vs random routings of the same count, at the first RTT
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
                    routed = {i for i in test if jev[i]["p_full"] >= thr}  # the threshold is fit on training items
                    policies[f"jev@top{q:.0%}"] = {i: accurate[i] if i in routed else fast[i] for i in test}
                    hard = set(rng.sample(test, len(routed)))  # as many items as Jev routes on these, not q of them
                    policies[f"random@top{q:.0%}"] = {i: accurate[i] if i in hard else fast[i] for i in test}
                    if rtt == rtts[0]:
                        equal.append((bw, q, *jev_vs_random(test, routed, accurate, fast, e2e, by, jev)))
            policies["oracle"] = {i: min([f for f in cands if by[(f, i)]["correct"]] or cands, key=lambda f: e2e(f, i)) for i in test}
            for name, pick in policies.items():
                t = st.mean(e2e(pick[i], i) + (jev[i]["t_jev"] if name.startswith("jev@") else 0) for i in test)
                acc = st.mean(by[(pick[i], i)]["correct"] for i in test)
                mb = st.mean(by[(pick[i], i)]["payload_bytes"] for i in test) / 1e6
                counts = {f: list(pick.values()).count(f) for f in cands if f in pick.values()}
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
    if equal:
        md.append(f"\n## Jev vs random routing of the same number of items (held-out items, RTT {rtts[0]:g} ms)\n\n"
                  "Jev sends the items it scores above the training items' top-q quantile to the most accurate format "
                  "(cost@0) and the rest to the fastest (cost@1); random sends the same number of items, drawn "
                  f"{N_DRAWS} times. P(random at least as accurate / fast) = share of random draws with accuracy >= Jev's / "
                  "mean e2e <= Jev's (its call time included). Jev beats chance only where both are small.\n\n"
                  "| bw | q | items routed | Jev: accuracy, e2e | random: accuracy (5-95%) | random: e2e (5-95%) | "
                  "P(random at least as accurate) | P(random at least as fast) |\n|---|---|---|---|---|---|---|---|")  # fmt: skip
        for bw, q, k, acc_j, t_j, accs, ts, p_acc, p_t in equal:
            md.append(f"| {bw:g} | {q:.0%} | {k} | {acc_j:.2f}, {t_j:.1f} s | {st.mean(accs):.2f} ({accs[len(accs) // 20]:.2f}-"
                      f"{accs[-len(accs) // 20 - 1]:.2f}) | {st.mean(ts):.1f} s ({ts[len(ts) // 20]:.1f}-{ts[-len(ts) // 20 - 1]:.1f}) | "
                      f"{p_acc:.2f} | {p_t:.2f} |")  # fmt: skip
    return prof


N_DRAWS = 2000


def choices(by, fmts, items):
    """What the controller may pick on GSM8K (replay, fig15a and the live runs' CHOICES in scripts/session.sh): the
    styled formats, plus the informed drops (kv_drop_critic, _planner, _prompts) where every item has them; the
    size-matched random drops are controls, not choices."""
    return fmts + [f for f in DROP if f not in RANDOM_DROP and f not in fmts and all((f, i) in by for i in items)]


def jev_vs_random(test, routed, accurate, fast, e2e, by, jev, n_draws=N_DRAWS, seed=0):
    """Jev's routing vs n_draws random routings of as many items (the accurate format for those, the fastest for the
    rest): (items routed, Jev's accuracy, Jev's mean e2e with its call time, random accuracies sorted, random mean e2es
    sorted, share of draws at least as accurate as Jev, share at least as fast)."""
    acc = {i: (by[(accurate[i], i)]["correct"], by[(fast[i], i)]["correct"]) for i in test}  # (routed, not routed)
    t = {i: (e2e(accurate[i], i), e2e(fast[i], i)) for i in test}
    base_acc, base_t = sum(a for _, a in acc.values()), sum(x for _, x in t.values())

    def score(chosen):  # accuracy and mean e2e when exactly the chosen items get the accurate format
        return ((base_acc + sum(acc[i][0] - acc[i][1] for i in chosen)) / len(test),
                (base_t + sum(t[i][0] - t[i][1] for i in chosen)) / len(test))  # fmt: skip

    acc_j, t_j = score(routed)
    t_j += st.mean(jev[i]["t_jev"] for i in test)
    rng = random.Random(seed)
    draws = [score(rng.sample(test, len(routed))) for _ in range(n_draws)]
    accs, ts = sorted(a for a, _ in draws), sorted(x for _, x in draws)
    return len(routed), acc_j, t_j, accs, ts, sum(a >= acc_j for a in accs) / n_draws, sum(x <= t_j for x in ts) / n_draws


@section
def boot95(stat, n, n_boot=2000, seed=0):
    """95% percentile interval of stat(index array) over n_boot resamples of n items with replacement."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    vals = np.sort([stat(ix) for ix in idx])
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def spot_section(md, by, link, spot_paths):
    """Spot check: measured e2e (real runs under netem) vs compute pass + link model for the same items; the error's
    95% interval resamples the items (about 10 per row: the composition check is coarse)."""
    spot = [r for r in load_jsonl(*spot_paths) if r["item_id"] > 0 and not r.get("oom")]
    if spot:
        groups, other_path = {}, 0
        for r in spot:
            if (r["fmt"], r["item_id"]) in by:
                if r.get("transport", "codec") != by[(r["fmt"], r["item_id"])].get("transport", "codec"):
                    other_path += 1  # e.g. chain_kv sent over kvnet.fastkv, its compute pass over the codec: no like-for-like
                    continue
                groups.setdefault((r["fmt"], r["bw_mbps"]), []).append(r)
        if groups:
            md.append("\n## Validation: measured e2e vs compute-pass + link model\n\n| fmt | bw | n | measured mean | predicted mean | "
                      "error (95% CI) | measured xfer | predicted xfer |\n|---|---|---|---|---|---|---|---|")  # fmt: skip
        for (f, bw), rs in sorted(groups.items()):
            m = np.array([r["t_e2e"] for r in rs])
            p = np.array([compute_s(by[(f, r["item_id"])]) + link.t(by[(f, r["item_id"])]["payload_bytes"], bw, r["rtt_ms"]) for r in rs])
            lo, hi = boot95(lambda ix: p[ix].mean() / m[ix].mean() - 1, len(rs))
            mx, px = st.mean(r["t_xfer"] for r in rs), st.mean(link.t(r["payload_bytes"], bw, r["rtt_ms"]) for r in rs)
            md.append(f"| {f} | {bw:g} | {len(rs)} | {m.mean():.1f} s | {p.mean():.1f} s | {p.mean() / m.mean() - 1:+.0%} "
                      f"({lo:+.0%} to {hi:+.0%}) | {mx:.2f} s | {px:.2f} s |")  # fmt: skip
        if other_path:
            md.append(f"\n{other_path} spot rows went over a different transport than their compute pass and are left out here "
                      "(KV-of-text shows them measured across machines).")  # fmt: skip


@section
def kv_of_text(md, out, by, chain, link, rtts, spot_paths=()):
    """One sender generation handed off as token ids (Judger re-prefills) or as its KV cache: the pure
    send-state vs recompute trade-off. Medians (robust to each machine's warmup item). With spot-check rows of the
    chain formats (real a -> b runs), also the hand-offs measured across machines, on whatever transport they used."""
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
    kv_of_text_measured(md, [r for r in load_jsonl(*spot_paths) if r["item_id"] > 0 and r["fmt"] in chain], chain)


def kv_of_text_measured(md, spot, chain):
    """KV-of-text hand-offs measured across machines (scripts/midterm_pass.sh STEPS=kvtext: spot_check.sh on the
    final transport): per link, each chain format's median encode, transfer, decode and receiver re-prefill on the same
    items and generations, their sum, and the speedup over chain_text (the receiver re-reads the reasoning)."""
    if not spot or "chain_text" not in {r["fmt"] for r in spot}:
        return
    md.append("\nMeasured across machines (real a -> b runs: one sender generation per item, handed off each way; medians "
              "over items every format finished):\n\n"
              "| link | format | transport | items | encode | transfer | decode | re-prefill | hand-off | speedup vs chain_text "
              "(95% CI over items) | same final answer as chain_text |\n|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for bw, rtt in sorted({(r["bw_mbps"], r["rtt_ms"]) for r in spot}):
        by = {(r["fmt"], r["item_id"]): r for r in spot if (r["bw_mbps"], r["rtt_ms"]) == (bw, rtt)}
        fs = [f for f in chain if any(k[0] == f for k in by)]
        ids = sorted({i for (_, i) in by if all((f, i) in by for f in fs)})
        if not ids or "chain_text" not in fs:
            continue
        hand = {f: st.median(handoff_s(by[(f, i)], by[(f, i)]["t_xfer"]) for i in ids) for f in fs}
        each = {f: np.array([handoff_s(by[(f, i)], by[(f, i)]["t_xfer"]) for i in ids]) for f in fs}
        name = f"{'unshaped' if bw == 0 else f'{bw:g} Mbps'}, RTT {rtt:g} ms"
        for f in fs:
            rs = [by[(f, i)] for i in ids]
            med = lambda key: st.median(r[key] for r in rs) * 1e3  # noqa: E731
            path = f"{rs[0].get('transport') or 'codec'}" + (f" x{rs[0]['stripes']}" if (rs[0].get("stripes") or 1) > 1 else "")
            same = st.mean(by[(f, i)]["pred"] == by[("chain_text", i)]["pred"] for i in ids)
            lo, hi = boot95(lambda ix, f=f: np.median(each["chain_text"][ix]) / np.median(each[f][ix]), len(ids))
            md.append(f"| {name} | {f} | {path} | {len(ids)} | {med('t_encode'):.0f} ms | {med('t_xfer'):.0f} ms | {med('t_decode'):.0f} ms | "
                      f"{med('t_recv_prefill'):.0f} ms | {hand[f] * 1e3:.0f} ms | {hand['chain_text'] / hand[f]:.2f}x ({lo:.2f}-{hi:.2f}) | "
                      f"{same:.2f} |")  # fmt: skip


@section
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


@section
def transport_agreement(md, by, live=(), spot=()):
    """The transport moves the state exactly: the same question, format and seed sent between the two machines over the
    network (the live controller's runs, the spot check; often another transport too) must give the identical answer
    the compute pass got over loopback. Every hand-off is deterministic (the lossy ones quantize the same way each time),
    so anything short of 100% means the state changed in transit."""
    pairs = {}
    for name, rows in (("controller, live (a -> b)", live), ("spot check (a -> b)", spot)):
        for r in rows:
            b = by.get((r["fmt"], r["item_id"]))
            if r["item_id"] > 0 and not r.get("oom") and b is not None and b.get("seed", 42) == r.get("seed", 42):
                pairs.setdefault(name, []).append((r, b))
    if not pairs:
        return
    md.append("\n## Does crossing the network change an answer? (GSM8K)\n\nThe same question, format and seed as in the compute "
              "pass (loopback), sent a -> b. Hand-offs are deterministic, so the answer must be identical.\n\n"
              "| runs | pairs | identical answers | same grade | formats |\n|---|---|---|---|---|")  # fmt: skip
    for name, ps in pairs.items():
        same = sum(r["answer"] == b["answer"] for r, b in ps)
        grade = sum(r["correct"] == b["correct"] for r, b in ps)
        md.append(f"| {name} | {len(ps)} | {same} ({same / len(ps):.0%}) | {grade / len(ps):.0%} | "
                  f"{', '.join(sorted({r['fmt'] for r, _ in ps}))} |")  # fmt: skip


@section
def controller_live_section(md, live, by, link, fmts, prof, causal=(), profile_path=None):
    """Live runs of the cost controller (kvnet.agent --policy cost) against the replay of the same items: realized vs
    replay-predicted e2e for the formats it picked, agreement with the choice a known link gives, the best fixed
    format on the same items, and the controller's own overhead (decision per message, link probe per connection).
    Item 0 is warmup. Agreement re-runs the decisions with the profile the live runs recorded (path + sha256), or
    --profile; failing both, one fit on the compute pass's even items. Replay lookups use the compute pass, then the
    causal pass for formats the compute pass lacks (kv_drop_*), which never enter fmts or figures 1-4. Accuracy is
    shown only with its Wilson interval: ~10 items per link cannot rank formats on accuracy."""
    rows = [r for r in live if r.get("controller") and r["item_id"] > 0 and not r.get("oom")]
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
    order = list(dict.fromkeys([*fmts, *DROP]))  # what a GSM8K controller can pick (not KV-of-text's chain_* formats)
    groups = {}
    for r in rows:
        groups.setdefault((r["bw_mbps"], r["rtt_ms"]), []).append(r)
    md.append("\n## Controller, live (per-message choice inside kvnet.agent, held-out items)\n\n"
              "The sender asks the controller before reasoning; the link is estimated online (probe at connect, then every "
              "transfer), not given. Replay = compute pass (causal pass for kv_drop_* picks) + bwpass link model for the same "
              "items and picks; agreement = same pick as with the link known, re-run with " + source + "; best fixed = fastest "
              "fixed format on these items (replay, picked afterwards on them: an optimistic baseline); vs best fixed = the "
              "controller's picks replayed against it, like for like (live e2e also carries the live run's transport and link). "
              "Results here are latency, picks, agreement and overhead; accuracy carries its Wilson 95% interval and, at ~10 "
              "items per link, cannot compare formats.\n\n"
              "| link | n | link estimate | picks | live e2e | replay e2e | live acc (95% CI) | agreement | best fixed (replay) | "
              "vs best fixed (replay) | decision | probe |\n|---|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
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
        agree, best, vs = "-", "-", "-"
        if known and (bw, rtt) in plink.fit:
            tol = rs[0]["controller"]["acc_tol"]
            ctl = Controller(prof, plink, tol, bw, rtt, choices=rs[0]["controller"].get("choices"))
            agree = f"{st.mean(ctl.choose(r['controller']['n_ctx_pred'])[0] == r['fmt'] for r in rs):.0%}"
            ids = [r["item_id"] for r in rs]
            allowed = rs[0]["controller"].get("choices") or order  # the formats this run could pick
            cands = [f for f in order if f in allowed and all((f, i) in look for i in ids)]
            if cands:
                e2e = {f: st.mean(compute_s(look[(f, i)]) + link.t(look[(f, i)]["payload_bytes"], bw, rtt) for i in ids) for f in cands}
                f = min(e2e, key=e2e.get)
                best = f"{f} {e2e[f]:.1f} s, acc {acc_ci([look[(f, i)]['correct'] for i in ids])}"
                if replay is not None and len(same) == len(rs):
                    vs = f"{replay / e2e[f] - 1:+.1%}"
        md.append(f"| {name} | {len(rs)} | {est_s} | {picks} | {st.mean(r['t_e2e'] for r in rs):.1f} s | "
                  f"{'-' if replay is None else f'{replay:.1f} s'} | {acc_ci([r['correct'] for r in rs])} | {agree} | {best} | {vs} | "
                  f"{st.median(r['t_decide'] for r in rs) * 1e3:.1f} ms | {rs[0]['controller'].get('t_probe', 0) * 1e3:.0f} ms |")  # fmt: skip


@section
def accuracy_audit(md, by, fmts, items):
    """With the whole cache the Judger often finishes reasoning, then answers in the Critic's 'Original Plan: /
    Feedback:' template (that prompt is in the cache) instead of \\boxed{}. Unboxed answers are graded by their
    last number (extract_gsm8k_answer), which is right less often than a boxed answer."""
    acc = lambda rs: f"{st.mean(r['correct'] for r in rs):.2f}" if rs else "-"  # noqa: E731
    capped = all(cut_off(by[(f, i)]) is not None for f in fmts for i in items)  # rows that report the Judger's token cap
    md.append("\n## Accuracy audit: answers without \\boxed{}\n\nWithout \\boxed{} the grader takes the last number in the answer."
              + (" At the cap = the Judger stopped at its token limit (the answer may be unfinished): a format that rambles loses "
                 "accuracy there, not to the hand-off." if capped else "")
              + "\n\n| format | acc | boxed | acc among boxed | acc among unboxed | unboxed in Critic template |"
              + (" at the token cap | acc without those |" if capped else "")
              + "\n|---|---|---|---|---|---|" + ("---|---|" if capped else ""))  # fmt: skip
    for f in fmts:
        rs = [by[(f, i)] for i in items]
        bx = [r for r in rs if boxed(r)]
        unboxed = [r for r in rs if not boxed(r)]
        cap = ""
        if capped:
            done = [r for r in rs if not cut_off(r)]
            cap = f" {1 - len(done) / len(rs):.0%} | {acc(done)} |"
        md.append(f"| {f} | {st.mean(r['correct'] for r in rs):.2f} | {len(bx) / len(rs):.2f} | "
                  f"{acc(bx)} | {acc(unboxed)} | "
                  f"{sum(bool(CRITIC.search(r['answer'])) for r in unboxed)}/{len(unboxed)} |{cap}")  # fmt: skip


@section
def escalation_section(md, out, by, fmts, items, link, bws, rtt, prof=None, acc_tol=0.2, n_draws=2000, seed=0):
    """Answer quality and latency, per message, from the Judger's own output: send a compressed cache first; if its
    answer has no \\boxed{}, hand the question off again as written reasoning (text: the sender writes, the Judger
    re-reads). No fitted parameters, so every item counts. Per bandwidth: accuracy (95% Wilson), mean e2e (the first
    hand-off, plus the whole text message when escalated), share escalated; against always-text, always-first and
    random escalation of the same number of items (n_draws draws). fig15a: quality vs latency of every policy on the
    held-out (odd) items at one bandwidth, next to the controller (cost@acc_tol, profile fit on even items)."""
    firsts = [f for f in ESCALATE_FROM if f in fmts]
    if "text" not in fmts or not firsts:
        return
    e2e = lambda f, i, bw: compute_s(by[(f, i)]) + link.t(by[(f, i)]["payload_bytes"], bw, rtt)  # noqa: E731
    md.append(f"\n## Escalate on an unboxed answer: answer quality and latency (all {len(items)} items, RTT {rtt:g} ms)\n\n"
              "Send a compressed cache; if the Judger's answer has no \\\\boxed{}, hand the question off again as written reasoning "
              "(the sender writes, the Judger re-reads), paying for both. The rule has no fitted parameters. How informative the "
              "signal is:\n\n| first format | boxed share | accuracy when boxed (95% CI) | accuracy when unboxed (95% CI) |\n|---|---|---|---|")  # fmt: skip
    for f in firsts:
        rs = [by[(f, i)] for i in items]
        b, u = [r["correct"] for r in rs if boxed(r)], [r["correct"] for r in rs if not boxed(r)]
        cell = lambda xs: "-" if not xs else f"{st.mean(xs):.2f} ({max(0.0, ci95(sum(xs), len(xs))[0]):.2f}-{ci95(sum(xs), len(xs))[1]:.2f}), n={len(xs)}"  # noqa: E731
        md.append(f"| {f} | {len(b) / len(rs):.2f} | {cell(b)} | {cell(u)} |")
    md.append(f"\nPer bandwidth (random = escalating as many items at random, {n_draws} draws: mean accuracy and 5-95% range; "
              "P = share of random draws at least as accurate):\n\n"
              "| bw | policy | accuracy (95% CI) | mean e2e | escalated | random escalation: accuracy | P |\n|---|---|---|---|---|---|---|")  # fmt: skip
    show = [b for b in bws if b in (10, 100, 1000)] or bws
    rng = random.Random(seed)
    for bw in show:
        rows = [("always text", {i: "text" for i in items}, None)]
        for f in firsts:
            esc = {i for i in items if not boxed(by[(f, i)])}
            rows.append((f"always {f}", {i: f for i in items}, None))
            rows.append((f"{f}, unboxed -> text", {i: f for i in items}, esc))
        for name, first, esc in rows:
            esc = esc or set()
            acc = [by[("text" if i in esc else first[i], i)]["correct"] for i in items]
            t = st.mean(e2e(first[i], i, bw) + (e2e("text", i, bw) if i in esc else 0) for i in items)
            lo, hi = ci95(sum(acc), len(acc))
            rand = p = "-"
            if esc:
                f = first[items[0]]
                draws = sorted(st.mean(by[("text" if i in pick else f, i)]["correct"] for i in items)
                               for pick in (set(rng.sample(items, len(esc))) for _ in range(n_draws)))  # fmt: skip
                rand = f"{st.mean(draws):.2f} ({draws[n_draws // 20]:.2f}-{draws[-n_draws // 20 - 1]:.2f})"
                p = f"{sum(d >= st.mean(acc) for d in draws) / n_draws:.3f}"
            md.append(f"| {bw:g} | {name} | {st.mean(acc):.2f} ({lo:.2f}-{hi:.2f}) | {t:.1f} s | {len(esc) / len(items):.0%} | {rand} | {p} |")
    quality_latency_figure(out, by, fmts, items, link, bws, rtt, firsts, e2e, prof, acc_tol)


def quality_latency_figure(out, by, fmts, items, link, bws, rtt, firsts, e2e, prof, acc_tol, n_boot=1000, seed=0):
    """fig15a: accuracy (95% Wilson) vs mean end-to-end time (95% bootstrap over items) of every policy on the held-out
    (odd) items at one bandwidth: the fixed formats, escalation, the controller (cost@acc_tol), the oracle."""
    test = [i for i in items if i % 2 == 1]
    bw = 100 if 100 in bws else bws[len(bws) // 2]
    pol = {f: ({i: f for i in test}, set()) for f in fmts}
    for f in firsts:
        pol[f"{f} -> text if unboxed"] = ({i: f for i in test}, {i for i in test if not boxed(by[(f, i)])})
    if prof is not None:
        pol[f"controller (cost@{acc_tol:g})"] = ({i: choose_cost(prof, link, by[("kv_full", i)]["n_ctx_tokens"], bw, rtt, acc_tol) for i in test}, set())
    cands = [f for f in prof.fmts if all((f, i) in by for i in test)] if prof is not None else fmts  # the controller's choices
    pol["oracle"] = ({i: min([f for f in cands if by[(f, i)]["correct"]] or cands, key=lambda f: e2e(f, i, bw)) for i in test}, set())
    rng = random.Random(seed)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    labels = {}  # (t, acc) -> names: policies that pick the same formats land on one point and share a label
    for name, (first, esc) in pol.items():
        ts = [e2e(first[i], i, bw) + (e2e("text", i, bw) if i in esc else 0) for i in test]
        acc = [by[("text" if i in esc else first[i], i)]["correct"] for i in test]
        boots = sorted(st.mean(rng.choices(ts, k=len(ts))) for _ in range(n_boot))
        lo, hi = ci95(sum(acc), len(acc))
        a, t = st.mean(acc), st.mean(ts)
        base = name.split(" ")[0]
        col, mk = (STYLE[base][0], STYLE[base][1]) if base in STYLE else (STYLE["cost"][0], "*") if name.startswith("controller") else (INK2, "o")
        if "unboxed" in name:
            mk = "X"
        ax.errorbar([t], [a], xerr=[[t - boots[n_boot // 40]], [boots[-n_boot // 40 - 1] - t]], yerr=[[a - lo], [hi - a]],
                    color=col, marker=mk, markersize=8 if mk in "*X" else 6, capsize=2, linewidth=1.2, linestyle="none",
                    markerfacecolor="white" if name == "oracle" else col)  # fmt: skip
        label = STYLE[name][2] if name in STYLE else f"{STYLE[base][2]} → text if unboxed" if "unboxed" in name else name
        labels.setdefault((round(t, 3), round(a, 4)), []).append(label)
    for (t, a), names in labels.items():
        ax.annotate(" = ".join(names), (t, a), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK2)
    style_axes(ax, f"Answer quality vs latency per policy, held-out items ({bw:g} Mbps, RTT {rtt:g} ms)",
               "mean end-to-end time (s; 95% bootstrap)", "accuracy (95% Wilson)")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fig15a_quality_latency_gsm8k.png")
    plt.close(fig)


@section
def across_models_section(md, primary, extra):
    """GSM8K across models (--compute plus --compute_extra, e.g. Qwen3-8B's pass on the L40S pair): per model, each
    format's accuracy (95% Wilson), payload and boxed share on the items every format finished, then escalation on an
    unboxed answer per model. Accuracy depends on the model, not the machine, so it compares across models; time
    does not when they ran on different GPUs, so it is left out here."""
    order = [*STYLE, *DROP]
    rows = [r for r in primary + extra if r["item_id"] > 0 and r["fmt"] in order]
    groups = sorted({(r["model"], gpu_short(r.get("gpu"))) for r in rows}, key=lambda g: g[0])
    if len({m for m, _ in groups}) < 2:
        return
    per = {}  # (model, gpu) -> (by, formats, items every format finished)
    for model, g in groups:
        rs = [r for r in rows if (r["model"], gpu_short(r.get("gpu"))) == (model, g)]
        by = {(r["fmt"], r["item_id"]): r for r in rs}
        fmts = [f for f in order if any(k[0] == f for k in by)]
        per[(model, g)] = (by, fmts, {i for (_, i) in by if all((f, i) in by for f in fmts)})
    common = sorted(set.intersection(*(it for _, _, it in per.values())))  # models compare on the same questions
    md.append("\n## GSM8K across models\n\nPer model (its GPU in brackets; accuracy does not depend on it): each format's accuracy, "
              f"payload and boxed share on the {len(common)} items every model ran with every format (the same questions for "
              "all models, so their accuracies pair), and escalation on an unboxed answer.\n\n"
              "| model | format | items | accuracy (95% CI) | payload | boxed |\n|---|---|---|---|---|---|")  # fmt: skip
    esc_rows = []
    for (model, g), (by, fmts, _) in per.items():
        items = common
        if not items:
            continue
        for f in fmts:
            k = sum(by[(f, i)]["correct"] for i in items)
            lo, hi = ci95(k, len(items))
            md.append(f"| {short(model)} ({g}) | {f} | {len(items)} | {k / len(items):.2f} ({max(0.0, lo):.2f}-{hi:.2f}) | "
                      f"{st.median(by[(f, i)]['payload_bytes'] for i in items) / 1e6:.1f} MB | "
                      f"{st.mean(boxed(by[(f, i)]) for i in items):.2f} |")  # fmt: skip
        if "text" in fmts:
            for f in (x for x in ESCALATE_FROM if x in fmts):
                esc = [i for i in items if not boxed(by[(f, i)])]
                acc = st.mean(by[("text" if i in esc else f, i)]["correct"] for i in items)
                esc_rows.append(f"| {short(model)} ({g}) | {f}, unboxed -> text | {acc:.2f} | {len(esc) / len(items):.0%} | "
                                f"{st.mean(by[('text', i)]['correct'] for i in items):.2f} | {st.mean(by[(f, i)]['correct'] for i in items):.2f} |")  # fmt: skip
    if esc_rows:
        md.append("\n| model | escalation | accuracy | escalated | always text | always the first format |\n|---|---|---|---|---|---|")
        md.extend(esc_rows)
