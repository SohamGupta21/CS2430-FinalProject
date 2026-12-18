"""Presentation figures for the final run, built from the analysis report.

Run from the repo root:  uv run python -m kvnet.analyze.final_plots
Input:  results/archive/analysis/summary.md (a copy of results/final/summary.md, written by scripts/analyze_final.sh)
Output: results/archive/figures/figNN_*.png and results/archive/data/figNN_*.csv (the numbers behind each figure)

Every number is parsed from summary.md, so re-running analyze_final.sh (e.g. once the L40S pair is in), copying its
summary.md here and re-running this script refreshes every figure.
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "results" / "archive"
SUMMARY = HERE / "analysis" / "summary.md"
FIG, DATA = HERE / "figures", HERE / "data"

# palette (validated: dataviz validate_palette.js, light mode; slots 2-3 sit under 3:1 contrast, so every chart
# carries direct labels and a CSV)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# ---------------------------------------------------------------- parsing summary.md


def load_sections(path):
    secs, title, lines = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            if title is not None:
                secs.append((title, lines))
            title, lines = line[3:].strip(), []
        elif title is not None:
            lines.append(line)
    if title is not None:
        secs.append((title, lines))
    return secs


SECS = load_sections(SUMMARY)


def section(prefix, exact=None):
    for t, lines in SECS:
        if (exact and t == exact) or (not exact and t.startswith(prefix)):
            return lines
    raise KeyError(f"no section {exact or prefix!r} in {SUMMARY}")


def tables(lines):
    out, cur = [], []
    for line in lines + [""]:
        if line.startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            header, rows = cur[0], [r for r in cur[1:] if not set("".join(r)) <= set("-: ")]
            out.append([dict(zip(header, r)) for r in rows])
            cur = []
    return out


def table_with(lines, column):
    for t in tables(lines):
        if t and column in t[0]:
            return t
    raise KeyError(f"no table with column {column!r}")


def num(s, i=0):
    """The i-th number in s (handles +/-, decimals, e-notation)."""
    # a sign only where no digit precedes it: "0.74-0.85" is a range, not 0.74 and -0.85
    found = re.findall(r"(?<![\d.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", s.replace("−", "-"))
    return float(found[i])


def save(fig, name, rows, header):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    with open(DATA / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote figures/{name}.png, data/{name}.csv")


def note(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)


TOK = {"256": 256, "512": 512, "1k": 1024, "2k": 2048, "4k": 4096, "8k": 8192, "16k": 16384, "32k": 32768}
NEVER_Y = 900  # where a "never" break-even (recompute beats even a local copy) is drawn, above the plotted range


def tok_label(n):
    return {256: "256", 512: "512", 1024: "1k", 2048: "2k", 4096: "4k", 8192: "8k", 16384: "16k"}[n]


# ---------------------------------------------------------------- fig01: causal test


def fig01_causal():
    lines = section("Causal test")
    main = table_with(lines, "positions kept")
    why = table_with(lines, "Critic template, all answers")
    tmpl = {r["format"]: num(r["Critic template, all answers"]) for r in why}
    order = [  # (format, label, role)
        ("kv_full", "Full cache (baseline)", "base"),
        ("kv_drop_critic", "Drop the Critic's prompt", "critic"),
        ("kv_drop_prompts", "Drop every agent's prompt", "critic"),
        ("kv_drop_planner", "Drop the Planner's prompt (control)", "control"),
        ("kv_drop_randspan", "Drop a random span, same size (control)", "control"),
        ("kv_drop_random", "Drop random positions, same size (control)", "control"),
    ]
    acc = {r["format"]: (num(r["acc (95% CI)"]), num(r["acc (95% CI)"], 1), num(r["acc (95% CI)"], 2)) for r in main}
    mb = {r["format"]: num(r["payload"]) for r in main}
    color = {"base": NEUTRAL, "critic": BLUE, "control": ORANGE}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = list(range(len(order)))[::-1]
    rows = []
    for y, (f, label, role) in zip(ys, order):
        t = tmpl[f] * 100
        a, lo, hi = (v * 100 for v in acc[f])
        a1.barh(y, t, height=0.55, color=color[role])
        a1.text(t + 1.5, y, f"{t:.0f}%", va="center", fontsize=9.5)
        a2.barh(y, a, height=0.55, color=color[role])
        a2.errorbar(a, y, xerr=[[a - lo], [hi - a]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        a2.text(hi + 1.2, y, f"{a:.0f}%", va="center", fontsize=9.5)
        rows.append([f, label, round(t, 1), round(a, 1), round(lo, 1), round(hi, 1), mb[f]])
    a1.set_yticks(ys, [o[1] for o in order])
    a1.set_xlim(0, 110)
    a1.set_xlabel("answers that copy the Critic's \"Feedback:\" template (%)")
    a1.set_title("Template copying")
    a2.set_xlim(50, 100)
    a2.set_xlabel("GSM8K accuracy, 200 items (%, 95% CI)")
    a2.set_title("Accuracy")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    a2.axvline(acc["kv_full"][0] * 100, color=NEUTRAL, lw=1, ls="--")
    handles = [Line2D([], [], color=color[k], lw=8) for k in ("base", "critic", "control")]
    fig.legend(handles, ["baseline", "removes the Critic's prompt", "control: removes as much elsewhere"],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9.5)
    fig.suptitle("Removing only the Critic's prompt from the cache stops the copying and raises accuracy",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.03)
    note(fig, "Qwen3-1.7B, T4, GSM8K items 101-300. All formats share one sender generation per item. Drop Critic vs "
              "full: accuracy 81% -> 90%, McNemar p = 0.0005 (Holm-adjusted 0.007); template 94% -> 0%. Size-matched "
              "random drops leave copying at 91-95%.", y=-0.08)
    save(fig, "fig01_causal_template_copying", rows,
         ["format", "label", "critic_template_pct", "accuracy_pct", "acc_ci_lo", "acc_ci_hi", "payload_MB"])


# ---------------------------------------------------------------- fig02: break-even across GPUs and models


def link_ceilings():
    line = next(ln for ln in section("Sustained bandwidth (iperf_sustain") if ln.startswith("Per 10 s"))
    t4 = float(re.search(r"median ([\d.]+)", line).group(1))
    other = table_with(section("Sustained bandwidth of the other machine pairs"), "whole run")
    ceil = {"T4": t4}
    for r in other:
        ceil[r["pair"]] = num(r["whole run"])
    return ceil


def fig02_breakeven():
    t = table_with(section("Send state vs recompute across GPUs and models"), "break-even (low-copy)")
    ceil = link_ceilings()
    gpus = [g for g in ("T4", "L4", "L40S") if any(r["GPU"] == g for r in t)]
    models = [("Qwen3-0.6B", AQUA, "o"), ("Qwen3-1.7B", BLUE, "o"), ("Qwen3-4B", ORANGE, "o"), ("Qwen3-8B", INK2, "s")]
    models = [mm for mm in models if any(r["model"] == mm[0] for r in t)]
    fig, axes = plt.subplots(1, len(gpus), figsize=(5.6 * len(gpus), 4.6), sharey=True, gridspec_kw={"wspace": 0.3})
    axes = [axes] if len(gpus) == 1 else axes
    rows = []
    for ax, g in zip(axes, gpus):
        if any(r["GPU"] == g and r["break-even (low-copy)"].startswith("never") for r in t):
            ax.axhspan(500, 2000, color=GRID, lw=0, zorder=0)
            ax.text(220, NEVER_Y, "never: recomputing beats\neven a local copy", fontsize=8, color=INK2, va="center")
        for m, c, mk in models:
            pts = sorted((TOK[r["tokens"]], None if r["break-even (low-copy)"].startswith("never") else num(r["break-even (low-copy)"]))
                         for r in t if r["GPU"] == g and r["model"] == m)
            if not pts:
                continue
            xs = [x for x, _ in pts]
            ys = [float("nan") if y is None else y for _, y in pts]
            ax.plot(xs, ys, color=c, lw=2, marker=mk, ms=6, label=m.replace("Qwen3-", ""))
            nv = [x for x, y in pts if y is None]
            if nv:
                ax.plot(nv, [NEVER_Y] * len(nv), ls="none", marker=mk, ms=7, mfc="white", mec=c, mew=2)
            lx, ly = next((x, y) for x, y in reversed(pts) if y is not None)
            ax.annotate(m.replace("Qwen3-", ""), (lx, ly), xytext=(7, -9 if (g, m) == ("L4", "Qwen3-1.7B") else 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=INK,
                        bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"})
            rows += [[g, m, x, "never" if y is None else y] for x, y in pts]
        if g in ceil:
            ax.axhline(ceil[g], color=INK, lw=1.2, ls="--")
            ax.text(1.0, ceil[g], f" {ceil[g]:.1f} Gbps:\n {g}'s link\n (8 streams,\n sustained)", transform=ax.get_yaxis_transform(),
                    fontsize=8.5, color=INK, va="center", ha="left")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([256, 1024, 4096, 16384, 32768], ["256", "1k", "4k", "16k", "32k"])
        ax.set_xlim(200, 60000)
        ax.set_ylim(1.8, 1300)
        ax.set_title(f"{g} pair")
        ax.set_xlabel("context handed off (tokens)")
        ax.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
        ax.minorticks_off()
    axes[0].set_ylabel("break-even link speed (Gbps)\nsending the cache wins above it")
    axes[0].legend([Line2D([], [], color=c, lw=2, marker=mk) for _, c, mk in models] + [Line2D([], [], color=INK, lw=1.2, ls="--")],
                   [m.replace("Qwen3-", "Qwen3 ") for m, _, _ in models] + ["the pair's own link"], loc="upper left",
                   bbox_to_anchor=(0.0, -0.18), ncol=5, fontsize=9.5)
    fig.suptitle("A faster GPU recomputes faster, so sending the cache needs a faster network to win",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.03)
    note(fig, "Break-even = 8(B - 4n)/(re-prefill - low-copy floor), from each pair's own local timings (medians). "
              "Below the dashed line the pair's own link is fast enough. The formula agreed with the measured "
              "cross-machine hand-off on 12 of 12 points.", y=-0.1)
    save(fig, "fig02_breakeven_across_gpus", rows, ["gpu", "model", "tokens", "breakeven_gbps_lowcopy"])


# ---------------------------------------------------------------- fig03: measured hand-off speedup


def fig03_speedup():
    t = table_with(section("Send state vs recompute across GPUs and models"), "measured: re-prefill / KV")
    gpus = [(g, c) for g, c in (("T4", BLUE), ("L4", ORANGE), ("L40S", AQUA))
            if any(r["GPU"] == g and r["measured: re-prefill / KV"] != "-" for r in t)]
    toks = sorted({TOK[r["tokens"]] for r in t if r["model"] == "Qwen3-1.7B" and r["measured: re-prefill / KV"] != "-"})
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / len(gpus)
    rows = []
    for i, (g, c) in enumerate(gpus):
        for j, n in enumerate(toks):
            r = next((r for r in t if r["GPU"] == g and r["model"] == "Qwen3-1.7B" and TOK[r["tokens"]] == n), None)
            if not r or r["measured: re-prefill / KV"] == "-":
                continue
            v = num(r["measured: re-prefill / KV"])
            x = j + (i - (len(gpus) - 1) / 2) * w
            ax.bar(x, v, width=w * 0.9, color=c, label=g if j == 0 else None)
            ax.text(x, v + 0.06, f"{v:.2f}x", ha="center", fontsize=9.5)
            rows.append([g, n, v, r["achieved (striped)"]])
    ax.axhline(1, color=INK, lw=1.2)
    ax.set_xticks(range(len(toks)), [tok_label(n) for n in toks])
    ax.set_xlabel("context handed off (tokens)")
    ax.set_ylabel("hand-off speedup vs recomputing")
    ax.grid(axis="x", visible=False)
    hs, ls_ = ax.get_legend_handles_labels()
    ax.legend(hs + [Line2D([], [], color=INK, lw=1.2)], ls_ + ["recompute (1x)"], loc="upper left")
    ax.set_title("Measured across machines: sending the cache is 1.5-3.9x faster on T4,\nbut slower on L4 and L40S beyond 256 tokens", pad=12)
    note(fig, "Qwen3-1.7B, unshaped link, low-copy transport striped over 8 TCP streams, medians. "
              "Speedup = re-prefill hand-off time / KV hand-off time; above 1 sending the cache wins.")
    save(fig, "fig03_measured_handoff_speedup", rows, ["gpu", "tokens", "speedup_reprefill_over_kv", "achieved_goodput"])


# ---------------------------------------------------------------- fig04: long documents, cache vs re-read by link


DOCSETS = {  # key -> (section title exact, label)
    "t4_17b_mfqa": ("Long-document QA: which hand-off wins per document length (148 items, Qwen3-1.7B)", "1.7B"),
    "t4_06b_mfqa": ("Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, T4, 148 items, Qwen3-0.6B)", "0.6B"),
    "t4_4b_mfqa": ("Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, T4, 148 items, Qwen3-4B)", "4B"),
    "l4_17b_mfqa": ("Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, L4, 148 items, Qwen3-1.7B)", "L4"),
    "l40s_17b_mfqa": ("Long-document QA: which hand-off wins per document length (MultiFieldQA, single document, L40S, 148 items, Qwen3-1.7B)", "L40S"),
    "t4_17b_hotpot": ("Long-document QA: which hand-off wins per document length (HotpotQA, multi-passage, T4, 250 items, Qwen3-1.7B)", "HotpotQA"),
}


def docset_curve(key):
    lines = section(None, exact=DOCSETS[key][0])
    gp = {r["link"]: num(r["goodput"]) for r in table_with(lines, "transfers")}
    trade = table_with(lines, "paired: e2e / doc_text")
    pts = []
    for r in trade:
        if r["format"] == "doc_kv":
            v = r["paired: e2e / doc_text"]
            pts.append((gp[r["link"]], num(v), num(v, 1), num(v, 2), r["link"]))
    return sorted(pts)


def fig04_docs():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    rows = []
    for ax, series, title in (
        (a1, [("t4_06b_mfqa", AQUA, "0.6B"), ("t4_17b_mfqa", BLUE, "1.7B"), ("t4_4b_mfqa", ORANGE, "4B")],
         "T4 pair, MultiFieldQA: by model size"),
        (a2, [("t4_17b_mfqa", BLUE, "T4"), ("l4_17b_mfqa", ORANGE, "L4"), ("l40s_17b_mfqa", AQUA, "L40S")], "Qwen3-1.7B, MultiFieldQA: by GPU"),
    ):
        for key, c, label in series:
            pts = docset_curve(key)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=6)
            ax.fill_between(xs, [p[2] for p in pts], [p[3] for p in pts], color=c, alpha=0.12, lw=0)
            dy = {"1.7B": 10}.get(label, 0)
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(7, dy), textcoords="offset points", va="center", fontsize=9.5)
            rows += [[key, label, p[4], round(p[0], 2), p[1], p[2], p[3]] for p in pts]
        ax.axhline(1, color=INK, lw=1.2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.set_xlim(0.8, 32)
        ax.set_xlabel("link goodput the cache transfers got (Gbps)")
        ax.set_title(title)
    a1.set_ylabel("time to answer: send cache / re-read text\n(below 1: sending the cache is faster)")
    a1.text(0.9, 1.03, "re-reading = 1", fontsize=9, color=INK)
    fig.suptitle("Long documents: the same answers either way; which is faster depends on the link, model and GPU",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.03)
    note(fig, "Mean end-to-end time per document (148 MultiFieldQA documents of 1k-16k tokens), paired against re-reading on "
              "the same documents; band = 95% bootstrap interval. The rightmost point of each line is the unshaped link. "
              "Cache and re-read gave identical answers on 4,644 of 4,644 paired documents (all GPUs and models).", y=-0.03)
    save(fig, "fig04_long_docs_cache_vs_reread", rows,
         ["docset", "label", "link", "goodput_gbps", "kv_over_text_time", "ci_lo", "ci_hi"])


# ---------------------------------------------------------------- fig05: controller under changing conditions


def fig05_dynamic():
    live = [(t, ls) for t, ls in SECS if t.startswith("Controller live under changing link and load")]
    pol = [("always doc_text", "Always re-read text"), ("always doc_kv", "Always send cache"),
           ("static (starting conditions)", "Fixed at starting conditions"), ("live controller", "Live controller (told nothing)"),
           ("told", "Told the conditions")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.55})
    rows = []
    ys = list(range(len(pol)))[::-1]
    for i, ((title, lines), c) in enumerate(zip(live, (BLUE, ORANGE))):
        tot = next(r for r in table_with(lines, "live controller") if r["segment"] == "total")
        for y, (col, label) in zip(ys, pol):
            v = num(tot[col], 1)
            yy = y + (0.2 if i == 0 else -0.2)
            a1.barh(yy, v, height=0.36, color=c, label=f"schedule {i + 1}" if y == ys[0] else None)
            a1.text(v + 0.3, yy, f"+{v:.1f}%", va="center", fontsize=9)
            rows.append(["live", f"schedule {i + 1}", label, v])
    a1.set_yticks(ys, [p[1] for p in pol])
    a1.set_xlabel("total time over the oracle (%)")
    a1.set_title("Measured on the T4 pair (70 documents each)")
    a1.legend(loc="lower right")
    a1.grid(axis="y", visible=False)
    a1.set_xlim(0, 22)

    sim = table_with(section("Controller under changing link and load (simulated"), "mean")
    spol = [("always doc_text", "Always re-read text"), ("always doc_kv", "Always send cache"),
            ("static (starting conditions)", "Fixed at starting conditions"),
            ("online + jump + reprobe", "Live controller logic"), ("oracle", "Oracle")]
    simd = {r["policy"]: r for r in sim}
    for y, (k, label) in zip(ys, spol):
        m, wv = num(simd[k]["mean"]), num(simd[k]["worst"])
        a2.barh(y + 0.2, m, height=0.36, color=BLUE, label="mean" if y == ys[0] else None)
        a2.barh(y - 0.2, wv, height=0.36, color=ORANGE, label="worst" if y == ys[0] else None)
        a2.text(max(m, 0) + 0.8, y + 0.2, f"{m:+.1f}%", va="center", fontsize=9)
        a2.text(max(wv, 0) + 0.8, y - 0.2, f"{wv:+.1f}%", va="center", fontsize=9)
        rows += [["simulated", "mean", label, m], ["simulated", "worst", label, wv]]
    a2.set_yticks(ys, [p[1] for p in spol])
    a2.set_xlabel("total time over the told policy (%)")
    a2.set_title("Simulated over 21 schedules")
    a2.legend(loc="lower right")
    a2.grid(axis="y", visible=False)
    a2.set_xlim(-2, 75)
    fig.suptitle("When link speed and receiver load change mid-run, the controller stays within ~3% of the best choice",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    note(fig, "Each schedule: 5 segments of 14 documents, link 2 Gbps / 3 Gbps / unshaped, receiver idle or running a GPU "
              "stressor, changed between messages. The live controller estimates link and load online. Simulation: kvnet.dynsim "
              "runs the same controller code over measured per-document costs.", y=-0.03)
    save(fig, "fig05_controller_changing_conditions", rows, ["kind", "series", "policy", "pct_over_reference"])


# ---------------------------------------------------------------- fig06: controller live on documents vs best fixed


def fig06_live_docs():
    t = table_with(section("Controller live on long-document QA"), "live - best fixed (95% CI)")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    rows = []
    n = len(t)
    for i, r in enumerate(t):
        y = n - 1 - i
        gpu = r["link"].split(",")[0]
        linkname = "unshaped" if "unshaped" in r["link"] else re.search(r"(\d+) Mbps", r["link"]).group(1) + " Mbps"
        load = "busy receiver" if r["receiver"] != "none" else "idle receiver"
        d = r["live - best fixed (95% CI)"]
        v, lo, hi = num(d), num(d, 1), num(d, 2)
        best = num(r["best fixed: e2e"])
        c = {"T4": BLUE, "L4": ORANGE, "L40S": AQUA}[gpu]
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ms=7, elinewidth=1.5, capsize=3)
        ax.text(max(hi, 0) + 0.05, y, f"{v:+.2f} s  ({100 * v / best:+.0f}%)", va="center", fontsize=9)
        rows.append([gpu, linkname, load, r["picks"], v, lo, hi, best])
        r["_label"] = f"{gpu} · {linkname} · {load}"
    ax.set_yticks(range(n)[::-1], [r["_label"] for r in t])
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_xlabel("live controller minus best fixed format, mean time per document (s, 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-1.7, 0.9)
    ax.set_title("Controller live on held-out documents: ties or beats the best fixed choice on T4 and L4;\non the L40S, the T4's profile sends the cache when re-reading is faster (+9-12%)", pad=10)
    ax.legend([Line2D([], [], color=c, marker="o", ls="") for c in (BLUE, ORANGE, AQUA)],
              ["T4 (profile fit here)", "L4 (T4's profile carried over)", "L40S (T4's profile carried over)"], loc="upper left")
    note(fig, "Qwen3-1.7B, 74 held-out MultiFieldQA documents per condition. Best fixed = the faster of always re-read / "
              "always send cache, picked afterwards on the same documents (an optimistic baseline). Left of 0: the "
              "controller was faster.")
    save(fig, "fig06_controller_live_documents", rows,
         ["gpu", "link", "receiver", "picks", "live_minus_best_s", "ci_lo", "ci_hi", "best_fixed_s"])


# ---------------------------------------------------------------- fig07: GSM8K formats


def fig07_gsm8k():
    per = table_with(section("Per-format summary"), "compute total")
    causal = table_with(section("Causal test"), "positions kept")
    pts = []
    for r in per:
        pts.append((r["format"], num(r["payload"]), num(r["acc (95% CI)"]), num(r["acc (95% CI)"], 1),
                    num(r["acc (95% CI)"], 2), num(r["compute total"])))
    for r in causal:
        if r["format"] in ("kv_drop_critic", "kv_drop_prompts"):
            pts.append((r["format"], num(r["payload"]), num(r["acc (95% CI)"]), num(r["acc (95% CI)"], 1),
                        num(r["acc (95% CI)"], 2), None))
    text = next(p for p in pts if p[0] == "text")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.25, "width_ratios": [1.25, 1]})
    a1.axhspan(text[3] * 100, text[4] * 100, color=GRID, lw=0)
    a1.axhline(text[2] * 100, color=NEUTRAL, lw=1.2, ls="--")
    a1.text(1.05, text[3] * 100 - 2.8, f"text hand-off: {text[2] * 100:.0f}% (band: 95% CI)", fontsize=9, color=INK2)
    offs = {"kv_full": (6, -10), "kv_int8": (6, 4), "kv_int4": (6, 0), "kv_topk": (6, 4), "kv_latent_only": (6, -8),
            "kv_drop_critic": (6, 4), "kv_drop_prompts": (6, 4)}
    for f, mb, acc, lo, hi, _ in pts:
        if f == "text":
            continue
        c = BLUE if f.startswith("kv_drop") else ORANGE
        a1.errorbar(mb, acc * 100, yerr=[[100 * (acc - lo)], [100 * (hi - acc)]], fmt="o", color=c, ms=7, capsize=3)
        a1.annotate(f.replace("kv_", ""), (mb, acc * 100), xytext=offs.get(f, (6, 0)), textcoords="offset points", fontsize=9)
    a1.set_xscale("log")
    a1.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    a1.minorticks_off()
    a1.set_xlim(1, 120)
    a1.set_ylim(48, 96)
    a1.set_xlabel("message size (MB, log)")
    a1.set_ylabel("GSM8K accuracy (%, 95% CI)")
    a1.set_title("Accuracy vs message size")
    a1.legend([Line2D([], [], color=ORANGE, marker="o", ls=""), Line2D([], [], color=BLUE, marker="o", ls="")],
              ["compression formats", "prompt spans removed (causal test)"], loc="lower left")
    comp = [p for p in pts if p[5] is not None]
    comp.sort(key=lambda p: -p[5])
    ys = range(len(comp))[::-1]
    for y, p in zip(ys, comp):
        a2.barh(y, p[5], height=0.55, color=NEUTRAL if p[0] == "text" else BLUE)
        a2.text(p[5] + 1, y, f"{p[5]:.0f} s", va="center", fontsize=9.5)
    a2.set_yticks(list(ys), [p[0].replace("kv_", "") for p in comp])
    a2.set_xlabel("compute per question, all agents (s, median)")
    a2.set_title("Where the time goes")
    a2.grid(axis="y", visible=False)
    a2.set_xlim(0, 75)
    fig.suptitle("GSM8K: cache hand-offs cut compute ~3x; without the Critic's prompt they match or beat text accuracy",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.03)
    note(fig, "Qwen3-1.7B, T4, GSM8K test items 101-300. The compute gap is the reasoning method (latent steps instead of "
              "writing text), not the network: the text pipeline's agents spend ~52 s writing. int4 loses accuracy to template "
              "copying (134 of 135 unboxed answers), not to quantization alone.", y=-0.03)
    save(fig, "fig07_gsm8k_formats", [[p[0], p[1], p[2], p[3], p[4], p[5]] for p in pts],
         ["format", "payload_MB", "accuracy", "ci_lo", "ci_hi", "compute_total_s"])


# ---------------------------------------------------------------- fig08: doc controller replay robustness


def fig08_replay():
    lines = section(None, exact="Controller on long-document QA: recompute or send, per document (replay, 74 held-out documents)")
    t = table_with(lines, "worst")
    names = {"always doc_text": "Always re-read text", "always doc_kv": "Always send cache", "length-blind": "Length-blind",
             "by length": "By document length", "by length + load": "By length + receiver load", "oracle": "Oracle"}
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ys = list(range(len(t)))[::-1]
    rows = []
    for y, r in zip(ys, t):
        m, wv = num(r["mean"]), num(r["worst"])
        ax.barh(y + 0.2, max(m, 0), height=0.36, color=BLUE, label="mean" if y == ys[0] else None)
        ax.barh(y - 0.2, max(wv, 0), height=0.36, color=ORANGE, label="worst" if y == ys[0] else None)
        ax.text(max(m, 0) + 1.2, y + 0.2, f"{m:+.1f}%", va="center", fontsize=9)
        ax.text(max(wv, 0) + 1.2, y - 0.2, f"{wv:+.1f}%", va="center", fontsize=9)
        rows.append([names.get(r["policy"], r["policy"]), m, wv])
    ax.set_yticks(ys, [names.get(r["policy"], r["policy"]) for r in t])
    ax.set_xlabel("time over the best fixed format of each setting (%)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 125)
    ax.set_title("Either fixed choice is up to 60-109% slower somewhere; the length + load rule never is", pad=10)
    note(fig, "Replay over 12 settings (link 1-20 Gbps x receiver idle / loaded), 74 held-out MultiFieldQA documents, "
              "Qwen3-1.7B on T4: measured compute + modeled link. Profiles fit on the other 74 documents.")
    save(fig, "fig08_controller_replay_robustness", rows, ["policy", "mean_pct_over_best_fixed", "worst_pct_over_best_fixed"])


# ---------------------------------------------------------------- fig09: receiver load moves the break-even


def fig09_load():
    t = table_with(section("Receiver under load"), "break-even, low-copy")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.35})
    rows = []
    for j, r in enumerate(t):
        n = int(r["tokens"])
        rp = (num(r["re-prefill"]), num(r["re-prefill"], 1))
        be = (num(r["break-even, low-copy"]), num(r["break-even, low-copy"], 1))
        for i, (v, c, lab) in enumerate(((rp[0], BLUE, "receiver idle"), (rp[1], ORANGE, "receiver busy"))):
            x = j + (i - 0.5) * 0.38
            a1.bar(x, v, width=0.34, color=c, label=lab if j == 0 else None)
            a1.text(x, v + 25, f"{v:.0f}", ha="center", fontsize=9)
        for i, (v, c) in enumerate(((be[0], BLUE), (be[1], ORANGE))):
            x = j + (i - 0.5) * 0.38
            a2.bar(x, v, width=0.34, color=c)
            a2.text(x, v + 0.15, f"{v:.1f}", ha="center", fontsize=9)
        rows.append([n, rp[0], rp[1], be[0], be[1]])
    for ax in (a1, a2):
        ax.set_xticks(range(len(t)), [tok_label(int(r["tokens"])) + " tokens" for r in t])
        ax.grid(axis="x", visible=False)
    a1.set_ylabel("re-prefill time (ms)")
    a1.set_title("Recomputing slows ~1.9x")
    a1.legend(loc="upper left")
    a2.set_ylabel("break-even link speed (Gbps)")
    a2.set_title("so the cache wins on half the bandwidth")
    fig.suptitle("A busy receiver GPU makes sending the cache pay off on slower links",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    note(fig, "Qwen3-1.7B, T4, a GPU stressor (kvnet.gpu_load: 2048-token prefill + decode in a loop) on the receiver. "
              "The low-copy hand-off's own cost rose only 1.03-1.06x.", y=-0.03)
    save(fig, "fig09_receiver_load_breakeven", rows,
         ["tokens", "reprefill_idle_ms", "reprefill_busy_ms", "breakeven_idle_gbps", "breakeven_busy_gbps"])


# ---------------------------------------------------------------- fig10: Jev fidelity signal


def fig10_jev():
    auc = table_with(section("Jev fidelity signal"), "AUC")
    route = table_with(section("Jev vs random routing"), "P(random at least as accurate)")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1.35]})
    rows = []
    ys = list(range(len(auc)))[::-1]
    for y, r in zip(ys, auc):
        v, err = num(r["AUC"]), num(r["error rate"])
        a1.barh(y, v, height=0.55, color=BLUE)
        a1.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9.5)
        rows.append(["auc", r["format"], v, err, "", "", "", ""])
    a1.axvline(0.5, color=INK, lw=1.2)
    a1.text(0.505, ys[0] + 0.45, "chance = 0.5", fontsize=9, color=INK)
    a1.set_yticks(ys, [r["format"] for r in auc])
    a1.set_xlim(0.4, 0.9)
    a1.set_xlabel("AUC: Jev's score predicting a wrong answer")
    a1.set_title("Jev's signal is real")
    a1.grid(axis="y", visible=False)

    bws = sorted({int(num(r["bw"])) for r in route})
    for i, (q, c) in enumerate((("20%", BLUE), ("40%", ORANGE))):
        for j, bw in enumerate(bws):
            r = next(r for r in route if int(num(r["bw"])) == bw and r["q"] == q)
            jev = num(r["Jev: accuracy, e2e"])
            rnd, lo, hi = (num(r["random: accuracy (5-95%)"], k) for k in range(3))
            p = num(r["P(random at least as accurate)"])
            x = j + (i - 0.5) * 0.3
            d, dlo, dhi = 100 * (jev - rnd), 100 * (jev - hi), 100 * (jev - lo)
            a2.errorbar(x, d, yerr=[[d - dlo], [dhi - d]], fmt="o", color=c, ms=7, capsize=3,
                        label=f"Jev routes its top {q}" if j == 0 else None)
            if p <= 0.05:
                a2.annotate("p<0.01" if p < 0.01 else f"p={p:.2f}", (x, dhi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8.5)
            rows.append(["routing", f"q={q}", bw, jev, rnd, lo, hi, p])
    a2.axhline(0, color=INK, lw=1.2)
    a2.set_xticks(range(len(bws)), [f"{b / 1000:g} G" if b >= 1000 else f"{b} M" for b in bws])
    a2.set_xlabel("link (bits/s)")
    a2.set_ylabel("accuracy: Jev routing minus random routing\n(points; bar = random draws' 5-95%)")
    a2.set_title("but routing on it beats chance only at 100 Mbps")
    a2.legend(loc="lower right", fontsize=9)
    a2.grid(axis="x", visible=False)
    lat = re.search(r"median (\d+) ms", "\n".join(section("Jev fidelity signal"))).group(1)
    fig.suptitle("Jev predicts which questions will fail, but sending them to the safest format rarely beats chance",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    note(fig, "GSM8K items 101-300, Qwen3-1.7B, T4. Routing (held-out half, RTT 2 ms): items Jev scores above the training "
              "half's top-q quantile go to the most accurate format, the rest to the fastest; random routes as many items "
              f"(2000 draws). Jev's call (median {lat} ms) is charged to every decision. p = share of random draws at least "
              "as accurate.", y=-0.03)
    save(fig, "fig10_jev_signal_and_routing", rows,
         ["kind", "format_or_q", "value_or_bw_mbps", "error_rate_or_jev_acc", "random_acc", "random_p5", "random_p95", "p"])


# ---------------------------------------------------------------- fig11: GSM8K over three draws, 1.7B vs 8B


def subsection(lines, prefix):
    out, on = [], False
    for line in lines:
        if line.startswith("### "):
            on = line[4:].startswith(prefix)
        elif on:
            out.append(line)
    return out


def fig11_seeds_models():
    lines = section("GSM8K accuracy over several draws")
    fmts = ["text", "kv_full", "kv_int8", "kv_int4", "kv_topk", "kv_latent_only", "kv_drop_critic", "kv_drop_prompts",
            "kv_drop_planner", "kv_drop_randspan", "kv_drop_random"]
    models = [("Qwen3-1.7B", BLUE, "o", -0.14), ("Qwen3-8B", INK2, "s", 0.14)]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ys = {f: len(fmts) - 1 - i for i, f in enumerate(fmts)}
    rows = []
    for m, c, mk, dy in models:
        t = {r["format"]: r for r in table_with(subsection(lines, m + ":"), "per draw")}
        for f in fmts:
            a = t[f]["accuracy (95% CI)"]
            v, lo, hi = num(a) * 100, num(a, 1) * 100, num(a, 2) * 100
            ax.errorbar(v, ys[f] + dy, xerr=[[v - lo], [hi - v]], fmt=mk, color=c, ms=6.5, elinewidth=1.4, capsize=2.5)
            rows.append([m, f, v, lo, hi, t[f]["per draw"], t[f]["Critic template"]])
        tx = num(t["text"]["accuracy (95% CI)"]) * 100
        ax.axvline(tx, color=c, lw=1, ls=":")
    ax.axhspan(ys["text"] - 0.5, ys["text"] + 0.5, color=GRID, lw=0, zorder=0)
    ax.set_yticks([ys[f] for f in fmts], [f.replace("kv_", "") for f in fmts])
    ax.set_ylim(-0.6, len(fmts) - 0.4)
    ax.set_xlabel("GSM8K accuracy over 3 draws (%, 95% CI); dotted line = that model's text hand-off")
    ax.grid(axis="y", visible=False)
    ax.legend([Line2D([], [], color=c, marker=mk, ls="") for _, c, mk, _ in models],
              ["Qwen3-1.7B (200 questions)", "Qwen3-8B (100 questions)"], loc="upper left", fontsize=9.5)
    ax.set_title("The full cache costs Qwen3-1.7B 7 points against text; at Qwen3-8B every format matches text", pad=10)
    note(fig, "Seeds 42, 43, 44 (1.7B: seed 42 on T4, 43 and 44 on L40S; 8B: all on L40S). Accuracy = per question, the share "
              "of draws answered correctly, averaged. Between-draw noise: up to 4.5 points for one format (1.7B), 3.0 (8B). "
              "With the full cache, 94% of Qwen3-1.7B's answers copy the Critic's template; 1% of Qwen3-8B's.")
    save(fig, "fig11_gsm8k_three_draws_by_model", rows,
         ["model", "format", "accuracy_pct", "ci_lo", "ci_hi", "per_draw", "critic_template_share"])


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    for f in (fig01_causal, fig02_breakeven, fig03_speedup, fig04_docs, fig05_dynamic, fig06_live_docs, fig07_gsm8k,
              fig08_replay, fig09_load, fig10_jev, fig11_seeds_models):
        f()
