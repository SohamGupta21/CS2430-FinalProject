"""Figures for the ext run (fig12 onward): the controller over every Figure 1a method, both tasks, three GPU pairs.

Run from the repo root:  uv run python final_results/ext/make_figures.py
Input:  results/ext/ (scripts/analyze_ext.sh): sim/rows.csv (the simulation grid over the final run's setups),
        sim_ext/rows.csv (the ext run's document setups, every method), live/*.csv (the live runs, kvnet.analyze.ext)
Output: final_results/ext/ext_run_all_pairs/{figures/figNN_*.png,data/figNN_*.csv} (the numbers behind each figure)

The style is final_results/make_figures.py's (palette, fonts, title = the takeaway, computed from the data). A figure
whose input is not there yet is skipped, and the script says which.
"""

import argparse
import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent

# final_results/make_figures.py's palette (validated: dataviz validate_palette.js, light mode; slots 2-3 sit under 3:1
# contrast, so every chart carries direct labels and a CSV)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL, PALE = "#9c9c9c", "#d9d9d9"
PAIR_COLOR = {"T4": BLUE, "L4": ORANGE, "L40S": AQUA}  # one color per GPU pair, in every figure
# diverging: faster than the baseline (below 0) blue, slower orange, a neutral midpoint; tints, so cell text stays legible
DIVERGE = LinearSegmentedColormap.from_list("ext", ["#7fb3ee", "#f4f4f4", "#f9ae86"])

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
})  # fmt: skip

PRIMARY = 0.05  # the live runs' budget (scripts/session.sh EXT_TOL) and the simulator's compact tables'
BUDGETS = (0.0, 0.02, 0.05, 0.1)
ABLATIONS = ["full", "no online link", "no jump reset", "no re-probing", "no load estimate", "no sender estimate",
             "length-blind", "static", "oracle"]  # fmt: skip
FIG = DATA = SRC = None  # set in main


# ---------------------------------------------------------------- inputs and helpers


def read(*parts):
    p = SRC.joinpath(*parts)
    return list(csv.DictReader(open(p))) if p.exists() else None


def f(x):
    return None if x in (None, "", "None", "nan") else float(x)


def link_label(bw):
    bw = float(bw)
    return "unshaped" if bw == 0 else f"{bw / 1000:g} Gbps" if bw >= 1000 else f"{bw:g} Mbps"


def load_label(load):
    return "idle" if load in ("none", "", None) else "busy"


def save(fig, name, rows, header, output=None):
    png = (output or FIG) / f"{name}.png"
    csv_path = (output or DATA) / f"{name}.csv"
    fig.savefig(png)
    plt.close(fig)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {png} and {csv_path}")


def note(fig, text, below_in=0.75):
    """The figure's footnote, below_in inches under its lowest axes (room for tick labels and the x label)."""
    y = min(ax.get_position().y0 for ax in fig.axes if ax.get_visible()) - below_in / fig.get_figheight()
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)


def header(fig, title, handles=None, pad_in=0.42):
    """The takeaway title and the legend above the top axes and their titles (pad_in: what sits above the axes)."""
    h = fig.get_figheight()
    y = max(ax.get_position().y1 for ax in fig.axes) + pad_in / h
    if handles:
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, y), ncol=len(handles), fontsize=9,
                   handletextpad=0.4, columnspacing=1.4, borderaxespad=0)  # fmt: skip
        y += 0.34 / h
    fig.suptitle(title, x=0.01, y=y + 0.06 / h, ha="left", va="bottom", fontsize=13, fontweight="bold")


def spread(ys, gap):
    """End-label positions: ys moved apart to at least gap, in their order (label collisions)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def sp(v, digits=1):
    """A signed percentage without a '-0.0%'."""
    s = f"{v:+.{digits}%}"
    return s.replace("-", "+") if float(s.rstrip("%")) == 0 else s


def skip(name, why):
    print(f"skipped {name}: {why}")


def sim_rows():
    """The simulator's rows: the ext document setups (every method) and the final run's setups they do not replace."""
    base, ext = read("sim", "rows.csv") or [], read("sim_ext", "rows.csv") or []
    have = {r["setup"].removesuffix(", every method") for r in ext}
    return ext + [r for r in base if r["setup"] not in have]


def setups_of(rows):
    """Setup names in a fixed order: documents (T4 first, then L4, L40S), then GSM8K."""
    names = list(dict.fromkeys(r["setup"] for r in rows))
    gpu = {"T4": 0, "L4": 1, "L40S": 2}
    return sorted(names, key=lambda n: ("GSM8K" in n, gpu.get(n.split()[0], 3), "8B" in n, "HotpotQA" in n, n))


def agg(rows, key, **match):
    """Mean of rows[key] over the rows matching every key (budget compared as a number), as simgrid's summary."""
    xs = [f(r[key]) for r in rows if all((f(r[k]) == v) if k == "budget" else (r[k] == v) for k, v in match.items())]
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def short_setup(name):
    return name.replace("MultiFieldQA", "MFQA")


def heat(ax, grid, rows, cols, clip):
    """A diverging table: grid[i][j] (None: blank), colors clipped at +-clip, the value printed in each cell."""
    norm = TwoSlopeNorm(vmin=-clip, vcenter=0, vmax=clip)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v is None:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="white", linewidth=2))
                ax.text(j + 0.5, i + 0.5, "-", ha="center", va="center", fontsize=8.5, color=NEUTRAL)
                continue
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=DIVERGE(norm(max(-clip, min(clip, v)))), edgecolor="white", linewidth=2))
            ax.text(j + 0.5, i + 0.5, sp(v), ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))], cols)
    ax.set_yticks([i + 0.5 for i in range(len(rows))], rows)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- fig12: live, the controller against the best method


def fig12_live():
    name = "fig12_live_controller_vs_best_method"
    live = read("live", "live.csv")
    if not live:
        return skip(name, "no live/live.csv")
    # the controller as deployed: the T4's and the 8B's own profile, the L4's and L40S's the T4's self-calibrated
    sel = [r for r in live if f(r.get("vs_best_fixed")) is not None
           and (r["variant"] == "own" or (r["pair"] != "T4" and r["variant"] == "T4's, calibrated"))]  # fmt: skip
    if not sel:
        return skip(name, "no live condition with a baseline")
    tasks = [t for t in ("documents", "GSM8K") if any(r["task"] == t for r in sel)]
    by = {t: sorted([r for r in sel if r["task"] == t],
                    key=lambda r: (["T4", "L4", "L40S"].index(r["pair"]) if r["pair"] in PAIR_COLOR else 9, "8B" in r["model"],
                                   r["dataset"], float(r["bw_mbps"]) or 1e9, r["load"]))  # fmt: skip
          for t in tasks}
    fig, axes = plt.subplots(len(tasks), 1, figsize=(10.5, 1.4 + 0.32 * len(sel) + 0.6 * len(tasks)), squeeze=False,
                             gridspec_kw={"height_ratios": [len(by[t]) + 1.5 for t in tasks], "hspace": 0.35})  # fmt: skip
    out = []
    for ax, t in zip(axes[:, 0], tasks):
        rs = by[t]
        ys = list(range(len(rs)))[::-1]
        labels = []
        for y, r in zip(ys, rs):
            best = f(r["best_e2e"])
            x, lo, hi = 100 * f(r["vs_best_fixed"]), 100 * f(r["gap_lo"]) / best, 100 * f(r["gap_hi"]) / best
            c = PAIR_COLOR.get(r["pair"], NEUTRAL)
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", alpha=0.55)
            ax.plot(x, y, "o" if r["variant"] == "own" else "D", ms=8, color=c, mec="white", mew=1.5, zorder=3)
            what = r["model"].removeprefix("Qwen3-") + ("" if r["dataset"] in ("MultiFieldQA", "GSM8K") else " " + r["dataset"])
            labels.append(f"{r['pair']} {what}  ·  {link_label(r['bw_mbps'])}, {load_label(r['load'])}")
            out.append([t, r["pair"], r["model"], r["dataset"], r["variant"], r["bw_mbps"], r["load"], r["n_paired"], r["picks"],
                        r["ctl_e2e"], r["best_fixed"], r["best_e2e"], r["vs_best_fixed"], r["gap_lo"], r["gap_hi"],
                        r["ctl_quality"], r["best_quality"], r.get("ctl_seconds", "")])  # fmt: skip
        ax.set_yticks(ys, labels, fontsize=9)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_ylim(-0.8, len(rs) - 0.2)
        vals = [v for r in rs for v in (100 * f(r["gap_lo"]) / f(r["best_e2e"]), 100 * f(r["gap_hi"]) / f(r["best_e2e"]))]
        pad = 0.08 * (max(vals + [5]) - min(vals + [-5]))
        ax.set_xlim(min(vals + [-5]) - pad, max(vals + [5]) + pad)
        # the baseline per row, outside the plot on the right
        for y, r in zip(ys, rs):
            ax.text(1.01, y, f"{r['best_fixed']} ({f(r['best_e2e']):.2f} s)", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.5, color=INK2)  # fmt: skip
        ax.text(1.01, len(rs) - 0.35, "best single method", transform=ax.get_yaxis_transform(), fontsize=8.5,
                color=INK2, fontweight="bold")  # fmt: skip
        ax.set_title("Documents" if t == "documents" else "GSM8K (idle: the picks replayed, as the baseline)", fontsize=11)
        ax.set_xlabel("controller's time vs the best single method in its budget (%; below 0 = faster)")
    n, k = len(sel), sum(f(r["vs_best_fixed"]) <= 0.05 for r in sel)
    hs = [Line2D([], [], marker="o", ls="", color=PAIR_COLOR[p], mec="white", ms=8, label=p) for p in PAIR_COLOR if any(r["pair"] == p for r in sel)]
    hs += [Line2D([], [], marker="o", ls="", color=NEUTRAL, ms=7, label="own profile"),
           Line2D([], [], marker="D", ls="", color=NEUTRAL, ms=7, label="the T4's, self-calibrated")]  # fmt: skip
    header(fig, f"Live, the controller came within 5% of the best single method (chosen afterwards) in {k} of {n} conditions", hs)
    note(fig, "Budget: 5 points of F1 (documents) or accuracy (GSM8K) below the best method's held-out quality. Bars: 95% "
         "bootstrap interval of the per-message difference. The baseline is the fastest method within the budget on the "
         "same items at the same link and receiver load, chosen afterwards. Source: results/ext/live/live.csv.")
    save(fig, name, out, ["task", "pair", "model", "dataset", "profile", "bw_mbps", "load", "n_paired", "picks", "controller_s",
                          "best_fixed", "best_fixed_s", "vs_best_fixed", "gap_lo_s", "gap_hi_s", "controller_quality",
                          "best_quality", "controller_seconds"])  # fmt: skip


# ---------------------------------------------------------------- fig13: simulated, every setup and budget


def fig13_sim_budgets():
    name = "fig13_sim_budgets_every_setup"
    rows = sim_rows()
    if not rows:
        return skip(name, "no sim/rows.csv or sim_ext/rows.csv")
    names = setups_of(rows)
    m = {k: [[agg(rows, k, setup=s, section="changing", variant="base", profile="own", budget=b, policy="full") for b in BUDGETS]
             for s in names] for k in ("vs_best_fixed", "vs_best_allowed")}  # fmt: skip
    cols = [f"{b * 100:g} pts" for b in BUDGETS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 1.6 + 0.42 * len(names)), gridspec_kw={"wspace": 0.05})
    heat(a1, m["vs_best_fixed"], [short_setup(s) for s in names], cols, 0.25)
    heat(a2, m["vs_best_allowed"], [""] * len(names), cols, 0.25)
    a2.set_yticks([])
    a1.set_title("vs the best single method in hindsight", fontsize=11)
    a2.set_title("vs the best its own estimates allow", fontsize=11)
    for a in (a1, a2):
        a.xaxis.tick_top()
    allowed = [v for row in m["vs_best_allowed"] for v in row if v is not None]
    gaps = [(x, y) for rf, ra in zip(m["vs_best_fixed"], m["vs_best_allowed"]) for x, y in zip(rf, ra) if x is not None and y is not None]
    big = [(x, y) for x, y in gaps if abs(x) > 0.10]
    slower = "never slower than" if max(allowed) < 0.005 else f"at most {max(allowed):.0%} slower than"
    if big and all(abs(y) < 0.05 for _, y in big):
        title = f"Simulated: {slower} the best method its estimates allow; the big gaps (left) are budgets it misjudged"
    else:
        title = f"Simulated over changing links: {sp(min(allowed), 0)} to {sp(max(allowed), 0)} against the best method its estimates allow"
    header(fig, title, pad_in=0.75)
    note(fig, "Full controller, own profile, mean over the changing schedules (the first and 20 random). Left: against the "
         "fastest method within the budget on the held-out items, chosen afterwards; right: against the fastest of those "
         "its fit-half quality estimates allow (what choosing per message adds). Blue = faster, orange = slower; colors "
         "clipped at ±25%. 'every method': the ext run's document setups (the lossy caches included); the others have "
         "doc_text, doc_kv, doc_kv_noinstr and notes (final run). Source: results/ext/sim*/rows.csv.", below_in=0.15)
    out = [[s, b, m["vs_best_fixed"][i][j], m["vs_best_allowed"][i][j]] for i, s in enumerate(names) for j, b in enumerate(BUDGETS)]
    save(fig, name, out, ["setup", "budget", "vs_best_fixed_mean", "vs_best_allowed_mean"])


# ---------------------------------------------------------------- fig14: ablations


def fig14_ablations():
    name = "fig14_ablations"
    rows = sim_rows()
    if not rows:
        return skip(name, "no sim/rows.csv or sim_ext/rows.csv")
    names = setups_of(rows)
    pols = [p for p in ABLATIONS if any(r["policy"] == p for r in rows)]
    grid = [[agg(rows, "vs_told", setup=s, section="changing", variant="base", profile="own", budget=PRIMARY, policy=p) for p in pols]
            for s in names]  # fmt: skip
    fig, ax = plt.subplots(figsize=(12, 1.6 + 0.42 * len(names)))
    heat(ax, grid, [short_setup(s) for s in names], [p.replace(" ", "\n", 1) if p.startswith("no ") else p for p in pols], 0.2)
    ax.xaxis.tick_top()
    worst = {p: max((grid[i][j] for i in range(len(names)) if grid[i][j] is not None), default=None) for j, p in enumerate(pols)}
    piece = max((p for p in pols if p not in ("full", "static", "oracle") and worst[p] is not None), key=worst.get, default=None)
    what = {"no online link": "the online link estimate", "no jump reset": "the jump reset", "no re-probing": "re-probing",
            "no load estimate": "the load estimate", "no sender estimate": "the sender estimate", "length-blind": "length awareness"}  # fmt: skip
    title = "Ablations: every piece of the controller off in turn, against the controller told the true conditions"
    if piece and worst.get("full") is not None:
        title = (f"Dropping {what.get(piece, piece)} costs the most (up to {worst[piece]:.0%} slower than told); "
                 f"the full controller is at most {max(worst['full'], 0):.1%} slower")  # fmt: skip
    header(fig, title, pad_in=0.75)
    ax.axvline(len([p for p in pols if p not in ("static", "oracle")]), color=INK2, lw=1.2)
    note(fig, f"Mean time over the told policy (the same controller told the true link and load), changing schedules, own "
         f"profile, {PRIMARY * 100:g}-point budget. static: the starting conditions, never updated; oracle: the faster realized "
         "method per message, known afterwards; length-blind is the full controller on GSM8K (its profile is length-blind "
         "already). Blue = faster than told, orange = slower; clipped at ±20%. Source: results/ext/sim*/rows.csv.", below_in=0.15)
    out = [[s, p, grid[i][j]] for i, s in enumerate(names) for j, p in enumerate(pols)]
    save(fig, name, out, ["setup", "policy", "vs_told_mean"])


# ---------------------------------------------------------------- fig15: sensitivity


def fig15_sensitivity():
    name = "fig15_sim_sensitivity"
    rows = [r for r in sim_rows() if r["section"] == "sensitivity" and r["policy"] == "full" and f(r["budget"]) == PRIMARY]
    if not rows:
        return skip(name, "no sensitivity rows (simgrid --n_sens 0?)")
    names = setups_of(rows)
    key = [n for n in ("T4 1.7B MultiFieldQA, every method", "T4 1.7B MultiFieldQA", "L40S 8B MultiFieldQA, every method",
                       "L40S 8B MultiFieldQA", "T4 1.7B GSM8K") if n in names]  # fmt: skip
    key = [n for i, n in enumerate(key) if not any(k.removesuffix(", every method") == n for k in key[:i])][:3]
    colors = {k: PAIR_COLOR.get(k.split()[0], NEUTRAL) for k in key}  # the GPU pair's color, as in every figure
    style, seen = {}, {}
    for k in key:  # a second highlighted setup on the same pair: dashed, square markers
        style[k] = ("-", "o") if seen.get(k.split()[0], 0) == 0 else ("--", "s")
        seen[k.split()[0]] = seen.get(k.split()[0], 0) + 1
    v = {(s, x): agg(rows, "vs_best_allowed", setup=s, variant=x) for s in names for x in {r["variant"] for r in rows}}
    curves = [("link noise (sd of the goodput)", [("noise 0", 0.0), ("base", 0.1), ("noise 0.3", 0.3), ("noise 0.5", 0.5)]),
              ("messages between changes", [("segments 5-10", 7.5), ("base", 27.5), ("segments 50-100", 75.0)])]  # fmt: skip
    points = [("base", "base"), ("RTT 50 ms", "RTT 50 ms"), ("load: T4's 1.9x", "T4's load\n(1.9x)"), ("no load changes", "no load\nchanges")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True, gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 1.1]})
    out = []
    for ax, (title, xs) in zip(axes[:2], curves):
        for s in names:
            ys = [v.get((s, x)) for x, _ in xs]
            if any(y is None for y in ys):
                continue
            c = colors.get(s, PALE)
            ls, mk = style.get(s, ("-", "o"))
            ax.plot([p for _, p in xs], [100 * y for y in ys], linestyle=ls, marker=mk, color=c, lw=2 if s in colors else 1,
                    ms=5 if s in colors else 3, zorder=3 if s in colors else 2)  # fmt: skip
            out += [[s, x, p, y] for (x, p), y in zip(xs, ys)]
        ax.set_title(title, fontsize=11)
        ax.set_xticks([p for _, p in xs], [f"{p:g}" if "noise" in title else x.removeprefix("segments ").replace("base", "15-40")
                                            for x, p in xs])  # fmt: skip
        ax.axhline(0, color=INK2, lw=1)
    axes[0].set_ylabel("vs the best method it allows (%)")
    ax = axes[2]
    for j, (x, lab) in enumerate(points):
        for s in names:
            y = v.get((s, x))
            if y is None:
                continue
            ax.plot(j, 100 * y, style.get(s, ("-", "o"))[1], color=colors.get(s, PALE), ms=7 if s in colors else 5,
                    zorder=3 if s in colors else 2, mec="white", mew=1)  # fmt: skip
            if x != "base":
                out.append([s, x, "", y])
    ax.set_xticks(range(len(points)), [lab for _, lab in points])
    ax.set_xlim(-0.5, len(points) - 0.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_title("path and receiver load", fontsize=11)
    hs = [Line2D([], [], color=c, linestyle=style[s][0], marker=style[s][1], lw=2, label=short_setup(s)) for s, c in colors.items()]
    hs.append(Line2D([], [], color=PALE, marker="o", lw=1, label="every other setup"))
    allv = [y for (s, x), y in v.items() if y is not None]
    header(fig, f"Across link noise, change rate, RTT and load, the controller stays {sp(min(allv), 0)} to {sp(max(allv), 0)} "
           "against the best single method it allows", hs)  # fmt: skip
    note(fig, f"Simulated, full controller, own profile, {PRIMARY * 100:g}-point budget, mean over 10 random changing schedules "
         "per variant. Base: RTT 2 ms, 15-40 messages between changes, noise 0.1, the GPU's measured receiver slowdown. RTT 50 "
         "ms keeps the goodputs. Below 0: faster than the best method its estimates allow. Source: results/ext/sim*/rows.csv.")
    save(fig, name, out, ["setup", "variant", "x", "vs_best_allowed_mean"])


# ---------------------------------------------------------------- fig16: live against simulated


def fig16_live_vs_sim():
    name = "fig16_live_vs_simulated"
    rows = [r for r in (read("live", "sim_agreement.csv") or []) if f(r.get("sim_e2e")) is not None]
    if not rows:
        return skip(name, "no live/sim_agreement.csv with simulated rows")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1.1, 1]})
    pairs = [p for p in PAIR_COLOR if any(r["pair"] == p for r in rows)]
    for r in rows:
        a1.plot(f(r["sim_e2e"]), f(r["live_e2e"]), "o" if r["task"] == "documents" else "s", color=PAIR_COLOR.get(r["pair"], NEUTRAL),
                ms=7, mec="white", mew=1, alpha=0.9)  # fmt: skip
    lo = min(min(f(r["sim_e2e"]), f(r["live_e2e"])) for r in rows) * 0.8
    hi = max(max(f(r["sim_e2e"]), f(r["live_e2e"])) for r in rows) * 1.25
    a1.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    a1.text(hi / 1.05, hi / 1.05, "live = simulated ", ha="right", va="bottom", fontsize=8.5, color=INK2, rotation=0)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(lo, hi)
    a1.set_ylim(lo, hi)
    for axis in (a1.xaxis, a1.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    a1.set_xlabel("simulated mean s per message")
    a1.set_ylabel("live mean s per message")
    a1.set_title("Time per message, each live condition", fontsize=11)
    out = []
    for j, p in enumerate(pairs):
        rs = [r for r in rows if r["pair"] == p]
        err = [100 * f(r["live_over_sim"]) for r in rs]
        for k, (r, e) in enumerate(zip(rs, err)):
            a2.plot(j + (k - (len(rs) - 1) / 2) * min(0.5 / max(len(rs), 1), 0.06), e, "o" if r["task"] == "documents" else "s",
                    color=PAIR_COLOR[p], ms=6, mec="white", mew=1, alpha=0.9)  # fmt: skip
            out.append([p, r["task"], r["model"], r["variant"], r["bw_mbps"], r["load"], r["n_live"], r["live_e2e"], r["sim_e2e"],
                        r["live_over_sim"], r["pick_agreement"], r.get("live_vs_best_fixed", ""), r["sim_vs_best_fixed"]])  # fmt: skip
        agree = st.median(f(r["pick_agreement"]) for r in rs)
        a2.text(j, max(err) + 2, f"median {st.median(err):+.0f}%\npicks agree {agree:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    a2.axhline(0, color=INK2, lw=1)
    a2.set_xticks(range(len(pairs)), pairs)
    a2.set_xlim(-0.6, len(pairs) - 0.4)
    a2.set_ylabel("live over simulated (%)")
    a2.set_title("Error per GPU pair", fontsize=11)
    ymin, ymax = a2.get_ylim()
    a2.set_ylim(ymin, ymax + 0.18 * (ymax - ymin))
    hs = [Line2D([], [], marker="o", ls="", color=PAIR_COLOR[p], mec="white", ms=8, label=p) for p in pairs]
    hs += [Line2D([], [], marker="o", ls="", color=NEUTRAL, ms=7, label="documents"), Line2D([], [], marker="s", ls="", color=NEUTRAL, ms=7, label="GSM8K")]
    errs = [abs(f(r["live_over_sim"])) for r in rows]
    header(fig, f"The simulator predicts the live runs' time within {st.median(errs):.0%} (median; worst {max(errs):.0%}) "
           f"and makes the same pick on a median {st.median(f(r['pick_agreement']) for r in rows):.0%} of messages "
           f"(lowest {min(f(r['pick_agreement']) for r in rows):.0%})", hs)  # fmt: skip
    note(fig, "The simulator (kvnet.dynsim, the full controller) on each live run's items in the same order, at the goodput "
         "the run's transfers delivered (GSM8K: the bandwidth pass's link model), the GPU's measured slowdown when busy, and "
         "the profile the run used (rescaled by its calibration). Source: results/ext/live/sim_agreement.csv.")
    save(fig, name, out, ["pair", "task", "model", "profile", "bw_mbps", "load", "n", "live_s", "sim_s", "live_over_sim",
                          "pick_agreement", "live_vs_best_fixed", "sim_vs_best_fixed"])  # fmt: skip


# ---------------------------------------------------------------- fig17: calibration


def fig17_calibration():
    name = "fig17_calibration_t4_profile"
    cal = [r for r in (read("live", "calibration.csv") or []) if f(r.get("t4_vs_best_fixed")) is not None or f(r.get("cal_vs_best_fixed")) is not None]
    sim = [r for r in sim_rows() if r["section"] == "changing" and r["variant"] == "base" and r["policy"] == "full"
           and f(r["budget"]) == PRIMARY and r["profile"] in ("T4's", "T4's, calibrated", "own")]  # fmt: skip
    carried = [s for s in setups_of(sim) if any(r["setup"] == s and r["profile"] == "T4's, calibrated" for r in sim)]
    if not cal and not carried:
        return skip(name, "no live/calibration.csv and no carried setup in the simulator")
    panels = [p for p in ("live", "sim") if (cal if p == "live" else carried)]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 1.8 + 0.36 * max(len(cal), 2 * len(carried), 4)),
                             squeeze=False, gridspec_kw={"wspace": 0.55})  # fmt: skip
    out = []
    for ax, p in zip(axes[0], panels):
        if p == "live":
            rs = sorted(cal, key=lambda r: (r["pair"], r["task"], float(r["bw_mbps"]) or 1e9, r["load"]))
            ys = list(range(len(rs)))[::-1]
            for y, r in zip(ys, rs):
                a, b = f(r["t4_vs_best_fixed"]), f(r["cal_vs_best_fixed"])
                if a is not None and b is not None:
                    ax.plot([100 * a, 100 * b], [y + 0.13, y - 0.13], color=PALE, lw=2.5, zorder=1)
                if a is not None:  # as is a little above, calibrated below: equal values stay visible
                    ax.plot(100 * a, y + 0.13, "o", color=ORANGE, ms=8, mec="white", mew=1.2, zorder=3)
                if b is not None:
                    ax.plot(100 * b, y - 0.13, "o", color=BLUE, ms=8, mec="white", mew=1.2, zorder=3)
                out.append(["live", r["pair"], r["task"], r["bw_mbps"], r["load"], a, b, "", r["best_fixed"], r.get("factors", "")])
            ax.set_yticks(ys, [f"{r['pair']} {r['task']}  ·  {link_label(r['bw_mbps'])}, {load_label(r['load'])}" for r in rs], fontsize=9)
            ax.set_ylim(-0.8, len(rs) - 0.2)
            ax.axvline(0, color=INK2, lw=1)
            ax.set_xlabel("vs the best single method in its budget (%)")
            ax.set_title("Live, per condition", fontsize=11)
        else:
            ys, labels = [], []
            for i, s in enumerate(carried):
                vals = {k: agg(sim, "vs_best_fixed", setup=s, profile=k) for k in ("T4's", "T4's, calibrated", "own")}
                y0 = (len(carried) - 1 - i) * 4
                for dy, (k, c) in enumerate((("T4's", ORANGE), ("T4's, calibrated", BLUE), ("own", NEUTRAL))):
                    if vals[k] is not None:
                        ax.barh(y0 + 2 - dy, 100 * vals[k], height=0.8, color=c)
                        ax.text(100 * vals[k], y0 + 2 - dy, f" {sp(vals[k])} ", va="center", ha="left" if vals[k] >= 0 else "right",
                                fontsize=8.5, color=INK2)  # fmt: skip
                ys.append(y0 + 1)
                labels.append(short_setup(s))
                out.append(["sim", s, "", "", "changing", vals["T4's"], vals["T4's, calibrated"], vals["own"], "", ""])
            ax.set_yticks(ys, labels, fontsize=9)
            ax.axvline(0, color=INK2, lw=1)
            ax.set_xlabel("vs the best single method in its budget (%)")
            ax.set_title(f"Simulated, changing schedules ({PRIMARY * 100:g} points)", fontsize=11)
            x0, x1 = ax.get_xlim()
            ax.set_xlim(x0 - 0.15 * (x1 - x0), x1 + 0.15 * (x1 - x0))
    hs = [Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="the T4's profile, as is"),
          Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="the T4's, self-calibrated")]  # fmt: skip
    if "sim" in panels:
        hs.append(Line2D([], [], marker="s", ls="", color=NEUTRAL, ms=8, label="the GPU's own profile (simulated)"))
    pairs = [(f(r["t4_vs_best_fixed"]), f(r["cal_vs_best_fixed"])) for r in cal]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if pairs:
        better = sum(b < a - 0.005 for a, b in pairs)
        worse = sum(b > a + 0.005 for a, b in pairs)
        title = (f"Self-calibrating the T4's profile beat using it as is by over half a point in {better} of {len(pairs)} live "
                 f"conditions and lost in {worse} (mean {sp(st.mean(b for _, b in pairs))} vs {sp(st.mean(a for a, _ in pairs))})")  # fmt: skip
    else:
        title = "The T4's profile on other GPUs: as is against self-calibrated"
    header(fig, title, hs)
    note(fig, "Each against the fastest method within the 5-point budget on the same items at the same link and load, chosen "
         "afterwards (live) or on the held-out items (simulated; the calibration's own seconds are charged). The calibration "
         "times the receiver and sender on a few fit-half items in each allowed method at the session's first controller run. "
         "Sources: results/ext/live/calibration.csv, results/ext/sim*/rows.csv.")
    save(fig, name, out, ["source", "pair_or_setup", "task", "bw_mbps", "load", "t4_as_is_vs_best_fixed",
                          "calibrated_vs_best_fixed", "own_vs_best_fixed", "best_fixed", "factors"])  # fmt: skip


# ---------------------------------------------------------------- fig18: Qwen3-8B


def fig18_8b():
    name = "fig18_qwen3_8b"
    rows = read("live", "eightb.csv")
    if not rows:
        return skip(name, "no live/eightb.csv")
    meth = [r for r in rows if r["kind"] == "method at bw 0"]
    be = [r for r in rows if r["kind"] == "cache vs re-read"]
    gp = [r for r in rows if r["kind"] == "goodput"]
    pp = [r for r in rows if r["kind"] == "pipelined vs striped"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), gridspec_kw={"wspace": 0.4, "hspace": 0.5})
    out = []
    # a: every method at bw 0, per GPU
    ax = axes[0, 0]
    pairs = [p for p in PAIR_COLOR if any(r["pair"] == p for r in meth)]
    fmts = sorted({r["fmt"] for r in meth}, key=lambda m: min((f(r["e2e"]) or 1e9) for r in meth if r["fmt"] == m), reverse=True)
    h = 0.8 / max(len(pairs), 1)
    for j, p in enumerate(pairs):
        for i, m in enumerate(fmts):
            r = next((r for r in meth if r["pair"] == p and r["fmt"] == m), None)
            if r is None:
                continue
            y = i + (len(pairs) - 1 - j - (len(pairs) - 1) / 2) * h
            oom = f(r["oom_share"]) or 0
            if f(r["e2e"]) is not None:
                ax.barh(y, f(r["e2e"]), height=h * 0.9, color=PAIR_COLOR[p])
                ax.text(f(r["e2e"]), y, f" {f(r['e2e']):.2f} s, F1 {f(r['f1']):.2f}" + (f", {oom:.0%} OOM" if oom else ""),
                        va="center", fontsize=8, color=INK2)  # fmt: skip
            else:
                ax.text(0, y, " out of memory on every message", va="center", fontsize=8, color=INK2)
            out.append(["method at bw 0", p, m, "", "", r["n"], r["e2e"], r["f1"], r["oom_share"], ""])
    ax.set_yticks(range(len(fmts)), fmts, fontsize=9)
    ax.set_xlabel("mean s per message, unshaped link")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.45)
    ax.set_title("Every method, per GPU", fontsize=11)
    ax.legend(handles=[Line2D([], [], color=PAIR_COLOR[p], lw=6, label=p) for p in pairs], loc="upper right", fontsize=9)
    # b: the cache against re-reading per document length and link (L40S)
    ax = axes[0, 1]
    l40 = [r for r in be if r["pair"] == "L40S"] or be
    bws = sorted({float(r["bw_mbps"]) for r in l40}, key=lambda b: b or 1e9)
    shades = dict(zip(bws, ["#c6dcf7", "#8fbaf0", "#5a98e8", BLUE, "#1a5aa6"][-len(bws):] if len(bws) <= 5 else [BLUE] * len(bws)))
    bins = list(dict.fromkeys(r["len_bin"] for r in l40))
    ends = []
    for b in bws:
        rs = [r for r in l40 if float(r["bw_mbps"]) == b]
        xs = [bins.index(r["len_bin"]) for r in rs]
        ax.plot(xs, [f(r["kv_minus_text"]) for r in rs], "-o", color=shades[b], lw=2, ms=5)
        ends.append((xs[-1], f(rs[-1]["kv_minus_text"]), link_label(b)))
        out += [["cache vs re-read", r["pair"], "", r["bw_mbps"], r["len_bin"], r["n"], r["kv_minus_text"], r["lo"], r["hi"], r["kv_wins"]]
                for r in rs]  # fmt: skip
    ax.axhline(0, color=INK2, lw=1)
    y0, y1 = ax.get_ylim()
    for (x, _, lab), y in zip(ends, spread([y for _, y, _ in ends], 0.06 * (y1 - y0))):
        ax.text(x + 0.1, y, lab, va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(bins)), bins)
    ax.set_xlim(-0.3, len(bins) - 0.1)
    ax.set_xlabel("document tokens")
    ax.set_ylabel("cache − re-read, s per message")
    ax.set_title(f"{l40[0]['pair'] if l40 else ''}: the cache (doc_kv) vs re-reading (doc_text); below 0 the cache wins", fontsize=11)
    # c: goodput per link (striped)
    ax = axes[1, 0]
    g = [r for r in gp if r["fmt"] == "doc_kv"]
    gpairs = [p for p in PAIR_COLOR if any(r["pair"] == p for r in g)]
    gbws = sorted({float(r["bw_mbps"]) for r in g}, key=lambda b: b or 1e9)
    w = 0.8 / max(len(gpairs), 1)
    for j, p in enumerate(gpairs):
        for i, b in enumerate(gbws):
            r = next((r for r in g if r["pair"] == p and float(r["bw_mbps"]) == b), None)
            if r is None:
                continue
            x = i + (j - (len(gpairs) - 1) / 2) * w
            ax.bar(x, f(r["gbps"]), width=w * 0.9, color=PAIR_COLOR[p])
            ax.text(x, max(f(r["gbps"]), b / 1000) + 0.15, f"{f(r['gbps']):.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
            if b:
                ax.plot([x - w * 0.45, x + w * 0.45], [b / 1000] * 2, color=INK, lw=1.2)
            out.append(["goodput doc_kv", p, "", r["bw_mbps"], "", r["stripes"], r["gbps"], "", "", ""])
    ax.set_xticks(range(len(gbws)), [link_label(b) for b in gbws])
    ax.set_ylabel("delivered goodput (Gbps)")
    ax.set_title("doc_kv transfers: goodput per link (black: the cap)", fontsize=11)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    # d: striped against pipelined (L40S)
    ax = axes[1, 1]
    if pp:
        ms = [r["fmt"] for r in pp]
        for i, r in enumerate(pp):
            ax.barh(i + 0.2, f(r["striped_e2e"]), height=0.38, color=AQUA)
            ax.barh(i - 0.2, f(r["pipelined_e2e"]), height=0.38, color=NEUTRAL)
            ax.text(f(r["striped_e2e"]), i + 0.2, f" {f(r['striped_e2e']):.2f} s striped", va="center", fontsize=8, color=INK2)
            ax.text(f(r["pipelined_e2e"]), i - 0.2, f" {f(r['pipelined_e2e']):.2f} s pipelined ({sp(f(r['pipelined_over_striped_e2e']), 0)})",
                    va="center", fontsize=8, color=INK2)  # fmt: skip
            out.append(["pipelined vs striped", r["pair"], r["fmt"], "0", "", r["n"], r["striped_e2e"], r["pipelined_e2e"],
                        r["pipelined_over_striped_e2e"], ""])  # fmt: skip
        ax.set_yticks(range(len(ms)), ms)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.6)
        ax.set_xlabel("mean s per message, unshaped link")
        ax.set_title(f"{pp[0]['pair']}: striped (8 streams) vs pipelined", fontsize=11)
    else:
        ax.axis("off")
        ax.text(0, 0.5, "no pipelined run pulled yet", color=INK2)
    unshaped = next((f(r["gbps"]) for r in g if r["pair"] == "L40S" and float(r["bw_mbps"]) == 0), None)
    long_ = [r for r in l40 if r["len_bin"] in ("4-8k", "8k+") and float(r["bw_mbps"]) == 0]
    wins = sum(f(r["kv_wins"]) * int(r["n"]) for r in long_) / max(sum(int(r["n"]) for r in long_), 1) if long_ else None
    title = "Qwen3-8B: every method per GPU, the striped transport, and when the cache beats re-reading"
    if unshaped is not None and wins is not None:
        gain = sum(f(r["kv_minus_text"]) * int(r["n"]) for r in long_) / max(sum(int(r["n"]) for r in long_), 1)
        title = (f"Qwen3-8B on the L40S: striped hand-offs reach {unshaped:.1f} Gbps unshaped; there the cache beats re-reading "
                 f"on {wins:.0%} of 4k+-token documents, by only {abs(gain):.2f} s")  # fmt: skip
    header(fig, title)
    note(fig, "8B runs: the ext sessions' extlq8b (L40S: the striped transport, PIPELINE=off; L4: where it fit). The final run's "
         "8B hand-offs reached 9-11.5 Gbps on a link that sustains 18.8 Gbps with 8 streams. Goodput: median over transfers "
         "of 1 MB and up. Cache vs re-read: mean per-document difference, same documents. Source: results/ext/live/eightb.csv.")
    save(fig, name, out, ["kind", "pair", "fmt", "bw_mbps", "len_bin", "n", "a", "b", "c", "d"])


# ---------------------------------------------------------------- fig19: the changing schedule, live


def fig19_changing():
    name = "fig19_live_changing_schedule"
    rows = read("live", "dynamic.csv")
    if not rows:
        return skip(name, "no live/dynamic.csv")
    plot_schedule(rows, name)


def plot_schedule(rows, name, output=None):
    pairs = [p for p in PAIR_COLOR if any(r["pair"] == p for r in rows)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 4.6), squeeze=False, gridspec_kw={"wspace": 0.3})
    out, summ = [], []
    for ax, p in zip(axes[0], pairs):
        rs = [r for r in rows if r["pair"] == p and r["segment"] != "all"]
        tot = next(r for r in rows if r["pair"] == p and r["segment"] == "all")
        fmts = [k.removeprefix("fixed:") for k in rs[0] if k.startswith("fixed:") and f(rs[0][k]) is not None]
        xs = range(len(rs))
        q = {m: f(tot[f"quality:{m}"]) for m in fmts}  # the best within the live runs' budget over the whole schedule
        best = min([m for m in fmts if q[m] >= max(q.values()) - PRIMARY - 1e-9], key=lambda m: f(tot[f"fixed:{m}"]))
        ends = []
        for m in fmts:
            ys = [f(r[f"fixed:{m}"]) for r in rs]
            ax.plot(xs, ys, "-", color=NEUTRAL if m == best else PALE, lw=1.6 if m == best else 1, zorder=2)
            ends.append((ys[-1], m))
        y0, y1 = ax.get_ylim()
        for (_, m), y in zip(ends, spread([y for y, _ in ends], 0.045 * (y1 - y0))):
            ax.text(len(rs) - 1 + 0.08, y, m, va="center", fontsize=7.5, color=INK2 if m == best else NEUTRAL)
        ax.plot(xs, [f(r["live"]) for r in rs], "-o", color=PAIR_COLOR[p], lw=2.2, ms=6, zorder=3)
        conds = [r["conditions"].split(", ") for r in rs]
        ax.set_xticks(list(xs), [(link_label(c[0].removesuffix(" Mbps")) if c[0].endswith("Mbps") else c[0]) + "\n" + load_label(c[1])
                                 for c in conds], fontsize=8)  # fmt: skip
        ax.set_xlim(-0.3, len(rs) - 1 + 0.9)
        ax.set_ylabel("mean s per message")
        live, b = f(tot["live"]), f(tot[f"fixed:{best}"])
        ax.set_title(f"{p}: live {live:.2f} s, best single within budget ({best}) {b:.2f} s", fontsize=10.5)
        summ.append((p, live / b - 1))
        out += [[p, r["segment"], r.get("conditions", ""), r["n"], r["live"], r["live_picks"], best, r[f"fixed:{best}"]] for r in rs]
        out.append([p, "all", "", tot["n"], tot["live"], tot["live_picks"], best, tot[f"fixed:{best}"]])
    header(fig, "Over a changing link and load, live: " + "; ".join(f"{p} {sp(d, 0)}" for p, d in summ) + " against the best single method")
    note(fig, "Colored: the live controller per segment; gray: every method in the fixed pass over the same documents and "
         f"schedule (darker: the fastest over the whole schedule among those within {PRIMARY * 100:g} points of the best mean "
         "F1 there, chosen afterwards). Source: extlqdyn_fixed and extlqdyn_cost measurements.")
    save(fig, name, out, ["pair", "segment", "conditions", "n", "live_s", "live_picks", "best_single", "best_single_s"], output)
    return summ


def main():
    global FIG, DATA, SRC
    p = argparse.ArgumentParser(description="the ext run's figures (fig12 onward)")
    p.add_argument("--src", default="results/ext", help="scripts/analyze_ext.sh's output (sim/, sim_ext/, live/)")
    p.add_argument("--out", default=str(HERE / "ext_run_all_pairs"), help="figures/ and data/ go here")
    args = p.parse_args()
    SRC, out = Path(args.src), Path(args.out)
    FIG, DATA = out / "figures", out / "data"
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    for fn in (fig12_live, fig13_sim_budgets, fig14_ablations, fig15_sensitivity, fig16_live_vs_sim, fig17_calibration, fig18_8b,
               fig19_changing):  # fmt: skip
        fn()


if __name__ == "__main__":
    main()
