"""Rebuild the paper's Figure 5 from the six live schedule logs."""
import json
import statistics as st
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

QUALITY_BUDGET = 0.05
PAIRS = {"T4": "ext_raw", "L4": "ext_raw_l4", "L40S": "ext_raw_l40s"}
FORMATS = {"doc_text", "doc_kv", "doc_kv_int8", "doc_kv_int4", "doc_kv_topk", "notes"}


def read_pass(directory, policy):
    path = directory / "a" / f"extlqdyn_{policy}.jsonl"
    with path.open() as source:
        records = [json.loads(line) for line in source if line.strip()]
    rows = [r for r in records if r["item_id"] > 0]  # item zero warms both machines
    for r in rows:
        if r.get("oom") or bool(r["controller"]) != (policy == "cost"):
            raise ValueError(f"{path}: incomplete or mislabeled measurement for item {r['item_id']}")
    return rows


def schedule_key(row):
    return (row["item_id"], row["lb_id"], row["segment"], row["bw_mbps"], row.get("load"))


def bw_name(bw):
    return "unshaped" if not bw else f"{bw:g} Mbps"


def dynamic_rows(pair_name, records):
    """dynamic.csv: the changing schedule, live (extlqdyn_cost) against every method of the fixed pass on the same
    documents and schedule (extlqdyn_fixed), per segment and in all."""
    rs = [r for r in records if r["item_id"] > 0 and not r.get("oom")]
    fixed = {(r["fmt"], r["item_id"]): r for r in rs if not r.get("controller")}
    live = {r["item_id"]: r for r in rs if r.get("controller")}
    if not live:
        return []
    fmts = sorted({f for f, _ in fixed})
    ids = sorted(i for i in live if all((f, i) in fixed for f in fmts))
    if not ids:
        return []
    out = []
    segs = sorted({fixed[(fmts[0], i)].get("segment", 0) for i in ids})
    for seg in [*segs, "all"]:
        sel = [i for i in ids if seg == "all" or fixed[(fmts[0], i)].get("segment", 0) == seg]
        row = {"pair": pair_name, "segment": seg, "n": len(sel), "live": st.mean(live[i]["t_e2e"] for i in sel),
               "live_picks": " ".join(f"{f}:{n}" for f, n in Counter(live[i]["fmt"] for i in sel).most_common()),
               "live_quality": st.mean(live[i]["f1"] for i in sel)}  # fmt: skip
        for f in fmts:
            row[f"fixed:{f}"] = st.mean(fixed[(f, i)]["t_e2e"] for i in sel)
            row[f"quality:{f}"] = st.mean(fixed[(f, i)]["f1"] for i in sel)
        if seg != "all":
            r0 = fixed[(fmts[0], sel[0])]
            bw = r0.get("bw_mbps")
            row["conditions"] = f"{bw_name(bw)}, {r0.get('load') or 'none'}"
        out.append(row)
    return out


def read_study():
    table = []
    for pair, directory in PAIRS.items():
        root = Path("results") / directory
        live = read_pass(root, "cost")
        fixed = read_pass(root, "fixed")
        documents = {schedule_key(r) for r in live}
        segments = Counter(r["segment"] for r in live)
        if len({r["item_id"] for r in live}) != 72 or segments != {i: 12 for i in range(6)}:
            raise ValueError(f"{pair}: expected six segments of 12 distinct live documents")
        expected = {(doc, fmt) for doc in documents for fmt in FORMATS}
        if len(fixed) != len(expected) or {(schedule_key(r), r["fmt"]) for r in fixed} != expected:
            raise ValueError(f"{pair}: fixed runs must cover all six formats on the live documents and conditions")
        table.extend(dynamic_rows(pair, live + fixed))

    return table


@dataclass
class Panel:
    pair: str
    segments: list
    total: dict
    formats: list
    best: str
    relative_time: float


def rank_schedule(rows):
    """Use mean F1 over the whole schedule to qualify baselines, then rank by mean latency."""
    panels = []
    for pair in PAIRS:
        pair_rows = [r for r in rows if r["pair"] == pair]
        if not pair_rows:
            continue
        segments = [r for r in pair_rows if r["segment"] != "all"]
        total = next(r for r in pair_rows if r["segment"] == "all")
        formats = [k.removeprefix("fixed:") for k, value in segments[0].items()
                   if k.startswith("fixed:") and value not in (None, "", "None", "nan")]
        quality = {fmt: float(total[f"quality:{fmt}"]) for fmt in formats}
        minimum = max(quality.values()) - QUALITY_BUDGET - 1e-9
        eligible = [fmt for fmt in formats if quality[fmt] >= minimum]
        best = min(eligible, key=lambda fmt: float(total[f"fixed:{fmt}"]))
        change = float(total["live"]) / float(total[f"fixed:{best}"]) - 1
        panels.append(Panel(pair, segments, total, formats, best, change))
    return panels


def plot_schedule(panels, name, fig_dir, data_dir):
    """Draw one panel per GPU pair and write the values underlying the highlighted lines."""
    from matplotlib import pyplot as plt
    from kvnet.analyze.chart_style import (
        INK2, NEUTRAL, PAIR_COLOR, PALE, header, link_label, load_label, note, save_plot, sp, spread,
    )

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.6), squeeze=False, gridspec_kw={"wspace": 0.3})
    out = []
    for ax, panel in zip(axes[0], panels):
        p, rs, tot, best = panel.pair, panel.segments, panel.total, panel.best
        xs = range(len(rs))
        ends = []
        for m in panel.formats:
            ys = [float(r[f"fixed:{m}"]) for r in rs]
            ax.plot(xs, ys, "-", color=NEUTRAL if m == best else PALE, lw=1.6 if m == best else 1, zorder=2)
            ends.append((ys[-1], m))
        y0, y1 = ax.get_ylim()
        for (_, m), y in zip(ends, spread([y for y, _ in ends], 0.045 * (y1 - y0))):
            ax.text(len(rs) - 1 + 0.08, y, m, va="center", fontsize=7.5, color=INK2 if m == best else NEUTRAL)
        ax.plot(xs, [float(r["live"]) for r in rs], "-o", color=PAIR_COLOR[p], lw=2.2, ms=6, zorder=3)
        conds = [r["conditions"].split(", ") for r in rs]
        ax.set_xticks(list(xs), [(link_label(c[0].removesuffix(" Mbps")) if c[0].endswith("Mbps") else c[0]) + "\n" + load_label(c[1])
                                 for c in conds], fontsize=8)  # fmt: skip
        ax.set_xlim(-0.3, len(rs) - 1 + 0.9)
        ax.set_ylabel("mean s per message")
        live, b = float(tot["live"]), float(tot[f"fixed:{best}"])
        ax.set_title(f"{p}: live {live:.2f} s, best single within budget ({best}) {b:.2f} s", fontsize=10.5)
        out += [[p, r["segment"], r.get("conditions", ""), r["n"], r["live"], r["live_picks"], best, r[f"fixed:{best}"]] for r in rs]
        out.append([p, "all", "", tot["n"], tot["live"], tot["live_picks"], best, tot[f"fixed:{best}"]])
    header(fig, "Over a changing link and load, live: " + "; ".join(f"{panel.pair} {sp(panel.relative_time, 0)}" for panel in panels) + " against the best single method")
    note(fig, "Colored: the live controller per segment; gray: every method in the fixed pass over the same documents and "
         f"schedule (darker: the fastest over the whole schedule among those within {QUALITY_BUDGET * 100:g} points of the best mean "
         "F1 there, chosen afterwards). Source: extlqdyn_fixed and extlqdyn_cost measurements.")
    save_plot(fig, name, out, ["pair", "segment", "conditions", "n", "live_s", "live_picks", "best_single", "best_single_s"], fig_dir, data_dir)


def main():
    from matplotlib import rc_context
    from kvnet.analyze.chart_style import CHART_STYLE

    panels = rank_schedule(read_study())
    output = Path("results/paper")
    output.mkdir(parents=True, exist_ok=True)
    with rc_context({**CHART_STYLE, "font.family": "DejaVu Sans"}):
        plot_schedule(panels, "figure5", output, output)
    for panel in panels:
        direction = "slower" if panel.relative_time > 0 else "faster"
        print(f"{panel.pair}: controller {abs(panel.relative_time):.2%} {direction} than the best eligible fixed format")


if __name__ == "__main__":
    main()
