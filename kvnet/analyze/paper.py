"""Rebuild the submitted paper's figures in paper order from saved experiment outputs."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import pyplot as plt, rc_context

from kvnet.analyze import final_plots as final
from kvnet.analyze import extension_plots as extension
from kvnet.analyze import common, figure5, gsm8k
from kvnet.analyze.chart_style import CHART_STYLE
from kvnet.controller import LinkModel, load_jsonl


def architecture(out):
    """Redraw Figure 1 from the two-host message protocol."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.set_axis_off()
    for x, title, detail in [
        (0.19, "Host A · Sender", "Planner → Critic → Refiner\nController uses profile, link and load\nto choose the hand-off format"),
        (0.81, "Host B · Receiver", "Judger rebuilds or loads the cache,\ngenerates an answer, and replies\nwith measured timings"),
    ]:
        ax.text(x, 0.83, title, ha="center", weight="bold", transform=ax.transAxes)
        ax.text(x, 0.49, detail, ha="center", va="center", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.8", facecolor="#edf3fc", edgecolor="#416282"))
    for y, start, end, label in [(0.62, 0.38, 0.63, "Text or KV over TCP"), (0.30, 0.63, 0.38, "ACK, answer and timings")]:
        ax.annotate("", (end, y), (start, y), xycoords="axes fraction", arrowprops={"arrowstyle": "->"})
        ax.text(0.505, y + 0.05, label, ha="center", transform=ax.transAxes, fontsize=9)
    fig.savefig(out / "figure1.png", bbox_inches="tight")
    plt.close(fig)


def latency(out):
    """Paper Figure 2 uses both halves of the final T4 compute pass and the measured link."""
    raw = Path("results/final_raw")
    rows = load_jsonl(str(raw / "a/gsm8k_a.jsonl"), str(raw / "b/gsm8k_b.jsonl"))
    by = {(r["fmt"], r["item_id"]): r for r in rows if r["item_id"] > 0 and not r.get("oom")}
    formats = [fmt for fmt in common.STYLE if (fmt, 101) in by]
    items = range(101, 301)
    if len(formats) != 6 or any((fmt, i) not in by for fmt in formats for i in items):
        raise ValueError("Figure 2 requires all six formats on GSM8K items 101–300.")
    link = LinkModel(load_jsonl(str(raw / "a/bw.jsonl")))
    bandwidths = sorted(bw for bw, rtt in link.fit if bw > 0 and rtt == 2)
    gsm8k.latency_figure(out, by, formats, items, link, bandwidths, [2])
    (out / "fig1_latency_vs_bw_rtt2.png").rename(out / "figure2.png")


def causal_table(out):
    sections = final.section("Causal test")
    measurements = final.table_with(sections, "positions kept")
    copying = {r["format"]: r["Critic template, all answers"]
               for r in final.table_with(sections, "Critic template, all answers")}
    with (out / "table1.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["format", "questions", "payload", "template_share", "accuracy_95ci", "lost/gained (p; Holm)"])
        for row in measurements:
            fmt = row["format"]
            writer.writerow([fmt, row["n"], row["payload"], copying[fmt], row["acc (95% CI)"], row["acc: lost/gained"]])
    if len(measurements) != 6:
        raise ValueError("Table 1 requires all six hand-offs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=final.SUMMARY, help="analysis summary from scripts/analyze_final.sh")
    parser.add_argument("--extension", type=Path, default=Path("results/ext"), help="directory containing live/, sim/ and sim_ext/")
    args = parser.parse_args()
    output = Path("results/paper")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        final.SECS = final.load_sections(args.summary)
        final.FIG = final.DATA = extension.FIG = extension.DATA = stage
        extension.SRC = args.extension
        for path in ("live/live.csv", "sim/rows.csv", "sim_ext/rows.csv"):
            if not (extension.SRC / path).is_file():
                raise FileNotFoundError(extension.SRC / path)
        with rc_context({"font.family": "DejaVu Sans"}):
            architecture(stage)
            latency(stage)
            causal_table(stage)
            for number, plot, stem in [
                (3, final.fig02_breakeven, "fig02_breakeven_across_gpus"),
                (4, final.fig04_docs, "fig04_long_docs_cache_vs_reread"),
                (6, final.fig03_speedup, "fig03_measured_handoff_speedup"),
                (7, final.fig11_seeds_models, "fig11_gsm8k_three_draws_by_model"),
                (8, extension.fig12_live, "fig12_live_controller_vs_best_method"),
                (9, extension.fig14_ablations, "fig14_ablations"),
            ]:
                plot()
                for suffix in (".csv", ".png"):
                    (stage / (stem + suffix)).rename(stage / f"figure{number}{suffix}")
        with rc_context({**CHART_STYLE, "font.family": "DejaVu Sans"}):
            figure5.plot_schedule(figure5.rank_schedule(figure5.read_study()), "figure5", stage, stage)
        for path in stage.iterdir():
            path.replace(output / path.name)
    print(f"Rebuilt figures 1–9 and table1.csv in {output.resolve()}")


if __name__ == "__main__":
    main()
