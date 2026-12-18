"""Rendering conventions shared by the archived extension charts and paper Figure 5."""
import csv

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL, PALE = "#9c9c9c", "#d9d9d9"
PAIR_COLOR = {"T4": BLUE, "L4": ORANGE, "L40S": AQUA}  # one color per GPU pair, in every figure
CHART_STYLE = {
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
}  # fmt: skip


def link_label(bw):
    bw = float(bw)
    return "unshaped" if bw == 0 else f"{bw / 1000:g} Gbps" if bw >= 1000 else f"{bw:g} Mbps"


def load_label(load):
    return "idle" if load in ("none", "", None) else "busy"


def save_plot(fig, name, rows, header, fig_dir, data_dir):
    png = fig_dir / f"{name}.png"
    csv_path = data_dir / f"{name}.csv"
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
