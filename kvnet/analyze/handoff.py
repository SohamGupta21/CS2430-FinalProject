"""Send state vs recompute (kvnet.handoff_bench): break-even per context length (fig6), measured hand-offs
across machines (fig7), the pipelined hand-off, the per-message replay and modeled sweep (fig8),
sustained bandwidth (fig9), the receiver under GPU load (fig12), and the two-panel midterm figure."""

import json
import math
import re
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from kvnet.analyze.common import GRID, INK, INK2, N_SENDERS, STYLE, boot_ci, compute_s, gbps, gpu_short, ms, ntok, section, short, style_axes
from kvnet.controller import load_jsonl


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


def gbps_ci(r, key):  # break-even with its 90% bootstrap interval: "6.4 Gbps [5.9-7.1]"
    ci = r.get("ci", {}).get(key)
    g = lambda v: "inf" if math.isinf(v) else f"{v / 1e9:.1f}"  # noqa: E731
    return gbps(r[key]) + (f" [{g(ci[0])}-{g(ci[1])}]" if ci and not math.isinf(ci[0]) else "")  # never [inf-inf] -> never


def iperf_gbps(path):
    """iperf3 -J output -> (delivered Gbps, parallel streams): the median per-interval rate over all streams, after the
    first interval (slow start). Not end.sum_received: on a shaped link one stream's queued tail can stretch its time
    (the midterm's 8 streams at 1 Gbps: 0.34 "received" for ~1.0 delivered). scripts/link_check.sh uses the same rule."""
    d = json.load(open(path))
    rates = [x["sum"]["bits_per_second"] / 1e9 for x in d.get("intervals", [])]
    rates = rates[1:] if len(rates) > 2 else rates
    gbps = st.median(rates) if rates else d["end"]["sum_received"]["bits_per_second"] / 1e9
    return gbps, d["start"]["test_start"]["num_streams"]


IPERF_LINK = re.compile(r"bw(\d+)(?:_rtt(\d+))?_P(\d+)")


def iperf_runs(paths):
    """iperf3 runs as (path, Gbps, streams, link). link = (bw, rtt) from a bw<Mbps>[_rtt<ms>]_P<streams> file name
    (bench_pass.sh runs iperf3 on the hand-offs' netem setting; no _rtt = 2 ms, as every midterm run); None for other
    names, which are taken as unshaped."""
    runs = []
    for p in paths:
        g, k = iperf_gbps(p)
        m = IPERF_LINK.search(Path(p).stem)
        runs.append((p, g, k, (float(m.group(1)), float(m.group(2) or 2)) if m else None))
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


@section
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


@section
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


@section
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


@section
def rtt_section(md, links):
    """The unshaped link at each RTT it was measured at (bench_pass.sh with RTT=...): what one stream and the striped
    hand-off achieve, and whether sending the cache still beats re-prefill. Skipped with a single RTT. Medians."""
    unshaped = [r for r in links if r.get("bw_mbps") == 0]
    rtts = sorted({r["rtt_ms"] for r in unshaped})
    if len(rtts) < 2:
        return
    k = next((r["stripes"] for r in unshaped if "stripes" in r), None)
    md.append("\n## Round-trip time: the unshaped link at each RTT (medians)\n\n"
              "At a long RTT the TCP buffers cap each stream near buffer / RTT, so one stream slows while striping across "
              f"{k or '-'} connections recovers part of the rate. Goodput = KV bytes / transfer time of the low-copy hand-off; "
              "speedup = re-prefill hand-off / KV hand-off (above 1: sending the cache wins).\n\n"
              f"| RTT | tokens | 1 stream: goodput | {k or '-'} streams: goodput | re-prefill | KV, 1 stream | KV, striped | "
              "speedup (striped) |\n|---|---|---|---|---|---|---|---|")  # fmt: skip
    for rtt in rtts:
        for n, rs in sorted(link_groups([r for r in unshaped if r["rtt_ms"] == rtt]).get((0, rtt), {}).items()):
            med = lambda key: st.median(r[key] for r in rs) if all(r.get(key) for r in rs) else None  # noqa: E731
            b, t1, ts, text, fast, strip = (med(x) for x in ("payload_bytes", "t_xfer_fast", "t_xfer_striped", "handoff_text",
                                                               "handoff_fast", "handoff_striped"))  # fmt: skip
            gb = lambda t: "-" if t is None else f"{b * 8 / t / 1e9:.2f} Gbps"  # noqa: E731
            md.append(f"| {rtt:g} ms | {ntok(n)} | {gb(t1)} | {gb(ts)} | {ms(text)} | {ms(fast)} | {ms(strip)} | "
                      f"{'-' if not (text and strip) else f'{text / strip:.2f}x'} |")  # fmt: skip


@section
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


@section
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


@section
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


@section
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


@section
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


@section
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


@section
def sections(md, out, recs, by, items, fmts, link, bws, rtts, bench_paths, iperf_paths, stress_paths):
    """Every send-state vs recompute section, from kvnet.handoff_bench rows of the compute pass's model."""
    model = recs[0]["model"]
    bench_all = load_jsonl(*bench_paths)
    bench = [r for r in bench_all if r.get("model") == model]  # panel (a)'s model; others add lines to panel (b)
    if bench_paths and not bench:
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
        runs = iperf_runs(iperf_paths)
        # ceilings come from the unshaped link at the base RTT: a shaped link caps the rate, and at a long RTT the TCP
        # buffers cap each stream (a property of that path, shown in rtt_section, not of the NIC)
        base_rtt = min((r["rtt_ms"] for r in links), default=2.0)
        iperfs = [(g, k) for _, g, k, lk in runs if lk is None or lk == (0, base_rtt)]
        ceilings += [(g, "NIC, 1 TCP stream (iperf3)") for g, k in iperfs if k == 1]
        if striped := [r for r in links if r.get("bw_mbps") == 0 and r["rtt_ms"] == base_rtt and "t_xfer_striped" in r]:
            n_max = max(r["n_tokens"] for r in striped)
            g = st.median(r["payload_bytes"] * 8 / r["t_xfer_striped"] for r in striped if r["n_tokens"] == n_max) / 1e9
            ceilings.append((g, f"low-copy KV, {striped[0]['stripes']} TCP streams (measured)"))
        else:  # no striped hand-offs measured: the multi-stream iperf3 run is the best multi-stream ceiling we have
            ceilings += [(g, f"iperf3, {k} TCP streams (unshaped link)") for g, k in iperfs if k > 1]
        # a KV-of-text hand-off carries the sender prompts plus their writing; prompts = latent cache - latent steps
        ctx = [by[("text", i)]["n_ctx_tokens"] + by[("kv_full", i)]["n_ctx_tokens"] - N_SENDERS * by[("kv_full", i)]["latent_steps"] for i in items]
        breakeven_section(md, out, rows, local, ceilings, ctx, extra, model)
        if iperf_paths:  # all runs, including single-stream ones (a cross-check on the bwpass link model)
            md.append("\niperf3 a -> b, on the same netem setting as the hand-offs: "
                      + "; ".join(f"{Path(p).stem} {g:.2f} Gbps ({k} stream{'s' * (k > 1)})" for p in iperf_paths for g, k in [iperf_gbps(p)]) + ".")
        breakdown_section(md, local)
        if links:
            link_section(md, out, links, rows, link, runs)
            rtt_section(md, links)
            if any("handoff_pipe" in r for r in links):
                pipeline_section(md, links)
            replay_section(md, links, rows, link, runs)
        marks = [(g, f"{link_name(*lk)}, 1 stream") for (lk, streams), g in sorted(iperf_goodput(runs).items()) if streams == 1]
        marks += [(g, lab) for g, lab in ceilings if lab.startswith("low-copy KV, ")]
        modeled_sweep(md, out, rows, link, marks)
        if loaded := [r for r in bench if r.get("mode", "local") == "local" and r.get("load")]:
            one = next(((g, lab.split(" (")[0]) for g, lab in ceilings if lab.startswith("NIC, 1 TCP stream")), None)
            load_section(md, rows, loaded, load_jsonl(*stress_paths), out, one)
        midterm_figure(out, by, items, fmts, link, bws, rtts[0], rows, ceilings, ctx, extra, model)


@section
def across_gpus_section(md, out, rows):
    """Send state vs recompute across GPUs and models (kvnet.handoff_bench on each machine pair, --bench and
    --bench_extra): per (GPU, model, context length), the break-even from that machine's own local measurements
    (8 (B - 4n) / (P - F), low-copy floor; zero-copy bound), and, where the pair measured hand-offs across its link,
    the striped hand-off's achieved goodput and whether sending the cache beat re-prefill there. The formula predicts
    a win when its break-even is below the achieved goodput; agreement = prediction and measurement say the same.
    fig16: break-even vs context length, one panel per GPU, a line per model."""
    local = [r for r in rows if r.get("mode", "local") == "local" and not r.get("load")]
    groups = sorted({(gpu_short(r.get("gpu")), r.get("model")) for r in local})
    if len({g for g, _ in groups}) < 2 and len(groups) < 2:
        return  # one GPU and one model: the sections above already say everything
    links = [r for r in rows if r.get("mode") == "link" and r.get("bw_mbps") == 0 and r.get("t_xfer_striped")]
    md.append("\n## Send state vs recompute across GPUs and models\n\n"
              "Per machine pair and model: the break-even goodput from that pair's own local measurements (low-copy floor; "
              "zero-copy = no copies at all, a bound), and where the pair also measured hand-offs across its unshaped link: the "
              "striped hand-off's achieved goodput and whether shipping the cache beat re-prefill. The formula predicts a win "
              "when its break-even is below the achieved goodput; 'agree' = prediction and measurement match.\n\n"
              "| GPU | model | tokens | re-prefill | low-copy floor | break-even (low-copy) | zero-copy bound | achieved (striped) | "
              "measured: re-prefill / KV | agree |\n|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    curves, agree = {}, []
    for g, model in groups:
        rs = breakeven([r for r in local if (gpu_short(r.get("gpu")), r.get("model")) == (g, model)])
        curves[(g, model)] = rs
        lk = link_groups([r for r in links if (gpu_short(r.get("gpu")), r.get("model")) == (g, model)])
        meas = lk[min(lk, key=lambda k: k[1] or 0)] if lk else {}  # the unshaped link at its base RTT (not the 50 ms run)
        for r in rs:
            m = link_medians(meas[r["n"]]) if r["n"] in meas else None
            ach = cell = ok = "-"
            if m and m["handoff_striped"] and m["t_xfer_striped"]:
                g_ach = m["payload_bytes"] * 8 / m["t_xfer_striped"]
                ach, speed = f"{g_ach / 1e9:.1f} Gbps", m["handoff_text"] / m["handoff_striped"]
                cell = f"{speed:.2f}x"
                if r["lowcopy"] is not None:
                    pred, won = r["lowcopy"] < g_ach, speed > 1
                    ok = "yes" if pred == won else "no"
                    agree.append(pred == won)
            md.append(f"| {g} | {short(model)} | {ntok(r['n'])} | {ms(r['prefill'])} | {ms(r['fast'])} | {gbps(r['lowcopy'])} | "
                      f"{gbps(r['zero_copy'])} | {ach} | {cell} | {ok} |")  # fmt: skip
    if agree:
        md.append(f"\nThe break-even formula, computed from each pair's local measurements alone, agreed with the measured "
                  f"hand-off on {sum(agree)} of {len(agree)} (GPU, model, length) points.")  # fmt: skip
    speed = {"T4": 0, "A10G": 1, "L4": 2, "L40S": 3}  # panels from the slowest GPU to the fastest
    gpus = sorted({g for g, _ in curves}, key=lambda g: (speed.get(g, 9), g))
    models = sorted({m for _, m in curves}, key=lambda m: float(re.search(r"([\d.]+)B", m).group(1)) if re.search(r"([\d.]+)B", m) else 0)
    model_style = {m: s for m, s in zip(models, (("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#4a3aa7", "D")))}
    fig, axes = plt.subplots(1, len(gpus), figsize=(7.5, 3.2), dpi=200, sharey=True, squeeze=False)
    for j, (ax, g) in enumerate(zip(axes[0], gpus)):
        for (gg, m), rs in curves.items():
            pts = [(r["n"], r["lowcopy"] / 1e9) for r in rs if gg == g and r["lowcopy"] is not None and math.isfinite(r["lowcopy"])]
            if pts:
                col, mk = model_style.get(m, (INK2, "o"))
                ax.plot(*zip(*pts), color=col, marker=mk, markersize=4, linewidth=2, label=short(m))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        style_axes(ax, g, "context length (tokens)", "break-even goodput (Gbps, log)" if j == 0 else "")
        ax.set_title(g, loc="left", fontsize=9, color=INK, fontweight="bold")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))  # after style_axes: fewer labels
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ns = sorted({r["n"] for (gg, _), rs in curves.items() if gg == g for r in rs})
        ax.set_xticks(ns[::2], [ntok(n) for n in ns[::2]])
    handles = {}  # one legend entry per model across panels
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles), frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles))
    fig.suptitle("Break-even goodput for sending the cache instead of re-prefilling (low-copy floor), per GPU", x=0.02, ha="left",
                 fontsize=10, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out / "fig16_breakeven_across_gpus.png", bbox_inches="tight")
    plt.close(fig)


def pair_label(path):  # a pulled file's machine pair, from its results directory (results/final_raw[_<pair>]/<host>/...)
    name = Path(path).parent.parent.name
    return "T4" if name == "final_raw" else name.removeprefix("final_raw_").upper() if name.startswith("final_raw_") else name


@section
def linkcheck_section(md, paths):
    """What netem delivered at each shaped setting (scripts/link_check.sh on each pair, --linkcheck): iperf3 a -> b with
    one stream and several, the setting in the file name, the pair from its results directory. Rate shaping turns
    segmentation offloads off, so a multi-Gbps setting may not hold; runs at such a setting got what it delivers (the
    long-document tables show their own transfers' goodput next to each label)."""
    groups = {}
    for p, g, k, lk in iperf_runs(paths):
        if lk is not None:
            groups.setdefault((pair_label(p), "_untuned" not in Path(p).name, *lk), {})[k] = g  # every run is tuned
    if not groups:
        return
    md.append("\n## What the shaped links delivered (iperf3 a -> b, per netem setting)\n\n"
              "Delivered rate with one stream and with several (median per-second rate after the first second; tuned = the run's "
              "TCP settings, scripts/host_setup.sh; untuned = Ubuntu's defaults, link_check.sh UNTUNED=1, for the record); "
              "of set = the several-stream rate against the setting.\n\n"
              "| pair | setting | TCP tuned | 1 stream | several streams | of set |\n|---|---|---|---|---|---|")  # fmt: skip
    for (pair, tuned, bw, rtt), by_k in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][1], -(kv[0][2] or 1e9))):
        multi = max(by_k)
        many = f"{by_k[multi]:.2f} Gbps (x{multi})" if multi > 1 else "-"
        share = f"{by_k[multi] * 1000 / bw:.0%}" if bw else "-"
        md.append(f"| {pair} | {link_name(bw, rtt)} | {'yes' if tuned else 'no'} | "
                  f"{f'{by_k[1]:.2f} Gbps' if 1 in by_k else '-'} | {many} | {share} |")


@section
def sustain_extra(md, paths):
    """Sustained multi-stream bandwidth of the other machine pairs (--sustain_extra: midterm_pass.sh STEPS=sustain on
    each pair; the directory names the pair). Their NICs are rated "up to" a burst rate, so this is what long runs get."""
    if not paths:
        return
    md.append("\n## Sustained bandwidth of the other machine pairs (iperf3 a -> b, multi-stream, unshaped)\n\n"
              "| pair | streams | duration | per-interval min / median / max | whole run |\n|---|---|---|---|---|")  # fmt: skip
    for p in paths:
        d = json.load(open(p))
        rates = [x["sum"]["bits_per_second"] / 1e9 for x in d["intervals"]]
        if not rates:
            continue
        md.append(f"| {pair_label(p)} | {d['start']['test_start']['num_streams']} | {d['intervals'][-1]['sum']['end']:.0f} s | "
                  f"{min(rates):.1f} / {st.median(rates):.1f} / {max(rates):.1f} Gbps | {d['end']['sum_received']['bits_per_second'] / 1e9:.1f} Gbps |")  # fmt: skip
