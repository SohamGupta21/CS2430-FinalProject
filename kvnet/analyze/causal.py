"""Causal test of the Critic-template copying (kv_drop_* formats, fig11), with the size-matched controls."""

import math
import re
import statistics as st

import matplotlib.pyplot as plt
import numpy as np

from kvnet.analyze.common import CRITIC, INK, STYLE, boxed, holm, section, short, style_axes, wilson95
from kvnet.constants import DROP, RANDOM_DROP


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


def causal_figure(out, fmts, box_share, share, acc, ci, n, tag=""):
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
    style_axes(ax, "", "", f"share of {n} questions")
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_fontsize(6.5)
    ax.yaxis.label.set_fontsize(6.5)
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig11_causal{tag}.{ext}", bbox_inches="tight")
    plt.close(fig)


@section
def causal_section(md, recs, by, out=None, same_pass=False, primary=None):
    """kv_full vs kv_drop_* on the same items, per model (the T4 pair's 1.7B pass first; 8B's L40S pass also runs the
    variants). Each item's formats share one sender generation (one comma group per host in compute_pass.sh) and the
    Judger is seeded per message, so a difference comes from the dropped span. same_pass: the primary model's causal
    formats ran inside its compute pass (the final GSM8K pass), so there is no second kv_full run to check against."""
    models = sorted({r["model"] for r in recs}, key=lambda m: (m != primary, m))
    for model in models:
        tag = "" if model == primary or len(models) == 1 else "_" + short(model).lower().replace("qwen3-", "")
        causal_one(md, [r for r in recs if r["model"] == model], by, out, same_pass and model == primary, tag)


def causal_one(md, recs, by, out, same_pass, tag):
    """One model's causal test. Outcomes, each paired against kv_full with an exact McNemar test: boxed share, accuracy
    and the Critic-template share; accuracy among boxed answers on the items boxed under both formats (boxing itself
    changes with the drop, so each format's own boxed items are a different set of questions: shown, not tested). Then
    kv_drop_critic against its controls directly: the Planner's prompt (not size-matched) and the size-matched random
    drops. Every p-value here is also given Holm-adjusted over all of this model's tests. Every unboxed answer is
    classified (unboxed_kind), so copying another agent's format shows up even if it is not the Critic's."""
    rb = {(r["fmt"], r["item_id"]): r for r in recs}
    fmts = [f for f in ("kv_full", *DROP) if any(k[0] == f for k in rb)]
    if "kv_full" not in fmts or len(fmts) < 2:
        md.append("\n(--causal needs kv_full and at least one kv_drop_* format from the same run: section skipped)")
        return
    items = sorted({i for _, i in rb if all((f, i) in rb for f in fmts)})
    tmpl = lambda r: bool(CRITIC.search(r["answer"]))  # noqa: E731
    right = lambda r: r["correct"]  # noqa: E731
    model = rb[("kv_full", items[0])]["model"]
    rows = {f: [rb[(f, i)] for i in items] for f in fmts}
    tests = {}  # key -> (lost, gained, p): every McNemar test of this model, adjusted together below

    def test(key, outcome, rs, base):  # lost/gained = base yes and rs no / the reverse
        lost = sum(outcome(a) and not outcome(b) for a, b in zip(base, rs))
        gained = sum(outcome(b) and not outcome(a) for a, b in zip(base, rs))
        tests[key] = (lost, gained, mcnemar(lost, gained))

    both = {}
    for f in fmts[1:]:
        test((f, "boxed"), boxed, rows[f], rows["kv_full"])
        test((f, "acc"), right, rows[f], rows["kv_full"])
        test((f, "tmpl"), tmpl, rows[f], rows["kv_full"])
        both[f] = [(a, b) for a, b in zip(rows["kv_full"], rows[f]) if boxed(a) and boxed(b)]
        if both[f]:
            test((f, "acc_boxed"), right, [b for _, b in both[f]], [a for a, _ in both[f]])
    ctrls = [c for c in ("kv_drop_planner", *RANDOM_DROP) if c in fmts and "kv_drop_critic" in fmts]
    for c in ctrls:  # kv_drop_critic yes and the control no / the reverse
        test((c, "vs_critic_boxed"), boxed, rows[c], rows["kv_drop_critic"])
        test((c, "vs_critic_tmpl"), tmpl, rows[c], rows["kv_drop_critic"])
    adj = dict(zip(tests, holm([t[2] for t in tests.values()])))

    def cell(key):
        if key not in tests:
            return "-"
        lost, gained, pv = tests[key]
        return f"{lost}/{gained} (p = {pv:.3g}; Holm {adj[key]:.3g})"

    md.append(f"\n## Causal test: does the Critic's prompt make the Judger copy its template? ({len(items)} items, {short(model)})\n\n"
              "The sender's latent cache is [prompt][latent steps] per agent (Planner, Critic, Refiner). kv_drop_critic removes "
              "the Critic's prompt span; kv_drop_planner (control) removes the Planner's except the first 4 attention-sink "
              "positions; kv_drop_prompts keeps only the sinks and the latent steps. "
              + ("kv_drop_random / kv_drop_randspan (size-matched controls) remove as many positions as kv_drop_critic, scattered / "
                 "as one run, from the Planner's and Refiner's prompts (never sinks or latent steps; seeded per item). "
                 if any(f in fmts for f in RANDOM_DROP) else "")
              + "Kept keys are re-rotated. All formats of an item share one sender generation. lost/gained = kv_full yes and this "
              f"format no / the reverse; p = exact McNemar; Holm = adjusted over this model's {len(tests)} tests. Accuracy among "
              "boxed answers is compared on the items boxed under both formats (each format's own boxed items differ: the drop "
              "changes boxing).\n\n"
              "| format | n | boxed | boxed: lost/gained | acc (95% CI) | acc: lost/gained | both boxed: n, acc kv_full / this | "
              "both boxed: lost/gained | payload | positions kept | dropped |\n|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    share, box_share, kinds, drops, acc, ci = {}, {}, {}, {}, {}, {}
    for f in fmts:
        rs = rows[f]
        k = sum(map(right, rs))
        acc[f], ci[f] = k / len(rs), wilson95(k, len(rs))
        box_share[f], share[f] = st.mean(map(boxed, rs)), st.mean(map(tmpl, rs))
        kinds[f] = [unboxed_kind(r["answer"]) for r in rs if not boxed(r)]
        kept = [r["kv_positions"] for r in rs if r.get("kv_positions") is not None]
        drops[f] = [r["n_ctx_tokens"] - r["kv_positions"] for r in rs if r.get("kv_positions") is not None]
        bb = both.get(f) or []
        bb_acc = f"{len(bb)}, {st.mean(right(a) for a, _ in bb):.2f} / {st.mean(right(b) for _, b in bb):.2f}" if bb else "-"
        md.append(f"| {f} | {len(rs)} | {box_share[f]:.2f} | {cell((f, 'boxed'))} | {acc[f]:.2f} ({ci[f][0]:.2f}-{ci[f][1]:.2f}) | "
                  f"{cell((f, 'acc'))} | {bb_acc} | {cell((f, 'acc_boxed'))} | {st.median(r['payload_bytes'] for r in rs) / 1e6:.1f} MB | "
                  f"{st.median(kept) if kept else '-'} | {st.median(drops[f]) if drops[f] else '-'} |")  # fmt: skip

    md.append("\nWhy answers are unboxed: Critic template anywhere in the answer; unfinished = thinking never closed (token cap); "
              "plan-style = after </think>, Planner/Refiner-style headings or a step list instead of an answer.\n\n"
              f"| format | unboxed | {' | '.join(UNBOXED)} | Critic template, all answers | template: lost/gained |\n"
              f"|---|---|{'---|' * len(UNBOXED)}---|---|")  # fmt: skip
    for f in fmts:
        counts = " | ".join(str(kinds[f].count(c)) for c in UNBOXED)
        md.append(f"| {f} | {len(kinds[f])} | {counts} | {share[f]:.2f} | {cell((f, 'tmpl'))} |")

    def versus(c, what, x, key):  # kv_drop_critic against control c on one outcome, read from the paired test
        lost, gained, pv = tests[(c, key)]
        if pv >= 0.05:
            return f"{what} {x['kv_drop_critic']:.0%} vs {x[c]:.0%}: no evidence of a difference (p = {pv:.3g})"
        more = "kv_drop_critic" if x["kv_drop_critic"] > x[c] else c
        return f"{what} {x['kv_drop_critic']:.0%} vs {x[c]:.0%}: higher after {more} (p = {pv:.3g}; Holm {adj[(c, key)]:.3g})"

    notes = []
    for c in ctrls:
        if c == "kv_drop_planner":
            dc, dp = (st.median(drops[f]) if drops[f] else None for f in ("kv_drop_critic", "kv_drop_planner"))
            size = f" (not size-matched: it drops a median {dp:.0f} positions, kv_drop_critic {dc:.0f})" if dc and dp else ""
            notes.append(f"kv_drop_critic against kv_drop_planner{size}, paired directly: {versus(c, 'boxed share', box_share, 'vs_critic_boxed')}; "
                         f"{versus(c, 'Critic template', share, 'vs_critic_tmpl')}. A specific effect of the Critic's prompt needs this "
                         "direct difference, not one test significant and the other not.")  # fmt: skip
            continue
        same = sum(a == b for a, b in zip(drops["kv_drop_critic"], drops[c])) if drops[c] else 0
        by_agent = [r["dropped_by_agent"] for r in rows[c] if r.get("dropped_by_agent")]
        where = (f" (median {st.median(a[0] for a in by_agent):.0f} from the Planner's block, {st.median(a[2] for a in by_agent):.0f} "
                 "from the Refiner's)" if by_agent else "")  # fmt: skip
        how = "scattered positions" if c == "kv_drop_random" else "one contiguous run"
        notes.append(f"Size-matched control {c}: as many positions as kv_drop_critic drops (equal on {same} of {len(items)} items), {how} "
                     f"from the other agents' prompts{where}. Against kv_drop_critic: {versus(c, 'boxed share', box_share, 'vs_critic_boxed')}; "
                     f"{versus(c, 'Critic template', share, 'vs_critic_tmpl')}.")  # fmt: skip
    if "kv_drop_critic" in kinds:
        pc, pf = kinds["kv_drop_critic"].count("plan-style"), kinds["kv_full"].count("plan-style")
        notes.append(f"After kv_drop_critic the Judger falls back to plan-style output: {pc} of its {len(kinds['kv_drop_critic'])} unboxed "
                     f"answers (kv_full: {pf}). It copies another agent's format instead of the Critic's." if pc > pf else
                     f"No fallback to plan-style output after kv_drop_critic: {pc} plan-style unboxed answers (kv_full: {pf}).")  # fmt: skip
    mid = [i for i in items if ("kv_full", i) in by]
    if same_pass:
        notes.append("Reproducibility: these formats ran in the compute pass itself, on the same sender generations as every "
                     "other format, so there is no second kv_full run to compare with.")  # fmt: skip
    elif mid and by[("kv_full", mid[0])]["model"] == model:  # the midterm: a separate causal pass
        same = sum(rb[("kv_full", i)]["answer"] == by[("kv_full", i)]["answer"] for i in mid)
        pred = sum(rb[("kv_full", i)]["pred"] == by[("kv_full", i)]["pred"] for i in mid)
        notes.append(f"Reproducibility: this run's kv_full vs the compute pass's kv_full on the same {len(mid)} items: identical "
                     f"answer on {same}, same final answer on {pred}.")  # fmt: skip
    md.extend(f"\n{n}" for n in notes)
    if out is not None:
        causal_figure(out, fmts, box_share, share, acc, ci, len(items), tag)
