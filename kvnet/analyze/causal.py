"""Causal test of the Critic-template copying (kv_drop_* formats, fig11), with the size-matched controls."""

import math
import re
import statistics as st

import matplotlib.pyplot as plt
import numpy as np

from kvnet.analyze.common import INK, STYLE, ci95, section, short, style_axes
from kvnet.constants import DROP, RANDOM_DROP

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


def causal_figure(out, fmts, box_share, share, acc, ci, n):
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
        fig.savefig(out / f"fig11_causal.{ext}", bbox_inches="tight")
    plt.close(fig)


@section
def causal_section(md, recs, by, out=None, same_pass=False):
    """kv_full vs kv_drop_* on the same items. Each item's formats share one sender generation (one comma group per
    host in compute_pass.sh) and the Judger is seeded per message, so a difference comes from the dropped span.
    Main outcome: boxed share and accuracy among boxed answers; standard accuracy second; each paired against kv_full
    from the same run with an exact McNemar test (accuracy among boxed: on the items boxed under both formats).
    Every unboxed answer is classified (unboxed_kind), so copying another agent's format shows up even if it is not
    the Critic's. same_pass: the causal formats ran inside the compute pass (the final GSM8K pass), so there is no
    second kv_full run to check reproducibility against."""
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
    if same_pass:
        notes.append("Reproducibility: these formats ran in the compute pass itself, on the same sender generations as every "
                     "other format, so there is no second kv_full run to compare with.")  # fmt: skip
    elif mid and by[("kv_full", mid[0])]["model"] == model:
        same = sum(rb[("kv_full", i)]["answer"] == by[("kv_full", i)]["answer"] for i in mid)
        pred = sum(rb[("kv_full", i)]["pred"] == by[("kv_full", i)]["pred"] for i in mid)
        notes.append(f"Reproducibility: this run's kv_full vs the compute pass's kv_full on the same {len(mid)} items: identical "
                     f"answer on {same}, same final answer on {pred}.")  # fmt: skip
    else:
        notes.append("Reproducibility vs the compute pass: skipped (no shared items, or a different model).")
    md.extend(f"\n{n}" for n in notes)
    if out is not None:
        causal_figure(out, fmts, box_share, share, acc, ci, len(items))
