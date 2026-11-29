"""GSM8K accuracy over several draws (--compute_seeds). The Judger samples (temperature 0.6, LatentMAS's setting), so
one pass is one draw of every answer: a different cache, even a lossless re-encoding of it, changes the draw, and a
single pass cannot tell a format's effect from chance. The final session runs every GSM8K pass with seeds 42, 43 and
44 (scripts/session.sh). Per model, on the questions every draw of every format answered: accuracy averaged over the
draws, how much one format's accuracy moves between draws (the noise floor a single pass has), paired differences
between formats with 95% intervals over questions, the causal outcomes, and escalation and the replayed controller
over the draws. Timing never depends on the seed; it stays with the seed-42 pass (the other sections)."""

import statistics as st

import numpy as np

from kvnet.analyze.common import CRITIC, ESCALATE_FROM, STYLE, boxed, cut_off, gpu_short, holm, section, short
from kvnet.constants import DROP
from kvnet.controller import choose_cost

N_BOOT, N_PERM = 2000, 10000
def draws_by_model(recs):
    """{model: {seed: {(fmt, item): row}}}; rows from before the seed was recorded are seed 42 (the agents' default)."""
    out = {}
    for r in recs:
        if r["item_id"] > 0 and not r.get("oom"):
            out.setdefault(r["model"], {}).setdefault(r.get("seed", 42), {})[(r["fmt"], r["item_id"])] = r
    return out


class Draws:
    """One model's draws on the questions every draw of every format answered: per (format, question), the mean over
    draws of an outcome; bootstrap intervals and sign-flip tests over questions (shared resamples for every format)."""

    def __init__(self, by_seed):
        self.seeds = sorted(by_seed)
        self.by_seed = by_seed
        present = set.intersection(*({f for f, _ in d} for d in by_seed.values()))  # formats every draw ran
        order = [*STYLE, *DROP]
        self.fmts = [f for f in order if f in present] + sorted(present - set(order) - {"cost"})
        every = set.union(*({i for _, i in d} for d in by_seed.values()))
        self.items = sorted(i for i in every if all((f, i) in d for f in self.fmts for d in by_seed.values()))
        rng = np.random.default_rng(0)
        self.boot = rng.integers(0, len(self.items), size=(N_BOOT, len(self.items))) if self.items else None
        self.signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(self.items))) if self.items else None

    def rows(self, f, s):
        return [self.by_seed[s][(f, i)] for i in self.items]

    def mean(self, f, outcome):  # per question, the mean of the outcome over draws
        return np.array([st.mean(outcome(self.by_seed[s][(f, i)]) for s in self.seeds) for i in self.items], dtype=float)

    def ci(self, x):
        b = np.sort(x[self.boot].mean(1))
        return b[int(0.025 * N_BOOT)], b[int(0.975 * N_BOOT) - 1]

    def p(self, d):  # two-sided paired sign-flip test of mean(d) = 0
        obs = abs(d.mean())
        return float(((np.abs((self.signs * d).mean(1)) >= obs - 1e-12).sum() + 1) / (N_PERM + 1))


def pct(x):
    return f"{x * 100:+.1f}"


@section
def seeds_section(md, recs, by=None, prof=None, link=None, bws=(), rtt=2.0, acc_tol=(0.0, 0.1, 0.2, 1.0)):
    """recs: every GSM8K row (the seed-42 passes and --compute_seeds, any model). by, prof, link: the primary pass and
    the replay's profile and link model, for the controller over draws."""
    models = draws_by_model(recs)
    multi = {m: d for m, d in models.items() if len(d) > 1}
    if not multi:
        return
    md.append("\n## GSM8K accuracy over several draws (seeds)\n\nThe Judger samples, so one pass is one draw of every "
              "answer; each GSM8K pass ran once per seed. Accuracy = per question, the share of draws answered correctly, "
              "averaged over questions; 95% intervals by bootstrap over questions; p = paired sign-flip test over questions. "
              "Every number here is on the questions all draws of all formats answered. Timing does not depend on the seed "
              "(the other sections use the seed-42 pass).")  # fmt: skip
    per_model = {}
    for model, by_seed in sorted(multi.items()):
        d = Draws(by_seed)
        if not d.items:
            md.append(f"\n{short(model)}: no question was answered by every draw of every format.")
            continue
        per_model[model] = d
        seeds = ", ".join(map(str, d.seeds))
        gpus = {s: sorted({gpu_short(r.get("gpu")) for r in by_seed[s].values()}) for s in d.seeds}
        on = ""  # where the draws ran, when not all on one GPU (session.sh runs 1.7B's extra seeds on the L40S pair)
        if len({g for gs in gpus.values() for g in gs}) > 1:
            on = (" (GPU by draw: " + ", ".join(f"{s} {'+'.join(gpus[s])}" for s in d.seeds)
                  + "; the same fp16 weights, so draws differ by sampling and the GPUs' rounding)")
        md.append(f"\n### {short(model)}: {len(d.seeds)} draws (seeds {seeds}), {len(d.items)} questions{on}\n\n"
                  "| format | accuracy (95% CI) | per draw | questions whose grade changes between draws | boxed | "
                  "Critic template | at the token cap |\n|---|---|---|---|---|---|---|")  # fmt: skip
        spread = {}
        for f in d.fmts:
            acc = d.mean(f, lambda r: r["correct"])
            lo, hi = d.ci(acc)
            per = [st.mean(r["correct"] for r in d.rows(f, s)) for s in d.seeds]
            spread[f] = max(per) - min(per)
            flips = st.mean(len({d.by_seed[s][(f, i)]["correct"] for s in d.seeds}) > 1 for i in d.items)
            cuts = [cut_off(d.by_seed[s][(f, i)]) for s in d.seeds for i in d.items]
            cap = "-" if any(c is None for c in cuts) else f"{st.mean(cuts):.0%}"
            md.append(f"| {f} | {acc.mean():.3f} ({lo:.3f}-{hi:.3f}) | {' / '.join(f'{x:.2f}' for x in per)} | {flips:.0%} | "
                      f"{d.mean(f, boxed).mean():.2f} | {d.mean(f, lambda r: bool(CRITIC.search(r['answer']))).mean():.2f} | {cap} |")  # fmt: skip
        worst = max(spread, key=spread.get)
        md.append(f"\nNoise floor: one format's accuracy moved by up to {spread[worst] * 100:.1f} points between draws ({worst}; "
                  f"median over formats {st.median(spread.values()) * 100:.1f}). A single pass cannot resolve differences "
                  "between formats smaller than that; the paired intervals below can.")  # fmt: skip
        gpu_of = {s: gpus[s][0] for s in d.seeds if len(gpus[s]) == 1}
        groups = {g: [s for s in d.seeds if gpu_of.get(s) == g] for g in dict.fromkeys(gpu_of.values())}
        if len(groups) > 1:
            gpu_shift(md, d, groups, spread)
        ref = "kv_full" if "kv_full" in d.fmts else d.fmts[0]
        base = {k: d.mean(ref, fn) for k, fn in (("acc", lambda r: r["correct"]), ("box", boxed),
                                                    ("tmpl", lambda r: bool(CRITIC.search(r["answer"]))))}  # fmt: skip
        others = [f for f in d.fmts if f != ref]
        p_acc = {f: d.p(d.mean(f, lambda r: r["correct"]) - base["acc"]) for f in others}
        p_adj = dict(zip(others, holm([p_acc[f] for f in others])))
        md.append(f"\nPaired against {ref} (format minus {ref}, in points; per draw = the same difference within each single "
                  f"draw; Holm = p adjusted over these {len(others)} accuracy comparisons):\n\n"
                  "| format | accuracy (95% CI) | p | Holm | per draw | boxed share (95% CI) | Critic template share (95% CI) |\n"
                  "|---|---|---|---|---|---|---|")  # fmt: skip
        for f in others:
            cells = []
            for k, fn in (("acc", lambda r: r["correct"]), ("box", boxed), ("tmpl", lambda r: bool(CRITIC.search(r["answer"])))):
                diff = d.mean(f, fn) - base[k]
                lo, hi = d.ci(diff)
                cells.append((diff, lo, hi))
            (da, la, ha), (db, lb, hb), (dt, lt, ht) = cells
            per = [st.mean(a["correct"] for a in d.rows(f, s)) - st.mean(a["correct"] for a in d.rows(ref, s)) for s in d.seeds]
            md.append(f"| {f} | {pct(da.mean())} ({pct(la)} to {pct(ha)}) | {p_acc[f]:.3g} | {p_adj[f]:.3g} | {' / '.join(pct(x) for x in per)} | "
                      f"{pct(db.mean())} ({pct(lb)} to {pct(hb)}) | {pct(dt.mean())} ({pct(lt)} to {pct(ht)}) |")  # fmt: skip
        escalation_over_draws(md, d)
        if by is not None and prof is not None and link is not None and model == next(iter(by.values()))["model"]:
            controller_over_draws(md, d, by, prof, link, bws, rtt, acc_tol)
    models_over_draws(md, per_model)


def gpu_shift(md, d, groups, spread):
    """The draws ran on more than one GPU (1.7B: seed 42 on the T4 pair, 43 and 44 on the L40S pair). The noise floor
    from draws on one GPU alone (pure sampling), and per format the accuracy difference between GPUs, paired over
    questions (each GPU's draws averaged), with Holm-adjusted p: rounding differences between GPUs that change answers
    would show here, beyond the sampling noise."""
    same = {g: ss for g, ss in groups.items() if len(ss) > 1}
    for g, ss in same.items():
        sp = {f: max(per) - min(per) for f in d.fmts if (per := [st.mean(r["correct"] for r in d.rows(f, s)) for s in ss])}
        w = max(sp, key=sp.get)
        md.append(f"\nNoise floor on one GPU ({g}: seeds {', '.join(map(str, ss))}): up to {sp[w] * 100:.1f} points ({w}; median "
                  f"{st.median(sp.values()) * 100:.1f}), against {max(spread.values()) * 100:.1f} across all draws.")  # fmt: skip
    (ga, sa), (gb, sb) = list(groups.items())[:2]
    diffs = {f: np.array([st.mean(d.by_seed[s][(f, i)]["correct"] for s in sa) - st.mean(d.by_seed[s][(f, i)]["correct"] for s in sb)
                          for i in d.items], dtype=float) for f in d.fmts}  # fmt: skip
    ps = {f: d.p(x) for f, x in diffs.items()}
    adj = dict(zip(ps, holm(list(ps.values()))))
    md.append(f"\nGPU against GPU: {ga} draws (seeds {', '.join(map(str, sa))}) minus {gb} draws (seeds {', '.join(map(str, sb))}), "
              "accuracy in points, paired over questions:\n\n| format | difference (95% CI) | p | Holm |\n|---|---|---|---|")  # fmt: skip
    for f, x in diffs.items():
        lo, hi = d.ci(x)
        md.append(f"| {f} | {pct(x.mean())} ({pct(lo)} to {pct(hi)}) | {ps[f]:.3g} | {adj[f]:.3g} |")


def escalation_over_draws(md, d):
    """The unboxed -> text rule, per draw (each draw escalates its own unboxed answers to that draw's text answer)."""
    firsts = [f for f in ESCALATE_FROM if f in d.fmts]
    if "text" not in d.fmts or not firsts:
        return
    md.append("\nEscalation over draws (send the compressed cache; if that draw's answer is unboxed, use the same draw's "
              "written-reasoning answer):\n\n| policy | accuracy (95% CI) | per draw | escalated (cases, all draws) |\n|---|---|---|---|")  # fmt: skip

    def row(name, pick):  # pick(f_first_row, text_row) -> the row that answers
        acc = np.array([st.mean(pick(s, i)["correct"] for s in d.seeds) for i in d.items], dtype=float)
        lo, hi = d.ci(acc)
        per = [st.mean(pick(s, i)["correct"] for i in d.items) for s in d.seeds]
        return acc, f"| {name} | {acc.mean():.3f} ({lo:.3f}-{hi:.3f}) | {' / '.join(f'{x:.2f}' for x in per)} |"

    md.append(row("always text", lambda s, i: d.by_seed[s][("text", i)])[1] + " - |")
    for f in firsts:
        md.append(row(f"always {f}", lambda s, i, f=f: d.by_seed[s][(f, i)])[1] + " - |")
        esc = lambda s, i, f=f: not boxed(d.by_seed[s][(f, i)])  # noqa: E731
        n = sum(esc(s, i) for s in d.seeds for i in d.items)
        md.append(row(f"{f}, unboxed -> text", lambda s, i, f=f: d.by_seed[s][("text" if esc(s, i) else f, i)])[1]
                  + f" {n / (len(d.seeds) * len(d.items)):.0%} ({n}) |")  # fmt: skip


def controller_over_draws(md, d, by, prof, link, bws, rtt, acc_tol):
    """The replay's picks (profile from the seed-42 pass's even questions, as in the replay section) scored over every
    draw, on the held-out (odd) questions."""
    test = [i for i in d.items if i % 2 == 1 and ("kv_full", i) in by]
    show = [b for b in bws if b in (10, 100, 1000)] or list(bws)[:3]
    if not test or not show:
        return
    pos = {i: k for k, i in enumerate(d.items)}
    acc_of = {f: d.mean(f, lambda r: r["correct"]) for f in d.fmts}
    md.append(f"\nController replay over draws ({len(test)} held-out questions, RTT {rtt:g} ms; the replay's picks, each "
              "scored by its share of correct draws):\n\n| bw | policy | accuracy (95% CI) | picks |\n|---|---|---|---|")  # fmt: skip
    boot = np.random.default_rng(2).integers(0, len(test), size=(N_BOOT, len(test)))  # over the held-out questions
    for bw in show:
        pols = {f"fixed:{f}": {i: f for i in test} for f in ("text", "kv_full", "kv_int8") if f in d.fmts}
        for t in acc_tol:
            pols[f"cost@{t:g}"] = {i: choose_cost(prof, link, by[("kv_full", i)]["n_ctx_tokens"], bw, rtt, t) for i in test}
        for name, pick in pols.items():
            if any(f not in acc_of for f in pick.values()):
                continue
            acc = np.array([acc_of[pick[i]][pos[i]] for i in test], dtype=float)
            b = np.sort(acc[boot].mean(1))
            counts = {f: list(pick.values()).count(f) for f in dict.fromkeys(pick.values())}
            md.append(f"| {bw:g} | {name} | {acc.mean():.3f} ({b[int(0.025 * N_BOOT)]:.3f}-{b[int(0.975 * N_BOOT) - 1]:.3f}) | "
                      f"{counts if not name.startswith('fixed:') else ''} |")  # fmt: skip


def models_over_draws(md, per_model):
    """Accuracy by model, averaged over draws, on the questions every model answered (formats all of them ran)."""
    if len(per_model) < 2:
        return
    models = sorted(per_model, key=lambda m: float("".join(c for c in short(m).split("-")[-1] if c.isdigit() or c == ".") or 0))
    items = sorted(set.intersection(*(set(per_model[m].items) for m in models)))
    fmts = [f for f in per_model[models[0]].fmts if all(f in per_model[m].fmts for m in models)]
    if not items or not fmts:
        return
    rng = np.random.default_rng(1)
    boot = rng.integers(0, len(items), size=(N_BOOT, len(items)))
    md.append(f"\nAccuracy by model over draws ({len(items)} questions every model answered; 95% bootstrap over questions):\n\n"
              f"| format | {' | '.join(short(m) for m in models)} | {short(models[-1])} - {short(models[0])} (points, 95% CI) |\n"
              f"|---|{'---|' * len(models)}---|")  # fmt: skip
    for f in fmts:
        accs = {}
        for m in models:
            dm = per_model[m]
            pos = {i: k for k, i in enumerate(dm.items)}
            accs[m] = dm.mean(f, lambda r: r["correct"])[[pos[i] for i in items]]
        cells = []
        for m in models:
            b = np.sort(accs[m][boot].mean(1))
            cells.append(f"{accs[m].mean():.3f} ({b[int(0.025 * N_BOOT)]:.3f}-{b[int(0.975 * N_BOOT) - 1]:.3f})")
        diff = accs[models[-1]] - accs[models[0]]
        b = np.sort(diff[boot].mean(1))
        md.append(f"| {f} | {' | '.join(cells)} | {pct(diff.mean())} ({pct(b[int(0.025 * N_BOOT)])} to {pct(b[int(0.975 * N_BOOT) - 1])}) |")
