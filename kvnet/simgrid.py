"""The simulation grid: kvnet.dynsim over every measured setup, offline, from the final run's records. No GPU, no network.

Question: on every task, GPU and model we measured, is the controller faster than the best single method that meets
the same quality budget, and which of its pieces earn their keep? For each setup (SETUPS) the held-out half of the
items runs through simulated links and receiver loads (kvnet.dynsim.World: measured compute parts, modeled link):
  fixed links   one link (LADDER: 10 Mbps-1 Gbps for GSM8K, 1-20 Gbps for documents), receiver idle or busy, each
                held-out item once
  changing      the task's first schedule and n_random random ones (kvnet.dynsim.random_schedule): link and load change
                every 15-40 messages
  sensitivity   the changing schedules again with one thing changed: RTT 50 ms, shorter or longer segments, more or no
                link noise, the T4's single 1.9x load factor or no load changes (the full controller only)
A busy receiver is the GPU's own measured slowdown next to kvnet.gpu_load (analyze.longqa.measured_slowdown on its
Qwen3-1.7B documents: re-prefill and answer apart), for every model on that GPU and for GSM8K too.

Each world runs every method fixed, then per quality budget (BUDGETS: 0, 2, 5, 10 points of accuracy or F1 below the
best method) the controller with acc_tol = budget: in full (kvnet.dynsim.FULL, the live settings) and with one piece
off at a time (kvnet.dynsim.ABLATIONS), plus static, told and oracle. The baseline for a budget is the best fixed
method meeting it, picked afterwards on the held-out items themselves (kvnet.dynsim.best_fixed), a baseline that knows
what the controller can only estimate. Profiles are fit on the other half (kvnet.controller.folds): the setup's own,
and on the L4 and L40S also the T4's for the same model and dataset, carried over as is and self-calibrated
(kvnet.controller.calibrated on what --calibrate would measure there, calibration_rows; the controller pays its time).

Methods: GSM8K's Figure 1a set (FIG1A); documents: every method measured on every item (DOC_METHODS present). Quality
per message is its measured F1 or correctness (several draws, as Qwen3-8B's three seeds: the share right). Not modeled:
the lossy document formats until a run measures them (their files join a setup's list), the GSM8K Qwen3-1.7B L40S draws
(two passes shared each GPU, so their times are inflated; they are not used).

  uv run python -m kvnet.simgrid                                    # every setup -> results/ext/sim/ (~10 min)
  uv run python -m kvnet.simgrid --setups "T4 1.7B GSM8K" --n_random 3 --n_sens 2 --out /tmp/sim   # a quick look
  uv run python -m kvnet.simgrid --ext                              # the ext run's document setups -> results/ext/sim_ext/
  uv run python -m kvnet.simgrid --ext --pair T4=results/ext_smoke_raw --out /tmp/sim   # another pull (NAME=DIR)
Writes rows.csv (one row per world, profile, budget and policy), summary.md and meta.json (inputs and their sha256).
--ext: the document setups of the ext run (scripts/session.sh ext_*, pulled to results/ext_raw*), every method measured
(the lossy caches next to the rest), from the files there (ext_setups); the GSM8K setups above already have every
Figure 1a method.
  uv run python -m kvnet.simgrid --split    # only D's estimate (split_estimate) -> results/ext/split/split.md
"""

import argparse
import csv
import json
import re
import statistics as st
import subprocess
import time
from pathlib import Path

from kvnet import controller as ctl
from kvnet import dynsim
from kvnet.constants import DOC_LOSSY

T4, L4, L40S = "results/final_raw/a", "results/final_raw_l4/a", "results/final_raw_l40s/a"


def files(root, pattern, *keys):
    return tuple(f"{root}/{pattern.format(k)}.jsonl" for k in keys)


MFQA = "MultiFieldQA"
SETUPS = {  # name -> (task, GPU, unloaded runs: timing and quality, the T4 setup whose profile carries over)
    f"T4 1.7B {MFQA}": ("longqa", "T4", files(T4, "lqfull_bw{}", 0, 2000, 4000, 6000), None),
    f"T4 0.6B {MFQA}": ("longqa", "T4", files(T4, "lqfull06b_bw{}", 0, 6000), None),
    f"T4 4B {MFQA}": ("longqa", "T4", files(T4, "lqfull4b_bw{}", 0, 1000, 2000, 4000), None),
    "T4 1.7B HotpotQA": ("longqa", "T4", files(T4, "hotpot_bw{}", 0, 4000), None),
    f"L4 1.7B {MFQA}": ("longqa", "L4", files(L4, "lqfull_bw{}", 0, 2000, 4000, 8000), f"T4 1.7B {MFQA}"),
    f"L40S 1.7B {MFQA}": ("longqa", "L40S", files(L40S, "lqfull_bw{}", 0, 4000, 8000, 16000), f"T4 1.7B {MFQA}"),
    f"L40S 8B {MFQA}": ("longqa", "L40S", files(L40S, "lqfull8b_bw{}", 0, 2000, 4000, 8000), None),
    "T4 1.7B GSM8K": ("gsm8k", "T4", ("results/final_raw/a/gsm8k_a.jsonl", "results/final_raw/b/gsm8k_b.jsonl"), None),
    "L40S 8B GSM8K": ("gsm8k", "L40S", tuple(f"results/final_raw_l40s/{h}/gsm8k8b{s}_{h}.jsonl" for s in ("", "_s43", "_s44")
                                             for h in "ab"), None),  # fmt: skip
}
EXT = {"T4": "results/ext_raw/a", "L4": "results/ext_raw_l4/a", "L40S": "results/ext_raw_l40s/a"}  # the ext run's pulls


def ext_setups(roots=None):
    """The ext run's document setups that were pulled (a run at bw 0 is there), every method it measured: name ->
    SETUPS entry, every unloaded run of the tag (<tag>_bw<bw>.jsonl). The L4's and L40S's Qwen3-1.7B MultiFieldQA carry
    the T4's over, as the final setups do."""
    out, t4 = {}, f"T4 1.7B {MFQA}, every method"
    for gpu, root in (roots or EXT).items():
        for tag, model, data in (("extlq", "1.7B", MFQA), ("exthotpot", "1.7B", "HotpotQA"), ("extlq8b", "8B", MFQA)):
            runs = sorted((p for p in Path(root).glob(f"{tag}_bw*.jsonl") if re.fullmatch(rf"{tag}_bw\d+\.jsonl", p.name)),
                          key=lambda p: int(re.search(r"_bw(\d+)", p.name).group(1)))  # fmt: skip
            if not any(p.name == f"{tag}_bw0.jsonl" for p in runs):
                continue
            carry = t4 if (gpu, model, data) != ("T4", "1.7B", MFQA) and (model, data) == ("1.7B", MFQA) and t4 in out else None
            out[f"{gpu} {model} {data}, every method"] = ("longqa", gpu, tuple(str(p) for p in runs), carry)
    return out


LOADED = {  # GPU -> (unloaded, loaded) Qwen3-1.7B MultiFieldQA runs on the same links: its slowdown next to gpu_load
    "T4": (files(T4, "lqfull_bw{}", 0, 4000), files(T4, "lqfull_bw{}_prefill-loop", 0, 4000)),
    "L4": (files(L4, "lqfull_bw{}", 0, 4000), files(L4, "lqfull_bw{}_prefill-loop", 0, 4000)),
    "L40S": (files(L40S, "lqfull_bw{}", 0, 8000), files(L40S, "lqfull_bw{}_prefill-loop", 0, 8000)),
}
FIG1A = ("text", "kv_full", "kv_int8", "kv_int4", "kv_topk", "kv_latent_only")
DOC_METHODS = ("notes", "doc_text", "doc_kv", "doc_kv_noinstr", *DOC_LOSSY)
T4_LOAD = 1.9  # the single factor the earlier simulations used (the T4's re-prefill slowdown)
PRIMARY = 0.05  # the budget the compact tables show (rows.csv has every budget)
SENSITIVITY = {  # variant -> changes to the base (RTT 2 ms, segments of 15-40 messages, noise 0.1, the GPU's load)
    "base": {},
    "RTT 50 ms": {"rtt_s": 0.05},
    "segments 5-10": {"seg_len": (5, 10)},
    "segments 50-100": {"seg_len": (50, 100)},
    "noise 0": {"noise": 0.0},
    "noise 0.3": {"noise": 0.3},
    "noise 0.5": {"noise": 0.5},
    "load: T4's 1.9x": {"load": T4_LOAD},
    "no load changes": {"load": None},
}


def records(paths):
    """Hand-off rows with times (no warmup, no out-of-memory rows), and every document registered for the folds."""
    every = ctl.load_jsonl(*paths)
    ctl.register_docs(every)
    return [r for r in every if not r.get("oom") and not r.get("controller") and r["item_id"] > 0]


def slowdown(gpu):
    from kvnet.analyze.longqa import measured_slowdown  # matplotlib and the analysis: only for this

    base, loaded = LOADED[gpu]
    return measured_slowdown(records(base), records(loaded))


def methods(task, recs):
    if task == "gsm8k":
        return FIG1A
    return tuple(f for f in DOC_METHODS if any(r["fmt"] == f for r in recs))


def calibration_rows(train, fmts, task, k=None):
    """What --calibrate K would measure: the fit-half items kvnet.controller.calibration_items picks, one row (the first
    measured) per format."""
    lengths = {r["item_id"]: r.get("doc_tokens") if task == "longqa" else None for r in train}
    ids = set(ctl.calibration_items(lengths.items(), k or ctl.CALIBRATE[task]))
    first = {}
    for r in train:
        if r["item_id"] in ids and r["fmt"] in fmts:
            first.setdefault((r["fmt"], r["item_id"]), r)
    return list(first.values())


def profiles(train, task):
    """by_length: the controller's (GSM8K: one mean per part, as its hand-offs are about the same length); blind: one
    mean per part (the length-blind ablation)."""
    deg = 0 if task == "gsm8k" else 2
    return {"by_length": ctl.Profile(train, by_length=True, deg=deg), "blind": ctl.Profile(train, by_length=True, deg=0)}


def fixed_worlds(task, test, load):
    """One world per (link, receiver idle or busy): every held-out item once."""
    return {(g, ld): [(len(test), g, ld)] for g in dynsim.LADDER[task] for ld in (1.0, load)}


def first_schedule(task, load):
    """The task's first schedule with its busy segments at this GPU's slowdown."""
    return [(n, g, ld if ld == 1 else load) for n, g, ld in dynsim.parse_schedule(dynsim.SCHEDULE[task])]


def changing(task, load, n_random, seed=0, seg_len=(15, 40), loads=None):
    loads = (1.0, load) if loads is None else loads
    first = first_schedule(task, load if loads[-1] != 1.0 else 1.0)
    return dynsim.schedules(first, n_random, seed, seg_len=seg_len, gbps=dynsim.LADDER[task], loads=loads)


def rows_of(meta, section, variant, world_key, world, res):
    """rows.csv rows for one world's evaluate() result."""
    n = len(world.msgs)
    base = {**meta, "section": section, "variant": variant, "world": world_key, "messages": n}
    out = [{**base, "profile": "-", "budget": "", "policy": f"fixed:{f}", "mean_s": s["total"] / n, "quality": s["quality"]}
           for f, s in res["fixed"].items()]  # fmt: skip
    for (prof, b), summ in res["runs"].items():
        bf, ba = res["fixed"][res["best_fixed"][b]], res["fixed"][res["best_allowed"][(prof, b)]]
        for k, s in summ.items():
            calib = 0.0 if k in ("told", "oracle", "static") else res["calib_s"][(prof, b)]  # in mean_s too
            out.append({**base, "profile": prof, "budget": b, "policy": k, "mean_s": s["total"] / n, "calib_s": calib, "quality": s["quality"],
                        "best_fixed": res["best_fixed"][b], "vs_best_fixed": s["total"] / bf["total"] - 1,
                        "quality_vs_best_fixed": s["quality"] - bf["quality"], "vs_told": s["total"] / summ["told"]["total"] - 1,
                        "best_allowed": res["best_allowed"][(prof, b)], "vs_best_allowed": s["total"] / ba["total"] - 1,
                        "picks": " ".join(f"{f}:{c}" for f, c in s["picks"].items() if c), "reprobes": s["n_reprobes"]})  # fmt: skip
    return out


def run_setup(name, n_random, n_sens, sens=True):
    """Every world of one setup: (rows, meta)."""
    task, gpu, paths, carry = SETUPS[name]
    recs = records(paths)
    fmts = methods(task, recs)
    train, test = dynsim.split(recs, fmts)
    if not train or not test:  # too few items for both halves (a smoke run's handful): nothing to fit or to run
        return [], None
    profs = {"own": profiles(train, task)}
    if carry:  # the T4's profile as is, and rescaled by a self-calibration on this setup's fit half (kvnet.controller)
        c_task, _, c_paths, _ = SETUPS[carry]
        c_recs = records(c_paths)
        t4 = profiles(dynsim.split(c_recs, [f for f in fmts if any(r["fmt"] == f for r in c_recs)])[0], c_task)
        profs["T4's"] = t4
        rows = calibration_rows(train, fmts, task)
        profs["T4's, calibrated"] = {k: ctl.calibrated(t4[k], rows)[0] for k in t4} | {"calib": rows}
    load = slowdown(gpu)
    rtt, noise = 0.002, 0.1
    meta = {"setup": name, "task": task, "gpu": gpu}
    held = dynsim.held_quality(test, fmts)
    info = {**meta, "files": list(paths), "methods": list(fmts), "held_out": len(test), "fit": len({r["item_id"] for r in train}),
            "slowdown": load, "carried_from": carry, "held_out_quality": held,
            "allowed": {p: {b: profs[p]["by_length"].allowed(b, fmts) for b in dynsim.BUDGETS} for p in profs},
            "profile_quality": {p: {f: fp.acc for f, fp in profs[p]["by_length"].fmts.items()} for p in profs}}  # fmt: skip
    out = []
    for key, sched in fixed_worlds(task, test, load).items():
        w = dynsim.World(test, sched, rtt, noise, seed=0)
        out += rows_of(meta, "fixed links", "base", f"{key[0]:g} Gbps, load {dynsim.load_str(key[1])}", w,
                       dynsim.evaluate(w, profs, fmts, ablations={"full": dynsim.ABLATIONS["full"]}, quality=held))  # fmt: skip
    for k, sched in enumerate(changing(task, load, n_random)):
        w = dynsim.World(test, sched, rtt, noise, seed=k)
        out += rows_of(meta, "changing", "base", dynsim.schedule_str(sched), w, dynsim.evaluate(w, profs, fmts, quality=held))
    for variant, over in SENSITIVITY.items() if sens else ():
        ld = over.get("load", load)
        scheds = changing(task, ld or 1.0, n_sens, seed=1000, seg_len=over.get("seg_len", (15, 40)),
                          loads=(1.0,) if ld is None else None)  # fmt: skip
        for k, sched in enumerate(scheds[1:]):  # random ones only: the first is the same in every variant
            w = dynsim.World(test, sched, over.get("rtt_s", rtt), over.get("noise", noise), seed=1000 + k)
            res = dynsim.evaluate(w, {"own": profs["own"]}, fmts, ablations={"full": dynsim.ABLATIONS["full"]}, quality=held)
            out += rows_of(meta, "sensitivity", variant, dynsim.schedule_str(sched), w, res)
    return out, info


def pct(x):
    return f"{x:+.1%}"


def agg(rows, **match):
    """Over the rows matching every key: mean and worst vs_best_fixed, mean quality_vs_best_fixed, vs_best_allowed and
    vs_told."""
    rs = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if not rs:
        return None
    x = [r["vs_best_fixed"] for r in rs]
    return {"mean": st.mean(x), "worst": max(x), "dq": st.mean(r["quality_vs_best_fixed"] for r in rs),
            "allowed": st.mean(r["vs_best_allowed"] for r in rs), "told": st.mean(r["vs_told"] for r in rs), "n": len(rs)}  # fmt: skip


def summary(rows, infos, args):
    md = ["# Simulation grid: the controller against the best single method, every setup\n",
          f"Written by `python -m kvnet.simgrid` ({args.n_random} random changing schedules + the first; {args.n_sens} per "
          "sensitivity variant); every number below is in rows.csv. The baseline for a budget is the best fixed method "
          "meeting it on the held-out items (chosen afterwards); the controller only has its fit-half profile. "
          "'vs best fixed' = the controller's total time over that method's - 1 (below 0: faster); 'quality' = its mean "
          "accuracy or F1 minus that method's (points x 100).\n",
          "## Setups\n", "| setup | held out / fit | receiver slowdown (re-prefill, answer) | held-out quality per method |",
          "|---|---|---|---|"]  # fmt: skip
    for i in infos:
        q = ", ".join(f"{f} {v:.3f}" for f, v in i["held_out_quality"].items())
        md.append(f"| {i['setup']} | {i['held_out']} / {i['fit']} | {i['slowdown'][0]:g}x, {i['slowdown'][1]:g}x | {q} |")
    md += ["\nMethods the controller may pick per budget (fit half; own profile):\n",
           f"| setup | {' | '.join(f'{b * 100:g} points' for b in dynsim.BUDGETS)} |", f"|---|{'---|' * len(dynsim.BUDGETS)}"]
    for i in infos:
        md.append(f"| {i['setup']} | {' | '.join(', '.join(i['allowed']['own'][b]) for b in dynsim.BUDGETS)} |")
    for section, what in (("fixed links", "one link and load per world (every held-out item once)"),
                          ("changing", "the first and the random changing schedules")):  # fmt: skip
        md += [f"\n## Full controller vs the best fixed method per budget: {section}\n", f"Over {what}: mean and worst of "
               "'vs best fixed', the mean quality difference to it, then the mean time over the best fixed method among those "
               "the controller's own profile allows (the same quality estimates: what choosing per message adds) and over "
               "the told policy (the same controller told the true link and load). Where the two halves disagree on which "
               "methods are within the budget (small budgets), the first two columns mostly measure that, not the choice.\n",
               f"| setup | profile | {' | '.join(f'{b * 100:g} points: vs best fixed (mean, worst) / quality / vs best allowed / vs told' for b in dynsim.BUDGETS)} |",
               f"|---|---|{'---|' * len(dynsim.BUDGETS)}"]  # fmt: skip
        for i in infos:
            for prof in i["allowed"]:
                cells = []
                for b in dynsim.BUDGETS:
                    a = agg(rows, setup=i["setup"], section=section, variant="base", profile=prof, budget=b, policy="full")
                    cells.append(f"{pct(a['mean'])}, {pct(a['worst'])} / {a['dq'] * 100:+.1f} / {pct(a['allowed'])} / {pct(a['told'])}")
                md.append(f"| {i['setup']} | {prof} | {' | '.join(cells)} |")
    names = ["full", *[k for k in dynsim.ABLATIONS if k != "full"], "static", "told", "oracle"]
    for b in dynsim.BUDGETS:
        md += [f"\n## Ablations at {b * 100:g} points (changing schedules, own profile)\n",
               "Each cell: mean time over the told policy / over the best fixed method the profile allows. Length-blind is "
               "the full controller on GSM8K (its profile is length-blind already).\n",
               f"| policy | {' | '.join(i['setup'] for i in infos)} |", f"|---|{'---|' * len(infos)}"]  # fmt: skip
        for k in names:
            cells = []
            for i in infos:
                a = agg(rows, setup=i["setup"], section="changing", variant="base", profile="own", budget=b, policy=k)
                cells.append(f"{pct(a['told'])} / {pct(a['allowed'])}")
            md.append(f"| {k} | {' | '.join(cells)} |")
    carried = [i for i in infos if i["carried_from"]]
    if carried:
        md += ["\n## Self-calibration (changing schedules, full controller)\n",
               "Mean seconds per message with the T4's profile as is, rescaled by a calibration at connect "
               "(kvnet.controller.calibrated: its fit-half documents in every allowed format) before and after paying the "
               "calibration's own time, and with the setup's own profile; the calibration's seconds; and what calibrating "
               "saved over a whole schedule (T4's minus calibrated, before paying for it) next to what it cost.\n",
               "| setup | budget | T4's | calibrated | calibrated, paying for it | own | calibration (s) | saved over a schedule (s) |",
               "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for i in carried:
            for b in dynsim.BUDGETS:
                m = {}
                for prof in ("T4's", "T4's, calibrated", "own"):
                    rs = [r for r in rows if r["setup"] == i["setup"] and r["section"] == "changing" and r["profile"] == prof
                          and r["budget"] == b and r["policy"] == "full"]  # fmt: skip
                    m[prof] = (st.mean(r["mean_s"] for r in rs), st.mean(r["calib_s"] for r in rs),
                               st.mean(r["messages"] for r in rs))  # fmt: skip
                t4, (cal, cs, n), own = m["T4's"][0], m["T4's, calibrated"], m["own"][0]
                md.append(f"| {i['setup']} | {b * 100:g} points | {t4:.3f} | {cal - cs / n:.3f} | {cal:.3f} | {own:.3f} | "
                          f"{cs:.1f} | {(t4 - cal + cs / n) * n:.1f} |")
    if any(r["section"] == "sensitivity" for r in rows):
        md += [f"\n## Sensitivity at {PRIMARY * 100:g} points (full controller, own profile, random changing schedules)\n",
               "Each cell: mean time over the best fixed method the profile allows / over the told policy. RTT 50 ms keeps "
               "the goodputs (a real "
               "50 ms path caps one TCP stream well below them); the load variants replace the GPU's measured slowdown.\n",
               f"| variant | {' | '.join(i['setup'] for i in infos)} |", f"|---|{'---|' * len(infos)}"]  # fmt: skip
        for v in SENSITIVITY:
            cells = []
            for i in infos:
                a = agg(rows, setup=i["setup"], section="sensitivity", variant=v, budget=PRIMARY, policy="full")
                cells.append(f"{pct(a['allowed'])} / {pct(a['told'])}")
            md.append(f"| {v} | {' | '.join(cells)} |")
    return md


def split_estimate(name, n_points=64, rtt_s=0.002):
    """D (optional; estimated, not built): a split hand-off. The sender would ship the document's token ids and the cache
    of positions k..n only; the receiver re-prefills positions 0..k from the ids while the rest arrives, then joins the
    two (valid: positions k..n depend only on tokens 0..n, which both sides have). Per held-out document of n tokens the
    hand-off takes max(re-prefill(k), encode + wire + decode of positions k..n), at the best k on an n_points grid:
    re-prefill(k) is the document's measured re-prefill scaled along the profile's curve (at k over at n), the codec
    and the bytes in proportion to n - k, the wire as kvnet.dynsim.World's without noise. The sender's read and the
    answer are as measured (doc_kv's), the busy receiver at the GPU's slowdown. Perfect overlap and a free join: an upper
    bound. Rows: {load, gbps, re-read, cache, best of two (the better per document), split (mean seconds per message),
    k_frac (median k / n)}."""
    task, gpu, paths, _ = SETUPS[name]
    recs = records(paths)
    train, test = dynsim.split(recs, ("doc_text", "doc_kv"))
    curve = profiles(train, task)["by_length"].fmts["doc_text"].parts["recv_prefill"]
    wire = lambda nbytes, g: rtt_s + nbytes * 8 / (g * 1e9)  # noqa: E731
    out = []
    for load, (fp, fa) in (("idle", (1.0, 1.0)), ("busy", slowdown(gpu))):
        for g in dynsim.LADDER["longqa"]:
            t = {"re-read": [], "cache": [], "split": []}
            ks = []
            for it in test.values():
                n, kv, tx = it["n"], it["doc_kv"], it["doc_text"]
                common = kv["sender_gen"] + fa * kv["recv_answer"]
                pre, codec = fp * tx["recv_prefill"], kv["encode"] + kv["decode"]
                split = min((max(pre * ctl.poly(curve, k) / ctl.poly(curve, n) if k else 0.0,
                                 (codec + wire(kv["bytes"], g)) * (n - k) / n if k < n else 0.0), k / n)
                            for k in (n * j / n_points for j in range(n_points + 1)))  # fmt: skip
                t["re-read"].append(common + pre)
                t["cache"].append(common + codec + wire(kv["bytes"], g))
                t["split"].append(common + split[0])
                ks.append(split[1])
            best = [min(a, b) for a, b in zip(t["re-read"], t["cache"])]
            out.append({"load": load, "gbps": g, **{k: st.mean(v) for k, v in t.items()}, "best of two": st.mean(best),
                        "k_frac": st.median(ks)})  # fmt: skip
    return out


def split_summary(names):
    md = ["# Split hand-off (D): an estimate from measured parts, not built\n",
          "Written by `python -m kvnet.simgrid --split` (kvnet.simgrid.split_estimate: assumptions there). Mean seconds per "
          "held-out document: re-reading it, sending its cache, the better of the two per document, and a split hand-off "
          "at its best split point (the receiver re-prefills the first k positions while the cache of the rest arrives); "
          "'gain' = split over the better of the two - 1; k/n = the median share re-prefilled. Perfect overlap and a free "
          "join: an upper bound.\n"]  # fmt: skip
    for name in names:
        md += [f"\n## {name}\n", "| receiver | link | re-read | cache | better of the two | split | gain | k/n |",
               "|---|---|---|---|---|---|---|---|"]
        for r in split_estimate(name):
            md.append(f"| {r['load']} | {r['gbps']:g} Gbps | {r['re-read']:.2f} | {r['cache']:.2f} | {r['best of two']:.2f} | "
                      f"{r['split']:.2f} | {pct(r['split'] / r['best of two'] - 1)} | {r['k_frac']:.2f} |")
    return md


def main():
    p = argparse.ArgumentParser(description="the controller simulated over every measured setup (kvnet.dynsim)")
    p.add_argument("--setups", nargs="+", default=None, help=f"default: every setup ({', '.join(SETUPS)}); --ext: every ext one")
    p.add_argument("--ext", action="store_true", help="the ext run's document setups (ext_setups); default out results/ext/sim_ext")
    p.add_argument("--pair", nargs="+", default=None, help="with --ext: NAME=DIR per pulled pair (default: EXT's)")
    p.add_argument("--n_random", type=int, default=20, help="random changing schedules (after the task's first)")
    p.add_argument("--n_sens", type=int, default=10, help="random schedules per sensitivity variant (0: no sensitivity)")
    p.add_argument("--out", default=None, help="default results/ext/sim; with --split results/ext/split")
    p.add_argument("--split", action="store_true", help="only the split hand-off estimate (D) for the document setups")
    args = p.parse_args()
    roots = {n: f"{d}/a" for n, d in (s.split("=", 1) for s in args.pair)} if args.pair else EXT
    ext = ext_setups(roots) if args.ext else {}
    SETUPS.update(ext)
    if args.ext and not ext:
        p.error(f"--ext: no ext run pulled (none of {', '.join(f'{r}/extlq_bw0.jsonl' for r in roots.values())})")
    args.setups = args.setups or list(ext or SETUPS)
    if bad := [n for n in args.setups if n not in SETUPS]:
        p.error(f"unknown setups {bad}; known: {list(SETUPS)}")
    out = Path(args.out or ("results/ext/split" if args.split else "results/ext/sim_ext" if args.ext else "results/ext/sim"))
    out.mkdir(parents=True, exist_ok=True)
    args.out = str(out)
    if args.split:
        names = [n for n in args.setups if SETUPS[n][0] == "longqa"]
        (out / "split.md").write_text("\n".join(split_summary(names)) + "\n")
        print(f"wrote {out}/split.md ({len(names)} setups)")
        return
    rows, infos = [], []
    for name in args.setups:
        t0 = time.perf_counter()
        r, info = run_setup(name, args.n_random, args.n_sens, sens=args.n_sens > 0)
        if info is None:
            print(f"{name}: skipped, too few items for a fitted and a held-out half", flush=True)
            continue
        rows += r
        infos.append(info)
        print(f"{name}: {len(r)} rows, {time.perf_counter() - t0:.0f} s", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.md").write_text("\n".join(summary(rows, infos, args)) + "\n")
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    commit = git("rev-parse", "HEAD") + (" + uncommitted kvnet/ changes" if git("status", "--porcelain", "kvnet") else "")
    inputs = sorted({p for i in infos for p in i["files"]} | {p for i in infos for x in LOADED[i["gpu"]] for p in x})
    meta = {"commit": commit, "args": vars(args), "budgets": dynsim.BUDGETS, "full": dynsim.FULL, "ablations": dynsim.ABLATIONS,
            "sensitivity": SENSITIVITY, "setups": infos, "inputs": {p: ctl.file_sha256(p) for p in inputs}}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"wrote {out}/rows.csv ({len(rows)} rows), summary.md, meta.json")


if __name__ == "__main__":
    main()
