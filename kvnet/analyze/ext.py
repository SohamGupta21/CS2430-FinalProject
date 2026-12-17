"""The ext runs (docs/experiments.md section 8; scripts/analyze_ext.sh runs this): the controller live over every
method on both tasks, per GPU pair, against the best single method meeting the same quality budget; the live runs
against the simulator (kvnet.dynsim) under their own conditions; the T4's profile self-calibrated against as is (L4,
L40S); Qwen3-8B (L40S: striped against pipelined; L4 when it fit); the T4's GSM8K drift check; the changing schedule.
Torch-free, from the pulled JSONL alone.

  uv run python -m kvnet.analyze.ext --pair T4=results/ext_raw L4=results/ext_raw_l4 L40S=results/ext_raw_l40s \\
      --final results/final_raw --out results/ext/live

Writes summary.md and one CSV per section (live.csv, sim_agreement.csv, calibration.csv, eightb.csv, drift.csv,
dynamic.csv; final_links.csv and final_busy.csv: what the final run's unshaped document links delivered, and how much
of its busy unshaped live gap that explains): every number in summary.md is in one of them.

The baseline (as kvnet.simgrid's): the fastest fixed method among those whose held-out quality (mean F1 or accuracy
over every held-out item the fixed runs measured, each method on the same items) is within the controller's budget
(its --acc_tol) of the best method's, chosen afterwards on the controller's own items at the same link and receiver
load: a baseline that knows what the controller can only estimate. Documents: the fixed runs are live runs of every
method at that link and load (notes, ~1 KB, only at bw 0: its bw-0 row stands in at every idle link; never loaded).
GSM8K idle: the replay of the compute pass (every method on the same questions) over the pair's bandwidth-pass link
model, and the controller's picks replayed the same way (like for like; its live e2e is shown too); GSM8K busy: the
fixed methods run live next to the stressor (controller_extgsmfixed), against the controller's live run.
"""

import argparse
import csv
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

import numpy as np

from kvnet import controller as ctl
from kvnet import dynsim
from kvnet.analyze.common import boot_idx, compute_s, gpu_short, link_name, pct95, section, short
from kvnet.analyze.longqa import measured_slowdown

VARIANT = {"extlqctl": "own", "extgsm": "own", "extlq8bctl": "own", "extlqcal": "T4's, calibrated",
           "extgsmcal": "T4's, calibrated", "extlqt4": "T4's", "extgsmt4": "T4's"}  # fmt: skip
DOC_FIXED = re.compile(r"^(extlq|extlq8b|exthotpot)_bw(\d+)(_prefill-loop)?\.jsonl$")
DOC_CTL = re.compile(r"^(extlqctl|extlqcal|extlqt4|extlq8bctl)_bw(\d+)_(\S+)\.jsonl$")
GSM_CTL = re.compile(r"^controller_(extgsm|extgsmcal|extgsmt4)_bw(\d+)(?:_(\S+))?\.jsonl$")
GSM_FIXED = re.compile(r"^controller_extgsmfixed_bw(\d+)_(\S+)\.jsonl$")
SUBSET = {None: "MultiFieldQA", "multifieldqa_en_e": "MultiFieldQA", "hotpotqa_e": "HotpotQA"}
MIN_BYTES = 1e6  # transfers that size the delivered goodput (smaller ones are mostly the RTT)


def rows_of(*paths):
    return ctl.load_jsonl(*[str(p) for p in paths]) if paths else []


def load_of(r):
    return r.get("load") or "none"


def quality_of(r):
    return float(r["f1"]) if "f1" in r else float(r["correct"])


def mean_ci(d):
    """mean and 95% bootstrap interval of per-item differences."""
    d = np.asarray(d, dtype=float)
    lo, hi = pct95(d[boot_idx(len(d))].mean(1)) if len(d) > 1 else (d.mean(), d.mean())
    return float(d.mean()), float(lo), float(hi)


def resolve(path, roots, sha=None):
    """A profile the live rows name (profiles/...): the repo's copy or the one a pair pulled (results/<name>), the first
    with the sha256 the rows recorded (a smoke run's fit has the same name), else the first there (flagged). -> (path,
    whether its sha256 is the recorded one) or (None, False)."""
    found = [p for p in [Path(path), *(Path(r) / "a" / Path(path).name for r in roots)] if p.exists()]
    match = next((p for p in found if sha is None or ctl.file_sha256(p) == sha), None)
    return (match, True) if match else (found[0], False) if found else (None, False)


class Pair:
    """One GPU pair's pulled ext results (results/ext_raw[_l4|_l40s]/{a,b}): every set the analysis reads."""

    def __init__(self, name, root, final=None):
        self.name, self.root = name, Path(root)
        a = self.root / "a"
        files = sorted(a.glob("*.jsonl")) if a.is_dir() else []
        self.doc_fixed = [r for p in files if DOC_FIXED.match(p.name) for r in rows_of(p) if not r.get("controller")]
        ctl.register_docs(self.doc_fixed)
        self.doc_ctl = {(VARIANT[m[1]], int(m[2]), m[3], m[1]): rows_of(p) for p in files if (m := DOC_CTL.match(p.name))}
        self.gsm_ctl = {(VARIANT[m[1]], int(m[2]), m[3] or "none", m[1]): rows_of(p) for p in files if (m := GSM_CTL.match(p.name))}
        self.gsm_fixed = [r for p in files if GSM_FIXED.match(p.name) for r in rows_of(p)]
        self.pipelined = rows_of(*[p for p in files if re.fullmatch(r"extlq8bpipe_bw\d+\.jsonl", p.name)])
        self.dynamic = rows_of(*[p for p in files if re.fullmatch(r"extlqdyn_(fixed|cost)\.jsonl", p.name)])
        self.drift = rows_of(a / "extgsmdrift_a.jsonl") if (a / "extgsmdrift_a.jsonl").exists() else []
        comp = [self.root / h / f"extgsm_{h}.jsonl" for h in "ab"]
        if final is not None:  # the T4: the final run's pass covers items 101-200, extgsm 201-299
            comp = [Path(final) / h / f"gsm8k_{h}.jsonl" for h in "ab"] + comp
        self.compute = [r for r in rows_of(*[p for p in comp if p.exists()]) if r["item_id"] > 0 and not r.get("oom")]
        bw = a / "extbw.jsonl"
        self.link = ctl.LinkModel(ctl.load_jsonl(str(bw))) if bw.exists() else None

    def has_data(self):
        return bool(self.doc_fixed or self.gsm_ctl or self.compute)


def doc_lookup(pair):
    """(model, subset, bw, rtt, load, fmt, item) -> fixed row (out-of-memory rows and warmups left out)."""
    return {(r["model"], r.get("lq_subset"), r["bw_mbps"], r["rtt_ms"], load_of(r), r["fmt"], r["item_id"]): r
            for r in pair.doc_fixed if r["item_id"] > 0 and not r.get("oom")}  # fmt: skip


def doc_quality(pair, model, subset, fmts):
    """Held-out F1 per method of fmts: the bw-0 idle runs on the held-out documents (fold 1), each on the same ones."""
    rs = [r for r in pair.doc_fixed if r["model"] == model and r.get("lq_subset") == subset and r["bw_mbps"] == 0
          and load_of(r) == "none" and r["item_id"] > 0 and not r.get("oom") and r["fmt"] in fmts]  # fmt: skip
    if not rs:
        return {}
    fold = ctl.record_folds(rs)
    by = {}
    for r in rs:
        if fold.get(r["item_id"]) == 1:
            by.setdefault(r["fmt"], {})[r["item_id"]] = r["f1"]
    common = set.intersection(*(set(v) for v in by.values()))
    return {f: st.mean(v[i] for i in common) for f, v in by.items()} if common else {}


def gsm_quality(pair, fmts):
    """Held-out accuracy per method of fmts: the compute pass on the odd items (the held-out half), each on the same
    ones (only fmts: the final run's pass also has controls the ext pass does not, on half the items)."""
    by = {}
    for r in pair.compute:
        if r["item_id"] % 2 == 1 and r["fmt"] in fmts:
            by.setdefault(r["fmt"], {})[r["item_id"]] = float(r["correct"])
    if not by:
        return {}
    common = set.intersection(*(set(v) for v in by.values()))
    return {f: st.mean(v[i] for i in common) for f, v in by.items()} if common else {}


def allowed(q, choices, tol):
    q = {f: q[f] for f in choices if f in q}
    top = max(q.values()) if q else None
    return [f for f in q if q[f] >= top - tol - 1e-9]


def compare(meta, live, look, allowed_fmts, ctl_s, quality, fixed_quality):
    """One condition's row of live.csv: the controller (live rows; ctl_s(row) its seconds, live or replayed) against the
    fastest allowed fixed method (look(fmt, item) -> seconds or None) on the items every measured allowed method has."""
    items = [r["item_id"] for r in live]
    measured = [f for f in allowed_fmts if any(look(f, i) is not None for i in items)]
    paired = [r for r in live if all(look(f, r["item_id"]) is not None for f in measured)]
    out = {**meta, "n": len(live), "picks": " ".join(f"{f}:{c}" for f, c in Counter(r["fmt"] for r in live).most_common()),
           "live_e2e": st.mean(r["t_e2e"] for r in live), "live_quality": st.mean(quality_of(r) for r in live),
           "allowed": " ".join(allowed_fmts), "not_measured_here": " ".join(f for f in allowed_fmts if f not in measured),
           "n_paired": len(paired)}  # fmt: skip
    if not paired or not measured:
        return out
    ids = [r["item_id"] for r in paired]
    e2e = {f: st.mean(look(f, i) for i in ids) for f in measured}
    best = min(e2e, key=e2e.get)
    c = [ctl_s(r) for r in paired]
    d = [x - look(best, i) for x, i in zip(c, ids)]
    m, lo, hi = mean_ci(d)
    return out | {"ctl_e2e": st.mean(c), "best_fixed": best, "best_e2e": e2e[best], "gap_s": m, "gap_lo": lo, "gap_hi": hi,
                  "vs_best_fixed": sum(c) / sum(look(best, i) for i in ids) - 1,
                  "ctl_quality": st.mean(quality_of(r) for r in paired), "best_quality": st.mean(fixed_quality(best, i) for i in ids),
                  "oracle_e2e": st.mean(min(look(f, i) for f in measured) for i in ids),
                  "per_method": " ".join(f"{f}:{e2e[f]:.2f}" for f in sorted(e2e, key=e2e.get))}  # fmt: skip


def controller_rows(rows):
    return [r for r in rows if r.get("controller") and r["item_id"] > 0 and not r.get("oom")]


def calib_of(rows):
    return next((r["controller"]["calibration"] for r in rows if (r.get("controller") or {}).get("calibration")), None)


def live_docs(pair):
    """live.csv rows for the document controllers: per (variant, model, dataset, link, load)."""
    look = doc_lookup(pair)
    out = []
    for (variant, bw, load, tag), rows in sorted(pair.doc_ctl.items()):
        live = controller_rows(rows)
        if not live:
            continue
        r0 = live[0]
        model, subset, rtt = r0["model"], r0.get("lq_subset"), r0["rtt_ms"]
        c = r0["controller"]
        choices = c.get("choices") or sorted({r["fmt"] for r in pair.doc_fixed})
        q = doc_quality(pair, model, subset, choices)
        ok = allowed(q, choices, c["acc_tol"])

        def seconds(f, i, model=model, subset=subset, bw=bw, rtt=rtt, load=load):
            r = look.get((model, subset, bw, rtt, load, f, i))
            if r is None and f == "notes" and load == "none":  # ~1 KB: its bw-0 run stands in at every idle link
                r = look.get((model, subset, 0, rtt, "none", f, i))
            return None if r is None else r["t_e2e"]

        def fixed_q(f, i, model=model, subset=subset, rtt=rtt):
            return look[(model, subset, 0, rtt, "none", f, i)]["f1"] if (model, subset, 0, rtt, "none", f, i) in look else float("nan")

        meta = {"pair": pair.name, "task": "documents", "model": short(model), "dataset": SUBSET.get(subset, subset), "variant": variant,
                "tag": tag, "bw_mbps": bw, "rtt_ms": rtt, "load": load, "budget": c["acc_tol"], "oom": sum(bool(r.get("oom")) for r in rows),
                "calibration_reused": (calib_of(rows) or {}).get("reused")}  # fmt: skip
        fixed = [r for r in pair.doc_fixed if (r["model"], r.get("lq_subset"), r["bw_mbps"], r["rtt_ms"], load_of(r)) == (model, subset, bw, rtt, load)]
        meta |= {"ctl_gbps": goodput_gbps(live, rtt / 1e3), "fixed_gbps": goodput_gbps(fixed, rtt / 1e3)}
        out.append(compare(meta, live, seconds, ok, lambda r: r["t_e2e"], q, fixed_q))
    return out


def live_gsm(pair):
    """live.csv rows for the GSM8K controllers: idle against the replay, busy against the live fixed runs."""
    comp = {(r["fmt"], r["item_id"]): r for r in pair.compute}
    busy = {(r["fmt"], r["item_id"], r["bw_mbps"], load_of(r)): r for r in pair.gsm_fixed if r["item_id"] > 0 and not r.get("oom")}
    out = []
    for (variant, bw, load, tag), rows in sorted(pair.gsm_ctl.items()):
        live = controller_rows(rows)
        if not live:
            continue
        c, rtt = live[0]["controller"], live[0]["rtt_ms"]
        choices = c.get("choices") or sorted({r["fmt"] for r in pair.compute})
        q = gsm_quality(pair, choices)
        ok = allowed(q, choices, c["acc_tol"])
        meta = {"pair": pair.name, "task": "GSM8K", "model": short(live[0]["model"]), "dataset": "GSM8K", "variant": variant, "tag": tag,
                "bw_mbps": bw, "rtt_ms": rtt, "load": load, "budget": c["acc_tol"], "oom": sum(bool(r.get("oom")) for r in rows),
                "calibration_reused": (calib_of(rows) or {}).get("reused")}  # fmt: skip
        meta["ctl_gbps"] = goodput_gbps(live, rtt / 1e3)
        if load == "none":
            if pair.link is None or (bw, rtt) not in pair.link.fit:
                out.append(meta | {"n": len(live), "note": "no bandwidth-pass fit at this link: no replay"})
                continue

            def replay(f, i, bw=bw, rtt=rtt):
                r = comp.get((f, i))
                return None if r is None else compute_s(r) + pair.link.t(r["payload_bytes"], bw, rtt)

            mine = [r for r in live if (r["fmt"], r["item_id"]) in comp]
            meta["fixed_gbps"] = pair.link.goodput_mbps(bw, rtt) / 1e3  # the replay's link: the bandwidth pass's fit
            row = compare(meta, mine, replay, ok, lambda r: replay(r["fmt"], r["item_id"]), q,
                          lambda f, i: float(comp[(f, i)]["correct"]))  # fmt: skip
            row["n"], row["live_e2e"] = len(live), st.mean(r["t_e2e"] for r in live)  # every live row, replayed or not
            out.append(row | {"ctl_seconds": "replayed picks"})
        else:
            meta["fixed_gbps"] = goodput_gbps([r for r in busy.values() if (r["bw_mbps"], load_of(r)) == (bw, load)], rtt / 1e3)

            def measured(f, i, bw=bw, load=load):
                r = busy.get((f, i, bw, load))
                return None if r is None else r["t_e2e"]

            out.append(compare(meta, live, measured, ok, lambda r: r["t_e2e"], q,
                               lambda f, i, bw=bw, load=load: float(busy[(f, i, bw, load)]["correct"])) | {"ctl_seconds": "live"})  # fmt: skip
    return out


def goodput_gbps(rows, rtt_s):
    """What the link delivered, from transfers of at least MIN_BYTES: median bytes / (t_xfer - RTT), Gbps."""
    g = [r["payload_bytes"] * 8 / (r["t_xfer"] - rtt_s) / 1e9 for r in rows
         if r.get("payload_bytes", 0) >= MIN_BYTES and r.get("t_xfer", 0) > rtt_s]  # fmt: skip
    return st.median(g) if g else None


def sim_one(pair, task, live, recs, roots, slowdown, gbps=None):
    """The simulator under one live run's conditions: the same items in the same order, the link it delivered, the
    GPU's measured receiver slowdown when busy, the profile the run used (rescaled by its calibration's factors when it
    calibrated); the full controller (kvnet.dynsim.FULL) and each allowed method fixed. gbps: the link (GSM8K: the
    bandwidth-pass model's, as its replay; documents: what the run's own transfers delivered). A dict or a note."""
    c, r0 = live[0]["controller"], live[0]
    ref = c.get("profile") or {}
    path, same = resolve(ref["path"], roots, ref.get("sha256")) if ref.get("path") else (None, False)
    if path is None:
        return {"note": f"profile {ref.get('path')} not found"}
    prof = ctl.load_profile(path)[0]
    cal = c.get("calibration")
    if cal and cal.get("factors"):
        prof = ctl.scaled(prof, cal["factors"])
    choices = c.get("choices") or sorted(prof.fmts)
    fmts = [f for f in choices if any(r["fmt"] == f for r in recs)]
    _, test = dynsim.split(recs, fmts)
    items = [r["item_id"] for r in live if r["item_id"] in test]
    if len(items) < 2:
        return {"note": "too few of its items measured in every method"}
    rtt_s = r0["rtt_ms"] / 1e3
    g = gbps or goodput_gbps(live, rtt_s) or goodput_gbps([r for r in recs if r["bw_mbps"] == r0["bw_mbps"]], rtt_s)
    g = g or (r0["bw_mbps"] / 1e3 if r0["bw_mbps"] else None)
    if not g:
        return {"note": "no transfer sized the link"}
    load = 1.0 if load_of(r0) == "none" else slowdown
    if load is None:
        return {"note": "no measured slowdown for the busy receiver"}
    w = dynsim.World({i: test[i] for i in set(items)}, [(len(items), g, load)], rtt_s, noise=0.0, seed=0)
    w.items = items
    rows, t_conn = dynsim.run(w, prof, **dynsim.FULL, choices=fmts, acc_tol=c["acc_tol"])
    fixed = {f: sum(w.cost(f, j)[0] for j in range(len(items))) for f in fmts}
    held = dynsim.held_quality(test, fmts)
    ok = [f for f in fmts if held[f] >= max(held.values()) - c["acc_tol"] - 1e-9]
    best = min(ok, key=fixed.get)
    by_item = {r["item_id"]: r["fmt"] for r in live}
    total = sum(r["t_e2e"] for r in rows) + t_conn
    return {"sim_gbps": g, "sim_load": dynsim.load_str(load), "n_sim": len(items), "sim_e2e": total / len(items),
            "sim_best_fixed": best, "sim_vs_best_fixed": total / fixed[best] - 1,
            "pick_agreement": st.mean(by_item[r["item"]] == r["fmt"] for r in rows),
            "sim_picks": " ".join(f"{f}:{n}" for f, n in Counter(r["fmt"] for r in rows).most_common()),
            "profile_used": str(path) + ("" if same else " (NOT the sha256 the run recorded)")}  # fmt: skip


def sim_agreement(pairs, live_rows):
    """sim_agreement.csv: every live condition, the simulator's prediction next to what the run measured."""
    roots = [p.root for p in pairs]
    out = []
    for pair in pairs:
        doc_recs = [r for r in pair.doc_fixed if load_of(r) == "none" and r["item_id"] > 0 and not r.get("oom")]
        loaded = [r for r in pair.doc_fixed if load_of(r) != "none" and r["item_id"] > 0 and not r.get("oom")]
        sets = [(k, rows, "documents") for k, rows in pair.doc_ctl.items()] + [(k, rows, "GSM8K") for k, rows in pair.gsm_ctl.items()]
        for (variant, bw, load, tag), rows, task in sorted(sets, key=lambda x: (x[2], x[0])):
            live = controller_rows(rows)
            if not live:
                continue
            model = live[0]["model"]
            if task == "documents":
                recs = [r for r in doc_recs if r["model"] == model and r.get("lq_subset") == live[0].get("lq_subset")]
                slow = measured_slowdown([r for r in recs], [r for r in loaded if r["model"] == model])
            else:
                recs = pair.compute
                slow = measured_slowdown([r for r in doc_recs if "1.7B" in r["model"]], [r for r in loaded if "1.7B" in r["model"]])
            rtt = live[0]["rtt_ms"]
            g = None
            if task == "GSM8K" and pair.link is not None and (bw, rtt) in pair.link.fit:  # as the replay baseline's link
                g = pair.link.goodput_mbps(bw, rtt) / 1e3
            res = sim_one(pair, task, live, recs, roots, slow, g) if recs else {"note": "no fixed runs to simulate from"}
            lr = next((x for x in live_rows if (x["pair"], x["tag"], x["bw_mbps"], x["load"]) == (pair.name, tag, bw, load)), {})
            meta = {"pair": pair.name, "task": task, "model": short(model), "variant": variant, "tag": tag, "bw_mbps": bw,
                    "load": load, "n_live": len(live), "live_e2e": st.mean(r["t_e2e"] for r in live),
                    "live_vs_best_fixed": lr.get("vs_best_fixed"), "live_best_fixed": lr.get("best_fixed")}  # fmt: skip
            if "sim_e2e" in res:
                res["live_over_sim"] = meta["live_e2e"] / res["sim_e2e"] - 1
            out.append(meta | res)
    return out


def calibration_rows(pairs, live_rows):
    """calibration.csv: per pair and task, the calibration record (items, formats, cost, factors) and, per condition,
    the calibrated and the as-is T4 profile against the best fixed method."""
    out = []
    for pair in pairs:
        for task, sets in (("documents", pair.doc_ctl), ("GSM8K", pair.gsm_ctl)):
            cal = next((calib_of(rows) for (v, *_), rows in sorted(sets.items()) if v == "T4's, calibrated" and calib_of(rows)), None)
            conds = sorted({(r["bw_mbps"], r["load"]) for r in live_rows if r["pair"] == pair.name and r["task"] == task
                            and r["variant"] in ("T4's", "T4's, calibrated")})  # fmt: skip
            for bw, load in conds:
                get = lambda v, bw=bw, load=load, task=task: next((r for r in live_rows if (r["pair"], r["task"], r["variant"], r["bw_mbps"], r["load"])  # noqa: E731
                                                                  == (pair.name, task, v, bw, load)), {})  # fmt: skip
                a, b = get("T4's"), get("T4's, calibrated")
                row = {"pair": pair.name, "task": task, "bw_mbps": bw, "load": load,
                       "t4_vs_best_fixed": a.get("vs_best_fixed"), "t4_e2e": a.get("ctl_e2e"), "t4_picks": a.get("picks"),
                       "cal_vs_best_fixed": b.get("vs_best_fixed"), "cal_e2e": b.get("ctl_e2e"), "cal_picks": b.get("picks"),
                       "best_fixed": b.get("best_fixed") or a.get("best_fixed")}  # fmt: skip
                if cal:
                    row |= {"calib_items": " ".join(map(str, cal.get("items", []))), "calib_rows": cal.get("rows"),
                            "calib_t_items": cal.get("t_items"), "calib_t_wall": cal.get("t_calib"),
                            "factors": json.dumps({f: {k: round(v, 3) for k, v in d.items()} for f, d in cal.get("factors", {}).items()})}  # fmt: skip
                out.append(row)
    return out


LEN_BINS = (0, 2000, 4000, 8000, 10**9)  # document tokens: the break-even's bins (B: the cache should win from ~4k)


FINAL_LINKS = {"T4": "results/final_raw", "L4": "results/final_raw_l4", "L40S": "results/final_raw_l40s"}
FINAL_DOC = re.compile(r"^(lqfull\w*|hotpot|lqctl|lqdyn\d*)_(bw0\S*|fixed|cost)\.jsonl$")


def final_link_rows(roots):
    """final_links.csv: what the final run's unshaped (bw 0) document runs delivered: per file, controller or fixed,
    receiver load and segment (lqdyn), the median goodput of transfers of MIN_BYTES and up, and that over the pair's first
    idle unshaped run's (lqfull_bw0); and the bandwidth pass's fit at bw 0. Before PR #72 scripts/netem.sh, set to bw 0
    right after a rate cap, kept the cap: runs labeled unshaped that followed a shaped one ran at its rate."""
    out = []
    for name, root in roots.items():
        a = Path(root) / "a"
        if not a.is_dir():
            continue
        rows = []
        for p in sorted(a.glob("*.jsonl")):
            if not FINAL_DOC.match(p.name):
                continue
            groups = {}
            for r in rows_of(p):
                if r.get("bw_mbps") == 0 and r.get("item_id", 0) > 0 and not r.get("oom") and r.get("t_xfer"):
                    groups.setdefault(("controller" if r.get("controller") else "fixed", load_of(r), r.get("segment", "")), []).append(r)
            for (who, load, seg), rs in sorted(groups.items(), key=str):
                big = [r for r in rs if r.get("payload_bytes", 0) >= MIN_BYTES]
                if g := goodput_gbps(rs, rs[0]["rtt_ms"] / 1e3):
                    rows.append({"pair": name, "file": p.name, "who": who, "load": load, "segment": seg, "n": len(big), "delivered_gbps": g})
        ref = next((r["delivered_gbps"] for r in rows if (r["file"], r["who"], r["load"]) == ("lqfull_bw0.jsonl", "fixed", "none")), None)
        bw = a / "bw.jsonl"
        if bw.exists():
            probes = rows_of(bw)
            m = ctl.LinkModel(probes)
            for b, rtt in sorted(k for k in m.fit if k[0] == 0):
                n = sum(1 for r in probes if (r["bw_mbps"], r["rtt_ms"]) == (b, rtt))
                rows.append({"pair": name, "file": "bw.jsonl", "who": f"bandwidth pass fit, RTT {rtt:g} ms", "load": "none", "segment": "",
                             "n": n, "delivered_gbps": m.goodput_mbps(b, rtt) / 1e3})  # fmt: skip
        out += [r | {"of_idle_unshaped": r["delivered_gbps"] / ref if ref else None} for r in rows]
    return out


def final_busy_rows(roots):
    """final_busy.csv: the final run's live documents with a busy receiver, unshaped (RESULTS.md 'Documents, live'):
    the controller (lqctl_bw0_prefill-loop) and its fixed baselines (lqfull_bw0_prefill-loop) ran at different caps
    (final_link_rows). Per pair: the controller's cache picks' transfer seconds against the fixed doc_kv's on the same
    documents, and that difference spread over every message of the run (how much of the live gap the links explain)."""
    out = []
    for name, root in roots.items():
        a = Path(root) / "a"
        fx_p, lc_p = a / "lqfull_bw0_prefill-loop.jsonl", a / "lqctl_bw0_prefill-loop.jsonl"
        if not (fx_p.exists() and lc_p.exists()):
            continue
        fx = {r["item_id"]: r for r in rows_of(fx_p) if r["fmt"] == "doc_kv" and r["item_id"] > 0 and not r.get("oom")}
        lc = controller_rows(rows_of(lc_p))
        kv = [r for r in lc if r["fmt"] == "doc_kv" and r["item_id"] in fx]
        if not kv:
            continue
        c, f = st.mean(r["t_xfer"] for r in kv), st.mean(fx[r["item_id"]]["t_xfer"] for r in kv)
        out.append({"pair": name, "messages": len(lc), "cache_picks": len(kv), "ctl_xfer_s": c, "fixed_doc_kv_xfer_s": f,
                    "xfer_diff_per_message_s": (f - c) * len(kv) / len(lc), "ctl_gbps": goodput_gbps(lc, 0.002),
                    "fixed_gbps": goodput_gbps(list(fx.values()), 0.002)})  # fmt: skip
    return out


def len_bin(n):
    i = next(i for i in range(len(LEN_BINS) - 1) if n < LEN_BINS[i + 1])
    return f"{LEN_BINS[i] // 1000}k+" if LEN_BINS[i + 1] == 10**9 else f"{LEN_BINS[i] // 1000}-{LEN_BINS[i + 1] // 1000}k"


def eightb_rows(pairs):
    """eightb.csv: Qwen3-8B per GPU at bw 0 (every method: e2e, F1, out-of-memory share); per link, the goodput each
    method's transfers reached (MIN_BYTES and up: B's striped transport against the 9-11.5 Gbps of the final run) and
    the cache (doc_kv) against re-reading (doc_text) per document length (the break-even: the cache wins from ~4k tokens
    on the L40S, by the formula); on the L40S, the striped (PIPELINE=off) against the pipelined transport on the same
    documents."""
    out = []
    for pair in pairs:
        idle = [r for r in pair.doc_fixed if "8B" in r["model"] and load_of(r) == "none" and r["item_id"] > 0 and not r.get("oom")]
        for bw in sorted({r["bw_mbps"] for r in idle}):
            at = [r for r in idle if r["bw_mbps"] == bw]
            for f in sorted({r["fmt"] for r in at}):
                g = goodput_gbps([r for r in at if r["fmt"] == f], at[0]["rtt_ms"] / 1e3)
                if g is not None:
                    out.append({"pair": pair.name, "kind": "goodput", "bw_mbps": bw, "fmt": f, "gbps": g,
                                "stripes": Counter(r.get("stripes") for r in at if r["fmt"] == f).most_common(1)[0][0]})  # fmt: skip
            by = {(r["fmt"], r["item_id"]): r for r in at}
            ids = [i for f, i in by if f == "doc_text" and ("doc_kv", i) in by]
            for b in dict.fromkeys(len_bin(by[("doc_text", i)]["doc_tokens"]) for i in sorted(ids, key=lambda i: by[("doc_text", i)]["doc_tokens"])):
                sel = [i for i in ids if len_bin(by[("doc_text", i)]["doc_tokens"]) == b]
                d = [by[("doc_kv", i)]["t_e2e"] - by[("doc_text", i)]["t_e2e"] for i in sel]
                m, lo, hi = mean_ci(d)
                out.append({"pair": pair.name, "kind": "cache vs re-read", "bw_mbps": bw, "len_bin": b, "n": len(sel),
                            "text_e2e": st.mean(by[("doc_text", i)]["t_e2e"] for i in sel),
                            "kv_e2e": st.mean(by[("doc_kv", i)]["t_e2e"] for i in sel), "kv_minus_text": m, "lo": lo, "hi": hi,
                            "kv_wins": st.mean(x < 0 for x in d)})  # fmt: skip
        rs = [r for r in pair.doc_fixed if "8B" in r["model"] and r["bw_mbps"] == 0 and load_of(r) == "none" and r["item_id"] > 0]
        for f in sorted({r["fmt"] for r in rs}):
            x = [r for r in rs if r["fmt"] == f]
            ok = [r for r in x if not r.get("oom")]
            out.append({"pair": pair.name, "kind": "method at bw 0", "fmt": f, "n": len(x), "oom_share": 1 - len(ok) / len(x),
                        "e2e": st.mean(r["t_e2e"] for r in ok) if ok else None, "f1": st.mean(r["f1"] for r in ok) if ok else None,
                        "xfer": st.mean(r["t_xfer"] for r in ok) if ok else None})  # fmt: skip
        striped = {(r["fmt"], r["item_id"], r["bw_mbps"]): r for r in rs if not r.get("oom")}
        for f in sorted({r["fmt"] for r in pair.pipelined}):
            pp = [r for r in pair.pipelined if r["fmt"] == f and r["item_id"] > 0 and not r.get("oom")
                  and (f, r["item_id"], r["bw_mbps"]) in striped]  # fmt: skip
            if not pp:
                continue
            s = [striped[(f, r["item_id"], r["bw_mbps"])] for r in pp]
            out.append({"pair": pair.name, "kind": "pipelined vs striped", "fmt": f, "n": len(pp),
                        "striped_xfer": st.mean(r["t_xfer"] for r in s), "pipelined_xfer": st.mean(r["t_xfer"] for r in pp),
                        "striped_e2e": st.mean(r["t_e2e"] for r in s), "pipelined_e2e": st.mean(r["t_e2e"] for r in pp),
                        "pipelined_over_striped_e2e": st.mean(r["t_e2e"] for r in pp) / st.mean(r["t_e2e"] for r in s) - 1})  # fmt: skip
    return out


def drift_rows(pair, final):
    """drift.csv: the T4's GSM8K drift check, the final run's rows of the same items and methods against today's."""
    paths = [p for p in (Path(final) / h / f"gsm8k_{h}.jsonl" for h in "ab") if p.exists()]
    old = {(r["fmt"], r["item_id"]): r for r in rows_of(*paths)}
    out = []
    for f in sorted({r["fmt"] for r in pair.drift}):
        now = [r for r in pair.drift if r["fmt"] == f and r["item_id"] > 0 and not r.get("oom") and (f, r["item_id"]) in old]
        if now:
            ratio = [compute_s(r) / compute_s(old[(f, r["item_id"])]) for r in now]
            out.append({"pair": pair.name, "fmt": f, "n": len(now), "compute_ratio_median": st.median(ratio),
                        "same_correct": st.mean(r["correct"] == old[(f, r["item_id"])]["correct"] for r in now),
                        "acc_now": st.mean(float(r["correct"]) for r in now),
                        "acc_final": st.mean(float(old[(f, r["item_id"])]["correct"]) for r in now)})  # fmt: skip
    return out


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
            row["conditions"] = f"{bw_name(bw)}, {load_of(r0)}"
        out.append(row)
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def pct(x):
    return "-" if x is None or x == "" else f"{x:+.1%}"


def bw_name(bw):
    return "unshaped" if not bw else f"{bw:g} Mbps"


def num(x, fmt=".2f"):
    return "-" if x is None or x == "" else f"{x:{fmt}}"


@section
def live_section(md, rows):
    md += ["\n## The controller live against the best single method within its budget\n",
           "Per pair, task, profile and condition: the controller's mean seconds per message (GSM8K idle: its picks replayed "
           "on the compute pass, like for like; live e2e beside it) against the fastest method whose held-out quality is "
           "within the budget of the best's, on the same items (n paired). vs best fixed = total time over that method's - 1 "
           "(below 0: the controller is faster); gap = mean seconds per message with its 95% bootstrap interval; quality = "
           "the controller's mean F1 or accuracy and the best fixed method's on those items. 'not measured' lists allowed "
           "methods without a fixed run at that condition (left out of the baseline). delivered = what the link gave the "
           "controller's transfers and the baseline's (median Gbps, transfers of 1 MB and up; GSM8K idle: the baseline's is "
           "the bandwidth pass's fit, the replay's link): the two should match.\n",
           "| pair | task | model | profile | link | receiver | n / paired | picks | controller s | best fixed (s) | vs best fixed | "
           "gap s (95% CI) | quality: controller / best | oracle s | delivered Gbps: controller / baseline | not measured |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        name = link_name(r["bw_mbps"], r["rtt_ms"])
        if r.get("note"):
            md.append(f"| {r['pair']} | {r['task']} | {r['model']} | {r['variant']} | {name} | {r['load']} | {r.get('n')} | | | | | | | | | {r['note']} |")
            continue
        best = f"{r['best_fixed']} {r['best_e2e']:.2f}" if r.get("best_fixed") else "-"
        gap = f"{r['gap_s']:+.2f} ({r['gap_lo']:+.2f} to {r['gap_hi']:+.2f})" if r.get("best_fixed") else "-"
        qual = f"{r['ctl_quality']:.3f} / {r['best_quality']:.3f}" if r.get("best_fixed") else "-"
        ctl_s = f"{num(r.get('ctl_e2e'))}" + (f" (live {r['live_e2e']:.2f})" if r.get("ctl_seconds") == "replayed picks" else "")
        md.append(f"| {r['pair']} | {r['task']} | {r['model']}{'' if r['dataset'] in ('GSM8K', 'MultiFieldQA') else ' ' + r['dataset']} | "
                  f"{r['variant']} | {name} | {r['load']} | {r['n']} / {r['n_paired']} | {r['picks']} | {ctl_s} | {best} | "
                  f"{pct(r.get('vs_best_fixed'))} | {gap} | {qual} | {num(r.get('oracle_e2e'))} | "
                  f"{num(r.get('ctl_gbps'))} / {num(r.get('fixed_gbps'))} | {r.get('not_measured_here') or '-'} |")  # fmt: skip


@section
def sim_section(md, rows):
    md += ["\n## Live against simulated, under each run's own conditions\n",
           "The simulator (kvnet.dynsim, the full controller as live) on the same items in the same order, at the goodput the "
           "run's own transfers delivered (MIN_BYTES and up), the GPU's measured receiver slowdown when busy, and the profile "
           "the run used (rescaled by its calibration's factors). live / sim = the measured mean over the simulated - 1; "
           "pick agreement = the share of messages where both picked the same method; vs best fixed: each against its own "
           "baseline (live: live.csv; sim: the fastest allowed method through the simulated world).\n",
           "| pair | task | profile | link | receiver | n | live s | sim s | live / sim | pick agreement | vs best fixed: live / sim | "
           "best fixed: live / sim | sim link, load |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        name = bw_name(r["bw_mbps"])
        if r.get("note"):
            md.append(f"| {r['pair']} | {r['task']} {r['model']} | {r['variant']} | {name} | {r['load']} | {r['n_live']} | "
                      f"{r['live_e2e']:.2f} | - | - | - | - | - | {r['note']} |")  # fmt: skip
            continue
        md.append(f"| {r['pair']} | {r['task']} {r['model']} | {r['variant']} | {name} | {r['load']} | {r['n_live']} | {r['live_e2e']:.2f} | "
                  f"{r['sim_e2e']:.2f} | {pct(r['live_over_sim'])} | {r['pick_agreement']:.0%} | {pct(r.get('live_vs_best_fixed'))} / "
                  f"{pct(r['sim_vs_best_fixed'])} | {r.get('live_best_fixed') or '-'} / {r['sim_best_fixed']} | "
                  f"{r['sim_gbps']:.2f} Gbps, {r['sim_load']}{' (profile: ' + r['profile_used'] + ')' if 'NOT' in r['profile_used'] else ''} |")  # fmt: skip


@section
def calibration_section(md, rows):
    if not rows:
        return
    md += ["\n## Calibration: the T4's profile as is against self-calibrated (L4, L40S)\n",
           "Per condition, each run against the best fixed method (live.csv). The calibration (once per session and task, at "
           "its first controller run, reused after): its items, rows, the hand-offs' seconds (t_items, what the simulator "
           "charges) and its factors (format -> part -> observed / the T4 profile's prediction).\n",
           "| pair | task | link | receiver | T4's: vs best fixed, picks | calibrated: vs best fixed, picks | best fixed |",
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        md.append(f"| {r['pair']} | {r['task']} | {bw_name(r['bw_mbps'])} | {r['load']} | "
                  f"{pct(r['t4_vs_best_fixed'])}, {r['t4_picks'] or '-'} | {pct(r['cal_vs_best_fixed'])}, {r['cal_picks'] or '-'} | "
                  f"{r['best_fixed'] or '-'} |")  # fmt: skip
    seen = set()
    md += ["", "| pair | task | items | rows | t_items s | wall s | factors |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("calib_rows") is not None and (r["pair"], r["task"]) not in seen:
            seen.add((r["pair"], r["task"]))
            md.append(f"| {r['pair']} | {r['task']} | {r['calib_items']} | {r['calib_rows']} | {num(r['calib_t_items'], '.1f')} | "
                      f"{num(r['calib_t_wall'], '.1f')} | {r['factors']} |")  # fmt: skip


@section
def eightb_section(md, rows):
    if not rows:
        return
    md += ["\n## Qwen3-8B\n", "Every method at bw 0 per GPU (out-of-memory share: messages the GPU could not fit); the "
           "goodput of each method's transfers per link (median, transfers of 1 MB and up; stripes: TCP streams); the cache "
           "(doc_kv) against re-reading (doc_text) per document length and link (mean e2e difference per document with its "
           "95% interval, below 0: the cache is faster; the share of documents where it is); then, on the L40S, the "
           "pipelined transport against the striped one (PIPELINE=off) on the same documents.\n",
           "| pair | method | n | out of memory | e2e s | F1 | transfer s |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if r["kind"] == "method at bw 0":
            md.append(f"| {r['pair']} | {r['fmt']} | {r['n']} | {r['oom_share']:.0%} | {num(r['e2e'])} | {num(r['f1'], '.3f')} | {num(r['xfer'])} |")
    gp = [r for r in rows if r["kind"] == "goodput"]
    if gp:
        md += ["", "| pair | link | method | stripes | goodput Gbps |", "|---|---|---|---|---|"]
        md += [f"| {r['pair']} | {bw_name(r['bw_mbps'])} | {r['fmt']} | {r['stripes']} | {r['gbps']:.2f} |" for r in gp]
    be = [r for r in rows if r["kind"] == "cache vs re-read"]
    if be:
        md += ["", "| pair | link | document tokens | n | re-read s | cache s | cache - re-read s (95% CI) | cache faster |",
               "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        md += [f"| {r['pair']} | {bw_name(r['bw_mbps'])} | {r['len_bin']} | {r['n']} | "
               f"{r['text_e2e']:.2f} | {r['kv_e2e']:.2f} | {r['kv_minus_text']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f}) | "
               f"{r['kv_wins']:.0%} |" for r in be]  # fmt: skip
    pp = [r for r in rows if r["kind"] == "pipelined vs striped"]
    if pp:
        md += ["", "| pair | method | n | transfer s: striped / pipelined | e2e s: striped / pipelined | pipelined vs striped |",
               "|---|---|---|---|---|---|"]  # fmt: skip
        for r in pp:
            md.append(f"| {r['pair']} | {r['fmt']} | {r['n']} | {r['striped_xfer']:.2f} / {r['pipelined_xfer']:.2f} | "
                      f"{r['striped_e2e']:.2f} / {r['pipelined_e2e']:.2f} | {pct(r['pipelined_over_striped_e2e'])} |")  # fmt: skip


@section
def drift_section(md, rows):
    if not rows:
        return
    md += ["\n## T4 GSM8K drift check\n", "The final run's rows of the same questions and methods (10 held-out questions) "
           "against today's: compute seconds today over then (median), answers graded the same, accuracy now / then.\n",
           "| method | n | compute now / then | same grade | accuracy now / then |", "|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        md.append(f"| {r['fmt']} | {r['n']} | {r['compute_ratio_median']:.2f}x | {r['same_correct']:.0%} | {r['acc_now']:.2f} / {r['acc_final']:.2f} |")


@section
def dynamic_section(md, rows):
    if not rows:
        return
    fmts = [k.removeprefix("fixed:") for k in rows[0] if k.startswith("fixed:")]
    md += ["\n## The changing schedule (documents)\n", "Per segment and in all: mean seconds per message of the live "
           "controller and of every method in the fixed pass, same documents and conditions; quality = mean F1.\n",
           f"| pair | segment | conditions | n | live s (picks) | {' | '.join(fmts)} | live F1 | {' | '.join(f + ' F1' for f in fmts)} |",
           f"|---|---|---|---|---|{'---|' * len(fmts)}---|{'---|' * len(fmts)}"]  # fmt: skip
    for r in rows:
        times = " | ".join(f"{r['fixed:' + f]:.2f}" for f in fmts)
        quals = " | ".join(f"{r['quality:' + f]:.3f}" for f in fmts)
        md.append(f"| {r['pair']} | {r['segment']} | {r.get('conditions', '-')} | {r['n']} | {r['live']:.2f} ({r['live_picks']}) | "
                  f"{times} | {r['live_quality']:.3f} | {quals} |")  # fmt: skip


@section
def final_links_section(md, rows, busy=()):
    if not rows:
        return
    md += ["\n## The final run's unshaped links: what they delivered\n",
           "Read only, from the final run's pulls: every document run at bw 0 ('unshaped'), per file, controller or fixed, "
           "receiver and segment, the median goodput of its transfers of 1 MB and up, and that over the pair's first idle "
           "unshaped run's (lqfull_bw0); the bandwidth pass's fit at bw 0 below. Before PR #72, scripts/netem.sh set to bw 0 "
           "right after a rate cap kept the cap, so an unshaped run that followed a shaped one ran at that rate (a cap's "
           "delivered rate is ~99% of it: 1.98 Gbps = 2000 Mbps).\n",
           "| pair | file | who | receiver | segment | n | delivered Gbps | of the idle unshaped run |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        md.append(f"| {r['pair']} | {r['file']} | {r['who']} | {r['load']} | {r['segment'] if r['segment'] != '' else '-'} | {r['n']} | "
                  f"{r['delivered_gbps']:.2f} | {num(r.get('of_idle_unshaped'))} |")  # fmt: skip
    if busy:
        md += ["\nThe final run's live documents with a busy receiver, unshaped (its RESULTS.md, 'Documents, live'): the "
               "controller and its fixed baselines ran at different caps. The controller's cache picks' mean transfer "
               "seconds against the fixed doc_kv's on the same documents, and that difference spread over every message of "
               "the run: the part of the live gap the links alone explain (final_busy.csv).\n",
               "| pair | cache picks / messages | delivered Gbps: controller / fixed | transfer s: controller / fixed doc_kv | "
               "difference per message (s) |", "|---|---|---|---|---|"]  # fmt: skip
        for r in busy:
            md.append(f"| {r['pair']} | {r['cache_picks']} / {r['messages']} | {num(r['ctl_gbps'])} / {num(r['fixed_gbps'])} | "
                      f"{r['ctl_xfer_s']:.2f} / {r['fixed_doc_kv_xfer_s']:.2f} | {r['xfer_diff_per_message_s']:.2f} |")  # fmt: skip


def main():
    p = argparse.ArgumentParser(description="the ext runs' analysis (docs/experiments.md section 8)")
    p.add_argument("--pair", nargs="+", required=True, help="NAME=DIR per pulled pair (T4=results/ext_raw ...)")
    p.add_argument("--final", default="results/final_raw", help="the final run's T4 pull (GSM8K items 101-200, the drift check)")
    p.add_argument("--final_links", nargs="*", default=[f"{k}={v}" for k, v in FINAL_LINKS.items()],
                   help="NAME=DIR per final-run pull whose unshaped document links to report (read only)")
    p.add_argument("--out", default="results/ext/live")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for spec in args.pair:
        name, root = spec.split("=", 1)
        if Path(root).is_dir():
            pairs.append(Pair(name, root, final=args.final if name == "T4" else None))
    pairs = [x for x in pairs if x.has_data()]
    if not pairs:
        raise SystemExit(f"no pulled ext results in {', '.join(args.pair)}")
    live = [r for x in pairs for r in (*live_docs(x), *live_gsm(x))]
    sims = sim_agreement(pairs, live)
    cal = calibration_rows([x for x in pairs if x.name != "T4"], live)
    eight = eightb_rows(pairs)
    t4 = next((x for x in pairs if x.name == "T4"), None)
    drift = drift_rows(t4, args.final) if t4 else []
    dyn = [r for x in pairs for r in dynamic_rows(x.name, x.dynamic)]
    fl = final_link_rows(dict(s.split("=", 1) for s in args.final_links))
    fb = final_busy_rows(dict(s.split("=", 1) for s in args.final_links))
    for name, rows in (("live", live), ("sim_agreement", sims), ("calibration", cal), ("eightb", eight), ("drift", drift), ("dynamic", dyn),
                       ("final_links", fl), ("final_busy", fb)):  # fmt: skip
        if rows:
            write_csv(out / f"{name}.csv", rows)
    md = ["# The ext runs: every method, both tasks, per GPU pair\n",
          f"Written by `python -m kvnet.analyze.ext` from {', '.join(f'{x.name} ({x.root})' for x in pairs)}; every number "
          f"below is in a CSV next to this file. GPUs in the rows: {', '.join(sorted({gpu_short(r.get('gpu')) for x in pairs for r in x.doc_fixed[:1] + x.compute[:1]}))}.\n"]  # fmt: skip
    live_section(md, live)
    sim_section(md, sims)
    calibration_section(md, cal)
    eightb_section(md, eight)
    drift_section(md, drift)
    dynamic_section(md, dyn)
    final_links_section(md, fl, fb)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}/summary.md and {len([1 for r in (live, sims, cal, eight, drift, dyn, fl, fb) if r])} CSVs")


if __name__ == "__main__":
    main()
