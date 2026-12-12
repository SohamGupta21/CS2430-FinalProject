"""Independent cross-check of the ext T4/L4/L40S results: recompute from the raw JSONL with plain Python (no kvnet import)
and compare with results/ext/live/*.csv. Run from the repo root: python3 -I xcheck.py"""

import ast
import csv
import glob
import json
import math
import os
import random
import re
import statistics as st
from collections import Counter, defaultdict

PAIRS = {"T4": "results/ext_raw", "L4": "results/ext_raw_l4", "L40S": "results/ext_raw_l40s"}
GPU = {"T4": "Tesla T4", "L4": "NVIDIA L4", "L40S": "NVIDIA L40S"}
out = []
fails = 0


def say(s=""):
    out.append(s)


def check(ok, msg):
    global fails
    if not ok:
        fails += 1
    say(f"- {'PASS' if ok else 'FAIL'}: {msg}")


def load(p):
    rows = []
    for ln, line in enumerate(open(p), 1):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        c = r.get("controller")
        if isinstance(c, str):
            try:
                r["controller"] = ast.literal_eval(c)
            except Exception:
                r["controller"] = {"_unparsed": c}
        rows.append(r)
    return rows


def close(a, b, tol=0.006):
    return abs(a - b) <= tol * max(1.0, abs(b))


live = list(csv.DictReader(open("results/ext/live/live.csv")))

# ---------- 1. integrity of every JSONL row ----------
say("## 1. Raw-file integrity (every JSONL row, both hosts)\n")
for pair, root in PAIRS.items():
    files = sorted(glob.glob(f"{root}/[ab]/*.jsonl"))
    n_rows = bad_gpu = bad_model = bad_e2e = dup = mism = 0
    models = Counter()
    for p in files:
        name = os.path.basename(p)
        if "manifest" in name or name.startswith(("bench", "iperf")) or "stress" in name or name == "extbw.jsonl":
            continue
        rows = load(p)
        seen = set()
        for r in rows:
            n_rows += 1
            g = r.get("gpu")
            if g is not None and g != GPU[pair]:
                bad_gpu += 1
            m = r.get("model", "")
            models[m] += 1
            want8b = "8b" in name
            if m and (("8B" in m) != want8b):
                bad_model += 1
            e = r.get("t_e2e")
            if e is None or not math.isfinite(e) or e <= 0:
                if not r.get("oom"):
                    bad_e2e += 1
            key = (r.get("item_id"), r.get("fmt"), r.get("bw_mbps"), r.get("load"), r.get("lq_subset"), r.get("seg"))
            if key in seen:
                dup += 1
            seen.add(key)
            c = r.get("controller")
            if isinstance(c, dict) and "choice" in c and c["choice"] != r.get("fmt"):
                mism += 1
    say(f"**{pair}** ({len(files)} JSONL files, {n_rows} result rows; models: {dict(models)})")
    check(bad_gpu == 0, f"{pair}: every row's GPU is {GPU[pair]} ({bad_gpu} not)")
    check(bad_model == 0, f"{pair}: 8B rows only in *8b* files, 1.7B elsewhere ({bad_model} not)")
    check(bad_e2e == 0, f"{pair}: every non-OOM row has a finite positive t_e2e ({bad_e2e} not)")
    check(dup == 0, f"{pair}: no duplicate (item, method, link, load) rows within a file ({dup} found)")
    check(mism == 0, f"{pair}: every controller row ran the method it chose ({mism} did not)")
    for h in "ab":
        man = glob.glob(f"{root}/{h}/session_*_manifest.jsonl")
        for mp in man:
            for r in load(mp):
                say(f"  - manifest {h}: commit {str(r.get('git_commit') or r.get('commit'))[:7]}, uncommitted={r.get('uncommitted_changes')}")
say()

# ---------- 2. documents: controller vs best allowed fixed method ----------
say("## 2. Documents, live: recomputed from the raw rows\n")
say("Held-out quality per method = mean F1 of the idle unshaped fixed run on the controller's own documents; allowed = "
    "within the controller's acc_tol of the best; baseline = fastest allowed method on the same documents at the same "
    "link and load (notes' idle bw-0 run stands in at idle shaped links, as the analysis does).\n")
DOC_CTL = re.compile(r"^(extlqctl|extlqcal|extlqt4|extlq8bctl)_bw(\d+)_(none|prefill-loop)\.jsonl$")
VAR = {"extlqctl": "own", "extlqcal": "T4's, calibrated", "extlqt4": "T4's", "extlq8bctl": "8B, own"}
for pair, root in PAIRS.items():
    fixeds = {}
    for src in ("extlq", "extlq8b"):  # the 1.7B and the 8B fixed passes
        fx = fixeds[src] = defaultdict(dict)  # (bw, load) -> {(fmt, item): row}
        for p in glob.glob(f"{root}/a/{src}_bw*.jsonl"):
            m = re.match(rf"{src}_bw(\d+)(_prefill-loop)?\.jsonl$", os.path.basename(p))
            if not m:
                continue
            for r in load(p):
                if r["item_id"] > 0 and not r.get("oom") and not r.get("controller"):
                    fx[(int(m[1]), "prefill-loop" if m[2] else "none")][(r["fmt"], r["item_id"])] = r
    for p in sorted(glob.glob(f"{root}/a/extlq*_bw*_*.jsonl")):
        m = DOC_CTL.match(os.path.basename(p))
        if not m:
            continue
        tag, bw, ld = m[1], int(m[2]), m[3]
        fixed = fixeds["extlq8b" if tag == "extlq8bctl" else "extlq"]
        rows = [r for r in load(p) if r.get("controller") and r["item_id"] > 0 and not r.get("oom")]
        items = [r["item_id"] for r in rows]
        tol = rows[0]["controller"]["acc_tol"]
        choices = rows[0]["controller"].get("choices") or sorted({f for f, _ in fixed[(0, "none")]})
        idle0 = fixed[(0, "none")]
        q = {f: st.mean(idle0[(f, i)]["f1"] for i in items) for f in choices if all((f, i) in idle0 for i in items)}
        top = max(q.values())
        ok = [f for f in q if q[f] >= top - tol - 1e-9]

        def sec(f, i):
            r = fixed[(bw, ld)].get((f, i))
            if r is None and f == "notes" and ld == "none":
                r = idle0.get((f, i))
            return None if r is None else r["t_e2e"]

        meas = [f for f in ok if all(sec(f, i) is not None for i in items)]
        e2e = {f: st.mean(sec(f, i) for i in items) for f in meas}
        best = min(e2e, key=e2e.get)
        ctl = st.mean(r["t_e2e"] for r in rows)
        vs = sum(r["t_e2e"] for r in rows) / sum(sec(best, i) for i in items) - 1
        picks = Counter(r["fmt"] for r in rows)
        f1 = st.mean(r["f1"] for r in rows)
        ref = [x for x in live if x["pair"] == pair and x["task"] == "documents" and x["tag"] == tag
               and int(float(x["bw_mbps"])) == bw and x["load"] == ld]
        lab = f"{pair} {VAR[tag]} bw{bw} {ld}"
        if len(ref) != 1:
            check(False, f"{lab}: no single live.csv row to compare ({len(ref)})")
            continue
        x = ref[0]
        same = (close(ctl, float(x["ctl_e2e"])) and best == x["best_fixed"] and close(float(x["best_e2e"]), e2e[best])
                and abs(vs - float(x["vs_best_fixed"])) < 0.002 and int(x["n"]) == len(rows)
                and close(f1, float(x["ctl_quality"])))
        check(same, f"{lab}: n={len(rows)}, controller {ctl:.3f} s, F1 {f1:.3f}, picks {dict(picks)}; allowed {sorted(ok)}; "
                    f"best {best} {e2e[best]:.3f} s; vs best {vs:+.1%} (live.csv: {x['ctl_e2e'][:5]} s, {x['best_fixed']}, "
                    f"{float(x['vs_best_fixed']):+.1%})")
say()

# ---------- 3. GSM8K ----------
say("## 3. GSM8K, live: recomputed from the raw rows\n")
say("Live mean e2e, accuracy and picks per controller run; held-out accuracy per method = the compute pass on odd "
    "items, each method on the same items (T4: the final run's pass 101-200 plus extgsm 201-299); busy runs against "
    "the live fixed runs next to the stressor.\n")
for pair, root in PAIRS.items():
    comp = []
    srcs = [f"{root}/{h}/extgsm_{h}.jsonl" for h in "ab"]
    if pair == "T4":
        srcs = [f"results/final_raw/{h}/gsm8k_{h}.jsonl" for h in "ab"] + srcs
    for p in srcs:
        if os.path.exists(p):
            comp += [r for r in load(p) if r["item_id"] > 0 and not r.get("oom")]
    gfixed = [r for p in glob.glob(f"{root}/a/controller_extgsmfixed_bw*.jsonl") for r in load(p)
              if r["item_id"] > 0 and not r.get("oom")]
    for p in sorted(glob.glob(f"{root}/a/controller_extgsm*_bw*.jsonl")):
        name = os.path.basename(p)
        m = re.match(r"controller_(extgsm|extgsmcal|extgsmt4)_bw(\d+)(?:_(\S+))?\.jsonl$", name)
        if not m:
            continue
        tag, bw, ld = m[1], int(m[2]), m[3] or "none"
        rows = [r for r in load(p) if r.get("controller") and r["item_id"] > 0 and not r.get("oom")]
        c0 = rows[0]["controller"]
        choices = c0.get("choices") or sorted({r["fmt"] for r in comp})
        by = defaultdict(dict)
        for r in comp:
            if r["item_id"] % 2 == 1 and r["fmt"] in choices:
                by[r["fmt"]][r["item_id"]] = float(r["correct"])
        common = set.intersection(*(set(v) for v in by.values()))
        q = {f: st.mean(by[f][i] for i in common) for f in by}
        top = max(q.values())
        ok = sorted(f for f in q if q[f] >= top - c0["acc_tol"] - 1e-9)
        e2e = st.mean(r["t_e2e"] for r in rows)
        acc = st.mean(float(r["correct"]) for r in rows)
        picks = Counter(r["fmt"] for r in rows)
        ref = [x for x in live if x["pair"] == pair and x["task"] == "GSM8K" and x["tag"] == tag
               and int(float(x["bw_mbps"])) == bw and x["load"] == ld]
        x = ref[0] if len(ref) == 1 else {}
        same = x and close(e2e, float(x["live_e2e"])) and close(acc, float(x["live_quality"])) and x["allowed"].split() == [
            f for f in x["allowed"].split()] and sorted(x["allowed"].split()) == ok
        lab = f"{pair} {tag} bw{bw} {ld}"
        qs = " ".join(f"{f}:{q[f]:.3f}" for f in sorted(q, key=q.get, reverse=True))
        check(bool(same), f"{lab}: n={len(rows)}, live {e2e:.2f} s, accuracy {acc:.3f}, picks {dict(picks)}; held-out "
                          f"accuracy on {len(common)} items: {qs}; allowed {ok} (live.csv allowed: {x.get('allowed')})")
        if ld != "none":
            busy = {(r["fmt"], r["item_id"]): r for r in gfixed if r.get("load") == ld and int(r["bw_mbps"]) == bw}
            items = [r["item_id"] for r in rows]
            meas = [f for f in ok if all((f, i) in busy for i in items)]
            fe = {f: st.mean(busy[(f, i)]["t_e2e"] for i in items) for f in meas}
            if fe:
                b = min(fe, key=fe.get)
                vs = sum(r["t_e2e"] for r in rows) / sum(busy[(b, i)]["t_e2e"] for i in items) - 1
                check(b == x.get("best_fixed") and abs(vs - float(x["vs_best_fixed"])) < 0.002,
                      f"{lab} busy baseline: {b} {fe[b]:.2f} s, controller vs it {vs:+.1%} (live.csv {x.get('best_fixed')} "
                      f"{float(x['vs_best_fixed']):+.1%}); measured {sorted(fe)}")
say()

# ---------- 4. the netem fix: busy unshaped links deliver like idle ones ----------
say("## 4. Unshaped links: what the document transfers delivered (median Gbps, transfers >= 1 MB)\n")
for pair, root in PAIRS.items():
    for name in ("extlq_bw0.jsonl", "extlq_bw0_prefill-loop.jsonl", "extlqcal_bw0_prefill-loop.jsonl",
                 "extlqctl_bw0_prefill-loop.jsonl", "extlqt4_bw0_prefill-loop.jsonl"):
        p = f"{root}/a/{name}"
        if not os.path.exists(p):
            continue
        g = [8 * r["payload_bytes"] / (r["t_xfer"] - r["rtt_ms"] / 1e3) / 1e9 for r in load(p)
             if r["payload_bytes"] >= 1e6 and r["t_xfer"] > r["rtt_ms"] / 1e3]
        say(f"- {pair} {name}: median {st.median(g):.2f} Gbps over {len(g)} transfers")
say()

# ---------- 5. changing schedule ----------
say("## 5. The changing schedule: per-method mean seconds over all 72 documents\n")
dyn = list(csv.DictReader(open("results/ext/live/dynamic.csv")))
for pair, root in PAIRS.items():
    fx = [r for r in load(f"{root}/a/extlqdyn_fixed.jsonl") if r["item_id"] > 0]
    cs = [r for r in load(f"{root}/a/extlqdyn_cost.jsonl") if r["item_id"] > 0 and r.get("controller")]
    per = {f: st.mean(r["t_e2e"] for r in fx if r["fmt"] == f) for f in sorted({r["fmt"] for r in fx})}
    lv = st.mean(r["t_e2e"] for r in cs)
    allrow = [d for d in dyn if d["pair"] == pair and d["segment"] == "all"]
    ok = bool(allrow) and close(lv, float(allrow[0]["live"])) and all(close(v, float(allrow[0]["fixed:" + f])) for f, v in per.items())
    check(bool(ok), f"{pair}: controller {lv:.2f} s over {len(cs)} (F1 {st.mean(r['f1'] for r in cs):.3f}); fixed: "
                    + ", ".join(f"{f} {v:.2f}" for f, v in sorted(per.items(), key=lambda kv: kv[1]))
                    + f" (dynamic.csv live: {allrow[0]['live'][:5] if allrow else '-'})")
say()

# ---------- 6. Qwen3-8B ----------
say("## 6. Qwen3-8B, unshaped idle: per method (against eightb.csv), and the L40S's pipelined transport\n")
e8 = list(csv.DictReader(open("results/ext/live/eightb.csv")))
for pair in ("L4", "L40S"):
    r8 = [r for r in load(f"{PAIRS[pair]}/a/extlq8b_bw0.jsonl") if r["item_id"] > 0]
    for f in sorted({r["fmt"] for r in r8}):
        rs = [r for r in r8 if r["fmt"] == f and not r.get("oom")]
        e2e, f1, xf = (st.mean(r[k] for r in rs) for k in ("t_e2e", "f1", "t_xfer"))
        ref = [x for x in e8 if x["pair"] == pair and x["kind"] == "method at bw 0" and x["fmt"] == f]
        ok = len(ref) == 1 and int(ref[0]["n"]) == len(rs) and close(e2e, float(ref[0]["e2e"])) and close(f1, float(ref[0]["f1"]))
        check(ok, f"{pair} {f}: n={len(rs)}, e2e {e2e:.2f} s, F1 {f1:.3f}, transfer {xf:.2f} s, "
                  f"OOM {sum(bool(r.get('oom')) for r in r8 if r['fmt'] == f)}")
pipe = [r for r in load("results/ext_raw_l40s/a/extlq8bpipe_bw0.jsonl") if r["item_id"] > 0]
strp = {(r["fmt"], r["item_id"], r.get("lq_subset")): r for r in load("results/ext_raw_l40s/a/extlq8b_bw0.jsonl") if r["item_id"] > 0}
for f in sorted({r["fmt"] for r in pipe}):
    pr = [r for r in pipe if r["fmt"] == f and (f, r["item_id"], r.get("lq_subset")) in strp]
    pe = st.mean(r["t_e2e"] for r in pr)
    se = st.mean(strp[(f, r["item_id"], r.get("lq_subset"))]["t_e2e"] for r in pr)
    ref = [x for x in e8 if x["pair"] == "L40S" and x["kind"] == "pipelined vs striped" and x["fmt"] == f]
    ok = len(ref) == 1 and close(pe / se - 1, float(ref[0]["pipelined_over_striped_e2e"]), 0.002)
    d = [r["t_e2e"] - strp[(f, r["item_id"], r.get("lq_subset"))]["t_e2e"] for r in pr]
    rng = random.Random(0)
    bs = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(5000))
    check(ok, f"L40S pipelined vs striped {f}: n={len(pr)}, e2e {se:.2f} -> {pe:.2f} s ({pe / se - 1:+.1%}); paired "
              f"difference {st.mean(d):+.3f} s (bootstrap 95% CI {bs[125]:+.3f} to {bs[4874]:+.3f}), pipelined faster "
              f"on {sum(v < 0 for v in d)} of {len(d)}; pipeline flags {pr[0].get('pipeline')}")
say()

# ---------- 7. drift ----------
say("## 7. T4 GSM8K drift check: today's rows against the final run's (same items, same methods)\n")
then = {(r["fmt"], r["item_id"]): r for h in "ab" for r in load(f"results/final_raw/{h}/gsm8k_{h}.jsonl")}
now = [r for r in load("results/ext_raw/a/extgsmdrift_a.jsonl") if r["item_id"] > 0]
pairs_ = [(r, then[(r["fmt"], r["item_id"])]) for r in now if (r["fmt"], r["item_id"]) in then]
same = sum(a["correct"] == b["correct"] for a, b in pairs_)
check(same == len(pairs_), f"{same}/{len(pairs_)} rows graded the same as in the final run")
say()

# ---------- 8. the 26.2 encode factor ----------
say("## 8. The calibration factor doc_kv encode (L4 26.2, L40S 26.1)\n")
prof = json.load(open("results/ext_raw/a/qwen3-1.7b_t4_longqa_ext.json"))
for pair in ("L4", "L40S"):
    cal = load(f"{PAIRS[pair]}/a/extlqcal_calib.jsonl")
    for f in ("doc_kv", "doc_kv_int8"):
        pe = prof["formats"][f]["parts"]["encode"]
        obs = [(r["item_id"], r["doc_tokens"], r["t_encode"]) for r in cal if r["fmt"] == f]
        say(f"- {pair} {f}: T4 profile encode coefficients {[round(c, 6) for c in pe]}; calibration rows "
            "(item, doc tokens, t_encode s): " + ", ".join(f"({i}, {n}, {t:.4f})" for i, n, t in obs))
for pair, root in PAIRS.items():
    fx0 = [r for r in load(f"{root}/a/extlq_bw0.jsonl") if r["fmt"] == "doc_kv" and r["item_id"] > 0]
    say(f"- {pair} measured doc_kv t_encode in the fixed pass, mean {st.mean(r['t_encode'] for r in fx0) * 1e3:.2f} ms "
        f"(max {max(r['t_encode'] for r in fx0) * 1e3:.2f} ms); mean e2e {st.mean(r['t_e2e'] for r in fx0):.2f} s")
say()
say(f"**{fails} check(s) failed.**")
print("\n".join(out))
