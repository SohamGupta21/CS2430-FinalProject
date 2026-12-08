"""Check pulled results before analysis (torch-free): for each machine pair's results directory, every file its session
should have produced is there, every row parses, no row is duplicated, every format finished the same items, no time
is negative or missing, and the session recorded every step as done.

  uv run python -m kvnet.verify results/final_raw [results/final_raw_l4 results/final_raw_l40s]
  uv run python -m kvnet.verify results/ext_raw [results/ext_raw_l4 results/ext_raw_l40s]      # the ext run

The directory names the pair: results/final_raw -> t4, results/final_raw_<pair> -> <pair>, results/ext_raw -> ext_t4,
results/ext_raw_<pair> -> ext_<pair> (scripts/session.sh plans).
Exit 1 if a file is missing, a file's last row is cut off (a run that died and was not resumed), a row repeats, or a
session step is not done; a cut-off row inside a file (a killed run that resumed after it), formats that finished fewer
items and rows the receiver could not fit (oom) are warnings. Files a failed try left (<file>.partial-<time>) are
listed, not checked. scripts/analyze_final.sh runs it first.
"""

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from kvnet import records

# what each pair's session writes (scripts/session.sh), as globs per host; a glob must match at least one file
EXPECT = {
    "t4": {
        "a": ["session_t4.log", "session_t4_manifest.jsonl", "bench_final_a.jsonl", "bench_link_final.jsonl", "bench_link_final_rtt50.jsonl",
              "iperf_final_bw0_P*.json", "iperf_final_bw0_rtt50_P*.json", "gsm8k_a.jsonl", "bw.jsonl", "linkcheck*_P*.json",
              "spot_bw25.jsonl", "spot_bw1000.jsonl", "qwen3-1.7b_t4_final.json", "controller_live_bw10.jsonl",
              "controller_live_bw100.jsonl", "controller_live_bw1000.jsonl", "bench_load_a.jsonl", "stress_a.jsonl",
              "iperf_sustain_P8.json", "chain_a.jsonl", "spot_bw0.jsonl", "lqfull_bw0.jsonl", "lqfull_bw[1-9]*[0-9].jsonl",
              "lqfull_bw*_prefill-loop.jsonl", "qwen3-1.7b_t4_longqa_final.json", "lqctl_bw0_none.jsonl", "lqctl_bw[1-9]*_none.jsonl",
              "lqctl_bw*_prefill-loop.jsonl", "lqdyn_fixed.jsonl", "lqdyn_cost.jsonl", "lqdyn2_fixed.jsonl", "lqdyn2_cost.jsonl", "lqdrift_bw4000.jsonl",
              "hotpot_bw0.jsonl", "hotpot_bw[1-9]*.jsonl", "lqfull4b_bw0.jsonl", "lqfull4b_bw[1-9]*.jsonl", "lqfull06b_bw0.jsonl",
              "lqfull06b_bw[1-9]*.jsonl"],  # shaped links: the ones doc_links kept (session.sh)
        "b": ["bench_final_b.jsonl", "gsm8k_b.jsonl", "bench_load_b.jsonl", "stress_b.jsonl", "chain_b.jsonl", "lqfull_stress.jsonl",
              "lqctl_stress.jsonl"],
    },
    "l4": {
        "a": ["session_l4.log", "session_l4_manifest.jsonl", "linkcheck*_P*.json", "iperf_sustain_P8.json", "bench_final_a.jsonl",
              "bench_link_final.jsonl", "lqfull_bw0.jsonl", "lqfull_bw[1-9]*[0-9].jsonl", "lqfull_bw*_prefill-loop.jsonl",
              "lqctl_bw0_none.jsonl", "lqctl_bw[1-9]*_none.jsonl", "lqctl_bw*_prefill-loop.jsonl", "lqdrift_bw4000.jsonl"],
        "b": ["bench_final_b.jsonl", "lqfull_stress.jsonl", "lqctl_stress.jsonl"],
    },
    "l40s": {
        "a": ["session_l40s.log", "session_l40s_manifest.jsonl", "linkcheck*_P*.json", "iperf_sustain_P8.json", "bench_final_a.jsonl",
              "bench_link_final.jsonl", "gsm8k8b_a.jsonl", "lqfull_bw0.jsonl", "lqfull_bw[1-9]*[0-9].jsonl",
              "lqfull_bw*_prefill-loop.jsonl", "lqfull8b_bw0.jsonl", "lqfull8b_bw[1-9]*.jsonl", "lqctl_bw0_none.jsonl",
              "lqctl_bw[1-9]*_none.jsonl", "lqctl_bw*_prefill-loop.jsonl", "gsm8k8b_s43_a.jsonl", "gsm8k8b_s44_a.jsonl",
              "gsm8k_s43_a.jsonl", "gsm8k_s44_a.jsonl", "lqdrift_bw8000.jsonl"],  # the 1.7B model's extra draws run here too (session.sh)
        "b": ["bench_final_b.jsonl", "gsm8k8b_b.jsonl", "lqfull_stress.jsonl", "lqctl_stress.jsonl", "gsm8k8b_s43_b.jsonl",
              "gsm8k8b_s44_b.jsonl", "gsm8k_s43_b.jsonl", "gsm8k_s44_b.jsonl"],
    },
}
EXT_DOCS = ["extlink*_P*.json", "extbw.jsonl", "extlq_bw0.jsonl", "extlq_bw[1-9]*[0-9].jsonl", "extlq_bw*_prefill-loop.jsonl",
            "extlqdyn_fixed.jsonl", "extlqdyn_cost.jsonl", "extgsm_a.jsonl"]  # every ext pair (session.sh ext_*)
EXT_CAL = [f"{t}_bw{b}" for t in ("extlqcal", "extlqt4") for b in ("0_none.jsonl", "[1-9]*_none.jsonl", "*_prefill-loop.jsonl")] + [
    "extlqcal_calib.jsonl", "extgsmcal_calib.jsonl", "controller_extgsmt4_bw1000.jsonl", "controller_extgsmfixed_bw0_prefill-loop.jsonl",
    "controller_extgsmcal_bw0_prefill-loop.jsonl", *(f"controller_extgsmcal_bw{b}.jsonl" for b in (0, 10, 100, 1000))]  # L4, L40S
EXPECT |= {  # the ext run: 8B on the L4 may not fit (session.sh skips it), so only the L40S expects 8B files
    "ext_t4": {
        "a": ["session_ext_t4.log", "session_ext_t4_manifest.jsonl", *EXT_DOCS, "qwen3-1.7b_t4_longqa_ext.json", "extlqctl_bw0_none.jsonl",
              "extlqctl_bw[1-9]*_none.jsonl", "extlqctl_bw*_prefill-loop.jsonl", "extgsmdrift_a.jsonl",
              *(f"controller_extgsm_bw{b}.jsonl" for b in (0, 10, 100, 1000)), "controller_extgsm_bw0_prefill-loop.jsonl",
              "controller_extgsmfixed_bw0_prefill-loop.jsonl", "exthotpot_bw0.jsonl"],
        "b": ["extgsm_b.jsonl", "extlq_stress.jsonl", "extlqctl_stress.jsonl"],
    },
    "ext_l4": {"a": ["session_ext_l4.log", "session_ext_l4_manifest.jsonl", *EXT_DOCS, *EXT_CAL], "b": ["extgsm_b.jsonl", "extlq_stress.jsonl"]},
    "ext_l40s": {
        "a": ["session_ext_l40s.log", "session_ext_l40s_manifest.jsonl", *EXT_DOCS, *EXT_CAL, "extlq8b_bw0.jsonl", "extlq8b_bw[1-9]*.jsonl",
              "qwen3-8b_l40s_longqa_ext.json", "extlq8bpipe_bw0.jsonl", "extlq8bctl_bw0_none.jsonl", "extlq8bctl_bw[1-9]*_none.jsonl"],
        "b": ["extgsm_b.jsonl", "extlq_stress.jsonl"],
    },
}
TIMES = ("t_sender_gen", "t_encode", "t_xfer", "t_decode", "t_recv_gen", "t_e2e")  # every completed agent row has these
# items each fixed-format run should finish (item 0, the warmup, not counted): fewer is a warning (oom rows, or a run cut
# short whose formats all stopped at the same item, which the per-format check cannot see). First match wins.
PLANNED = [("extgsm_[ab].jsonl", 25), ("extlq8bpipe_bw*.jsonl", 74), ("extlq*_bw0.jsonl", 148), ("extlq*_bw*.jsonl", 74),
           ("exthotpot_bw*.jsonl", 250), ("gsm8k8b*_[ab].jsonl", 50), ("gsm8k*_[ab].jsonl", 100), ("chain_[ab].jsonl", 50), ("hotpot_bw*.jsonl", 250),
           ("lqdrift_bw*.jsonl", 19), ("lqfull*_bw*.jsonl", 148)]
MODEL_OF = [("extlq8b", "Qwen/Qwen3-8B"), ("gsm8k8b", "Qwen/Qwen3-8B"), ("lqfull8b", "Qwen/Qwen3-8B"), ("lqfull4b", "Qwen/Qwen3-4B"),
            ("lqfull06b", "Qwen/Qwen3-0.6B")]  # file name prefix -> model (everything else: Qwen/Qwen3-1.7B)


def plan_of(d):
    name = Path(d).name
    if name.startswith("ext_raw"):
        return "ext_t4" if name == "ext_raw" else "ext_" + name.removeprefix("ext_raw_")
    return "t4" if name == "final_raw" else name.removeprefix("final_raw_")


def session_steps(plan):  # the plan's step ids, from scripts/session.sh itself
    script = Path(__file__).resolve().parent.parent / "scripts" / "session.sh"
    out = subprocess.run(["bash", str(script), "plan", plan], capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{script} plan {plan} failed: {out.stderr.strip() or out.stdout.strip()}")
    return [line.split(":", 1)[0] for line in out.stdout.splitlines() if line.strip()]


def check_jsonl(p, errors, warnings):
    rows, bad = records.scan(p)
    last = max((k for k, line in enumerate(open(p), 1) if line.strip()), default=0)
    if last in bad:
        errors.append(f"{p}: the last row is cut off (line {last}): its run died mid-write and was not resumed")
    if inner := [k for k in bad if k != last]:
        warnings.append(f"{p}: {len(inner)} cut-off row(s) inside the file {inner[:5]} (a killed run that resumed; readers skip them)")
    agent = [r for r in rows if "fmt" in r and "item_id" in r]
    note = f"{len(rows)} rows"
    if agent:
        key = lambda r: (r["fmt"], r["item_id"], r.get("bw_mbps"), r.get("rtt_ms"), r.get("load"), r.get("segment"), bool(r.get("controller")))  # noqa: E731
        dups = [k for k, n in Counter(map(key, agent)).items() if n > 1]
        if dups:
            errors.append(f"{p}: {len(dups)} duplicated rows, e.g. {dups[0]}")
        oom = [r for r in agent if r.get("oom")]
        if oom:
            warnings.append(f"{p}: {len(oom)} rows the receiver could not fit (oom; analysis lists them)")
        done = [r for r in agent if not r.get("oom") and r["item_id"] > 0]
        broken = [r for r in done if any(not isinstance(r.get(t), (int, float)) or r[t] < 0 or math.isnan(r[t]) for t in TIMES)]
        if broken:
            errors.append(f"{p}: {len(broken)} rows with a missing, negative or NaN time (item {broken[0]['item_id']}, {broken[0]['fmt']})")
        per = {}
        for r in done:
            per.setdefault(r["fmt"], set()).add(r["item_id"])
        if per and not any(r.get("controller") for r in done):  # fixed-format runs: every format, the same items
            most = max(per.values(), key=len)
            short = {f: len(most - s) for f, s in per.items() if most - s}
            if short:
                warnings.append(f"{p}: formats missing items others finished: {short}")
        note += f"; {len(per)} formats x up to {max(map(len, per.values()), default=0)} items"
        planned = next((n for g, n in PLANNED if p.match(g)), None)
        if planned and per and not any(r.get("controller") for r in done) and min(map(len, per.values())) < planned:
            warnings.append(f"{p}: {min(map(len, per.values()))} items for some format, {planned} planned")
        seed = int(m.group(1)) if (m := re.search(r"_s(\d+)_[ab]\.jsonl$", p.name)) else 42  # the file name's draw
        if p.name.startswith(("gsm8k", "chain")) and (bad := {r.get("seed", 42) for r in agent} - {seed}):
            errors.append(f"{p}: rows with seed {sorted(bad)}, but the file name says {seed}")
        model = next((mdl for pre, mdl in MODEL_OF if p.name.startswith(pre)), "Qwen/Qwen3-1.7B")
        if p.name.startswith(("gsm8k", "chain", "lq", "hotpot", "spot", "controller", "ext")) and (bad := {r["model"] for r in agent} - {model}):
            errors.append(f"{p}: rows from {sorted(bad)}, but the file name says {model}")
    return note


def check_dir(d, errors, warnings):
    plan = plan_of(d)
    if plan not in EXPECT:
        errors.append(f"{d}: unknown pair '{plan}' (want final_raw[_<l4|l40s>] or ext_raw[_<l4|l40s>])")
        return
    print(f"\n== {d} (pair {plan})")
    for host, globs in EXPECT[plan].items():
        for g in globs:
            hits = sorted((Path(d) / host).glob(g))
            if not hits:
                errors.append(f"{d}/{host}: no file matches {g}")
    for p in sorted(Path(d).glob("*/*.json*")):
        if ".partial-" in p.name:
            print(f"   {p.relative_to(d)}: set aside after a failed try (not analyzed)")
        elif p.suffix == ".json":
            try:
                json.load(open(p))
            except json.JSONDecodeError as e:
                errors.append(f"{p}: does not parse ({e})")
        else:
            print(f"   {p.relative_to(d)}: {check_jsonl(p, errors, warnings)}")
    man = Path(d) / "a" / f"session_{plan}_manifest.jsonl"
    if man.exists():  # one commit per pair, committed: else rows of one pair may come from different code
        starts, _ = records.scan(man)
        if len(commits := {s.get("commit") for s in starts}) > 1:
            errors.append(f"{man}: the session ran {len(commits)} commits ({', '.join(sorted(c[:8] for c in commits if c))})")
        if any(s.get("uncommitted_changes") for s in starts):
            warnings.append(f"{man}: a start ran with uncommitted changes to tracked files")
    done_file = Path(d) / "a" / f"session_{plan}.done"
    if done_file.exists():
        done = set(done_file.read_text().split())
        missing = [s for s in session_steps(plan) if s not in done]
        if missing:
            errors.append(f"{d}: session steps not done: {', '.join(missing)}")
    else:
        warnings.append(f"{d}: no session_{plan}.done (run by hand, not by scripts/session.sh?)")


def main():
    p = argparse.ArgumentParser(description="check pulled results before analysis")
    p.add_argument("dirs", nargs="+")
    args = p.parse_args()
    errors, warnings = [], []
    for d in args.dirs:
        check_dir(d, errors, warnings)
    for w in warnings:
        print(f"warning: {w}")
    for e in errors:
        print(f"PROBLEM: {e}")
    print(f"\n{len(errors)} problem(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
