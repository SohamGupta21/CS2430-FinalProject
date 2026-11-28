"""Check pulled results before analysis (torch-free): for each machine pair's results directory, every file its session
should have produced is there, every row parses, no row is duplicated, every format finished the same items, no time
is negative or missing, and the session recorded every step as done.

  uv run python -m kvnet.verify results/final_raw [results/final_raw_l4 results/final_raw_l40s]

The directory names the pair: results/final_raw -> t4, results/final_raw_<pair> -> <pair> (scripts/session.sh plans).
Exit 1 if a file is missing, a row does not parse or repeats, or a session step is not done; formats that finished
fewer items and rows the receiver could not fit (oom) are warnings. scripts/analyze_final.sh runs it first.
"""

import argparse
import json
import math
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
              "lqfull_bw*_prefill-loop.jsonl", "qwen3-1.7b_t4_longqa_final.json", "lqctl_bw0_none.jsonl", "lqctl_bw*_prefill-loop.jsonl",
              "lqdyn_fixed.jsonl", "lqdyn_cost.jsonl", "hotpot_bw0.jsonl", "hotpot_bw4000.jsonl", "lqfull4b_bw0.jsonl",
              "lqfull4b_bw[1-9]*.jsonl", "lqfull06b_bw0.jsonl", "lqfull06b_bw6000.jsonl"],
        "b": ["bench_final_b.jsonl", "gsm8k_b.jsonl", "bench_load_b.jsonl", "stress_b.jsonl", "chain_b.jsonl"],
    },
    "l4": {
        "a": ["session_l4.log", "session_l4_manifest.jsonl", "linkcheck*_P*.json", "iperf_sustain_P8.json", "bench_final_a.jsonl",
              "bench_link_final.jsonl", "lqfull_bw0.jsonl", "lqfull_bw[1-9]*[0-9].jsonl", "lqfull_bw*_prefill-loop.jsonl",
              "lqctl_bw0_none.jsonl", "lqctl_bw*_prefill-loop.jsonl"],
        "b": ["bench_final_b.jsonl"],
    },
    "l40s": {
        "a": ["session_l40s.log", "session_l40s_manifest.jsonl", "linkcheck*_P*.json", "iperf_sustain_P8.json", "bench_final_a.jsonl",
              "bench_link_final.jsonl", "gsm8k8b_a.jsonl", "lqfull_bw0.jsonl", "lqfull_bw[1-9]*[0-9].jsonl",
              "lqfull_bw*_prefill-loop.jsonl", "lqfull8b_bw0.jsonl", "lqfull8b_bw[1-9]*.jsonl", "lqctl_bw0_none.jsonl",
              "lqctl_bw*_prefill-loop.jsonl"],
        "b": ["bench_final_b.jsonl", "gsm8k8b_b.jsonl"],
    },
}
TIMES = ("t_sender_gen", "t_encode", "t_xfer", "t_decode", "t_recv_gen", "t_e2e")  # every completed agent row has these


def plan_of(d):
    name = Path(d).name
    return "t4" if name == "final_raw" else name.removeprefix("final_raw_")


def session_steps(plan):  # the plan's step ids, from scripts/session.sh itself
    out = subprocess.run(["bash", "scripts/session.sh", "plan", plan], capture_output=True, text=True)
    return [line.split(":", 1)[0] for line in out.stdout.splitlines() if line.strip()]


def check_jsonl(p, errors, warnings):
    rows, bad = records.scan(p)
    if bad:
        errors.append(f"{p}: {len(bad)} unparseable line(s) {bad[:5]}")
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
    return note


def check_dir(d, errors, warnings):
    plan = plan_of(d)
    if plan not in EXPECT:
        errors.append(f"{d}: unknown pair '{plan}' (want final_raw or final_raw_<l4|l40s>)")
        return
    print(f"\n== {d} (pair {plan})")
    for host, globs in EXPECT[plan].items():
        for g in globs:
            hits = sorted((Path(d) / host).glob(g))
            if not hits:
                errors.append(f"{d}/{host}: no file matches {g}")
    for p in sorted(Path(d).glob("*/*.json*")):
        if p.suffix == ".json":
            try:
                json.load(open(p))
            except json.JSONDecodeError as e:
                errors.append(f"{p}: does not parse ({e})")
        else:
            print(f"   {p.relative_to(d)}: {check_jsonl(p, errors, warnings)}")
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
