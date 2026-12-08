"""Health gates (torch-free): a step's output checked before the session goes on. Exit 0: fine (warnings printed);
exit 3 (FATAL): a major problem, and scripts/session.sh stops at once without retrying, so a broken run does not go on
collecting results nobody can use. The floors are loose on purpose: they catch a broken model, grader, link or
receiver, not a weak result (the midterm's 1.7B: text 0.89 and kv_full 0.81 on GSM8K, document F1 ~0.3-0.5).

  python -m kvnet.gate gsm8k FILE...           accuracy floors, every format on the same items, out-of-memory share
  python -m kvnet.gate docs FILE...            F1 floor, out-of-memory share, what each shaped link delivered
  python -m kvnet.gate drift DRIFT BASE        the same documents again: time ratio and identical answers
"""

import argparse
import statistics as st
import sys

from kvnet import grading, records

FATAL = 3
GSM8K_FLOOR = {"text": 0.5, "chain_text": 0.5, "kv_full": 0.3}  # accuracy, per format; controller runs: CONTROLLER_FLOOR
CONTROLLER_FLOOR = 0.3  # ~10 held-out items per link: only a broken run falls this low
F1_FLOOR = 0.1  # mean F1 of the re-read document (doc_text), else of whatever format the file has
OOM_MAX, OOM_MAX_LOADED = 0.15, 0.40  # share of messages the receiver could not fit (loaded: next to kvnet.gpu_load); a
# GPU at its limit on the longest documents (4B on a T4) is a result the analysis lists, a much larger share a broken run
ITEMS_MIN = 0.95  # every format finished at least this share of the items the most complete format finished
GOODPUT_FATAL, GOODPUT_WARN = 0.5, 0.7  # a shaped link's median cache transfer rate against its setting
DRIFT_RANGE, SAME_ANSWERS_MIN = (0.75, 1.33), 0.8  # drift check: median e2e ratio; share of identical answers
MIN_N = 10  # accuracy, F1 and out-of-memory shares are judged from this many messages up (the smoke run has a few)


def agent_rows(path):
    return [grading.regrade(r) for r in records.read(path) if "fmt" in r and "item_id" in r and r["item_id"] > 0]


def oom_check(path, rows, problems):
    if len(rows) < MIN_N:
        return
    loaded = any(r.get("load") for r in rows)
    share = st.mean(bool(r.get("oom")) for r in rows) if rows else 0.0
    limit = OOM_MAX_LOADED if loaded else OOM_MAX
    if share > limit:
        problems.append(f"{path}: the receiver could not fit {share:.0%} of messages (more than {limit:.0%})")


def items_check(path, rows, problems):  # rows: every attempt, out-of-memory ones included (oom_check judges those)
    per = {}
    for r in rows:
        per.setdefault(r["fmt"], set()).add(r["item_id"])
    if per and not any(r.get("controller") for r in rows):
        most = max(map(len, per.values()))
        if short := {f: len(s) for f, s in per.items() if len(s) < ITEMS_MIN * most}:
            problems.append(f"{path}: formats finished fewer items than the most complete one ({most}): {short}")
    return per


def check_gsm8k(path, problems, warnings):
    rows = agent_rows(path)
    if not rows:
        problems.append(f"{path}: no rows")
        return
    oom_check(path, rows, problems)
    items_check(path, rows, problems)
    done = [r for r in rows if not r.get("oom")]
    if any(r.get("controller") for r in done):
        acc = st.mean(r["correct"] for r in done) if done else 0.0
        if len(done) >= MIN_N and acc < CONTROLLER_FLOOR:
            problems.append(f"{path}: the live controller's answers are {acc:.0%} correct (floor {CONTROLLER_FLOOR:.0%})")
        return
    for f, floor in GSM8K_FLOOR.items():
        rs = [r for r in done if r["fmt"] == f]
        if len(rs) >= MIN_N and (acc := st.mean(r["correct"] for r in rs)) < floor:
            problems.append(f"{path}: {f} is {acc:.0%} correct (floor {floor:.0%}): a broken model, prompt or grader?")


def check_docs(path, problems, warnings):
    rows = agent_rows(path)
    if not rows:
        problems.append(f"{path}: no rows")
        return
    oom_check(path, rows, problems)
    items_check(path, rows, problems)
    done = [r for r in rows if not r.get("oom")]
    f = "doc_text" if any(r["fmt"] == "doc_text" for r in done) else next((r["fmt"] for r in done), None)
    fs = [r["f1"] for r in done if r["fmt"] == f]
    if len(fs) >= MIN_N and (f1 := st.mean(fs)) < F1_FLOOR:
        problems.append(f"{path}: {f}'s mean F1 is {f1:.2f} (floor {F1_FLOOR}): a broken model, prompt or scorer?")
    for bw in sorted({r["bw_mbps"] for r in done if r.get("bw_mbps")}):  # shaped links (dynamic runs: one per segment)
        got = [r["payload_bytes"] * 8 / r["t_xfer"] / 1e6 for r in done  # the whole cache: the lossy formats' smaller
               if r["bw_mbps"] == bw and r["fmt"] in ("doc_kv", "doc_kv_noinstr") and r.get("t_xfer", 0) > 0]  # payloads read lower
        if not got:
            continue
        share = st.median(got) / bw
        msg = f"{path}: at {bw:g} Mbps the cache transfers got {st.median(got) / 1e3:.2f} Gbps ({share:.0%} of the setting)"
        if share < GOODPUT_FATAL:
            problems.append(msg + ": the link no longer delivers its setting (NIC credits, netem?)")
        elif share < GOODPUT_WARN:
            warnings.append(msg)


def check_drift(drift, base, problems, warnings):
    key = lambda r: (r["fmt"], r["item_id"])  # noqa: E731
    first = {key(r): r for r in agent_rows(base) if not r.get("oom") and not r.get("controller")}
    pairs = [(first[key(r)], r) for r in agent_rows(drift) if not r.get("oom") and key(r) in first]
    if not pairs:
        problems.append(f"{drift}: no document in common with {base}")
        return
    ratio = st.median(r["t_e2e"] / b["t_e2e"] for b, r in pairs)
    same = st.mean(b["answer"] == r["answer"] for b, r in pairs)
    lo, hi = DRIFT_RANGE
    if not lo <= ratio <= hi:
        problems.append(f"{drift}: the same documents took {ratio:.2f}x as long as in {base}: the machines changed")
    if len(pairs) >= MIN_N and same < SAME_ANSWERS_MIN:  # a smoke run's few pairs: one differing answer is no evidence
        problems.append(f"{drift}: only {same:.0%} of answers match {base} (greedy decoding): different code or model?")
    print(f"drift: {len(pairs)} messages, median e2e again / first {ratio:.3f}, identical answers {same:.0%}")


def main(argv=None):
    p = argparse.ArgumentParser(description="health gates on a step's outputs (exit 3: stop the session)")
    p.add_argument("kind", choices=["gsm8k", "docs", "drift"])
    p.add_argument("files", nargs="+")
    args = p.parse_args(argv)
    problems, warnings = [], []
    if args.kind == "drift":
        if len(args.files) != 2:
            p.error("drift takes DRIFT BASE")
        check_drift(*args.files, problems, warnings)
    else:
        for path in args.files:
            (check_gsm8k if args.kind == "gsm8k" else check_docs)(path, problems, warnings)
    for w in warnings:
        print(f"gate warning: {w}")
    for m in problems:
        print(f"GATE: {m}")
    if problems:
        print(f"gate: {len(problems)} major problem(s): stopping here (exit {FATAL})")
        sys.exit(FATAL)
    print(f"gate {args.kind}: ok ({len(args.files)} file(s))")


if __name__ == "__main__":
    main()
