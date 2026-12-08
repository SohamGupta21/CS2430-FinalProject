"""Read a smoke run (scripts/run_pairs.sh SMOKE=1): per pair, each step's duration and how the session ended, what the
health gates and doc_links said, the machines (manifest), and per results file its rows, accuracy or F1, out-of-memory
messages, answers at their token cap and what each shaped link delivered. Ends with a verdict: ready for the real run,
or what to fix first. Torch-free.

  uv run python -m kvnet.smoke results/smoke_raw results/smoke_raw_l40s
"""

import argparse
import json
import re
import statistics as st
from datetime import datetime
from pathlib import Path

from kvnet import grading, records

STEP = re.compile(r"^== (\S+): (start|done|FATAL|FAILED|failed) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")


def steps(log):
    """[(step, minutes or None, how it ended)] from a session log (the last attempt of each step)."""
    start, out = {}, {}
    for line in log.read_text().splitlines():
        m = STEP.match(line)
        if not m:
            continue
        step, what, ts = m.group(1), m.group(2), datetime.strptime(m.group(3), "%Y-%m-%dT%H:%M:%SZ")
        if what == "start":
            start[step] = ts
        elif step in start:
            out[step] = ((ts - start[step]).total_seconds() / 60, what)
    for step in start:
        out.setdefault(step, (None, "running or killed"))
    return [(s, *out[s]) for s in start]


def file_line(path):
    rows = [grading.regrade(r) for r in records.read(path) if "fmt" in r and "item_id" in r and r["item_id"] > 0]
    if not rows:
        return None
    done = [r for r in rows if not r.get("oom")]
    oom = len(rows) - len(done)
    parts = [f"{len(rows)} msgs", f"{len({r['item_id'] for r in rows})} items"]
    by = {}
    for r in done:
        by.setdefault(r["fmt"], []).append(r)
    if all(r.get("task") == "longqa" for r in done):
        parts.append("F1 " + ", ".join(f"{f} {st.mean(r['f1'] for r in rs):.2f}" for f, rs in by.items()))
        for bw in sorted({r["bw_mbps"] for r in done if r.get("bw_mbps")}):
            got = [r["payload_bytes"] * 8 / r["t_xfer"] / 1e6 for r in done if r["bw_mbps"] == bw and r["fmt"] in ("doc_kv", "doc_kv_noinstr") and r["t_xfer"] > 0]
            if got:
                parts.append(f"{bw:g} Mbps delivered {st.median(got) / bw:.0%}")
    else:
        parts.append("correct " + ", ".join(f"{f} {sum(r['correct'] for r in rs)}/{len(rs)}" for f, rs in by.items()))
    capped = [r for r in done if r.get("answer_cap") and r.get("n_answer_tokens") is not None and r["n_answer_tokens"] >= r["answer_cap"] - 2]
    if capped:
        parts.append(f"{len(capped)} answers at their token cap")
    if oom:
        parts.append(f"{oom} OUT OF MEMORY")
    return "; ".join(parts)


def main():
    p = argparse.ArgumentParser(description="read a smoke run's pulled results")
    p.add_argument("dirs", nargs="+")
    args = p.parse_args()
    problems = []
    for d in map(Path, args.dirs):
        a = d / "a"
        if not a.is_dir():
            continue
        print(f"\n== {d}")
        for log in sorted(a.glob("session_*.log")):
            print(f"{log.name}:")
            for step, minutes, how in steps(log):
                print(f"  {step:16s} {'-' if minutes is None else f'{minutes:6.1f} min'}  {how}")
                if how != "done":
                    problems.append(f"{d}: step {step} {how}")
            for line in log.read_text().splitlines():
                if line.startswith(("gate warning", "GATE", "doc_links", "PREFETCH", "prefetch: ok")) or "FATAL" in line:
                    print(f"  | {line[:160]}")
        for man in sorted(a.glob("session_*_manifest.jsonl")):
            for m in records.read(man)[-1:]:
                print(f"machines: {m.get('instance_type')} {m.get('gpu')}; torch {m.get('torch')}, commit {str(m.get('commit'))[:8]}"
                      + (" (UNCOMMITTED changes)" if m.get("uncommitted_changes") else ""))
        for f in sorted(d.glob("*/*.jsonl")):
            if f.name.startswith("session_") or ".partial-" in f.name:
                continue
            line = file_line(f)
            if line:
                print(f"  {f.relative_to(d)}: {line}")
                if "OUT OF MEMORY" in line:
                    problems.append(f"{f}: messages out of memory (see above)")
    print()
    if problems:
        print("NOT READY: fix these first (each step's log is in its pair's results), then run the smoke run again:")
        for m in problems:
            print(f"  - {m}")
    else:
        print("READY: every smoke step finished. Look over the numbers above (accuracy, F1, links, durations), then start "
              "the real run: scripts/run_pairs.sh")
    print(json.dumps({"ready": not problems, "problems": problems}))


if __name__ == "__main__":
    main()
