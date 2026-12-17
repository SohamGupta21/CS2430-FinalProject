"""Rebuild the paper's Figure 5 from the six live schedule logs."""
import json
from collections import Counter
from pathlib import Path

from matplotlib import rc_context

from final_results.ext.make_figures import plot_schedule
from kvnet.analyze.ext import dynamic_rows

PAIRS = {"T4": "ext_raw", "L4": "ext_raw_l4", "L40S": "ext_raw_l40s"}
FORMATS = {"doc_text", "doc_kv", "doc_kv_int8", "doc_kv_int4", "doc_kv_topk", "notes"}


def read_pass(directory, policy):
    path = directory / "a" / f"extlqdyn_{policy}.jsonl"
    with path.open() as source:
        records = [json.loads(line) for line in source if line.strip()]
    rows = [r for r in records if r["item_id"] > 0]  # item zero warms both machines
    for r in rows:
        if r.get("oom") or bool(r["controller"]) != (policy == "cost"):
            raise ValueError(f"{path}: incomplete or mislabeled measurement for item {r['item_id']}")
    return rows


def schedule_key(row):
    return (row["item_id"], row["lb_id"], row["segment"], row["bw_mbps"], row.get("load"))


def main():
    table = []
    for pair, directory in PAIRS.items():
        root = Path("results") / directory
        live = read_pass(root, "cost")
        fixed = read_pass(root, "fixed")
        documents = {schedule_key(r) for r in live}
        segments = Counter(r["segment"] for r in live)
        if len({r["item_id"] for r in live}) != 72 or segments != {i: 12 for i in range(6)}:
            raise ValueError(f"{pair}: expected six segments of 12 distinct live documents")
        expected = {(doc, fmt) for doc in documents for fmt in FORMATS}
        if len(fixed) != len(expected) or {(schedule_key(r), r["fmt"]) for r in fixed} != expected:
            raise ValueError(f"{pair}: fixed runs must cover all six formats on the live documents and conditions")
        table.extend(dynamic_rows(pair, live + fixed))

    output = Path("results/paper")
    output.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.family": "DejaVu Sans"}):
        differences = plot_schedule(table, "figure5", output)
    for pair, change in differences:
        direction = "slower" if change > 0 else "faster"
        print(f"{pair}: controller {abs(change):.2%} {direction} than the best eligible fixed format")


if __name__ == "__main__":
    main()
