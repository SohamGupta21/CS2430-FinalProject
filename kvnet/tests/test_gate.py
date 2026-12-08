"""Health gates (kvnet.gate): broken outputs stop the session (exit 3), healthy ones pass.
  uv run python -m kvnet.tests.test_gate"""

import json
import tempfile
from pathlib import Path

from kvnet import gate


def gsm8k_rows(acc=0.9, n=40, oom=0, fmts=("text", "kv_full")):
    rows = []
    for f in fmts:
        for i in range(1, n + 1):
            ok = i <= acc * n
            rows.append({"item_id": i, "task": "gsm8k", "fmt": f, "answer": f"\\boxed{{{7 if ok else 8}}}", "gold": "7"})
    rows += [{"item_id": n + j, "task": "gsm8k", "fmt": "kv_full", "oom": True} for j in range(1, oom + 1)]
    return rows


def doc_rows(f1=0.4, bw=4000, gbps=3.9, n=30):
    out = []
    for i in range(1, n + 1):
        for f in ("doc_text", "doc_kv"):
            out.append({"item_id": i, "task": "longqa", "fmt": f, "f1": f1, "answer": f"a{i}", "bw_mbps": bw, "t_e2e": 2.0,
                        "payload_bytes": 1e8 if f == "doc_kv" else 4e4, "t_xfer": 1e8 * 8 / (gbps * 1e9) if f == "doc_kv" else 0.01})
    return out


def run(kind, *row_sets):
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for k, rows in enumerate(row_sets):
            p = Path(d) / f"f{k}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            paths.append(str(p))
        try:
            gate.main([kind, *paths])
        except SystemExit as e:
            return e.code
        return 0


def test_gsm8k():
    assert run("gsm8k", gsm8k_rows()) == 0
    assert run("gsm8k", gsm8k_rows(acc=0.2)) == gate.FATAL  # text and kv_full far below their floors
    assert run("gsm8k", gsm8k_rows(oom=20)) == gate.FATAL  # 20 of 100 messages out of memory
    short = [r for r in gsm8k_rows() if not (r["fmt"] == "kv_full" and r["item_id"] > 30)]
    assert run("gsm8k", short) == gate.FATAL  # kv_full stopped at 30 of 40 items


def test_docs():
    assert run("docs", doc_rows()) == 0
    assert run("docs", doc_rows(f1=0.02)) == gate.FATAL
    assert run("docs", doc_rows(gbps=1.5)) == gate.FATAL  # 38% of a 4 Gbps setting
    assert run("docs", doc_rows(gbps=2.5)) == 0  # 62%: a warning only
    assert run("docs", doc_rows(bw=0, gbps=9.0)) == 0  # unshaped: nothing to compare with
    rows = doc_rows()  # doc_text runs out of memory on the 3 longest of 30 documents (a T4 at its limit): not missing
    rows = [{**r, "oom": True} if r["fmt"] == "doc_text" and r["item_id"] > 27 else r for r in rows]
    assert run("docs", rows) == 0
    rows = [{**r, "oom": True} if r["fmt"] == "doc_text" and r["item_id"] > 15 else r for r in doc_rows()]
    assert run("docs", rows) == gate.FATAL  # half of doc_text out of memory: broken
    # the lossy formats ship a quarter of the bytes, so their fixed costs weigh more and their goodput reads lower:
    # not the link's fault, and not compared with the setting (the whole cache is)
    lossy = [{**r, "fmt": "doc_kv_int4", "payload_bytes": 2.8e7} for r in doc_rows() if r["fmt"] == "doc_kv"]
    assert run("docs", doc_rows() + lossy) == 0


def test_drift():
    base = doc_rows()
    assert run("drift", [{**r, "t_e2e": r["t_e2e"] * 1.05} for r in base], base) == 0
    assert run("drift", [{**r, "t_e2e": r["t_e2e"] * 1.6} for r in base], base) == gate.FATAL
    assert run("drift", [{**r, "answer": "different"} for r in base], base) == gate.FATAL
    few = doc_rows(n=2)  # a smoke run's 4 pairs: one differing answer (75%) is no evidence, not a stop
    assert run("drift", [{**r, "answer": "different"} if k == 0 else r for k, r in enumerate(few)], few) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all passed")
