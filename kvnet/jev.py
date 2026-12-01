"""Jev (TypeSafe System One) fidelity signal: per question, P(a lossy hand-off causes a wrong answer).

Depends only on the question text, so it's computed once per item and cached; the measured call
latency is charged to every e2e that uses it (controller overhead counted, per the proposal).
Key: $JEV_API_KEY or ~/.config/kvnet/jev_key (never in the repo).

  uv run python -m kvnet.jev --max_samples 101 --out results/jev.jsonl
"""

import argparse
import json
import os
import time
import urllib.request
from itertools import islice
from pathlib import Path

from kvnet import records

URL = "https://api.typesafe.ai/v1/systemone"
QUESTION = {
    "type": "choice",
    "instructions": "This math word problem is solved by LLM agents that hand off their reasoning to each other. "
    "Would a lossy, compressed hand-off of that reasoning likely cause a wrong final answer?",
    "criteria": {
        "full": "Many steps, many quantities, or precise arithmetic; compression would likely cause an error",
        "compressed": "Few steps and simple arithmetic; a compressed hand-off is likely fine",
    },
}


def api_key():
    return os.environ.get("JEV_API_KEY") or (Path.home() / ".config/kvnet/jev_key").read_text().strip()


def ask(question, key, model="jev-latest"):
    """Returns (P(needs full fidelity), seconds, model version)."""
    body = json.dumps({"model": model, "state": question, "questions": {"fidelity": QUESTION}}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as resp:
        out = json.load(resp)
    return out["answers"]["fidelity"]["probabilities"]["full"], time.perf_counter() - t0, out["model"]


def main():
    from kvnet import lm  # noqa: F401, I001  (puts LatentMAS on sys.path: before its `data` module)

    from data import load_gsm8k  # noqa: I001

    p = argparse.ArgumentParser()
    p.add_argument("--max_samples", type=int, default=101, help="GSM8K test items [--first, --max_samples)")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--out", default="results/jev.jsonl")
    args = p.parse_args()
    key = api_key()
    done = {r["item_id"] for r in records.read(args.out)} if Path(args.out).exists() else set()
    with records.open_append(args.out) as f:
        for i, item in islice(enumerate(load_gsm8k(split="test")), args.first, args.max_samples):
            if i in done:
                continue
            for attempt in range(5):
                try:
                    p_full, t, model = ask(item["question"], key)
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or attempt == 4:
                        raise
                    time.sleep(2**attempt)
            f.write(json.dumps({"item_id": i, "p_full": p_full, "t_jev": t, "jev_model": model}) + "\n")
            print(f"item {i:3d}  p_full={p_full:.2f}  {t * 1000:.0f} ms")


if __name__ == "__main__":
    main()
