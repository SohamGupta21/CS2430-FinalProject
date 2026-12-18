"""kvnet.analyze: results -> summary.md + figures. Run it as `python -m kvnet.analyze` (__main__.py lists the flags).

  common.py    styles, statistics and formatting shared by every section
  gsm8k.py     the GSM8K core: per-format summary, link model, latency/accuracy figures, controller replay, KV-of-text
  handoff.py   send state vs recompute: break-even, measured and pipelined hand-offs, receiver load, bandwidth
  causal.py    causal test of Critic-template copying, with the size-matched controls (per model)
  seeds.py     GSM8K accuracy over several draws (seeds): noise floor, paired differences, the controller over draws
  longqa.py    long-document QA: by length and link, the controller (replayed, simulated, live), load, drift

Torch-free: it runs on a laptop from the JSONL records alone.
"""

# The browser demo uses the schedule aggregation without the plotting dependency.
try:
    import matplotlib
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
else:
    matplotlib.use("Agg")
