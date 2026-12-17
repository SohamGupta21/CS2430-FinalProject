# Transport Cache or Re-read Text?

CS 2430 final project · Soham Gupta, Dhruv Patel, Yash Ravipati

Two machines run the same language model. The sender has already processed a document. It can send token IDs and let the receiver read it again, or send the model's cached keys and values (KV cache) so the receiver can start answering immediately. The cache saves GPU work but costs more bytes. The controller chooses a format per document using the estimated link speed, receiver load, and answer quality.

## Reproduce paper Figure 5 on a laptop

From the repository root, with [uv](https://docs.astral.sh/uv/) on your path:

```bash
scripts/reproduce-figure5
```

This reads the six committed measurement logs from the live two-machine runs. The first invocation downloads the Python plotting dependencies. Repeat runs use the local cache. No AWS account, model weights, or GPU required. Open **`results/paper/figure5.png`** for the chart and **`results/paper/figure5.csv`** for its controller and baseline times.

Each GPU pair saw the same 72 held-out documents in six segments. Link speed and receiver load changed every 12 documents. The colored line is the live controller. Each gray line uses one format throughout. The darker baseline is the fastest fixed format whose mean answer F1 across all 72 documents is within 0.05 of the best fixed format's F1. The baseline gets to use hindsight.

| GPU pair | Controller, s/document | Best eligible fixed format | Fixed, s/document | Controller time |
| --- | ---: | --- | ---: | ---: |
| T4 | 4.721 | INT4 cache | 4.933 | 4.31% lower |
| L4 | 2.741 | Token IDs | 2.929 | 6.40% lower |
| L40S | 1.292 | Token IDs | 1.291 | 0.07% higher |

On the L40S the controller chose token IDs for 65 of 72 documents. A fast receiver makes re-reading cheap, leaving little room to improve on always sending IDs.

## Read the code in 20 minutes

| Time | Open | Follow one question |
| --- | --- | --- |
| 0–3 min | This page and the Figure 5 chart | When is moving a large cache cheaper than sending IDs and recomputing? Distinguish the fixed winner over the whole run from the winner of any one segment. |
| 3–9 min | [agent.py](kvnet/agent.py) | Start at `run_sender`. For one document, follow `sender_message` → `doc_message` → `send_one`. The sender already has IDs and a cache. Which one reaches `Wire.send`? In `serve`, the receiver rebuilds the cache for token IDs and calls `longqa.solve` for document QA (`judge` handles GSM8K). The row returned by `send_one` records bytes, timing, chosen format and answer score. |
| 9–14 min | [controller.py](kvnet/controller.py) | Read `choose_cost`, then `Controller.choose` and `Controller.observe`. The profile predicts time and quality by format. The controller filters by quality, picks the lowest predicted time, then updates its estimates using the completed hand-off. |
| 14–20 min | [figure5.py](kvnet/analyze/figure5.py) → [dynamic_rows](kvnet/analyze/ext.py) → [plot_schedule](final_results/ext/make_figures.py) | The command reads `extlqdyn_cost.jsonl` and `extlqdyn_fixed.jsonl` for each GPU pair, drops the warm-up, matches documents and conditions, averages measured end-to-end seconds, then draws the three panels. The [archived plot and baseline data](final_results/ext/ext_run_all_pairs/) list this as `fig19_live_changing_schedule`. |

## Other paper results

- **Cache transfer versus re-reading.** The break-even model predicted the faster method in all 12 tested comparisons. On long documents, sending the full cache preserved all 4,644 paired answers. [Measurements and figures](final_results/RESULTS.md)
- **GSM8K is a different workload.** Agents can exchange written reasoning or latent model state. With Qwen3-1.7B on T4, dropping the Critic's prompt span raised accuracy from 81% to 90% on the single-draw comparison. The same-size random-span control reached 83%. [Causal comparison](final_results/data/fig01_causal_template_copying.csv)
- **Historical correction.** The older 18% busy-T4 result compared runs with different delivered bandwidth. Figure 5 uses the later measurements with corrected link shaping. [Measurement correction](final_results/ext/README.md#a-correction-to-the-final-run-its-busy-unshaped-document-runs-were-capped)

For full GPU reruns, see the [experiment guide](docs/experiments.md) and [measurement scripts](scripts/README.md). The [midterm snapshot](MIDTERM.md) contains the earlier tables, repo map, and model-based loopback examples.
