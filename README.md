# Transport Cache or Re-read Text?

CS 2430 final project · Soham Gupta, Dhruv Patel, Yash Ravipati

Two machines run the same language model. The sender has already processed a document. It can send token IDs and let the receiver read it again, or send the model's cached keys and values (KV cache) so the receiver can start answering immediately. The cache saves GPU work but costs more bytes. The controller chooses a format per document using the estimated link speed, receiver load, and answer quality.

Raw measurements, archived paper figures and regenerated outputs share one [results directory](results/README.md).

## Reproduce the whole paper on a laptop

From the repository root, run:

```bash
scripts/reproduce-paper
```

Open `results/paper/` for **figure1.png through figure9.png** and **table1.csv**, numbered to match the submission. Figure 1 redraws the architecture. Figures 2 and 5 use the raw experiment logs. Figures 3, 4, 6, 7 and Table 1 use the archived final analysis summary. Figures 8 and 9 use the saved live comparisons and simulation results. Plots use the repository’s chart styling. This command requires uv and downloads plotting dependencies on its first run.

The [paper figure index](#paper-figure-index) explains each output. To use freshly recomputed intermediate results, supply `--summary PATH/summary.md --extension DIR`; the extension directory must contain `live/live.csv`, `sim/rows.csv`, and `sim_ext/rows.csv`. The [final](results/archive/README.md#regenerating) and [extension](results/archive/ext/README.md#regenerating) instructions describe how to produce those inputs from the recorded runs.

## Reproduce Figure 5 alone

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
| 3–9 min | [agent.py](kvnet/agent.py) | Follow one live document: `run_sender` asks `Controller.choose` for a format, `sender_message` prepares IDs and cache, then `send_one` hands one to `Wire.send`. In `serve`, the receiver rebuilds the cache if it got IDs, calls `longqa.solve`, and sends back its answer and timings. |
| 9–14 min | [controller.py](kvnet/controller.py) | Start at `Controller.choose`. Follow `_rank_formats`: filter formats by quality, predict time for each eligible format, pick the fastest. After the reply, `Controller.observe` updates the estimates for the next document. |
| 14–20 min | [figure5.py](kvnet/analyze/figure5.py) | Follow `read_study` → `dynamic_rows` → `rank_schedule`: match the logs, average the measurements, then pick the best fixed format across the whole schedule. Compare the regenerated output to the [archive PNG](results/archive/ext/ext_run_all_pairs/figures/fig19_live_changing_schedule.png) and [CSV](results/archive/ext/ext_run_all_pairs/data/fig19_live_changing_schedule.csv). |

## Paper figure index

Use paper numbers during the review. The filenames below use experiment numbers. Figures 2–5 and Table 1 are the main evaluation. Figures 6–9 are appendix checks.

| Paper | What it shows | Reproduction evidence in this repo |
| --- | --- | --- |
| Fig. 1 | How the sender chooses a format and the receiver answers | Architecture diagram. Trace the code above. |
| Fig. 2 | GSM8K latency versus bandwidth on T4 at 2 ms RTT | [Latency curves](results/archive/analysis/figures/fig1_latency_vs_bw_rtt2.png) from the compute and link measurements. |
| Fig. 3 | Link speed at which sending the cache beats re-reading, by GPU, model and context length | [Break-even data](results/archive/data/fig02_breakeven_across_gpus.csv). |
| Fig. 4 | Cache time divided by re-read time on long documents | [Document measurements](results/archive/data/fig04_long_docs_cache_vs_reread.csv). Below one favors cache. |
| Table 1 | How removing the Critic prompt changes template copying and GSM8K accuracy | [Six formats](results/archive/data/fig01_causal_template_copying.csv) and [paired wins, losses and adjusted p-values](results/archive/analysis/summary.md#causal-test-does-the-critics-prompt-make-the-judger-copy-its-template-200-items-qwen3-17b). |
| Fig. 5 | Live controller versus fixed methods as bandwidth and receiver load change | `scripts/reproduce-figure5`. The [three extension plans](scripts/session.sh) specify the actual measurement settings in their `docs_dynamic` steps. |
| Fig. 6 | Measured cache hand-off speedup on each GPU pair | [Hand-off measurements](results/archive/data/fig03_measured_handoff_speedup.csv). Above one favors cache. |
| Fig. 7 | GSM8K accuracy over three draws, with 95% intervals, for 1.7B and 8B models | [Three-draw results](results/archive/data/fig11_gsm8k_three_draws_by_model.csv). |
| Fig. 8 | Live controller time versus the best eligible fixed method on fixed links | [Live comparisons](results/archive/ext/ext_run_all_pairs/data/fig12_live_controller_vs_best_method.csv). |
| Fig. 9 | Cost of disabling individual controller features in simulation | [Ablations](results/archive/ext/ext_run_all_pairs/data/fig14_ablations.csv). |

To rebuild from measurements, [the final analysis](scripts/analyze_final.sh) covers Figures 2–4, 6–7 and Table 1. Its [plotting instructions](results/archive/README.md#regenerating) regenerate the plotted tables from the analysis summary. For Figures 8–9, use the [extension regeneration instructions](results/archive/ext/README.md#regenerating). These paths use saved runs. The [GPU experiment guide](docs/experiments.md) covers collecting fresh measurements.

## Other paper results

- **Cache transfer versus re-reading.** The break-even model predicted the faster method in all 12 tested comparisons. On long documents, sending the full cache preserved all 4,644 paired answers. [Measurements and figures](results/archive/RESULTS.md)
- **GSM8K is a different workload.** Agents can exchange written reasoning or latent model state. With Qwen3-1.7B on T4, dropping the Critic's prompt span raised accuracy from 81% to 90% on the single-draw comparison. The same-size random-span control reached 83%. [Causal comparison](results/archive/data/fig01_causal_template_copying.csv)
- **Historical correction.** The older 18% busy-T4 result compared runs with different delivered bandwidth. Figure 5 uses the later measurements with corrected link shaping. [Measurement correction](results/archive/ext/README.md#a-correction-to-the-final-run-its-busy-unshaped-document-runs-were-capped)

For full GPU reruns, see the [experiment guide](docs/experiments.md) and [measurement scripts](scripts/README.md). The [midterm snapshot](MIDTERM.md) contains the earlier tables, repo map, and model-based loopback examples.
