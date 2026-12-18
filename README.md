# Transport Cache or Re-read Text?

CS 2430 final project · Soham Gupta, Dhruv Patel, Yash Ravipati

Two machines run the same language model. The sender has already processed a document. It can send token IDs and let the receiver read it again, or send the model's cached keys and values (KV cache) so the receiver can start answering immediately. The cache saves GPU work but costs more bytes. The controller chooses a format per document using the estimated link speed, receiver load, and answer quality.

The [results directory](results/) holds raw runs, reference tables, and local paper outputs.

## Where the architecture comes from

[LatentMAS](third_party/LatentMAS) supplies the Planner, Critic, Refiner and Judger roles and their reasoning methods. We kept the upstream model code pinned so we could compare answers with the original system. Our code splits the pipeline at the Judger hand-off: the first three roles run on one host and the Judger on another. For document QA we use the same split between a reader and an answerer.

We implemented the [two-host hand-off](kvnet/agent.py), [cache formats](kvnet/codec.py), [low-copy TCP transport](kvnet/fastkv.py), and [per-message controller](kvnet/controller.py). Sending token IDs and sending the corresponding full cache lets us measure the cost of recomputing the same context. The sender measures transfer time through the receiver's acknowledgment so the two host clocks need no synchronization.

## Reproduce the whole paper on a laptop

From the repository root, run:

```bash
scripts/reproduce-paper
```

Open `results/paper/` for **figure1.png through figure9.png** and **table1.csv**, numbered to match the submission. Figure 1 redraws the architecture. Figures 2 and 5 use the raw experiment logs. Figures 3, 4, 6, 7 and Table 1 use the archived final analysis summary. Figures 8 and 9 use the saved live comparisons and simulation results. Plots use the repository’s chart styling. This command requires uv and downloads plotting dependencies on its first run.

The [paper figure index](#paper-figure-index) explains each output. To use freshly recomputed intermediate results, supply `--summary PATH/summary.md --extension DIR`; the extension directory must contain `live/live.csv`, `sim/rows.csv`, and `sim_ext/rows.csv`. See [Rebuild the analysis from raw runs](#rebuild-the-analysis-from-raw-runs).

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

![Paper Figure 5. Live controller and fixed methods across six network and load conditions.](results/archive/ext/ext_run_all_pairs/figures/fig19_live_changing_schedule.png)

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
| Fig. 2 | GSM8K latency versus bandwidth on T4 at 2 ms RTT | [Latency calculation](kvnet/analyze/paper.py) from the compute and link measurements. |
| Fig. 3 | Link speed at which sending the cache beats re-reading, by GPU, model and context length | [Break-even data](results/archive/data/fig02_breakeven_across_gpus.csv). |
| Fig. 4 | Cache time divided by re-read time on long documents | [Document measurements](results/archive/data/fig04_long_docs_cache_vs_reread.csv). Below one favors cache. |
| Table 1 | How removing the Critic prompt changes template copying and GSM8K accuracy | [Six formats](results/archive/data/fig01_causal_template_copying.csv) and [paired wins, losses and adjusted p-values](results/archive/analysis/summary.md#causal-test-does-the-critics-prompt-make-the-judger-copy-its-template-200-items-qwen3-17b). |
| Fig. 5 | Live controller versus fixed methods as bandwidth and receiver load change | `scripts/reproduce-figure5`. The [three extension plans](scripts/session.sh) specify the actual measurement settings in their `docs_dynamic` steps. |
| Fig. 6 | Measured cache hand-off speedup on each GPU pair | [Hand-off measurements](results/archive/data/fig03_measured_handoff_speedup.csv). Above one favors cache. |
| Fig. 7 | GSM8K accuracy over three draws, with 95% intervals, for 1.7B and 8B models | [Three-draw results](results/archive/data/fig11_gsm8k_three_draws_by_model.csv). |
| Fig. 8 | Live controller time versus the best eligible fixed method on fixed links | [Live comparisons](results/archive/ext/ext_run_all_pairs/data/fig12_live_controller_vs_best_method.csv). |
| Fig. 9 | Cost of disabling individual controller features in simulation | [Ablations](results/archive/ext/ext_run_all_pairs/data/fig14_ablations.csv). |

## Rebuild the analysis from raw runs

Run these from the repository root with uv installed. Outputs go in a separate local directory so the committed reference data stays available for comparison.

```bash
OUT=results/rebuilt/final scripts/analyze_final.sh
OUT=results/rebuilt/ext RESTORE=0 scripts/analyze_ext.sh
uv run python -m kvnet.simgrid --out results/rebuilt/ext/sim
scripts/reproduce-paper --summary results/rebuilt/final/summary.md --extension results/rebuilt/ext
```

The first command analyzes the original GPU measurements. The second analyzes the extension runs, including the live comparisons and extension simulation grid. The third rebuilds the simulation grid for the original setups. The last renders the figures and Table 1. See the [experiment guide](docs/experiments.md) for collecting fresh GPU measurements.

## Other paper results

- **Cache transfer versus re-reading.** The break-even model predicted the faster method in all 12 tested comparisons. On long documents, sending the full cache preserved all 4,644 paired answers. [Final analysis tables](results/archive/analysis/summary.md)
- **GSM8K is a different workload.** Agents can exchange written reasoning or latent model state. With Qwen3-1.7B on T4, dropping the Critic's prompt span raised accuracy from 81% to 90% on the single-draw comparison. The same-size random-span control reached 83%. [Causal comparison](results/archive/data/fig01_causal_template_copying.csv)
- **Historical correction.** The older 18% busy-T4 result compared runs with different delivered bandwidth. Figure 5 uses the later measurements with corrected link shaping. The earlier T4 fixed-cache run delivered about 2 Gbps while the controller run delivered about 4 Gbps. That difference accounts for the apparent 18% gain. [Measured link rates](results/ext/live/final_links.csv) · [Busy-receiver comparison](results/ext/live/final_busy.csv)

## Headline results

GSM8K, Qwen3-1.7B on the T4 pair, 200 questions (items 101–300; one draw; medians). "Beats text above" is the link speed
above which the format's end-to-end time is lower than text's.

| format | what crosses the network | accuracy | message | compute per question | beats text above |
|---|---|---|---|---|---|
| `text` | agents' written reasoning | 0.86 | < 0.01 MB | 64.2 s | – |
| `kv_full` | full KV cache | 0.81 | 61.8 MB | 17.8 s | 10.3 Mbps |
| `kv_int8` | KV quantized to 8 bit | 0.80 | 31.4 MB | 19.0 s | 5.3 Mbps |
| `kv_int4` | KV quantized to 4 bit | 0.59 | 17.4 MB | 19.3 s | 3.0 Mbps |
| `kv_topk` | 25% most-attended positions | 0.86 | 15.5 MB | 22.4 s | 2.9 Mbps |
| `kv_latent_only` | final agent's latent thoughts only | 0.86 | **1.6 MB** | 26.9 s | **0.4 Mbps** |
| `kv_drop_critic` | full KV minus the Critic's prompt | **0.90** | 40.3 MB | (same generation) | |
| `kv_drop_prompts` | full KV minus every agent's prompt | 0.89 | 3.9 MB | (same generation) | |


1. **Sending the cache vs recomputing it is a race between the network and the receiver's GPU.** A break-even model
   built from local timings, `G*(n) = 8(B - 4n) / (t_prefill(n) - t_floor(n))`, predicted the measured cross-machine
   winner on **12 of 12** points across three GPUs. With Qwen3-1.7B the cache needs 7.3–8.1 Gbps on a T4 for contexts
   up to 4k tokens (3.4 Gbps at 16k), but 32–410 Gbps on an L40S. Measured across machines, sending the cache was
   1.5–3.9× faster than recomputing on the T4, 0.63–1.12× on the L4 and 0.30–0.49× on the L40S beyond 256 tokens,
   even though the L40S pair had the fastest link.
2. **Against text on GSM8K, most of the latent hand-off's gain is the reasoning method.** Text's agents spend ~52 s
   writing out their reasoning, so the full cache beats text above 10.3 Mbps and latent-only above 0.4 Mbps. Shipping
   the *same* written reasoning as a cache or as tokens to re-read takes 106 ms vs 270 ms, at the same accuracy
   (0.85 vs 0.86).
3. **A busy receiver favors the cache.** A GPU stressor on the receiver slows re-prefill 1.84–1.91× but the low-copy
   hand-off only 1.03–1.06×, halving the T4's break-even (7.8 → 3.6 Gbps at 1k tokens).
4. **The cache is lossless on documents.** Cache and re-read gave identical answers on **4,644 of 4,644** paired
   documents (three GPUs, four models), so the choice is purely about latency. On the T4 (1.7B) the cache takes 0.79×
   the re-read time on the unshaped link (10.2 Gbps delivered), about the same at 4 Gbps and 1.38× at 2 Gbps; on the
   L40S re-reading won at every link and length.
5. **On GSM8K the full cache carries the sender's instructions.** The 1.7B Judger copies the Critic's output template
   in 94% of full-cache answers. Removing only that prompt span takes copying to 0% and accuracy from 0.81 to 0.90
   (Holm p = 0.007); size-matched random removals leave copying at 91–95%. Over three draws: text 0.875, full cache
   0.805, every prompt dropped 0.887. With Qwen3-8B only 1% of answers copy the template and every format scores
   0.95–0.96. int4 costs the 1.7B model 18.7 points.
6. **The controller is robust.** On fixed links, its final version is within 5% of the best fixed method (chosen in
   hindsight) in 41 of 49 live conditions. When the link and receiver load change mid-run it beats every fixed
   method within its quality budget: 4.3% faster than the best one on the T4, 6.4% on the L4, and level with
   re-reading on the L40S. Its profile has to match the receiver's GPU: a 22 s self-calibration at connect cuts the
   L40S penalty of the T4's profile on fast links from 4.0–6.8% to 0.6–3.7% (12.3% → 8.6% with a busy receiver).
7. **The link and the measurement method hold up.** Eight TCP streams sustained a median 14.9 (T4), 9.1 (L4) and
   18.8 Gbps (L40S) for five minutes; one stream caps at ~5 Gbps (AWS per-flow limit). Compute-pass + link-model
   predictions match real runs on shaped links within 0–3%.


> **Caveat when reading accuracy:** `text` and `kv_*` run *different reasoning* on the sender
> (written chain of thought vs LatentMAS latent steps), so the GSM8K time and accuracy gaps against text are mostly
> the reasoning method, not the network or information lost in transit. `kv_full` transfer is bit-exact
> (see the parity test), and the KV-of-text run above isolates the pure network trade-off.

## Measurement methodology

- **Low-copy transport** (`kvnet/fastkv.py`): each layer is copied from the sender's GPU into a reusable pinned
  buffer, sent straight into the receiver's buffer and copied onto its GPU, striped over 8 TCP streams (AWS caps one
  flow at ~5 Gbps) and pipelined in 4 MB chunks. At 16k tokens on a T4 this cuts encode + decode from 4.8 s to 0.6 s,
  about the cost of the PCIe copies.
- **Controller** (`kvnet/controller.py`): before the sender starts, it predicts each format's end-to-end time and
  picks the fastest one whose estimated accuracy or F1 is within a budget (5 points) of the best format's. It uses a
  profile fit on one half of the items, the other half held out (each time component as a function of context
  length, plus quality per format), an online link estimate (reset on a sharp change, re-probed when stale), an
  estimate of the receiver's load from its replies, and a short self-calibration at connect when it runs on a GPU
  other than the one it was profiled on. Each decision takes ~3.4 ms.
- **Timing never compares clocks across machines:** the receiver acks after the last byte, and
  replies with its own timings.
- **Measuring cheaply:** compute (accuracy, generation time) doesn't depend on the network, so it is
  measured once per format (compute pass). Transfer time is measured separately per bandwidth (bandwidth
  pass). `e2e = compute + transfer(bytes, bandwidth, RTT)`, which real runs on shaped links match within 0–3%. Every
  format runs on the same items, every comparison is paired, and GSM8K accuracy is repeated over three seeds.
- **Live and simulated controller runs:** live runs use held-out items (74 documents, 100 GSM8K questions per link);
  the baseline is the fastest single method within the same budget on the same items, link and load, chosen
  afterwards. Changing links and loads are also replayed in simulation (`kvnet/dynsim.py`, `kvnet/simgrid.py`) from
  measured components, for ablations over 21 schedules.

## Known limitations

- Links are emulated with `tc netem` between machines in one AWS availability zone, not a wide-area network.
- Two agents (one sender, one receiver), with the same model on both; models stop at 8B.
- At 50 ms RTT the transport is weakest: pipelining gains nothing, 8 streams reached only 2.6 Gbps against 3.9–4.7
  for one tuned stream, and the link model over-predicts striped goodput there.
- The controller's quality estimates come from 74 documents or 100 GSM8K questions; near the budget's edge the fit
  half and the held-out half can disagree on which methods qualify.
- Text vs KV on GSM8K compares written vs latent reasoning (see caveat above).
- GSM8K accuracy moves by up to 4.5 points between draws (1.7B), so only paired contrasts over three seeds
  (McNemar, Holm-adjusted) are trusted. LatentMAS samples at temperature 0.6; runs are seeded, and documents are
  answered greedily.

## Interactive controller demo

Run `uv run --no-project --with numpy==2.2.6 python -m kvnet.controller_demo` and open http://127.0.0.1:8765.
Adjust document length, quality budget, GPU calibration, or receiver load. Each send runs the production controller with simulated timing feedback. To demonstrate link recovery, send on a 2 Gbps link, change the world to 20 Gbps, then choose **Wait 31 simulated seconds & send**. A stale estimate triggers a measured-in-simulation probe before format selection.

The **Figures 3–5** section updates with the controller. In **My simulated runs**, change the initial estimates or send documents under new actual link and load conditions. Figure 3 shows the predicted full-cache and re-read times and their crossover; Figure 4 shows their ratio with recorded GPU measurements; Figure 5 adds one point per send for the controller and each fixed format. Changing the starting profile or estimates begins a new run.

Choose **Recorded paper results** to inspect the archived Qwen3-1.7B Figure 3 and Figure 4 measurements by GPU, then replay Figure 5 in six segments of 12 documents rebuilt from the six raw schedule logs. To run a second instance alongside an existing demo, append `--port 8766` to the launch command.
