# A Network-Aware Transport for KV-Cache Communication Between LLM Agents

CS2430 final project (Harvard, Prof. Minlan Yu): Dhruv Patel, Soham Gupta, Yash Ravipati.

Multi-agent LLM systems such as [LatentMAS](https://github.com/Gen-Verse/LatentMAS) can pass their
**internal state (the KV cache)** between agents instead of text. That skips re-generating and
re-reading reasoning, but a KV cache is tens of MB to GBs per message. **We put two agents on
two real machines, connect them over a shaped network, and measure when each message format wins**,
then build a controller that picks the format per message.

**Status:** final. Everything below was measured on three pairs of AWS GPU machines (`g4dn.xlarge` NVIDIA T4,
`g6.xlarge` L4, `g6e.xlarge` L40S) with Qwen3 0.6B–8B, on GSM8K test items 101–300 (none used during the midterm)
and LongBench-E long documents (148 MultiFieldQA, 250 HotpotQA). Final run:
[`final_results/RESULTS.md`](final_results/RESULTS.md) (full tables in
[`final_results/analysis/summary.md`](final_results/analysis/summary.md)). The controller on every method and both
tasks, all three pairs: [`final_results/ext/RESULTS_EXT.md`](final_results/ext/RESULTS_EXT.md). The midterm's results
(2× T4, 99 GSM8K questions) are kept in [`results/midterm/`](results/midterm/summary.md).

---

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

![Break-even link speed across GPUs](final_results/figures/fig02_breakeven_across_gpus.png)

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
7. **Jev does not help as a router.** Its "needs full fidelity" score predicts wrong answers (AUC 0.62–0.78), but
   equally for text, so it flags hard questions rather than fidelity need; routing on it beats random only at 100 Mbps.
8. **The link and the measurement method hold up.** Eight TCP streams sustained a median 14.9 (T4), 9.1 (L4) and
   18.8 Gbps (L40S) for five minutes; one stream caps at ~5 Gbps (AWS per-flow limit). Compute-pass + link-model
   predictions match real runs on shaped links within 0–3%.

![The controller under a changing link and receiver load](final_results/ext/ext_run_all_pairs/figures/fig19_live_changing_schedule.png)

> **Caveat when reading accuracy:** `text` and `kv_*` run *different reasoning* on the sender
> (written chain of thought vs LatentMAS latent steps), so the GSM8K time and accuracy gaps against text are mostly
> the reasoning method, not the network or information lost in transit. `kv_full` transfer is bit-exact
> (see the parity test), and the KV-of-text run above isolates the pure network trade-off.

---

## How it works

```
 machine a (sender)                                         machine b (receiver)
 Planner -> Critic -> Refiner                               Judger
 (LatentMAS agents, Qwen3 0.6B-8B)                          (same model)
   |  text: write reasoning (~52 s on a T4)                    ^
   |  kv_*: 30 silent latent steps (~1 s)                      |
   v                                                           |
 controller.choose(format) -> low-copy send, 8 TCP streams ==(tc netem: bandwidth, RTT)==> decode -> answer
                                                               |
 sender writes 1 JSONL record per message  <==== reply: answer + receiver timings and load
```

- **We cut LatentMAS at the agent boundary.** Upstream passes `past_key_values` between agents
  inside one process; we serialize it, ship it over TCP, and rebuild it on the other machine. LatentMAS
  itself is an unmodified git submodule, and with the full cache our networked path reproduces upstream's answers.
- **Formats** (`kvnet/codec.py`): text; full KV in native dtype; int8/int4 quantization; top-k
  attention-based eviction (with attention sinks); latent-only; and, for the causal test, the full KV minus one agent's
  prompt span or every prompt (`kv_drop_*`, with size-matched random drops as controls). Formats that drop positions
  **re-rotate kept keys (RoPE)** to contiguous positions; without that, output is gibberish (0% accuracy). On long
  documents the sender reads a 1k–16k-token document and hands over its token ids (`doc_text`, the receiver
  re-prefills), its cache (`doc_kv`, and int8/int4/top-k versions) or its own notes (`notes`).
- **KV-of-text** (`chain_*`): the sender agents write text into one shared cache, so its KV is a free
  by-product of writing. The same reasoning is shipped as token ids (`chain_text`, Judger re-prefills)
  or as the cache (`chain_kv`, `chain_kv_int8`): the pure send-state vs recompute trade-off.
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

---

## Repo map

**The system** (`kvnet/`)

| file | what |
|---|---|
| `agent.py` | the two agents: `--role sender` (Planner, Critic, Refiner) and `--role receiver` (Judger); `--policy cost` lets the controller pick the format per message |
| `codec.py` | message formats: encode/decode, quantization, top-k, RoPE re-rotation, `kv_drop_*` (causal test) |
| `transport.py` | length-prefixed TCP frames with ack-based timing (the original path, `--transport codec`) |
| `fastkv.py` | low-copy KV hand-off, the default transport: pinned buffers, optional multi-stream TCP, pipelined on CUDA |
| `controller.py` | cost-model controller: profile fit (`python -m kvnet.controller fit`), link and receiver-load estimates, the per-message choice |
| `longqa.py` | long-document QA workload (LongBench-E: single-document MultiFieldQA, multi-passage HotpotQA / 2WikiMQA): loader, prompts, F1/EM, answer confidence |
| `lm.py` | import shim for LatentMAS (Mac/CPU support, model choice) |
| `constants.py` | names shared by the torch modules and the torch-free ones (drop formats, document-length buckets) |
| `grading.py` | GSM8K grading: the boxed answer's number against gold (and LatentMAS's string match, kept alongside) |

**Measurement and analysis** (`kvnet/`)

| file | what |
|---|---|
| `bwpass.py` | transfer time vs payload size over the shaped link |
| `handoff_bench.py` | send state vs recompute per context length: local timings, or measured hand-offs across machines |
| `gpu_load.py` | GPU stressor for receiver-load runs (another Judger request in a loop) |
| `jev.py` | Jev (TypeSafe System One) fidelity signal, cached per question |
| `dynsim.py` | the controller under changing link and receiver load, simulated on measured hand-offs |
| `simgrid.py` | the simulation grid: `dynsim` over every measured task, GPU and model, offline (quality budgets, ablations, sensitivity) |
| `verify.py`, `records.py` | check pulled results before analysis; JSONL reading and appending that survive a run killed mid-write |
| `gate.py` | health gates on each step's results during the run (accuracy and F1 floors, out of memory, delivered link, drift): a major problem stops the session |
| `prefetch.py`, `smoke.py` | every download and the free disk checked at a session's start; the smoke run's report (READY or what to fix) |
| `analyze/` | results → `summary.md` + figures (`python -m kvnet.analyze`): one module per topic (GSM8K, hand-offs, causal test, draws, long documents, the controller's second run in `ext.py`) |
| `tests/` | self-checks; `scripts/selftest.sh` runs them all |

**Everything else**

| path | what |
|---|---|
| [`scripts/`](scripts/README.md) | the final session (`run_pairs.sh`, `session.sh`, `aws.sh`), one script per measurement (`measure.sh` and the rest), `analyze_final.sh` / `analyze_ext.sh` / `analyze_midterm.sh`, `selftest.sh` |
| [`docs/experiments.md`](docs/experiments.md) | how to run every experiment on AWS, where outputs go, how they are analyzed, the record format |
| [`PLAN.md`](PLAN.md) | design decisions, what changed from the proposal and why, status of the post-midterm work |
| `profiles/` | controller profiles, each fit on one fold of a pass (the other fold stays held out) |
| [`final_results/`](final_results/README.md) | the final results: digest (`RESULTS.md`), figures and the data behind each, the full analysis; `ext/` for the controller's second run |
| `results/final_raw*/`, `results/ext_raw*/` | committed raw results of the final run and the controller's second run, per GPU pair (T4, `_l4`, `_l40s`) |
| `results/aws/`, `results/midterm/` | committed raw midterm results, and the tables and figures made from them |
| `third_party/LatentMAS` | upstream LatentMAS (git submodule, unmodified) |

---

## Quickstart (laptop, no GPU needed)

Requires Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/SohamGupta21/CS2430-FinalProject
cd CS2430-FinalProject
uv sync
scripts/selftest.sh          # ~1 min: codecs, both transports, controller, its simulation (`all`: + both agents, ~4 min)

# two agents over loopback, small model (--device mps on Apple Silicon, cpu elsewhere)
uv run python -m kvnet.agent --role receiver --port 5555 --device mps --model_name Qwen/Qwen3-0.6B &
uv run python -m kvnet.agent --role sender --port 5555 --device mps --model_name Qwen/Qwen3-0.6B \
    --fmt kv_int8 --max_samples 3 --out results/demo.jsonl

# long-document QA on short documents (downloads LongBench's data.zip, 114 MB, once)
uv run python -m kvnet.agent --role receiver --port 5556 --device mps --model_name Qwen/Qwen3-0.6B &
uv run python -m kvnet.agent --role sender --port 5556 --device mps --model_name Qwen/Qwen3-0.6B --task longqa \
    --fmt doc_text doc_kv doc_kv_noinstr notes --doc_tokens 1000 2000 --max_samples 4 --out results/longqa_demo.jsonl
# the same, with the controller choosing per document (the committed profile is for Qwen3-1.7B on a T4, so on a
# laptop its load estimate rises: the receiver really is slower than profiled)
uv run python -m kvnet.agent --role sender --port 5556 --device mps --model_name Qwen/Qwen3-0.6B --task longqa \
    --policy cost --profile profiles/qwen3-1.7b_t4_longqa.json --choices doc_text doc_kv --acc_tol 1 \
    --recv_load online --reprobe_s 30 --link_jump 2 --doc_tokens 1000 2500 --max_samples 4 --out results/longqa_ctl_demo.jsonl

# the controller under changing link and load, simulated on the committed pilot (~1 s; --sweep tunes its settings)
uv run python -m kvnet.dynsim --longqa results/aws/a/longqa_bw0.jsonl results/aws/a/longqa_bw1000.jsonl

# the final run's tables and figures from the committed raw results, into results/final/
scripts/analyze_final.sh
# the controller's second run (every method, both tasks, three GPU pairs), into results/ext/
scripts/analyze_ext.sh
# the midterm's tables and figures from the committed results, into results/midterm_check/
scripts/analyze_midterm.sh
```

Already cloned without submodules? `git submodule update --init`.

**Running on AWS:** [`docs/experiments.md`](docs/experiments.md) covers access, every experiment, the final
runs (in order), and the analysis.

---

## Extending it

- **New format:** add a name to `BASE` in `kvnet/codec.py` and a branch in `encode`/`decode`; add a
  round-trip assertion to `kvnet/tests/test_transport_codec.py`. Any KV format gets `+zstd` for free.
- **New controller policy:** add a function next to `choose_cost` in `kvnet/controller.py` and a
  `policies[...]` entry in `controller_replay` in `kvnet/analyze/gsm8k.py`.
- **Different model:** `--model_name` (Qwen family; LatentMAS prompts assume Qwen). On a T4 keep fp16.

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

See [`PLAN.md`](PLAN.md) for next steps.
