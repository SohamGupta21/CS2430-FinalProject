> Historical snapshot of the midterm. For the submitted paper, start with the [project README](README.md).

# A Network-Aware Transport for KV-Cache Communication Between LLM Agents

CS2430 final project (Harvard, Prof. Minlan Yu): Dhruv Patel, Soham Gupta, Yash Ravipati.

Multi-agent LLM systems such as [LatentMAS](https://github.com/Gen-Verse/LatentMAS) can pass their
**internal state (the KV cache)** between agents instead of text. That skips re-generating and
re-reading reasoning, but a KV cache is tens to hundreds of MB per message. **We put two agents on
two real machines, connect them over a shaped network, and measure when each message format wins**,
then build a controller that picks the format per message.

**Status:** midterm complete; everything below was measured on 2× AWS `g4dn.xlarge` (NVIDIA T4) with
Qwen3-1.7B on 99 GSM8K questions. Full tables: [`results/midterm/summary.md`](results/midterm/summary.md).
The post-midterm work (controller on long documents, changing link and load, pipelined transport,
size-matched causal controls) is built and tested off AWS; its runs are listed in
[`docs/experiments.md`](docs/experiments.md#4-the-final-runs-in-order).

---

## Headline results

| format | what crosses the network | accuracy | message | total @ 10 Mbps | total @ 1 Gbps |
|---|---|---|---|---|---|
| `text` | agents' written reasoning | **0.89** | 2 KB | 72 s | 72 s |
| `kv_full` | full KV cache | 0.78 | 61 MB | 74 s | **24 s** |
| `kv_int8` | KV quantized to 8 bit | 0.81 | 31 MB | 51 s | 25 s |
| `kv_int4` | KV quantized to 4 bit | 0.65 | 17 MB | 41 s | 26 s |
| `kv_topk` | 25% most-attended positions | **0.88** | 15 MB | 40 s | 27 s |
| `kv_latent_only` | final agent's latent thoughts only | 0.85 | **1.6 MB** | **31 s** | 31 s |

![End-to-end latency vs bandwidth](results/midterm/fig1_latency_vs_bw_rtt2.png)

1. **The network matters less than expected.** In text mode the sender spends ~50 s *writing out*
   its reasoning. A 61 MB KV cache crosses even a 10 Mbps link in about that long, so full KV ties
   text at ~10 Mbps and wins above it; compressed KV wins above 0.3–5 Mbps.
2. **Which KV format is best depends on bandwidth:** latent-only below ~25 Mbps, int8/int4/top-k
   at 50–100 Mbps, full KV above ~250 Mbps.
3. **Compression can raise accuracy.** Top-k (0.88) and latent-only (0.85) beat full KV (0.78)
   on this model, consistent with Li et al. 2026. Confidence intervals overlap; treat as a lead.
4. **Cross-region links cap out.** At 50 ms RTT, default Linux TCP buffers limit a single stream
   to ~500 Mbps regardless of link speed.
5. **An adaptive controller helps.** The cost-model controller tracks the fastest format at every
   bandwidth (fig 4): 0.82–0.88 accuracy at 27–32 s versus text's 0.86 at 72 s, on held-out questions.
6. **Jev does not help as a router.** Its "needs full fidelity" score predicts errors (AUC 0.63–0.71)
   but equally for text, so it detects *hard questions*, not *fidelity need*. Against 2,000 random
   routings of the same number of questions, random is at least as fast in ≥96% of draws (Jev's picks
   write longer reasoning) and Jev is never significantly more accurate.
7. **The measurement method is validated.** Real end-to-end runs under `tc netem` match
   compute-pass + link-model predictions within ±2%.

![Controller vs fixed formats](results/midterm/fig4_controller_rtt2.png)

> **Caveat when reading accuracy:** `text` and `kv_*` run *different reasoning* on the sender
> (written chain of thought vs LatentMAS latent steps), so the accuracy gap is about latent vs written
> reasoning on a 1.7B model, not information lost in transit. `kv_full` transfer is bit-exact
> (see the parity test). A *KV-of-text* format that isolates the pure network trade-off is the
> top next step.

---

## How it works

```
 machine a (sender)                                         machine b (receiver)
 Planner -> Critic -> Refiner                               Judger
 (LatentMAS agents, Qwen3-1.7B)                             (same model)
   |  text: write reasoning (~50 s)                            ^
   |  kv_*: 30 silent latent steps (~1 s)                      |
   v                                                           |
 controller.choose(format) -> codec.encode -> TCP ==(tc netem: bandwidth, RTT)==> codec.decode -> answer
                                                               |
 sender writes 1 JSONL record per question  <==== reply: answer + receiver timings
```

- **We cut LatentMAS at the agent boundary.** Upstream passes `past_key_values` between agents
  inside one process; we serialize it, ship it over TCP, and rebuild it on the other machine. LatentMAS
  itself is an unmodified git submodule.
- **Formats** (`kvnet/codec.py`): text; full KV in native dtype; int8/int4 quantization; top-k
  attention-based eviction; latent-only. Formats that drop positions **re-rotate kept keys (RoPE)**
  to contiguous positions; without that, output is gibberish (0% accuracy).
- **KV-of-text** (`chain_*`): the sender agents write text into one shared cache, so its KV is a free
  by-product of writing. The same reasoning is shipped as token ids (`chain_text`, Judger re-prefills)
  or as the cache (`chain_kv`, `chain_kv_int8`): the pure send-state vs recompute trade-off.
- **Timing never compares clocks across machines:** the receiver acks after the last byte, and
  replies with its own timings.
- **Measuring cheaply:** compute (accuracy, generation time) doesn't depend on the network, so it is
  measured once per format (compute pass). Transfer time is measured separately per bandwidth (bandwidth
  pass). `e2e = compute + transfer(bytes, bandwidth, RTT)`, validated by real runs (spot check).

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
| `dynsim.py` | the controller under changing link and receiver load, simulated on measured long-document hand-offs |
| `verify.py`, `records.py` | check pulled results before analysis; JSONL reading and appending that survive a run killed mid-write |
| `gate.py` | health gates on each step's results during the run (accuracy and F1 floors, out of memory, delivered link, drift): a major problem stops the session |
| `prefetch.py`, `smoke.py` | every download and the free disk checked at a session's start; the smoke run's report (READY or what to fix) |
| `analyze/` | results → `summary.md` + figures (`python -m kvnet.analyze`): one module per topic (GSM8K, hand-offs, causal test, draws, long documents) |
| `tests/` | self-checks; `scripts/selftest.sh` runs them all |

**Everything else**

| path | what |
|---|---|
| [`scripts/`](scripts/README.md) | the final session (`run_pairs.sh`, `session.sh`, `aws.sh`), one script per measurement (`measure.sh` and the rest), `analyze_final.sh` / `analyze_midterm.sh`, `selftest.sh` |
| [`docs/experiments.md`](docs/experiments.md) | how to run every experiment on AWS, where outputs go, how they are analyzed, the record format |
| [`PLAN.md`](PLAN.md) | design decisions, what changed from the proposal and why, status of the post-midterm work |
| `profiles/` | controller profiles, each fit on one fold of a pass (the other fold stays held out) |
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

# the midterm's tables and figures from the committed results, into results/midterm_check/
scripts/analyze_midterm.sh
```

Already cloned without submodules? `git submodule update --init`.

**Running on AWS:** [`docs/experiments.md`](docs/experiments.md) covers access, every experiment, the final
runs still to do (in order), and the analysis.

---

## Extending it

- **New format:** add a name to `BASE` in `kvnet/codec.py` and a branch in `encode`/`decode`; add a
  round-trip assertion to `kvnet/tests/test_transport_codec.py`. Any KV format gets `+zstd` for free.
- **New controller policy:** add a function next to `choose_cost` in `kvnet/controller.py` and a
  `policies[...]` entry in `controller_replay` in `kvnet/analyze/gsm8k.py`.
- **Different model:** `--model_name` (Qwen family; LatentMAS prompts assume Qwen). On a T4 keep fp16.

## Known limitations

- Same model on both agents; 2 agents only. Agent accuracy is GSM8K; long-document QA is a 20-document pilot so far (the final session runs all 149 documents, and 251 of HotpotQA).
- Receiver load is measured for the hand-off alone (`handoff_bench --load`); the long-document controller replay
  models it (receiver time x load), and only the live run (`scripts/longqa_controller.sh`, not run yet) measures it.
- Changing links and load are simulated so far (`kvnet.dynsim`): it tests how fast the estimators follow a change,
  on measured parts, but the world it simulates has the controller's own cost model, so it cannot test that model.
- The controller's replay is told the link speed; live (`--policy cost --link online`) it estimates the link from
  its own transfers. On GSM8K its per-message input (KV length) varies little, so choices mostly track bandwidth. On
  long documents it is told each document's length; in the pilot's replay the per-document headroom is small (the
  oracle is within ~1% of the better fixed format), while the better fixed format flips with link and receiver load.
- Text vs KV compares written vs latent reasoning (see caveat above).
- Accuracy uses 99 questions: about ±8 points per number.
- LatentMAS samples at temperature 0.6; runs are seeded for reproducibility.

See [`PLAN.md`](PLAN.md) for next steps.
