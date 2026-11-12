# A Network-Aware Transport for KV-Cache Communication Between LLM Agents

CS2430 final project (Harvard, Prof. Minlan Yu): Dhruv Patel, Soham Gupta, Yash Ravipati.

Multi-agent LLM systems such as [LatentMAS](https://github.com/Gen-Verse/LatentMAS) can pass their
**internal state (the KV cache)** between agents instead of text. That skips re-generating and
re-reading reasoning, but a KV cache is tens to hundreds of MB per message. **We put two agents on
two real machines, connect them over a shaped network, and measure when each message format wins**,
then build a controller that picks the format per message.

**Status:** midterm complete. Everything below was measured on 2× AWS `g4dn.xlarge` (NVIDIA T4)
with Qwen3-1.7B on 99 GSM8K questions. Full tables: [`results/midterm/summary.md`](results/midterm/summary.md).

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
   but equally for text, so it detects *hard questions*, not *fidelity need*. Routing by it is
   slower than random routing at the same fraction.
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

| path | what |
|---|---|
| `kvnet/agent.py` | the two agents: `--role sender` / `--role receiver` |
| `kvnet/codec.py` | message formats: encode/decode, quantization, top-k, RoPE re-rotation, kv_drop_* (causal test) |
| `kvnet/transport.py` | length-prefixed TCP frames with ack-based timing |
| `kvnet/controller.py` | cost-model controller (profile + link model); live per message via `kvnet.agent --policy cost`. Long-document QA: by-length profile (each time part a function of document tokens), receiver-load factor, link-change detection |
| `kvnet/dynsim.py` | the controller when the link and receiver load change mid-run, simulated: the live estimators replayed against a schedule on measured long-document hand-offs; `--sweep` tunes jump / re-probe / EWMA settings (numpy only) |
| `profiles/` | controller profiles fit by `python -m kvnet.controller fit` on one fold (`folds()`: item parity for GSM8K, alternating within length buckets for long documents); the other stays held out |
| `kvnet/jev.py` | Jev (TypeSafe System One) fidelity signal, cached per question |
| `kvnet/bwpass.py` | transfer-time probe over the shaped link |
| `kvnet/handoff_bench.py` | send state vs recompute per context length: local timings, or measured hand-offs across machines |
| `kvnet/gpu_load.py` | GPU stressor for the receiver-load measurement (another Judger request in a loop) |
| `kvnet/longqa.py` | long-document QA workload (LongBench-E multifieldqa_en): loader, Reader/Solver prompts, F1/EM |
| `kvnet/fastkv.py` | low-copy KV hand-off (the agents' default transport): pinned host buffers, send/receive in place, optional multi-stream TCP, pipelined on CUDA (GPU <-> host copies overlap the wire on both sides) |
| `kvnet/analyze.py` | results → `summary.md` + figures (`scripts/analyze_final.sh` assembles its flags from whatever has been pulled) |
| `kvnet/lm.py` | import shim for LatentMAS (Mac/CPU support, model choice) |
| `kvnet/test_*.py` | self-checks: codec round-trips, RoPE vs HF, KV parity vs upstream (`--transport fast` too), KV-of-text (cache = KV of its ids), both transports end to end, controller and its simulation (numpy only) |
| `scripts/aws.sh` | create / start / sync / ssh / stop / terminate the 2 GPU machines |
| `scripts/netem.sh` | shape a machine's link: bandwidth + RTT |
| `scripts/tcp_tune.sh` | raise a machine's TCP buffer ceilings (one stream at 50 ms RTT is otherwise capped near 0.5 Gbps); `off` restores |
| `scripts/link_check.sh` | iperf3 a -> b per netem setting, achieved vs set: does netem hold multi-Gbps rates, does tuning lift the 50 ms cap |
| `scripts/compute_pass.sh`, `bw_pass.sh`, `spot_check.sh` | the three experiment passes |
| `scripts/bench_pass.sh` | the send-state vs recompute session (handoff_bench on both machines + iperf3; link hand-offs include the pipelined path) |
| `scripts/midterm_pass.sh` | the rest of the midterm, two resumable phases: causal test, receiver load, sustained bandwidth; then the live controller |
| `scripts/longqa_pilot.sh` | pilot of the long-document QA workload (one host pair, two links) |
| `scripts/longqa_full.sh` | the long-document workload in full: 149 documents, every format unshaped, then the controller's two formats at links straddling the break-even, optionally next to `kvnet.gpu_load` (not run yet) |
| `scripts/longqa_dynamic.sh` | the controller live while the link and receiver load change between messages (`kvnet.agent --schedule`): a fixed-format pass and a controller pass on the same held-out documents (not run yet) |
| `scripts/longqa_controller.sh` | the controller live on held-out long documents, per link, receiver alone and next to `kvnet.gpu_load` (not run yet) |
| `scripts/wait_apt.sh` | run on a GPU host: wait out boot-time apt runs, install iperf3 (called by bench_pass.sh) |
| `results/midterm/` | committed tables and figures |
| `third_party/LatentMAS` | upstream LatentMAS (submodule, unmodified) |
| `PLAN.md` | design decisions, what changed and why, next steps |

---

## Quickstart (laptop, no GPU needed)

Requires Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/SohamGupta21/CS2430-FinalProject
cd CS2430-FinalProject
uv sync

# self-checks (~1 min): codecs, RoPE re-rotation, 50 MB TCP loopback, low-copy KV path, real-cache round trip
uv run python -m kvnet.test_transport_codec
# controller (~1 s, numpy only): by-length fit, break-even vs length and load, load and link estimates, old profiles
uv run python -m kvnet.test_controller
uv run python -m kvnet.test_dynsim
uv run python -m kvnet.test_schedule   # --schedule plumbing: segments, netem calls, stressor control (no model)
# the controller under changing link and load, simulated on the committed pilot (~1 s; --sweep tunes its settings;
# --tokenizer counts answer tokens the pilot's replies predate, from Hugging Face's cache or a 11 MB download)
uv run python -m kvnet.dynsim --longqa results/aws/a/longqa_bw0.jsonl results/aws/a/longqa_bw1000.jsonl

# two agents over loopback, small model (use --device cpu if not on Apple Silicon)
uv run python -m kvnet.agent --role receiver --port 5555 --device mps --model_name Qwen/Qwen3-0.6B &
uv run python -m kvnet.agent --role sender --port 5555 --device mps --model_name Qwen/Qwen3-0.6B \
    --fmt kv_int8 --max_samples 3 --out results/demo.jsonl

# KV parity: networked kv_full answer == upstream in-process LatentMAS (~2 min); add --transport fast for kvnet.fastkv
uv run python -m kvnet.test_agent_parity --device mps --model_name Qwen/Qwen3-0.6B
# both transports end to end (codec vs fastkv with 3 stripes: same answers, same payloads)
uv run python -m kvnet.test_agent_transport --device mps --model_name Qwen/Qwen3-0.6B

# long-document QA on short documents (downloads LongBench's data.zip, 114 MB, once)
uv run python -m kvnet.agent --role receiver --port 5556 --device mps --model_name Qwen/Qwen3-0.6B &
uv run python -m kvnet.agent --role sender --port 5556 --device mps --model_name Qwen/Qwen3-0.6B --task longqa \
    --fmt doc_text doc_kv doc_kv_noinstr notes --transport fast --doc_tokens 1000 2000 --max_samples 4 --out results/longqa_demo.jsonl
# the same, with the controller choosing per document (the committed profile is for Qwen3-1.7B on a T4, so on a laptop
# its load estimate rises: the receiver really is slower than profiled)
uv run python -m kvnet.agent --role sender --port 5556 --device mps --model_name Qwen/Qwen3-0.6B --task longqa \
    --policy cost --profile profiles/qwen3-1.7b_t4_longqa.json --choices doc_text doc_kv --acc_tol 1 \
    --recv_load online --reprobe_s 30 --link_jump 2 --transport fast --doc_tokens 1000 2500 --max_samples 4 --out results/longqa_ctl_demo.jsonl
```

Already cloned without submodules? `git submodule update --init`.

---

## Reproducing the AWS experiments

Needs an AWS account with **8 vCPUs of "Running On-Demand G and VT instances"** quota in us-east-1
(new accounts start at 0; request in Service Quotas, it can take days). Cost: ~$1.05/hr for both
machines, ~$10 for the full midterm run.

```bash
scripts/aws.sh up       # creates SG + key + 2x g4dn.xlarge (or starts stopped ones); writes .aws_hosts
scripts/aws.sh sync     # copies the repo, installs the env on both

# 1. compute pass (~4.5 h): each machine runs its own sender+receiver over loopback
scripts/aws.sh ssh a 'cd kvnet && setsid nohup scripts/compute_pass.sh results/compute_a.jsonl 100 text kv_latent_only > results/compute_a.log 2>&1 < /dev/null &'
scripts/aws.sh ssh b 'cd kvnet && setsid nohup scripts/compute_pass.sh results/compute_b.jsonl 100 kv_full kv_int8 kv_int4 kv_topk > results/compute_b.log 2>&1 < /dev/null &'

# 2. bandwidth pass (~1 h; can run alongside 1: only the NIC is shaped, not loopback)
scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"

# 3. spot check (~40 min, after 1): real a->b runs under netem
scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"

# controller live (~20 min, after 1 and 2): fit its profile on even items, then let it pick the format per message
# on held-out odd items, estimating the link itself; compare with its replay in analyze (--live)
uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4.json      # committed; sync copies it to both hosts
scripts/controller_check.sh 10 "10 100 1000"

# send state vs recompute (~30-60 min): waits out boot-time apt (up to 15 min) and checks the GPU; per context
# length 256..32k on both machines, Qwen3-1.7B and Qwen3-4B: re-prefill vs the agents' KV codec (step by step),
# the low-copy path (kvnet.fastkv), pinned copies, int8 on GPU; then per link (unshaped + 1 Gbps, RTT 2 ms):
# iperf3 with 1 and 8 streams, and measured a -> b hand-offs (text, codec KV, low-copy KV on 1 stream and over 8).
# TAG names the output files (default run2).
scripts/bench_pass.sh
# then add to analyze below: --bench results/aws/a/bench_run2_a.jsonl results/aws/b/bench_run2_b.jsonl results/aws/a/bench_link_run2.jsonl
#                            --iperf results/aws/a/iperf_run2_bw{0,1000}_P{1,8}.json   (fig6, fig7, fig_midterm)
#   (the link comes from each iperf3 file name: every run feeds the low-copy/striped predictions, unshaped runs also set ceilings)
# (run 1's results/aws/a/bench_link.jsonl overstates KV encode: its sender did not sync after prefill; use run 2's)

# optional, KV-of-text end to end (~1.5 h): one generation shipped three ways, split across both machines
scripts/aws.sh ssh a 'cd kvnet && FIRST=0 setsid nohup scripts/compute_pass.sh results/chain_a.jsonl 51 chain_text,chain_kv,chain_kv_int8 > results/chain_a.log 2>&1 < /dev/null &'
scripts/aws.sh ssh b 'cd kvnet && FIRST=51 setsid nohup scripts/compute_pass.sh results/chain_b.jsonl 101 chain_text,chain_kv,chain_kv_int8 > results/chain_b.log 2>&1 < /dev/null &'
scripts/spot_check.sh 10 "0" "chain_text,chain_kv,chain_kv_int8"   # after it: real a->b runs, unshaped link
# then add results/aws/{a,b}/chain_*.jsonl to --compute and results/aws/a/spot_bw0.jsonl to --spot below

# the rest of the midterm, in two phases (each prints its plan; resumable: long jobs run detached on the hosts, so
# rerun after a failure, a dropped ssh or a sleeping laptop; STEPS="..." runs any subset)
# phase 1 (~105 min): the causal test of the Critic-template copying (kv_full + kv_drop_* in ONE comma group, so every
# format of an item hands off the same sender generation), receiver load (kvnet.gpu_load next to handoff_bench --load),
# sustained 8-stream bandwidth
scripts/midterm_pass.sh
# between the phases, on the laptop: refit the controller's profile with the causal pass's formats too (a format in
# several files comes from the first listed, so the midterm pass keeps kv_full; --prefer <file> overrides), commit, sync
scripts/aws.sh pull
uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    results/aws/a/causal_a.jsonl results/aws/b/causal_b.jsonl --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4_causal.json
git add -f profiles/qwen3-1.7b_t4_causal.json results/aws && git commit -m "Profile refit with the causal pass"
scripts/aws.sh sync
# phase 2 (~20 min): the live controller with that profile (fp16 KV over kvnet.fastkv, 1 stream: TRANSPORT/STRIPES)
PROFILE=profiles/qwen3-1.7b_t4_causal.json STEPS=controller scripts/midterm_pass.sh
# outputs -> analyze flags (never put causal_* in --compute: it would change the figures and every section above):
#   results/aws/a/controller_live_bw{10,100,1000}.jsonl              --live      (controller, live; it loads the profile the
#                                                                                 rows name, or --profile)
#   results/aws/{a,b}/causal_{a,b}.jsonl                              --causal    (causal test; also replays kv_drop_* picks)
#   results/aws/{a,b}/bench_load_{a,b}.jsonl                          --bench     (rows labelled "load": receiver under load only)
#   results/aws/{a,b}/stress_{a,b}.jsonl                              --stress    (the stressor's throughput)
#   results/aws/a/iperf_sustain_P8.json                               --sustain   (fig9)

# size-matched controls for the causal test (~87 min, not run yet): kv_drop_random / kv_drop_randspan drop exactly as
# many positions as kv_drop_critic, from the Planner's and Refiner's prompts; kv_full and kv_drop_critic again in the
# same comma group, so all four share each item's sender generation
STEPS=causal CAUSAL_TAG=causal_ctl CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_random,kv_drop_randspan scripts/midterm_pass.sh
#   -> analyze --causal results/aws/{a,b}/causal_{a,b}.jsonl results/aws/{a,b}/causal_ctl_{a,b}.jsonl (later files win
#      for a format both have; the section pairs each control with kv_drop_critic: template share vs boxed share)

# link check before runs that shape above the midterm's 2.5 Gbps (~10 min): netem at 3-6 Gbps and 50 ms RTT, iperf3 1
# and 8 streams, achieved vs set; again with TUNE=1 (scripts/tcp_tune.sh on both hosts, restored afterwards)
scripts/link_check.sh
TUNE=1 scripts/link_check.sh "0:50 1000:50"

# long-document QA pilot (~21 min, one host pair, unshaped + 1 Gbps): kvnet.longqa, formats notes / doc_text / doc_kv /
# doc_kv_noinstr; -> results/aws/a/longqa_bw{0,1000}.jsonl -> analyze --longqa (fig10, and the controller's replay on
# held-out documents across goodputs and receiver loads: --lq_gbps, --lq_loads)
scripts/longqa_pilot.sh
# long-document QA in full (~2 h, not run yet; run scripts/link_check.sh "6000:2 4000:2 2000:2" first): all 149
# documents, every format unshaped, then doc_text + doc_kv at 6 / 4 / 2 Gbps (the pilot's break-even is ~4.6 Gbps);
# STEPS="load" adds both next to kvnet.gpu_load at 4 Gbps (analyze: "Receiver load on long documents")
scripts/longqa_full.sh
#   -> analyze --longqa results/aws/a/lqfull_bw*.jsonl; the controller's profile from its unshaped pass:
uv run python -m kvnet.controller fit --compute results/aws/a/lqfull_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_full.json
# controller under changing link and load, live (~25 min, not run yet): the sender reshapes its own link and asks the
# receiver (--allow_load_control) to start/stop kvnet.gpu_load between messages, per the schedule; a fixed pass
# (doc_text + doc_kv: always-text, always-KV, oracle) and a controller pass on the same held-out documents
scripts/longqa_dynamic.sh
#   -> analyze --longqa_dynamic results/aws/a/lqdyn_{fixed,cost}.jsonl (fig14; compare kvnet.dynsim's fig13)
# controller on long documents (not run yet): fit a by-length profile on fold 0 of a fixed-format longqa run (no --bw:
# it estimates the link online), commit, sync; then the controller live on fold 1, per link, receiver alone and next to
# kvnet.gpu_load -> results/aws/a/lqctl_bw<bw>_<load>.jsonl -> analyze --longqa_live (with that run as --longqa)
uv run python -m kvnet.controller fit --compute results/aws/a/longqa_bw0.jsonl,results/aws/a/longqa_bw1000.jsonl \
    --out profiles/qwen3-1.7b_t4_longqa.json
scripts/longqa_controller.sh 40 "0 1000" "none prefill-loop"

# 4. pull results and analyze
scripts/aws.sh pull
uv run python -m kvnet.jev --out results/jev.jsonl          # needs a Jev key, see below
uv run python -m kvnet.analyze --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    --bw results/aws/a/bw.jsonl --jev results/jev.jsonl \
    --spot results/aws/a/spot_bw25.jsonl results/aws/a/spot_bw1000.jsonl --out results/midterm

scripts/aws.sh stop     # stop billing (keeps disks); `down` deletes them
```

SSH uses **EC2 Instance Connect**: your personal key `~/.ssh/kvnet_ed25519` (created on first use) is
pushed with your own AWS credentials for 60 s before each connection, so there are no shared key files.

All passes are **resumable**: rerun the same command after a crash and finished questions are skipped.
The security group only allows SSH from the IP that ran `up`; if your IP changes, rerun `scripts/aws.sh up`.

**Jev key:** set `JEV_API_KEY` or put it in `~/.config/kvnet/jev_key` (never commit it). Without a key,
drop `--jev` from `analyze` and the Jev rows are skipped.

---

## Data format

Each experiment writes **one JSON line per question** (sender side):

| field | meaning |
|---|---|
| `item_id`, `task`, `model`, `fmt` | which GSM8K question, model, and format |
| `n_ctx_tokens`, `payload_bytes` | tokens in the sender's message, bytes on the wire |
| `kv_positions` | KV positions actually shipped (fewer than `n_ctx_tokens` for position-dropping formats) |
| `transport`, `stripes` | the path the message took: `codec` or `fast` (kvnet.fastkv, `--transport fast`), TCP connections |
| `f1`, `em`, `doc_tokens`, `lb_id` | `--task longqa` only: LongBench scores, document length, item id (`n_ctx_tokens` = shipped length) |
| `t_sender_gen` | sender agents' time (text: writing; KV: latent steps) |
| `t_encode`, `t_xfer`, `t_decode` | serialization, network (send → ack), deserialization |
| `t_recv_gen` | Judger time (prefill + answer) |
| `t_recv_prefill` | part of `t_recv_gen` spent re-prefilling shipped tokens (`chain_text`, `doc_text`; 0 otherwise) |
| `t_e2e` | sum of the above |
| `correct`, `pred`, `gold`, `answer` | grading and the Judger's full output |
| `bw_mbps`, `rtt_ms` | link labels when run under `netem` |

Raw files from the midterm run are committed: `results/aws/a/` (text, latent-only, bandwidth pass,
spot check), `results/aws/b/` (full, int8, int4, top-k), and `results/jev.jsonl`. To regenerate every
table and figure without a GPU:

```bash
uv run python -m kvnet.analyze --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    --bw results/aws/a/bw.jsonl --jev results/jev.jsonl \
    --spot results/aws/a/spot_bw25.jsonl results/aws/a/spot_bw1000.jsonl --out results/midterm
```

---

## Onboarding a teammate

The GPU machines live in Soham's AWS account (course credits). Teammates get their **own** scoped login;
nobody shares keys.

**Soham (once per teammate):** add them as a GitHub collaborator; create an IAM user with the
`kvnet-gpu-only` inline policy (copy it from user `yash`); send the access key privately.
The policy allows only: describe/quotas/budget reads; launch `g4dn.xlarge` tagged `Project=kvnet`;
start/stop/terminate `kvnet`-tagged instances; Instance Connect SSH as `ubuntu`; opening SSH on
the `kvnet` security group. Revoke anytime: IAM → Users → delete their access key.

**Teammate:**

```bash
aws configure --profile kvnet        # access key + secret from Soham; region us-east-1
export AWS_PROFILE=kvnet
git clone --recurse-submodules https://github.com/SohamGupta21/CS2430-FinalProject
cd CS2430-FinalProject && uv sync
scripts/aws.sh up                    # starts the 2 machines (or creates them) + opens SSH for your IP
scripts/aws.sh ssh a 'nvidia-smi -L' # should print "Tesla T4"
scripts/aws.sh stop                  # always stop when done: ~$1/hr while running
```

Jev key (optional, only for `kvnet.jev`): ask Soham privately; put it in `~/.config/kvnet/jev_key`.
A $50/month budget alert emails Soham if spend climbs.

## Extending it

- **New format:** add a name to `BASE` in `kvnet/codec.py` and a branch in `encode`/`decode`; add a
  round-trip assertion to `kvnet/test_transport_codec.py`. Any KV format gets `+zstd` for free.
- **New controller policy:** add a function next to `choose_cost` in `kvnet/controller.py` and a
  `policies[...]` entry in the replay section of `kvnet/analyze.py`.
- **Different model:** `--model_name` (Qwen family; LatentMAS prompts assume Qwen). On a T4 keep fp16.

## Known limitations

- Same model on both agents; 2 agents only. Agent accuracy is GSM8K; long-document QA is a 19-document pilot so far.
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
