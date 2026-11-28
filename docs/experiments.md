# Running the experiments

Every measurement runs on two AWS `g4dn.xlarge` machines (one NVIDIA T4 each): **a** is the sender
(Planner, Critic, Refiner) and **b** the receiver (Judger). You drive them from your laptop with the
scripts in [`scripts/`](../scripts/README.md); results come back to `results/aws/{a,b}/`, and
`kvnet.analyze` turns them into tables and figures. Nothing here needs a GPU on the laptop.

Contents: [access](#1-access-and-machines) · [experiments](#2-the-experiments) ·
[midterm commands](#3-midterm-passes-done) · [final runs](#4-the-final-runs-in-order) ·
[analysis](#5-analysis) · [record format](#6-output-records) · [committed results](#7-committed-raw-results)

---

## 1. Access and machines

Needs an AWS account with **8 vCPUs of "Running On-Demand G and VT instances"** quota in us-east-1
(new accounts start at 0; request it in Service Quotas, it can take days). Both machines together cost
~$1.05/hr; stopped machines ~$0.02/hr (disks). The midterm cost ~$10 in total.

The machines live in Soham's AWS account (course credits). Each teammate gets their **own** scoped login;
nobody shares keys.

- **Soham (once per teammate):** add them as a GitHub collaborator; create an IAM user with the
  `kvnet-gpu-only` inline policy (copy it from user `yash`); send the access key privately. The policy allows
  only: describe/quotas/budget reads; launch `g4dn.xlarge` tagged `Project=kvnet`; start/stop/terminate
  `kvnet`-tagged instances; Instance Connect SSH as `ubuntu`; opening SSH on the `kvnet` security group.
  Revoke anytime: IAM → Users → delete their access key. A $50/month budget alert emails Soham.
- **Teammate:**

```bash
aws configure --profile kvnet        # access key + secret from Soham; region us-east-1
export AWS_PROFILE=kvnet
scripts/aws.sh up                    # start the 2 machines (or create them), open SSH for your IP, write .aws_hosts
scripts/aws.sh sync                  # copy the repo to both and install the environment
scripts/aws.sh ssh a 'nvidia-smi -L' # should print "Tesla T4"
scripts/aws.sh pull                  # copy both machines' results/ to results/aws/{a,b}/
scripts/aws.sh stop                  # always stop when done; `down` deletes the machines and their disks
```

- SSH uses **EC2 Instance Connect**: your personal key `~/.ssh/kvnet_ed25519` (created on first use) is
  pushed with your own AWS credentials for 60 s before each connection.
- The security group only allows SSH from the IP that ran `up`; if your IP changes, rerun `scripts/aws.sh up`.
  `up` tries each zone until both machines fit in one (g4dn capacity varies).
- Every pass is **resumable**: rerun the same command after a crash or a dropped connection, and finished
  items are skipped. Each script prints its plan and time estimate first.
- **Jev key** (only for `kvnet.jev`): set `JEV_API_KEY` or put it in `~/.config/kvnet/jev_key`; never commit it.
  Ask Soham privately.

---

## 2. The experiments

Output files are written on the host (a unless noted) and land in `results/aws/<host>/` after
`scripts/aws.sh pull`. The last column is the `kvnet.analyze` flag that reads them;
[`scripts/analyze_final.sh`](../scripts/analyze_final.sh) passes all of them for you.

**Midterm (done; raw outputs committed):**

| experiment | script | time | output | analyze flag |
|---|---|---|---|---|
| compute: accuracy and every non-network time, per format, over loopback | `compute_pass.sh` (on each host) | 4.5 h | `compute_{a,b}.jsonl` | `--compute` |
| bandwidth: transfer time vs payload size per netem setting | `bw_pass.sh` | 1 h | `bw.jsonl` | `--bw` |
| spot check: real a → b runs, to validate compute + link model | `spot_check.sh` | 40 min | `spot_bw{25,1000}.jsonl` | `--spot` |
| send state vs recompute, per context length; measured hand-offs | `bench_pass.sh` | 45 min | `bench_run2_{a,b}.jsonl`, `bench_link_run2.jsonl`, `iperf_run2_*.json` | `--bench`, `--iperf` |
| causal test of the Critic-template copying | `midterm_pass.sh` (causal) | 87 min | `causal_{a,b}.jsonl` | `--causal` |
| receiver under GPU load (`kvnet.gpu_load` next to the hand-off) | `midterm_pass.sh` (stress) | 12 min | `bench_load_{a,b}.jsonl`, `stress_{a,b}.jsonl` | `--bench`, `--stress` |
| sustained 8-stream bandwidth | `midterm_pass.sh` (sustain) | 6 min | `iperf_sustain_P8.json` | `--sustain` |
| the controller live on GSM8K | `midterm_pass.sh` (controller) | 20 min | `controller_live_bw{10,100,1000}.jsonl` | `--live` |
| long-document QA pilot (20 documents, 2 links) | `longqa_pilot.sh` | 21 min | `longqa_bw{0,1000}.jsonl` | `--longqa` |

**Final (built and tested off AWS, not run yet; order and dependencies in [section 4](#4-the-final-runs-in-order)):**

| experiment | script | time | output | analyze flag |
|---|---|---|---|---|
| self-checks on the GPU (pipelined transport) | `selftest.sh all` | 12 min | (pass/fail) | |
| what netem actually delivers at 2-6 Gbps and 50 ms RTT | `link_check.sh` | 12 min | `linkcheck*_bw*_rtt*_P*.json` (read the printout) | |
| send state vs recompute again, with the pipelined hand-off | `TAG=final bench_pass.sh` | 45 min | `bench_final_{a,b}.jsonl`, `bench_link_final.jsonl`, `iperf_final_*.json` | `--bench`, `--iperf` |
| the same hand-offs on a 50 ms link: one stream vs striping | `RTT=50 LOCAL=0 TAG=final bench_pass.sh "0"` | 15 min | `bench_link_final_rtt50.jsonl`, `iperf_final_bw0_rtt50_*.json` | `--bench`, `--iperf` |
| long-document QA, all 149 documents, links around the break-even | `longqa_full.sh` | 145 min | `lqfull_bw*.jsonl` (+ `lqfull_stress.jsonl` on b) | `--longqa` |
| the controller live on long documents, receiver alone and loaded | `longqa_controller.sh` | 30 min | `lqctl_bw<bw>_<load>.jsonl` | `--longqa_live` |
| the controller live while link and load change | `longqa_dynamic.sh` | 25 min | `lqdyn_{fixed,cost}.jsonl` | `--longqa_dynamic` |
| size-matched controls for the causal test | `midterm_pass.sh` (causal, new tag) | 87 min | `causal_ctl_{a,b}.jsonl` | `--causal` |
| KV-of-text end to end: the sender's real reasoning handed off as tokens vs as its cache, then 10 items a → b on the final transport | `midterm_pass.sh` (kvtext) | 130 min | `chain_{a,b}.jsonl`, `spot_bw0.jsonl` | `--compute` (own section), `--spot` |

---

## 3. Midterm passes (done)

Kept for reproducibility. Long jobs started with `setsid nohup` keep running if ssh drops.

```bash
# compute pass (~4.5 h): each machine runs its own sender + receiver over loopback
scripts/aws.sh ssh a 'cd kvnet && setsid nohup scripts/compute_pass.sh results/compute_a.jsonl 100 text kv_latent_only > results/compute_a.log 2>&1 < /dev/null &'
scripts/aws.sh ssh b 'cd kvnet && setsid nohup scripts/compute_pass.sh results/compute_b.jsonl 100 kv_full kv_int8 kv_int4 kv_topk > results/compute_b.log 2>&1 < /dev/null &'

# bandwidth pass (~1 h; can run alongside the compute pass: only the NIC is shaped, not loopback)
scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"

# spot check (~40 min, after the compute pass): real a -> b runs under netem
scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"

# send state vs recompute (~45 min): local timings per context length (256..32k, Qwen3-1.7B and 4B) on both
# machines, then iperf3 and measured a -> b hand-offs per link. TAG names the output files.
TAG=run2 scripts/bench_pass.sh

# the rest, in two phases. Phase 1 (~105 min): causal test, receiver load, sustained bandwidth
scripts/midterm_pass.sh
# between the phases, on the laptop: refit the controller's profile with the causal pass's formats too
scripts/aws.sh pull
uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    results/aws/a/causal_a.jsonl results/aws/b/causal_b.jsonl --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4_causal.json
git add -f profiles/qwen3-1.7b_t4_causal.json results/aws && git commit -m "Profile refit with the causal pass"
scripts/aws.sh sync
# phase 2 (~20 min): the live controller with that profile
PROFILE=profiles/qwen3-1.7b_t4_causal.json STEPS=controller scripts/midterm_pass.sh

# long-document QA pilot (~21 min): formats notes, doc_text, doc_kv, doc_kv_noinstr; unshaped and 1 Gbps
scripts/longqa_pilot.sh
uv run python -m kvnet.controller fit --compute results/aws/a/longqa_bw0.jsonl,results/aws/a/longqa_bw1000.jsonl \
    --out profiles/qwen3-1.7b_t4_longqa.json

```

The first GSM8K profile, `profiles/qwen3-1.7b_t4.json`, was fit from the compute and bandwidth passes alone
(`controller fit --compute <compute files> --bw results/aws/a/bw.jsonl`). The live run used the refit
`qwen3-1.7b_t4_causal.json`; `scripts/controller_check.sh` (which phase 2 calls) runs the controller live with any
profile.

---

## 4. The final runs, in order

About 9 h of both machines, ~$10. Each step is resumable and prints its plan first.

| # | what | command | ~min | needs |
|---|---|---|---|---|
| 0 | hosts up | `scripts/aws.sh up && scripts/aws.sh sync` | 15 | |
| 1 | self-checks on the GPU: the pipelined path's CUDA events and uploads, then both agents with the same answers on every transport, KV parity, KV-of-text | `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'` | 12 | |
| 2 | what netem delivers: 2-6 Gbps; 50 ms with and without TCP tuning | `scripts/link_check.sh "6000:2 4000:2 2000:2 0:50 1000:50"`, then `TUNE=1 scripts/link_check.sh "0:50 1000:50"` | 12 | |
| 3 | send vs recompute with the pipelined hand-off (a new TAG: the midterm's run2 files stay as they are) | `TAG=final scripts/bench_pass.sh` | 45 | 1 |
| 3b | the same hand-offs on a 50 ms link (the midterm report's "multi-stream path at 50 ms RTT"): one stream vs 8 stripes vs re-prefill; analyze adds "Round-trip time" | `RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"` | 15 | 1 |
| | *freeze the transport: if step 1, 3 or 3b shows a problem with the pipelined path, fix it or turn it off (`kvnet.agent --pipeline off`) now; nothing after this point should change it* | | | |
| 4 | long documents, all 149 | `STEPS="all links load" scripts/longqa_full.sh` (pick the links from step 2) | 145 | 2, freeze |
| 5 | refit the long-document profile; commit; sync | `uv run python -m kvnet.controller fit --compute results/aws/a/lqfull_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_full.json` | 5 | 4 |
| 6 | controller live, fixed links, alone and loaded | `PROFILE=profiles/qwen3-1.7b_t4_longqa_full.json scripts/longqa_controller.sh 149 "0 4000"` | 30 | 5 |
| 7 | controller live, changing link and load | `PROFILE=profiles/qwen3-1.7b_t4_longqa_full.json scripts/longqa_dynamic.sh` | 25 | 5 |
| 8 | size-matched causal controls | `STEPS=causal CAUSAL_TAG=causal_ctl CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_random,kv_drop_randspan scripts/midterm_pass.sh` | 87 | |
| 9 | KV-of-text end to end (the midterm timed synthetic tokens): one generation per item handed off as token ids and as its cache, compute pass on both GPUs, then 10 items a → b on the unshaped link over the final transport (low-copy, 8 stripes) | `STEPS=kvtext scripts/midterm_pass.sh` | 130 | freeze |
| 10 | pull; check the committed midterm files did not change; analyze into `results/final/`; stop the hosts | `scripts/aws.sh pull && git status results/aws` (only new files), `scripts/analyze_final.sh`, `scripts/aws.sh stop` | 10 | all |

Steps 4, 6 and 7 run synchronously over ssh on purpose (a dropped connection stops the sender instead of leaving it
running on a link the exit trap has reset), so keep the laptop awake and online: on macOS, prefix them with
`caffeinate -i`. If one does stop, rerun the same command; finished documents are skipped. Under GPU load, a document
the receiver cannot fit is recorded as `oom` and skipped rather than stopping the run (analyze lists them).

Steps 8 and 9 each use both GPUs, so run them one after the other; step 8 and most of step 9 need no shaped link, so
you can analyze 4-7 meanwhile (step 9's last ~20 min sends a -> b on the unshaped link).

A second model (e.g. Qwen3-4B: ~8 GB of fp16 weights fit a T4, though not next to a second copy, so skip
its `load` step) repeats step 4 with `MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links"` and is analyzed
on its own: `LQ_TAG=lqfull4b OUT=results/final_4b scripts/analyze_final.sh` (analyze refuses to mix models).

---

## 5. Analysis

```bash
scripts/analyze_final.sh      # every table and figure, from whatever has been pulled, into results/final/
```

It prints the full `kvnet.analyze` command it runs. It passes each input only if its files exist, and a
final run replaces the midterm run it repeats (bench `run2` → `final`, the long-document pilot → `lqfull`).
On the committed data alone it reproduces [`results/midterm/summary.md`](../results/midterm/summary.md),
plus the sections added since (for example the simulated changing-conditions run, fig13).

Rules the script follows, if you call `kvnet.analyze` by hand:

- **Never put `causal_*` files in `--compute`**: they would change the figures and every GSM8K section. They go in `--causal`.
- Bench rows labelled `load` (`handoff_bench --load`) feed only the receiver-under-load section.
- `results/aws/a/bench_link.jsonl` (run 1) overstates KV encode (its sender did not sync after prefill); use run 2's `bench_link_run2.jsonl`.
- In `--causal`, later files win for a format both have (so the controls go after the midterm's files).
- One model per `--longqa` run; analyze refuses to mix them.

Controller profiles (`profiles/`) are fit with `uv run python -m kvnet.controller fit` on one fold of the
items (even item ids for GSM8K, alternating within length buckets for long documents); the other fold stays
held out for the replay and the live runs. A profile records the model it was fit on, and the agent refuses
one fit on a different model.

---

## 6. Output records

Each experiment writes **one JSON line per question** (sender side):

| field | meaning |
|---|---|
| `item_id`, `task`, `model`, `fmt` | which question, model, and format |
| `n_ctx_tokens`, `payload_bytes` | tokens in the sender's message, bytes on the wire |
| `kv_positions` | KV positions actually shipped (fewer than `n_ctx_tokens` for position-dropping formats) |
| `transport`, `stripes`, `pipeline` | the path the message took: `codec` or `fast` (`kvnet.fastkv`), TCP connections, which sides pipelined |
| `f1`, `em`, `doc_tokens`, `lb_id` | `--task longqa` only: LongBench scores, document length, item id (`n_ctx_tokens` = shipped length) |
| `lq_subset` | `--task longqa` only: the LongBench-E set (`multifieldqa_en_e`, `hotpotqa_e`, `2wikimqa_e`) |
| `answer_logprob`, `answer_min_prob` | `--task longqa` only: the receiver's confidence in its answer (mean log-probability of its tokens; the least likely one's probability) |
| `t_sender_gen` | sender agents' time (text: writing; KV: latent steps) |
| `t_encode`, `t_xfer`, `t_decode` | serialization, network (send → ack), deserialization |
| `t_recv_gen` | Judger time (prefill + answer) |
| `t_recv_prefill` | part of `t_recv_gen` spent re-prefilling shipped tokens (`chain_text`, `doc_text`; 0 otherwise) |
| `t_e2e` | sum of the above |
| `correct`, `pred`, `gold`, `answer` | grading and the Judger's full output |
| `bw_mbps`, `rtt_ms`, `load` | link and receiver-load labels when run under `netem` / next to `kvnet.gpu_load` |
| `segment`, `schedule` | `--schedule` runs only: which segment of the schedule the message ran in |
| `oom`, `error` | the receiver ran out of GPU memory on this message: the row keeps what was sent (`payload_bytes`, `t_xfer`), not an answer or receiver times; analyze lists such rows and leaves them out, and a rerun does not retry them |
| `controller`, `t_decide` | `--policy cost` only: its choice, predictions and link/load estimates; its decision time (counted in `t_e2e`) |

`kvnet.handoff_bench` rows (one per context length and repetition) and iperf3 `-J` files have their own
shapes; `kvnet.analyze` reads them as they are.

---

## 7. Committed raw results

`results/` is git-ignored; the midterm's raw files were added with `git add -f` so every figure can be
rebuilt without a GPU. `scripts/aws.sh pull` copies everything on the hosts, so a pull can bring back files
that are not committed (e.g. logs); commit only what an analysis reads.

| files | what |
|---|---|
| `results/aws/a/compute_a.jsonl`, `results/aws/b/compute_b.jsonl` | compute pass: text and latent-only on a; full, int8, int4, top-k on b |
| `results/aws/a/bw.jsonl` | bandwidth pass |
| `results/aws/a/spot_bw{25,1000}.jsonl` | spot check |
| `results/aws/{a,b}/bench_run2_*.jsonl`, `results/aws/a/bench_link_run2.jsonl`, `results/aws/a/iperf_run2_*.json` | send state vs recompute (run 2) |
| `results/aws/{a,b}/causal_{a,b}.jsonl` | causal test |
| `results/aws/{a,b}/bench_load_*.jsonl`, `results/aws/{a,b}/stress_*.jsonl` | receiver under load |
| `results/aws/a/iperf_sustain_P8.json` | sustained bandwidth |
| `results/aws/a/controller_live_bw*.jsonl` | the controller live on GSM8K |
| `results/aws/a/longqa_bw{0,1000}.jsonl` | long-document pilot |
| `results/jev.jsonl` | Jev's per-question scores (`kvnet.jev`) |
| `results/midterm/` | the midterm's tables (`summary.md`) and figures |

Not read by any analysis (kept as the raw record): `results/aws/{a,b}/bench_{a,b}.jsonl` and
`results/aws/a/bench_link.jsonl` (benchmark run 1, superseded by run 2; see section 5) and
`results/aws/a/t7_cross.jsonl` (a 6-question cross-machine smoke test from before the compute pass).
