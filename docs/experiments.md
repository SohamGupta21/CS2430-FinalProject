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

Needs an AWS account with GPU quota in us-east-1: **"Running On-Demand G and VT instances"** (new accounts start
at 0; request it in Service Quotas, it can take days). The project's account has 8 vCPUs of it and, separately, 8 of
**"All G and VT Spot Instance Requests"**: one pair of `*.xlarge` machines each (any of g4dn, g6, g6e), so two pairs run
at once, one on demand and one as spot (section 4). A T4 pair costs ~$1.05/hr; stopped machines ~$0.02/hr (disks). The
midterm cost ~$10 in total. `scripts/aws.sh check` shows your login, both quotas, and whether the IAM policy lets you
launch a type on demand and as spot and cancel a spot request (dry runs: it launches nothing).

The machines live in Soham's AWS account (course credits). Each teammate gets their **own** scoped login;
nobody shares keys.

- **Soham (once per teammate):** add them as a GitHub collaborator; create an IAM user with the
  `kvnet-gpu-only` inline policy (copy it from user `yash`); send the access key privately. The policy allows
  only: describe/quotas/budget reads; launch `g4dn.xlarge`, `g6.xlarge` or `g6e.xlarge` tagged `Project=kvnet`; start/stop/terminate
  `kvnet`-tagged instances; Instance Connect SSH as `ubuntu`; opening SSH on the `kvnet` security group;
  reading the Jev key from SSM (`/kvnet/jev_key`). A spot pair (`SPOT=1`, section 4) also needs, in the same
  policy: `ec2:RunInstances` on `spot-instances-request/*` (request tag `Project=kvnet`), `ec2:CreateTags` on
  `spot-instances-request/*` (condition `ec2:CreateAction=RunInstances`), and `ec2:CancelSpotInstanceRequests` on
  `spot-instances-request/*` tagged `Project=kvnet` (`down` cancels before terminating); `scripts/aws.sh check` shows
  whether they are there.
  Revoke anytime: IAM → Users → delete their access key. A $50/month budget alert emails Soham.
- **Teammate:**

```bash
aws configure --profile kvnet        # access key + secret from Soham; region us-east-1
export AWS_PROFILE=kvnet
scripts/aws.sh up                    # start the 2 machines (or create them), open SSH for your IP, write .aws_hosts
scripts/aws.sh sync                  # copy the repo to both and install the environment
scripts/aws.sh ssh a 'nvidia-smi -L' # should print "Tesla T4"
scripts/aws.sh pull                  # copy both machines' results/ to results/final_raw[_<pair>]/{a,b}/ (or DEST=...)
scripts/aws.sh stop                  # always stop when done; `down` deletes the machines and their disks
```

- SSH uses **EC2 Instance Connect**: your personal key `~/.ssh/kvnet_ed25519` (created on first use) is
  pushed with your own AWS credentials for 60 s before each connection.
- The security group only allows SSH from the IP that ran `up`; if your IP changes, rerun `scripts/aws.sh up`.
  `up` tries each zone until both machines fit in one (g4dn capacity varies).
- Every pass is **resumable**: rerun the same command after a crash or a dropped connection, and finished
  items are skipped. Each script prints its plan and time estimate first.
- **Jev key** (only for `kvnet.jev`): set `JEV_API_KEY` or put it in `~/.config/kvnet/jev_key`; never commit it.
  Teammates fetch it from SSM with their own IAM login:
  `mkdir -p ~/.config/kvnet && aws ssm get-parameter --region us-east-1 --name /kvnet/jev_key --with-decryption --query Parameter.Value --output text > ~/.config/kvnet/jev_key && chmod 600 ~/.config/kvnet/jev_key`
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

**Final (built and tested off AWS, not run yet): a fresh session that re-runs everything the final report shows**
(order, commands and times in [section 4](#4-the-final-runs-in-order); outputs in `results/final_raw/{a,b}/`):

| experiment | script | output | analyze flag |
|---|---|---|---|
| GSM8K, items 101-300: every format, the causal variants and size-matched controls, one pass | `midterm_pass.sh` (gsm8k) | `gsm8k_{a,b}.jsonl` | `--compute`, `--causal` |
| bandwidth pass; spot check | `bw_pass.sh`; `spot_check.sh` (FIRST=101) | `bw.jsonl`; `spot_bw{25,1000}.jsonl` | `--bw`; `--spot` |
| the controller live on GSM8K | `midterm_pass.sh` (controller, FIRST=101) | `controller_live_bw*.jsonl` | `--live` |
| receiver under load; sustained bandwidth | `midterm_pass.sh` (stress, sustain) | `bench_load_*`, `stress_*`, `iperf_sustain_P8.json` | `--bench`, `--stress`, `--sustain` |
| send state vs recompute, 2 ms and 50 ms | `bench_pass.sh` (TAG=final; RTT=50) | `bench_final_*`, `bench_link_final[_rtt50].jsonl`, `iperf_final_*` | `--bench`, `--iperf` |
| what netem delivers at 2-6 Gbps and 50 ms | `link_check.sh` | `linkcheck*.json` (read the printout) | |
| KV-of-text end to end | `midterm_pass.sh` (kvtext) | `chain_{a,b}.jsonl`, `spot_bw0.jsonl` | `--compute` (own section), `--spot` |
| MultiFieldQA, 149 documents, links and load | `longqa_full.sh` | `lqfull_bw*.jsonl` | `--longqa` |
| the controller live on documents; under changing conditions | `longqa_controller.sh`; `longqa_dynamic.sh` | `lqctl_*`; `lqdyn_{fixed,cost}.jsonl` | `--longqa_live`; `--longqa_dynamic` |
| HotpotQA (multi-passage); Qwen3-4B and 0.6B on documents | `longqa_full.sh` (SUBSET; MODEL) | `hotpot_bw*.jsonl`; `lqfull4b_bw*`, `lqfull06b_bw*` | `--longqa_extra` |
| L4 and L40S pairs: send state vs recompute, documents (1.7B; 8B on L40S), the controller live with the T4 profile | `bench_pass.sh`, `longqa_full.sh`, `longqa_controller.sh` | `results/final_raw_<pair>/` | `--bench_extra`, `--longqa_extra`, `--longqa_live` |
| GSM8K with Qwen3-8B (L40S pair) | `midterm_pass.sh` (gsm8k, MODEL, GSM8K_TAG=gsm8k8b) | `gsm8k8b_{a,b}.jsonl` | `--compute_extra` |
| Jev on the same GSM8K items | `kvnet.jev` (laptop) | `jev.jsonl` | `--jev` |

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
DEST=results/aws scripts/aws.sh pull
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

A fresh session: every result in the final report comes from it, none from the midterm's files. Three machine pairs:
T4 (everything, with Qwen3-0.6B, 1.7B and 4B), L4 and L40S (the experiments that change with hardware, plus Qwen3-8B,
which needs more than a T4's 16 GB). Accuracy depends on the model, not the machine, so the other pairs re-run timing,
not every accuracy measurement. The Judger samples its GSM8K answers, so one pass is one draw of every answer: each
GSM8K pass runs three times (seeds 42, 43, 44) and accuracy is averaged over the draws. Timing stays with seed 42, so
the extra draws can run anywhere: 1.7B's run on the L40S pair next to 8B's (~2.7x a T4's memory bandwidth, which bounds
decoding one question at a time; the analysis names each draw's GPU). Each step is resumable and prints its plan first.
GSM8K uses test items 101-300, which no midterm analysis looked at. Results come back to `results/final_raw/{a,b}/`
(T4) and `results/final_raw_<pair>/{a,b}/` (never `results/aws/`, which holds the committed midterm files).

**Two pairs at once: ~34 h, instead of ~64 h one pair after another** (machine time ~64 h either way; cost is not a
constraint, ~$150 at on-demand prices, less with spot). The quotas fit one `*.xlarge` pair on demand and one as spot
(section 1). On demand: the T4 pair (~28 h), then the L4 pair (~5.5 h). As spot, at the same time: the L40S pair
(~30 h). The T4 pair is on demand because everything else is compared with it; the L40S plan has slack to absorb a
reclaim. A spot pair (`SPOT=1`) can be reclaimed by AWS with two minutes' notice: that stops its machines (disks and
results stay), AWS starts them again when it has capacity, and the session carries on by itself (a boot hook on host
a; a step that failed because b went away waits for b and runs again). If `scripts/aws.sh check` says spot launches are
denied, or AWS has no spot capacity, run the L40S pair on demand after the L4 pair (~64 h in all). The L4 and L40S plans
end with the controller on the T4 pair's document profile; that step waits until `aws.sh profiles` brings it.
An increase of the on-demand quota to 56 vCPUs is requested (case 179591409900353); until it is approved, at most
one pair runs on demand (stop it before launching the next) and one as spot.

**How to run it: one session per machine pair, run by host a.** `scripts/session.sh` holds the steps in the tables
below and runs them on host a, which drives host b over the private network (set up by `aws.sh sync`; no extra AWS
permissions). Once started, the laptop can sleep or shut down; it only starts each pair's session, checks on it, hands
the T4 profile on, pulls the results and stops the pair. With two pairs up, give every `aws.sh` command its `PAIR`
(each pair keeps its own hosts file):

```bash
export AWS_PROFILE=kvnet                                                  # the project's account (section 1)
scripts/aws.sh check                                                      # login, quotas, launch permissions (dry runs)
# on demand: the T4 pair
PAIR=t4 scripts/aws.sh up && PAIR=t4 scripts/aws.sh sync && PAIR=t4 scripts/aws.sh fresh
PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start t4'        # ~28 h, unattended
# at the same time, as spot: the L40S pair
SPOT=1 PAIR=l40s TYPE=g6e.xlarge scripts/aws.sh up && PAIR=l40s scripts/aws.sh sync && PAIR=l40s scripts/aws.sh fresh
PAIR=l40s scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start l40s'    # ~30 h; its last step waits for the T4 profile
# any time, either pair: steps done, the current one, the log
PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'
# once the T4 status lists fit_docs (~19.5 h in): its document profile, to the L40S pair
PAIR=l40s scripts/aws.sh profiles
# T4 session done: pull it, stop it, and start the L4 pair on the on-demand quota it frees
PAIR=t4 scripts/aws.sh pull && PAIR=t4 scripts/aws.sh stop
PAIR=l4 TYPE=g6.xlarge scripts/aws.sh up && PAIR=l4 scripts/aws.sh sync && PAIR=l4 scripts/aws.sh fresh && PAIR=l4 scripts/aws.sh profiles
PAIR=l4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start l4'        # ~5.5 h
PAIR=l4 scripts/aws.sh pull && PAIR=l4 scripts/aws.sh stop
PAIR=l40s scripts/aws.sh pull && PAIR=l40s scripts/aws.sh stop                # once its status says every step is done
uv run python -m kvnet.jev --first 101 --max_samples 301 --out results/final_raw/jev.jsonl   # laptop, needs the Jev key
scripts/analyze_final.sh
```

After AWS reclaims and restarts a spot pair, its machines have new public addresses: `PAIR=l40s scripts/aws.sh up`
finds them again (it starts the existing machines, never new ones). Stopping a spot pair yourself keeps its request
(disabled) until `PAIR=l40s scripts/aws.sh down`, which cancels it before terminating the machines; to keep a spot
session from starting again after a restart, `session.sh stop` it first.

A step that fails stops the session (the log says which); fix it and `start` again: finished steps are skipped and the
failed one resumes (the steps whose outputs only append, `bw` and `bench*`, move a failed try's files aside as
`<file>.partial-<time>` and start over; so does a loaded pass whose stressor died: its rows ran partly unloaded).
Fixing code means `scripts/aws.sh sync` from the laptop, then `start`; sync leaves the hosts' results, set-aside
sessions and fitted profiles alone, and a start restores a fitted profile from `results/` if it is missing. What to look at when something goes wrong: `results/session_<plan>.log` (every step's output),
each script's own log next to its results (`*.sender.log` for the GSM8K pass, `spot_bw*.log`, `bw_pass.log`,
`*_receiver.log`, `bench*_final*.log`, `lqfull.log` ...), and `results/session_<plan>_manifest.jsonl` (the commit,
instance type, GPU, driver and library versions of every start). A run killed mid-write leaves at most a half-written
last row: readers skip it with a warning and the resumed run starts on a fresh line. `scripts/session.sh plan t4` lists the steps without running anything. The tables say what each
step does; the commands in them also work by hand from the laptop (then it must stay awake and online for the
synchronous ones).

**The T4 pair, on demand: transport and GSM8K**

| # | what | command | ~min |
|---|---|---|---|
| 0 | hosts up, code synced, old results moved aside on the hosts (so nothing resumes from or appends to them) | `PAIR=t4 scripts/aws.sh up && PAIR=t4 scripts/aws.sh sync && PAIR=t4 scripts/aws.sh fresh` | 15 |
| 1 | self-checks on the GPU: the pipelined path, every transport, KV parity, KV-of-text on 1.7B fp16 | `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'` | 12 |
| 2 | send state vs recompute (0.6B, 1.7B and 4B, with the pipelined hand-off), then the same hand-offs on a 50 ms link | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh`, then `RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"` | 70 |
| | *freeze the transport: if step 1 or 2 shows a problem with the pipelined path, fix it or turn it off (`--pipeline off`) now* | | |
| 3 | the bandwidth pass (the link model the GSM8K profile uses), then what netem delivers; before 3b, so nothing shares the CPUs whose encode/decode times the profile fits | `scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"`; `scripts/link_check.sh "6000:2 4000:2 3000:2 2000:2 0:50 1000:50"`; `TUNE=1 scripts/link_check.sh "0:50 1000:50"` | 75 |
| 3b | the GSM8K pass: every format and the causal variants with their size-matched controls, items 101-300 split across both hosts, detached (it can run overnight) | `STEPS=gsm8k scripts/midterm_pass.sh` | 625 |
| 4 | spot check: real a -> b runs under netem, against compute + link model | `FIRST=101 scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"` | 40 |
| 5 | fit the GSM8K profile on the pass's even items; commit; sync | `PAIR=t4 scripts/aws.sh pull`; `uv run python -m kvnet.controller fit --compute results/final_raw/a/gsm8k_a.jsonl,results/final_raw/b/gsm8k_b.jsonl --bw results/final_raw/a/bw.jsonl --out profiles/qwen3-1.7b_t4_final.json` | 5 |
| 6 | the controller live on held-out odd items | `FIRST=101 PROFILE=profiles/qwen3-1.7b_t4_final.json STEPS=controller scripts/midterm_pass.sh` | 20 |
| 7 | receiver under GPU load; sustained bandwidth | `STEPS="stress sustain" scripts/midterm_pass.sh` | 20 |
| 8 | KV-of-text end to end, items 101-200: tokens vs cache, then 10 items a -> b on the final transport | `STEPS=kvtext scripts/midterm_pass.sh` | 130 |

**The T4 pair, continued: documents** (by hand from the laptop these are synchronous over ssh: keep it awake, `caffeinate -i` on macOS)

| # | what | command | ~min |
|---|---|---|---|
| 9 | MultiFieldQA, all 149 documents: every format unshaped, text vs cache at 6/4/2 Gbps (or the links step 3 showed netem holds), loaded unshaped and at 4 Gbps (the fixed baselines of step 11's loaded runs) | `LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh` | 170 |
| 10 | fit the long-document profile on its fit half (the L4 and L40S pairs' last step waits for it: `PAIR=l40s scripts/aws.sh profiles`) | `PAIR=t4 scripts/aws.sh pull`; `uv run python -m kvnet.controller fit --compute results/final_raw/a/lqfull_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_final.json` | 5 |
| 11 | the controller live on held-out documents, receiver alone and loaded | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 4000"` | 30 |
| 12 | the controller live while link and load change | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_dynamic.sh` | 25 |
| 13 | HotpotQA (multi-passage), all 251 documents of 1k-16k tokens: every format unshaped, text vs cache at 4 Gbps | `SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "4000"` | 145 |
| 14 | Qwen3-4B on MultiFieldQA, all 149 documents, at 4 / 2 / 1 Gbps (around 4B's lower break-even; no loaded pass: two copies do not fit a T4) | `MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links" scripts/longqa_full.sh "4000 2000 1000"` | 265 |
| 14b | Qwen3-0.6B on MultiFieldQA, 100 documents, at 6 Gbps (the same cache bytes per token as 1.7B, less compute per token) | `MODEL=Qwen/Qwen3-0.6B TAG=lqfull06b N=100 STEPS="all links" scripts/longqa_full.sh "6000"` | 60 |
| 15 | Jev on the same GSM8K items (laptop, any time; needs the key) | `uv run python -m kvnet.jev --first 101 --max_samples 301 --out results/final_raw/jev.jsonl` | 5 |
| 16 | pull; stop the T4 pair (the L4 pair takes its on-demand quota) | `PAIR=t4 scripts/aws.sh pull`, `PAIR=t4 scripts/aws.sh stop` | 10 |

**The L4 pair, on demand after the T4 pair** (`g6.xlarge`: 24 GB, network up to 10 Gbps; ~5.5 h)

| # | what | command | ~min |
|---|---|---|---|
| 17 | L4 pair up, synced, empty results, the T4 profiles; self-checks on its GPU | `PAIR=l4 TYPE=g6.xlarge scripts/aws.sh up`, then `sync`, `fresh` and `profiles` (each with `PAIR=l4`); `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'` | 30 |
| 18 | what its link delivers, shaped and sustained (the NIC is rated "up to" 10 Gbps: burst credits may run out) | `scripts/link_check.sh "8000:2 4000:2 2000:2"`; `STEPS=sustain scripts/midterm_pass.sh` | 16 |
| 19 | send state vs recompute (0.6B, 1.7B, 4B) | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh` | 60 |
| 20 | MultiFieldQA, 149 documents, links, and load at the controller's links | `LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "8000 4000 2000"` | 140 |
| 21 | the controller live with the **T4** profile (does it carry over to other hardware? its load estimate absorbs the faster GPU; waits for the profile if step 17's `profiles` came before fit_docs) | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 4000"` | 30 |
| 22 | pull; stop | `PAIR=l4 scripts/aws.sh pull`, `PAIR=l4 scripts/aws.sh stop` | 10 |

**The L40S pair, as spot alongside the T4 pair** (`g6e.xlarge`: 48 GB, network up to 20 Gbps; ~30 h)

| # | what | command | ~min |
|---|---|---|---|
| 23 | L40S pair up (spot), synced, empty results; self-checks, including on Qwen3-8B | `SPOT=1 PAIR=l40s TYPE=g6e.xlarge scripts/aws.sh up`, then `sync` and `fresh` (each with `PAIR=l40s`); `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all'` | 35 |
| 24 | what its link delivers, shaped and sustained (rated "up to" 20 Gbps) | `scripts/link_check.sh "16000:2 8000:2 4000:2"`; `STEPS=sustain scripts/midterm_pass.sh` | 16 |
| 25 | send state vs recompute (0.6B to 8B) | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" scripts/bench_pass.sh` | 80 |
| 26 | GSM8K with Qwen3-8B, items 101-200 (two copies fit one L40S): every format and the causal variants | `STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" scripts/midterm_pass.sh` (if 8B's answers look broken in fp16, rerun with `DTYPE=bfloat16`) | 240 |
| 27 | MultiFieldQA, 149 documents with 1.7B, links, and load at the controller's links; the same with 8B, links only | `LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "16000 8000 4000"`; `MODEL=Qwen/Qwen3-8B TAG=lqfull8b STEPS="all links" scripts/longqa_full.sh "8000 4000 2000"` | 320 |
| 28b | the 8B GSM8K pass twice more, seeds 43 and 44 | `SEED=43 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" scripts/midterm_pass.sh`, then `SEED=44 ...` | 480 |
| 28c | the 1.7B GSM8K pass (step 3b) twice more, seeds 43 and 44: every answer drawn again (accuracy over three draws; timing stays with the T4's seed 42) | `SEED=43 STEPS=gsm8k scripts/midterm_pass.sh`, then `SEED=44 ...` -> `gsm8k_s43_{a,b}.jsonl`, `gsm8k_s44_{a,b}.jsonl` | ~600 (est.; 1250 on the T4) |
| 28 | the controller live with the **T4** profile (last: it waits until `PAIR=l40s scripts/aws.sh profiles` has brought it) | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 8000"` | 30 |
| 29 | pull; stop; analyze everything | `PAIR=l40s scripts/aws.sh pull`, `PAIR=l40s scripts/aws.sh stop`, `scripts/analyze_final.sh` | 15 |

`midterm_pass.sh` waits for its detached jobs; stopping it (Ctrl-C, or `session.sh stop`) leaves them running on the
hosts, and rerunning the same command waits again. A dropped connection stops the synchronous
document steps on purpose (no sender left running on a link the exit trap has reset): rerun the same command and
finished documents are skipped. Under GPU load, a document the receiver cannot fit is recorded as `oom` and skipped
(analyze lists them). Commit the pulled `results/final_raw/` with `git add -f` once the session is done.

---

## 5. Analysis

```bash
uv run python -m kvnet.verify results/final_raw results/final_raw_l4 results/final_raw_l40s   # check the pulled results
scripts/analyze_final.sh      # the final report: only results/final_raw/, into results/final/ (runs kvnet.verify first)
scripts/analyze_midterm.sh    # the midterm, from the committed results/aws/, into results/midterm_check/
```

`kvnet.verify` checks, per machine pair, that every file its session writes is there, every row parses and appears
once, every format finished the same items, no time is negative or missing, and the session recorded every step; it
exits 1 on a problem (formats with fewer items and out-of-memory rows are warnings). In the analysis, a section that
raises becomes a note in `summary.md` (traceback on stderr) instead of ending the run, the failed sections are listed at
the end, and the exit status is nonzero.

Both print the `kvnet.analyze` command they run. `analyze_final.sh` needs the GSM8K pass and the bandwidth pass and
lists any other input it did not find (those sections are left out). The L4 and L40S pairs' runs (`results/final_raw_l4/`,
`results/final_raw_l40s/`) go into the `*_extra` flags: benchmarks into `--bench_extra` (break-even per GPU and model,
formula vs measured, fig16), other models' GSM8K passes into `--compute_extra` (accuracy per model), document runs into
`--longqa_extra` (per GPU, model and dataset), controller live runs into `--longqa_live` (each against its own fixed run).
The extra seeds' GSM8K passes (`*_s<seed>_*`) go into `--compute_seeds`: per model, accuracy averaged over the draws with
95% intervals over questions, the noise floor (how far one format's accuracy moves between draws), paired differences
between formats, the causal outcomes, escalation and the replayed controller over the draws. The link checks go into
`--linkcheck`. Two checks of what accuracy depends on run on every pull: answers that must be identical (the same
document as cache and as re-read text, across links, under load, live vs fixed; GSM8K a -> b vs loopback) and how often
an answer stopped at its token cap. The GSM8K pass goes into both `--compute` and
`--causal`: its causal variants share each item's generation with every other KV format. The HotpotQA and Qwen3-4B
runs go into `--longqa_extra` (one section per dataset and model, plus whether the MultiFieldQA profile carries over).
`analyze_midterm.sh` regenerates the midterm's sections; since the midterm, the Jev comparison was corrected (random
routing now sends the same number of items) and sections were added.

Rules the scripts follow, if you call `kvnet.analyze` by hand:

- The midterm's `causal_*` files never go in `--compute` (their `kv_full` rows would replace the compute pass's); the
  final GSM8K pass is one pass, so it goes in both.
- Bench rows labelled `load` (`handoff_bench --load`) feed only the receiver-under-load section.
- `results/aws/a/bench_link.jsonl` (midterm run 1) overstates KV encode (its sender did not sync after prefill); use run 2's.
- One model and one dataset per `--longqa`; other sets go in `--longqa_extra`.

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
| `seed`, `answer_cap` | the sender's `--seed` (also the Judger's sampling seed, sent with each message); the receiver's answer token limit (compare with `n_answer_tokens`) |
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
