# Running the experiments

Every measurement runs on a pair of AWS GPU machines: **a** is the sender (Planner, Critic, Refiner) and **b** the
receiver (Judger). The midterm used one pair of `g4dn.xlarge` (NVIDIA T4); the final session adds an L4 pair
(`g6.xlarge`) and an L40S pair (`g6e.xlarge`). You drive them from your laptop with the scripts in
[`scripts/`](../scripts/); results come back to `results/` (the midterm's to `results/aws/{a,b}/`, the final
session's to `results/final_raw*/{a,b}/`), and `kvnet.analyze` turns them into tables and figures. Nothing here needs a
GPU on the laptop.

Contents: [access](#1-access-and-machines) · [experiments](#2-the-experiments) ·
[midterm commands](#3-midterm-passes-done) · [final runs](#4-the-final-runs-in-order) ·
[analysis](#5-analysis) · [record format](#6-output-records) · [committed results](#7-committed-raw-results) ·
[ext runs](#8-the-ext-runs-after-the-final-ones)

---

## 1. Access and machines

Needs an AWS account with GPU quota in us-east-1: **"Running On-Demand G and VT instances"** (new accounts start
at 0; request it in Service Quotas, it can take days). The project's account has 8 vCPUs of it: one pair of `*.xlarge`
machines at a time (any of g4dn, g6, g6e), so the final runs use one pair after another (section 4). A T4 pair costs
~$1.05/hr; stopped machines ~$0.02/hr (disks). The midterm cost ~$10 in total. `scripts/aws.sh check` shows your login,
the quota, and whether the IAM policy lets you launch a type (a dry run: it launches nothing).

`scripts/aws.sh sync` also prepares both machines for a long unattended run (`scripts/host_setup.sh`, kept across
restarts): no automatic package updates (apt's timers off, the NVIDIA/CUDA packages held: an NVIDIA upgrade mid-run
breaks CUDA until a reboot) and the same TCP settings for every run and format: 256 MB buffer ceilings (Ubuntu's ~4-6 MB
caps one stream near 0.5 Gbps at 50 ms) and no slow-start restart after idle (an agent's message follows seconds of
compute, while the bandwidth pass whose model predicts transfers sends back to back). The midterm ran Linux defaults.

The machines live in Soham's AWS account (course credits). Each teammate gets their **own** scoped login;
nobody shares keys.

- **Soham (once per teammate):** add them as a GitHub collaborator; create an IAM user with the
  managed policy `kvnet-gpu-only` attached (plus `kvnet-coordinator-launch` if they launch the coordinator);
  send the access key privately. `kvnet-gpu-only` allows
  only: describe/quotas/budget reads; launch `g4dn.xlarge`, `g6.xlarge` or `g6e.xlarge` tagged `Project=kvnet`; start/stop/terminate
  `kvnet`-tagged instances; Instance Connect SSH as `ubuntu`; opening SSH on the `kvnet` security group;
  reading the Jev key from SSM (`/kvnet/jev_key`). `kvnet-coordinator-launch` adds: launch a `t3.micro`
  tagged `Project=kvnet` and pass it the `kvnet-coordinator` role.
- **Always-on coordinator (optional):** IAM role + instance profile `kvnet-coordinator` (EC2 trust) carries the same
  `kvnet-gpu-only` policy, so a `t3.micro` launched with `--iam-instance-profile Name=kvnet-coordinator`,
  `--security-group-ids <kvnet SG>` and tag `Project=kvnet` can run `scripts/run_pairs.sh` without a laptop. It gets
  AWS credentials from the role (no keys on the box); Instance Connect and the SG's intra-group rule cover SSH to the pairs.
- **Regions:** the policies cover `us-east-1`, `us-east-2` and `us-west-2` (anything else is denied). Each has a
  `kvnet` security group (all traffic within the group): us-east-1 `sg-04eac70ce4531beb8`, us-east-2
  `sg-05c536071b7f22df2`, us-west-2 `sg-086d4695835105e19`. On-Demand G quota: us-east-1 8 (56 requested),
  us-east-2 and us-west-2 8 requested (Dec 1). AMI IDs differ per region; look up the Deep Learning AMI in each.
- **Debugging a denied dry run:** teammates can run `aws sts decode-authorization-message --encoded-message <msg>`
  on the encoded message to see the exact action and resource that was refused.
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
| causal test of the Critic-template copying | `measure.sh` (causal) | 87 min | `causal_{a,b}.jsonl` | `--causal` |
| receiver under GPU load (`kvnet.gpu_load` next to the hand-off) | `measure.sh` (stress) | 12 min | `bench_load_{a,b}.jsonl`, `stress_{a,b}.jsonl` | `--bench`, `--stress` |
| sustained 8-stream bandwidth | `measure.sh` (sustain) | 6 min | `iperf_sustain_P8.json` | `--sustain` |
| the controller live on GSM8K | `measure.sh` (controller) | 20 min | `controller_live_bw{10,100,1000}.jsonl` | `--live` |
| long-document QA pilot (20 documents, 2 links) | `longqa_pilot.sh` | 21 min | `longqa_bw{0,1000}.jsonl` | `--longqa` |

**Original final GPU session (completed).** The later extension is described in section 8.
(order, commands and times in [section 4](#4-the-final-runs-in-order); outputs in `results/final_raw/{a,b}/`):

| experiment | script | output | analyze flag |
|---|---|---|---|
| GSM8K, items 101-300: every format, the causal variants and size-matched controls, one pass | `measure.sh` (gsm8k) | `gsm8k_{a,b}.jsonl` | `--compute`, `--causal` |
| bandwidth pass; spot check | `bw_pass.sh`; `spot_check.sh` (FIRST=101) | `bw.jsonl`; `spot_bw{25,1000}.jsonl` | `--bw`; `--spot` |
| the controller live on GSM8K | `measure.sh` (controller, FIRST=101) | `controller_live_bw*.jsonl` | `--live` |
| receiver under load; sustained bandwidth | `measure.sh` (stress, sustain) | `bench_load_*`, `stress_*`, `iperf_sustain_P8.json` | `--bench`, `--stress`, `--sustain` |
| send state vs recompute, 2 ms and 50 ms | `bench_pass.sh` (TAG=final; RTT=50) | `bench_final_*`, `bench_link_final[_rtt50].jsonl`, `iperf_final_*` | `--bench`, `--iperf` |
| what netem delivers at 2-6 Gbps and 50 ms | `link_check.sh` | `linkcheck*.json` (read the printout) | |
| KV-of-text end to end | `measure.sh` (kvtext) | `chain_{a,b}.jsonl`, `spot_bw0.jsonl` | `--compute` (own section), `--spot` |
| MultiFieldQA, 149 documents, links and load | `longqa_full.sh` | `lqfull_bw*.jsonl` | `--longqa` |
| the controller live on documents; under changing conditions | `longqa_controller.sh`; `longqa_dynamic.sh` | `lqctl_*`; `lqdyn_{fixed,cost}.jsonl` | `--longqa_live`; `--longqa_dynamic` |
| HotpotQA (multi-passage); Qwen3-4B and 0.6B on documents | `longqa_full.sh` (SUBSET; MODEL) | `hotpot_bw*.jsonl`; `lqfull4b_bw*`, `lqfull06b_bw*` | `--longqa_extra` |
| L4 and L40S pairs: send state vs recompute, documents (1.7B; 8B on L40S), the controller live with the T4 profile | `bench_pass.sh`, `longqa_full.sh`, `longqa_controller.sh` | `results/final_raw_<pair>/` | `--bench_extra`, `--longqa_extra`, `--longqa_live` |
| GSM8K with Qwen3-8B (L40S pair) | `measure.sh` (gsm8k, MODEL, GSM8K_TAG=gsm8k8b) | `gsm8k8b_{a,b}.jsonl` | `--compute_extra` |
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
STEPS="causal stress sustain" scripts/measure.sh
# between the phases, on the laptop: refit the controller's profile with the causal pass's formats too
DEST=results/aws scripts/aws.sh pull
uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
    results/aws/a/causal_a.jsonl results/aws/b/causal_b.jsonl --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4_causal.json
git add -f profiles/qwen3-1.7b_t4_causal.json results/aws && git commit -m "Profile refit with the causal pass"
scripts/aws.sh sync
# phase 2 (~20 min): the live controller with that profile
PROFILE=profiles/qwen3-1.7b_t4_causal.json STEPS=controller scripts/measure.sh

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
GSM8K uses test items 101-300, which no midterm analysis looked at. The GSM8K Judger's answers may run to 4,096 tokens (`kvnet.agent
--judge_tokens`; LatentMAS's 2,048 left 2-10% of the midterm's answers unfinished, more for some formats); each sender
agent keeps LatentMAS's 2,048. Results come back to `results/final_raw/{a,b}/`
(T4) and `results/final_raw_<pair>/{a,b}/` (never `results/aws/`, which holds the committed midterm files).

**One pair at a time, chained: ~64 h** (cost is not a constraint, ~$150). The account's GPU quota fits one
`*.xlarge` pair (section 1), so the pairs run one after another:
T4 (~30 h), L4 (~5.5 h), L40S (~27 h). Two choices keep that short. The 1.7B model's extra GSM8K draws run on the L40S
(not ~21 h on the T4), both at once. And `scripts/run_pairs.sh` (laptop) chains the pairs: it brings each one up,
starts its session, checks on it every 10 min, and when every step is done pulls, stops it and starts the next, so no
hours go by between pairs. The L4 and L40S plans end with the controller on the T4 pair's document profile;
`run_pairs.sh` hands it on (`aws.sh profiles`, from the pulled T4 results). An increase of the on-demand quota to 56
vCPUs is requested (case 179591409900353): if it comes through, the L40S pair can run next to the T4 pair (launched as
`PAIR=l40s TYPE=g6e.xlarge scripts/aws.sh up` while the T4 pair runs, then `aws.sh profiles` once the T4 session has
done fit_docs: ~34 h in all).

**How to run it: one session per machine pair, run by host a.** `scripts/session.sh` holds the steps in the tables
below and runs them on host a, which drives host b over the private network (set up by `aws.sh sync`; no extra AWS
permissions). `scripts/run_pairs.sh` runs the pairs in order from the laptop; keep the laptop awake and online
(`caffeinate -is`, on power) where you can. If it sleeps or goes offline, the sessions carry on on the hosts, and a pair
whose session finished powers itself off 30 minutes after its last step (stopped: disks and results kept), so no
machine sits idle: run it again (or wake it) and it picks up where it was (`results/run_pairs.state`), starting a
stopped pair to pull it. It stops with a notification saying why if a session stops before
its end, leaving that pair running so its logs can be read: fix it, then run it again.

**What stops the run.** A major problem stops the session at once, without retrying, so the run never goes on
collecting results that cannot be used (exit 3 from a step; the session log says FATAL and why):
- a health gate (`kvnet.gate`, after every GSM8K pass, KV-of-text pass, live controller run and document pass): GSM8K
  text or chain_text under 50% correct or kv_full under 30% (a broken model, prompt or grader; the midterm's 1.7B: 89%
  and 81%); a document set's re-read F1 under 0.1; more than 15% of messages out of memory (40% next to the GPU
  stressor; a GPU at its limit on a few of the longest documents is a result, not a broken run); a format finishing
  under 95% of the items the others did (out-of-memory messages count as attempted); accuracy, F1 and out-of-memory
  shares are judged from 10 messages up; a shaped link's cache transfers getting under
  half their setting (NIC credits gone, netem failing; under 70% is a warning); the drift check's same documents
  taking under 0.75x or over 1.33x as long, or under 80% of their answers matching;
- a GPU that stops answering (`nvidia-smi`, checked on both hosts before every step);
- too little disk: each plan starts with `prefetch`, which downloads every model and dataset it needs on both hosts,
  clears caches safe to lose if space is short (apt, old journal logs, pip, uv's unused entries) and stops the session
  unless 10 GB stay free, printing what fills the disk, so a download or space problem shows in the first minutes, not
  hours in. New pairs get 200 GB disks; the T4 pair is the midterm's, with 100 GB. If it is the one short: back up
  what its hosts hold (`PAIR=t4 scripts/aws.sh up`, `DEST=results/t4_old PAIR=t4 scripts/aws.sh pull`; the midterm's
  results are already in `results/aws/`), `PAIR=t4 scripts/aws.sh down` (deletes the old machines and disks), then
  run again: `up` launches a new T4 pair with 200 GB disks (a launch the policy allows; resizing a disk it may not),
  and `run_pairs.sh` sees its host a has no `kvnet/` and starts that pair's session fresh;
- the live controller's loaded link (4 Gbps, 8 Gbps on the L40S) not holding in the link check (`doc_links`; an
  optional step whose one link does not hold uses the highest checked setting below it that does, logged).
Any other failure (a crash, a dropped connection, a download) runs the step again, resuming: twice, 10 minutes apart,
or after host b comes back if it went away; then the session stops. `measure.sh` stops at its first failed step.
Before a fresh pair's session starts, `run_pairs.sh` waits out its boot-time updates and checks both GPUs answer,
rebooting once if an update broke CUDA.

```bash
export AWS_PROFILE=kvnet                                     # the project's account (section 1)
scripts/aws.sh check                                         # login, quota, launch permission, machine image (dry runs)
SMOKE=1 caffeinate -is scripts/run_pairs.sh                  # first: the smoke run, T4 then L40S (~2.5 h with setup)
uv run python -m kvnet.smoke results/smoke_raw*              # READY, or what to fix (then smoke again)
caffeinate -is scripts/run_pairs.sh                          # the real run: T4, L4, L40S, one after another (~64 h)
PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'   # any time: the running pair's steps and log
uv run python -m kvnet.jev --first 101 --max_samples 301 --out results/final_raw/jev.jsonl   # laptop, needs the Jev key
scripts/analyze_final.sh
```

**The smoke run first.** `SMOKE=1` runs each pair's smoke plan (`scripts/session.sh plan smoke_t4`, `smoke_l40s`;
`smoke_l4` with `PAIRS="t4 l4 l40s"`): the real plan on a few GSM8K items, three or four documents and fewer links,
through the same scripts, file names, health gates and handoffs. What only real hardware shows turns up in about an
hour per pair instead of hours into the real run: netem at multi-Gbps settings, first-boot driver updates, disk space,
8B in bfloat16, two 1.7B passes on one L40S, the health gates on real numbers. `kvnet.smoke` lists each step's
duration and outcome, the gates' warnings, accuracy, F1, out-of-memory messages and delivered links per file, and says
READY or what to fix. The smoke results stay in `results/smoke_raw*/`; on the hosts, the real run's `fresh` moves them
aside, and the smoke-fit profiles are moved out of `profiles/` so they never reach the real run.

By hand instead, per pair (`p` = t4, l4, l40s; TYPE g4dn.xlarge, g6.xlarge, g6e.xlarge): `PAIR=p TYPE=... scripts/aws.sh up`,
then `sync`, `fresh` and, for l4 and l40s, `profiles` (each with `PAIR=p`); `PAIR=p scripts/aws.sh ssh a 'cd kvnet &&
scripts/session.sh start p'`; when its status says every step is done, `PAIR=p scripts/aws.sh pull` and `stop`.

**The T4 pair (first): transport and GSM8K**

| # | what | command | ~min |
|---|---|---|---|
| 0 | hosts up, code synced, old results moved aside on the hosts (so nothing resumes from or appends to them) | `PAIR=t4 scripts/aws.sh up && PAIR=t4 scripts/aws.sh sync && PAIR=t4 scripts/aws.sh fresh` | 15 |
| 1 | self-checks on the GPU: the pipelined path, every transport, KV parity, KV-of-text on 1.7B fp16 | `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'` | 12 |
| 2 | send state vs recompute (0.6B, 1.7B and 4B, with the pipelined hand-off), then the same hand-offs on a 50 ms link | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh`, then `RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"` | 70 |
| | *freeze the transport: if step 1 or 2 shows a problem with the pipelined path, fix it or turn it off (`--pipeline off`) now* | | |
| 3 | the bandwidth pass (the link model the GSM8K profile uses), then what netem delivers; before 3b, so nothing shares the CPUs whose encode/decode times the profile fits | `scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"`; `scripts/link_check.sh "6000:2 4000:2 3000:2 2000:2 0:50 1000:50"`; `UNTUNED=1 scripts/link_check.sh "0:50 1000:50"` (Ubuntu's default TCP buffers, for the record) | 75 |
| 3b | the GSM8K pass: every format and the causal variants with their size-matched controls, items 101-300 split across both hosts, detached (it can run overnight) | `STEPS=gsm8k scripts/measure.sh` | 625 |
| 4 | spot check: real a -> b runs under netem, against compute + link model | `FIRST=101 scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"` | 40 |
| 5 | fit the GSM8K profile on the pass's even items; commit; sync | `PAIR=t4 scripts/aws.sh pull`; `uv run python -m kvnet.controller fit --compute results/final_raw/a/gsm8k_a.jsonl,results/final_raw/b/gsm8k_b.jsonl --bw results/final_raw/a/bw.jsonl --out profiles/qwen3-1.7b_t4_final.json` | 5 |
| 6 | the controller live on held-out odd items, on the codec transport its profile and fixed baselines were measured on | `FIRST=101 PROFILE=profiles/qwen3-1.7b_t4_final.json TRANSPORT=codec STEPS=controller scripts/measure.sh` | 20 |
| 7 | receiver under GPU load | `STEPS=stress scripts/measure.sh` | 14 |
| 8 | KV-of-text end to end, items 101-200: tokens vs cache, then 10 items a -> b on the final transport | `STEPS=kvtext scripts/measure.sh` | 130 |

**The T4 pair, continued: documents** (by hand from the laptop these are synchronous over ssh: keep it awake, `caffeinate -i` on macOS)

| # | what | command | ~min |
|---|---|---|---|
| 9 | MultiFieldQA, all 149 documents: every format unshaped, text vs cache at 6/4/2 Gbps (the ones step 3 showed netem holds, at >= 90% with 8 streams: session.sh `doc_links`, decisions in `doc_links.log`; every later document step too), loaded unshaped and at 4 Gbps (the fixed baselines of step 11's loaded runs) | `LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "$(doc_links "6000 4000 2000")"` | 170 |
| 10 | fit the long-document profile on its fit half (the L4 and L40S pairs' last step waits for it: `PAIR=l40s scripts/aws.sh profiles`) | `PAIR=t4 scripts/aws.sh pull`; `uv run python -m kvnet.controller fit --compute results/final_raw/a/lqfull_bw0.jsonl --out profiles/qwen3-1.7b_t4_longqa_final.json` | 5 |
| 10b | drift check: 20 documents, text and cache at 4 Gbps again, just before the live controller (bounds how far the machines moved since step 9's fixed baselines) | `TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000"` | 8 |
| 11 | the controller live on held-out documents, receiver alone and loaded | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 4000"` | 30 |
| 12 | the controller live while link and load change | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_dynamic.sh` | 25 |
| 12b | the same with a second schedule (the first's conditions in other orders and combinations), so the live comparison is two runs, not one | `TAG=lqdyn2 PROFILE=... scripts/longqa_dynamic.sh "14:2000:prefill-loop,14:0:none,14:3000:none,14:0:prefill-loop,14:2000:none"` | 25 |
| 13 | HotpotQA (multi-passage), all 251 documents of 1k-16k tokens: every format unshaped, text vs cache at 4 Gbps | `SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "4000"` | 145 |
| 14 | Qwen3-4B on MultiFieldQA, all 149 documents, at 4 / 2 / 1 Gbps (around 4B's lower break-even; no loaded pass: two copies do not fit a T4) | `MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links" scripts/longqa_full.sh "4000 2000 1000"` | 265 |
| 14b | Qwen3-0.6B on MultiFieldQA, all 149 documents (as 1.7B and 4B), at 6 Gbps (the same cache bytes per token as 1.7B, less compute per token) | `MODEL=Qwen/Qwen3-0.6B TAG=lqfull06b STEPS="all links" scripts/longqa_full.sh "6000"` | 60 |
| 15 | Jev on the same GSM8K items (laptop, any time; needs the key) | `uv run python -m kvnet.jev --first 101 --max_samples 301 --out results/final_raw/jev.jsonl` | 5 |
| 15b | sustained bandwidth, last (300 s at full rate may spend the NIC's burst credits, which no later step then needs) | `STEPS=sustain scripts/measure.sh` | 6 |
| 16 | pull; stop the T4 pair (the L4 pair takes its on-demand quota) | `PAIR=t4 scripts/aws.sh pull`, `PAIR=t4 scripts/aws.sh stop` | 10 |

**The L4 pair (second)** (`g6.xlarge`: 24 GB, network up to 10 Gbps; ~5.5 h)

| # | what | command | ~min |
|---|---|---|---|
| 17 | L4 pair up, synced, empty results, the T4 profiles; self-checks on its GPU | `PAIR=l4 TYPE=g6.xlarge scripts/aws.sh up`, then `sync`, `fresh` and `profiles` (each with `PAIR=l4`); `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'` | 30 |
| 18 | what its link delivers, shaped (the NIC is rated "up to" 10 Gbps: burst credits may run out; the sustained test runs last, step 21b) | `scripts/link_check.sh "8000:2 4000:2 2000:2"` | 10 |
| 19 | send state vs recompute (0.6B, 1.7B, 4B) | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh` | 60 |
| 20 | MultiFieldQA, 149 documents, links, and load at the controller's links | `LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "$(doc_links "8000 4000 2000")"` | 140 |
| 20b | drift check: 20 documents, text and cache at 4 Gbps again, before the live controller | `TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000"` | 8 |
| 21 | the controller live with the **T4** profile (does it carry over to other hardware? its load estimates, one for re-prefill and one for the answer (`kvnet.controller.OnlineLoad`), absorb the faster GPU, and every 20 messages without a re-prefill it tries one if it is predicted within 25%; waits for the profile if step 17's `profiles` came before fit_docs) | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 4000"` | 30 |
| 21b | sustained bandwidth, last | `STEPS=sustain scripts/measure.sh` | 6 |
| 22 | pull; stop | `PAIR=l4 scripts/aws.sh pull`, `PAIR=l4 scripts/aws.sh stop` | 10 |

**The L40S pair (third)** (`g6e.xlarge`: 48 GB, network up to 20 Gbps; ~27 h)

| # | what | command | ~min |
|---|---|---|---|
| 23 | L40S pair up, synced, empty results, the T4 profiles; self-checks, including on Qwen3-8B | `PAIR=l40s TYPE=g6e.xlarge scripts/aws.sh up`, then `sync`, `fresh` and `profiles` (each with `PAIR=l40s`); `scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all'` | 35 |
| 24 | what its link delivers, shaped (rated "up to" 20 Gbps; the sustained test runs last, step 28e) | `scripts/link_check.sh "16000:2 8000:2 4000:2"` | 10 |
| 25 | send state vs recompute (0.6B to 8B) | `TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" scripts/bench_pass.sh` | 80 |
| 26 | GSM8K with Qwen3-8B, items 101-200 (two copies fit one L40S; 8B runs in its native bfloat16 everywhere, `kvnet.agent` BF16_MODELS, smaller models in float16): every format and the causal variants | `STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" scripts/measure.sh` | 240 |
| 27 | MultiFieldQA, 149 documents with 1.7B, links, and load at the controller's links; the same with 8B, links only | `LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "$(doc_links "16000 8000 4000")"`; `MODEL=Qwen/Qwen3-8B TAG=lqfull8b STEPS="all links" scripts/longqa_full.sh "$(doc_links "8000 4000 2000")"` | 320 |
| 28b | the 8B GSM8K pass twice more, seeds 43 and 44 | `SEED=43 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" scripts/measure.sh`, then `SEED=44 ...` | 480 |
| 28c | the 1.7B GSM8K pass (step 3b) twice more, seeds 43 and 44, both at once (two passes per GPU, each on its own receiver port; accuracy only, so their timing is not used): every answer drawn again (accuracy over three draws; timing stays with the T4's seed 42) | `SEED="43 44" STEPS=gsm8k scripts/measure.sh` -> `gsm8k_s43_{a,b}.jsonl`, `gsm8k_s44_{a,b}.jsonl` | ~360 (est.; 1250 on the T4, one after the other) |
| 28d | drift check: 20 documents, text and cache at 8 Gbps again, before the live controller | `TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "8000"` | 8 |
| 28 | the controller live with the **T4** profile (last; it waits for the profile if step 23's `profiles` had none to bring) | `PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json scripts/longqa_controller.sh 149 "0 8000"` | 30 |
| 28e | sustained bandwidth, last | `STEPS=sustain scripts/measure.sh` | 6 |
| 29 | pull; stop; analyze everything | `PAIR=l40s scripts/aws.sh pull`, `PAIR=l40s scripts/aws.sh stop`, `scripts/analyze_final.sh` | 15 |

`measure.sh` waits for its detached jobs; stopping it (Ctrl-C, or `session.sh stop`) leaves them running on the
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
exits 1 on a problem (formats with fewer items and out-of-memory rows are warnings); `analyze_final.sh` saves its report
as `results/final/verify.txt` and `summary.md` opens with its verdict. Conventions the analysis keeps: formats are
compared on the questions or documents every compared format finished; paired tests (McNemar, sign-flip) where the data
are paired, and in the causal and over-draws sections every p-value is also Holm-adjusted over that section's tests;
small checks (10-item spot and KV-of-text runs) carry bootstrap intervals; the long-document replays use the receiver
slowdowns measured on each set's loaded passes (the T4 set's for sets without one); best-fixed and oracle baselines
picked afterwards on the same items are labelled as optimistic. In the analysis, a section that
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
| `correct`, `correct_exact`, `pred`, `gold`, `answer` | grading and the Judger's full output. GSM8K: `correct` compares the boxed answer's number with gold as numbers (`kvnet.grading`; `\boxed{26.00}` is right for 26), `correct_exact` is LatentMAS's string match; the analysis and `controller fit` regrade rows written before `correct_exact` the same way |
| `bw_mbps`, `rtt_ms`, `load` | link and receiver-load labels when run under `netem` / next to `kvnet.gpu_load` |
| `segment`, `schedule` | `--schedule` runs only: which segment of the schedule the message ran in |
| `oom`, `error` | the receiver ran out of GPU memory on this message: the row keeps what was sent (`payload_bytes`, `t_xfer`), not an answer or receiver times; analyze lists such rows and leaves them out, and a rerun does not retry them |
| `controller`, `t_decide` | `--policy cost` only: its choice, predictions and link/load estimates (`load.factor` = re-prefill, `load.answer`, their measured `ratio`; `explore: true` on a message chosen to re-measure a re-prefill); its decision time (counted in `t_e2e`) |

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
| `results/midterm/` | historical midterm output path; regenerate with `scripts/analyze_midterm.sh` (default output `results/midterm_check/`) |

Not read by any analysis (kept as the raw record): `results/aws/{a,b}/bench_{a,b}.jsonl` and
`results/aws/a/bench_link.jsonl` (benchmark run 1, superseded by run 2; see section 5) and
`results/aws/a/t7_cross.jsonl` (a 6-question cross-machine smoke test from before the compute pass).

---

## 8. The ext runs (after the final ones)

The professor's feedback: test the controller on every Figure 1a method on both tasks, not only on text vs the full
cache. The ext runs measure the lossy document caches (`doc_kv_int8`, `doc_kv_int4`, `doc_kv_topk`) next to
`doc_text`, `doc_kv` and `notes` (the compressed-text method for documents). They also run the controller live over all
of them, and over every GSM8K format, on held-out items. Everything they write is new: the final runs' files stay as
they are (section 7, `results/archive/`).

**What each pair runs** (`scripts/session.sh plan ext_t4` etc. print the exact steps):
- **Documents (Qwen3-1.7B, MultiFieldQA):**
  - every method on all 149 documents, unshaped (`extlq_bw0`);
  - on the held-out half, every cache at the shaped links netem holds, and `doc_text` alone at 100 and 10 Mbps, where a
    cache would take minutes per document;
  - every cache next to `kvnet.gpu_load` at two links (the busy receiver's fixed baselines);
  - the controller live over the six methods at a 5-point F1 budget (`EXT_TOL`): idle at 10 Mbps to unshaped, busy at
    the two loaded links;
  - one changing schedule (`longqa_dynamic.sh`, 72 messages, 0.5-4 Gbps on the T4, idle and busy): the controller,
    and every method fixed over the same documents and schedule, notes included (it may pick notes, and notes' F1
    sets the budget there).
- **GSM8K (Qwen3-1.7B):**
  - the controller live on 100 held-out questions (odd items in 101-300) at 10, 100 and 1000 Mbps and unshaped, over
    `GSM_CHOICES` at a 5-point accuracy budget;
  - with a busy receiver, on 40 of them: the controller and the formats within the budget as fixed baselines
    (`FIXED`). Text is left out of those baselines: ~62 s of writing makes it ~3x slower than the rest.
  - The replay baseline (every format on the same questions) is a compute pass: on the T4 the final run's for items
    101-199 (`results/final_raw`, checked by `gsm_drift`: 10 questions again, same machines?) and a new one for
    201-299 (`extgsm`); on the L4 and L40S a new one on all 100 (`extgsm`).
- **Profiles:**
  - The T4 runs on its own profiles. The GSM8K one is the final T4 run's, fit with time parts
    (`profiles/qwen3-1.7b_t4_gsm8k_parts.json`); the document one is fit by `ext_t4` from `extlq_bw0`'s fit half
    (`qwen3-1.7b_t4_longqa_ext.json`).
  - The L4 and L40S run the controller twice on those T4 profiles: self-calibrated (`--calibrate 2`, `extlqcal`,
    `extgsmcal`) and as they are (`extlqt4`, `extgsmt4`), the calibration comparison.
  - A session calibrates once, at its first controller run (idle, unshaped); the later runs reuse those rows
    (`CALIB_OUT`; the decisions record `reused`), so the analysis charges the calibration once. GSM8K calibrates on
    items 102 and 104, the first of the T4 profile's fit half (what `kvnet.simgrid` replays).
- **8B and the other set:**
  - T4: HotpotQA, every method on 251 documents (`exthotpot`).
  - L4: Qwen3-8B benchmark (`bench_ext8b`) and documents (`extlq8b`), last in its plan because 8B on a 24 GB GPU may run
    out of memory on the longest documents. A failure there (exit 3 included) is logged and skipped, not FATAL: the
    session ends and the chain goes on to the L40S.
  - L40S: 8B documents over the plain striped transport (`PIPELINE=off`, `extlq8b`), one pipelined pass on the same
    held-out documents (`extlq8bpipe`, the comparison), and the 8B controller on a profile fit from the striped pass
    (`qwen3-8b_l40s_longqa_ext.json`).

**Estimated hours and cost** (rough: the final runs' per-item times; on-demand list prices, both machines):

| pair | plan | hours | cost |
|---|---|---|---|
| T4 smoke | `ext_smoke_t4`: every new path on a few items, calibration and `PIPELINE=off` included | ~1.5 | ~$2 |
| T4 (g4dn.xlarge) | `ext_t4`: documents ~4, GSM8K live ~6.3 (busy baselines ~2.5 of it), held-out pass 201-299 ~2.2, HotpotQA ~2 | ~15 | ~$16 |
| L4 (g6.xlarge) | `ext_l4`: documents ~3.5, GSM8K ~8.4 (held-out pass ~3.4), 8B ~2.2 | ~14 | ~$23 |
| L40S (g6e.xlarge) | `ext_l40s`: documents ~2.5, 8B ~1.7, GSM8K ~6.8 | ~11 | ~$42 |

About $82 in all. GSM8K dominates: its answers decode one token at a time, only ~1.3x faster on an L4 and ~1.6x on an
L40S than on a T4 (the document runs' notes, decoding at length). If the L40S has no capacity by Saturday 2026-12-12,
report the T4 and L4 only, with 8B from the L4 if it fit there.

**How to run.** Ask Yash before each launch, start, `fresh`, stop or terminate (each costs money or changes AWS
state):

```bash
export AWS_PROFILE=kvnet
EXT=1 SMOKE=1 caffeinate -is scripts/run_pairs.sh        # the T4 smoke (ext_smoke_t4): results/ext_smoke_raw/
uv run python -m kvnet.smoke results/ext_smoke_raw       # every step's minutes, gates, files: fix anything first
EXT=1 caffeinate -is scripts/run_pairs.sh                # T4, L4, L40S in order: results/ext_raw, ext_raw_l4, ext_raw_l40s
PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'   # any time
scripts/analyze_ext.sh                                   # the analysis (results/ext/)
```

`EXT=1` keeps its own state and log (`results/run_pairs_ext.state`, `results/run_pairs_ext.log`; the smoke:
`run_pairs_ext_smoke.*`) and hands the L4 and L40S the T4's ext profile (`PROFILE_TAG=ext scripts/aws.sh profiles`).

**The analysis.** `scripts/analyze_ext.sh` reads the pulled pairs (the missing ones are listed and left out) and writes
`results/ext/`:
- `verify.txt` (`kvnet.verify`: every planned file there, complete, the right model);
- `sim_ext/` (`kvnet.simgrid --ext`: the simulation grid over the ext document setups, every method);
- `live/` (`kvnet.analyze.ext`):
  - the live controller against the best single method within its budget, per pair, task and condition;
  - live against simulated;
  - the T4's profile as is against self-calibrated;
  - Qwen3-8B: per GPU, striped against pipelined, the cache against re-reading by document length;
  - the GSM8K drift check;
  - the changing schedule.

`uv run python -m kvnet.analyze.extension_plots` then draws fig12 onward into `results/archive/ext/ext_run_all_pairs/`.
Smoke run: `PAIRS=T4=results/ext_smoke_raw OUT=$TMPDIR/ext_smoke RESTORE=0 scripts/analyze_ext.sh`.

**What keeps the final runs' results safe:**
- **Before `fresh`:** `run_pairs.sh` lists both hosts' `results/` and stops unless every file there is already pulled
  (by name, in `results/final_raw*`, `smoke_raw*`, `ext_smoke_raw*`, `ext_raw*` or, for the T4, `aws`).
- **First step:** each ext session stops (FATAL) unless both hosts' `results/` hold nothing but its own start files.
- **New names:** every output has one (`extlq*`, `extgsm*`, `controller_ext*`, `extbw`, `extlink*`, `bench_ext8b*`,
  `session_ext_*`), so nothing appends to, resumes from or skips because of an older file. Pulls always name their
  directory (`DEST=results/ext_raw...`).
