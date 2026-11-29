# scripts/

Run everything from the repo root. Scripts marked *laptop* drive both AWS machines over ssh (after
`scripts/aws.sh up && scripts/aws.sh sync`); *host* scripts run on a GPU machine, usually called by the
laptop scripts. Each script's header lists its arguments, environment variables and outputs. How the
experiments fit together: [`docs/experiments.md`](../docs/experiments.md).

**Local**

| script | what |
|---|---|
| `selftest.sh` | every self-check: quick by default (~1 min, CPU), `all` adds both agents end to end (~4 min) |
| `run_pairs.sh` | laptop: the final session's pairs one after another, unattended: up, sync, fresh, the T4 profiles, start, wait, pull, stop, next (resumable: `results/run_pairs.state`) |
| `session.sh` | the final session for one machine pair (`t4`, `l4`, `l40s`), run on host a so the laptop can be off: `start`, `status`, `stop`, `plan`; retries a step after host b went away, and on a spot machine starts again by itself after a restart |
| `analyze_final.sh` | every table and figure of the final report, from the final session alone (`results/final_raw/`) |
| `analyze_midterm.sh` | the midterm's tables and figures from the committed results (also the regression check for analysis changes) |

**Machines**

| script | where | what |
|---|---|---|
| `aws.sh` | laptop | `up` / `use` / `sync` / `fresh` / `ssh a\|b` / `pull` / `profiles` / `check` / `stop` / `down` for a pair of GPU machines: the T4 pair (`PAIR=t4`, the default) or another (`PAIR=l4 TYPE=g6.xlarge`, `PAIR=l40s TYPE=g6e.xlarge`), on demand or as spot (`SPOT=1`); each command acts on `PAIR` (else the active pair), experiment scripts run from the laptop on the active pair |
| `netem.sh` | host | shape this machine's link: bandwidth cap + RTT (`off` to reset) |
| `tcp_tune.sh` | host | raise the TCP buffer ceilings for long fat links (`off` restores) |
| `wait_apt.sh` | host | wait out boot-time apt runs, install iperf3 (called by `bench_pass.sh`) |
| `link_check.sh` | laptop | iperf3 a → b per netem setting: achieved vs set (final run, step 2) |

**Midterm experiments (done; raw outputs committed)**

| script | where | what |
|---|---|---|
| `compute_pass.sh` | host | sender + receiver over loopback, one format after another: accuracy and every non-network time |
| `bw_pass.sh` | laptop | transfer time vs payload size per netem setting (the link model) |
| `spot_check.sh` | laptop | real a → b runs under netem, to validate compute + link model |
| `controller_check.sh` | laptop | the controller live on held-out GSM8K items |
| `bench_pass.sh` | laptop | send state vs recompute per context length, then measured hand-offs per link (rerun with `TAG=final` in the final runs; `RTT=50` for the 50 ms link) |
| `midterm_pass.sh` | laptop | causal test, receiver load, sustained bandwidth, then the live controller; resumable steps (`STEPS=...`); also runs the final runs' size-matched controls and KV-of-text (`STEPS=kvtext`) |
| `longqa_pilot.sh` | laptop | long-document QA pilot: 20 documents, two links |

**Final experiments (built, not run yet)**

| script | where | what |
|---|---|---|
| `longqa_full.sh` | laptop | long-document QA, all 149 documents: every format unshaped, then text vs KV at links around the break-even, optionally next to GPU load; `SUBSET=hotpotqa_e` for multi-passage QA |
| `longqa_controller.sh` | laptop | the controller live on held-out long documents, per link, receiver alone and loaded |
| `longqa_dynamic.sh` | laptop | the controller live while the link and receiver load change between messages |
