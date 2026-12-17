# scripts/

Run everything from the repo root. *Laptop* scripts drive both AWS machines over ssh (after `scripts/aws.sh up && scripts/aws.sh sync`);
they also run on host a, which is how `session.sh` runs them. *Host* scripts run on a GPU machine, called by the others. Each script's
header lists its arguments, environment variables and outputs. How the experiments fit together:
[`docs/experiments.md`](../docs/experiments.md).

**Choose a starting point**

| Goal | Starting point |
|---|---|
| Reproduce the paper on a laptop | `scripts/reproduce-paper` generates all nine figures and Table 1 in paper order. |
| Reproduce paper Figure 5 on a laptop | `scripts/reproduce-figure5` reads the six saved logs. |
| Inspect the other paper findings | [Paper figure index](../README.md#paper-figure-index) maps the published numbers to their evidence. |
| Collect new GPU measurements | [Experiment guide](../docs/experiments.md) covers the original final run and the extension. For Figure 5, use the `docs_dynamic` steps in the three extension plans. |

**Running the final session**

| script | where | what |
|---|---|---|
| `run_pairs.sh` | laptop | the session's machine pairs one after another, unattended: up, sync, readiness, fresh, the T4 profiles, start, wait, pull, stop, next (resumable: `results/run_pairs.state`); `SMOKE=1`: the smoke run first (`kvnet.smoke` reads it) |
| `session.sh` | host a | one pair's plan (`t4`, `l4`, `l40s`), run detached so the laptop can be off: `start`, `status`, `stop`, `plan`; retries a failed step (after host b comes back, if it went away) |
| `aws.sh` | laptop | `up` / `use` / `sync` / `fresh` / `ssh a\|b` / `pull` / `profiles` / `check` / `stop` / `down` for a pair of GPU machines: the T4 pair (`PAIR=t4`, the default) or another (`PAIR=l4 TYPE=g6.xlarge`, `PAIR=l40s TYPE=g6e.xlarge`); each command acts on `PAIR` (else the active pair) |
| `analyze_final.sh` | laptop | tables and figures from the original final session (`results/final_raw*/`), after `kvnet.verify` |
| `analyze_ext.sh` | laptop | rebuilds the extension analysis from the three GPU pairs, including the live changing-schedule measurements |
| `selftest.sh` | anywhere | every self-check: quick by default (~1 min, CPU), `all` adds both agents end to end (~4 min) |

**Measurements** (the steps `session.sh` runs; each also works by hand)

| script | what |
|---|---|
| `measure.sh` | the steps with detached GPU jobs or several sub-scripts (`STEPS=...`): the GSM8K pass (`gsm8k`, also with `SEED="43 44"`), KV-of-text (`kvtext`), the live GSM8K controller (`controller`), receiver load and sustained bandwidth (`stress`, `sustain`), the midterm's causal pass (`causal`) |
| `compute_pass.sh` | host: sender + receiver over loopback, one format after another (what `measure.sh` runs on each host): accuracy and every non-network time |
| `bench_pass.sh` | send state vs recompute per context length, then measured hand-offs per link (`RTT=50` for the 50 ms link) |
| `bw_pass.sh` | transfer time vs payload size per netem setting: the GSM8K link model |
| `link_check.sh` | iperf3 a → b per netem setting: what the shaped link delivers (`UNTUNED=1`: Ubuntu's TCP defaults) |
| `spot_check.sh` | real a → b runs under netem, against compute pass + link model |
| `controller_check.sh` | the controller live on held-out GSM8K items (`measure.sh` step `controller`) |
| `longqa_full.sh` | long documents, every format unshaped, then text vs KV at links around the break-even, optionally next to GPU load; `SUBSET=hotpotqa_e` for multi-passage QA; `TAG=lqdrift N=20` for the drift check |
| `longqa_controller.sh` | the controller live on held-out long documents, per link, receiver alone and loaded |
| `longqa_dynamic.sh` | the controller live while the link and the receiver's load change between messages |

**Shared and host helpers**

| script | what |
|---|---|
| `lib.sh` | sourced by the measurement scripts: the pair's hosts (`$B`, `$A`, `$BB`), `shape` / `unshape` both hosts, `gate` (`kvnet.gate` on a host's results: exit 3 stops the session) |
| `host_setup.sh` | host: no package updates during a run, the run's TCP settings (`aws.sh sync` runs it on both hosts) |
| `netem.sh` | host: shape this machine's link, bandwidth cap + RTT (`off` to reset) |
| `tcp_tune.sh` | host: TCP buffer ceilings and slow start for long fat links (`persist`, `on`, `default`) |
| `wait_apt.sh` | host: wait out boot-time apt runs, install iperf3 (every step starts with it) |

**Midterm only** (done; raw outputs committed in `results/aws/`)

| script | what |
|---|---|
| `analyze_midterm.sh` | the midterm's tables and figures from the committed results; also the regression check for analysis changes |
| `longqa_pilot.sh` | the long-document pilot: 20 documents, two links |
