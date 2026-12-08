#!/usr/bin/env bash
# The measurement steps that run detached GPU jobs or several sub-scripts, on the active pair (from the laptop, or on
# host a: scripts/session.sh runs every one of them). STEPS names them, in order; each is resumable.
#   STEPS=gsm8k scripts/measure.sh                 the GSM8K pass (step 6; ~10.4 h on a T4 pair)
#   STEPS="stress sustain" scripts/measure.sh      any subset, e.g. to rerun a step that failed
# Steps (outputs in kvnet/results/ on the hosts):
# 0. always: both hosts wait for boot-time apt (wait_apt.sh, iperf3), then answer nvidia-smi
# 1. controller: scripts/controller_check.sh 10 "10 100 1000" (the controller live, a -> b under netem; env PROFILE,
#    CHOICES, TRANSPORT, STRIPES pass through)                     -> controller_live_bw{10,100,1000}.jsonl on a
# 2. causal (the midterm's separate causal pass; the final GSM8K pass includes the variants): compute_pass.sh with one
#    comma group, items 0-50 on a and 51-100 on b                  -> ${CAUSAL_TAG}_{a,b}.jsonl
#    env CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_planner,kv_drop_prompts  CAUSAL_TAG=causal
# 3. stress: kvnet.gpu_load (another Judger request in a loop) next to handoff_bench --load prefill-loop, both hosts
#    in parallel, sizes 1k/4k/16k, 3 reps                          -> bench_load_{a,b}.jsonl, stress_{a,b}.jsonl
# 4. sustain: iperf3 a -> b, 8 streams, 300 s, 10 s intervals, unshaped netem   -> iperf_sustain_P8.json on a
# 5. kvtext: the sender agents write their reasoning into one shared cache, handed off as token ids (chain_text, the
#    receiver re-prefills) and as the cache (chain_kv, chain_kv_int8), one generation per item; a compute pass (codec,
#    the link model's transport) over KVTEXT_ITEMS="101 201" split across a and b -> chain_{a,b}.jsonl; then 10 real
#    a -> b items on the unshaped link over the final transport (spot_check.sh, fast x8) -> spot_bw0.jsonl on a
# 6. gsm8k: on ITEMS="101 301" (GSM8K test items [first, end), split in halves across a and b), every format plus the
#    causal variants and their size-matched controls, one compute pass per host (codec): text, then every KV format in
#    ONE comma group, so all hand off each item's same latent generation  -> ${GSM8K_TAG}_{a,b}.jsonl. env
#    MODEL=Qwen/Qwen3-1.7B, GSM8K_TAG=gsm8k (another model: MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b on the L40S pair, where
#    two copies of 8B fit one GPU), KV_FMTS (the KV group, comma-joined; default every KV format and control),
#    PARITY=all (odd: only the held-out items, half the time), SEED=42 (the Judger samples: another seed is another draw of every answer, written
#    to ${GSM8K_TAG}_s<SEED>_{a,b}.jsonl; SEED="43 44" runs those draws at the same time, two passes per host on their
#    own receiver ports: for accuracy-only draws on a GPU with room, their timing is never used)
# Logs go to kvnet/results/<job>.log on the hosts; each step prints its start and end. The first step that fails stops
# the script (exit 1; exit 3 when a health gate, kvnet.gate, found a major problem in its outputs: wrong answers, out of
# memory, missing items). Long jobs run detached on the hosts (exit code in results/<job>.rc), so a dropped ssh or a
# sleeping laptop does not kill them: rerun to wait for them.
# Named for the midterm, where it began; docs/experiments.md section 3 has the midterm's own invocations.
set -uo pipefail  # no -e: a failed step is reported and the next one still runs
STEPS=${STEPS:?name the steps, e.g. STEPS=gsm8k or STEPS="stress sustain" (scripts/measure.sh header)}
CAUSAL_FMTS=${CAUSAL_FMTS:-kv_full,kv_drop_critic,kv_drop_planner,kv_drop_prompts} CAUSAL_TAG=${CAUSAL_TAG:-causal}
read -r I0 I2 <<<"${ITEMS:-101 301}"  # step gsm8k: items [I0, I1) on a, [I1, I2) on b
I1=$(((I0 + I2) / 2))
read -r K0 K2 <<<"${KVTEXT_ITEMS:-101 201}"  # step kvtext: the same split over fewer items (its own section)
K1=$(((K0 + K2) / 2))
MODEL=${MODEL:-Qwen/Qwen3-1.7B} GSM8K_TAG=${GSM8K_TAG:-gsm8k} DT=${DTYPE:+DTYPE=$DTYPE } SEED=${SEED:-42}
tag_of() { if [[ $1 == 42 ]]; then echo "$GSM8K_TAG"; else echo "${GSM8K_TAG}_s$1"; fi; }  # seed 42 keeps the plain names
KV_FMTS=${KV_FMTS:-kv_full,kv_int8,kv_int4,kv_topk,kv_latent_only,kv_drop_critic,kv_drop_planner,kv_drop_prompts,kv_drop_random,kv_drop_randspan}
PAR=${PARITY:+PARITY=$PARITY } ODD=1  # step gsm8k: passed to compute_pass.sh (odd: half the items)
if [[ ${PARITY:-all} != all ]]; then ODD=2; fi
RTT=2 POLL=${POLL:-60}
source "$(dirname "$0")/lib.sh"  # B, $A / $BB, shape, unshape
UVM="~/.local/bin/uv run python -m"
FAILED=()

now() { date +%H:%M:%S; }

estimate() {  # minutes per step (causal: ~2 s sender + ~25 s judger per format per item, 51 items per host, T4)
  case $1 in
    controller) echo 20 ;;
    causal) echo $((51 * (2 + 25 * $(($(tr -cd , <<<"$CAUSAL_FMTS" | wc -c) + 1))) / 60)) ;;
    kvtext) echo $(((K1 - K0 + 11) * (50 + 25 * 3) / 60)) ;;  # ~50 s of writing + three ~25 s answers per item
    gsm8k) echo $(((I1 - I0) * (74 + ($(tr -cd , <<<"$KV_FMTS" | wc -c) + 1) * 30) / 60 / ODD)) ;;  # text (~74 s) + a ~30 s Judger run per KV format, per item, per host
    stress) echo 12 ;;
    sustain) echo 6 ;;
    *) echo 0 ;;
  esac
}

start_job() {  # start_job HOST NAME CMD: CMD runs detached on HOST in ~/kvnet; output -> results/NAME.log, exit code -> results/NAME.rc
  scripts/aws.sh ssh "$1" "cd kvnet && rm -f results/$2.rc && (setsid nohup bash -c '$3; echo \$? > results/$2.rc' >> results/$2.log 2>&1 < /dev/null &)"
}

running() {  # running HOST NAME: 0 if the job's shell is alive, 1 if not (bracket pattern: this check's own command line
  # can't match), 255 if HOST stayed unreachable for ~5 min (an ssh blip, e.g. b's NIC under netem, is retried)
  local r i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    scripts/aws.sh ssh "$1" "pgrep -f '[r]esults/$2\.rc' >/dev/null"
    r=$?
    [[ $r == 255 ]] || return $r
    sleep 30
  done
  echo "$1: unreachable over ssh for ~5 min"
  return 255
}

aside() {  # aside HOST FILE: move a partial output aside (kept as FILE.partial-<time>, never analyzed)
  local stamp
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  scripts/aws.sh ssh "$1" "cd kvnet/results && if [ -e $2 ]; then mv $2 $2.partial-$stamp && echo '$1: $2 -> $2.partial-$stamp'; fi"
}

job_rc() {  # job_rc HOST NAME: the job's exit code, empty if it has not finished
  scripts/aws.sh ssh "$1" "cat kvnet/results/$2.rc 2>/dev/null" 2>/dev/null
}

ensure_job() {  # ensure_job HOST NAME CMD: skip if it finished OK, leave it if running, else (re)start it (CMD resumes)
  local rc
  rc=$(job_rc "$1" "$2")
  if [[ $rc == 0 ]]; then echo "$1: $2 already done"; return 0; fi
  running "$1" "$2"
  case $? in
    0) echo "$1: $2 still running, waiting for it"; return 0 ;;
    255) echo "$1: cannot tell whether $2 runs; not starting a second copy"; return 1 ;;
  esac
  echo "$1: starting $2 ($(now))"
  start_job "$1" "$2" "$3"
}

wait_job() {  # wait_job HOST NAME: poll every minute until results/NAME.rc exists; nonzero if it failed or died
  local rc
  while true; do
    rc=$(job_rc "$1" "$2")
    [[ -n $rc ]] && break
    if ! running "$1" "$2"; then
      sleep 5  # it may have just written the .rc
      rc=$(job_rc "$1" "$2")
      [[ -n $rc ]] && break
      echo "$1: $2 is gone without an exit code; see kvnet/results/$2.log on $1"
      return 1
    fi
    sleep "$POLL"
  done
  [[ $rc == 0 ]] || { echo "$1: $2 exited $rc; see kvnet/results/$2.log on $1"; return 1; }
  echo "$1: $2 done ($(now))"
}

cleanup() {  # netem off and no iperf3 left behind, if a step here shapes the link; no stressor or loaded bench left
  # behind, if stress ran here (a loaded bench that outlived its stressor would write "loaded" rows without load, so both
  # go; a rerun restarts them). Compute jobs keep running: a rerun waits. Only what this run's steps touch: a GSM8K-only
  # run leaves the link alone. pkill in its own commands (see controller_check.sh)
  case " $STEPS " in
    *" controller "* | *" sustain "*)
      unshape
      for h in a b; do scripts/aws.sh ssh $h "pkill -x iperf3; true" >/dev/null 2>&1; done ;;
  esac
  case " $STEPS " in
    *" stress "*)
      for h in a b; do
        scripts/aws.sh ssh $h "pkill -f '[h]andoff_bench --load'; true" >/dev/null 2>&1
        scripts/aws.sh ssh $h "pkill -f '[k]vnet.gpu_load'; true" >/dev/null 2>&1
      done ;;
  esac
}
trap cleanup EXIT

step_controller() {
  local n
  n=$($A "cd kvnet/results && for bw in 10 100 1000; do wc -l 2>/dev/null < controller_live_bw\$bw.jsonl || echo 0; done | sort -n | head -n 1")
  if [[ ${n:-0} -ge 11 ]]; then echo "controller: all three links done"; return 0; fi  # item 0 + 10 odd items each
  scripts/controller_check.sh 10 "10 100 1000" || return 1  # resumable itself; logs to kvnet/results/controller_live.log on a
  gate a gsm8k results/controller_live_bw10.jsonl results/controller_live_bw100.jsonl results/controller_live_bw1000.jsonl
}

step_causal() {
  local ok=0
  ensure_job a ${CAUSAL_TAG}_a "FIRST=0 scripts/compute_pass.sh results/${CAUSAL_TAG}_a.jsonl 51 $CAUSAL_FMTS" || ok=1
  ensure_job b ${CAUSAL_TAG}_b "FIRST=51 scripts/compute_pass.sh results/${CAUSAL_TAG}_b.jsonl 101 $CAUSAL_FMTS" || ok=1
  wait_job a ${CAUSAL_TAG}_a || ok=1
  wait_job b ${CAUSAL_TAG}_b || ok=1
  return $ok
}

step_kvtext() {
  local ok=0 fmts=chain_text,chain_kv,chain_kv_int8
  ensure_job a chain_a "FIRST=$K0 scripts/compute_pass.sh results/chain_a.jsonl $K1 $fmts" || ok=1
  ensure_job b chain_b "FIRST=$K1 scripts/compute_pass.sh results/chain_b.jsonl $K2 $fmts" || ok=1
  wait_job a chain_a || ok=1
  wait_job b chain_b || ok=1
  [[ $ok == 0 ]] || return 1
  gate a gsm8k results/chain_a.jsonl || return $?
  gate b gsm8k results/chain_b.jsonl || return $?
  FIRST=$K0 TRANSPORT=fast STRIPES=8 scripts/spot_check.sh 10 "0" "$fmts"  # resumable; real a -> b, unshaped
}

step_gsm8k() {  # one pass per host per seed in SEED, all at the same time (each seed on its own receiver port)
  local ok=0 s tag port=5600
  for s in $SEED; do
    tag=$(tag_of "$s")
    ensure_job a "${tag}_a" "${DT}${PAR}MODEL=$MODEL SEED=$s PORT=$port FIRST=$I0 scripts/compute_pass.sh results/${tag}_a.jsonl $I1 text $KV_FMTS" || ok=1
    ensure_job b "${tag}_b" "${DT}${PAR}MODEL=$MODEL SEED=$s PORT=$port FIRST=$I1 scripts/compute_pass.sh results/${tag}_b.jsonl $I2 text $KV_FMTS" || ok=1
    port=$((port + 1))
  done
  for s in $SEED; do
    tag=$(tag_of "$s")
    wait_job a "${tag}_a" || ok=1
    wait_job b "${tag}_b" || ok=1
  done
  [[ $ok == 0 ]] || return 1
  for s in $SEED; do  # every pass's answers checked before anything builds on them (kvnet.gate: exit 3 stops the session)
    tag=$(tag_of "$s")
    gate a gsm8k "results/${tag}_a.jsonl" || return $?
    gate b gsm8k "results/${tag}_b.jsonl" || return $?
  done
}

step_stress() {
  local ok=0 h n0 n i started=""
  for h in a b; do
    if [[ $(job_rc $h bench_load_$h) == 0 ]]; then echo "$h: loaded bench already done"; continue; fi
    if ! running $h bench_load_$h; then
      n0=$(scripts/aws.sh ssh $h "wc -l 2>/dev/null < kvnet/results/stress_$h.jsonl || echo 0")
      running $h stress_$h || start_job $h stress_$h "$UVM kvnet.gpu_load --out results/stress_$h.jsonl"
      n=$n0
      for i in $(seq 30); do  # warm: wait (up to 5 min) for the stressor's first throughput report
        n=$(scripts/aws.sh ssh $h "wc -l 2>/dev/null < kvnet/results/stress_$h.jsonl || echo 0")
        [[ ${n:-0} -gt ${n0:-0} ]] && break
        sleep 10
      done
      if [[ ${n:-0} -le ${n0:-0} ]]; then echo "$h: stressor never reported; see kvnet/results/stress_$h.log on $h"; ok=1; continue; fi
      aside $h bench_load_$h.jsonl  # handoff_bench appends: a killed try's rows would repeat
      start_job $h bench_load_$h "$UVM kvnet.handoff_bench --load prefill-loop --sizes 1024 4096 16384 --reps 3 --out results/bench_load_$h.jsonl"
    fi
    started="$started $h"
  done
  for h in $started; do
    wait_job $h bench_load_$h || { ok=1; continue; }
    running $h stress_$h
    if [[ $? == 1 ]]; then  # the stressor died before the loaded bench ended: some of its rows ran unloaded
      echo "$h: the stressor died during the loaded bench (see kvnet/results/stress_$h.log on $h); measuring it again on a rerun"
      aside $h bench_load_$h.jsonl
      scripts/aws.sh ssh $h "rm -f kvnet/results/bench_load_$h.rc"
      ok=1
    fi
  done
  for h in a b; do scripts/aws.sh ssh $h "pkill -f '[k]vnet.gpu_load'; true" >/dev/null; done  # its own command
  return $ok
}

step_sustain() {
  if $A "test -s kvnet/results/iperf_sustain_P8.json"; then echo "sustain: already done"; return 0; fi
  if running a sustain; then  # left by an earlier run: restarting the server or netem now would break it
    echo "a: sustain still running, waiting for it"
    wait_job a sustain
    local rc=$?
    unshape
    return $rc
  fi
  shape 0 $RTT \
    || { echo "sustain: netem failed"; return 1; }
  $BB "pkill -x iperf3; true" >/dev/null
  $BB "(setsid nohup iperf3 -s -1 >/dev/null 2>&1 < /dev/null &); sleep 2" || { echo "sustain: iperf3 server failed on b"; return 1; }
  # -J goes to a temp file, so a failure leaves no partial JSON behind
  ensure_job a sustain "iperf3 -c $B -P 8 -t 300 -i 10 -J > results/iperf_sustain_P8.tmp && mv results/iperf_sustain_P8.tmp results/iperf_sustain_P8.json"
  wait_job a sustain
  local rc=$?
  unshape
  return $rc
}

total=0
echo "plan ($(now)):"
for s in $STEPS; do
  echo "  $s ~$(estimate $s) min"
  total=$((total + $(estimate $s)))
done
echo "  total ~$total min, plus step 0 (boot-time apt, usually a few minutes)"

echo "step 0: boot-time apt and GPU check ($(now))"
$A "kvnet/scripts/wait_apt.sh" | sed 's/^/a: /' &
$BB "kvnet/scripts/wait_apt.sh" | sed 's/^/b: /' &
wait
# PCIe: the current link idles at a lower gen/width; max is what the card negotiates under load
GPUQ="nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader"
for h in a b; do
  scripts/aws.sh ssh $h "$GPUQ" | sed "s/^/$h: GPU, driver, memory, PCIe gen (current, max), width (current, max): /" \
    || { echo "$h: nvidia-smi failed (a driver upgrade needs a reboot: scripts/aws.sh stop && scripts/aws.sh up)"; exit 1; }
done

for s in $STEPS; do
  case $s in
    controller | causal | stress | sustain | kvtext | gsm8k) ;;
    *) echo "unknown step: $s"; FAILED+=("$s"); continue ;;
  esac
  echo "== $s: start ($(now), ~$(estimate $s) min)"
  step_$s
  rc=$?
  if [[ $rc == 0 ]]; then echo "== $s: done ($(now))"; continue; fi
  echo "== $s: FAILED ($(now)); details above. Later steps not run (rerun: STEPS=\"$s ...\" scripts/measure.sh)"
  exit $((rc == 3 ? 3 : 1))  # 3: a health gate found a major problem (kvnet.gate): the session stops without retrying
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "unknown steps: ${FAILED[*]}"
  exit 1
fi
echo "all steps done ($(now)); next: scripts/aws.sh pull"
case " $STEPS " in *" kvtext "*) echo "then: scripts/analyze_final.sh (adds chain_{a,b}.jsonl to --compute, spot_bw0.jsonl to --spot)" ;; esac
