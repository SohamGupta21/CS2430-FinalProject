#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: the remaining midterm measurements, in two phases
# so the live controller decides with a profile refit on the causal pass's formats too:
#   scripts/midterm_pass.sh                          phase 1: STEPS="causal stress sustain", ~105 min (plan printed)
#   (laptop: aws.sh pull; controller fit ... --out profiles/<new>.json; commit it; aws.sh sync; exact commands are
#    printed at the end of phase 1 and in docs/experiments.md)
#   PROFILE=profiles/<new>.json STEPS=controller scripts/midterm_pass.sh      phase 2, ~20 min
#   STEPS="stress sustain" scripts/midterm_pass.sh   any subset, e.g. to rerun a step that failed
#   env: CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_planner,kv_drop_prompts  CAUSAL_TAG=causal (output names)
#        POLL=60 (seconds between job checks)
#   size-matched controls for the causal test (~87 min; kv_full and kv_drop_critic again, so every format of an item
#   shares one sender generation; analyze --causal with the midterm's causal files first, these after):
#     STEPS=causal CAUSAL_TAG=causal_ctl CAUSAL_FMTS=kv_full,kv_drop_critic,kv_drop_random,kv_drop_randspan scripts/midterm_pass.sh
#   KV-of-text end to end (final runs, ~2.1 h): STEPS=kvtext scripts/midterm_pass.sh (step 5 below)
#   the final GSM8K pass (every format + the causal variants, new items): STEPS=gsm8k scripts/midterm_pass.sh (step 6)
#   env: ITEMS="101 301" (step 6) and KVTEXT_ITEMS="101 201" (step 5): GSM8K test items [first, end), split in two
#        halves across a and b; step 6 also MODEL=Qwen/Qwen3-1.7B and GSM8K_TAG=gsm8k (output names; another model:
#        e.g. MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b on the L40S pair, where two copies of 8B fit one GPU), and SEED=42
#        (the Judger samples: another seed is another draw of every answer, written to ${GSM8K_TAG}_s<SEED>_{a,b}.jsonl;
#        SEED="43 44" runs those draws at the same time, two passes per host on their own receiver ports: for the
#        accuracy-only draws on a GPU with room, as their timing is never used;
#        the final session runs seeds 42, 43 and 44, and the analysis averages accuracy over them)
#        PROFILE, CHOICES, TRANSPORT, STRIPES: passed through to controller_check.sh
# Every step is resumable (a rerun skips finished work and resumes the rest), logs fully on the hosts
# (kvnet/results/<job>.log), prints its start and end time, and on failure says where to look and goes on to the next
# step; the exit status is nonzero if any step failed. Long jobs run detached on the hosts (their exit code lands in
# results/<job>.rc), so a dropped ssh or a sleeping laptop does not kill them: rerun this script to wait for them.
# 0. both hosts: wait_apt.sh (boot-time apt, iperf3), then nvidia-smi
# 1. controller: scripts/controller_check.sh 10 "10 100 1000" (a -> b, under netem)
#      -> results/controller_live_bw{10,100,1000}.jsonl on a
# 2. causal: compute_pass.sh with one comma group (every format of an item hands off one sender generation), items
#    0-50 on a and 51-100 on b, in parallel                      -> results/${CAUSAL_TAG}_{a,b}.jsonl
# 3. stress: kvnet.gpu_load (another Judger request in a loop) next to handoff_bench --load prefill-loop, both hosts
#    in parallel, sizes 1k/4k/16k, 3 reps                         -> results/bench_load_{a,b}.jsonl, stress_{a,b}.jsonl
# 4. sustain: iperf3 a -> b, 8 streams, 300 s, 10 s intervals, unshaped netem   -> results/iperf_sustain_P8.json on a
# 5. kvtext (not in the default STEPS): the sender agents write their reasoning into one shared cache, handed off as
#    token ids (chain_text, the receiver re-prefills) and as the cache (chain_kv, chain_kv_int8), one generation per item.
#    Compute pass as in step 2 (codec: the link model's transport), items 0-50 on a and 51-100 on b
#    -> results/chain_{a,b}.jsonl; then 10 real a -> b items on the unshaped link over the final transport
#    (spot_check.sh, TRANSPORT=fast STRIPES=8)                          -> results/spot_bw0.jsonl on a
# 6. gsm8k (final runs, not in the default STEPS): on GSM8K items the midterm never analyzed (ITEMS), every format of
#    the midterm compute pass plus the causal variants and their size-matched controls, one compute pass per host
#    (codec, as the midterm's): text (its own written reasoning), then every KV format in ONE comma group, so all ten
#    hand off each item's same latent generation   -> results/${GSM8K_TAG}_{a,b}.jsonl (analyze: --compute and --causal)
# Then: scripts/aws.sh pull, and scripts/analyze_final.sh (docs/experiments.md, "Analysis").
set -uo pipefail  # no -e: a failed step is reported and the next one still runs
STEPS=${STEPS:-"causal stress sustain"}
CAUSAL_FMTS=${CAUSAL_FMTS:-kv_full,kv_drop_critic,kv_drop_planner,kv_drop_prompts} CAUSAL_TAG=${CAUSAL_TAG:-causal}
read -r I0 I2 <<<"${ITEMS:-101 301}"  # step gsm8k: items [I0, I1) on a, [I1, I2) on b
I1=$(((I0 + I2) / 2))
read -r K0 K2 <<<"${KVTEXT_ITEMS:-101 201}"  # step kvtext: the same split over fewer items (its own section)
K1=$(((K0 + K2) / 2))
MODEL=${MODEL:-Qwen/Qwen3-1.7B} GSM8K_TAG=${GSM8K_TAG:-gsm8k} DT=${DTYPE:+DTYPE=$DTYPE } SEED=${SEED:-42}
tag_of() { if [[ $1 == 42 ]]; then echo "$GSM8K_TAG"; else echo "${GSM8K_TAG}_s$1"; fi; }  # seed 42 keeps the plain names
KV_FMTS=kv_full,kv_int8,kv_int4,kv_topk,kv_latent_only,kv_drop_critic,kv_drop_planner,kv_drop_prompts,kv_drop_random,kv_drop_randspan
RTT=2 POLL=${POLL:-60}
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
UVM="~/.local/bin/uv run python -m"
FAILED=()

now() { date +%H:%M:%S; }

estimate() {  # minutes per step (causal: ~2 s sender + ~25 s judger per format per item, 51 items per host, T4)
  case $1 in
    controller) echo 20 ;;
    causal) echo $((51 * (2 + 25 * $(($(tr -cd , <<<"$CAUSAL_FMTS" | wc -c) + 1))) / 60)) ;;
    kvtext) echo $(((K1 - K0 + 11) * (50 + 25 * 3) / 60)) ;;  # ~50 s of writing + three ~25 s answers per item
    gsm8k) echo $(((I1 - I0) * (74 + 10 * 30) / 60)) ;;  # text (~74 s) + ten ~30 s Judger runs per item, per host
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
      $A "kvnet/scripts/netem.sh off" >/dev/null 2>&1
      $BB "kvnet/scripts/netem.sh off" >/dev/null 2>&1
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
  scripts/controller_check.sh 10 "10 100 1000"  # resumable itself; logs to kvnet/results/controller_live.log on a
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
  FIRST=$K0 TRANSPORT=fast STRIPES=8 scripts/spot_check.sh 10 "0" "$fmts"  # resumable; real a -> b, unshaped
}

step_gsm8k() {  # one pass per host per seed in SEED, all at the same time (each seed on its own receiver port)
  local ok=0 s tag port=5600
  for s in $SEED; do
    tag=$(tag_of "$s")
    ensure_job a "${tag}_a" "${DT}MODEL=$MODEL SEED=$s PORT=$port FIRST=$I0 scripts/compute_pass.sh results/${tag}_a.jsonl $I1 text $KV_FMTS" || ok=1
    ensure_job b "${tag}_b" "${DT}MODEL=$MODEL SEED=$s PORT=$port FIRST=$I1 scripts/compute_pass.sh results/${tag}_b.jsonl $I2 text $KV_FMTS" || ok=1
    port=$((port + 1))
  done
  for s in $SEED; do
    tag=$(tag_of "$s")
    wait_job a "${tag}_a" || ok=1
    wait_job b "${tag}_b" || ok=1
  done
  return $ok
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
    $A "kvnet/scripts/netem.sh off" >/dev/null
    $BB "kvnet/scripts/netem.sh off" >/dev/null
    return $rc
  fi
  $A "kvnet/scripts/netem.sh 0 $RTT" >/dev/null && $BB "kvnet/scripts/netem.sh 0 $RTT" >/dev/null \
    || { echo "sustain: netem failed"; return 1; }
  $BB "pkill -x iperf3; true" >/dev/null
  $BB "(setsid nohup iperf3 -s -1 >/dev/null 2>&1 < /dev/null &); sleep 2" || { echo "sustain: iperf3 server failed on b"; return 1; }
  # -J goes to a temp file, so a failure leaves no partial JSON behind
  ensure_job a sustain "iperf3 -c $B -P 8 -t 300 -i 10 -J > results/iperf_sustain_P8.tmp && mv results/iperf_sustain_P8.tmp results/iperf_sustain_P8.json"
  wait_job a sustain
  local rc=$?
  $A "kvnet/scripts/netem.sh off" >/dev/null
  $BB "kvnet/scripts/netem.sh off" >/dev/null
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
  if step_$s; then echo "== $s: done ($(now))"; else echo "== $s: FAILED ($(now)); details above"; FAILED+=("$s"); fi
done

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "failed steps: ${FAILED[*]} (rerun: STEPS=\"${FAILED[*]}\" scripts/midterm_pass.sh)"
  exit 1
fi
echo "all steps done ($(now)); next: scripts/aws.sh pull"
case " $STEPS " in *" kvtext "*) echo "then: scripts/analyze_final.sh (adds chain_{a,b}.jsonl to --compute, spot_bw0.jsonl to --spot)" ;; esac
case " $STEPS " in *" causal "*) ;; *) exit 0 ;; esac  # what follows is about the causal pass
if [[ $CAUSAL_TAG != causal ]]; then  # the size-matched controls (final runs): nothing to refit, no phase 2
  pre=""
  if [[ $CAUSAL_TAG != causal_ctl ]]; then pre="CAUSAL_TAG=$CAUSAL_TAG "; fi  # analyze_final.sh's default
  echo "then: ${pre}scripts/analyze_final.sh (reads ${CAUSAL_TAG}_{a,b}.jsonl after the midterm's causal files)"
  exit 0
fi
case " $STEPS " in
  *" controller "*) ;;
  *) cat <<'EOF'
phase 2 (live controller with a profile refit on the causal pass too), from the laptop:
  DEST=results/aws scripts/aws.sh pull
  uv run python -m kvnet.controller fit --compute results/aws/a/compute_a.jsonl results/aws/b/compute_b.jsonl \
      results/aws/a/causal_a.jsonl results/aws/b/causal_b.jsonl --bw results/aws/a/bw.jsonl --out profiles/qwen3-1.7b_t4_causal.json
  git add -f profiles/qwen3-1.7b_t4_causal.json results/aws && git commit -m "Profile refit with the causal pass"
  scripts/aws.sh sync
  PROFILE=profiles/qwen3-1.7b_t4_causal.json STEPS=controller scripts/midterm_pass.sh
EOF
    ;;
esac
