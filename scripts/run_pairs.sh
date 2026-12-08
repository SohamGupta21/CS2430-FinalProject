#!/usr/bin/env bash
# Laptop: the final session's machine pairs one after another, unattended, so no hours go by between one pair's end
# and the next one's start (the on-demand GPU quota, 8 vCPUs, fits one xlarge pair at a time). For each pair in PAIRS:
# bring it up; the first time, sync it, move old results aside, hand it the T4 profiles (L4, L40S) and start its session
# (scripts/session.sh, run by host a); then check on it every POLL seconds, and once every step is done pull its
# results, stop it and go on to the next pair.
#   export AWS_PROFILE=kvnet; caffeinate -is scripts/run_pairs.sh       env: PAIRS="t4 l4 l40s"  POLL=600 (seconds)
# Best kept awake and online (caffeinate -is: no sleep while on power). If it sleeps, goes offline or this script stops,
# the sessions carry on on the hosts, and a pair whose session finished powers itself off 30 min after its last step
# (session.sh self_stop: stopped, results kept), so a sleeping laptop costs time, not machine hours: run it again (or
# wake it: a pair it finds stopped it starts, pulls and stops). It keeps its progress in results/run_pairs.state ("<pair>
# started", "<pair> done"): finished pairs are skipped, and a session it started is waited for (or, if it stopped,
# synced and started again: it resumes), never moved aside. It starts every session itself: a pair started by hand is
# not known here and would get fresh results (add "<pair> started" to the state file to keep them).
# A session that stops before its end ends this script with a notification saying why and leaves the pair running, so
# its logs can be read: a failed step after its retries, or at once (FATAL) when a health gate (kvnet.gate) found a
# major problem in a step's results or a GPU stopped answering. Fix it (docs/experiments.md, section 4), run this again.
#   SMOKE=1 scripts/run_pairs.sh    the smoke run first (PAIRS="t4 l40s" by default; add l4 to try it too): each pair's
#                                   smoke plan (scripts/session.sh smoke_*, ~1 h each), results in results/smoke_raw*/,
#                                   its own state (results/run_pairs_smoke.state); then python -m kvnet.smoke reads it.
#                                   The real run's fresh moves the hosts' smoke results aside.
#   EXT=1 scripts/run_pairs.sh      the ext run after the final one (scripts/session.sh ext_*; docs/experiments.md,
#                                   section 8): results in results/ext_raw*/, state results/run_pairs_ext.state, log
#                                   results/run_pairs_ext.log, the T4's ext profiles handed on (PROFILE_TAG=ext). Before a
#                                   pair's fresh it checks that every file in its hosts' results/ is already here, pulled
#                                   (results/final_raw*, smoke_raw*, ext_smoke_raw*, ext_raw*, aws), else it stops.
#   EXT=1 SMOKE=1 scripts/run_pairs.sh   the ext smoke first (PAIRS=t4: scripts/session.sh ext_smoke_t4, ~1.5 h), results
#                                   in results/ext_smoke_raw/, state results/run_pairs_ext_smoke.state
set -uo pipefail
cd "$(dirname "$0")/.."
EXT=${EXT:-0} PTAG=final
if [[ $EXT == 1 && ${SMOKE:-0} == 1 ]]; then
  PAIRS=${PAIRS:-t4} STATE=results/run_pairs_ext_smoke.state RAW=results/ext_smoke_raw PLAN_PREFIX=ext_smoke_ PTAG=ext
elif [[ $EXT == 1 ]]; then
  PAIRS=${PAIRS:-"t4 l4 l40s"} STATE=results/run_pairs_ext.state RAW=results/ext_raw PLAN_PREFIX=ext_ PTAG=ext
elif [[ ${SMOKE:-0} == 1 ]]; then
  PAIRS=${PAIRS:-"t4 l40s"} STATE=results/run_pairs_smoke.state RAW=results/smoke_raw PLAN_PREFIX=smoke_
else
  PAIRS=${PAIRS:-"t4 l4 l40s"} STATE=results/run_pairs.state RAW=results/final_raw PLAN_PREFIX=
fi
export T4_RESULTS=$RAW  # where aws.sh profiles finds the T4 pair's pulled profiles once that pair is stopped
export PROFILE_TAG=$PTAG  # which of them (aws.sh profiles: qwen3-*_t4_*<tag>.json)
POLL=${POLL:-600}
mkdir -p results && touch "$STATE"
if [[ $EXT == 1 ]]; then exec > >(tee -a "${STATE%.state}.log") 2>&1; fi  # its own log; the earlier runs' stay as they are

say() { echo "$(date '+%F %T') $*"; }
notify() {  # a line here, and a macOS notification where there is one
  say "$*"
  if command -v osascript >/dev/null; then
    osascript -e "display notification \"${*//\"/}\" with title \"kvnet\"" >/dev/null 2>&1 || true
  fi
}
type_of() { case $1 in t4) echo g4dn.xlarge ;; l4) echo g6.xlarge ;; l40s) echo g6e.xlarge ;; *) return 1 ;; esac; }
dest_of() { if [[ $1 == t4 ]]; then echo "$RAW"; else echo "${RAW}_$1"; fi; }
plan() { echo "$PLAN_PREFIX$1"; }  # the pair's session plan (scripts/session.sh)
aw() { local p=$1; shift; PAIR=$p TYPE=$(type_of "$p") scripts/aws.sh "$@"; }  # aws.sh on pair p
on_a() { aw "$1" ssh a "cd kvnet && $2" < /dev/null; }                        # a command on pair p's host a
has() { grep -qx "$1 $2" "$STATE"; }                                           # has PAIR started|done
committed() {  # the hosts run what sync copies: only committed code, so the manifest's commit is what ran
  git diff --quiet HEAD -- 2>/dev/null && return 0
  notify "uncommitted changes in $(git rev-parse --show-toplevel): commit them (or stash) before this syncs the hosts"
  return 1
}
gpus_answer() { aw "$1" ssh a "nvidia-smi -L" >/dev/null 2>&1 && aw "$1" ssh b "nvidia-smi -L" >/dev/null 2>&1; }
ready() {  # ready PAIR: a fresh pair's boot-time updates done and both GPUs answer; one reboot if an update broke CUDA
  # (a first boot can upgrade the NVIDIA libraries under the loaded driver; host_setup.sh holds them from then on)
  local h
  for h in a b; do aw "$1" ssh $h "kvnet/scripts/wait_apt.sh" >/dev/null 2>&1 || true; done
  gpus_answer "$1" && return 0
  say "$1: a GPU does not answer after the boot-time updates: rebooting both hosts once"
  for h in a b; do aw "$1" ssh $h "sudo reboot" >/dev/null 2>&1 || true; done
  sleep 90
  until aw "$1" ssh a true >/dev/null 2>&1 && aw "$1" ssh b true >/dev/null 2>&1; do sleep 30; done
  gpus_answer "$1" && return 0
  notify "$1: a GPU still does not answer after a reboot (nvidia-smi on both hosts); fix it, then run this again"
  return 1
}
pulled() {  # pulled PAIR: every file in both hosts' results/ is already here (by name, in one of the pair's pulled
  # directories), so fresh moves aside nothing that exists only on the hosts; else it lists what is missing (EXT=1)
  local p=$1 h there have miss dirs d
  if [[ $p == t4 ]]; then dirs="results/final_raw results/smoke_raw results/ext_smoke_raw results/ext_raw results/aws"
  else dirs="results/final_raw_$p results/smoke_raw_$p results/ext_smoke_raw_$p results/ext_raw_$p"; fi
  for h in a b; do
    there=$(aw "$p" ssh $h "find kvnet/results -type f 2>/dev/null | sed 's|^kvnet/results/||'" < /dev/null) \
      || { notify "$p: could not list host $h's results/ (ssh?); run this again"; return 1; }
    have=$(for d in $dirs; do [[ -d $d/$h ]] && (cd "$d/$h" && find . -type f | sed 's|^\./||'); done)
    miss=$(LC_ALL=C comm -23 <(grep -v '^$' <<<"$there" | LC_ALL=C sort -u) <(LC_ALL=C sort -u <<<"$have"))  # one sort order
    if [[ -n $miss ]]; then
      notify "$p: host $h has $(wc -l <<<"$miss" | tr -d ' ') file(s) in results/ that are in none of $dirs (e.g. $(head -3 <<<"$miss" | tr '\n' ' ')): pull them first (DEST=<that run's directory> PAIR=$p scripts/aws.sh pull), then run this again"
      return 1
    fi
    say "$p: host $h: all $(grep -c . <<<"$there" || true) files in results/ are pulled already"
  done
}
status() {  # status PAIR: the session's state as one word (done, running, stopped), or nothing if a can't be reached
  local st
  st=$(on_a "$1" "scripts/session.sh status" 2>/dev/null) || return 0
  if grep -q "== session $(plan "$1"): every step done" <<<"$st"; then echo done
  elif grep -q "^running" <<<"$st"; then echo running
  elif grep -q "^not running" <<<"$st"; then echo stopped; fi
}

for p in $PAIRS; do type_of "$p" >/dev/null || { echo "unknown pair: $p (want t4, l4 or l40s)"; exit 1; }; done
say "pairs: $PAIRS (state: $STATE)"

for p in $PAIRS; do
  if has "$p" done; then say "$p: done before (pulled and stopped), skipped"; continue; fi
  say "$p: bringing the pair up ($(type_of "$p"))"
  until aw "$p" up; do say "$p: up failed (no capacity, or another pair still running?): trying again in 10 min"; sleep 600; done
  # a replaced pair (new machines, no kvnet/ on host a) starts fresh; only an explicit answer counts, never a failure.
  # Asked until host a answers (up to 10 min): up returns once the machine runs, before a new one's ssh is ready
  repo="" st=""
  if has "$p" started; then
    for _ in $(seq 20); do
      repo=$(aw "$p" ssh a "test -f kvnet/scripts/session.sh && echo repo || echo norepo" < /dev/null 2>/dev/null)
      [[ $repo == repo || $repo == norepo ]] && break
      sleep 30
    done
  fi
  if [[ $repo == norepo ]]; then
    say "$p: host a has no kvnet/ (a replaced pair?): its session starts fresh"
    { grep -vx "$p started" "$STATE" || true; } > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"  # grep: 1 when nothing is left
  fi
  if ! has "$p" started; then  # a fresh session: code, empty results, the T4 profiles, start
    committed || exit 1
    aw "$p" sync && ready "$p" || { notify "$p: sync or readiness failed; run this again"; exit 1; }
    if [[ $EXT == 1 ]]; then pulled "$p" || exit 1; fi  # nothing that exists only on the hosts goes aside
    aw "$p" fresh || { notify "$p: fresh failed; run this again"; exit 1; }
    if [[ $p != t4 ]]; then aw "$p" profiles || { notify "$p: no T4 profiles to hand on (is the T4 pair done?)"; exit 1; }; fi
    on_a "$p" "scripts/session.sh start $(plan "$p")" || { notify "$p: its session did not start"; exit 1; }
    echo "$p started" >> "$STATE"
  else
    until st=$(status "$p") && [[ -n $st ]]; do say "$p: host a does not answer yet"; sleep 60; done
    if [[ $st == stopped ]]; then  # e.g. a fix after a failed step: the code again, then resume
      say "$p: its session stopped before the end: syncing and starting it again (it resumes)"
      committed || exit 1
      aw "$p" sync && on_a "$p" "scripts/session.sh start $(plan "$p")" || { notify "$p: its session did not start"; exit 1; }
    fi
  fi
  away=0
  while [[ $st != done ]]; do  # done already: a pair that stopped itself after its last step, started again to pull it
    sleep "$POLL"
    st=$(status "$p")
    if [[ -n $st ]]; then away=0; else away=$((away + 1)); fi
    case $st in
      done) ;;
      running) say "$p: $(on_a "$p" "grep '^== ' results/session_$(plan "$p").log | tail -1" 2>/dev/null)" ;;
      stopped)  # a failed step (after its retries) or a major problem (FATAL, no retry): nothing more is collected
        why=$(on_a "$p" "grep -E '^== .*(FATAL|FAILED)' results/session_$(plan "$p").log | tail -1" 2>/dev/null)
        notify "$p: the session stopped: ${why:-see its log}. The pair is left running; look: PAIR=$p scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'"
        exit 1 ;;
      *)
        if [[ $(aw "$p" state 2>/dev/null) =~ ^(stopped[[:space:]]*)+$ ]]; then  # session.sh powers both off after the last step
          say "$p: the pair is stopped (it stops itself after its last step): starting it to pull its results"
          aw "$p" up >/dev/null || say "$p: up failed: trying again at the next check"
          away=0
          continue
        fi
        say "$p: could not reach host a (network?): trying again"
        if ((away * POLL >= 1800)); then  # 30 min: a new laptop IP is not allowed in the security group yet; up adds it
          notify "$p: host a unreachable for 30 min: running up again (adds this laptop's IP; the session runs on regardless)"
          aw "$p" up >/dev/null || true
          away=0
        fi ;;
    esac
  done
  DEST=$(dest_of "$p") aw "$p" pull || { notify "$p: pull failed; run this again"; exit 1; }
  aw "$p" stop >/dev/null || { notify "$p: stop failed: stop it by hand (PAIR=$p scripts/aws.sh stop), then run this again"; exit 1; }
  echo "$p done" >> "$STATE"
  notify "$p: every step done, results in $(dest_of "$p"), pair stopped"
done
if [[ ${SMOKE:-0} == 1 ]]; then  # the smoke-fit profiles must not reach the real run's hosts (sync copies profiles/)
  mkdir -p "$RAW/laptop_profiles"
  for f in profiles/qwen3-*_t4_*$PTAG.json; do [[ -f $f ]] && mv "$f" "$RAW/laptop_profiles/"; done
  notify "smoke run done. Read it: uv run python -m kvnet.smoke $RAW*; then the real run: $([[ $EXT == 1 ]] && echo "EXT=1 ")scripts/run_pairs.sh"
elif [[ $EXT == 1 ]]; then
  notify "every ext pair done (results in $RAW*). On the laptop: scripts/analyze_ext.sh"
else
  notify "every pair done. On the laptop: uv run python -m kvnet.jev --first 101 --max_samples 301 --out results/final_raw/jev.jsonl (needs the Jev key), then scripts/analyze_final.sh"
fi
