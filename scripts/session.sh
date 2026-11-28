#!/usr/bin/env bash
# The final session for one machine pair, run ON host a, so the laptop only starts it, checks on it and pulls results
# (docs/experiments.md, section 4). After `scripts/aws.sh up && scripts/aws.sh sync && scripts/aws.sh fresh`:
#   scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start t4'     t4 (days 1-3) | l4 (day 4) | l40s (day 5)
#   scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'       steps done, the current one, the log's tail
#   scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh stop'         stop it (start again later: it resumes)
#   scripts/session.sh plan t4                                         print the steps (anywhere; runs nothing)
# start detaches (setsid nohup): closing the laptop does not stop it. Steps run in order, logged to
# results/session_<plan>.log; a finished step is recorded in results/session_<plan>.done and skipped on the next start;
# the first failing step stops the session (look at the log, fix, start again: it resumes at that step). Each step is a
# script that is resumable itself, except the ones whose outputs only append (bw, bench*): those first move a failed
# try's partial files aside (<file>.partial-<time>, kept and pulled, never analyzed) and start them over. The controller
# profiles are fit here and kept in results/ too: `aws.sh pull` brings them back, and a start restores them from there
# if a sync removed them. Env overrides: T4_LINKS="6000 4000 2000"  L4_LINKS="8000 4000 2000"  L40S_LINKS="16000 8000 4000"
# (document links: pick them from the link check; set before start).
set -uo pipefail
cd "$(dirname "$0")/.."
SELF=$PWD/scripts/session.sh UV=~/.local/bin/uv
T4_LINKS=${T4_LINKS:-"6000 4000 2000"} L4_LINKS=${L4_LINKS:-"8000 4000 2000"} L40S_LINKS=${L40S_LINKS:-"16000 8000 4000"}
GSM_PROFILE=profiles/qwen3-1.7b_t4_final.json DOC_PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json
# the live GSM8K controller's formats: every profiled one but the size-matched random drops (controls; the replay agrees)
GSM_CHOICES="text kv_full kv_int8 kv_int4 kv_topk kv_latent_only kv_drop_critic kv_drop_planner kv_drop_prompts"
B=$(awk '$1=="b"{print $3}' .aws_hosts 2>/dev/null)

# a plan: one "id|command" per line, run in order; a command may use the helpers below. The document runs' loaded
# passes (LOAD_BWS) are at the links the document controller runs at under load, so each live run has a fixed baseline.
# The GSM8K passes run three times (seeds 42, 43, 44: the Judger samples, so each seed is another draw of every answer);
# the extra seeds go last (accuracy only: the profile and every timing come from seed 42, so nothing waits on them)
BENCH_FILES="bench_final_a.jsonl bench_final_b.jsonl bench_link_final.jsonl"
plan_t4() {
  cat <<EOF
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
bench50|aside bench_link_final_rtt50.jsonl && RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"
bw|aside bw.jsonl && scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"
links|scripts/link_check.sh "6000:2 4000:2 3000:2 2000:2 0:50 1000:50" && TUNE=1 scripts/link_check.sh "0:50 1000:50"
gsm8k|STEPS=gsm8k POLL=120 scripts/midterm_pass.sh
spot|FIRST=101 scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"
fit_gsm8k|fit_gsm8k
controller|FIRST=101 PROFILE=$GSM_PROFILE CHOICES="$GSM_CHOICES" STEPS=controller scripts/midterm_pass.sh
stress|STEPS="stress sustain" scripts/midterm_pass.sh
kvtext|STEPS=kvtext POLL=120 scripts/midterm_pass.sh
docs|LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "$T4_LINKS"
fit_docs|fit_docs
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
docs_dynamic|PROFILE=$DOC_PROFILE scripts/longqa_dynamic.sh
hotpot|SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "4000"
docs_4b|MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links" scripts/longqa_full.sh "4000 2000 1000"
docs_06b|MODEL=Qwen/Qwen3-0.6B TAG=lqfull06b N=100 STEPS="all links" scripts/longqa_full.sh "6000"
gsm8k_s43|SEED=43 STEPS=gsm8k POLL=120 scripts/midterm_pass.sh
gsm8k_s44|SEED=44 STEPS=gsm8k POLL=120 scripts/midterm_pass.sh
EOF
}
plan_l4() {
  cat <<EOF
profile_check|need_profile $DOC_PROFILE
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|scripts/link_check.sh "8000:2 4000:2 2000:2"
sustain|STEPS=sustain scripts/midterm_pass.sh
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
docs|LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "$L4_LINKS"
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
EOF
}
plan_l40s() {
  cat <<EOF
profile_check|need_profile $DOC_PROFILE
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all
links|scripts/link_check.sh "16000:2 8000:2 4000:2"
sustain|STEPS=sustain scripts/midterm_pass.sh
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" scripts/bench_pass.sh
gsm8k_8b|STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
docs|LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "$L40S_LINKS"
docs_8b|MODEL=Qwen/Qwen3-8B TAG=lqfull8b STEPS="all links" scripts/longqa_full.sh "8000 4000 2000"
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 8000"
gsm8k_8b_s43|SEED=43 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
gsm8k_8b_s44|SEED=44 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
EOF
}

# helpers the plans call
aside() {  # aside FILE...: a step running again (it failed before) moves its partial outputs aside on both hosts first
  local stamp h
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  for h in a b; do
    scripts/aws.sh ssh $h "cd kvnet/results && for f in $*; do if [ -e \$f ]; then mv \$f \$f.partial-$stamp && echo \"$h: \$f -> \$f.partial-$stamp (a failed try's)\"; fi; done" || return 1
  done
}
fit_gsm8k() {  # the GSM8K profile on the pass's even items (both halves: b's comes over the private network)
  mkdir -p ~/peer && scp -i ~/.ssh/kvnet_peer -o StrictHostKeyChecking=accept-new "ubuntu@$B:kvnet/results/gsm8k_b.jsonl" ~/peer/ \
    && $UV run python -m kvnet.controller fit --compute "results/gsm8k_a.jsonl,$HOME/peer/gsm8k_b.jsonl" --bw results/bw.jsonl --out $GSM_PROFILE \
    && cp $GSM_PROFILE results/
}
fit_docs() {  # the long-document profile on the full run's fit half
  $UV run python -m kvnet.controller fit --compute results/lqfull_bw0.jsonl --out $DOC_PROFILE && cp $DOC_PROFILE results/
}
need_profile() {  # the other pairs run the controller with the T4 pair's profile: it must have come with `aws.sh sync`
  [[ -f $1 ]] || { echo "missing $1: after the T4 session, on the laptop: cp results/final_raw/a/$(basename "$1") profiles/ && scripts/aws.sh sync"; return 1; }
}
restore_profiles() {  # profiles fit here earlier in the session, if something removed them (fit steps are not rerun)
  local f
  for f in results/qwen3-*_final.json; do
    [[ -f $f && ! -f profiles/${f#results/} ]] && cp "$f" profiles/ && echo "restored profiles/${f#results/} from results/"
  done
  return 0
}
alive() {  # the session recorded in results/session.pid is running (a pid reused after a reboot is not it)
  local pid
  pid=$(cat results/session.pid 2>/dev/null) && [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null \
    && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'session.sh run'
}

steps() { "plan_$1" 2>/dev/null || { echo "unknown plan: $1 (want t4, l4 or l40s)" >&2; return 1; }; }

manifest() {  # what this start ran on: one JSON line per start in results/session_<plan>_manifest.jsonl (pulled with the rest)
  local tok itype
  tok=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null)
  itype=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null)
  $UV run python - "$1" "$itype" >> "results/session_$1_manifest.jsonl" <<'PY'
import json, platform, subprocess, sys, time
import torch, transformers
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None
print(json.dumps({"plan": sys.argv[1], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "instance_type": sys.argv[2] or None,
                  "host": platform.node(), "commit": sh("git rev-parse HEAD"), "uncommitted_changes": bool(sh("git status --porcelain")),
                  "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
                  "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
                  "python": platform.python_version()}))
PY
}

run() {  # run PLAN: every step not yet done, in order; stop at the first failure
  local plan=$1 done_file=results/session_$1.done id cmd
  touch "$done_file"
  manifest "$plan" || echo "warning: could not write the session manifest"
  restore_profiles
  while IFS='|' read -r id cmd; do
    [[ -z $id ]] && continue
    if grep -qx "$id" "$done_file"; then echo "== $id: done before, skipped"; continue; fi
    echo "== $id: start $(date -u +%FT%TZ)"
    echo "   $cmd"
    if eval "$cmd" < /dev/null; then  # no stdin: an ssh inside a step would swallow the rest of the plan
      echo "$id" >> "$done_file"; echo "== $id: done $(date -u +%FT%TZ)"
    else
      echo "== $id: FAILED $(date -u +%FT%TZ): the session stops here; fix it, then start again (it resumes at $id)"
      return 1
    fi
  done < <(steps "$plan")
  echo "== session $plan: every step done $(date -u +%FT%TZ); from the laptop: DEST=results/final_raw$([[ $plan == t4 ]] || echo "_$plan") scripts/aws.sh pull"
}

case ${1:-} in
start)
  plan=${2:?plan: t4, l4 or l40s}
  steps "$plan" >/dev/null || exit 1
  [[ $(cat ~/.kvnet_role 2>/dev/null) == a ]] || { echo "run this on host a (scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start $plan')"; exit 1; }
  if alive; then echo "a session is already running (pid $(cat results/session.pid)): scripts/session.sh status"; exit 1; fi
  mkdir -p results
  setsid nohup "$SELF" run "$plan" >> "results/session_$plan.log" 2>&1 < /dev/null &
  echo $! > results/session.pid
  echo "session $plan started (pid $!); log: results/session_$plan.log; check: scripts/session.sh status"
  ;;
run) run "${2:?plan}" ;;
status)
  for f in results/session_*.done; do
    [[ -f $f ]] || continue
    p=${f#results/session_}; p=${p%.done}
    echo "plan $p: done: $(tr '\n' ' ' < "$f")"
    grep '^== ' "results/session_$p.log" 2>/dev/null | tail -1
  done
  if alive; then echo "running (pid $(cat results/session.pid))"; else echo "not running"; fi
  log=$(ls -t results/session_*.log 2>/dev/null | head -1)
  [[ -n $log ]] && { echo "--- $log (last 15 lines)"; tail -15 "$log"; }
  ;;
stop)
  if alive; then
    kill -- -"$(cat results/session.pid)" 2>/dev/null || kill "$(cat results/session.pid)"
    echo "stopped; the step it was in resumes (or restarts) on the next start. Jobs midterm_pass.sh detached on a and b"
    echo "(GSM8K compute passes: pgrep -af compute_pass, here and via scripts/aws.sh ssh b) keep running; a start waits for them"
  else
    echo "not running"
  fi
  ;;
plan) steps "${2:?plan}" | sed 's/|/: /' ;;
*) sed -n 2,18p "$0"; exit 1 ;;
esac
