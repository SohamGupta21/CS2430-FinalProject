#!/usr/bin/env bash
# The final session for one machine pair, run ON host a, so the laptop only starts it, checks on it and pulls results
# (docs/experiments.md, section 4). After `PAIR=<p> scripts/aws.sh up`, then `sync` and `fresh` (each with PAIR=<p>):
#   PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start t4'   plans t4 | l4 | l40s (one per pair, run in
#                                                                     that order; scripts/run_pairs.sh chains them)
#   PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status'     steps done, the current one, the log's tail
#   PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh stop'       stop it (start again later: it resumes)
#   scripts/session.sh plan t4                                         print the steps (anywhere; runs nothing)
# start detaches (setsid nohup): closing the laptop does not stop it. Steps run in order, logged to
# results/session_<plan>.log; a finished step is recorded in results/session_<plan>.done and skipped on the next start;
# the first failing step stops the session (look at the log, fix, start again: it resumes at that step). Each step is a
# script that is resumable itself, except the ones whose outputs only append (bw, bench*): those first move a failed
# try's partial files aside (<file>.partial-<time>, kept and pulled, never analyzed) and start them over. The controller
# profiles are fit here and kept in results/ too: `aws.sh pull` brings them back, and a start restores them from there
# if a sync removed them. The L4 and L40S plans end with the controller on the T4 pair's document profile: that step
# waits until `PAIR=<p> scripts/aws.sh profiles` (laptop) has brought it, once the T4 session has done fit_docs.
# Machines that go away: a step that fails while host b does not answer, or after b restarted (a spot machine AWS
# reclaimed and started again), waits for b and runs again (up to 5 times; every step resumes). On a spot host a, start
# also adds a boot hook (cron @reboot): after AWS stops and restarts a, the session starts again once b answers, unless
# it was stopped (session.sh stop) or had finished. Env overrides: T4_LINKS="6000 4000 2000"  L4_LINKS="8000 4000 2000"
# L40S_LINKS="16000 8000 4000" (document links: pick them from the link check; set before start).
set -uo pipefail
cd "$(dirname "$0")/.."
SELF=$PWD/scripts/session.sh UV=~/.local/bin/uv
T4_LINKS=${T4_LINKS:-"6000 4000 2000"} L4_LINKS=${L4_LINKS:-"8000 4000 2000"} L40S_LINKS=${L40S_LINKS:-"16000 8000 4000"}
GSM_PROFILE=profiles/qwen3-1.7b_t4_final.json DOC_PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json
# the second live schedule (docs_dynamic2): the first's conditions in other orders and combinations (a low link under
# load, load on the unshaped link), so the live comparison rests on two runs, not one
DYN2="14:2000:prefill-loop,14:0:none,14:3000:none,14:0:prefill-loop,14:2000:none"
# the live GSM8K controller's formats: every profiled one but the size-matched random drops (controls; the replay agrees)
GSM_CHOICES="text kv_full kv_int8 kv_int4 kv_topk kv_latent_only kv_drop_critic kv_drop_planner kv_drop_prompts"
B=$(awk '$1=="b"{print $3}' .aws_hosts 2>/dev/null)

# a plan: one "id|command" per line, run in order; a command may use the helpers below. The document runs' loaded
# passes (LOAD_BWS) are at the links the document controller runs at under load, so each live run has a fixed baseline.
# The GSM8K passes run three times (seeds 42, 43, 44: the Judger samples, so each seed is another draw of every answer);
# the extra seeds are accuracy only (the profile and every timing come from seed 42, so nothing waits on them). The
# 1.7B model's extra seeds run on the L40S pair, next to 8B's: it decodes ~2.7x faster than a T4 (memory bandwidth), and
# it shortens the T4 plan, the longest, by ~21 h; same model, same fp16 weights, only the GPU's rounding differs. Both
# run at the same time (four 1.7B copies per 48 GB GPU; their timing is not used); 8B's two do not fit side by side.
BENCH_FILES="bench_final_a.jsonl bench_final_b.jsonl bench_link_final.jsonl"
plan_t4() {
  cat <<EOF
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
bench50|aside bench_link_final_rtt50.jsonl && RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"
bw|aside bw.jsonl && scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"
links|scripts/link_check.sh "6000:2 4000:2 3000:2 2000:2 0:50 1000:50" && UNTUNED=1 scripts/link_check.sh "0:50 1000:50"
gsm8k|STEPS=gsm8k POLL=120 scripts/midterm_pass.sh
spot|FIRST=101 scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"
fit_gsm8k|fit_gsm8k
controller|FIRST=101 PROFILE=$GSM_PROFILE CHOICES="$GSM_CHOICES" TRANSPORT=codec STEPS=controller scripts/midterm_pass.sh
stress|STEPS="stress sustain" scripts/midterm_pass.sh
kvtext|STEPS=kvtext POLL=120 scripts/midterm_pass.sh
docs|LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$(doc_links "$T4_LINKS")"
fit_docs|fit_docs
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000"
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
docs_dynamic|PROFILE=$DOC_PROFILE scripts/longqa_dynamic.sh
docs_dynamic2|TAG=lqdyn2 PROFILE=$DOC_PROFILE scripts/longqa_dynamic.sh "$DYN2"
hotpot|SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "\$(doc_links 4000)"
docs_4b|MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links" scripts/longqa_full.sh "\$(doc_links "4000 2000 1000")"
docs_06b|MODEL=Qwen/Qwen3-0.6B TAG=lqfull06b STEPS="all links" scripts/longqa_full.sh "\$(doc_links 6000)"
EOF
}
plan_l4() {
  cat <<EOF
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|scripts/link_check.sh "8000:2 4000:2 2000:2"
sustain|STEPS=sustain scripts/midterm_pass.sh
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
docs|LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$(doc_links "$L4_LINKS")"
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000"
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
EOF
}
plan_l40s() {
  cat <<EOF
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all
links|scripts/link_check.sh "16000:2 8000:2 4000:2"
sustain|STEPS=sustain scripts/midterm_pass.sh
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" scripts/bench_pass.sh
gsm8k_8b|STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
docs|LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "\$(doc_links "$L40S_LINKS")"
docs_8b|MODEL=Qwen/Qwen3-8B TAG=lqfull8b STEPS="all links" scripts/longqa_full.sh "\$(doc_links "8000 4000 2000")"
gsm8k_8b_s43|SEED=43 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
gsm8k_8b_s44|SEED=44 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/midterm_pass.sh
gsm8k_s43_s44|SEED="43 44" STEPS=gsm8k POLL=120 scripts/midterm_pass.sh
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "8000"
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 8000"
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
doc_links() {  # doc_links "<Mbps ...>": the document links netem held in this session's link check (>= 90% of the
  # setting with 8 streams, the KV path's stripes); a setting it did not check is kept, and if none held all are kept
  # (the analysis reports what each transfer got). Prints the links; each decision goes to the log and doc_links.log
  python3 - "$1" <<'PY' || echo "$1"  # if this fails, the links as planned
import glob, json, statistics, sys
links, keep, log = sys.argv[1].split(), [], open("results/doc_links.log", "a")
def say(m):
    print(m, file=sys.stderr)
    print(m, file=log)
for bw in links:
    f = sorted(glob.glob(f"results/linkcheck_bw{bw}_rtt2_P8.json"))
    if not f:
        keep.append(bw)
        say(f"doc_links: {bw} Mbps was not in the link check: kept")
        continue
    r = [x["sum"]["bits_per_second"] / 1e9 for x in json.load(open(f[-1]))["intervals"]]
    got = statistics.median(r[1:] if len(r) > 2 else r)  # as kvnet.analyze.handoff.iperf_gbps
    ok = got >= 0.9 * int(bw) / 1000
    keep += [bw] if ok else []
    say(f"doc_links: {bw} Mbps delivered {got:.2f} Gbps: {'kept' if ok else 'left out, netem does not hold it'}")
if not keep:
    say(f"doc_links: no setting of {links} held: all kept (see the delivered-goodput tables)")
print(" ".join(keep or links))
PY
}
wait_profile() {  # wait_profile FILE: the other pairs run the controller on the T4 pair's profile; the pairs run at once,
  # so it may still be on its way (the laptop brings it with `aws.sh profiles`); the plans put this step last
  local n=0
  until [[ -f $1 ]]; do
    if ((n % 60 == 0)); then
      echo "   waiting for $1 (${n} min so far): once the T4 session has done fit_docs, on the laptop: PAIR=$plan scripts/aws.sh profiles"
    fi
    sleep 60
    n=$((n + 1))
  done
  echo "   $1 is here"
}
boot_b() {  # host b's boot id (empty if b does not answer): it changes when b restarts. No stdin: inside run()'s plan loop
  timeout 90 scripts/aws.sh ssh b 'cat /proc/sys/kernel/random/boot_id' < /dev/null 2>/dev/null
}
wait_b() {  # until host b answers over ssh
  local n=0
  until [[ -n $(boot_b) ]]; do
    if ((n % 30 == 0)); then echo "   host b does not answer (${n} min so far): waiting"; fi
    sleep 60
    n=$((n + 1))
  done
}
imds() {  # imds PATH: an instance metadata value (instance-type, instance-life-cycle: spot or on-demand)
  local tok
  tok=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null)
  curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null
}
HOOK="# kvnet session resume"  # marks the boot hook in host a's crontab
boot_hook() {  # on a spot machine: start the session again after AWS stops and restarts it (resume decides at boot)
  [[ $(imds instance-life-cycle) == spot ]] || return 0
  local others
  others=$(crontab -l 2>/dev/null | grep -vF "$HOOK")  # read in full before writing: any other entries stay
  printf '%s%s\n' "${others:+$others$'\n'}" "@reboot $SELF resume >> $PWD/results/session_resume.log 2>&1 $HOOK" | crontab - \
    && echo "spot machine: after AWS stops and restarts it, the session starts again by itself (session.sh stop keeps it stopped)"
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

manifest() {  # manifest PLAN EVENT: what this start (or end) ran on, one JSON line in results/session_<plan>_manifest.jsonl
  # (pulled with the rest; kvnet.verify checks one commit per pair). models: the Hugging Face snapshot of each cached
  # model, so the weights are pinned too (at the first start they are not downloaded yet: the end line has them)
  $UV run python - "$1" "$(imds instance-type)" "$(imds instance-life-cycle)" "$2" >> "results/session_$1_manifest.jsonl" <<'PY'
import glob, json, os, platform, subprocess, sys, time
import torch, transformers
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None
hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
models = {os.path.basename(d)[len("models--"):].replace("--", "/"): open(os.path.join(d, "refs", "main")).read().strip()
          for d in sorted(glob.glob(os.path.join(hub, "models--*"))) if os.path.exists(os.path.join(d, "refs", "main"))}
print(json.dumps({"plan": sys.argv[1], "event": sys.argv[4], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "instance_type": sys.argv[2] or None, "lifecycle": sys.argv[3] or None, "host": platform.node(),
                  "commit": sh("git rev-parse HEAD"), "uncommitted_changes": bool(sh("git status --porcelain --untracked-files=no")),
                  "models": models,
                  "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
                  "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
                  "python": platform.python_version()}))
PY
}

run() {  # run PLAN: every step not yet done, in order. A step that fails runs again (every step resumes): after host b
  # comes back, if b had gone away or restarted (up to 5 times); else twice more, 10 min apart (a passing failure: a
  # download, a dropped connection). Then the session stops there.
  local plan=$1 done_file=results/session_$1.done id cmd tries again boot now
  touch "$done_file"
  manifest "$plan" start || echo "warning: could not write the session manifest"
  restore_profiles
  while IFS='|' read -r id cmd; do
    [[ -z $id ]] && continue
    if grep -qx "$id" "$done_file"; then echo "== $id: done before, skipped"; continue; fi
    echo "== $id: start $(date -u +%FT%TZ)"
    echo "   $cmd"
    tries=0 again=0 boot=$(boot_b)
    until eval "$cmd" < /dev/null; do  # no stdin: an ssh inside a step would swallow the rest of the plan
      now=$(boot_b)
      if ((tries < 5)) && [[ -z $now || $now != "$boot" ]]; then
        tries=$((tries + 1))
        echo "== $id: failed while host b $([[ -z $now ]] && echo "did not answer" || echo "had restarted") $(date -u +%FT%TZ): retry $tries of 5 once b answers"
        wait_b
        boot=$(boot_b)
        echo "== $id: again $(date -u +%FT%TZ)"
        continue
      elif ((again < 2)); then
        again=$((again + 1))
        echo "== $id: failed $(date -u +%FT%TZ): retry $again of 2 in 10 min (it resumes where it stopped)"
        sleep 600
        boot=$(boot_b)
        echo "== $id: again $(date -u +%FT%TZ)"
        continue
      fi
      echo "== $id: FAILED $(date -u +%FT%TZ): the session stops here; fix it, then start again (it resumes at $id)"
      return 1
    done
    echo "$id" >> "$done_file"; echo "== $id: done $(date -u +%FT%TZ)"
  done < <(steps "$plan")
  rm -f results/session.resume
  manifest "$plan" end || echo "warning: could not write the session manifest"
  echo "== session $plan: every step done $(date -u +%FT%TZ); from the laptop: PAIR=$plan scripts/aws.sh pull"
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
  echo "$plan" > results/session.resume  # a boot hook starts this plan again after a restart, until stop or the end
  echo "session $plan started (pid $!); log: results/session_$plan.log; check: scripts/session.sh status"
  boot_hook
  ;;
run) run "${2:?plan}" ;;
resume)  # at boot, from the hook (spot machines): start the session again if one was running and not stopped
  plan=$(cat results/session.resume 2>/dev/null) && [[ -n $plan ]] || exit 0
  echo "$(date -u +%FT%TZ) restarted: session $plan starts again once host b answers"
  until [[ -n $(boot_b) ]]; do sleep 30; done
  exec "$SELF" start "$plan"
  ;;
status)
  for f in results/session_*.done; do
    [[ -f $f ]] || continue
    p=${f#results/session_}; p=${p%.done}
    echo "plan $p: done: $(tr '\n' ' ' < "$f")"
    grep '^== ' "results/session_$p.log" 2>/dev/null | tail -1
  done
  if alive; then echo "running (pid $(cat results/session.pid))"; else echo "not running"; fi
  if [[ -f results/session.resume ]] && crontab -l 2>/dev/null | grep -qF "$HOOK"; then
    echo "spot machine: starts again by itself after a restart (session.sh stop to keep it stopped)"
  fi
  log=$(ls -t results/session_*.log 2>/dev/null | head -1)
  [[ -n $log ]] && { echo "--- $log (last 15 lines)"; tail -15 "$log"; }
  ;;
stop)
  rm -f results/session.resume  # and no restart after a reboot
  if alive; then
    kill -- -"$(cat results/session.pid)" 2>/dev/null || kill "$(cat results/session.pid)"
    echo "stopped; the step it was in resumes (or restarts) on the next start. Jobs midterm_pass.sh detached on a and b"
    echo "(GSM8K compute passes: pgrep -af compute_pass, here and via scripts/aws.sh ssh b) keep running; a start waits for them"
  else
    echo "not running"
  fi
  ;;
plan) steps "${2:?plan}" | sed 's/|/: /' ;;
*) sed -n 2,21p "$0"; exit 1 ;;
esac
