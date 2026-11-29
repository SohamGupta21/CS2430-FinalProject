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
# A major problem stops the session at once, without retrying: a health gate (kvnet.gate) on a step's results, a GPU
# that stops answering, or the controller's loaded link not holding (exit 3; docs/experiments.md, "What stops the run").
# After the last step both hosts power off (STOP_AFTER=30 min later; self_stop): the pair is stopped, its results kept.
# Any other failed step runs again: once host b answers, if b had gone away or restarted (up to 5 times), else twice
# more, 10 min apart (every step resumes). Document links are the plan's (env T4_LINKS="6000 4000 2000" L4_LINKS="8000
# 4000 2000" L40S_LINKS="16000 8000 4000"), less the ones the session's own link check showed netem cannot hold.
set -uo pipefail
cd "$(dirname "$0")/.."
SELF=$PWD/scripts/session.sh UV=~/.local/bin/uv
source scripts/lib.sh  # B (host b's private IP), gate (kvnet.gate: exit 3 stops the session)
STOP_AFTER=${STOP_AFTER:-30}  # minutes from the last step until both hosts power off (0: never; self_stop)
T4_LINKS=${T4_LINKS:-"6000 4000 2000"} L4_LINKS=${L4_LINKS:-"8000 4000 2000"} L40S_LINKS=${L40S_LINKS:-"16000 8000 4000"}
GSM_PROFILE=profiles/qwen3-1.7b_t4_final.json DOC_PROFILE=profiles/qwen3-1.7b_t4_longqa_final.json
# the second live schedule (docs_dynamic2): the first's conditions in other orders and combinations (a low link under
# load, load on the unshaped link), so the live comparison rests on two runs, not one
DYN2="14:2000:prefill-loop,14:0:none,14:3000:none,14:0:prefill-loop,14:2000:none"
# the live GSM8K controller's formats: every profiled one but the size-matched random drops (controls; the replay agrees)
GSM_CHOICES="text kv_full kv_int8 kv_int4 kv_topk kv_latent_only kv_drop_critic kv_drop_planner kv_drop_prompts"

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
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
bench50|aside bench_link_final_rtt50.jsonl && RTT=50 LOCAL=0 TAG=final scripts/bench_pass.sh "0"
bw|aside bw.jsonl && scripts/bw_pass.sh "2 50" "10 25 50 100 250 500 1000 2500 0"
links|scripts/link_check.sh "6000:2 4000:2 3000:2 2000:2 0:50 1000:50" && UNTUNED=1 scripts/link_check.sh "0:50 1000:50"
gsm8k|STEPS=gsm8k POLL=120 scripts/measure.sh
spot|FIRST=101 scripts/spot_check.sh 10 "25 1000" "text kv_full kv_int8"
fit_gsm8k|fit_gsm8k
controller|FIRST=101 PROFILE=$GSM_PROFILE CHOICES="$GSM_CHOICES" TRANSPORT=codec STEPS=controller scripts/measure.sh
stress|STEPS=stress scripts/measure.sh
kvtext|STEPS=kvtext POLL=120 scripts/measure.sh
docs|links=\$(doc_links "$T4_LINKS" 4000) && LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$links"
fit_docs|fit_docs
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000" && gate a drift results/lqdrift_bw4000.jsonl results/lqfull_bw4000.jsonl
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
docs_dynamic|PROFILE=$DOC_PROFILE scripts/longqa_dynamic.sh
docs_dynamic2|TAG=lqdyn2 PROFILE=$DOC_PROFILE scripts/longqa_dynamic.sh "$DYN2"
hotpot|links=\$(doc_links 4000) && SUBSET=hotpotqa_e TAG=hotpot N=251 STEPS="all links" scripts/longqa_full.sh "\$links"
docs_4b|links=\$(doc_links "4000 2000 1000") && MODEL=Qwen/Qwen3-4B TAG=lqfull4b STEPS="all links" scripts/longqa_full.sh "\$links"
docs_06b|links=\$(doc_links 6000) && MODEL=Qwen/Qwen3-0.6B TAG=lqfull06b STEPS="all links" scripts/longqa_full.sh "\$links"
sustain|STEPS=sustain scripts/measure.sh
EOF
}
plan_l4() {
  cat <<EOF
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|scripts/link_check.sh "8000:2 4000:2 2000:2"
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B" scripts/bench_pass.sh
docs|links=\$(doc_links "$L4_LINKS" 4000) && LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$links"
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "4000" && gate a drift results/lqdrift_bw4000.jsonl results/lqfull_bw4000.jsonl
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 4000"
sustain|STEPS=sustain scripts/measure.sh
EOF
}
plan_l40s() {
  cat <<EOF
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all
links|scripts/link_check.sh "16000:2 8000:2 4000:2"
bench|aside $BENCH_FILES && TAG=final MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B" scripts/bench_pass.sh
gsm8k_8b|STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/measure.sh
docs|links=\$(doc_links "$L40S_LINKS" 8000) && LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "\$links"
docs_8b|links=\$(doc_links "8000 4000 2000") && MODEL=Qwen/Qwen3-8B TAG=lqfull8b STEPS="all links" scripts/longqa_full.sh "\$links"
gsm8k_8b_s43|SEED=43 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/measure.sh
gsm8k_8b_s44|SEED=44 STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 201" POLL=120 scripts/measure.sh
gsm8k_s43_s44|SEED="43 44" STEPS=gsm8k POLL=120 scripts/measure.sh
drift|TAG=lqdrift N=20 STEPS=links scripts/longqa_full.sh "8000" && gate a drift results/lqdrift_bw8000.jsonl results/lqfull_bw8000.jsonl
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 149 "0 8000"
sustain|STEPS=sustain scripts/measure.sh
EOF
}

# smoke plans: each pair's plan on a few items, documents and links, through the same scripts, file names, health gates
# and handoffs, so a problem that only real hardware shows (netem at multi-Gbps, a first boot, disk, 8B in bfloat16,
# two 1.7B passes on one GPU) turns up in ~1 h instead of hours into the real run; the session log's timestamps give
# each step's real duration. docs_long / docs_long_4b: the longest documents (14k-16k tokens) on the T4, loaded 1.7B
# and 4B, the cases nearest its memory limit (kvnet.smoke lists any out-of-memory messages). scripts/run_pairs.sh SMOKE=1 runs them; the real run's fresh moves their results aside.
plan_smoke_t4() {
  cat <<EOF
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
bw|aside bw.jsonl && scripts/bw_pass.sh "2" "1000 0"
links|scripts/link_check.sh "6000:2 4000:2 0:50" && UNTUNED=1 scripts/link_check.sh "0:50"
gsm8k|STEPS=gsm8k ITEMS="101 103" POLL=30 scripts/measure.sh
spot|FIRST=101 scripts/spot_check.sh 2 "1000" "text kv_full"
fit_gsm8k|fit_gsm8k
controller|FIRST=101 PROFILE=$GSM_PROFILE CHOICES="$GSM_CHOICES" TRANSPORT=codec scripts/controller_check.sh 1 "100" && gate a gsm8k results/controller_live_bw100.jsonl
docs|links=\$(doc_links "6000 4000" 4000) && N=8 LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$links"
fit_docs|fit_docs
drift|TAG=lqdrift N=3 STEPS=links scripts/longqa_full.sh "4000" && gate a drift results/lqdrift_bw4000.jsonl results/lqfull_bw4000.jsonl
docs_controller|PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 8 "4000"
docs_dynamic|PROFILE=$DOC_PROFILE N=8 scripts/longqa_dynamic.sh "2:0:none,2:2000:prefill-loop"
docs_4b|links=\$(doc_links 4000) && MODEL=Qwen/Qwen3-4B TAG=lqfull4b N=3 STEPS="all links" scripts/longqa_full.sh "\$links"
docs_long|DOC_MIN=14000 TAG=lqlong N=3 LOAD_BWS=0 STEPS="links load" scripts/longqa_full.sh "4000"
docs_long_4b|DOC_MIN=14000 MODEL=Qwen/Qwen3-4B TAG=lqlong4b N=3 STEPS=links scripts/longqa_full.sh "4000"
EOF
}
plan_smoke_l4() {
  cat <<EOF
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|scripts/link_check.sh "8000:2 4000:2"
docs|links=\$(doc_links "8000 4000" 4000) && N=8 LOAD_BWS="0 4000" STEPS="all links load" scripts/longqa_full.sh "\$links"
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 8 "4000"
EOF
}
plan_smoke_l40s() {
  cat <<EOF
prefetch|prefetch "Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all
links|scripts/link_check.sh "16000:2 8000:2"
gsm8k_8b|STEPS=gsm8k MODEL=Qwen/Qwen3-8B GSM8K_TAG=gsm8k8b ITEMS="101 105" POLL=30 scripts/measure.sh
gsm8k_s43_s44|SEED="43 44" STEPS=gsm8k ITEMS="101 103" POLL=30 scripts/measure.sh
docs|links=\$(doc_links "16000 8000" 8000) && N=8 LOAD_BWS="0 8000" STEPS="all links load" scripts/longqa_full.sh "\$links"
docs_8b|links=\$(doc_links 8000) && MODEL=Qwen/Qwen3-8B TAG=lqfull8b N=3 STEPS="all links" scripts/longqa_full.sh "\$links"
docs_controller|wait_profile $DOC_PROFILE && PROFILE=$DOC_PROFILE scripts/longqa_controller.sh 8 "8000"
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
doc_links() {  # doc_links "<Mbps ...>" [REQUIRED_MBPS ...]: the document links netem held in this session's link check
  # (>= 90% of the setting with 8 streams, the KV path's stripes); a setting it did not check is kept. If none of the
  # planned links held: the highest checked setting below them that did (logged). Exit 3 (the session stops) when a
  # required link (the live controller's loaded link) did not hold, or nothing at 2 ms did. Prints the links; every
  # decision also goes to results/doc_links.log.
  python3 - "$@" <<'PY'
import glob, json, re, statistics, sys
links, required, keep, log = sys.argv[1].split(), sys.argv[2:], [], open("results/doc_links.log", "a")
def say(m):
    print(m, file=sys.stderr)
    print(m, file=log)
def delivered(bw):  # Gbps netem delivered at bw Mbps, RTT 2 ms, 8 streams (as kvnet.analyze.handoff.iperf_gbps); None: not checked
    f = sorted(glob.glob(f"results/linkcheck_bw{bw}_rtt2_P8.json"))
    if not f:
        return None
    r = [x["sum"]["bits_per_second"] / 1e9 for x in json.load(open(f[-1])).get("intervals", [])]
    return statistics.median(r[1:] if len(r) > 2 else r) if r else 0.0
held = lambda bw: (g := delivered(bw)) is None or g >= 0.9 * int(bw) / 1000  # noqa: E731
for bw in links:
    g = delivered(bw)
    keep += [bw] if held(bw) else []
    say(f"doc_links: {bw} Mbps " + ("was not in the link check: kept" if g is None else
        f"delivered {g:.2f} Gbps: {'kept' if held(bw) else 'left out, netem does not hold it'}"))
if bad := [bw for bw in required if not held(bw)]:
    say(f"doc_links: the required link {bad} did not hold: the live controller's loaded runs depend on it; stopping")
    sys.exit(3)
if not keep:
    checked = sorted(int(m.group(1)) for f in glob.glob("results/linkcheck_bw*_rtt2_P8.json")
                     if (m := re.search(r"_bw(\d+)_rtt2", f)) and int(m.group(1)) > 0)
    below = [bw for bw in checked if bw <= max(map(int, links)) and held(bw)]
    if not below:
        say(f"doc_links: none of {links} held, nor any checked setting below them: netem is not shaping; stopping")
        sys.exit(3)
    keep = [str(below[-1])]
    say(f"doc_links: none of {links} held: using {keep[0]} Mbps, the highest checked setting below them that did")
print(" ".join(keep))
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
prefetch() {  # prefetch "<models>": every download the plan needs, on both hosts, then the free disk (kvnet.prefetch;
  # exit 3 when it would run short)
  local h rc
  for h in a b; do
    scripts/aws.sh ssh $h "cd kvnet && ~/.local/bin/uv run python -m kvnet.prefetch --models $1" < /dev/null
    rc=$?
    if [[ $rc != 0 ]]; then echo "   prefetch failed on host $h"; return $rc; fi
  done
}
gpus_ok() {  # both GPUs answer (an NVIDIA driver problem would fail every later step: stop rather than fail each one)
  if ! nvidia-smi -L >/dev/null 2>&1; then echo "   host a: nvidia-smi fails"; return 1; fi
  scripts/aws.sh ssh b "nvidia-smi -L >/dev/null 2>&1" < /dev/null
  case $? in 0 | 255) return 0 ;; *) echo "   host b: nvidia-smi fails"; return 1 ;; esac  # 255: b unreachable (retried)
}
wait_b() {  # until host b answers over ssh
  local n=0
  until [[ -n $(boot_b) ]]; do
    if ((n % 30 == 0)); then echo "   host b does not answer (${n} min so far): waiting"; fi
    sleep 60
    n=$((n + 1))
  done
}
imds() {  # imds PATH: an instance metadata value (instance-type)
  local tok
  tok=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null)
  curl -s -m 2 -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null
}
restore_profiles() {  # profiles fit here earlier in the session, if something removed them (fit steps are not rerun)
  local f
  for f in results/qwen3-*_final.json; do
    [[ -f $f && ! -f profiles/${f#results/} ]] && cp "$f" profiles/ && echo "restored profiles/${f#results/} from results/"
  done
  return 0
}
self_stop() {  # both hosts power off STOP_AFTER minutes from now. EC2 stops a machine shut down from inside (aws.sh
  # launches them so): disks and results are kept, and a finished pair costs nothing while the laptop sleeps. An awake
  # laptop (run_pairs.sh polls every 10 min) pulls and stops the pair first; one that wakes later starts it to pull it.
  # A systemd timer, not shutdown +N, which refuses ssh logins (a pull) for its last 5 minutes; a restart clears it.
  # Its line is not a "== " line: run_pairs.sh reads the log's last one for "every step done".
  ((STOP_AFTER > 0)) || return 0
  scripts/aws.sh ssh b "sudo systemd-run -q --on-active=${STOP_AFTER}min systemctl poweroff" < /dev/null \
    || echo "   host b: could not schedule its power-off (it stays running)"
  sudo systemd-run -q --on-active="${STOP_AFTER}min" systemctl poweroff || echo "   host a: could not schedule its power-off (it stays running)"
  echo "   both hosts power off at $(date -u -d "+$STOP_AFTER min" +%TZ) (stopped: disks and results kept) unless the laptop stops them first"
}
alive() {  # the session recorded in results/session.pid is running (a pid reused after a reboot is not it)
  local pid
  pid=$(cat results/session.pid 2>/dev/null) && [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null \
    && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'session.sh run'
}

steps() { "plan_$1" 2>/dev/null || { echo "unknown plan: $1 (want t4, l4, l40s, or smoke_t4, smoke_l4, smoke_l40s)" >&2; return 1; }; }

manifest() {  # manifest PLAN EVENT: what this start (or end) ran on, one JSON line in results/session_<plan>_manifest.jsonl
  # (pulled with the rest; kvnet.verify checks one commit per pair). models: the Hugging Face snapshot of each cached
  # model, so the weights are pinned too (at the first start they are not downloaded yet: the end line has them)
  $UV run python - "$1" "$(imds instance-type)" "$2" >> "results/session_$1_manifest.jsonl" <<'PY'
import glob, json, os, platform, subprocess, sys, time
import torch, transformers
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None
# tracked files sync leaves out on purpose are not changes: results/ (the hosts' own) and the submodule's slides PDF
# (--ignore-submodules=dirty: a submodule at another commit still counts)
GIT_STATUS = "git status --porcelain --untracked-files=no --ignore-submodules=dirty -- . ':(exclude)results'"
hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
models = {os.path.basename(d)[len("models--"):].replace("--", "/"): open(os.path.join(d, "refs", "main")).read().strip()
          for d in sorted(glob.glob(os.path.join(hub, "models--*"))) if os.path.exists(os.path.join(d, "refs", "main"))}
print(json.dumps({"plan": sys.argv[1], "event": sys.argv[3], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "instance_type": sys.argv[2] or None, "host": platform.node(),
                  "commit": sh("git rev-parse HEAD"), "uncommitted_changes": bool(sh(GIT_STATUS)),
                  "models": models,
                  "gpu": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
                  "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
                  "python": platform.python_version()}))
PY
}

run() {  # run PLAN: every step not yet done, in order. Exit 3 from a step (a health gate, kvnet.gate, or doc_links found
  # a major problem) or a GPU that stops answering stops the session at once: no retry, nothing more collected. Any
  # other failure runs the step again (every step resumes): once host b answers, if b had gone away or restarted (up to
  # 5 times); else twice more, 10 min apart (a passing failure: a download, a dropped connection). Then it stops.
  local plan=$1 done_file=results/session_$1.done id cmd tries again boot now rc
  touch "$done_file"
  manifest "$plan" start || echo "warning: could not write the session manifest"
  restore_profiles
  while IFS='|' read -r id cmd; do
    [[ -z $id ]] && continue
    if grep -qx "$id" "$done_file"; then echo "== $id: done before, skipped"; continue; fi
    echo "== $id: start $(date -u +%FT%TZ)"
    echo "   $cmd"
    tries=0 again=0 boot=$(boot_b)
    while true; do
      if ! gpus_ok; then
        echo "== $id: FATAL $(date -u +%FT%TZ): a GPU does not answer; the session stops here (fix the host, then start again)"
        return 1
      fi
      eval "$cmd" < /dev/null  # no stdin: an ssh inside a step would swallow the rest of the plan
      rc=$?
      if [[ $rc == 0 ]]; then break; fi
      if [[ $rc == 3 ]]; then
        echo "== $id: FATAL $(date -u +%FT%TZ): a major problem in its results (above); the session stops here, without retrying"
        return 1
      fi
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
  manifest "$plan" end || echo "warning: could not write the session manifest"
  echo "== session $plan: every step done $(date -u +%FT%TZ); from the laptop: PAIR=$plan scripts/aws.sh pull"
  self_stop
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
    echo "stopped; the step it was in resumes (or restarts) on the next start. Jobs measure.sh detached on a and b"
    echo "(GSM8K compute passes: pgrep -af compute_pass, here and via scripts/aws.sh ssh b) keep running; a start waits for them"
  else
    echo "not running"
  fi
  ;;
plan) steps "${2:?plan}" | sed 's/|/: /' ;;
*) sed -n 2,21p "$0"; exit 1 ;;
esac
