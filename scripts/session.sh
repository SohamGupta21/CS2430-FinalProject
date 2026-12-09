#!/usr/bin/env bash
# The final session for one machine pair, run ON host a, so the laptop only starts it, checks on it and pulls results
# (docs/experiments.md, section 4). After `PAIR=<p> scripts/aws.sh up`, then `sync` and `fresh` (each with PAIR=<p>):
#   PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh start t4'   plans t4 | l4 | l40s (one per pair, run in
#                                                                     that order; scripts/run_pairs.sh chains them;
#                                                                     the ext run: ext_t4 | ext_l4 | ext_l40s, EXT=1)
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

# ext plans: the run after the final one (the professor's feedback; docs/experiments.md, section 8). Every
# Figure 1a method on both tasks (documents: the lossy caches doc_kv_int8/int4/topk and notes next to doc_text and
# doc_kv; GSM8K: every format), and the controller live over all of them at a 5-point budget (EXT_TOL) on held-out items:
# fixed links from 10 Mbps to the pair's maximum (unshaped, bw 0), idle and busy receiver (kvnet.gpu_load), one changing
# schedule. Each step writes new file names (ext*), and the first step stops the session unless both hosts' results/
# are empty (scripts/aws.sh fresh): nothing here resumes from, skips because of or appends to an older session's files.
# GSM8K's replay baseline (every format on the controller's 100 held-out questions, odd items 101-299): on the T4 the
# final run's pass (101-199) and extgsm (201-299), on the L4 and L40S extgsm (101-299). T4: its own profiles. L4 and
# L40S: the T4's, self-calibrated at the session's first controller run (one CALIB_OUT per task, reused by the later
# runs) and, for the calibration comparison, as they are. The GSM8K profile is the final T4
# run's (committed, time parts); the document one is fit by ext_t4 (fit_docs) and handed on (PROFILE_TAG=ext
# scripts/aws.sh profiles; run_pairs.sh EXT=1 does it). Steps run by priority: 8B last on the L4, where it may not fit
# (16.4 GB of weights on a 24 GB GPU and a 16 GiB host): there a failure, exit 3 included, is logged and skipped, so the
# session ends and run_pairs.sh goes on to the L40S, which runs 8B in full.
EXT_TOL=0.05
EXT_GSM_PROFILE=profiles/qwen3-1.7b_t4_gsm8k_parts.json EXT_DOC_PROFILE=profiles/qwen3-1.7b_t4_longqa_ext.json
EXT_8B_PROFILE=profiles/qwen3-8b_l40s_longqa_ext.json
DOC_METHODS="doc_text doc_kv doc_kv_int8 doc_kv_int4 doc_kv_topk notes"  # what the document controller may pick
DOC_CACHES="doc_text doc_kv doc_kv_int8 doc_kv_int4 doc_kv_topk"  # measured at shaped links (notes: ~1 KB, as at bw 0)
# the changing schedule's fixed pass runs every method, notes too (~5 s more per message): the controller may pick it,
# and its F1 is part of the budget the best single method is held to
GSM_KV=kv_full,kv_int8,kv_int4,kv_topk,kv_latent_only,kv_drop_critic,kv_drop_planner,kv_drop_prompts  # GSM_CHOICES' KV
# the loaded GSM8K baselines: the formats within 5 points of the profile's best but text (~62 s of writing: 3x slower)
GSM_BUSY="kv_full kv_topk kv_latent_only kv_drop_critic kv_drop_prompts"
GSM_LINKS="0 10 100 1000"  # unshaped first: a session's first GSM8K controller run calibrates (idle, unshaped)
plan_ext_t4() {
  local links="4000 2000 1000" busy="0 4000" dyn="12:0:none,12:2000:none,12:500:prefill-loop,12:4000:none,12:1000:none,12:0:prefill-loop"
  cat <<EOF
fresh|fresh_check
prefetch|prefetch "Qwen/Qwen3-1.7B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|TAG=extlink scripts/link_check.sh "4000:2 2000:2 1000:2 100:2 10:2"
bw|aside extbw.jsonl && OUT=extbw scripts/bw_pass.sh "2" "$GSM_LINKS"
docs|TAG=extlq ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
fit_docs|fit_docs results/extlq_bw0.jsonl $EXT_DOC_PROFILE
docs_links|ext_doc_links extlq "$links" 4000 "$busy"
docs_controller|ext_doc_ctl extlqctl $EXT_DOC_PROFILE "$links" "$busy"
docs_dynamic|TAG=extlqdyn PROFILE=$EXT_DOC_PROFILE CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL FIXED="$DOC_METHODS" ONLINE_SENDER=1 scripts/longqa_dynamic.sh "$dyn"
gsm_drift|PARITY=odd FIRST=101 scripts/compute_pass.sh results/extgsmdrift_a.jsonl 121 ${GSM_BUSY// /,} && gate a gsm8k results/extgsmdrift_a.jsonl
gsm_controller|ext_gsm_ctl extgsm 100 "$GSM_LINKS"
gsm_busy|FIXED="$GSM_BUSY" ext_gsm_ctl extgsmfixed 40 0 prefill-loop && ext_gsm_ctl extgsm 40 0 prefill-loop
gsm8k|STEPS=gsm8k GSM8K_TAG=extgsm ITEMS="201 301" PARITY=odd KV_FMTS=$GSM_KV POLL=120 scripts/measure.sh
hotpot|TAG=exthotpot SUBSET=hotpotqa_e N=251 ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
EOF
}
plan_ext_l4() {
  local links="8000 4000 2000 1000" busy="0 4000" dyn="12:0:none,12:2000:none,12:500:prefill-loop,12:8000:none,12:1000:none,12:0:prefill-loop"
  cat <<EOF
fresh|fresh_check
prefetch|prefetch "Qwen/Qwen3-1.7B Qwen/Qwen3-8B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|TAG=extlink scripts/link_check.sh "8000:2 4000:2 2000:2 1000:2 100:2 10:2"
bw|aside extbw.jsonl && OUT=extbw scripts/bw_pass.sh "2" "$GSM_LINKS"
docs|TAG=extlq ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
docs_links|ext_doc_links extlq "$links" 4000 "$busy"
docs_controller|wait_profile $EXT_DOC_PROFILE && CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl ext_doc_ctl extlqcal $EXT_DOC_PROFILE "$links" "$busy"
docs_controller_t4|ext_doc_ctl extlqt4 $EXT_DOC_PROFILE "$links" "$busy"
docs_dynamic|TAG=extlqdyn PROFILE=$EXT_DOC_PROFILE CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL FIXED="$DOC_METHODS" ONLINE_SENDER=1 CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl scripts/longqa_dynamic.sh "$dyn"
gsm8k|STEPS=gsm8k GSM8K_TAG=extgsm PARITY=odd KV_FMTS=$GSM_KV POLL=120 scripts/measure.sh
gsm_controller|CALIBRATE=2 CALIB_OUT=results/extgsmcal_calib.jsonl ext_gsm_ctl extgsmcal 100 "$GSM_LINKS"
gsm_controller_t4|ext_gsm_ctl extgsmt4 100 1000
gsm_busy|FIXED="$GSM_BUSY" ext_gsm_ctl extgsmfixed 40 0 prefill-loop && CALIBRATE=2 CALIB_OUT=results/extgsmcal_calib.jsonl ext_gsm_ctl extgsmcal 40 0 prefill-loop
bench_8b|{ aside bench_ext8b_a.jsonl bench_ext8b_b.jsonl bench_link_ext8b.jsonl && TAG=ext8b MODELS="Qwen/Qwen3-8B" scripts/bench_pass.sh; } || echo "   8B on the L4 failed (above; it may not fit): skipped, the L40S runs 8B"
docs_8b|{ TAG=extlq8b MODEL=Qwen/Qwen3-8B ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh; } || echo "   8B on the L4 failed (above; it may not fit): skipped, the L40S runs 8B"
docs_8b_links|{ MODEL=Qwen/Qwen3-8B ext_doc_links extlq8b "4000 2000 1000" "" ""; } || echo "   8B on the L4 failed (above; it may not fit): skipped, the L40S runs 8B"
EOF
}
plan_ext_l40s() {
  local links="16000 8000 4000 2000 1000" busy="0 8000" dyn="12:0:none,12:8000:none,12:1000:prefill-loop,12:16000:none,12:2000:none,12:0:prefill-loop"
  cat <<EOF
fresh|fresh_check
prefetch|prefetch "Qwen/Qwen3-1.7B Qwen/Qwen3-8B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-8B scripts/selftest.sh all
links|TAG=extlink scripts/link_check.sh "16000:2 8000:2 4000:2 2000:2 1000:2 100:2 10:2"
bw|aside extbw.jsonl && OUT=extbw scripts/bw_pass.sh "2" "$GSM_LINKS"
docs|TAG=extlq ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
docs_links|ext_doc_links extlq "$links" 8000 "$busy"
docs_controller|wait_profile $EXT_DOC_PROFILE && CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl ext_doc_ctl extlqcal $EXT_DOC_PROFILE "$links" "$busy"
docs_controller_t4|ext_doc_ctl extlqt4 $EXT_DOC_PROFILE "$links" "$busy"
docs_dynamic|TAG=extlqdyn PROFILE=$EXT_DOC_PROFILE CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL FIXED="$DOC_METHODS" ONLINE_SENDER=1 CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl scripts/longqa_dynamic.sh "$dyn"
docs_8b|TAG=extlq8b MODEL=Qwen/Qwen3-8B PIPELINE=off ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
fit_8b|fit_docs results/extlq8b_bw0.jsonl $EXT_8B_PROFILE
docs_8b_links|MODEL=Qwen/Qwen3-8B PIPELINE=off ext_doc_links extlq8b "16000 8000 4000 2000" "" ""
docs_8b_pipelined|TAG=extlq8bpipe MODEL=Qwen/Qwen3-8B PARITY=odd STEPS=links scripts/longqa_full.sh "0"
docs_8b_controller|MODEL=Qwen/Qwen3-8B PIPELINE=off ext_doc_ctl extlq8bctl $EXT_8B_PROFILE "16000 8000 4000 2000" ""
gsm8k|STEPS=gsm8k GSM8K_TAG=extgsm PARITY=odd KV_FMTS=$GSM_KV POLL=120 scripts/measure.sh
gsm_controller|CALIBRATE=2 CALIB_OUT=results/extgsmcal_calib.jsonl ext_gsm_ctl extgsmcal 100 "$GSM_LINKS"
gsm_controller_t4|ext_gsm_ctl extgsmt4 100 1000
gsm_busy|FIXED="$GSM_BUSY" ext_gsm_ctl extgsmfixed 40 0 prefill-loop && CALIBRATE=2 CALIB_OUT=results/extgsmcal_calib.jsonl ext_gsm_ctl extgsmcal 40 0 prefill-loop
EOF
}
# the ext smoke (T4, ~1.5 h): every new path of the ext plans on a few items, through the same helpers and gates, the
# calibration and the plain striped path (PIPELINE=off) included, which the T4 plan itself does not run (8B: no T4)
plan_ext_smoke_t4() {
  cat <<EOF
fresh|fresh_check
prefetch|prefetch "Qwen/Qwen3-1.7B"
selftest|DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all
links|TAG=extlink scripts/link_check.sh "4000:2 1000:2 10:2"
bw|aside extbw.jsonl && OUT=extbw scripts/bw_pass.sh "2" "10 0"
docs|TAG=extlq N=12 ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
fit_docs|fit_docs results/extlq_bw0.jsonl $EXT_DOC_PROFILE
docs_links|N=12 ext_doc_links extlq 4000 4000 "0"
docs_controller|N=12 ext_doc_ctl extlqctl $EXT_DOC_PROFILE 4000 0
docs_calibrated|N=12 CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl ext_doc_ctl extlqcal $EXT_DOC_PROFILE 4000 ""
docs_dynamic|TAG=extlqdyn N=12 PROFILE=$EXT_DOC_PROFILE CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL FIXED="$DOC_CACHES" ONLINE_SENDER=1 CALIBRATE=2 CALIB_OUT=results/extlqcal_calib.jsonl scripts/longqa_dynamic.sh "2:0:none,2:1000:prefill-loop"
docs_striped|TAG=extlqstriped N=12 PIPELINE=off PARITY=odd LINK_FMTS="doc_text doc_kv" STEPS=links scripts/longqa_full.sh "4000"
gsm_drift|PARITY=odd FIRST=101 scripts/compute_pass.sh results/extgsmdrift_a.jsonl 105 ${GSM_BUSY// /,} && gate a gsm8k results/extgsmdrift_a.jsonl
gsm_controller|CALIBRATE=2 CALIB_OUT=results/extgsmcal_calib.jsonl ext_gsm_ctl extgsmcal 2 "0 10"
gsm_busy|FIXED="kv_full kv_latent_only" ext_gsm_ctl extgsmfixed 1 0 prefill-loop && ext_gsm_ctl extgsm 1 0 prefill-loop
hotpot|TAG=exthotpot SUBSET=hotpotqa_e N=4 ALL_FMTS="$DOC_METHODS" STEPS=all scripts/longqa_full.sh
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
fit_docs() {  # fit_docs [RUN PROFILE]: the long-document profile on a full run's fit half (default: the final session's)
  local run=${1:-results/lqfull_bw0.jsonl} out=${2:-$DOC_PROFILE}
  $UV run python -m kvnet.controller fit --compute "$run" --out "$out" && cp "$out" results/
}
doc_links() {  # doc_links "<Mbps ...>" [REQUIRED_MBPS ...]: the document links netem held in this session's link check
  # (>= 90% of the setting with 8 streams, the KV path's stripes); a setting it did not check is kept. If none of the
  # planned links held: the highest checked setting below them that did (logged). Exit 3 (the session stops) when a
  # required link (the live controller's loaded link) did not hold, or nothing at 2 ms did. Prints the links; every
  # decision also goes to results/doc_links.log. env LINKS_TAG=linkcheck: the link check's file names (its TAG)
  python3 - "$@" <<'PY'
import glob, json, os, re, statistics, sys
links, required, keep, log = sys.argv[1].split(), sys.argv[2:], [], open("results/doc_links.log", "a")
tag = os.environ.get("LINKS_TAG", "linkcheck")
def say(m):
    print(m, file=sys.stderr)
    print(m, file=log)
def delivered(bw):  # Gbps netem delivered at bw Mbps, RTT 2 ms, 8 streams (as kvnet.analyze.handoff.iperf_gbps); None: not checked
    f = sorted(glob.glob(f"results/{tag}_bw{bw}_rtt2_P8.json"))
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
    checked = sorted(int(m.group(1)) for f in glob.glob(f"results/{tag}_bw*_rtt2_P8.json")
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
      echo "   waiting for $1 (${n} min so far): once the T4 session has done fit_docs, on the laptop: PAIR=<this pair> scripts/aws.sh profiles (ext plans: PROFILE_TAG=ext)"
    fi
    sleep 60
    n=$((n + 1))
  done
  echo "   $1 is here"
}
fresh_check() {  # the ext plans' first step: both hosts' results/ hold nothing but this session's own start files
  # (scripts/aws.sh fresh ran), else exit 3 (the session stops): an ext session never resumes from or appends to older files
  local a b
  a=$(cd results && ls -A | grep -vE "^session(\.pid|_${plan}(\.log|\.done|_manifest\.jsonl))$")
  b=$(scripts/aws.sh ssh b "ls -A kvnet/results 2>/dev/null" < /dev/null) || { echo "   host b does not answer"; return 1; }
  if [[ -n $a || -n $b ]]; then
    echo "   results/ is not empty: from the laptop, PAIR=<pair> scripts/aws.sh fresh moves it aside (then start again)"
    [[ -z $a ]] || echo "   host a: $(tr '\n' ' ' <<<"$a")"
    [[ -z $b ]] || echo "   host b: $(tr '\n' ' ' <<<"$b")"
    return 3
  fi
  echo "   both hosts' results/ are empty: a fresh start"
}
ext_doc_links() {  # ext_doc_links TAG "<links>" REQUIRED "<busy links>": the fixed document hand-offs on the held-out
  # half: every cache (DOC_CACHES) at the links netem holds (doc_links; REQUIRED: the busy link must hold), doc_text alone
  # at 100 and 10 Mbps (a cache would take minutes per document there), every cache next to kvnet.gpu_load at the busy
  # links ("": none). Env passes on (MODEL, PIPELINE, N)
  local held
  held=$(LINKS_TAG=extlink doc_links "$2" $3) || return $?
  TAG=$1 PARITY=odd LINK_FMTS="$DOC_CACHES" LOAD_BWS="$4" STEPS="links${4:+ load}" scripts/longqa_full.sh "$held" || return $?
  TAG=$1 PARITY=odd LINK_FMTS=doc_text STEPS=links scripts/longqa_full.sh "100 10"
}
ext_doc_ctl() {  # ext_doc_ctl TAG PROFILE "<links>" "<busy links>": the document controller live on the held-out half,
  # every method (DOC_METHODS) at EXT_TOL, link, load and sender parts online: idle at bw 0 first (where a calibration
  # runs), the held links, 100 and 10 Mbps; then next to kvnet.gpu_load at the busy links ("": none). Env passes on
  # (CALIBRATE, CALIB_OUT, MODEL, PIPELINE, N)
  local held
  held=$(LINKS_TAG=extlink doc_links "$3") || return $?
  TAG=$1 PROFILE=$2 CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL ONLINE_SENDER=1 scripts/longqa_controller.sh "${N:-149}" "0 $held 100 10" none || return $?
  [[ -z $4 ]] || TAG=$1 PROFILE=$2 CHOICES="$DOC_METHODS" ACC_TOL=$EXT_TOL ONLINE_SENDER=1 scripts/longqa_controller.sh "${N:-149}" "$4" prefill-loop
}
ext_gsm_ctl() {  # ext_gsm_ctl TAG N "<links>" [LOAD]: the GSM8K controller live on N held-out items (odd, from 101), every
  # format in GSM_CHOICES at EXT_TOL, link, load and sender parts online, over the compute pass's transport (codec);
  # LOAD=prefill-loop: next to kvnet.gpu_load. FIXED="<fmts>": those formats on every item instead (the loaded
  # baselines; the compute pass is unloaded). Env passes on (CALIBRATE, CALIB_OUT). Then the health gate on its files
  local load=${4:-none} bw files=()
  TAG=$1 FIRST=101 PROFILE=$EXT_GSM_PROFILE CHOICES="$GSM_CHOICES" ACC_TOL=$EXT_TOL RECV_LOAD=online ONLINE_SENDER=1 \
    TRANSPORT=codec LOADS=$load scripts/controller_check.sh "$2" "$3" || return $?
  for bw in $3; do
    if [[ $load == none ]]; then files+=("results/controller_$1_bw$bw.jsonl"); else files+=("results/controller_$1_bw${bw}_$load.jsonl"); fi
  done
  gate a gsm8k "${files[@]}"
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
  for f in results/qwen3-*_final.json results/qwen3-*_ext.json; do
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

steps() { "plan_$1" 2>/dev/null || { echo "unknown plan: $1 (want t4, l4, l40s, smoke_t4, smoke_l4, smoke_l40s, or ext_t4, ext_l4, ext_l40s, ext_smoke_t4)" >&2; return 1; }; }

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
