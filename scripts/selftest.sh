#!/usr/bin/env bash
# Every self-check, from the repo root.
#   scripts/selftest.sh        quick: codecs and both transports (with a Qwen3-0.6B cache round trip; first run downloads
#                              it, ~1.2 GB), the controller, its simulation, --schedule plumbing. ~1 min on a laptop CPU
#   scripts/selftest.sh all    quick, then both agents end to end on MODEL: KV parity vs upstream LatentMAS, codec vs
#                              kvnet.fastkv (and pipelined) with the same answers, KV-of-text. ~4 min on a laptop CPU
#   env: MODEL=Qwen/Qwen3-0.6B  DEVICE= (empty: the agents' default, cuda if present, else cpu; mps on Apple Silicon)
# On a GPU host (final runs, step 1): scripts/aws.sh ssh a 'cd kvnet && DEVICE=cuda MODEL=Qwen/Qwen3-1.7B scripts/selftest.sh all'
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-quick}
case $MODE in quick | all) ;; *) echo "usage: scripts/selftest.sh [quick|all]"; exit 1 ;; esac
UV=$(command -v uv || echo "$HOME/.local/bin/uv")  # the hosts' non-interactive ssh has no uv on PATH
run() { echo "== $*"; "$UV" run python -m "$@"; }

run kvnet.tests.test_grading
run kvnet.tests.test_gate
run kvnet.tests.test_transport_codec
run kvnet.tests.test_controller
run kvnet.tests.test_dynsim
run kvnet.tests.test_schedule
if [[ $MODE == all ]]; then
  agent_args=(--model_name "${MODEL:-Qwen/Qwen3-0.6B}")
  if [[ -n ${DEVICE:-} ]]; then agent_args+=(--device "$DEVICE"); fi
  run kvnet.tests.test_agent_parity "${agent_args[@]}"
  run kvnet.tests.test_agent_transport "${agent_args[@]}"
  run kvnet.tests.test_kv_of_text "${agent_args[@]}"
fi
echo "selftest ($MODE): all passed"
