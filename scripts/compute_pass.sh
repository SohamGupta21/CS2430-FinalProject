#!/usr/bin/env bash
# Compute pass on one host: local receiver + sender over loopback, one format after another.
#   scripts/compute_pass.sh <out.jsonl> <n_items> fmt [fmt ...]
# A comma-joined group (chain_text,chain_kv) is one sender run: its formats share one generation.
# FIRST=<id> runs items [FIRST, n_items) instead of [0, n_items), to split a pass across machines; item 0 runs first
# as each sender's warmup (analysis drops it), as in a pass from 0.
# TRANSPORT=codec (default here, as in every midterm pass; the agent's own default is fast) or fast.
# MODEL=Qwen/Qwen3-1.7B (receiver and sender alike); DTYPE (empty: the agents' default, kvnet.agent --dtype).
# SEED=42: the sender's generation and the Judger's sampling (sent with each message); another seed = another draw.
# PORT=5600: the local receiver's port; passes running at the same time on one host need different ports.
# PARITY=all (odd: only the held-out items of that range, kvnet.agent --parity; item 0 still warms up).
# Resumable: rerun the same command after a crash. Full sender output: <out>.sender.log (the terminal shows item lines).
set -euo pipefail
OUT=$1 N=$2; shift 2
UV=~/.local/bin/uv
WARM=""
if [[ ${FIRST:-0} -gt 0 ]]; then WARM=--warmup; fi
cd ~/kvnet && mkdir -p results
MODEL=${MODEL:-Qwen/Qwen3-1.7B} DT=${DTYPE:+--dtype $DTYPE} PORT=${PORT:-5600}
RLOG=results/compute_receiver.log
if [[ $PORT != 5600 ]]; then RLOG=results/compute_receiver_$PORT.log; fi
$UV run python -m kvnet.agent --role receiver --port "$PORT" --model_name "$MODEL" $DT >> "$RLOG" 2>&1 &
RECV=$!
trap 'kill $RECV' EXIT
# start the sender once the receiver listens, i.e. has its model on the GPU: LatentMAS loads weights into host memory
# first, and two 8B copies loading at once (~32 GB) would not fit a 32 GiB g6e.xlarge
for _ in $(seq 900); do
  if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then break; fi  # a connection it accepts and drops: harmless
  kill -0 $RECV 2>/dev/null || { echo "the receiver exited while loading its model (see $RLOG)"; exit 1; }
  sleep 1
done
for f in "$@"; do
  $UV run python -m kvnet.agent --role sender --port "$PORT" --model_name "$MODEL" $DT --fmt ${f//,/ } --transport "${TRANSPORT:-codec}" --first "${FIRST:-0}" $WARM --max_samples "$N" --parity "${PARITY:-all}" --seed "${SEED:-42}" --out "$OUT" 2>&1 | tee -a "${OUT%.jsonl}.sender.log" | { grep --line-buffered "^item" || true; }
done
