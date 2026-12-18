# Sourced by the experiment scripts (source "$(dirname "$0")/lib.sh"), from the laptop or on host a: the active pair's
# hosts (.aws_hosts, written by `scripts/aws.sh up` and copied to the hosts by sync) and netem on both of them.
B=$(awk '$1=="b"{print $3}' .aws_hosts 2>/dev/null)  # host b's private IP: what host a's processes connect to
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"    # $A CMD / $BB CMD: run CMD on host a / b

shape() {  # shape BW_MBPS RTT_MS: netem on both hosts (each delays its egress by RTT/2; BW 0 = delay only)
  $A "kvnet/scripts/netem.sh $1 $2" >/dev/null && $BB "kvnet/scripts/netem.sh $1 $2" >/dev/null
}

gate() {  # gate HOST KIND FILE...: kvnet.gate on that host's results (paths under kvnet/); exit 3 = a major problem:
  # the caller exits 3 too and scripts/session.sh stops the session without retrying
  local h=$1
  shift
  scripts/aws.sh ssh "$h" "cd kvnet && ~/.local/bin/uv run python -m kvnet.gate $*" < /dev/null
}

unshape() {  # both hosts back to the unshaped NIC (exit traps call it, so it never fails)
  $A "kvnet/scripts/netem.sh off" >/dev/null 2>&1
  $BB "kvnet/scripts/netem.sh off" >/dev/null 2>&1
  return 0
}

stop_receiver_load() {
  $BB "pkill -f '[k]vnet.gpu_load'; true"
}

cleanup_receiver() {
  unshape
  stop_receiver_load
  $BB "pkill -f '[k]vnet.agent'; true"
}

start_receiver() {  # start_receiver AGENT_COMMAND PORT LOG_PREFIX
  local agent=$1 port=$2 prefix=$3
  # Stop old processes in separate remote commands so pkill cannot match the launcher.
  $BB "pkill -f '[k]vnet.agent'; true"
  stop_receiver_load
  trap cleanup_receiver EXIT
  $BB "cd kvnet && (setsid nohup $agent --role receiver --bind 0.0.0.0 --port $port >> results/${prefix}_receiver.log 2>&1 < /dev/null &) && sleep 25"
}

start_receiver_load() {  # start_receiver_load LOG_PREFIX [MODEL]
  local prefix=$1 model=${2:-} before count attempt
  local rows="wc -l 2>/dev/null < kvnet/results/${prefix}_stress.jsonl || echo 0"
  before=$($BB "$rows")
  $BB "cd kvnet && (setsid nohup ~/.local/bin/uv run python -m kvnet.gpu_load${model:+ --model_name $model} --out results/${prefix}_stress.jsonl >> results/${prefix}_stress.log 2>&1 < /dev/null &)"
  for ((attempt=0; attempt<30; attempt++)); do
    count=$($BB "$rows")
    if ((count > before)); then return 0; fi
    sleep 10
  done
  echo "stressor never reported; see kvnet/results/${prefix}_stress.log on b" >&2
  return 1
}

check_receiver_load() {  # check_receiver_load OUTPUT_JSONL: invalidate the pass only on confirmed process death
  local out=$1 status=0 stamp
  $BB "pgrep -f '[k]vnet.gpu_load' >/dev/null" || status=$?
  case $status in
    0) return 0 ;;
    1)
      stamp=$(date -u +%Y%m%dT%H%M%SZ)
      $A "if [ -e kvnet/results/$out ]; then mv kvnet/results/$out kvnet/results/$out.partial-$stamp; fi"
      echo "stressor died; any rows in results/$out were moved to $out.partial-$stamp on a" >&2
      return 1 ;;
    *)
      echo "could not check the stressor on b (status $status); keeping results/$out on a" >&2
      return "$status" ;;
  esac
}
