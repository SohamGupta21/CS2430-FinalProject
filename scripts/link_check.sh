#!/usr/bin/env bash
# Run from laptop after `scripts/aws.sh up && scripts/aws.sh sync`: what the shaped link actually delivers, before
# runs that depend on it (~1 min per setting). Per "bw:rtt" setting, netem on both hosts, then iperf3 a -> b with 1 and
# $STREAMS streams; prints achieved vs set.
#   scripts/link_check.sh ["<bw:rtt ...>"]    default "3000:2 5000:2 6000:2 0:50 1000:50"  (bw in Mbps, 0 = unshaped)
#   env: TUNE=0 (1: scripts/tcp_tune.sh on both hosts first, restored at the end)  STREAMS=8  SECS=10  TAG=linkcheck
# Questions it answers:
#   - does netem hold multi-Gbps rates on g4dn.xlarge? Rate shaping turns TSO/GSO off, so 4 vCPUs shape every
#     MTU packet; the long-document run needs 3-6 Gbps (its break-even), the midterm never shaped above 2.5 Gbps.
#   - at 50 ms RTT, is one stream still capped at ~0.5 Gbps, and does TUNE=1 lift it?
# -> results/${TAG}[_tuned]_bw<bw>_rtt<rtt>_P<n>.json on a (iperf3 -J); scripts/aws.sh pull to keep them
set -euo pipefail
SETTINGS=${1:-"3000:2 5000:2 6000:2 0:50 1000:50"} STREAMS=${STREAMS:-8} SECS=${SECS:-10} TAG=${TAG:-linkcheck}
[[ ${TUNE:-0} == 1 ]] && TAG=${TAG}_tuned
B=$(awk '$1=="b"{print $3}' .aws_hosts)
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"
for h in a b; do scripts/aws.sh ssh $h "command -v iperf3 >/dev/null" || scripts/aws.sh ssh $h "kvnet/scripts/wait_apt.sh"; done
$BB "pkill -x iperf3; true"
$BB "(setsid nohup iperf3 -s >/dev/null 2>&1 < /dev/null &); sleep 2"
cleanup() {
  $A "kvnet/scripts/netem.sh off" >/dev/null
  $BB "kvnet/scripts/netem.sh off" >/dev/null
  $BB "pkill -x iperf3; true"
  if [[ ${TUNE:-0} == 1 ]]; then $A "kvnet/scripts/tcp_tune.sh off" >/dev/null; $BB "kvnet/scripts/tcp_tune.sh off" >/dev/null; fi
}
trap cleanup EXIT
if [[ ${TUNE:-0} == 1 ]]; then $A "kvnet/scripts/tcp_tune.sh on"; $BB "kvnet/scripts/tcp_tune.sh on"; fi
printf "%-10s %-7s %-8s %-10s %s\n" "set" "rtt" "streams" "achieved" "of set"
for s in $SETTINGS; do
  bw=${s%%:*} rtt=${s##*:}
  $A "kvnet/scripts/netem.sh $bw $rtt" >/dev/null
  $BB "kvnet/scripts/netem.sh $bw $rtt" >/dev/null
  for p in 1 $STREAMS; do
    f=${TAG}_bw${bw}_rtt${rtt}_P$p
    # -J to a temp file, so a failed run leaves no empty JSON; then pull the receiver-side rate out of it
    got=$($A "cd kvnet/results && iperf3 -c $B -P $p -t $SECS -J > $f.tmp && mv $f.tmp $f.json && python3 -c \"import json; print(json.load(open('$f.json'))['end']['sum_received']['bits_per_second'] / 1e9)\"") \
      || { echo "$bw:$rtt -P $p: iperf3 failed"; continue; }
    share=$( [[ $bw == 0 ]] && echo "-" || awk -v g="$got" -v b="$bw" 'BEGIN{printf "%.0f%%", 100 * g * 1000 / b}')
    printf "%-10s %-7s %-8s %-10s %s\n" "$([[ $bw == 0 ]] && echo unshaped || echo "$bw Mbps")" "$rtt ms" "$p" \
      "$(awk -v g="$got" 'BEGIN{printf "%.2f Gbps", g}')" "$share"
  done
done
