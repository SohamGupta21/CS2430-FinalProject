#!/usr/bin/env bash
# Shape this machine's egress. Run on BOTH machines (each adds rtt/2 one-way; rate caps each direction).
#   scripts/netem.sh <bw_mbit> <rtt_ms>     e.g. scripts/netem.sh 100 20   (bw 0 = delay only, no rate cap)
#   scripts/netem.sh off
# Shapes the whole NIC, so ssh slows too. Linux + root only (AWS VM, not a container).
set -euo pipefail
IF=${IF:-$(ip route show default | awk '{print $5; exit}')}
if [[ ${1:-} == off ]]; then
  sudo tc qdisc del dev "$IF" root 2>/dev/null || true
  sudo ethtool -K "$IF" tso on gso on gro on 2>/dev/null || true  # restore offloads (full NIC speed)
  exit
fi
BW=$1 RTT=$2
# TSO/GSO hand netem 64 KB super-packets -> rate overshoots; shape real MTU packets instead
sudo ethtool -K "$IF" tso off gso off gro off 2>/dev/null || true
RATE=(); [[ $BW != 0 ]] && RATE=(rate "${BW}mbit")
sudo tc qdisc replace dev "$IF" root netem "${RATE[@]}" delay "$(awk "BEGIN{print $RTT/2}")ms" limit 100000
tc qdisc show dev "$IF"
