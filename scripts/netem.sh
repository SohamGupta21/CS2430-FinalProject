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
# rate cap: TSO/GSO hand netem 64 KB super-packets -> rate overshoots, so shape real MTU packets. GRO stays on: it
# merges received packets, which egress netem never sees, and turning it off only costs the receiver CPU per packet.
# delay only (bw 0): keep offloads on so "unshaped" = full NIC speed.
RATE=()
if [[ $BW != 0 ]]; then
  RATE=(rate "${BW}mbit")
  sudo ethtool -K "$IF" tso off gso off gro on 2>/dev/null || true
else
  sudo ethtool -K "$IF" tso on gso on gro on 2>/dev/null || true
fi
# From no qdisc: `replace` over a netem one keeps the options this call leaves out, so bw 0 right after a rate cap kept
# that cap (ext smoke: "unshaped" after 10 Mbps ran at 9.9 Mbps; the final run's busy unshaped document runs at the cap
# of the shaped run before them). Clearing first makes every call set exactly the link it names, as after `off`.
sudo tc qdisc del dev "$IF" root 2>/dev/null || true
sudo tc qdisc replace dev "$IF" root netem "${RATE[@]}" delay "$(awk "BEGIN{print $RTT/2}")ms" limit 100000
tc qdisc show dev "$IF"
