#!/usr/bin/env bash
# TCP buffer ceilings for long fat links. Run on BOTH machines: the sender's send buffer and the receiver's receive
# buffer each cap one stream at about buffer / RTT.
#   scripts/tcp_tune.sh on [max_MB]   raise the autotuning ceilings to max_MB (default 256)
#   scripts/tcp_tune.sh off           restore what the first `on` saved
#   scripts/tcp_tune.sh show
# Ubuntu's defaults (tcp_rmem max 6 MB, tcp_wmem max 4 MB) hold one stream to ~0.5-1 Gbps at 50 ms RTT, the cap the
# midterm measured. Only the ceilings change: autotuning stays on (an explicit SO_SNDBUF/SO_RCVBUF in the code would turn
# it off and cap at net.core.{w,r}mem_max instead). Linux + root only; resets on reboot.
set -euo pipefail
SAVE=/var/tmp/kvnet_tcp_defaults
KEYS=(net.core.rmem_max net.core.wmem_max net.ipv4.tcp_rmem net.ipv4.tcp_wmem)
case ${1:-show} in
  on)
    MAX=$((${2:-256} << 20))
    if [[ ! -f $SAVE ]]; then  # keep the first defaults seen, so repeated `on` cannot overwrite them with tuned values
      for k in "${KEYS[@]}"; do echo "$k=$(sysctl -n "$k" | tr -s '\t ' ' ')"; done > "$SAVE"
    fi
    sudo sysctl -q -w net.core.rmem_max=$MAX net.core.wmem_max=$MAX "net.ipv4.tcp_rmem=4096 131072 $MAX" \
      "net.ipv4.tcp_wmem=4096 16384 $MAX"
    ;;
  off)
    [[ -f $SAVE ]] || { echo "nothing saved: already at defaults"; exit 0; }
    while IFS= read -r kv; do sudo sysctl -q -w "$kv"; done < "$SAVE"
    rm -f "$SAVE"
    ;;
  show) ;;
  *) echo "usage: $0 on [max_MB] | off | show"; exit 1 ;;
esac
for k in "${KEYS[@]}"; do echo "$(hostname): $k = $(sysctl -n "$k" | tr -s '\t ' ' ')"; done
