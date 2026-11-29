#!/usr/bin/env bash
# TCP settings for long fat links. Run on BOTH machines: the sender's send buffer and the receiver's receive buffer
# each cap one stream at about buffer / RTT.
#   scripts/tcp_tune.sh persist [max_MB]   the run's settings, kept across restarts (/etc/sysctl.d; host_setup.sh)
#   scripts/tcp_tune.sh on [max_MB]        the same until the next restart: autotuning ceilings max_MB (default 256),
#                                          no slow-start restart after idle
#   scripts/tcp_tune.sh default            Ubuntu's defaults for now (link_check.sh UNTUNED=1 measures them)
#   scripts/tcp_tune.sh show
# Ubuntu's defaults (tcp_rmem max 6 MB, tcp_wmem max 4 MB) hold one stream to ~0.5-1 Gbps at 50 ms RTT, the cap the
# midterm measured. Only the ceilings change: autotuning stays on (an explicit SO_SNDBUF/SO_RCVBUF in the code would turn
# it off and cap at net.core.{w,r}mem_max instead). Linux + root only.
set -euo pipefail
KEYS=(net.core.rmem_max net.core.wmem_max net.ipv4.tcp_rmem net.ipv4.tcp_wmem net.ipv4.tcp_slow_start_after_idle)
tuned() {  # tuned MAX_BYTES: sysctl key=value lines
  printf '%s\n' "net.core.rmem_max=$1" "net.core.wmem_max=$1" "net.ipv4.tcp_rmem=4096 131072 $1" \
    "net.ipv4.tcp_wmem=4096 16384 $1" "net.ipv4.tcp_slow_start_after_idle=0"
}
apply() { while IFS= read -r kv; do sudo sysctl -q -w "$kv"; done; }
case ${1:-show} in
  persist)
    tuned $((${2:-256} << 20)) | sudo tee /etc/sysctl.d/90-kvnet.conf >/dev/null
    sudo sysctl -q -p /etc/sysctl.d/90-kvnet.conf
    ;;
  on) tuned $((${2:-256} << 20)) | apply ;;
  default)
    printf '%s\n' "net.core.rmem_max=212992" "net.core.wmem_max=212992" "net.ipv4.tcp_rmem=4096 131072 6291456" \
      "net.ipv4.tcp_wmem=4096 16384 4194304" "net.ipv4.tcp_slow_start_after_idle=1" | apply
    ;;
  show) ;;
  *) echo "usage: $0 persist [max_MB] | on [max_MB] | default | show"; exit 1 ;;
esac
for k in "${KEYS[@]}"; do echo "$(hostname): $k = $(sysctl -n "$k" | tr -s '\t ' ' ')"; done
