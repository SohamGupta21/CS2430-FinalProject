#!/usr/bin/env bash
# Host: setup for a long unattended run (scripts/aws.sh sync runs it on both machines; idempotent, survives a restart).
# 1. No package updates during the run: apt's daily timers and unattended-upgrades stopped and disabled (they would
#    take CPU from timed steps), and the NVIDIA/CUDA packages held (an NVIDIA userspace upgrade mid-run breaks CUDA
#    until a reboot, so every later step would fail).
# 2. TCP for long fat links, for every run and every format alike (scripts/tcp_tune.sh on: 256 MB autotuning ceilings;
#    Ubuntu's default ~4-6 MB caps one stream near 0.5 Gbps at 50 ms) and no slow-start restart after idle (an agent's
#    message follows seconds of compute, after which Linux would shrink the congestion window again; the bandwidth
#    pass, whose link model predicts transfers, sends back to back). Written to /etc/sysctl.d, so a restart keeps it.
set -euo pipefail
cd "$(dirname "$0")"
sudo systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service >/dev/null 2>&1 || true
./wait_apt.sh >/dev/null  # a run the timers already started (a first boot, or overdue on a long-stopped pair) holds dpkg
held=$(dpkg-query -W -f='${Package}\n' 2>/dev/null | grep -E '^(nvidia-|libnvidia-|cuda-|libcudnn|libnccl)' || true)
if [[ -n $held ]]; then
  for _ in 1 2 3 4 5 6 7 8 9 10; do sudo apt-mark hold $held >/dev/null 2>&1 && break; sleep 30; done  # the lock, again
  sudo apt-mark hold $held >/dev/null  # still locked after 5 min: fail loudly (sync stops; rerun it)
fi
./tcp_tune.sh persist >/dev/null
echo "$(hostname): apt timers off, $(wc -w <<<"$held") NVIDIA/CUDA packages held, TCP tuned ($(sysctl -n net.ipv4.tcp_slow_start_after_idle) = slow start after idle)"
