#!/usr/bin/env bash
# Run ON a GPU host (bench_pass.sh calls it over ssh): wait, up to 15 min, for boot-time apt runs to finish, then
# install iperf3 if missing. Those runs (apt.systemd.daily, unattended-upgrade) hold the dpkg lock and use the same
# 4 vCPUs the codec timings depend on, so benchmarks start only once they are done.
set -uo pipefail
BUSY='[b]in/unattended-upgrade( |$)|[a]pt\.systemd\.daily|[/]usr/bin/dpkg|[a]pt-get '  # not unattended-upgrade-shutdown
for _ in $(seq 90); do
  pgrep -f "$BUSY" >/dev/null || break
  sleep 10
done
if pgrep -f "$BUSY" >/dev/null; then
  echo "$(hostname): apt still busy after 15 min; timings may be noisy"
fi
command -v iperf3 >/dev/null || sudo env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 \
  install -y -qq iperf3 >/dev/null </dev/null || echo "$(hostname): iperf3 install failed (step 3 will skip it)"
echo "$(hostname): ready"
