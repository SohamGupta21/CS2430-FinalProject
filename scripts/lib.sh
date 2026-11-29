# Sourced by the experiment scripts (source "$(dirname "$0")/lib.sh"), from the laptop or on host a: the active pair's
# hosts (.aws_hosts, written by `scripts/aws.sh up` and copied to the hosts by sync) and netem on both of them.
B=$(awk '$1=="b"{print $3}' .aws_hosts)  # host b's private IP: what host a's processes connect to
A="scripts/aws.sh ssh a" BB="scripts/aws.sh ssh b"    # $A CMD / $BB CMD: run CMD on host a / b

shape() {  # shape BW_MBPS RTT_MS: netem on both hosts (each delays its egress by RTT/2; BW 0 = delay only)
  $A "kvnet/scripts/netem.sh $1 $2" >/dev/null && $BB "kvnet/scripts/netem.sh $1 $2" >/dev/null
}

unshape() {  # both hosts back to the unshaped NIC (exit traps call it, so it never fails)
  $A "kvnet/scripts/netem.sh off" >/dev/null 2>&1
  $BB "kvnet/scripts/netem.sh off" >/dev/null 2>&1
  return 0
}
