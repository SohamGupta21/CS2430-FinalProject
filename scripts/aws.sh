#!/usr/bin/env bash
# Two-GPU testbed for kvnet. Run from the repo root on your laptop.
#   scripts/aws.sh up      create (or start) the pair's 2 machines (TYPE, default g4dn.xlarge; SPOT=1: spot machines,
#                          below), allow ssh from this IP, make the pair active (.aws_hosts, which the experiment scripts
#                          read when run from the laptop)
#   scripts/aws.sh use     make an existing pair active again (PAIR=...)
#   scripts/aws.sh sync    rsync repo to both + uv sync
#   scripts/aws.sh ssh a|b ssh into sender (a) / receiver (b)
#   scripts/aws.sh fresh   both hosts: move results/ aside (results_<UTC time>/), start an empty one: a new session
#                          then writes only new files, and no script resumes from (or appends to) an older session's
#   scripts/aws.sh pull    rsync both hosts' results/ to $DEST/{a,b}/ (default: the final session's results/final_raw,
#                          results/final_raw_<pair> for other pairs; the midterm's were DEST=results/aws)
#   scripts/aws.sh profiles  the T4 pair's fitted controller profiles (its host a's results/) into profiles/ here and
#                          onto this pair's host a: the L4 and L40S sessions' last step (the controller with the T4
#                          profile) waits for them
#   scripts/aws.sh check   read-only: your login, the GPU quotas, and dry runs (nothing launches) of launching TYPE on
#                          demand and as spot and of cancelling a spot request
#   scripts/aws.sh stop    stop both (keeps disks; ~$0.02/hr for 2x100 GB)
#   scripts/aws.sh down    terminate both (deletes disks; a spot pair's requests are cancelled first)
# Pairs (other GPUs): PAIR=l4 TYPE=g6.xlarge scripts/aws.sh up, PAIR=l40s TYPE=g6e.xlarge ... (machines kvnet-<pair>-a/b;
# the T4 pair, PAIR=t4 or unset, is kvnet-a/b). Every command acts on PAIR if it is set (each pair keeps its own
# .aws_hosts.<pair>), else on the active pair: with two pairs up, set PAIR on every command. PAIR=all stop|down acts on
# every kvnet machine. Quotas are per account in vCPUs, any mix of g4dn/g6/g6e: 8 on demand (one xlarge pair at a time:
# scripts/run_pairs.sh runs the pairs in order) and, separately, 8 spot (a SPOT=1 pair could run alongside, but the
# teammate IAM policy does not allow spot launches; docs/experiments.md, sections 1 and 4).
# SPOT=1: persistent spot requests that stop (not terminate) the machines when AWS reclaims them, so their disks and
# results stay; AWS starts them again when it has capacity and the session on host a resumes (scripts/session.sh).
# Security group "kvnet": ssh from the IPs that ran `up` + all traffic between members.
# SSH = EC2 Instance Connect: your personal key (~/.ssh/kvnet_ed25519, made on first use) is pushed
# with your own AWS credentials for 60 s before each connection. No shared key files.
# On host a (after sync): `scripts/aws.sh ssh a CMD` runs CMD there and `ssh b CMD` reaches b over the private network
# with a key sync made on a and authorized on b, so every experiment script also runs on a (scripts/session.sh), with
# no laptop and no AWS credentials on the machines.
set -euo pipefail
if [[ -f ~/.kvnet_role ]]; then  # running on a GPU host (sync writes the marker: a or b)
  [[ $(cat ~/.kvnet_role) == a ]] || { echo "this is host $(cat ~/.kvnet_role): scripts run on host a (or the laptop)"; exit 1; }
  case ${1:-}:${2:-} in
    ssh:a) shift 2; cd ~ && exec bash -c "$*" ;;
    ssh:b) shift 2; exec ssh -i ~/.ssh/kvnet_peer -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 \
      "ubuntu@$(awk '$1=="b"{print $3}' ~/kvnet/.aws_hosts)" "$@" ;;
    *) echo "on a GPU host only 'ssh a|b' works; run '${1:-}' from the laptop"; exit 1 ;;
  esac
fi
R=us-east-1
AMI=ami-012ba162b9cd2729c       # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04)
AZS="us-east-1b us-east-1c us-east-1d us-east-1f us-east-1a"  # first with capacity wins; both hosts in one AZ
IDKEY=~/.ssh/kvnet_ed25519
[[ -f $IDKEY ]] || ssh-keygen -q -t ed25519 -N "" -C "kvnet-$USER" -f $IDKEY
SSH="ssh -i $IDKEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
aws() { command aws --region "$R" "$@"; }
PAIR=${PAIR-$(cat .aws_pair 2>/dev/null || true)}  # unset: the active pair (the default T4 pair if none)
if [[ $PAIR == t4 ]]; then PAIR=""; fi               # t4 names the default pair
NAME=kvnet${PAIR:+-$PAIR}                            # machines $NAME-a, $NAME-b
HOSTS=.aws_hosts.${PAIR:-t4}                         # this pair's role, public name, private IP, id per line (up writes it)
TYPE=${TYPE:-g4dn.xlarge}

ids() {  # this pair's machines (PAIR=all: every kvnet machine)
  local by="Name=tag:Name,Values=$NAME-a,$NAME-b"
  [[ $PAIR == all ]] && by="Name=tag:Project,Values=kvnet"
  aws ec2 describe-instances --filters "$by" Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[].Instances[].InstanceId' --output text
}

host() { awk -v r="$1" '$1==r{print $2}' "${2:-$HOSTS}"; }  # host ROLE [HOSTS_FILE]: its public name

push_key() {  # push_key ROLE [HOSTS_FILE]: authorize our key on that host for the next 60 s
  aws ec2-instance-connect send-ssh-public-key --instance-id "$(awk -v r="$1" '$1==r{print $4}' "${2:-$HOSTS}")" \
    --instance-os-user ubuntu --ssh-public-key "file://$IDKEY.pub" >/dev/null
}

launch() {  # launch ROLE SUBNET [SG] [--dry-run]: one machine of this pair, on demand or (SPOT=1) as a persistent spot
  # request whose machine stops when AWS reclaims it (tagged too: the IAM policy keys on the Project tag)
  local tags="Tags=[{Key=Project,Value=kvnet},{Key=Role,Value=$1},{Key=Name,Value=$NAME-$1}]"
  local spec=("ResourceType=instance,$tags") market=()
  if [[ ${SPOT:-0} == 1 ]]; then
    spec+=("ResourceType=spot-instances-request,$tags")
    market=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=persistent,InstanceInterruptionBehavior=stop}')
  fi
  aws ec2 run-instances ${4:-} --image-id $AMI --instance-type "$TYPE" --subnet-id "$2" ${3:+--security-group-ids $3} \
    --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3}' ${market[@]+"${market[@]}"} \
    --tag-specifications "${spec[@]}" --query 'Instances[0].InstanceId' --output text
}

cancel_spot() {  # cancel_spot ID...: cancel these machines' persistent spot requests, if any (terminating a machine whose
  # request is still open makes AWS launch it again)
  local reqs
  reqs=$(aws ec2 describe-instances --instance-ids "$@" --query 'Reservations[].Instances[].SpotInstanceRequestId' \
    --output text | tr -s '\t ' '\n' | grep '^sir-' || true)
  if [[ -z $reqs ]]; then return 0; fi
  aws ec2 cancel-spot-instance-requests --spot-instance-request-ids $reqs \
    --query 'CancelledSpotInstanceRequests[].[SpotInstanceRequestId,State]' --output text
}

case ${1:-} in
sync | ssh | fresh | pull) [[ -f $HOSTS ]] || { echo "no $HOSTS: run PAIR=${PAIR:-t4} scripts/aws.sh up first"; exit 1; } ;;
esac
case ${1:-} in
up)
  [[ $PAIR == all ]] && { echo "up needs one pair, not PAIR=all"; exit 1; }
  SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=kvnet --query 'SecurityGroups[0].GroupId' --output text)
  if [[ $SG == None ]]; then
    SG=$(aws ec2 create-security-group --group-name kvnet --description "kvnet: ssh from owner IP, all traffic within group" --query GroupId --output text)
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol -1 --source-group "$SG" >/dev/null
  fi
  IP=$(curl -s https://checkip.amazonaws.com)
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$IP/32" >/dev/null 2>&1 || true
  if [[ -z $(ids) ]]; then
    for az in $AZS; do
      SUBNET=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true Name=availability-zone,Values="$az" --query 'Subnets[0].SubnetId' --output text)
      launched=0
      for role in a b; do
        launch "$role" "$SUBNET" "$SG" && launched=$((launched + 1)) || break
      done
      [[ $launched == 2 ]] && { echo "launched in $az"; break; }
      gone=$(ids)  # a launched alone: terminate it and try the next AZ (ids() no longer lists it once it shuts down)
      if [[ -n $gone ]]; then
        cancel_spot $gone || echo "could not cancel the spot request of $gone: cancel it in the EC2 console (Spot Requests), or AWS relaunches it"
        aws ec2 terminate-instances --instance-ids $gone >/dev/null && aws ec2 wait instance-terminated --instance-ids $gone || true
      fi
    done
    [[ -n $(ids) ]] || { echo "no AZ had capacity for two $TYPE$([[ ${SPOT:-0} == 1 ]] && echo " (spot)") (or the account may not launch them); try again later"; exit 1; }
  else
    aws ec2 start-instances --instance-ids $(ids) >/dev/null \
      || echo "could not start them now (a spot pair AWS stopped starts again when AWS has capacity): waiting up to 10 min"
  fi
  aws ec2 wait instance-running --instance-ids $(ids) \
    || { echo "not running yet; run up again later (a reclaimed spot pair comes back when AWS has capacity)"; exit 1; }
  aws ec2 describe-instances --instance-ids $(ids) \
    --query 'Reservations[].Instances[].[Tags[?Key==`Role`]|[0].Value,PublicDnsName,PrivateIpAddress,InstanceId]' --output text | sort >"$HOSTS"
  cp "$HOSTS" .aws_hosts && printf '%s' "$PAIR" >.aws_pair
  echo "active pair: ${PAIR:-t4} ($NAME-a, $NAME-b)"; cat .aws_hosts
  ;;
use)
  [[ -f $HOSTS ]] || { echo "no $HOSTS: run PAIR=${PAIR:-t4} scripts/aws.sh up first"; exit 1; }
  cp "$HOSTS" .aws_hosts && printf '%s' "$PAIR" >.aws_pair && echo "active pair: ${PAIR:-t4}"
  ;;
sync)
  for role in a b; do
    h=$(host "$role")
    until push_key "$role" 2>/dev/null && $SSH -o ConnectTimeout=5 "ubuntu@$h" true 2>/dev/null; do sleep 5; done
    push_key "$role"
    # --delete spares what the hosts make themselves: results/, older sessions' results_<time>/ (fresh), the profiles
    # session.sh fits there (protected: a laptop copy of the same name still replaces it)
    rsync -az --delete -e "$SSH" --exclude .venv --exclude results --exclude __pycache__ --exclude '.aws_*' --exclude guidance --exclude report \
      --exclude '*.pdf' --exclude .ruff_cache --filter 'P /results_*/' --filter 'P /profiles/*_final.json' ./ "ubuntu@$h:kvnet/"
    push_key "$role"
    $SSH "ubuntu@$h" 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; cd kvnet && ~/.local/bin/uv sync -q' &
    pids="${pids:-} $!"
  done
  for pid in $pids; do wait "$pid" || { echo "uv sync failed on a host (see above)"; exit 1; }; done
  # host a drives b on its own (scripts/session.sh): the hosts file, a role marker on each, a key made on a, allowed on b
  for role in a b; do  # the role marker and hosts file; no package updates mid-run and the run's TCP settings (host_setup.sh)
    push_key "$role"
    $SSH "ubuntu@$(host "$role")" "echo $role > ~/.kvnet_role && cat > kvnet/.aws_hosts && kvnet/scripts/host_setup.sh" < "$HOSTS"
  done
  push_key a
  peer=$($SSH "ubuntu@$(host a)" '[ -f ~/.ssh/kvnet_peer ] || ssh-keygen -q -t ed25519 -N "" -C kvnet-peer -f ~/.ssh/kvnet_peer; cat ~/.ssh/kvnet_peer.pub')
  push_key b
  $SSH "ubuntu@$(host b)" "mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && (grep -qxF '$peer' ~/.ssh/authorized_keys || echo '$peer' >> ~/.ssh/authorized_keys)"
  push_key a
  $SSH "ubuntu@$(host a)" "ssh -i ~/.ssh/kvnet_peer -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 ubuntu@$(awk '$1=="b"{print $3}' "$HOSTS") true" \
    && echo "host a reaches b: scripts/session.sh can run there" || echo "warning: host a cannot reach b over ssh (session.sh would fail)"
  ;;
ssh) push_key "$2" && exec $SSH "ubuntu@$(host "$2")" "${@:3}" ;;
fresh)
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  for role in a b; do
    push_key "$role"
    $SSH "ubuntu@$(host "$role")" "cd kvnet && if [ -d results ] && [ -n \"\$(ls -A results)\" ]; then mv results results_$stamp && echo \"$role: results/ -> results_$stamp/ (\$(ls results_$stamp | wc -l) files)\"; else echo \"$role: results/ already empty\"; fi; mkdir -p results"
  done
  ;;
pull)
  DEST=${DEST:-results/final_raw${PAIR:+_$PAIR}}
  echo "pulling pair ${PAIR:-t4} into $DEST/{a,b}/"
  for role in a b; do
    push_key "$role"
    mkdir -p "$DEST/$role"
    rsync -az -e "$SSH" "ubuntu@$(host "$role"):kvnet/results/" "$DEST/$role/"
  done
  ;;
profiles)
  [[ -n $PAIR && $PAIR != all ]] || { echo "profiles brings the T4 pair's fitted profiles to another pair: PAIR=l4|l40s scripts/aws.sh profiles"; exit 1; }
  [[ -f $HOSTS ]] || { echo "no $HOSTS: run PAIR=$PAIR scripts/aws.sh up first"; exit 1; }
  T4H=.aws_hosts.t4 WANT=qwen3-1.7b_t4_longqa_final.json  # the profile the other pairs' controller step runs with
  if [[ -f $T4H ]] && push_key a "$T4H" 2>/dev/null \
    && rsync -az -e "$SSH -o ConnectTimeout=15" "ubuntu@$(host a "$T4H"):kvnet/results/qwen3-*_final.json" profiles/; then
    echo "fetched the T4 pair's fitted profiles into profiles/"
  elif ls results/final_raw/a/qwen3-*_t4_*final.json >/dev/null 2>&1; then
    cp results/final_raw/a/qwen3-*_t4_*final.json profiles/
    echo "the T4 pair's host a did not answer (stopped?): took its profiles from the pulled results/final_raw/a/"
  else
    echo "could not fetch from the T4 pair's host a (stopped, or nothing fit yet): using profiles/ as it is"
  fi
  [[ -f profiles/$WANT ]] || { echo "no profiles/$WANT yet: the T4 session writes it at fit_docs (PAIR=t4 scripts/aws.sh ssh a 'cd kvnet && scripts/session.sh status')"; exit 1; }
  push_key a
  rsync -az -e "$SSH" profiles/qwen3-*_t4_*final.json "ubuntu@$(host a):kvnet/profiles/"
  echo "on $NAME-a now: $(cd profiles && ls qwen3-*_t4_*final.json | tr '\n' ' ')"
  ;;
check)
  echo "login: $(aws sts get-caller-identity --query Arn --output text)"
  for q in "L-DB2E81BA Running On-Demand G and VT instances" "L-3819A6DF All G and VT Spot Instance Requests"; do
    code=${q%% *}  # by code: one call (the full list comes in ~90 pages, and --query runs on each page)
    v=$(aws service-quotas get-service-quota --service-code ec2 --quota-code "$code" --query Quota.Value --output text 2>/dev/null \
      || aws service-quotas list-service-quotas --service-code ec2 --query "Quotas[?QuotaCode=='$code'].Value" --output text | grep -m1 '[0-9]')
    printf '%-38s %s vCPUs\n' "${q#* }:" "${v:-?}"
  done
  SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=kvnet --query 'SecurityGroups[0].GroupId' --output text)
  SUBNET=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true Name=availability-zone,Values=us-east-1b \
    --query 'Subnets[0].SubnetId' --output text)
  [[ $SG == sg-* ]] || { echo "(no kvnet security group yet: up makes it; the dry runs use the default group)"; SG=""; }
  verdict() {  # one line from a dry run's error output
    if grep -q DryRunOperation <<<"$1"; then echo "allowed"
    elif grep -q UnauthorizedOperation <<<"$1"; then echo "DENIED by the IAM policy"
    elif grep -q InvalidSpotInstanceRequestID <<<"$1"; then echo "probably allowed (AWS looked up the made-up request id)"
    else echo "unclear: $(head -c 300 <<<"$1" | tr '\n' ' ')"; fi
  }
  echo "launch $TYPE as $NAME-a, on demand: $(verdict "$(SPOT=0 launch a "$SUBNET" "$SG" --dry-run 2>&1)")"
  echo "launch $TYPE as $NAME-a, spot:      $(verdict "$(SPOT=1 launch a "$SUBNET" "$SG" --dry-run 2>&1)")"
  echo "cancel a spot request (down):    $(verdict "$(aws ec2 cancel-spot-instance-requests --dry-run \
    --spot-instance-request-ids sir-00000000 2>&1)")"
  echo "(dry runs check the IAM policy only, not the quota or whether AWS has machines free)"
  ;;
stop)  # and wait until they are stopped: the next pair's up needs their quota back
  aws ec2 stop-instances --instance-ids $(ids) --query 'StoppingInstances[].CurrentState.Name' --output text
  aws ec2 wait instance-stopped --instance-ids $(ids)
  ;;
down)
  gone=$(ids)
  [[ -n $gone ]] || { echo "no machines to terminate"; exit 0; }
  cancel_spot $gone || { echo "could not cancel the spot requests, so terminating would make AWS launch the machines again:"
    echo "cancel them in the EC2 console (Spot Requests) or ask for ec2:CancelSpotInstanceRequests, then down again"; exit 1; }
  aws ec2 terminate-instances --instance-ids $gone --query 'TerminatingInstances[].CurrentState.Name' --output text
  ;;
*) sed -n 2,26p "$0"; exit 1 ;;
esac
