#!/usr/bin/env bash
# Two-GPU testbed for kvnet. Run from the repo root on your laptop.
#   scripts/aws.sh up      create (or start) the pair's 2 machines (TYPE, default g4dn.xlarge), allow ssh from this IP,
#                          make the pair active (.aws_hosts, which every experiment script reads)
#   scripts/aws.sh use     make an existing pair active again (PAIR=...), e.g. to pull from it
#   scripts/aws.sh sync    rsync repo to both + uv sync
#   scripts/aws.sh ssh a|b ssh into sender (a) / receiver (b)
#   scripts/aws.sh fresh   both hosts: move results/ aside (results_<UTC time>/), start an empty one: a new session
#                          then writes only new files, and no script resumes from (or appends to) an older session's
#   scripts/aws.sh pull    rsync both hosts' results/ to $DEST/{a,b}/ (default: the final session's results/final_raw,
#                          results/final_raw_<pair> for other pairs; the midterm's were DEST=results/aws)
#   scripts/aws.sh stop    stop both (keeps disks; ~$0.02/hr for 2x100 GB)
#   scripts/aws.sh down    terminate both (deletes disks)
# Pairs (other GPUs): PAIR=l4 TYPE=g6.xlarge scripts/aws.sh up, PAIR=l40s TYPE=g6e.xlarge ... (machines kvnet-<pair>-a/b;
# the T4 pair is the default, kvnet-a/b). Every command acts on the active pair unless PAIR is set; PAIR=all stop|down
# acts on every kvnet machine. Only one pair fits the 8-vCPU quota at a time: stop one before starting another.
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
NAME=kvnet${PAIR:+-$PAIR}                            # machines $NAME-a, $NAME-b
TYPE=${TYPE:-g4dn.xlarge}

ids() {  # this pair's machines (PAIR=all: every kvnet machine)
  local by="Name=tag:Name,Values=$NAME-a,$NAME-b"
  [[ $PAIR == all ]] && by="Name=tag:Project,Values=kvnet"
  aws ec2 describe-instances --filters "$by" Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[].Instances[].InstanceId' --output text
}

host() { awk -v r="$1" '$1==r{print $2}' .aws_hosts; }

push_key() {  # authorize our key on host $1 for the next 60 s
  aws ec2-instance-connect send-ssh-public-key --instance-id "$(awk -v r="$1" '$1==r{print $4}' .aws_hosts)" \
    --instance-os-user ubuntu --ssh-public-key "file://$IDKEY.pub" >/dev/null
}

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
        aws ec2 run-instances --image-id $AMI --instance-type "$TYPE" \
          --subnet-id "$SUBNET" --security-group-ids "$SG" \
          --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3}' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=kvnet},{Key=Role,Value=$role},{Key=Name,Value=$NAME-$role}]" \
          --query 'Instances[0].InstanceId' --output text && launched=$((launched + 1)) || break
      done
      [[ $launched == 2 ]] && { echo "launched in $az"; break; }
      gone=$(ids)  # a launched alone: terminate it and try the next AZ (ids() no longer lists it once it shuts down)
      if [[ -n $gone ]]; then
        aws ec2 terminate-instances --instance-ids $gone >/dev/null && aws ec2 wait instance-terminated --instance-ids $gone || true
      fi
    done
    [[ -n $(ids) ]] || { echo "no AZ had capacity for two $TYPE (or the account may not launch $TYPE); try again later"; exit 1; }
  else
    aws ec2 start-instances --instance-ids $(ids) >/dev/null
  fi
  aws ec2 wait instance-running --instance-ids $(ids)
  aws ec2 describe-instances --instance-ids $(ids) \
    --query 'Reservations[].Instances[].[Tags[?Key==`Role`]|[0].Value,PublicDnsName,PrivateIpAddress,InstanceId]' --output text | sort >".aws_hosts.${PAIR:-t4}"
  cp ".aws_hosts.${PAIR:-t4}" .aws_hosts && printf '%s' "$PAIR" >.aws_pair
  echo "active pair: ${PAIR:-t4 (default)} ($NAME-a, $NAME-b)"; cat .aws_hosts
  ;;
use)
  [[ -f .aws_hosts.${PAIR:-t4} ]] || { echo "no .aws_hosts.${PAIR:-t4}: run PAIR=$PAIR scripts/aws.sh up first"; exit 1; }
  cp ".aws_hosts.${PAIR:-t4}" .aws_hosts && printf '%s' "$PAIR" >.aws_pair && echo "active pair: ${PAIR:-t4 (default)}"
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
  for role in a b; do
    push_key "$role"
    $SSH "ubuntu@$(host "$role")" "echo $role > ~/.kvnet_role && cat > kvnet/.aws_hosts" < .aws_hosts
  done
  push_key a
  peer=$($SSH "ubuntu@$(host a)" '[ -f ~/.ssh/kvnet_peer ] || ssh-keygen -q -t ed25519 -N "" -C kvnet-peer -f ~/.ssh/kvnet_peer; cat ~/.ssh/kvnet_peer.pub')
  push_key b
  $SSH "ubuntu@$(host b)" "mkdir -p ~/.ssh && touch ~/.ssh/authorized_keys && (grep -qxF '$peer' ~/.ssh/authorized_keys || echo '$peer' >> ~/.ssh/authorized_keys)"
  push_key a
  $SSH "ubuntu@$(host a)" "ssh -i ~/.ssh/kvnet_peer -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 ubuntu@$(awk '$1=="b"{print $3}' .aws_hosts) true" \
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
stop) aws ec2 stop-instances --instance-ids $(ids) --query 'StoppingInstances[].CurrentState.Name' --output text ;;
down) aws ec2 terminate-instances --instance-ids $(ids) --query 'TerminatingInstances[].CurrentState.Name' --output text ;;
*) sed -n 2,15p "$0"; exit 1 ;;
esac
