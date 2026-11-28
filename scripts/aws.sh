#!/usr/bin/env bash
# Two-GPU testbed for kvnet. Run from the repo root on your laptop.
#   scripts/aws.sh up      create (or start) 2x g4dn.xlarge, allow ssh from this IP, write .aws_hosts
#   scripts/aws.sh sync    rsync repo to both + uv sync
#   scripts/aws.sh ssh a|b ssh into sender (a) / receiver (b)
#   scripts/aws.sh fresh   both hosts: move results/ aside (results_<UTC time>/), start an empty one: a new session
#                          then writes only new files, and no script resumes from (or appends to) an older session's
#   scripts/aws.sh pull    rsync both hosts' results/ to $DEST/{a,b}/ (DEST=results/aws; final runs: results/final_raw)
#   scripts/aws.sh stop    stop both (keeps disks; ~$0.02/hr for 2x100 GB)
#   scripts/aws.sh down    terminate both (deletes disks)
# Security group "kvnet": ssh from the IPs that ran `up` + all traffic between members.
# SSH = EC2 Instance Connect: your personal key (~/.ssh/kvnet_ed25519, made on first use) is pushed
# with your own AWS credentials for 60 s before each connection. No shared key files.
set -euo pipefail
R=us-east-1
AMI=ami-012ba162b9cd2729c       # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04)
AZS="us-east-1b us-east-1c us-east-1d us-east-1f us-east-1a"  # first with capacity wins; both hosts in one AZ
IDKEY=~/.ssh/kvnet_ed25519
[[ -f $IDKEY ]] || ssh-keygen -q -t ed25519 -N "" -C "kvnet-$USER" -f $IDKEY
SSH="ssh -i $IDKEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
aws() { command aws --region "$R" "$@"; }

ids() { aws ec2 describe-instances --filters Name=tag:Project,Values=kvnet \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text; }

host() { awk -v r="$1" '$1==r{print $2}' .aws_hosts; }

push_key() {  # authorize our key on host $1 for the next 60 s
  aws ec2-instance-connect send-ssh-public-key --instance-id "$(awk -v r="$1" '$1==r{print $4}' .aws_hosts)" \
    --instance-os-user ubuntu --ssh-public-key "file://$IDKEY.pub" >/dev/null
}

case ${1:-} in
up)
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
        aws ec2 run-instances --image-id $AMI --instance-type g4dn.xlarge \
          --subnet-id "$SUBNET" --security-group-ids "$SG" \
          --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3}' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=kvnet},{Key=Role,Value=$role},{Key=Name,Value=kvnet-$role}]" \
          --query 'Instances[0].InstanceId' --output text && launched=$((launched + 1)) || break
      done
      [[ $launched == 2 ]] && { echo "launched in $az"; break; }
      [[ -n $(ids) ]] && aws ec2 terminate-instances --instance-ids $(ids) >/dev/null && aws ec2 wait instance-terminated --instance-ids $(ids)
    done
  else
    aws ec2 start-instances --instance-ids $(ids) >/dev/null
  fi
  aws ec2 wait instance-running --instance-ids $(ids)
  aws ec2 describe-instances --instance-ids $(ids) \
    --query 'Reservations[].Instances[].[Tags[?Key==`Role`]|[0].Value,PublicDnsName,PrivateIpAddress,InstanceId]' --output text | sort >.aws_hosts
  cat .aws_hosts
  ;;
sync)
  for role in a b; do
    h=$(host "$role")
    until push_key "$role" 2>/dev/null && $SSH -o ConnectTimeout=5 "ubuntu@$h" true 2>/dev/null; do sleep 5; done
    push_key "$role"
    rsync -az --delete -e "$SSH" --exclude .venv --exclude results --exclude __pycache__ --exclude .aws_hosts --exclude guidance --exclude report \
      --exclude '*.pdf' --exclude .ruff_cache ./ "ubuntu@$h:kvnet/"
    push_key "$role"
    $SSH "ubuntu@$h" 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; cd kvnet && ~/.local/bin/uv sync -q' &
  done
  wait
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
  DEST=${DEST:-results/aws}
  for role in a b; do
    push_key "$role"
    mkdir -p "$DEST/$role"
    rsync -az -e "$SSH" "ubuntu@$(host "$role"):kvnet/results/" "$DEST/$role/"
  done
  ;;
stop) aws ec2 stop-instances --instance-ids $(ids) --query 'StoppingInstances[].CurrentState.Name' --output text ;;
down) aws ec2 terminate-instances --instance-ids $(ids) --query 'TerminatingInstances[].CurrentState.Name' --output text ;;
*) sed -n 2,10p "$0"; exit 1 ;;
esac
