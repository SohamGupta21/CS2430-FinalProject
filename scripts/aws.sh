#!/usr/bin/env bash
# Two-GPU testbed for kvnet. Run from the repo root on your laptop.
#   scripts/aws.sh up      create (or start) 2x g4dn.xlarge, allow ssh from this IP, write .aws_hosts
#   scripts/aws.sh sync    rsync repo to both + uv sync
#   scripts/aws.sh ssh a|b ssh into sender (a) / receiver (b)
#   scripts/aws.sh stop    stop both (keeps disks; ~$0.02/hr for 2x100 GB)
#   scripts/aws.sh down    terminate both (deletes disks)
# Security group "kvnet": ssh from your current IP only + all traffic between members.
set -euo pipefail
R=us-east-1
AMI=ami-012ba162b9cd2729c       # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04)
AZS="us-east-1b us-east-1c us-east-1d us-east-1f us-east-1a"  # first with capacity wins; both hosts in one AZ
KEY=kvnet
PEM=~/.ssh/kvnet.pem
SSH="ssh -i $PEM -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
aws() { command aws --region "$R" "$@"; }

ids() { aws ec2 describe-instances --filters Name=tag:Project,Values=kvnet \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text; }

host() { awk -v r="$1" '$1==r{print $2}' .aws_hosts; }

case ${1:-} in
up)
  SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=kvnet --query 'SecurityGroups[0].GroupId' --output text)
  if [[ $SG == None ]]; then
    SG=$(aws ec2 create-security-group --group-name kvnet --description "kvnet: ssh from owner IP, all traffic within group" --query GroupId --output text)
    aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol -1 --source-group "$SG" >/dev/null
  fi
  IP=$(curl -s https://checkip.amazonaws.com)
  aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$IP/32" >/dev/null 2>&1 || true
  if [[ ! -f $PEM ]]; then
    aws ec2 create-key-pair --key-name $KEY --key-type ed25519 --query KeyMaterial --output text >"$PEM"
    chmod 400 "$PEM"
  fi
  if [[ -z $(ids) ]]; then
    for az in $AZS; do
      SUBNET=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true Name=availability-zone,Values="$az" --query 'Subnets[0].SubnetId' --output text)
      launched=0
      for role in a b; do
        aws ec2 run-instances --image-id $AMI --instance-type g4dn.xlarge --key-name $KEY \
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
    --query 'Reservations[].Instances[].[Tags[?Key==`Role`]|[0].Value,PublicDnsName,PrivateIpAddress]' --output text | sort >.aws_hosts
  cat .aws_hosts
  ;;
sync)
  for role in a b; do
    h=$(host "$role")
    until $SSH -o ConnectTimeout=5 "ubuntu@$h" true 2>/dev/null; do sleep 5; done
    rsync -az --delete -e "$SSH" --exclude .venv --exclude results --exclude __pycache__ --exclude .aws_hosts ./ "ubuntu@$h:kvnet/"
    $SSH "ubuntu@$h" 'command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; cd kvnet && ~/.local/bin/uv sync -q' &
  done
  wait
  ;;
ssh) exec $SSH "ubuntu@$(host "$2")" "${@:3}" ;;
stop) aws ec2 stop-instances --instance-ids $(ids) --query 'StoppingInstances[].CurrentState.Name' --output text ;;
down) aws ec2 terminate-instances --instance-ids $(ids) --query 'TerminatingInstances[].CurrentState.Name' --output text ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
