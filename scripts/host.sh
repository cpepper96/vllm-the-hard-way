#!/usr/bin/env bash
# The GPU host: the Lambda VM, reached over SSH.
#   host.sh capacity     which instance types can launch where, right now (Lambda API)
#   host.sh connect      write .lab/ssh_config from terraform output, wait for sshd
#   host.sh bootstrap    one-time host setup: docker group, cache dirs, jq, the vLLM image,
#                        and host/ plus datasets/ copied to ~/lab
#   host.sh ssh          interactive shell on the host
#   host.sh tunnel       forward $TUNNEL_PORTS from the host to your laptop
#   host.sh info         terraform outputs (IP, type, $/hr)
# env:
#   SSH_KEY=~/.ssh/id_ed25519   private key for the Lambda-registered public key. Needed once:
#                               connect remembers it. Default: what your ssh agent and config offer
# shellcheck source-path=SCRIPTDIR source=common.sh
source "$(dirname "$0")/common.sh"

capacity() {
  need curl jq
  need_lambda_key
  echo "instance types and the regions that can launch them now (\$/hr is the whole instance):"
  curl -fsS -H "Authorization: Bearer $LAMBDA_API_KEY" "$LAMBDA_API/instance-types" | jq -r '
    ["TYPE", "$/HR", "GPUS", "EACH GPU", "REGIONS WITH CAPACITY"],
    (.data | to_entries | sort_by(.value.instance_type.price_cents_per_hour)[]
     | [.key,
        (.value.instance_type.price_cents_per_hour / 100 | tostring),
        (.value.instance_type.specs.gpus | tostring),
        (.value.instance_type.gpu_description // "-"),
        ((.value.regions_with_capacity_available | map(.name) | join(",")) as $r
         | if $r == "" then "-" else $r end)])
    | @tsv' | column -t -s "$(printf '\t')"
}

connect() {
  need terraform ssh
  local id ip
  id="$(tf output -raw id 2>/dev/null)" || die "no instance in terraform state; run task tf:plan tf:apply"
  ip="$(tf output -raw ip)"
  [[ -n "$ip" ]] || die "instance $id has no IP yet; check the Lambda console"
  mkdir -p "$STATE"

  # Host keys belong to the instance, not the IP: a new instance gets a fresh
  # known_hosts even if Lambda hands it a recycled address.
  local old_id=""
  [[ -f "$SSH_CFG" ]] && old_id="$(sed -n 's/^# instance: //p' "$SSH_CFG")"
  if [[ "$old_id" != "$id" ]]; then
    ssh_close
    : > "$STATE/known_hosts"
  fi

  # SSH_KEY, else the key an earlier `task host:connect` was given.
  local key="${SSH_KEY:-}"
  if [[ -z "$key" && -f "$SSH_CFG" ]]; then
    key="$(sed -n 's/^  IdentityFile //p' "$SSH_CFG" | head -n 1)"
  fi
  if [[ -n "$key" && ! -f "${key/#\~/$HOME}" ]]; then
    die "SSH_KEY=$key: no such file (give the private key, not the .pub)"
  fi

  {
    echo "# Written by scripts/host.sh. Regenerate: task host:connect"
    echo "# instance: $id"
    echo "Host $HOST_ALIAS"
    echo "  HostName $ip"
    echo "  User ubuntu"
    if [[ -n "$key" ]]; then
      echo "  IdentityFile $key"
      echo "  IdentitiesOnly yes"
    fi
    echo "  UserKnownHostsFile $STATE/known_hosts"
    echo "  StrictHostKeyChecking accept-new"
    # One shared connection: the labs make many short SSH calls.
    echo "  ControlMaster auto"
    echo "  ControlPath /tmp/vllm-lab-%C"
    echo "  ControlPersist 1h"
    echo "  ServerAliveInterval 30"
    echo "  ServerAliveCountMax 4"
    # -F replaces ~/.ssh/config, so pull it back in for anything not set
    # above: your IdentityFile entries, an agent such as 1Password's, Keychain.
    # The first value ssh reads wins, so the lines above take precedence.
    echo "  Include ~/.ssh/config"
  } > "$SSH_CFG"

  echo ">> waiting for sshd on $ip (instance $id), up to 5 min"
  local err last=""
  for _ in $(seq 1 30); do
    if err="$(ssh -F "$SSH_CFG" -o ConnectTimeout=5 -o BatchMode=yes "$HOST_ALIAS" true 2>&1)"; then
      on_host nvidia-smi -L
      echo "connected. shell: task ssh    (or: ssh -F .lab/ssh_config gpu)"
      return 0
    fi
    err="$(printf '%s\n' "$err" | grep -v '^Warning: Permanently added' | tail -n 1)"
    case "$err" in
      *"Permission denied"*)
        die "sshd answered but refused your key ($err).
  The private key must match the public key named ssh_key_name in Lambda.
  If ssh doesn't offer it by default: SSH_KEY=~/.ssh/<that key> task host:connect" ;;
      *"Host key verification failed"* | *"REMOTE HOST IDENTIFICATION"*)
        die "host key mismatch ($err). For a new instance: rm .lab/known_hosts, then task host:connect" ;;
    esac
    # Not up yet, or unreachable: say so once per distinct error, then retry.
    if [[ "$err" != "$last" ]]; then echo "   $err"; fi
    last="$err"
    sleep 5
  done
  die "no SSH after 5 min (last error: $last).
  A timeout usually means outbound port 22 is blocked (VPN, corporate firewall)
  or Lambda's firewall rules don't allow SSH."
}

bootstrap() {
  on_host_script "$VLLM_IMAGE" "$HOST_CACHE" "$HOST_LAB" <<'EOF'
set -euo pipefail
image="$1" cache="$2" lab="$3"

mkdir -p "$cache/hf" "$cache/vllm" "$lab/results" "$lab/data"

# jq and column for ~/lab/tools.sh.
if ! command -v jq >/dev/null 2>&1 || ! command -v column >/dev/null 2>&1; then
  echo ">> installing jq and column"
  sudo apt-get update -qq && sudo apt-get install -y -qq jq bsdextrautils >/dev/null
fi

# Lambda's image ships Docker and the NVIDIA Container Toolkit; the ubuntu
# user just isn't in the docker group yet.
if ! id -nG | grep -qw docker; then
  echo ">> adding $USER to the docker group (applies from the next SSH session)"
  sudo usermod -aG docker "$USER"
fi
echo ">> pulling $image (~10 GB, a few minutes)"
sudo docker pull -q "$image"

echo ">> host"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
echo "disk for weights: $(df -h --output=avail "$cache" | tail -1 | tr -d ' ') free under $cache"
EOF
  # New session, so the docker group membership applies.
  ssh_close
  echo ">> copying host/serve.sh, host/tools.sh and datasets/ to $HOST_LAB on the host"
  scp -q -F "$SSH_CFG" host/serve.sh host/tools.sh "$HOST_ALIAS:$HOST_LAB/"
  scp -q -F "$SSH_CFG" datasets/copy-edit.jsonl "$HOST_ALIAS:$HOST_LAB/data/"
  echo "bootstrapped. next: task ssh, then Lab 00's second half"
}

case "${1:-}" in
  capacity)  capacity ;;
  connect)   connect ;;
  bootstrap) bootstrap ;;
  ssh)
    need_ssh_cfg
    exec ssh -F "$SSH_CFG" "$HOST_ALIAS"
    ;;
  tunnel)
    need_ssh_cfg
    fwd=()
    for p in $TUNNEL_PORTS; do fwd+=(-L "$p:127.0.0.1:$p"); done
    echo "localhost:8000/v1  vLLM's OpenAI-compatible API (any API key works)"
    echo "localhost:3000     Grafana, localhost:9090  Prometheus (Lab 04)"
    echo "Ctrl-C closes the tunnel."
    # Its own connection (ControlPath=none), so it lives exactly as long as this terminal.
    exec ssh -F "$SSH_CFG" -o ControlPath=none -o ExitOnForwardFailure=yes -N "${fwd[@]}" "$HOST_ALIAS"
    ;;
  info)
    need terraform
    tf output
    ;;
  *)
    die "usage: $0 capacity|connect|bootstrap|ssh|tunnel|info"
    ;;
esac
