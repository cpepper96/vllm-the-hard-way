# shellcheck shell=bash disable=SC2034  # vars below are used by the scripts that source this file
# Sourced by every script in scripts/. Versions, names and paths in one place.
# Not executable on its own. bash 3.2-safe (macOS /bin/bash).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VLLM_IMAGE="vllm/vllm-openai:v0.35.0"

# --- this machine -----------------------------------------------------------
STATE="$ROOT/.lab"                 # gitignored: ssh config, known_hosts
SSH_CFG="$STATE/ssh_config"
HOST_ALIAS="gpu"                   # ssh -F .lab/ssh_config gpu
LAMBDA_API="https://cloud.lambda.com/api/v1"

# --- the GPU host -----------------------------------------------------------
HOST_HOME="/home/ubuntu"           # Lambda's images log in as ubuntu
HOST_CACHE="$HOST_HOME/cache"      # hf/ = Hugging Face home, vllm/ = compile cache
HOST_LAB="$HOST_HOME/lab"          # serve.sh, tools.sh, datasets, results

# task tunnel forwards these host ports to the same ports on your laptop:
# vLLM's API, then Grafana and Prometheus (Lab 04). If one is taken on your
# laptop: TUNNEL_PORTS="8000" task tunnel
TUNNEL_PORTS="${TUNNEL_PORTS:-8000 3000 9090}"

# --- helpers ----------------------------------------------------------------
die() { echo "error: $*" >&2; exit 1; }

need() {
  local c
  for c in "$@"; do command -v "$c" >/dev/null 2>&1 || die "missing command: $c"; done
}

need_lambda_key() {
  [[ -n "${LAMBDA_API_KEY:-}" ]] || die \
    "LAMBDA_API_KEY is unset. Create a key in the Lambda console (API keys) and export it. Never put it in tfvars."
}

tf() { terraform -chdir=terraform "$@"; }

need_ssh_cfg() {
  [[ -f "$SSH_CFG" ]] || die "no SSH config yet. After task tf:apply, run: task host:connect"
}

# Run one command on the GPU host. Arguments are quoted for the remote shell.
on_host() {
  need_ssh_cfg
  ssh -F "$SSH_CFG" "$HOST_ALIAS" -- "$(printf '%q ' "$@")"
}

# Run a bash script read from stdin on the GPU host, with ARGS as $1, $2...
on_host_script() {
  need_ssh_cfg
  local args=""
  if [[ $# -gt 0 ]]; then args="$(printf '%q ' "$@")"; fi
  ssh -F "$SSH_CFG" "$HOST_ALIAS" -- "bash -s -- $args"
}

# Close the shared SSH connection (ControlMaster), after a group change on the
# host or before the instance goes away.
ssh_close() {
  [[ -f "$SSH_CFG" ]] || return 0
  ssh -F "$SSH_CFG" -O exit "$HOST_ALIAS" >/dev/null 2>&1 || true
}
