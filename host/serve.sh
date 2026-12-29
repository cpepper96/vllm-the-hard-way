#!/usr/bin/env bash
# Start the vLLM engine container: the baseline for labs 01 to 03.
#
#   ~/lab/serve.sh                          the baseline
#   ~/lab/serve.sh --max-num-seqs 16        the baseline plus vLLM flags; a later flag wins
#   MODEL=<org/name> ~/lab/serve.sh         another model from Hugging Face
#
# It replaces any running engine, then returns. Follow the startup with
# `docker logs -f vllm`. The server is ready when `curl localhost:8000/health`
# answers.
#
# The humming and mamba flags come from NVIDIA's A100 recipe for this model.
# They pick the GPU kernels that unpack the 4-bit weights and run the Mamba
# layers. For another MODEL, take the flags and parsers from its model card.
set -euo pipefail
MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4}"

docker rm -f vllm >/dev/null 2>&1 || true
# The GPU memory comes back a moment after the container is gone.
for _ in $(seq 1 30); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
  sleep 2
done

set -x
docker run -d --name vllm \
  --gpus all --ipc=host --network host \
  -v "$HOME/cache/hf:/root/.cache/huggingface" \
  -v "$HOME/cache/vllm:/root/.cache/vllm" \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  -e VLLM_HUMMING_MOE_GEMM_TYPE=indexed \
  vllm/vllm-openai:v0.35.0 \
  "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --moe-backend humming --linear-backend humming \
  --mamba-backend flashinfer --mamba-ssu-algorithm simple \
  --reasoning-parser nemotron_v3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  "$@"
