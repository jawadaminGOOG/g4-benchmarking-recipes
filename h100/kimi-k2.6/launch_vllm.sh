#!/usr/bin/env bash
# ==============================================================================
# vLLM Launch Script for Kimi K2.6 on Single-Node 8x NVIDIA H100 80GB (GCP A3)
# Reservation target: pm-h100s-auto
# ==============================================================================

set -euo pipefail

# Model Configurations
MODEL_NAME="moonshotai/Kimi-K2.6"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="0.0.0.0"

# Speculative Decoding Draft Model
EAGLE_DRAFT_MODEL="lightseekorg/kimi-k2.6-eagle3"

# Docker Environment Setup
DOCKER_IMAGE="vllm/vllm-openai:cu130-nightly"

echo "=== Starting vLLM Server for Kimi K2.6 on 8x H100 80GB GPUs ==="

docker run -d --gpus all \
  --name vllm-kimi-k2.6 \
  --ipc=host \
  --network=host \
  -p ${PORT}:${PORT} \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_USE_V1=1 \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --entrypoint bash \
  "${DOCKER_IMAGE}" \
  -c "pip install -q 'transformers==4.57.6' && exec python3 -m vllm.entrypoints.openai.api_server \
      --model ${MODEL_NAME} \
      --served-model-name ${SERVED_MODEL_NAME} \
      --host ${HOST} \
      --port ${PORT} \
      --tensor-parallel-size 8 \
      --gpu-memory-utilization 0.95 \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --max-model-len 262144 \
      --max-num-batched-tokens 32768 \
      --mm-encoder-tp-mode data \
      --compilation_config.pass_config.fuse_allreduce_rms true \
      --tool-call-parser kimi_k2 \
      --reasoning-parser kimi_k2 \
      --enable-auto-tool-choice \
      --trust-remote-code \
      --speculative-config '{\"method\":\"eagle3\",\"model\":\"${EAGLE_DRAFT_MODEL}\",\"num_speculative_tokens\":3}'"

echo "vLLM container launched. Waiting for server readiness on http://localhost:${PORT}/v1/models..."
