#!/usr/bin/env bash
# ==============================================================================
# Single-Node 16K vLLM Serving Script with EAGLE-3 Speculative Decoding for Kimi K2.6
# Target Platform: 1x GCP a3-highgpu-8g VM (8x NVIDIA H100 SXM5 80GB GPUs)
# Key Optimizations:
#   1. Target Model: Kimi K2.6 MoE INT4 (671B Params)
#   2. Speculative Draft Model: lightseekorg/kimi-k2.6-eagle3 (6B Params)
#   3. Speculative Config JSON (--speculative-config):
#      - model: lightseekorg/kimi-k2.6-eagle3
#      - method: eagle3
#      - num_speculative_tokens: 4
#      - draft_tensor_parallel_size: 8
#   4. Context Ceiling: 16,384 Tokens (--max-model-len 16384)
#   5. Concurrency Cap: Sized for up to 128 Concurrent Users (--max-num-seqs 128)
#   6. Memory Utilization: 0.94
# ==============================================================================

set -euo pipefail

MODEL_NAME="/root/.cache/huggingface/hub/models--moonshotai--Kimi-K2.6/snapshots/7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
EAGLE_DRAFT_MODEL="/root/.cache/huggingface/hub/models--lightseekorg--kimi-k2.6-eagle3/snapshots/7760cffe6498f9772bf94b3113a641c771adf27f"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="0.0.0.0"
HOST_HF_CACHE="/home/jawadamin_google_com/.cache/huggingface"
DOCKER_IMAGE="vllm/vllm-openai:cu130-nightly"

SPECULATIVE_JSON="{\"model\": \"${EAGLE_DRAFT_MODEL}\", \"method\": \"eagle3\", \"num_speculative_tokens\": 4, \"draft_tensor_parallel_size\": 8}"

echo "=== Starting EAGLE-3 Speculative Decoding 16K vLLM Engine for Kimi K2.6 ==="

docker run -d --gpus all \
  --name vllm-kimi-k2.6 \
  --ipc=host \
  --network=host \
  -p ${PORT}:${PORT} \
  -v ${HOST_HF_CACHE}:/root/.cache/huggingface \
  -e VLLM_USE_V1=1 \
  -e VLLM_ATTENTION_BACKEND=FLASHINFER \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --entrypoint bash \
  "${DOCKER_IMAGE}" \
  -c "pip install -q 'transformers==4.57.6' && exec python3 -m vllm.entrypoints.openai.api_server \
      --model ${MODEL_NAME} \
      --served-model-name ${SERVED_MODEL_NAME} \
      --speculative-config '${SPECULATIVE_JSON}' \
      --host ${HOST} \
      --port ${PORT} \
      --tensor-parallel-size 8 \
      --gpu-memory-utilization 0.94 \
      --enforce-eager \
      --disable-custom-all-reduce \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --max-model-len 16384 \
      --trust-remote-code \
      --tool-call-parser hermes \
      --enable-auto-tool-choice"

echo "EAGLE-3 16K vLLM engine container launched. Waiting for server readiness on http://localhost:${PORT}/v1/models..."
