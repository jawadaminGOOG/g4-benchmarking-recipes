#!/usr/bin/env bash
# ==============================================================================
# Single-Node Extended 84K Chunked-Prefill vLLM Serving Script for Kimi K2.6
# Target Platform: 1x GCP a3-highgpu-8g VM (8x NVIDIA H100 SXM5 80GB GPUs)
# Key Optimizations:
#   1. Extended 84K Multi-User Context Window (--max-model-len 84000)
#   2. Chunked Prefill (--enable-chunked-prefill --max-num-batched-tokens 2048)
#   3. Low-Overhead Sampler Sizing (--max-num-seqs 2 --gpu-memory-utilization 0.95)
#   4. Pre-compiled Native Container FlashMLA C++ Binaries
# ==============================================================================

set -euo pipefail

MODEL_NAME="/root/.cache/huggingface/hub/models--moonshotai--Kimi-K2.6/snapshots/7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="0.0.0.0"
HOST_HF_CACHE="/home/jawadamin_google_com/.cache/huggingface"
DOCKER_IMAGE="vllm/vllm-openai:cu130-nightly"

echo "=== Starting Extended 84K Chunked-Prefill Single-Node vLLM Engine for Kimi K2.6 ==="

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
      --host ${HOST} \
      --port ${PORT} \
      --tensor-parallel-size 8 \
      --gpu-memory-utilization 0.95 \
      --enforce-eager \
      --disable-custom-all-reduce \
      --kv-cache-dtype fp8 \
      --enable-prefix-caching \
      --enable-chunked-prefill \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 2 \
      --max-model-len 84000 \
      --trust-remote-code \
      --tool-call-parser hermes \
      --enable-auto-tool-choice"

echo "84K vLLM engine container launched. Waiting for server readiness on http://localhost:${PORT}/v1/models..."
