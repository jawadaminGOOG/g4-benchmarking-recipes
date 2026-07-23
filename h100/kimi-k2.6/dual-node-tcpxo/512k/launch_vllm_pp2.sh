#!/usr/bin/env bash
# ==============================================================================
# Dual-Node 512K YaRN Extended Context vLLM Serving Script (TP=8 PP=2)
# Target Platform: 2x GCP a3-highgpu-8g VMs (16x NVIDIA H100 SXM5 80GB GPUs)
# Parallelism Topology: TP=8 Intra-Node, PP=2 Inter-Node across 16 GPUs over Ray
# RoPE Extension: YaRN Scaling Factor 128.0 (--hf-overrides '{"rope_scaling": ...}')
# Context Ceiling: 524,288 Tokens (--max-model-len 524288)
# Environment Flags: VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
# Concurrency Cap: Up to 16 Concurrent Users (--max-num-seqs 16)
# Memory Allocation: --gpu-memory-utilization 0.94
# ==============================================================================

set -euo pipefail

MODEL_NAME="/root/.cache/huggingface/hub/models--moonshotai--Kimi-K2.6/snapshots/7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="0.0.0.0"

HEAD_NODE_IP="${HEAD_NODE_IP:-10.202.0.99}"
RAY_PORT="${RAY_PORT:-6379}"
NODE_RANK="${NODE_RANK:-0}" # 0 for Node 0 (Head), 1 for Node 1 (Worker)

HOST_HF_CACHE="/home/jawadamin_google_com/.cache/huggingface"
DOCKER_IMAGE="vllm/vllm-openai:cu130-nightly"

HF_OVERRIDES_JSON="{\"rope_scaling\": {\"type\": \"yarn\", \"factor\": 128.0, \"original_max_position_embeddings\": 4096, \"beta_fast\": 32.0, \"beta_slow\": 1.0}}"

echo "=== Dual-Node 512K YaRN vLLM Engine TP=8 PP=2 (Node ${NODE_RANK}, Head IP: ${HEAD_NODE_IP}) ==="

if [ "${NODE_RANK}" -eq 0 ]; then
    echo "Launching Ray Head Node + YaRN 512K vLLM API Server on Node 0 (16x H100, TP=8 PP=2)..."
    sudo docker run -d --gpus all \
      --name vllm-kimi-k2.6-dual-node \
      --ipc=host \
      --network=host \
      -p ${PORT}:${PORT} \
      -p ${RAY_PORT}:${RAY_PORT} \
      -v ${HOST_HF_CACHE}:/root/.cache/huggingface \
      -e VLLM_USE_V1=1 \
      -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
      -e VLLM_ATTENTION_BACKEND=FLASHINFER \
      -e PYTHONUNBUFFERED=1 \
      -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
      -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      -e RAY_NODE_IP_ADDRESS="${HEAD_NODE_IP}" \
      --entrypoint bash \
      "${DOCKER_IMAGE}" \
      -c "pip install -q 'transformers==4.57.6' ray && \
          ray start --head --node-ip-address=${HEAD_NODE_IP} --port=${RAY_PORT} && \
          echo 'Ray Head Node started. Waiting for Worker Node to connect...' && \
          while true; do \
            WORKERS=\$(ray status | grep -c 'Active:' || true); \
            [ \"\$WORKERS\" -gt 0 ] && break; \
            sleep 2; \
          done && \
          sleep 5 && \
          echo 'Ray Cluster paired! Launching 512K YaRN TP=8 PP=2 vLLM API Server...' && \
          exec python3 -m vllm.entrypoints.openai.api_server \
            --model ${MODEL_NAME} \
            --served-model-name ${SERVED_MODEL_NAME} \
            --hf-overrides '${HF_OVERRIDES_JSON}' \
            --host ${HOST} \
            --port ${PORT} \
            --tensor-parallel-size 8 \
            --pipeline-parallel-size 2 \
            --distributed-executor-backend ray \
            --gpu-memory-utilization 0.94 \
            --enforce-eager \
            --disable-custom-all-reduce \
            --kv-cache-dtype fp8 \
            --enable-prefix-caching \
            --enable-chunked-prefill \
            --max-num-batched-tokens 2048 \
            --max-num-seqs 16 \
            --max-model-len 524288 \
            --trust-remote-code \
            --tool-call-parser hermes \
            --enable-auto-tool-choice"
else
    echo "Launching Ray Worker Node on Node 1..."
    sudo docker run -d --gpus all \
      --name vllm-kimi-k2.6-dual-node \
      --ipc=host \
      --network=host \
      -v ${HOST_HF_CACHE}:/root/.cache/huggingface \
      -e VLLM_USE_V1=1 \
      -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
      -e VLLM_ATTENTION_BACKEND=FLASHINFER \
      -e PYTHONUNBUFFERED=1 \
      -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
      -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      --entrypoint bash \
      "${DOCKER_IMAGE}" \
      -c "pip install -q ray && \
          exec ray start --address=${HEAD_NODE_IP}:${RAY_PORT} --block"
fi

echo "Dual-node 512K YaRN TP=8 PP=2 vLLM container launched on Node ${NODE_RANK}."
