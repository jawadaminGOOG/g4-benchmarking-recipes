#!/bin/bash
set -euo pipefail

export NCCL_TUNER_CONFIG_PATH=/var/lib/tcpxo/lib64/a3plus_tuner_config.textproto
export NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE=/var/lib/tcpxo/lib64/a3plus_guest_config.textproto
export NCCL_FASTRAK_PLUGIN_ACCEPT_TIMEOUT_MS=600000

MODEL=/mnt/disks/local_nvme/models/Kimi-K2.6
DRAFT=/mnt/disks/local_nvme/models/kimi-k2.6-eagle3-mla

# (Normally this is where validate_kimi_models.py runs if we push it, for now we assume it exists on head)

export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ATTENTION_BACKEND=FLASHINFER
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

exec vllm serve "${MODEL}" \
  --served-model-name kimi-k2.6 \
  --host 0.0.0.0 \
  --port 8001 \
  --trust-remote-code \
  --language-model-only \
  --tensor-parallel-size 16 \
  --pipeline-parallel-size 1 \
  --distributed-executor-backend ray \
  --disable-custom-all-reduce \
  --enforce-eager \
  --gpu-memory-utilization 0.94 \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --hf-overrides '{"rope_scaling": {"type": "yarn", "factor": 256.0, "original_max_position_embeddings": 4096, "beta_fast": 32.0, "beta_slow": 1.0}}' \
  --enable-chunked-prefill \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --speculative-config '{"model":"/mnt/disks/local_nvme/models/kimi-k2.6-eagle3-mla","method":"eagle3","num_speculative_tokens":4,"draft_tensor_parallel_size":16}' \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k2 \
  --reasoning-parser kimi_k2 \
  2>&1 | tee /mnt/disks/local_nvme/kimi-vllm-512k.log
