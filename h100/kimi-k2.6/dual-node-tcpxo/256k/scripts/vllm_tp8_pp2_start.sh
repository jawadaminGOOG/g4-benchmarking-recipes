#!/bin/bash
set -euo pipefail
source /mnt/disks/local_nvme/kimi-env.sh
MODEL=/mnt/disks/local_nvme/models/Kimi-K2.6

python3 /mnt/disks/local_nvme/validate_kimi_models.py

export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=FLASHINFER
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

exec vllm serve "${MODEL}"   --served-model-name kimi-k2.6   --host 0.0.0.0   --port 8001   --trust-remote-code   --language-model-only   --tensor-parallel-size 8   --pipeline-parallel-size 2   --distributed-executor-backend ray   --disable-custom-all-reduce   --enforce-eager   --gpu-memory-utilization 0.94   --kv-cache-dtype fp8   --max-model-len 262144   --enable-chunked-prefill   --max-num-batched-tokens 2048   --max-num-seqs 32   --enable-prefix-caching   --enable-auto-tool-choice   --tool-call-parser kimi_k2   --reasoning-parser kimi_k2   2>&1 | tee /mnt/disks/local_nvme/kimi-vllm-tp8-pp2.log
