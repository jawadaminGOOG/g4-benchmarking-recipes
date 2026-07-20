#!/usr/bin/env bash
# ==============================================================================
# Dual-Node 256K Standard (TP=8 PP=2) Benchmark Sweep Matrix for Kimi K2.6
# Target: 2x GCP a3-highgpu-8g VMs (16x H100 80GB GPUs, TP=8 PP=2)
# Evaluates Full 256K Context Window (260,000 prompt tokens) under non-speculative
# pipeline parallel serving across Concurrencies (1, 2, 4, 8) and Prefix Ratios (0%, 50%, 75%).
# ==============================================================================

set -euo pipefail

MODEL_PATH="/root/.cache/huggingface/hub/models--moonshotai--Kimi-K2.6/snapshots/7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="127.0.0.1"
OUTPUT_LEN=256
NUM_PROMPTS=8

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="/tmp/256k_pp2_dual_node_sweep_${TIMESTAMP}"
mkdir -p "${RESULT_DIR}"

echo "======================================================================"
echo "Starting Dual-Node 256K Standard PP=2 Benchmark Sweep (16x H100, TP=8 PP=2)"
echo "Results Directory: ${RESULT_DIR}"
echo "======================================================================"

run_bench() {
  local TOTAL_PROMPT=$1
  local PREFIX_LEN=$2
  local INPUT_LEN=$3
  local RATIO=$4
  local CONCURRENCY=$5

  local RESULT_FILE="res_ctx256k_pp2_ratio${RATIO}_conc${CONCURRENCY}.json"

  echo ""
  echo "----------------------------------------------------------------------"
  echo "256K Standard PP=2 Target: Context=${TOTAL_PROMPT} | Prefix=${PREFIX_LEN} | Input=${INPUT_LEN} | Ratio=${RATIO} | Concurrency=${CONCURRENCY}"
  echo "----------------------------------------------------------------------"

  sudo docker exec vllm-kimi-k2.6-dual-node vllm bench serve \
    --backend openai-chat \
    --host "${HOST}" \
    --port "${PORT}" \
    --endpoint /v1/chat/completions \
    --model "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --dataset-name random \
    --random-prefix-len "${PREFIX_LEN}" \
    --random-input-len "${INPUT_LEN}" \
    --random-output-len "${OUTPUT_LEN}" \
    --num-prompts "${NUM_PROMPTS}" \
    --max-concurrency "${CONCURRENCY}" \
    --trust-remote-code \
    --percentile-metrics 99 \
    --save-result \
    --save-detailed \
    --result-dir "${RESULT_DIR}" \
    --result-filename "${RESULT_FILE}"
}

TOTAL_256K=260000
CONCURRENCIES=(1 2 4 8)

for CONC in "${CONCURRENCIES[@]}"; do
  run_bench ${TOTAL_256K} 0 260000 "0.00" ${CONC}
  run_bench ${TOTAL_256K} 130000 130000 "0.50" ${CONC}
  run_bench ${TOTAL_256K} 195000 65000 "0.75" ${CONC}
done

echo ""
echo "=== Dual-Node 256K Standard PP=2 Benchmark Sweep Complete ==="
