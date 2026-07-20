#!/usr/bin/env bash
# ==============================================================================
# Single-Node Maximum 84K Context Concurrency Benchmark Sweep for Kimi K2.6
# Target: 1x GCP a3-highgpu-8g VM (8x H100 80GB GPUs)
# Evaluates Maximum 84K Context Window (82,000 prompt tokens) across Concurrencies (1, 2)
# and Prefix Share Ratios (0%, 50%, 75%).
# ==============================================================================

set -euo pipefail

MODEL_PATH="/root/.cache/huggingface/hub/models--moonshotai--Kimi-K2.6/snapshots/7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
SERVED_MODEL_NAME="kimi-k2.6"
PORT=8001
HOST="127.0.0.1"
OUTPUT_LEN=256
NUM_PROMPTS=8

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="/tmp/84k_concurrency_sweep_${TIMESTAMP}"
mkdir -p "${RESULT_DIR}"

echo "======================================================================"
echo "Starting Maximum 84K Context Concurrency Benchmark Sweep"
echo "Results Directory: ${RESULT_DIR}"
echo "======================================================================"

run_bench() {
  local TOTAL_PROMPT=$1
  local PREFIX_LEN=$2
  local INPUT_LEN=$3
  local RATIO=$4
  local CONCURRENCY=$5

  local RESULT_FILE="res_ctx84k_ratio${RATIO}_conc${CONCURRENCY}.json"

  echo ""
  echo "----------------------------------------------------------------------"
  echo "84K Target: Context=${TOTAL_PROMPT} | Prefix=${PREFIX_LEN} | Input=${INPUT_LEN} | Ratio=${RATIO} | Concurrency=${CONCURRENCY}"
  echo "----------------------------------------------------------------------"

  sudo docker exec vllm-kimi-k2.6 vllm bench serve \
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

TOTAL_84K=82000
CONCURRENCIES=(1 2)

for CONC in "${CONCURRENCIES[@]}"; do
  run_bench ${TOTAL_84K} 0 82000 "0.00" ${CONC}
  run_bench ${TOTAL_84K} 41000 41000 "0.50" ${CONC}
  run_bench ${TOTAL_84K} 61500 20500 "0.75" ${CONC}
done

echo ""
echo "=== Maximum 84K Context Concurrency Benchmark Sweep Complete ==="
