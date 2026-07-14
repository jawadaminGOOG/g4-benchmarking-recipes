#!/usr/bin/env bash
# ==============================================================================
# Automated vLLM Context & Prefix Cache Sweep Runner for Kimi K2.6 (8x H100)
# ==============================================================================

set -euo pipefail

MODEL="moonshotai/Kimi-K2.6"
SERVED_NAME="kimi-k2.6"
ENDPOINT="http://localhost:8001/v1/chat/completions"
OUTPUT_DIR="benchmark_results_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${OUTPUT_DIR}"
LOG_FILE="${OUTPUT_DIR}/sweep_summary.csv"

echo "Total_Input_Tokens,Prefix_Ratio,Prefix_Tokens,Dynamic_Tokens,Concurrency,Prompts,TTFT_Mean_ms,TTFT_P99_ms,Output_TPS_User,Total_TPS" > "${LOG_FILE}"

echo "=== Starting Kimi K2.6 Context & Prefix Cache Benchmark Sweep ==="

# Array of Context Lengths, Prefix Ratios, Concurrency, and Prompts
# Format: "context_len prefix_ratio concurrency prompts"
SWEEP_CONFIGS=(
  "250000 0.60 8 32"
  "250000 0.75 8 32"
  "250000 0.90 8 32"
  "500000 0.60 4 16"
  "500000 0.75 4 16"
  "500000 0.90 4 16"
  "750000 0.60 3 12"
  "750000 0.75 3 12"
  "750000 0.90 3 12"
  "1000000 0.60 2 8"
  "1000000 0.75 2 8"
  "1000000 0.90 2 8"
)

for CONFIG in "${SWEEP_CONFIGS[@]}"; do
  read -r CONTEXT_LEN RATIO CONCURRENCY PROMPTS <<< "${CONFIG}"
  PREFIX_LEN=$(python3 -c "import math; print(int(${CONTEXT_LEN} * ${RATIO}))")
  DYNAMIC_LEN=$(( CONTEXT_LEN - PREFIX_LEN ))

  echo "----------------------------------------------------------------------"
  echo "Running Sweep: Context=${CONTEXT_LEN} | Ratio=${RATIO} | Prefix=${PREFIX_LEN} | Concurrency=${CONCURRENCY}"
  echo "----------------------------------------------------------------------"

  vllm bench serve \
    --backend openai-chat \
    --model "${MODEL}" \
    --served-model-name "${SERVED_NAME}" \
    --dataset-name random \
    --random-input-len "${CONTEXT_LEN}" \
    --prefix-len "${PREFIX_LEN}" \
    --random-output-len 2048 \
    --num-prompts "${PROMPTS}" \
    --max-concurrency "${CONCURRENCY}" \
    --endpoint /v1/chat/completions \
    --result-dir "${OUTPUT_DIR}" \
    --result-filename "res_ctx${CONTEXT_LEN}_ratio${RATIO}.json" || echo "Sweep run failed for CTX ${CONTEXT_LEN}"

  sleep 5
done

echo "=== Sweep Execution Completed. Results saved under ${OUTPUT_DIR}/ ==="
