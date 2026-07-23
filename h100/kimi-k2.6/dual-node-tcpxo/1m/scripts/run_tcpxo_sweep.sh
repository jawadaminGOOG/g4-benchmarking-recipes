#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="kimi-k2.6"
TOKENIZER_PATH="/mnt/disks/local_nvme/models/Kimi-K2.6"
PORT=8001
HOST="0.0.0.0"
OUTPUT_LEN=2000
NUM_PROMPTS=4

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="/tmp/1m_eagle3_tcpxo_conc_${TIMESTAMP}"
mkdir -p "${RESULT_DIR}"
chmod 777 "${RESULT_DIR}"

run_bench() {
  local TOTAL_PROMPT=$1
  local RATIO=$2
  local CONCURRENCY=$3

  local RESULT_FILE="res_ctx1m_eagle3_ratio${RATIO}_conc${CONCURRENCY}.json"

  echo "----------------------------------------------------------------------"
  echo "Testing Target: Context=${TOTAL_PROMPT} | Concurrency=${CONCURRENCY} | Backend=openai-chat"
  echo "----------------------------------------------------------------------"

  sudo docker exec kimi-ray-head vllm bench serve \
    --backend openai-chat \
    --host "${HOST}" \
    --port "${PORT}" \
    --endpoint /v1/chat/completions \
    --model "${MODEL_NAME}" \
    --tokenizer "${TOKENIZER_PATH}" \
    --dataset-name random \
    --random-prefix-len 0 \
    --random-input-len "${TOTAL_PROMPT}" \
    --random-output-len "${OUTPUT_LEN}" \
    --num-prompts "${NUM_PROMPTS}" \
    --max-concurrency "${CONCURRENCY}" \
    --trust-remote-code \
    --ignore-eos \
    --percentile-metrics 99 \
    --save-result \
    --save-detailed \
    --result-dir "/tmp/results" \
    --result-filename "${RESULT_FILE}"
    
  sudo docker cp kimi-ray-head:/tmp/results/${RESULT_FILE} ${RESULT_DIR}/${RESULT_FILE} || true
  cat ${RESULT_DIR}/${RESULT_FILE}
}

sudo docker exec kimi-ray-head mkdir -p /tmp/results
run_bench 980000 "0.00" 1
# run_bench 980000 "0.00" 4
