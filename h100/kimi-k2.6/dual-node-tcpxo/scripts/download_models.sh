#!/bin/bash
set -euxo pipefail

sudo mkdir -p /mnt/disks/local_nvme/models /mnt/disks/local_nvme/cache/huggingface /mnt/disks/local_nvme/cache/tmp /mnt/disks/local_nvme/cache/torchinductor /mnt/disks/local_nvme/cache/triton
sudo chmod -R a+rwx /mnt/disks/local_nvme

python3 -m venv /mnt/disks/local_nvme/hf-download-env
source /mnt/disks/local_nvme/hf-download-env/bin/activate
pip install --upgrade pip
pip install --upgrade "huggingface_hub[cli,hf_transfer]" safetensors

export HF_HOME="/mnt/disks/local_nvme/cache/huggingface"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="/mnt/disks/local_nvme/cache/tmp"

TARGET_REPO="moonshotai/Kimi-K2.6"
TARGET_REV="7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
TARGET_DIR="/mnt/disks/local_nvme/models/Kimi-K2.6"
mkdir -p "${TARGET_DIR}"
hf download "${TARGET_REPO}" --revision "${TARGET_REV}" --local-dir "${TARGET_DIR}" || true

DRAFT_REPO="lightseekorg/kimi-k2.6-eagle3-mla"
DRAFT_REV="a62f2453f5eaa1614ddf67844ffe3321e41078d4"
DRAFT_DIR="/mnt/disks/local_nvme/models/kimi-k2.6-eagle3-mla"
mkdir -p "${DRAFT_DIR}"
hf download "${DRAFT_REPO}" --revision "${DRAFT_REV}" --local-dir "${DRAFT_DIR}" || true
