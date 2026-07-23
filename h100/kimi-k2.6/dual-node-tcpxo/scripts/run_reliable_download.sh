#!/bin/bash
sudo pkill -f 'hf download' || true
export HF_HOME='/mnt/disks/local_nvme/cache/huggingface'
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_XET_HIGH_PERFORMANCE=0
export HF_TOKEN="<YOUR_HF_TOKEN_HERE>"

# Loop until hf download succeeds (returns 0)
while true; do
  /mnt/disks/local_nvme/hf-download-env/bin/hf download moonshotai/Kimi-K2.6 --revision 7eb5002f6aadc958aed6a9177b7ed26bb94011bb --local-dir /mnt/disks/local_nvme/models/Kimi-K2.6 >> /mnt/disks/local_nvme/download.log 2>&1
  if [ $? -eq 0 ]; then
    echo "✓ Downloaded" >> /mnt/disks/local_nvme/download.log
    break
  fi
  echo "Download interrupted, retrying in 5 seconds..." >> /mnt/disks/local_nvme/download.log
  sleep 5
done
