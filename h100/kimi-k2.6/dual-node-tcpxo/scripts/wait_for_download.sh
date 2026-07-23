#!/bin/bash
while true; do
  SIZE=$(gcloud compute ssh a3m-jawadamin-us-east5-0726 --zone us-east5-a --command "du -s /mnt/disks/local_nvme/models/Kimi-K2.6" | awk '{print $1}')
  echo "Current size: $SIZE"
  if [ ! -z "$SIZE" ] && [ "$SIZE" -ge 600000000 ]; then
    echo "Download almost done or finished based on size!"
    break
  fi
  DONE=$(gcloud compute ssh a3m-jawadamin-us-east5-0726 --zone us-east5-a --command "grep -i 'safetensors.*100%' /mnt/disks/local_nvme/download.log | wc -l" | tr -d '\r')
  echo "Downloaded chunks: $DONE / 64"
  if [ "$DONE" -eq 64 ] 2>/dev/null || [ "$DONE" -gt 64 ] 2>/dev/null; then
    echo "Download log indicates 64 shards success!"
    break
  fi
  sleep 60
done
echo "Download is complete!"
