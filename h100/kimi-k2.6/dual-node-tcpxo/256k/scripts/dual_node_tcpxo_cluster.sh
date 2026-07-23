#!/bin/bash
set -euo pipefail

HEAD_IP="10.202.0.122"
WORKER_IP="10.202.0.147"

gcloud compute ssh a3m-jawadamin-us-east5-0726 --zone us-east5-a --command "sudo docker rm -f kimi-ray-head >/dev/null 2>&1 || true"
gcloud compute ssh a3m-jawadamin-us-east5-0726-node2 --zone us-east5-a --command "sudo docker rm -f kimi-ray-worker >/dev/null 2>&1 || true"

DOCKER_IMAGE="vllm/vllm-openai:cu130-nightly"
COMMON_DOCKER_ARGS="--gpus all --ipc=host --network=host -v /var/lib/tcpxo:/var/lib/tcpxo:ro -v /usr/local/nvidia:/usr/local/nvidia:ro -v /mnt/disks/local_nvme:/mnt/disks/local_nvme -v /home/jawadamin_google_com/.cache/huggingface:/root/.cache/huggingface -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e VLLM_USE_V1=1 -e VLLM_ATTENTION_BACKEND=FLASHINFER -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' --entrypoint bash ${DOCKER_IMAGE}"

echo "Starting Head Node..."
gcloud compute ssh a3m-jawadamin-us-east5-0726 --zone us-east5-a --command "sudo docker run -d --name kimi-ray-head ${COMMON_DOCKER_ARGS} -lc '
  pip install --quiet ray nvidia-cuda-runtime-cu12
  ln -sf /usr/local/lib/python3.12/dist-packages/nvidia/cuda_runtime/lib/libcudart.so.12 /usr/lib/x86_64-linux-gnu/libcudart.so.12
  echo /var/lib/tcpxo/lib64 > /etc/ld.so.conf.d/tcpxo.conf
  echo /var/lib/tcpxo/plugins >> /etc/ld.so.conf.d/tcpxo.conf
  echo /usr/local/nvidia/lib64 >> /etc/ld.so.conf.d/tcpxo.conf
  ldconfig
  exec ray start --head --node-ip-address=${HEAD_IP} --port=6379 --dashboard-host=0.0.0.0 --num-gpus=8 --block
'"

echo "Starting Worker Node..."
gcloud compute ssh a3m-jawadamin-us-east5-0726-node2 --zone us-east5-a --command "sudo docker run -d --name kimi-ray-worker ${COMMON_DOCKER_ARGS} -lc '
  pip install --quiet ray nvidia-cuda-runtime-cu12
  ln -sf /usr/local/lib/python3.12/dist-packages/nvidia/cuda_runtime/lib/libcudart.so.12 /usr/lib/x86_64-linux-gnu/libcudart.so.12
  echo /var/lib/tcpxo/lib64 > /etc/ld.so.conf.d/tcpxo.conf
  echo /var/lib/tcpxo/plugins >> /etc/ld.so.conf.d/tcpxo.conf
  echo /usr/local/nvidia/lib64 >> /etc/ld.so.conf.d/tcpxo.conf
  ldconfig
  exec ray start --address=${HEAD_IP}:6379 --node-ip-address=${WORKER_IP} --num-gpus=8 --block
'"

sleep 15
gcloud compute ssh a3m-jawadamin-us-east5-0726 --zone us-east5-a --command "sudo docker exec kimi-ray-head ray status > /tmp/ray_status.txt || true; cat /tmp/ray_status.txt"
echo "Ray cluster is initialized! Head over to step 4 to trigger the vLLM engine via the newly decoupled start script."
