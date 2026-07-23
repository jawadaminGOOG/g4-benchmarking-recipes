#!/bin/bash
set -e
sudo apt-mark unhold nccl-gib nccl-gib-plugins 2>/dev/null || true
sudo apt-get remove --purge -y nccl-gib nccl-gib-plugins 2>/dev/null || true
sudo rm -rf /usr/local/gib

sudo docker stop rxdm 2>/dev/null || true
sudo docker rm rxdm 2>/dev/null || true
sudo docker run --rm -d --name rxdm \
    --network=host  --cap-add=NET_ADMIN  \
    --gpus all \
    --privileged \
    --pid=host \
    --shm-size=8g \
    --device /dev/dmabuf_import_helper:/dev/dmabuf_import_helper \
    --volume /var/lib/tcpxo:/var/lib/tcpxo \
    --volume /run/tcpxo:/run/tcpxo \
    us-docker.pkg.dev/gce-ai-infra/gpudirect-tcpxo/tcpgpudmarxd-dev:v1.0.21 \
    --num_hops=2 --num_nics=8

sleep 10
sudo docker logs rxdm

sudo mkdir -p /var/lib/tcpxo
sudo docker run --pull=always --rm --privileged \
    --network=host --cap-add=NET_ADMIN \
    --volume /var/lib:/var/lib \
    us-docker.pkg.dev/gce-ai-infra/gpudirect-tcpxo/nccl-plugin-gpudirecttcpx-dev:v1.0.15 install --install-nccl

sudo mount --bind /var/lib/tcpxo /var/lib/tcpxo || true
sudo mount -o remount,exec /var/lib/tcpxo || true

ls -l /var/lib/tcpxo/lib64
