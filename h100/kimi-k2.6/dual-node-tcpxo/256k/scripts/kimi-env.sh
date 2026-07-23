export NCCL_NET_GDR_LEVEL=PIX
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
if [ ! -f /usr/bin/python3.real ]; then mv /usr/bin/python3 /usr/bin/python3.real; fi
cat << 'EOSWrapper' > /usr/bin/python3
#!/bin/bash
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=FLASHINFER
exec /usr/bin/python3.real "$@"
EOSWrapper
chmod +x /usr/bin/python3
export LD_LIBRARY_PATH=/var/lib/tcpxo/lib64:/var/lib/tcpxo/plugins:${LD_LIBRARY_PATH:-}
export NCCL_SOCKET_IFNAME=enp0s12
export NCCL_FASTRAK_CTRL_DEV=enp0s12
export NCCL_FASTRAK_IFNAME=enp6s0f0,enp7s0f0,enp13s0f0,enp14s0f0,enp134s0f0,enp135s0f0,enp141s0f0,enp142s0f0
export NCCL_CROSS_NIC=0
export NCCL_PROTO=Simple
export NCCL_MIN_NCHANNELS=4
export NCCL_NVLSTREE_MAX_CHUNKSIZE=131072
export NCCL_P2P_NET_CHUNKSIZE=524288
export NCCL_P2P_PCI_CHUNKSIZE=524288
export NCCL_P2P_NVL_CHUNKSIZE=1048576
export NCCL_FASTRAK_NUM_FLOWS=2
export NCCL_FASTRAK_USE_SNAP=1
export NCCL_FASTRAK_ENABLE_CONTROL_CHANNEL=0
export NCCL_BUFFSIZE=8388608
export NCCL_NET_GDR_LEVEL=PIX
export NCCL_FASTRAK_ENABLE_HOTPATH_LOGGING=0
export NCCL_SHIMNET_SHIM_LAYERS=UNUSED
export NCCL_TUNER_CONFIG_PATH=/var/lib/tcpxo/lib64/a3plus_tuner_config.textproto
export NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE=/var/lib/tcpxo/lib64/a3plus_guest_config.textproto
export NCCL_FASTRAK_PLUGIN_ACCEPT_TIMEOUT_MS=600000
