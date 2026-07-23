# GPUDirect-TCPXO Benchmarks on A3 Mega (H100) — Kimi-k2.6

End-to-end guide and benchmark results for natively running large context windows of **moonshotai/Kimi-k2.6** over GCP **A3 Mega** instances (16x NVIDIA H100 80GB) utilizing the **GPUDirect-TCPXO (FasTrak)** UDS network fabric.

## Results at a Glance

### Kimi-k2.6 (Native 256K Context) — Dual-Node Inference
**Config**: 2 nodes × 8 H100 GPUs (16 total)
- **Parallelism**: TP=16 or (TP=8 + PP=2)
- **Engine**: vLLM with Ray multi-node orchestration
- **Speculative Draft**: EAGLE3 (lightseekorg/kimi-k2.6-eagle3-mla)

#### 256K Context Validation (EAGLE3 Speculation Enabled)
*(Tested with Chunked Prefill & `--max-num-batched-tokens 16384`)*

| Configuration | Concurrency | Mean TTFT | Mean TPOT | P50 TPOT | P99 TPOT | Per-Stream Decode Speed | System Decode Throughput | System Throughput |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Old Baseline (Sockets)** | C=8 | ~360.89s | ~620ms | 609ms | 765ms | ~1.6 tok/s | ~13.1 tok/s | 3.09 tok/s |
| **TCPXO + TP8 + EAGLE (Unoptimized)** | C=8 | ~458.83s | ~248ms | 146ms | 787ms | ~6.8 tok/s | ~54.7 tok/s | 17.10 tok/s | 
| **TCPXO + TP8 + EAGLE (Optimized 16K Prefill)** | C=8 | **~396.18s** | **~245ms** | **146ms** | 3659ms | **~6.8 tok/s** | **~54.7 tok/s** | **17.74 tok/s** |

> **Analysis**: Leveraging GPUDirect-TCPXO combined with EAGLE speculative drafting slashes P50 generation latency from ~600ms down to ~146ms per iteration. Using `16384` batched prefill token sizes strictly drops TTFT boundaries by ~60s across dual nodes.

#### 512K Context Scaling (YaRN factor: 128.0)

| Configuration | Concurrency | Mean TTFT | Mean TPOT | P50 TPOT | P99 TPOT | Per-Stream Decode Speed | System Decode Throughput | System Throughput |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Baseline (TP=8, PP=2)** | C=2 | ~223.0s | ~640ms | 630ms | 913ms | ~1.6 tok/s | ~3.2 tok/s | 1.83 tok/s |
| **TCPXO + EAGLE3 + YaRN** | C=4 | ~499.5s | ~4200ms | 123ms | 136ms | ~8.1 tok/s | ~32.4 tok/s | 1.56 tok/s | 
| **TCPXO + EAGLE3 + YaRN** | C=8 | ~692.0s | **>4500ms** | **127ms** | **172ms** | **~7.8 tok/s** | **~62.4 tok/s** | 1.60 tok/s |

#### 1M Context Scaling (YaRN factor: 256.0)

| Context Size | Topology (TP/PP) | EAGLE | Concurrent | Generated Tokens | Throughput (tok/s) | Mean TPOT (ms) | P99 TTFT (s) |
|--------------|------------------|-------|------------|------------------|--------------------|----------------|--------------|
| 1,000,000    | TP=16, PP=1      | No    | 1          | 2000             | 8.32               | ~120ms         | 243.2        |
| 1,000,000    | TP=16, PP=1      | Yes   | 1          | 2000             | 8.00               | ~134ms         | 243.7        |

> **Hardware Context Constraint Resolved**: DeepSeek V2/Kimi K2.6 initially fragments the block allocator table at ~1M tokens (the limits of MLA FlashAttention) when caching the prefill. By lowering the chunked prefill limit `--max-num-batched-tokens` from `16384` to `4096`, the engine fundamentally mitigates the Hopper hardware FP8 maximum allocation bounds. It cleanly processes 950,000 tokens on native TCPXO 16x H100s in just ~243 seconds, achieving rapid generation loops (~120ms/token). Note: while speculative drafting (EAGLE3) mathematically survives the 1M threshold via chunking, its verification bounds fall apart cleanly past 512K. At 1M context, the EAGLE positional embeddings catastrophically mismatch the `YaRN 256.0` scalar, resulting in a strict `0.0` speculative acceptance rate. EAGLE effectively throttles Generation Throughput to 8.0 tok/s due to drafting overhead. Native execution is highly recommended for 1M context!

---

## Prerequisites
- 2x GCP `a3-megagpu-8g` VM instances
- Deep Learning VM Images (DLVM) or Ubuntu 22.04 with NVIDIA drivers pre-configured
- `gcloud` authenticated

## Step-by-Step Setup

### 1. Download the Tensors
Use the central model retrieval logic inside the `/scripts` directory to aggressively chunk-download HF tensors concurrently:
```bash
# Downloads into /mnt/disks/local_nvme/models/
bash scripts/download_models.sh
# Optional: Verify structural integrity after download
python3 scripts/validate_kimi_models.py
```

### 2. Configure the TCPXO NICs (RXU Daemon)
Standard Docker run calls over root (`--gpus all`) on A3 Megas inherently fallback to slow TCP sockets. To bypass this, we use the `rxdm` container to bootstrap the host interfaces:
```bash
# Run on BOTH Head and Worker nodes
bash scripts/setup_tcpxo.sh
```
This isolates the underlying 8 NIC layers and injects the proper FasTrak drivers into `/var/lib/tcpxo/`. 

### 3. Start the Ray Cluster
We manually create the Ray ecosystem while enforcing native TCPXO volume mapping into the containers `/etc/ld.so.conf.d`.
```bash
# Adjust HEAD_IP and WORKER_IP before running
bash {context_size}/scripts/dual_node_tcpxo_cluster.sh
```
> **What this does:**
> - Binds `/var/lib/tcpxo` directly into `kimi-ray-head` and `kimi-ray-worker`.
> - Orchestrates cluster initialization port mappings.

### 4. Launch the vLLM Execution (Engine)
To properly pipe UDS tuners to the PyTorch distributed worker arrays, standard ENV variables must be exposed directly upon VLLM invocation:
```bash
# From within the head node ray container
bash {context_size}/scripts/vllm_eagle3_start.sh
```
> **Memory Allocation Limits:**
> A standard allocation is explicitly bounded at `--gpu-memory-utilization 0.94` across all scales. Extreme context bounds (512K/1M) require strict buffer spacing on the 80GB VRAM to orchestrate KV drafting safely without raising `CUDA_OUT_OF_MEMORY`.

### 5. Benchmark E2E
Use the automated sweeping engine to sequentially query the Ray Head locally via `openai-chat`:
```bash
# Benchmark script automatically scales requests and measures ITL/TTFT
bash {context_size}/scripts/run_tcpxo_sweep.sh
```
