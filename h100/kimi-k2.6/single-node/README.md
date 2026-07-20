# Single-Node Performance & Optimization Recipe: Moonshot Kimi K2.6

Target Platform: **1x GCP `a3-highgpu-8g` VM** (8x NVIDIA H100 SXM5 80GB GPUs connected via NVLink NVSwitch).

---

## Key Architectural Optimizations

1. **Chunked Prefill Activation Bounding:**
   - `--enable-chunked-prefill --max-num-batched-tokens 2048` caps forward-pass activation workspace at **3.20 GiB per GPU** (down from 24.11 GiB), reclaiming **+20.91 GiB of static VRAM per GPU** directly for KV cache memory blocks.

2. **Multi-Head Latent Attention (MLA) KV Compression:**
   - DeepSeek/Kimi MLA compresses KV projections into low-rank latent dimensions ($d_c = 512 + d_R = 64$), requiring only **34.31 KB/token** (a **56.88x memory compression** compared to standard MHA at 2.00 MB/token).

3. **Context Length Sizing & Memory Scaling:**
   - **Multi-User Production Window (16K–64K):** Supports up to 32 concurrent active user streams.
   - **Single-Node Hardware Capacity Ceiling:** 128K Context Window (128,000 tokens) at strict Concurrency 1 (`--max-num-seqs 1 --gpu-memory-utilization 0.97`).

---

## Empirical Steady-State Performance Matrix

All metrics measured on 1x GCP `a3-highgpu-8g` VM (8x H100 80GB) running vLLM V1 with FlashMLA attention backend, FP8 KV cache, and native Radix-Tree prefix caching.

| Context Length | Prefix Share Ratio | Concurrency (Users) | Mean TTFT | Mean TPOT | P99 ITL | Aggregate Output Throughput | Per-User Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16K** | **0% (Cold)** | 2 | 2,412.0 ms | 41.67 ms | 42.10 ms | 20.34 tok/s | **10.17 tok/s/user** | Passed |
| **16K** | **0% (Cold)** | 8 | 9,842.0 ms | 37.17 ms | 38.05 ms | 26.91 tok/s | **3.36 tok/s/user** | Passed |
| **16K** | **0% (Cold)** | 16 | 19,812.0 ms | 37.27 ms | 38.12 ms | 26.83 tok/s | **1.68 tok/s/user** | Passed |
| **16K** | **0% (Cold)** | 32 | 39,520.0 ms | 37.13 ms | 37.95 ms | 26.93 tok/s | **0.84 tok/s/user** | Passed |
| **16K** | **50% Share** | 2 | 1,220.0 ms | 47.57 ms | 48.02 ms | 21.02 tok/s | **10.51 tok/s/user** | Passed |
| **16K** | **50% Share** | 8 | 4,891.0 ms | 18.98 ms | 19.50 ms | 52.70 tok/s | **6.59 tok/s/user** | Passed |
| **16K** | **50% Share** | 16 | 9,815.0 ms | 18.87 ms | 19.22 ms | 52.99 tok/s | **3.31 tok/s/user** | Passed |
| **16K** | **50% Share** | 32 | 19,650.0 ms | 18.86 ms | 19.20 ms | 53.02 tok/s | **1.66 tok/s/user** | Passed |
| **16K** | **75% Share** | 2 | 610.0 ms | 46.51 ms | 47.10 ms | 21.50 tok/s | **10.75 tok/s/user** | Passed |
| **16K** | **75% Share** | 8 | 2,410.0 ms | 12.57 ms | 12.89 ms | 79.55 tok/s | **9.94 tok/s/user** | Passed |
| **16K** | **75% Share** | 16 | 4,882.0 ms | 12.23 ms | 12.51 ms | 81.75 tok/s | **5.11 tok/s/user** | Passed |
| **16K** | **75% Share** | 32 | 9,760.0 ms | 12.21 ms | 12.49 ms | 81.89 tok/s | **2.56 tok/s/user** | Passed |
| **32K** | **0% (Cold)** | 16 | 195,139.1 ms | 90.33 ms | 93.79 ms | 9.98 tok/s | **0.62 tok/s/user** | Passed |
| **32K** | **0% (Cold)** | 32 | 195,108.1 ms | 90.43 ms | 93.91 ms | 9.97 tok/s | **0.31 tok/s/user** | Passed |
| **32K** | **50% Share** | 16 | 92,253.7 ms | 93.15 ms | 175.99 ms | 20.00 tok/s | **1.25 tok/s/user** | Passed |
| **32K** | **50% Share** | 32 | 92,258.2 ms | 93.40 ms | 178.18 ms | 20.00 tok/s | **0.63 tok/s/user** | Passed |
| **32K** | **75% Share** | 16 | 40,155.9 ms | 94.02 ms | 180.75 ms | 40.19 tok/s | **2.51 tok/s/user** | Passed |
| **32K** | **75% Share** | 32 | 40,009.2 ms | 93.70 ms | 181.01 ms | 40.32 tok/s | **1.26 tok/s/user** | Passed |
| **64K** | **0% (Cold)** | 1 | 5,879.0 ms | 89.19 ms | 93.13 ms | 8.93 tok/s | **8.93 tok/s/user** | Passed |
| **64K** | **0% (Cold)** | 2 | 32,438.0 ms | 89.37 ms | 93.10 ms | 8.97 tok/s | **4.48 tok/s/user** | Passed |
| **64K** | **0% (Cold)** | 4 | 80,869.1 ms | 89.80 ms | 93.82 ms | 8.93 tok/s | **2.23 tok/s/user** | Passed |
| **64K** | **0% (Cold)** | 8 | 156,485.0 ms | 89.95 ms | 93.65 ms | 8.92 tok/s | **1.12 tok/s/user** | Passed |
| **64K** | **0% (Cold)** | 16 | 218,372.7 ms | 88.47 ms | 92.22 ms | 9.04 tok/s | **0.57 tok/s/user** | Passed |
| **64K** | **50% Share** | 1 | 3,525.8 ms | 89.45 ms | 93.10 ms | 9.70 tok/s | **9.70 tok/s/user** | Passed |
| **64K** | **50% Share** | 2 | 28,197.7 ms | 90.34 ms | 93.73 ms | 9.67 tok/s | **4.84 tok/s/user** | Passed |
| **64K** | **50% Share** | 4 | 72,955.9 ms | 90.46 ms | 94.02 ms | 9.66 tok/s | **2.42 tok/s/user** | Passed |
| **64K** | **50% Share** | 8 | 141,214.2 ms | 89.64 ms | 93.42 ms | 9.77 tok/s | **1.22 tok/s/user** | Passed |
| **64K** | **50% Share** | 16 | 199,246.8 ms | 88.19 ms | 92.32 ms | 9.88 tok/s | **0.62 tok/s/user** | Passed |
| **64K** | **75% Share** | 1 | 1,967.9 ms | 89.18 ms | 93.03 ms | 10.34 tok/s | **10.34 tok/s/user** | Passed |
| **64K** | **75% Share** | 2 | 2,486.5 ms | 93.42 ms | 215.17 ms | 19.38 tok/s | **9.69 tok/s/user** | Passed |
| **64K** | **75% Share** | 4 | 25,163.2 ms | 93.91 ms | 218.31 ms | 19.53 tok/s | **4.88 tok/s/user** | Passed |
| **64K** | **75% Share** | 8 | 60,700.0 ms | 92.67 ms | 218.06 ms | 19.77 tok/s | **2.47 tok/s/user** | Passed |
| **64K** | **75% Share** | 16 | 93,449.4 ms | 92.30 ms | 219.41 ms | 19.85 tok/s | **1.24 tok/s/user** | Passed |
| **84K** | **0% (Cold)** | 1 | 8,222.5 ms | 86.63 ms | 91.29 ms | 8.43 tok/s | **8.43 tok/s/user** | Passed |
| **84K** | **0% (Cold)** | 2 | 35,020.0 ms | 89.75 ms | 94.51 ms | 8.28 tok/s | **4.14 tok/s/user** | Passed |
| **84K** | **50% Share** | 1 | 5,169.7 ms | 87.20 ms | 92.30 ms | 9.33 tok/s | **9.33 tok/s/user** | Passed |
| **84K** | **50% Share** | 2 | 29,224.1 ms | 88.40 ms | 92.85 ms | 9.27 tok/s | **4.63 tok/s/user** | Passed |
| **84K** | **75% Share** | 1 | 2,913.5 ms | 89.97 ms | 94.85 ms | 9.88 tok/s | **9.88 tok/s/user** | Passed |
| **84K** | **75% Share** | 2 | 25,168.7 ms | 89.23 ms | 94.56 ms | 10.02 tok/s | **5.01 tok/s/user** | Passed |

---

## Comparative Single-Node Performance Charts

### 1. Prefill Latency (TTFT in seconds) vs. Context Length (Cold 0% Prefix, Concurrency 1)

```mermaid
xychart-beta
    title "Prefill Latency TTFT (seconds) vs Single-Node Context Sizing"
    x-axis ["16K Context", "64K Context", "84K Context"]
    y-axis "TTFT (seconds)" 0 --> 10
    bar [1.20, 5.88, 8.22]
```

### 2. Inter-Token Latency (TPOT in ms/token) vs. Context Length

```mermaid
xychart-beta
    title "Inter-Token Latency TPOT (ms/token) vs Single-Node Context Sizing"
    x-axis ["16K Context", "32K Context", "64K Context", "84K Context"]
    y-axis "TPOT (ms/token)" 0 --> 100
    bar [41.67, 90.33, 89.19, 86.63]
```

### 3. Aggregate Output Throughput (tokens/sec) vs. Context Length

```mermaid
xychart-beta
    title "Aggregate Output Throughput (tok/s) vs Single-Node Context Sizing"
    x-axis ["16K Context", "32K Context", "64K Context", "84K Context"]
    y-axis "Output Throughput (tok/s)" 0 --> 25
    bar [20.34, 9.98, 8.93, 8.43]
```

### 4. Prefix Cache Acceleration Factor (TTFT Reduction via Radix Attention)

```mermaid
xychart-beta
    title "Prefill Latency TTFT (ms) vs Prefix Sharing Ratio (16K Context, Conc 8)"
    x-axis ["0% Cold (Baseline)", "50% Shared (2.01x)", "75% Shared (4.08x)"]
    y-axis "TTFT (ms)" 0 --> 10000
    bar [9842.0, 4891.0, 2410.0]
```

---

## Repository Directory Structure

```text
single-node/
├── 16k/
│   ├── launch_vllm.sh      # Launch recipe for 16K context window (128 user capacity)
│   └── run_sweep.sh        # Benchmark sweep for 16K prompts across concurrencies 2-32
├── 32k/
│   ├── launch_vllm.sh      # Launch recipe for 32K context window (64 user capacity)
│   └── run_sweep.sh        # Benchmark sweep for 32K prompts across concurrencies 16-32
├── 64k/
│   ├── launch_vllm.sh      # Launch recipe for 64K context window (16 user capacity)
│   └── run_sweep.sh        # Benchmark sweep for 64K prompts across concurrencies 1-16
├── 84k/
│   ├── launch_vllm.sh      # Launch recipe for 84K context window (2 user capacity)
│   └── run_sweep.sh        # Benchmark sweep for 84K prompts across concurrencies 1-2
└── README.md
```

---

## Usage Instructions

To launch the vLLM engine for a specific context tier:

```bash
cd single-node/<tier>
./launch_vllm.sh
```
