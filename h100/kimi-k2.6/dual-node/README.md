# Moonshot Kimi K2.6 Dual-Node Extended Context Serving Recipes

This directory contains production-ready deployment manifests, benchmark harnesses, and comparative performance analyses for serving **Moonshot Kimi K2.6 (671B MoE FP8)** across a **Dual-Node 16x NVIDIA H100 80GB GPUs (GCP `a3-highgpu-8g`)** cluster.

---

## Dual-Node 1M Context Window Benchmark Results

- **Model:** `moonshotai/Kimi-K2.6` (671B MoE FP8)
- **RoPE Extension:** YaRN Scaling Factor 256.0 (`--hf-overrides '{"rope_scaling": {"factor": 256.0}}'`)
- **Context Payload:** **1,040,000 Prompt Tokens + 256 Output Tokens** (`--max-model-len 1048576`)
- **Hardware:** 16x H100 SXM5 80GB GPUs across 2 GCP `a3-highgpu-8g` hosts

### Standard Pipeline Parallel Topology (TP=8, PP=2) — Non-Speculative Baseline

| Concurrency | Prefix Sharing Ratio | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | Cluster Output Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.00 (0%)** | `319,790.6 ms` | `389,478.6 ms` | `366.65 ms` | `559.18 ms` | `0.62 tok/s` | Passed |
| **1** | **0.50 (50%)** | `288,826.9 ms` | `392,020.0 ms` | `380.98 ms` | `522.52 ms` | `0.66 tok/s` | Passed |
| **1** | **0.75 (75%)** | `168,666.4 ms` | `251,392.7 ms` | `389.35 ms` | `541.66 ms` | `0.96 tok/s` | Passed |
| **2** | **0.00 (0%)** | `293,337.7 ms` | `758,542.8 ms` | `1,439.82 ms` | `2,331.74 ms` | `0.03 tok/s` | Partial (OOM Peak) |

---

## Dual-Node 512K Context Window Benchmark Comparison

- **Model:** `moonshotai/Kimi-K2.6` (671B MoE FP8)
- **RoPE Extension:** YaRN Scaling Factor 128.0 (`--hf-overrides '{"rope_scaling": {"factor": 128.0}}'`)
- **Context Payload:** **520,000 Prompt Tokens + 256 Output Tokens** (`--max-model-len 524288`)

### 1. Standard Pipeline Parallel Topology (TP=8, PP=2) — Non-Speculative Baseline

| Concurrency | Prefix Sharing Ratio | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | Cluster Output Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.00 (0%)** | `98,045.2 ms` | `113,730.4 ms` | `255.46 ms` | `393.70 ms` | `1.57 tok/s` | Passed |
| **1** | **0.50 (50%)** | `81,581.7 ms` | `114,397.8 ms` | `266.04 ms` | `372.86 ms` | `1.71 tok/s` | Passed |
| **1** | **0.75 (75%)** | `46,074.4 ms` | `67,959.1 ms` | `265.87 ms` | `368.17 ms` | `2.25 tok/s` | Passed |
| **2** | **0.00 (0%)** | `146,422.9 ms` | `218,247.8 ms` | `527.55 ms` | `1,613.09 ms` | `1.77 tok/s` | Passed |
| **2** | **0.50 (50%)** | `106,809.8 ms` | `169,475.0 ms` | `465.75 ms` | `1,564.51 ms` | `2.23 tok/s` | Passed |
| **2** | **0.75 (75%)** | `82,411.4 ms` | `134,307.1 ms` | `443.58 ms` | `1,615.77 ms` | `2.59 tok/s` | Passed |

### 2. EAGLE-3 Speculative Decoding Topology (TP=16, PP=1)

| Concurrency | Prefix Sharing Ratio | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | Acceptance Length | Cluster Output Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.00 (0%)** | `180,197.7 ms` | `182,970.1 ms` | `140.98 ms` | `146.08 ms` | **1.00 tok/step** | `1.19 tok/s` | Passed |
| **1** | **0.50 (50%)** | `120,046.8 ms` | `176,717.6 ms` | `138.23 ms` | `267.68 ms` | **1.00 tok/step** | `1.66 tok/s` | Passed |
| **1** | **0.75 (75%)** | `65,535.6 ms` | `99,313.5 ms` | `136.91 ms` | `272.32 ms` | **1.00 tok/step** | `2.58 tok/s` | Passed |
| **2** | **0.00 (0%)** | `223,024.2 ms` | `347,860.8 ms` | `546.53 ms` | `866.85 ms` | **1.00 tok/step** | `1.38 tok/s` | Passed |
| **2** | **0.50 (50%)** | `166,183.5 ms` | `273,586.8 ms` | `381.50 ms` | `923.26 ms` | **1.00 tok/step** | `1.93 tok/s` | Passed |
| **2** | **0.75 (75%)** | `93,045.1 ms` | `151,160.0 ms` | `267.89 ms` | `900.16 ms` | **1.00 tok/step** | `3.18 tok/s` | Passed |

---

## Dual-Node 256K Context Window Benchmark Comparison

- **Model:** `moonshotai/Kimi-K2.6` (671B MoE FP8)
- **Context Payload:** **260,000 Prompt Tokens + 256 Output Tokens** (`--max-model-len 262144`)

### 1. Standard Pipeline Parallel Topology (TP=8, PP=2) — Non-Speculative Baseline

| Concurrency | Prefix Sharing Ratio | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | Cluster Output Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.00 (0%)** | `50,566.1 ms` | `59,651.8 ms` | `193.16 ms` | `294.57 ms` | `2.57 tok/s` | Passed |
| **1** | **0.50 (50%)** | `35,061.3 ms` | `53,668.4 ms` | `195.81 ms` | `218.90 ms` | `3.01 tok/s` | Passed |
| **1** | **0.75 (75%)** | `19,191.5 ms` | `31,820.5 ms` | `198.45 ms` | `231.95 ms` | `3.67 tok/s` | Passed |
| **2** | **0.00 (0%)** | `55,640.0 ms` | `96,839.4 ms` | `318.21 ms` | `1,141.70 ms` | `3.70 tok/s` | Passed |
| **2** | **0.50 (50%)** | `33,129.5 ms` | `51,621.9 ms` | `296.59 ms` | `1,152.51 ms` | `4.67 tok/s` | Passed |
| **2** | **0.75 (75%)** | `25,837.1 ms` | `48,150.4 ms` | `280.69 ms` | `1,145.37 ms` | `5.23 tok/s` | Passed |
| **4** | **0.00 (0%)** | `90,511.2 ms` | `200,474.9 ms` | `485.26 ms` | `1,232.26 ms` | `4.56 tok/s` | Passed |
| **4** | **0.50 (50%)** | `50,340.6 ms` | `105,174.5 ms` | `418.33 ms` | `1,231.32 ms` | `6.31 tok/s` | Passed |
| **4** | **0.75 (75%)** | `34,789.3 ms` | `73,121.5 ms` | `386.18 ms` | `1,255.68 ms` | `7.52 tok/s` | Passed |
| **8** | **0.00 (0%)** | `204,668.3 ms` | `355,164.5 ms` | `547.64 ms` | `1,262.00 ms` | `4.84 tok/s` | Passed |
| **8** | **0.50 (50%)** | `147,454.0 ms` | `255,468.0 ms` | `637.98 ms` | `1,333.10 ms` | `6.03 tok/s` | Passed |
| **8** | **0.75 (75%)** | `86,253.8 ms` | `132,260.4 ms` | `510.25 ms` | `1,333.70 ms` | `8.78 tok/s` | Passed |

### 2. EAGLE-3 Speculative Decoding Topology (TP=16, PP=1)

| Concurrency | Prefix Sharing Ratio | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | Acceptance Length | Cluster Output Throughput | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **0.00 (0%)** | `80,456.8 ms` | `83,822.9 ms` | `136.58 ms` | `145.80 ms` | **2.07 tok/step** | `2.63 tok/s` | Passed |
| **1** | **0.50 (50%)** | `48,172.0 ms` | `78,601.4 ms` | `144.59 ms` | `160.88 ms` | **1.89 tok/step** | `3.78 tok/s` | Passed |
| **1** | **0.75 (75%)** | `25,402.1 ms` | `41,785.3 ms` | `145.14 ms` | `164.48 ms` | **2.08 tok/step** | `5.92 tok/s` | Passed |
| **2** | **0.00 (0%)** | `96,346.4 ms` | `157,805.5 ms` | `556.63 ms` | `739.44 ms` | **2.13 tok/step** | `3.09 tok/s` | Passed |
| **2** | **0.50 (50%)** | `62,268.4 ms` | `122,004.8 ms` | `362.78 ms` | `785.66 ms` | **2.02 tok/step** | `4.67 tok/s` | Passed |
| **2** | **0.75 (75%)** | `31,340.2 ms` | `64,385.0 ms` | `268.97 ms` | `773.32 ms` | **1.93 tok/step** | `7.50 tok/s` | Passed |
| **4** | **0.00 (0%)** | `224,039.7 ms` | `319,343.5 ms` | `572.89 ms` | `775.52 ms` | **2.03 tok/step** | `3.07 tok/s` | Passed |
| **4** | **0.50 (50%)** | `117,233.0 ms` | `207,289.1 ms` | `589.68 ms` | `804.45 ms` | **2.09 tok/step** | `5.07 tok/s` | Passed |
| **4** | **0.75 (75%)** | `51,425.5 ms` | `108,681.1 ms` | `486.18 ms` | `832.81 ms` | **2.18 tok/step** | `9.04 tok/s` | Passed |
| **8** | **0.00 (0%)** | `360,891.3 ms` | `637,347.0 ms` | `565.04 ms` | `764.70 ms` | **2.03 tok/step** | `3.09 tok/s` | Passed |
| **8** | **0.50 (50%)** | `231,346.3 ms` | `380,084.9 ms` | `586.64 ms` | `813.56 ms` | **2.02 tok/step** | `5.12 tok/s` | Passed |
| **8** | **0.75 (75%)** | `122,917.2 ms` | `200,866.5 ms` | `539.37 ms` | `881.99 ms` | **2.09 tok/step** | `9.26 tok/s` | Passed |

---

## Comprehensive Cross-Context Sizing Analysis (16K to 1M Tokens)

### 1. Key Metrics Across Context Window Sizes (Cold Prefill, Concurrency 1)

| Context Window Ceiling | Hardware Config | Serving Topology | Mean TTFT | Mean TPOT | Cluster Output Throughput | Max Stable Concurrency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16K (16,384)** | 1x Node (8x H100) | TP=8, PP=1 | `2,412.0 ms` | `41.67 ms` | `20.34 tok/s` | 32 Users |
| **256K (262,144)** | 2x Node (16x H100) | TP=8, PP=2 | `50,566.1 ms` | `193.16 ms` | `2.57 tok/s` | 8 Users |
| **256K (262,144)** | 2x Node (16x H100) | TP=16, PP=1 (Spec) | `80,456.8 ms` | `136.58 ms` | `2.63 tok/s` | 8 Users |
| **512K (524,288)** | 2x Node (16x H100) | TP=8, PP=2 | `98,045.2 ms` | `255.46 ms` | `1.57 tok/s` | 2 Users |
| **512K (524,288)** | 2x Node (16x H100) | TP=16, PP=1 (Spec) | `180,197.7 ms` | `140.98 ms` | `1.19 tok/s` | 2 Users |
| **1M (1,048,576)** | 2x Node (16x H100) | TP=8, PP=2 | `319,790.6 ms` | `366.65 ms` | `0.62 tok/s` | 1 User |

---

### 2. Visual Comparative Charts

#### Chart A: Prefill Latency (TTFT in seconds) vs. Context Length (Concurrency 1, Cold 0% Prefix)

```mermaid
xychart-beta
    title "Prefill Latency (TTFT in seconds) vs. Context Length"
    x-axis ["16K (TP8)", "256K (PP2)", "256K (TP16)", "512K (PP2)", "512K (TP16)", "1M (PP2)"]
    y-axis "TTFT (seconds)" 0 --> 350
    bar [2.41, 50.57, 80.46, 98.05, 180.20, 319.79]
```

#### Chart B: Inter-Token Latency (TPOT in ms/token) vs. Context Length (Concurrency 1)

```mermaid
xychart-beta
    title "Inter-Token Latency (TPOT in ms/token) vs. Context Length"
    x-axis ["16K (TP8)", "256K (TP16)", "256K (PP2)", "512K (TP16)", "512K (PP2)", "1M (PP2)"]
    y-axis "TPOT (ms/token)" 0 --> 400
    bar [41.67, 136.58, 193.16, 140.98, 255.46, 366.65]
```

#### Chart C: Cluster Output Throughput (tokens/sec) vs. Context Length (Concurrency 1)

```mermaid
xychart-beta
    title "Cluster Output Throughput (tok/s) vs. Context Length"
    x-axis ["16K (TP8)", "256K (TP16)", "256K (PP2)", "512K (PP2)", "512K (TP16)", "1M (PP2)"]
    y-axis "Output Throughput (tok/s)" 0 --> 25
    bar [20.34, 2.63, 2.57, 1.57, 1.19, 0.62]
```

#### Chart D: Speculative Decoding (TP=16 EAGLE-3) vs. Non-Speculative (TP=8 PP=2 Baseline) — TPOT Generation Speedup

```mermaid
xychart-beta
    title "Generation Latency TPOT (ms/token): Speculative (TP16) vs Baseline (TP8 PP2)"
    x-axis ["256K (Spec TP16)", "256K (Base PP2)", "512K (Spec TP16)", "512K (Base PP2)"]
    y-axis "TPOT (ms/token)" 0 --> 300
    bar [136.58, 193.16, 140.98, 255.46]
```

#### Chart E: Pipeline Parallelism (TP=8 PP=2) vs. Pure Tensor Parallelism (TP=16 PP=1) — Prefill Latency TTFT Speedup

```mermaid
xychart-beta
    title "Prefill Latency TTFT (seconds): Pipeline Parallel (TP8 PP2) vs Pure Tensor Parallel (TP16)"
    x-axis ["256K (PP2)", "256K (TP16)", "512K (PP2)", "512K (TP16)"]
    y-axis "TTFT (seconds)" 0 --> 200
    bar [50.57, 80.46, 98.05, 180.20]
```

---

### 3. Structural Comparison Matrix

| Sizing Dimension | Single-Node (16K Context) | Dual-Node (256K Context) | Dual-Node (512K Context) | Dual-Node (1M Context) |
| :--- | :---: | :---: | :---: | :---: |
| **Active GPUs** | 8x H100 80GB | 16x H100 80GB | 16x H100 80GB | 16x H100 80GB |
| **Optimal Topology** | TP=8, PP=1 | TP=8, PP=2 (Prefill) / TP=16 (Gen) | TP=8, PP=2 | TP=8, PP=2 |
| **Max Concurrent Users** | 32 Streams | 8 Streams | 2 Streams | 1 Stream |
| **RoPE Extension Type** | Native Base | Native YaRN (64.0) | Extended YaRN (128.0) | Extended YaRN (256.0) |
| **Speculative Acceptance** | 2.01 tokens/step | 2.09 tokens/step | 1.00 token/step | N/A |
| **KV Cache Memory Footprint** | ~1.12 GiB / stream | ~18.2 GiB / stream | ~36.4 GiB / stream | ~72.8 GiB / stream |
| **Primary Bottleneck** | Compute Bound | Inter-Node AllReduce | Inter-Node AllReduce | Peak Activation VRAM |

---

## Subdirectory & Deployment Structure

| Subfolder | Context Ceiling | RoPE Scaling | Launch Script | Benchmark Harness |
| :--- | :---: | :---: | :---: | :---: |
| [`256k/`](./256k/) | **262,144 Tokens** | Native YaRN (64.0) | [`256k/launch_vllm_pp2.sh`](./256k/launch_vllm_pp2.sh) | [`run_sweep.sh`](./256k/run_sweep.sh) |
| [`512k/`](./512k/) | **524,288 Tokens** | Extended YaRN (128.0) | [`512k/launch_vllm_pp2.sh`](./512k/launch_vllm_pp2.sh) | [`run_sweep.sh`](./512k/run_sweep.sh) |
| [`1m/`](./1m/) | **1,048,576 Tokens** | Extended YaRN (256.0) | [`1m/launch_vllm_pp2.sh`](./1m/launch_vllm_pp2.sh) | [`run_sweep.sh`](./1m/run_sweep.sh) |
