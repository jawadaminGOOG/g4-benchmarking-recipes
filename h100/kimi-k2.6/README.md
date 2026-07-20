# Moonshot Kimi K2.6 Benchmarking Recipes & Performance Suite

This repository contains production-grade benchmarking recipes, deployment manifests, empirical performance metrics, and comparative cross-context analyses for serving **Moonshot Kimi K2.6 (671B MoE FP8)** on GCP `a3-highgpu-8g` compute instances (NVIDIA H100 SXM5 80GB GPUs).

---

## Summary of Completed Experiments

### 1. Single-Node Serving (8x H100 80GB GPUs, TP=8)
- **Context Window Ceiling:** **16,384 Tokens (16K Context)** to **84,000 Tokens (84K Context)**
- **Key Empirical Results:**
  - **Generation Latency (TPOT):** Cut from **91.27 ms down to 41.52 ms (2.2x Speedup)**.
  - **Prefix Cache Speedup:** Reusing 75% cached prefix reduced TTFT from **14.5s down to 563ms (25.7x Speedup)**.
- **Recipe Directory:** [`single-node/16k/`](./single-node/16k/) | [Read Single-Node Blueprint](./single-node/README.md)

---

### 2. Dual-Node Context Extension (16x H100 80GB GPUs, TP=16 / TP=8 PP=2)
- **Context Window Ceiling:** **262,144 Tokens (256K)**, **524,288 Tokens (512K)**, & **1,048,576 Tokens (1M Context Window)**
- **Completed 256K Benchmark Matrix Comparison:**
  - **Standard Pipeline Parallel ($TP=8, PP=2$):** Delivered **37.1% faster prefill** (50.5s vs 80.5s TTFT) and up to **8.78 tok/s** peak cluster throughput under concurrency load.
  - **EAGLE-3 Speculative ($TP=16, PP=1$):** Delivered **29.3% faster generation** (136.58 ms vs 193.16 ms TPOT) at Concurrency 1 with **~2.09 tokens accepted per step**.
- **Completed 512K YaRN Benchmark Matrix Comparison:**
  - **Standard Pipeline Parallel ($TP=8, PP=2$):** Delivered **1.84x faster prefill** (98.0s vs 180.2s TTFT at Conc 1; 146.4s vs 223.0s TTFT at Conc 2) by eliminating inter-node cross-host AllReduce communication overhead.
  - **EAGLE-3 Speculative ($TP=16, PP=1$):** Achieved **136.91 ms** TPOT at Concurrency 1; unaligned YaRN factor 128.0 on target model defaults speculative draft acceptance to 1.00 token/step.
- **Completed 1M YaRN Benchmark Matrix Comparison:**
  - **Standard Pipeline Parallel ($TP=8, PP=2$):** Successfully processed **1,040,000 input tokens in 319.8s (5.3 minutes)** at Concurrency 1 with **366.65 ms** generation latency. 75% prefix sharing reduced 1M TTFT to **168.7s (1.90x prefill speedup)**.
- **Recipe Directory:** [`dual-node/256k/`](./dual-node/256k/), [`dual-node/512k/`](./dual-node/512k/), & [`dual-node/1m/`](./dual-node/1m/) | [Read Dual-Node Blueprint](./dual-node/README.md)

---

## Subdirectory Navigation

| Folder | Nodes | GPUs | Context Ceiling | Parallelism Topology | Primary Feature |
| :--- | :---: | :---: | :---: | :---: | :--- |
| [`single-node/16k/`](./single-node/16k/) | 1 | 8x H100 | **16,384 Tokens** | TP=8 | Single-Node EAGLE-3 Speculative Decoding |
| [`dual-node/256k/`](./dual-node/256k/) | 2 | 16x H100 | **262,144 Tokens** | TP=16, PP=1 / TP=8, PP=2 | Full 256K Context Serving & Speculative Sweep |
| [`dual-node/512k/`](./dual-node/512k/) | 2 | 16x H100 | **524,288 Tokens** | TP=16, PP=1 / TP=8, PP=2 | 512K YaRN Factor 128.0 Extended Serving & Sweep |
| [`dual-node/1m/`](./dual-node/1m/) | 2 | 16x H100 | **1,048,576 Tokens** | TP=8, PP=2 | 1M YaRN Factor 256.0 Extended Serving & Sweep |
