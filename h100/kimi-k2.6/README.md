# Kimi K2.6 Benchmarking Recipe & Proposed Execution Plan (8x NVIDIA H100 80GB)

> **Document Status: PROPOSED BENCHMARKING PLAN**  
> This recipe outlines the theoretical sizing, serving topology, and `vllm bench serve` matrix planned for **Moonshot Kimi K2.6 (1.04T MoE)** on a single GCP `a3-highgpu-8g` node equipped with **8x NVIDIA H100 SXM5 80GB GPUs** using reservation `pm-h100s-auto`.

---

## 1. Theoretical Sizing & Feasibility Forecast

### Model Overview
* **Model ID**: `moonshotai/Kimi-K2.6`
* **Architecture**: Sparse Mixture-of-Experts (MoE) with **Multi-Head Latent Attention (MLA)** + MoonViT-3D vision encoder.
* **Parameters**: 1.04 Trillion total parameters (32B active parameters per forward pass).
* **Native Quantization**: Native INT4 (Quantization-Aware Training for MoE experts) + BF16 non-MoE shared parameters.
* **Context Window**: 256K native context length (extensible up to 1M via YaRN / chunked prefill).

### GPU Memory Breakdown (8x H100 80GB = 640 GB VRAM total)
| Resource Component | Calculation / Formula | VRAM Footprint |
|---|---|---|
| **Model Weights (INT4 MoE + BF16 dense)** | 1.04T INT4 + shared weights | **~595 GB** |
| **CUDA Kernels & vLLM Overhead** | Overhead per GPU | **~10 GB** |
| **Available VRAM for KV Cache & Activations** | $640\text{ GB} - 595\text{ GB} - 10\text{ GB}$ | **~35 - 45 GB total** (~4.5 - 5.6 GB per GPU) |

### KV Cache Memory Footprint with MLA & FP8 (`--kv-cache-dtype fp8`)
Multi-Head Latent Attention (MLA) compresses key-value vectors into a low-rank latent representation $d_c = 512$:
$$\text{Memory per token per layer (FP8)} = d_c \times 1\text{ byte} = 512\text{ bytes}$$
$$\text{Total KV Cache per token (61 layers)} = 61 \times 512\text{ bytes} = 31,232\text{ bytes} \approx 31.2\text{ KB/token}$$

### Context Capacity Forecast
$$\text{Max KV Tokens Capacity} = \frac{45 \times 10^9\text{ bytes}}{31,232\text{ bytes/token}} \approx \mathbf{1,440,000\text{ tokens across the node}}$$

> **Key takeaway:** On 8x H100 80GB GPUs, Kimi K2.6 FP8 KV cache can hold up to **~1.44 million context tokens simultaneously**, making 250k to 1M input token processing fully feasible on a single node.

---

## 2. Proposed Serving Engine Deployment (`launch_vllm.sh`)

Launch the containerized vLLM engine:
```bash
./launch_vllm.sh
```

Key flags for maximum throughput & memory efficiency:
- `--tensor-parallel-size 8`: Shards across 8 H100 SXM5 GPUs.
- `--kv-cache-dtype fp8`: 50% memory compression for KV cache.
- `--enable-prefix-caching`: Enables KV cache sharing across agentic multi-turn turns.
- `--speculative-config '{"method":"eagle3","model":"lightseekorg/kimi-k2.6-eagle3","num_speculative_tokens":3}'`: EAGLE-3 speculative decoding for +60-90% generation throughput.

---

## 3. Proposed Benchmark Matrix: Context (250K-1M) & Prefix Ratio (60%-90%)

We sweep context length from **250K to 1M in 250K steps** and prefix cache ratios from **60% to 90%** (simulating varying prefix reuse levels in agentic tool-calling workflows). All runs fix generation length at 2,048 tokens.

### Sweep Command Generation Matrix

```bash
# Common Parameters
MODEL_ARG="--backend openai-chat --model moonshotai/Kimi-K2.6 --served-model-name kimi-k2.6 --dataset-name random --endpoint /v1/chat/completions --random-output-len 2048"

# ------------------------------------------------------------------------------
# 1. 250,000 Input Tokens (250K Context)
# ------------------------------------------------------------------------------
# 250K @ 60% Prefix Cache Ratio (150K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 250000 --prefix-len 150000 --num-prompts 32 --max-concurrency 8

# 250K @ 75% Prefix Cache Ratio (187.5K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 250000 --prefix-len 187500 --num-prompts 32 --max-concurrency 8

# 250K @ 90% Prefix Cache Ratio (225K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 250000 --prefix-len 225000 --num-prompts 32 --max-concurrency 8

# ------------------------------------------------------------------------------
# 2. 500,000 Input Tokens (500K Context)
# ------------------------------------------------------------------------------
# 500K @ 60% Prefix Cache Ratio (300K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 500000 --prefix-len 300000 --num-prompts 16 --max-concurrency 4

# 500K @ 75% Prefix Cache Ratio (375K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 500000 --prefix-len 375000 --num-prompts 16 --max-concurrency 4

# 500K @ 90% Prefix Cache Ratio (450K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 500000 --prefix-len 450000 --num-prompts 16 --max-concurrency 4

# ------------------------------------------------------------------------------
# 3. 750,000 Input Tokens (750K Context)
# ------------------------------------------------------------------------------
# 750K @ 60% Prefix Cache Ratio (450K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 750000 --prefix-len 450000 --num-prompts 12 --max-concurrency 3

# 750K @ 75% Prefix Cache Ratio (562.5K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 750000 --prefix-len 562500 --num-prompts 12 --max-concurrency 3

# 750K @ 90% Prefix Cache Ratio (675K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 750000 --prefix-len 675000 --num-prompts 12 --max-concurrency 3

# ------------------------------------------------------------------------------
# 4. 1,000,000 Input Tokens (1M Context)
# ------------------------------------------------------------------------------
# 1M @ 60% Prefix Cache Ratio (600K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 1000000 --prefix-len 600000 --num-prompts 8 --max-concurrency 2

# 1M @ 75% Prefix Cache Ratio (750K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 1000000 --prefix-len 750000 --num-prompts 8 --max-concurrency 2

# 1M @ 90% Prefix Cache Ratio (900K prefix tokens)
vllm bench serve $MODEL_ARG --random-input-len 1000000 --prefix-len 900000 --num-prompts 8 --max-concurrency 2
```

---

## 4. Benchmark Result Collection Template

| Total Input Tokens | Prefix Share Ratio | Prefix Tokens | Dynamic Input Tokens | TTFT Mean (ms) | TTFT P99 (ms) | Output TPS/user | Total System TPS |
|---|---|---|---|---|---|---|---|
| **250,000** | 60% | 150,000 | 100,000 | | | | |
| **250,000** | 75% | 187,500 | 62,500 | | | | |
| **250,000** | 90% | 225,000 | 25,000 | | | | |
| **500,000** | 60% | 300,000 | 200,000 | | | | |
| **500,000** | 75% | 375,000 | 125,000 | | | | |
| **500,000** | 90% | 450,000 | 50,000 | | | | |
| **750,000** | 60% | 450,000 | 300,000 | | | | |
| **750,000** | 75% | 562,500 | 187,500 | | | | |
| **750,000** | 90% | 675,000 | 75,000 | | | | |
| **1,000,000** | 60% | 600,000 | 400,000 | | | | |
| **1,000,000** | 75% | 750,000 | 250,000 | | | | |
| **1,000,000** | 90% | 900,000 | 100,000 | | | | |
