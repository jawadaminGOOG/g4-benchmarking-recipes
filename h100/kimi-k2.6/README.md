# Kimi K2.6 Benchmarking Recipe on 8x NVIDIA H100 80GB (Single-Node)

This recipe provides the deployment configuration, theoretical sizing calculations, and standardized `vllm bench serve` commands for serving **Moonshot Kimi K2.6 (1.04T MoE)** on a single GCP `a3-highgpu-8g` node equipped with **8x NVIDIA H100 SXM5 80GB GPUs** using reservation `pm-h100s-auto`.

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

## 2. Serving Engine Deployment (`launch_vllm.sh`)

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

## 3. Standardized `vllm bench serve` Context Sweep (250K to 1M Tokens)

To benchmark agentic long-context workloads with high prefix cache hit rates (90% prefix cache sharing rate), we execute `vllm bench serve` with `--prefix-len` configured at 90% of the target context length and 2,048 output generation tokens.

### Step 1: Ensure Server is Healthy
```bash
curl http://localhost:8001/v1/models
```

### Step 2: Context Length Sweep Matrix (250K, 500K, 750K, 1M)

#### A. 250,000 Tokens (250K Sweep)
```bash
vllm bench serve \
  --backend openai-chat \
  --model moonshotai/Kimi-K2.6 \
  --served-model-name kimi-k2.6 \
  --dataset-name random \
  --random-input-len 250000 \
  --prefix-len 225000 \
  --random-output-len 2048 \
  --num-prompts 32 \
  --max-concurrency 8 \
  --endpoint /v1/chat/completions
```

#### B. 500,000 Tokens (500K Sweep)
```bash
vllm bench serve \
  --backend openai-chat \
  --model moonshotai/Kimi-K2.6 \
  --served-model-name kimi-k2.6 \
  --dataset-name random \
  --random-input-len 500000 \
  --prefix-len 450000 \
  --random-output-len 2048 \
  --num-prompts 16 \
  --max-concurrency 4 \
  --endpoint /v1/chat/completions
```

#### C. 750,000 Tokens (750K Sweep)
```bash
vllm bench serve \
  --backend openai-chat \
  --model moonshotai/Kimi-K2.6 \
  --served-model-name kimi-k2.6 \
  --dataset-name random \
  --random-input-len 750000 \
  --prefix-len 675000 \
  --random-output-len 2048 \
  --num-prompts 12 \
  --max-concurrency 3 \
  --endpoint /v1/chat/completions
```

#### D. 1,000,000 Tokens (1M Sweep)
```bash
vllm bench serve \
  --backend openai-chat \
  --model moonshotai/Kimi-K2.6 \
  --served-model-name kimi-k2.6 \
  --dataset-name random \
  --random-input-len 1000000 \
  --prefix-len 900000 \
  --random-output-len 2048 \
  --num-prompts 8 \
  --max-concurrency 2 \
  --endpoint /v1/chat/completions
```

---

## 4. Primary Metrics Recorded by `vllm bench serve`

For each context increment sweep, record:
1. **Time To First Token (TTFT)**: Mean and P99 latency (ms). Contrast initial cold prefill vs. prefix-cached warm requests.
2. **Inter-Token Latency (ITL)**: Mean and P99 token emission interval (ms).
3. **Generation Speed**: Effective output tokens per second per user.
4. **Aggregate Throughput**: Total combined input + output system tokens per second across GPUs.
