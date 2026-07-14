# Kimi K2.6 Benchmarking Recipe (8x NVIDIA H100 80GB) — Kickoff

> **Document Status: EXPERIMENT KICKOFF / IN PROGRESS**  
> Active experiment branch for serving and benchmarking **Moonshot Kimi K2.6 (1.04T MoE)** on a single GCP `a3-highgpu-8g` node equipped with **8x NVIDIA H100 SXM5 80GB GPUs** using reservation `pm-h100s-auto`.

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

---

## 2. Serving Engine Deployment (`launch_vllm.sh`)

Launch the containerized vLLM engine:
```bash
./launch_vllm.sh
```

---

## 3. Automated Experiment Kickoff & Execution

On the target VM, launch the automated sweep runner across all 12 context and prefix caching configurations:

```bash
./run_sweep.sh
```

---

## 4. Benchmark Result Log Matrix

Results will be automatically populated into `benchmark_results_*/sweep_summary.csv`.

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
