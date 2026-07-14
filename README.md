# GPU Model Hardware Benchmarking Recipes

This repository contains reproducible hardware benchmarking recipes and execution manifests for evaluating Large Language Models (LLMs) on high-performance GPU hardware (NVIDIA H100, NVIDIA G4/L4).

## Repository Architecture

```
.
├── README.md
├── g4/                      # NVIDIA G4 / L4 GPU Benchmark Recipes
│   └── README.md
└── h100/                    # NVIDIA H100 SXM5 80GB Benchmark Recipes
    ├── README.md
    └── kimi-k2.6/           # Kimi K2.6 MoE Benchmark Recipe (8x H100)
        ├── README.md
        └── launch_vllm.sh
```

## Matrix of Supported Models & Hardware

| Model | Chip Architecture | Node Topology | Context Target | Serving Engine | Status |
|---|---|---|---|---|---|
| **Moonshot Kimi K2.6** | NVIDIA H100 80GB | 1 Node (8x H100) | 250k - 1M Tokens | vLLM + MLA + FP8 | Ready |
| **GLM-5.2** | NVIDIA H100 80GB | 1 Node (8x H100) | 128k - 512k Tokens | vLLM / TensorRT-LLM | Planned |
| **Kimi K2.6 / GLM-5.2** | NVIDIA G4 (L4) | Multi-Node | Standard Context | vLLM | Planned |

---
*Maintained for GPU Hardware Benchmarking Suite.*
