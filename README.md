# GPU Model Hardware Benchmarking Recipes (Benchmarking Plan)

This repository contains reproducible hardware benchmarking plans, theoretical sizing proposals, and execution manifests for evaluating Large Language Models (LLMs) on high-performance GPU hardware (NVIDIA H100, NVIDIA G4/L4).

> [!NOTE]
> All specifications, parameters, and execution matrices in the `main` branch represent **Proposed Sizing Plans and Benchmark Frameworks** prior to live VM deployment and data collection.

## Repository Architecture

```
.
├── README.md                # Benchmarking Overview & Plan Index
├── g4/                      # NVIDIA G4 / L4 GPU Benchmark Recipes
│   └── README.md
└── h100/                    # NVIDIA H100 SXM5 80GB Benchmark Recipes
    ├── README.md
    └── kimi-k2.6/           # Kimi K2.6 MoE Benchmark Plan (8x H100)
        ├── README.md
        └── launch_vllm.sh
```

## Matrix of Supported Models & Hardware

| Model | Chip Architecture | Node Topology | Context Target | Serving Engine | Plan Status |
|---|---|---|---|---|---|
| **Moonshot Kimi K2.6** | NVIDIA H100 80GB | 1 Node (8x H100) | 250k - 1M Tokens | vLLM + MLA + FP8 | Proposed Plan |
| **GLM-5.2** | NVIDIA H100 80GB | 1 Node (8x H100) | 128k - 512k Tokens | vLLM / TensorRT-LLM | Planned |
| **Kimi K2.6 / GLM-5.2** | NVIDIA G4 (L4) | Multi-Node | Standard Context | vLLM | Planned |

---
*GPU Hardware Benchmarking Framework.*
