# NVIDIA H100 80GB Benchmarking Recipes

This directory contains benchmarking deployment manifests and recipes targeted for single-node and multi-node NVIDIA H100 SXM5 (80GB) configurations on GCP (`a3-highgpu-8g` / `pm-h100s-auto` reservation).

## Available Recipes

- [`kimi-k2.6/`](./kimi-k2.6/README.md): Single-node 8x H100 deployment of `moonshotai/Kimi-K2.6` (1.04T MoE), featuring FP8 KV Cache, MLA optimization, EAGLE-3 speculative decoding, and long-context (500k-1M token) prefix-cached benchmarking.
