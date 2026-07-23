#!/usr/bin/env python3

import json
import os
import sys
from pathlib import Path

TARGET = Path("/mnt/disks/local_nvme/models/Kimi-K2.6")
DRAFT = Path("/mnt/disks/local_nvme/models/kimi-k2.6-eagle3-mla")

def load_json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Missing required file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty file: {path}")

target_cfg = load_json(TARGET / "config.json")
draft_cfg = load_json(DRAFT / "config.json")

require_file(TARGET / "model.safetensors.index.json")
require_file(DRAFT / "model.safetensors")

target_arch = target_cfg.get("architectures")
target_type = target_cfg.get("model_type")

text_cfg = target_cfg.get("text_config", {})
text_arch = text_cfg.get("architectures")
text_type = text_cfg.get("model_type")

quant_cfg = text_cfg.get(
    "quantization_config",
    target_cfg.get("quantization_config", {}),
)
quant_method = quant_cfg.get("quant_method")

draft_arch = draft_cfg.get("architectures")
draft_type = draft_cfg.get("model_type")
draft_max_len = draft_cfg.get("max_position_embeddings")

print("Target:")
print(f"  architecture:       {target_arch}")
print(f"  model_type:         {target_type}")
print(f"  text architecture:  {text_arch}")
print(f"  text model_type:    {text_type}")
print(f"  quantization:       {quant_method}")

print("Draft:")
print(f"  architecture:       {draft_arch}")
print(f"  model_type:         {draft_type}")
print(f"  max position:       {draft_max_len}")

target_shards = sorted(TARGET.glob("model-*-of-*.safetensors"))
print(f"Target shards:        {len(target_shards)}")

bad_suffixes = (".incomplete", ".aria2")
bad_files = [
    p for root in (TARGET, DRAFT)
    for p in root.rglob("*")
    if p.is_file() and p.name.endswith(bad_suffixes)
]

if bad_files:
    raise RuntimeError(
        "Partial-download files found:\n"
        + "\n".join(str(p) for p in bad_files)
    )

if len(target_shards) != 64:
    raise RuntimeError(
        f"Expected 64 target shards, found {len(target_shards)}"
    )

if not isinstance(draft_arch, list) or not any(
    "Eagle3" in name for name in draft_arch
):
    raise RuntimeError(
        f"Unexpected EAGLE draft architecture: {draft_arch}"
    )

if draft_type != "kimi_k2":
    raise RuntimeError(
        f"Unexpected draft model_type: {draft_type}"
    )

if quant_method != "compressed-tensors":
    raise RuntimeError(
        "Target checkpoint is not exposing compressed-tensors "
        f"quantization; found: {quant_method}"
    )

print("\nValidation passed.")
