# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decoupled load-time tiled SoA lossless weight repacking for GGUF layers."""

from __future__ import annotations

import os

import gguf
import torch
from torch.nn.parameter import Parameter

from . import ops


def is_repack_enabled() -> bool:
    """Return whether load-time GGUF weight repacking is enabled."""
    if not ops._CUDA_ENABLED:
        return False
    if os.environ.get("VLLM_GGUF_REPACK_WEIGHTS", "1") == "0":
        return False
    return getattr(torch.version, "hip", None) is None


def try_repack_tensor(
    weight: torch.Tensor,
    quant_type: int,
) -> tuple[torch.Tensor, bool]:
    """Repack a 2D or 3D GGUF quantized tensor into tiled SoA bricks on CUDA."""
    if (
        not is_repack_enabled()
        or not weight.is_cuda
        or weight.dtype != torch.uint8
        or weight.ndim not in (2, 3)
        or quant_type not in gguf.GGML_QUANT_SIZES
    ):
        return weight, False

    block_size, type_size = gguf.GGML_QUANT_SIZES[quant_type]
    row_bytes = weight.shape[-1]
    if row_bytes <= 0 or row_bytes % type_size != 0:
        return weight, False

    rows = weight.shape[-2]
    cols = (row_bytes // type_size) * block_size
    if not ops.ggml_can_repack(quant_type, rows, cols):
        return weight, False

    contig = weight if weight.is_contiguous() else weight.contiguous()
    return ops.ggml_repack_weight(contig, quant_type, rows, cols), True


def maybe_repack_linear_layer(layer: torch.nn.Module) -> None:
    """Repack a GGUFLinearMethod layer in-place after weight loading."""
    layer.gguf_repacked = False
    layer.gguf_mixed_shard_specs = None

    weight = layer.weight
    if not weight.is_cuda:
        return

    shard_id = getattr(weight, "shard_id", None)
    if shard_id:
        ordered_ids = ["q", "k", "v"] if "q" in shard_id else list(shard_id)
        fallback_wtype = layer.weight_type.weight_type
        shard_wtypes = [
            layer.weight_type.shard_weight_type.get(idx, fallback_wtype)
            for idx in ordered_ids
        ]
        if len(set(shard_wtypes)) == 1:
            repacked_data, ok = try_repack_tensor(weight.data, shard_wtypes[0])
            if ok:
                weight.data = repacked_data
                layer.gguf_repacked = True
            return

        if not is_repack_enabled():
            return

        specs: list[tuple[str, int, bool]] = []
        for idx, wtype in zip(ordered_ids, shard_wtypes):
            start, end, size = weight.shard_offset_map[idx]
            sub = weight.data[start:end, :size].contiguous()
            sub_repacked, ok = try_repack_tensor(sub, wtype)
            buf_name = f"_gguf_repacked_shard_{idx}"
            layer.register_buffer(buf_name, sub_repacked, persistent=False)
            specs.append((buf_name, wtype, ok))
        weight.data = torch.empty((0, 0), dtype=weight.dtype, device=weight.device)
        layer.gguf_mixed_shard_specs = specs
        return

    wtype = layer.weight_type.weight_type
    repacked_data, ok = try_repack_tensor(weight.data, wtype)
    if ok:
        weight.data = repacked_data
        layer.gguf_repacked = True


def maybe_repack_moe_layer(layer: torch.nn.Module) -> None:
    """Repack a GGUFMoEMethod layer's w13 and w2 expert weights in-place."""
    layer.gguf_w13_repacked = False
    layer.gguf_w2_repacked = False

    w13: Parameter = layer.w13_weight
    w2: Parameter = layer.w2_weight
    w13_shard_types = getattr(layer.w13_weight_type, "shard_weight_type", {})
    if w13.is_cuda and len(set(w13_shard_types.values())) <= 1:
        w13_type = layer.w13_weight_type.weight_type
        w13_data, ok13 = try_repack_tensor(w13.data, w13_type)
        if ok13:
            w13.data = w13_data
            layer.gguf_w13_repacked = True
    if w2.is_cuda:
        w2_type = layer.w2_weight_type.weight_type
        w2_data, ok2 = try_repack_tensor(w2.data, w2_type)
        if ok2:
            w2.data = w2_data
            layer.gguf_w2_repacked = True
