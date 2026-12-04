# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

import gguf
import torch
from vllm.logger import init_logger

from ..gguf_files import GGUFModelFiles
from ..gguf_utils import maybe_patch_hf_config_from_gguf
from ..quantization.layout import GGUFHeadTilingLayout
from ..weight_utils import get_gguf_tensor_names, split_stacked_experts
from .base import BaseGGUFWeightsAdapter, GGUFWeight

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import ModelConfig

logger = init_logger(__name__)

# Qwen4-35B-A3B is published as `qwen4_moe`; vLLM's text-only model class is
# `Qwen4ExpForCausalLM` (the same class used by Qwen3.8-Flash-Next).
QWEN4_MODEL_TYPES = (
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
)
QWEN4_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"

_TOP_LEVEL = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "output_norm.weight": "model.norm.weight",
    "output_hc_down.weight": (
        "model.hyper_connection_mixer.input_mix_weight_down.weight"
    ),
    "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
    "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    # The GGUF stores the full PLE table in the second shard; vLLM keeps one
    # FP8 embedding parameter (the HF checkpoint stores it as 128 shards).
    "per_layer_token_embd.weight": (
        "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ),
}

# The fused GGUF tensors are split in transform_weights.  Keeping temporary
# names here makes the split explicit and avoids two source tensors writing
# the same destination name.
_LAYER_RULES: tuple[tuple[str, str], ...] = (
    ("attn_qkv_gate.weight", "linear_attn.in_proj_qkvz"),
    ("ssm_beta_alpha.weight", "linear_attn.in_proj_ba"),
    ("ssm_a", "linear_attn.A_log"),
    ("ssm_dt.bias", "linear_attn.dt_bias"),
    ("ssm_conv1d.weight", "linear_attn.conv1d.weight"),
    ("ssm_norm.weight", "linear_attn.norm.weight"),
    ("ssm_out.weight", "linear_attn.out_proj.weight"),
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ("indexer.q_proj.weight", "self_attn.indexer.index_qk_proj.q"),
    ("indexer.k_proj.weight", "self_attn.indexer.index_qk_proj.k"),
    ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
    ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
    ("ffn_gate_exps.weight", "mlp.experts.0.gate_proj.weight"),
    ("ffn_up_exps.weight", "mlp.experts.0.up_proj.weight"),
    ("ffn_down_exps.weight", "mlp.experts.0.down_proj.weight"),
    ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
    ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
    ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
    (
        "hc_attn_down_inject.weight",
        "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
    ),
    ("hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight"),
    ("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight"),
    (
        "hc_ffn_down_inject.weight",
        "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
    ),
    ("hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight"),
    ("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight"),
    ("ple_conv1d.weight", "ple.conv1d.weight"),
    ("ple_key.weight", "ple.key_proj.weight"),
    ("ple_value.weight", "ple.value_proj.weight"),
    ("ple_norm_conv.weight", "ple.norm_conv.weight"),
    ("ple_norm_key.weight", "ple.norm_key.weight"),
    ("ple_norm_query.weight", "ple.norm_query.weight"),
)

_LAYER_RULES = tuple(
    (re.compile(rf"^{re.escape(src)}$"), dst) for src, dst in _LAYER_RULES
)
_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

_PLE_WEIGHT_SUFFIX = "ple.ple_embedding.ngram_embedding.weight"
_PLE_SCALE_SUFFIX = "ple.ple_embedding.ngram_embedding.weight_scale"


def _gdn_value_head_layout(
    text_config: PretrainedConfig,
) -> GGUFHeadTilingLayout | None:
    num_key_heads = getattr(text_config, "linear_num_key_heads", 0) or 0
    num_value_heads = getattr(text_config, "linear_num_value_heads", 0) or 0
    if not num_key_heads or not num_value_heads:
        return None
    repeat, remainder = divmod(num_value_heads, num_key_heads)
    if remainder or repeat <= 1:
        return None
    return GGUFHeadTilingLayout(
        heads_per_group=repeat,
        head_dim=text_config.linear_value_head_dim,
    )


def _map_layer_tensor(layer: int, name: str) -> str | None:
    for pattern, destination in _LAYER_RULES:
        if pattern.match(name):
            return f"model.layers.{layer}.{destination}"
    return None


def _to_fp8_ple_table(
    weight: torch.Tensor,
    weight_type: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Qwen4's full GGUF n-gram table to vLLM's FP8 PLE layout.

    vLLM stores the Qwen4 PLE table as one FP8 ``[vocab, head_dim]`` parameter.
    The GGUF reader has already reversed the stored dimensions, so the tensor
    arrives as ``[vocab, head_dim]``.  The table is ~20.5B values, so
    dequantize it in row chunks instead of materialising a float32 copy.
    """
    raw = weight.detach().cpu()
    if raw.ndim != 2:
        raise ValueError(f"Unexpected Qwen4 PLE table shape {tuple(raw.shape)}")
    vocab, dim = raw.shape
    if weight_type is None:
        return raw.to(torch.float8_e4m3fn), torch.tensor(1.0)
    qtype = gguf.GGMLQuantizationType(weight_type)
    if qtype.name in ("F32", "F16", "BF16"):
        return raw.to(torch.float8_e4m3fn), torch.tensor(1.0)
    block_size, _ = gguf.GGML_QUANT_SIZES[qtype]
    if dim % block_size:
        raise ValueError(
            f"Qwen4 PLE row width {dim} is not aligned to GGML block size {block_size}"
        )
    # 1M rows is ~512 MiB of float32 workspace and ~128 MiB of FP8 output.
    chunk = 1 << 20
    out = torch.empty((vocab, dim), dtype=torch.float8_e4m3fn)
    raw_np = raw.numpy()
    for start in range(0, vocab, chunk):
        end = min(start + chunk, vocab)
        flat = raw_np[start:end].reshape(-1)
        block = torch.from_numpy(
            gguf.quants.dequantize(flat, qtype).reshape(end - start, dim)
        )
        out[start:end] = block.clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    return out, torch.tensor(1.0)


def _dequantize_gguf_weight(
    weight: torch.Tensor,
    weight_type: int,
) -> torch.Tensor:
    """Dequantize a GGUF tensor whose vLLM module is not quantized."""
    qtype = gguf.GGMLQuantizationType(weight_type)
    if qtype.name in ("F32", "F16", "BF16"):
        return weight.to(torch.bfloat16)
    block_size, _ = gguf.GGML_QUANT_SIZES[qtype]
    if weight.shape[-1] % block_size:
        raise ValueError(
            f"GGUF row width {weight.shape[-1]} is not aligned to block size "
            f"{block_size}"
        )
    flat = weight.reshape(-1).numpy()
    dequant = gguf.quants.dequantize(flat, qtype)
    return torch.from_numpy(dequant.reshape(weight.shape)).to(torch.bfloat16)


class Qwen4GGUFAdapter(BaseGGUFWeightsAdapter):
    """GGUF adapter for Qwen4-35B-A3B / Qwen4Exp text models."""

    @classmethod
    def matches(cls, config) -> bool:
        return config.model_type in QWEN4_MODEL_TYPES

    @classmethod
    def architecture(cls, config) -> str | None:
        return QWEN4_ARCHITECTURE

    def patch_hf_config(
        self,
        files: GGUFModelFiles,
        hf_config: PretrainedConfig,
    ) -> PretrainedConfig:
        patched = maybe_patch_hf_config_from_gguf(files.primary_backbone, hf_config)
        patched.architectures = [QWEN4_ARCHITECTURE]
        # The GGUF contains the language model only; the vision projector is a
        # separate mmproj file and is not handled here.
        patched.language_model_only = True
        # The GGUF PLE table is quantized in the second shard.  vLLM's FP8 PLE
        # path is the one that supports a single full table on SM86.
        patched.ple_embedding_dtype = "float8_e4m3fn"
        text_config = patched.get_text_config()
        text_config.ple_embedding_dtype = "float8_e4m3fn"
        return patched

    def build_name_map(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
    ) -> dict[str, str]:
        names = sorted(get_gguf_tensor_names(files.all_files))
        name_map: dict[str, str] = {}
        unmapped: list[str] = []
        for name in names:
            if name in _TOP_LEVEL:
                name_map[name] = _TOP_LEVEL[name]
                continue
            match = _LAYER_RE.match(name)
            if match is None:
                unmapped.append(name)
                continue
            layer = int(match.group(1))
            # Block 40 is the MTP/NextN draft.  Loading the target model does
            # not need it; a separate MTP adapter can consume it later.
            if layer >= 40:
                continue
            mapped = _map_layer_tensor(layer, match.group(2))
            if mapped is None:
                unmapped.append(name)
            else:
                name_map[name] = mapped
        if unmapped:
            logger.warning(
                "No vLLM name for %d Qwen4 GGUF tensor(s), skipping: %s",
                len(unmapped),
                unmapped,
            )
        return name_map

    def get_linear_layouts(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
        name_map: dict[str, str],
    ) -> dict[str, GGUFHeadTilingLayout]:
        del files
        text_config = model_config.hf_config.get_text_config()
        layout = _gdn_value_head_layout(text_config)
        if layout is None:
            return {}
        return {
            name.removesuffix(".weight"): layout
            for name in name_map.values()
            if name.endswith("linear_attn.out_proj.weight")
        }

    def _restore_gdn_weight(
        self,
        name: str,
        weight: torch.Tensor,
        text_config: PretrainedConfig,
        layout: GGUFHeadTilingLayout,
        quantized_bases: set[str],
    ) -> torch.Tensor | None:
        if name.endswith("weight_type"):
            return None
        base = name.removesuffix(".weight")
        num_key_heads = text_config.linear_num_key_heads
        key_dim = text_config.linear_key_head_dim
        if (
            base.endswith("linear_attn.out_proj")
            and name.endswith(".weight")
            and base not in quantized_bases
        ):
            return layout.weight_to_vllm(weight, dim=1)
        if base.endswith(".A_log"):
            return layout.weight_to_vllm(torch.log(-weight), dim=0, head_dim=1)
        if base.endswith(".dt_bias"):
            return layout.weight_to_vllm(weight, dim=0, head_dim=1)
        if base.endswith("linear_attn.in_proj_z"):
            return layout.weight_to_vllm(weight, dim=0)
        if base.endswith(("linear_attn.in_proj_a", "linear_attn.in_proj_b")):
            return layout.weight_to_vllm(weight, dim=0, head_dim=1)
        if base.endswith("linear_attn.in_proj_qkv"):
            qk_rows = key_dim * num_key_heads * 2
            value = layout.weight_to_vllm(weight[qk_rows:], dim=0)
            return torch.cat([weight[:qk_rows], value], dim=0)
        if base.endswith("linear_attn.conv1d") and weight.dim() == 2:
            qk_rows = key_dim * num_key_heads * 2
            value = layout.weight_to_vllm(weight[qk_rows:], dim=0)
            return torch.cat([weight[:qk_rows], value], dim=0).unsqueeze(1)
        return None

    def transform_weights(
        self,
        weights: Iterable[GGUFWeight],
        model_config: ModelConfig,
    ) -> Iterable[GGUFWeight]:
        text_config = model_config.hf_config.get_text_config()
        layout = _gdn_value_head_layout(text_config)

        def transformed() -> Iterable[GGUFWeight]:
            quantized_bases: set[str] = set()
            indexer_q: torch.Tensor | None = None
            ple_weight_type: int | None = None
            hc_weight_types: dict[str, int] = {}
            for name, weight in weights:
                if name.endswith(".weight_type"):
                    quantized_bases.add(name.removesuffix(".weight_type"))
                    if _PLE_WEIGHT_SUFFIX in name:
                        # The FP8 PLE parameter has no GGUF weight_type slot;
                        # keep the value for the table conversion below.
                        ple_weight_type = int(weight.item())
                        continue
                    if "hyper_connection" in name:
                        hc_weight_types[name.removesuffix(".weight_type")] = int(
                            weight.item()
                        )
                        continue
                if _PLE_WEIGHT_SUFFIX in name:
                    table, scale = _to_fp8_ple_table(weight, ple_weight_type)
                    yield name, table
                    yield name.replace(".weight", ".weight_scale"), scale
                    continue
                if (
                    "hyper_connection" in name
                    and name.endswith(".weight")
                    and "hc_norm" not in name
                ):
                    hc_type = hc_weight_types.pop(name, None)
                    if hc_type is not None:
                        weight = _dequantize_gguf_weight(weight, hc_type)
                    if name.endswith("input_mix_weight_down_block_inject.weight"):
                        lowrank = int(text_config.hc_lowrank)
                        count = int(text_config.hc_count)
                        down, inject = torch.split(weight, [lowrank, count], dim=0)
                        prefix = name.removesuffix(
                            "input_mix_weight_down_block_inject.weight"
                        )
                        yield prefix + "input_mix_weight_down.weight", down
                        yield prefix + "block_inject_weight.weight", inject
                    else:
                        yield name, weight
                    continue
                if name.endswith("index_qk_proj.q"):
                    indexer_q = weight
                    continue
                if name.endswith("index_qk_proj.k"):
                    if indexer_q is None:
                        raise ValueError("Qwen4 GGUF indexer K arrived before Q")
                    fused = torch.cat([indexer_q, weight], dim=0)
                    yield name.removesuffix(".k") + ".weight", fused
                    indexer_q = None
                    continue
                if name.endswith("in_proj_qkvz.weight"):
                    num_key_heads = int(text_config.linear_num_key_heads)
                    key_dim = int(text_config.linear_key_head_dim)
                    num_value_heads = int(text_config.linear_num_value_heads)
                    value_dim = int(text_config.linear_value_head_dim)
                    qkv_size = (2 * num_key_heads + num_value_heads) * key_dim
                    z_size = num_value_heads * value_dim
                    qkv, z = torch.split(weight, [qkv_size, z_size], dim=0)
                    prefix = name.removesuffix("in_proj_qkvz.weight")
                    yield prefix + "in_proj_qkv.weight", qkv
                    yield prefix + "in_proj_z.weight", z
                    continue
                if name.endswith("in_proj_ba.weight"):
                    head_dim = weight.shape[0] // 2
                    beta, alpha = torch.split(weight, [head_dim, head_dim], dim=0)
                    prefix = name.removesuffix("in_proj_ba.weight")
                    yield prefix + "in_proj_b.weight", beta
                    yield prefix + "in_proj_a.weight", alpha
                    continue
                if layout is not None:
                    reordered = self._restore_gdn_weight(
                        name, weight, text_config, layout, quantized_bases
                    )
                    if reordered is not None:
                        yield name, reordered
                        continue
                if name.endswith(".A_log"):
                    yield name, torch.log(-weight)
                    continue
                if (
                    name.endswith("norm.weight")
                    and not name.endswith("linear_attn.norm.weight")
                    and ".ple.norm_" not in name
                ):
                    yield name, weight - 1
                    continue
                if "conv1d.weight" in name and weight.dim() == 2:
                    weight = weight.unsqueeze(1)
                elif (
                    name.endswith(".weight")
                    and weight.dim() == 1
                    and "norm" not in name
                    and name.removesuffix(".weight") not in quantized_bases
                ):
                    weight = weight.unsqueeze(0)
                yield name, weight

        yield from split_stacked_experts(transformed())
