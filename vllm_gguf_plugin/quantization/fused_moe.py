# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import torch
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from ..repack import maybe_repack_moe_layer
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    _gguf_moe_weight_loader,
    _gguf_moe_weight_type_loader,
)
from .utils import MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES, logger


def _should_use_moe_mmq(
    x: torch.Tensor,
    w1: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    repacked1: bool,
    repacked2: bool,
) -> bool:
    if not (repacked1 or weight_type in MMQ_QUANT_TYPES) or not (
        repacked2 or weight_type2 in MMQ_QUANT_TYPES
    ):
        return False
    num_tokens = x.shape[0]
    return num_tokens > 64 or (
        repacked1
        and repacked2
        and num_tokens >= 16
        and num_tokens * topk_ids.shape[1] >= 3 * w1.shape[0]
    )


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    activation: str,
    repacked1: bool = False,
    repacked2: bool = False,
) -> torch.Tensor:
    activation_enum = MoEActivation.from_str(activation)

    def act(inp: torch.Tensor):
        d = inp.shape[-1] // 2
        out = torch.empty(inp.shape[:-1] + (d,), dtype=inp.dtype, device=inp.device)
        apply_moe_activation(activation_enum, out, inp)
        return out

    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    out_hidden_states = torch.empty_like(x)
    num_tokens, _ = x.shape
    E, N, _ = w1.shape
    top_k = topk_ids.shape[1]
    if _should_use_moe_mmq(
        x, w1, topk_ids, weight_type, weight_type2, repacked1, repacked2
    ):
        block_size = ops.ggml_moe_get_block_size(weight_type, repacked1)
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, block_size, E
        )
        out = ops.ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            weight_type,
            N,
            top_k,
            num_tokens,
            repacked1,
        )
        out = ops.ggml_moe_a8(
            act(out),
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            weight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
            repacked2,
        )
    elif weight_type2 in MMVQ_QUANT_TYPES and weight_type in MMVQ_QUANT_TYPES:
        out = ops.ggml_moe_a8_vec(
            x, w1, topk_ids, top_k, weight_type, N, num_tokens, repacked1
        )
        out = ops.ggml_moe_a8_vec(
            act(out),
            w2,
            topk_ids,
            1,
            weight_type2,
            w2.shape[1],
            num_tokens * top_k,
            repacked2,
        )
    else:
        _fused_moe_slow_fallback(
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            weight_type,
            weight_type2,
            act,
            out_hidden_states,
            repacked1,
            repacked2,
        )
        return out_hidden_states

    out = out.reshape(num_tokens, top_k, w2.shape[1]).mul_(
        topk_weights.view(num_tokens, top_k, 1)
    )
    ops.moe_sum(out, out_hidden_states)
    return out_hidden_states


def _fused_moe_slow_fallback(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    act,
    out_hidden_states: torch.Tensor,
    repacked1: bool,
    repacked2: bool,
) -> None:
    from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

    logger.warning_once(
        "There is no support for fast MoE kernel "
        "for current quantization method. "
        "Falling back to slow implementation. "
    )
    for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
        inp = x[tok].reshape((1,) + x.shape[1:])
        current_hidden_state = None
        for ww, ii in zip(w, idx):
            out = fused_mul_mat_gguf_op(inp, w1[ii], weight_type, repacked1)
            out = act(out)
            current_state = fused_mul_mat_gguf_op(
                out, w2[ii], weight_type2, repacked2
            ).mul_(ww)
            if current_hidden_state is None:
                current_hidden_state = current_state
            else:
                current_hidden_state.add_(current_state)
        out_hidden_states[tok] = current_hidden_state


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    activation: str,
    repacked1: bool = False,
    repacked2: bool = False,
) -> torch.Tensor:
    del (
        w1,
        w2,
        topk_weights,
        topk_ids,
        weight_type,
        weight_type2,
        activation,
        repacked1,
        repacked2,
    )
    return torch.empty_like(x)


try:
    direct_register_custom_op(
        op_name="_fused_moe_gguf",
        op_func=_fused_moe_gguf,
        fake_impl=_fused_moe_gguf_fake,
    )
    fused_moe_gguf = torch.ops.vllm._fused_moe_gguf
except AttributeError as error:
    raise error


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF."""

    def __init__(
        self,
        quant_config,
        moe: FusedMoEConfig,
    ):
        super().__init__(moe)
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        base_weight_loader = extra_weight_attrs.pop("weight_loader")
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w13_weight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_weight, extra_weight_attrs)
        layer.register_parameter("w13_weight", w13_weight)

        w13_weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w13_weight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w13_weight_type, extra_weight_attrs)
        layer.register_parameter("w13_weight_type", w13_weight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w2_weight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_weight, extra_weight_attrs)
        layer.register_parameter("w2_weight", w2_weight)

        w2_weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w2_weight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w2_weight_type, extra_weight_attrs)
        layer.register_parameter("w2_weight_type", w2_weight_type)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        maybe_repack_moe_layer(layer)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "Apply router weight on input is not supported for"
                "fused GGUF MoE method."
            )

        from . import fused_moe_gguf as fused_moe_gguf_op

        rp1 = getattr(layer, "gguf_w13_repacked", False)
        rp2 = getattr(layer, "gguf_w2_repacked", False)
        if rp1 or rp2:
            return fused_moe_gguf_op(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                layer.w13_weight_type.weight_type,
                layer.w2_weight_type.weight_type,
                layer.activation.value,
                rp1,
                rp2,
            )
        return fused_moe_gguf_op(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            layer.w13_weight_type.weight_type,
            layer.w2_weight_type.weight_type,
            layer.activation.value,
        )
