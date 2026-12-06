# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from ..kernel_support import (
    QuantizationBackend,
    supports_moe,
    upstream_storage_padding_bytes,
)
from .layout import GGUFLinearLayout
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    GGUFWeightParameter,
    _gguf_ordered_shard_ids,
    _materialize_gguf_weight_parameter,
    _materialize_gguf_weight_type_parameter,
    _resolve_gguf_weight_loader,
    _resolve_gguf_weight_type_loader,
)
from .utils import (
    DEQUANT_TYPES,
    IMATRIX_QUANT_TYPES,
    MMQ_QUANT_TYPES,
    MMVQ_QUANT_TYPES,
    UNQUANTIZED_TYPES,
)

# From this many tokens on, MMQ-capable types are dequantized and multiplied with
# a dense GEMM instead of the MMQ kernel: the dequantized weight is read once for
# all tokens, while the MMQ kernel's time grows linearly with the token count.
# Per type, the smallest token count at which dequantize + GEMM was at least as
# fast as MMQ for typical layer shapes (2048..17408 x 2048..17408, RTX A6000);
# ROCm: see _DEQUANT_MIN_TOKENS_ROCM.
_DEQUANT_MIN_TOKENS_BY_TYPE = {
    WeightType.Q4_0: 64,
    WeightType.Q4_1: 64,
    WeightType.Q5_0: 32,
    WeightType.Q5_1: 48,
    WeightType.Q8_0: 32,
    WeightType.Q2_K: 64,
    WeightType.Q3_K: 24,
    WeightType.Q4_K: 32,
    WeightType.Q5_K: 32,
    WeightType.Q6_K: 24,
}
_DEQUANT_MIN_TOKENS_DEFAULT = 64
# VLLM_GGUF_DEQUANT_MIN_TOKENS overrides the threshold for every type;
# 0 keeps the MMQ kernel for every batch size (the previous behavior).
_DEQUANT_MIN_TOKENS = (
    int(os.environ["VLLM_GGUF_DEQUANT_MIN_TOKENS"])
    if "VLLM_GGUF_DEQUANT_MIN_TOKENS" in os.environ
    else None
)


# On ROCm the MMQ port is the slowest path at every token count (AMD Instinct
# MI355X, gfx950: 88-425 us per GEMM already at 1 token; dequantize + GEMM took at
# most 0.69x of that for every MMQ type and 1..2048 tokens), so every batch above
# the MMVQ limit dequantizes.
_DEQUANT_MIN_TOKENS_ROCM = 1


def _use_dequant(num_tokens: int, weight_type: int) -> bool:
    if _DEQUANT_MIN_TOKENS is not None:
        return 0 < _DEQUANT_MIN_TOKENS <= num_tokens
    if current_platform.is_rocm():
        return num_tokens >= _DEQUANT_MIN_TOKENS_ROCM
    threshold = _DEQUANT_MIN_TOKENS_BY_TYPE.get(
        weight_type, _DEQUANT_MIN_TOKENS_DEFAULT
    )
    return num_tokens >= threshold


# Upper bound of the temporary dequantized weight: larger weights (e.g. a large
# vocabulary lm_head) are dequantized and multiplied in row chunks.
_DEQUANT_CHUNK_BYTES = 256 * 1024 * 1024


def _dequant_mul_mat(
    x: torch.Tensor, weight: torch.Tensor, weight_type: int
) -> torch.Tensor:
    block_size, type_size = gguf.GGML_QUANT_SIZES[weight_type]
    rows, cols = weight.shape[0], weight.shape[1] // type_size * block_size
    chunk = max(1, _DEQUANT_CHUNK_BYTES // (cols * x.element_size()))
    if chunk >= rows:
        return x @ ops.ggml_dequantize(weight, weight_type, rows, cols, x.dtype).T
    weight = weight.contiguous()
    y = torch.empty(x.shape[0], rows, dtype=x.dtype, device=x.device)
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        w = ops.ggml_dequantize(
            weight[start:end], weight_type, end - start, cols, x.dtype
        )
        y[:, start:end] = x @ w.T
    return y


# A shard stored unquantized (the Qwen4 QSA indexer is bf16, fused into a byte container
# with quantised siblings) IS its dtype: the recorded type falls back to the layer's
# quantised one, and ggml_dense refuses a float tensor against a quantised type. Measured
# 06/12 on the Qwen4 IQ2_XXS build: the mixed `qkv_proj` was the only route 0, and BF16
# routes fine once named.
_FLOAT_WEIGHT_TYPES = {
    torch.float32: int(WeightType.F32),
    torch.float16: int(WeightType.F16),
    torch.bfloat16: int(WeightType.BF16),
}


def _fused_mul_mat_gguf(
    x: torch.Tensor, weight: torch.Tensor, weight_type: int
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    if weight.is_floating_point():
        weight_type = _FLOAT_WEIGHT_TYPES.get(weight.dtype, weight_type)
    mode = ops.cuda_dense_kernel_mode()
    if mode in {"auto", "upstream"}:
        return ops.ggml_dense(weight, x, weight_type, weight.shape[0])
    if weight_type in UNQUANTIZED_TYPES:
        return x @ weight.T

    if weight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if weight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if weight.shape[0] > 5120 else 6
    if x.shape[0] <= mmvq_safe and weight_type in MMVQ_QUANT_TYPES:
        return ops.ggml_mul_mat_vec_a8(weight, x, weight_type, weight.shape[0])
    if weight_type in MMQ_QUANT_TYPES and not _use_dequant(x.shape[0], weight_type):
        return ops.ggml_mul_mat_a8(weight, x, weight_type, weight.shape[0])
    if weight_type in DEQUANT_TYPES:
        return _dequant_mul_mat(x, weight, weight_type)
    weight_type = WeightType(weight_type)
    raise NotImplementedError(f"Unsupported GGUF quantization type: {weight_type}")


def _fused_mul_mat_gguf_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_type: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf",
        op_func=_fused_mul_mat_gguf,
        fake_impl=_fused_mul_mat_gguf_fake,
    )
    fused_mul_mat_gguf = torch.ops.vllm._fused_mul_mat_gguf
except AttributeError as error:
    raise error


@register_weight_loader_v2_supported_method
class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF."""

    def __init__(
        self,
        quant_config,
        layout: GGUFLinearLayout | None = None,
    ) -> None:
        self.quant_config = quant_config
        self.layout = layout

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del output_size
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        fallback_weight_loader = extra_weight_attrs.pop("weight_loader", None)
        weight_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
        assert weight_loader is not None

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            weight,
            {
                "weight_loader": weight_loader,
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

        weight_loader_type = _resolve_gguf_weight_type_loader(
            layer, fallback_weight_loader
        )
        assert weight_loader_type is not None
        weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            weight_type,
            {
                "weight_loader": weight_loader_type,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": len(output_partition_sizes),
                "ignore_warning": True,
            },
        )
        set_weight_attrs(weight_type, extra_weight_attrs)
        layer.register_parameter("weight_type", weight_type)

        set_weight_attrs(weight, {"gguf_weight_type_parameter": weight_type})
        if self.layout is not None:
            set_weight_attrs(
                weight,
                {
                    "gguf_layout": self.layout,
                    "gguf_logical_input_size": input_size,
                },
            )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        self._materialize_gguf_parameters(layer)
        weight_type = layer.weight_type.weight_type
        if not (
            weight_type in UNQUANTIZED_TYPES
            or weight_type in DEQUANT_TYPES
            or supports_moe(weight_type, QuantizationBackend.UPSTREAM)
        ):
            weight_type = WeightType(weight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {weight_type} in layer {layer}."
            )
        self._create_padded_weight_param(layer)
        self._materialize_upstream_storage_padding(layer)

    def _materialize_gguf_parameters(self, layer: torch.nn.Module) -> None:
        self._materialize_weight(layer)
        self._materialize_weight_type(layer)

    def _materialize_weight(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_parameter(layer, "weight")

    def _materialize_weight_type(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_type_parameter(layer, "weight_type")

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Materialize merged GGUF shards in their execution layout."""
        weight = layer.weight
        data_container = weight.data_container
        if len(data_container) <= 1:
            return

        container_dtypes = {data.dtype for data in data_container}
        # A merged layer can mix a quantised shard (uint8 packed bytes) with an
        # unquantised one (the Qwen4 QSA indexer is bf16). Keep one byte storage
        # and reinterpret each shard at execution time through ``shard_dtype_map``.
        byte_containers = len(container_dtypes) > 1
        dtype = torch.uint8 if byte_containers else next(iter(container_dtypes))
        ordered_shard_ids = _gguf_ordered_shard_ids(weight.shard_id)
        fallback_wtype = layer.weight_type.weight_type
        shard_weight_types = {
            shard_id: layer.weight_type.shard_weight_type.get(shard_id, fallback_wtype)
            for shard_id in ordered_shard_ids
        }
        mixed_types = len(set(shard_weight_types.values())) > 1
        shard_offset_map: dict[int | str, tuple[int, int, int]] = {}
        shard_storage_map: dict[int | str, tuple[int, int, int]] = {}
        shard_dtype_map: dict[int | str, torch.dtype] = {}

        if mixed_types or byte_containers:
            storage_size = 0
            current_row = 0
            for shard_id in ordered_shard_ids:
                data = data_container[weight.shard_id_map[shard_id]]
                rows = data.shape[0]
                nbytes = data.numel() * data.element_size()
                row_bytes = nbytes // rows
                shard_offset_map[shard_id] = (
                    current_row,
                    current_row + rows,
                    row_bytes,
                )
                shard_storage_map[shard_id] = (
                    storage_size,
                    rows,
                    row_bytes,
                )
                if data.dtype is not dtype:
                    shard_dtype_map[shard_id] = data.dtype
                storage_size += nbytes
                if data.dtype == torch.uint8 and torch.version.hip is None:
                    storage_size += upstream_storage_padding_bytes(
                        shard_weight_types[shard_id], row_bytes
                    )
                current_row += rows

            padded_data = torch.zeros(storage_size, dtype=dtype, device=weight.device)
            for shard_id in ordered_shard_ids:
                data = data_container[weight.shard_id_map[shard_id]]
                storage_offset, rows, row_bytes = shard_storage_map[shard_id]
                raw = (
                    data.reshape(-1)
                    if data.dtype is dtype
                    else data.contiguous().reshape(-1).view(dtype)
                )
                padded_data.narrow(0, storage_offset, raw.numel()).copy_(raw)
        else:
            padded_side = max(data.size(1) for data in data_container)
            concat_side = sum(data.size(0) for data in data_container)
            weight_type = next(iter(shard_weight_types.values()))
            padding_bytes = 0
            if dtype == torch.uint8 and torch.version.hip is None:
                padding_bytes = upstream_storage_padding_bytes(weight_type, padded_side)
            logical_numel = concat_side * padded_side
            storage = torch.zeros(
                logical_numel + padding_bytes,
                dtype=dtype,
                device=weight.device,
            )
            padded_data = storage[:logical_numel].view(concat_side, padded_side)
            current_row = 0
            for shard_id in ordered_shard_ids:
                data = data_container[weight.shard_id_map[shard_id]]
                start = current_row
                end = start + data.size(0)
                packed_row_size = data.size(1)
                padded_data[start:end, :packed_row_size] = data
                shard_offset_map[shard_id] = (
                    start,
                    end,
                    packed_row_size,
                )
                current_row = end

        padded_param = GGUFWeightParameter(
            data=padded_data,
            weight_loader=weight.weight_loader,
            input_dim=weight.input_dim,
            output_dim=weight.output_dim,
            tensor_shape=weight.tensor_shape,
        )
        padded_param.data_container = []
        padded_param.shard_id = ordered_shard_ids
        padded_param.shard_id_map = dict(weight.shard_id_map)
        if hasattr(weight, "ignore_warning"):
            padded_param.ignore_warning = weight.ignore_warning
        attrs = {"shard_offset_map": shard_offset_map}
        if shard_storage_map:
            attrs["shard_storage_map"] = shard_storage_map
        if shard_dtype_map:
            attrs["shard_dtype_map"] = shard_dtype_map
        set_weight_attrs(padded_param, attrs)
        weight.data_container.clear()
        weight.shard_id.clear()
        weight.shard_id_map.clear()
        if weight.data.numel() > 0:
            weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
        layer.register_parameter("weight", padded_param)

    def _materialize_upstream_storage_padding(self, layer: torch.nn.Module) -> None:
        """Add the upstream storage tail when the loader could not preallocate it."""
        weight = layer.weight
        if (
            torch.version.hip is not None
            or weight.dtype != torch.uint8
            or weight.ndim != 2
            or not weight.is_contiguous()
        ):
            return

        weight_type = layer.weight_type.weight_type
        padding_bytes = upstream_storage_padding_bytes(weight_type, weight.shape[1])
        if padding_bytes == 0:
            return
        logical_numel = weight.numel()
        storage_bytes = weight.untyped_storage().nbytes()
        offset_bytes = weight.storage_offset() * weight.element_size()
        if storage_bytes >= offset_bytes + logical_numel + padding_bytes:
            return
        storage = torch.empty(
            logical_numel + padding_bytes,
            dtype=weight.dtype,
            device=weight.device,
        )
        storage[:logical_numel].copy_(weight.reshape(-1))
        storage[logical_numel:].zero_()
        weight.data = storage[:logical_numel].view_as(weight)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        if self.layout is not None:
            x = self.layout.input_to_gguf(x)
        # The GGUF kernels take 2D inputs, so flatten any leading batch dims
        lead_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])

        shard_id = layer.weight.shard_id
        if shard_id:
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            weight = layer.weight
            shard_dtype_map = getattr(weight, "shard_dtype_map", None)
            fallback_wtype = layer.weight_type.weight_type
            shard_weight_types = [
                layer.weight_type.shard_weight_type.get(idx, fallback_wtype)
                for idx in shard_id
            ]
            # The one-call fast path is only valid when every shard shares the
            # same storage dtype; a byte container holds bf16 shards too.
            if len(set(shard_weight_types)) == 1 and not shard_dtype_map:
                out = fused_mul_mat_gguf_op(x, weight, shard_weight_types[0])
                if bias is not None:
                    out.add_(bias)
                return out.view(*lead_shape, -1)
            result = []
            for idx in shard_id:
                start, end, offset = layer.weight.shard_offset_map[idx]
                weight_type = layer.weight_type.shard_weight_type.get(
                    idx, fallback_wtype
                )
                shard_storage_map = getattr(weight, "shard_storage_map", None)
                if shard_storage_map is None:
                    shard_weight = weight[start:end, :offset].contiguous()
                else:
                    storage_offset, rows, packed_row_size = shard_storage_map[idx]
                    block = weight.narrow(
                        0, storage_offset, rows * packed_row_size
                    )
                    shard_dtype = (shard_dtype_map or {}).get(idx)
                    shard_weight = (
                        block.view(shard_dtype).view(rows, -1)
                        if shard_dtype is not None
                        else block.view(rows, packed_row_size)
                    )
                result.append(fused_mul_mat_gguf_op(x, shard_weight, weight_type))
            out = torch.cat(result, axis=1)
        else:
            weight = layer.weight
            weight_type = layer.weight_type.weight_type
            out = fused_mul_mat_gguf_op(x, weight, weight_type)
        if bias is not None:
            out.add_(bias)
        return out.view(*lead_shape, -1)
