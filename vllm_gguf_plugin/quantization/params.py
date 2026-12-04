# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gguf
import torch
from torch.nn.parameter import Parameter, UninitializedParameter
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.parameter import BasevLLMParameter

from ..kernel_support import upstream_storage_padding_bytes


def _clone_loaded_weight(loaded_weight: torch.Tensor) -> torch.Tensor:
    if len(loaded_weight.shape) == 0:
        loaded_weight = loaded_weight.reshape(1)
    return loaded_weight.detach().clone()


def _loaded_weight_type(
    param: Parameter | UninitializedParameter,
    shard_id: int | str | None,
) -> int | None:
    weight_type_param = getattr(param, "gguf_weight_type_parameter", None)
    if weight_type_param is None:
        return None
    if shard_id is not None:
        return weight_type_param.shard_weight_type.get(shard_id)
    return getattr(weight_type_param, "weight_type", None)


def _copy_loaded_weight(
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    shard_id: int | str | None,
) -> torch.Tensor:
    if loaded_weight.ndim == 0:
        loaded_weight = loaded_weight.reshape(1)
    loaded_weight = loaded_weight.detach()
    padding_bytes = 0
    weight_type = _loaded_weight_type(param, shard_id)
    if (
        torch.version.hip is None
        and weight_type is not None
        and loaded_weight.dtype == torch.uint8
        and loaded_weight.ndim == 2
    ):
        padding_bytes = upstream_storage_padding_bytes(
            weight_type, loaded_weight.shape[1]
        )
    if padding_bytes == 0:
        return loaded_weight.clone().to(device=param.device)

    storage = torch.empty(
        loaded_weight.numel() + padding_bytes,
        dtype=loaded_weight.dtype,
        device=param.device,
    )
    data = storage[: loaded_weight.numel()].view_as(loaded_weight)
    data.copy_(loaded_weight)
    storage[loaded_weight.numel() :].zero_()
    return data


def _materialize_upstream_moe_storage_padding(
    param: Parameter | UninitializedParameter,
    weight_type: int,
) -> None:
    """Give a 3D MoE weight the MATRIX_ROW_PADDING storage tail.

    The upstream MoE kernels read up to MATRIX_ROW_PADDING bytes past the
    logical row end, so the trailing storage must exist even though the
    logical tensor shape stays unchanged. Called once per MoE layer after
    all expert weights are loaded; if the loader already preallocated the
    tail (or padding is not needed) this is a no-op.
    """
    if (
        torch.version.hip is not None
        or isinstance(param, UninitializedParameter)
        or param.data.dtype != torch.uint8
        or param.data.ndim != 3
        or not param.data.is_contiguous()
        or param.data.numel() == 0
    ):
        return

    padding_bytes = upstream_storage_padding_bytes(weight_type, param.data.shape[-1])
    if padding_bytes == 0:
        return

    data = param.data
    offset_bytes = data.storage_offset() * data.element_size()
    logical_bytes = data.numel() * data.element_size()
    if data.untyped_storage().nbytes() >= offset_bytes + logical_bytes + padding_bytes:
        return

    padded_storage = torch.empty(
        data.numel() + padding_bytes,
        dtype=data.dtype,
        device=data.device,
    )
    padded_data = padded_storage[: data.numel()].view_as(data)
    padded_data.copy_(data)
    padded_storage[data.numel() :].zero_()
    param.data = padded_data


def _resolve_gguf_weight_loader(
    layer: torch.nn.Module,
    fallback_weight_loader=None,
):
    return (
        layer.weight_loader_v2
        if hasattr(layer, "weight_loader_v2")
        else fallback_weight_loader
    )


def _resolve_gguf_weight_type_loader(
    layer: torch.nn.Module,
    fallback_weight_loader=None,
):
    """Weight loader for GGUF weight-type parameters."""
    base_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
    if base_loader is None:
        return fallback_weight_loader

    def _gguf_weight_type_loader_v2(param, loaded_weight, loaded_shard_id=None):
        if loaded_shard_id is None and hasattr(param, "_store"):
            param._store(loaded_weight)
            return
        if isinstance(loaded_shard_id, tuple) and hasattr(param, "_store"):
            for shard_id in loaded_shard_id:
                param._store(loaded_weight, shard_id=shard_id)
            return
        base_loader(param, loaded_weight, loaded_shard_id)

    return _gguf_weight_type_loader_v2


def _materialize_parameter_data(
    param: Parameter | UninitializedParameter,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if isinstance(param, UninitializedParameter):
        param.materialize(shape, device=param.device, dtype=dtype)


def _gguf_shard_id_as_int(shard_id: int | str) -> int:
    if isinstance(shard_id, int):
        return shard_id
    qkv_idxs = {"q": 0, "k": 1, "v": 2}
    return qkv_idxs[shard_id]


def _gguf_ordered_shard_ids(shard_ids: list[int | str]) -> list[int | str]:
    return sorted(shard_ids, key=_gguf_shard_id_as_int)


def _store_gguf_loaded_weight(
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    shard_id: int | str | None = None,
) -> None:
    loaded_weight = _copy_loaded_weight(param, loaded_weight, shard_id)
    if shard_id is None:
        if isinstance(param, UninitializedParameter):
            param.materialize((0,), device=param.device, dtype=loaded_weight.dtype)
        param.data = loaded_weight
        return

    if shard_id not in param.shard_id_map:
        param.shard_id_map[shard_id] = len(param.data_container)
        param.data_container.append(loaded_weight)
        param.shard_id.append(shard_id)
    else:
        param.data_container[param.shard_id_map[shard_id]] = loaded_weight
    if not isinstance(param, UninitializedParameter) and param.data.numel() == 0:
        param.data = loaded_weight


def _store_gguf_weight_type(
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    shard_id: int | str | None = None,
) -> None:
    loaded_weight = _clone_loaded_weight(loaded_weight).to(
        device=param.device, dtype=torch.uint8
    )
    weight_type = int(loaded_weight.item())
    num_elements = getattr(param, "num_elements", 1)
    if shard_id is None:
        _materialize_parameter_data(param, (num_elements,), torch.uint8)
        param.weight_type = weight_type
        if param.data.numel() == 1:
            param.data.fill_(weight_type)
        else:
            param.data.zero_()
            param.data[0] = weight_type
        return

    param.shard_weight_type[shard_id] = weight_type
    if len(param.shard_weight_type) == 1:
        param.weight_type = weight_type
    if not isinstance(param, UninitializedParameter):
        if param.data.numel() == 0:
            param.data = torch.empty(
                num_elements, dtype=torch.uint8, device=loaded_weight.device
            )
        param.data[_gguf_shard_id_as_int(shard_id)] = weight_type


def _gguf_embedding_weight_loader(
    layer: VocabParallelEmbedding,
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
) -> None:
    loaded_weight = _clone_loaded_weight(loaded_weight).to(device=param.device)
    start_idx = layer.shard_indices.org_vocab_start_index
    shard_size = layer.shard_indices.org_vocab_end_index - start_idx
    loaded_weight = loaded_weight.narrow(param.output_dim, start_idx, shard_size)

    padded_shape = list(loaded_weight.shape)
    padded_shape[param.output_dim] = param.tensor_shape[param.output_dim]
    _materialize_parameter_data(param, tuple(padded_shape), loaded_weight.dtype)
    param.data.zero_()
    param.data.narrow(param.output_dim, 0, loaded_weight.shape[param.output_dim]).copy_(
        loaded_weight
    )


def _gguf_embedding_weight_type_loader(
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
) -> None:
    _store_gguf_weight_type(param, loaded_weight)


def _materialize_gguf_moe_param(
    layer: RoutedExperts,
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    shard_id: str,
) -> None:
    is_uninitialized = isinstance(param, UninitializedParameter)
    if not is_uninitialized and param.data.numel() != 0:
        return

    shard_dim = {"w1": 0, "w2": 1, "w3": 0}[shard_id]
    if getattr(param, "is_transposed", False):
        shard_dim = int(not shard_dim)

    if loaded_weight.ndim == 3:
        final_shape = list(loaded_weight.shape)
    elif loaded_weight.ndim == 2:
        final_shape = [param.tensor_shape[0], *loaded_weight.shape]
    else:
        return

    shard_dim += 1
    if shard_id in {"w1", "w3"}:
        final_shape[1] *= 2
    final_shape[shard_dim] = (
        final_shape[shard_dim] // layer.moe_config.moe_parallel_config.tp_size
    )
    if is_uninitialized:
        param.materialize(tuple(final_shape), dtype=loaded_weight.dtype)
    else:
        param.data = torch.empty(
            tuple(final_shape), dtype=loaded_weight.dtype, device=param.device
        )


def _gguf_moe_weight_loader(
    layer: RoutedExperts,
    base_weight_loader,
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
    *,
    params_dtype: torch.dtype,
) -> bool | None:
    # GGUF floating expert tensors may use a different dtype from the model's
    # activations. Convert once before allocating the destination parameter.
    if loaded_weight.is_floating_point():
        loaded_weight = loaded_weight.to(dtype=params_dtype)
    _materialize_gguf_moe_param(layer, param, loaded_weight, shard_id)
    return base_weight_loader(
        param,
        loaded_weight,
        weight_name,
        shard_id=shard_id,
        expert_id=expert_id,
        return_success=return_success,
    )


def _gguf_moe_weight_type_loader(
    param: Parameter | UninitializedParameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
) -> bool | None:
    del weight_name, expert_id
    _store_gguf_weight_type(param, loaded_weight, shard_id)
    return True if return_success else None


class _GGUFParamLoadMixin:
    """Mixin providing GGUF parameter weight loading methods."""

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor):
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1 and loaded_weight.ndim >= 1:
            shard_size = loaded_weight.shape[0] // tp_size
            if shard_size > 0:
                loaded_weight = loaded_weight.narrow(
                    0, tp_rank * shard_size, shard_size
                )
        self._store(loaded_weight)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor):
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        layout = getattr(self, "gguf_layout", None)
        if tp_size > 1 and layout is not None:
            weight_type_param = self.gguf_weight_type_parameter
            weight_type = weight_type_param.weight_type
            if weight_type not in gguf.GGML_QUANT_SIZES:
                raise ValueError(
                    f"Unknown GGUF weight type {weight_type} while sharding "
                    "a transformed row-parallel weight"
                )
            block_size, _ = gguf.GGML_QUANT_SIZES[weight_type]
            loaded_weight = layout.shard_weight(
                loaded_weight,
                dim=self.input_dim,
                logical_size=self.gguf_logical_input_size,
                block_size=block_size,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
        elif tp_size > 1 and loaded_weight.ndim >= 2:
            # Block-aligned sharding for quantized packed dim: ensure shard
            # boundaries fall on GGML block boundaries (block_size=32 for Q8).
            # For unquantized dims this is equivalent to simple narrow.
            weight_type_param = getattr(self, "gguf_weight_type_parameter", None)
            if weight_type_param is not None:
                wt = getattr(weight_type_param, "weight_type", None)
                if wt in gguf.GGML_QUANT_SIZES:
                    block_size, type_size = gguf.GGML_QUANT_SIZES[wt]
                    # packed dim is input_dim
                    logical_size = getattr(self, "gguf_logical_input_size", None)
                    if logical_size is not None:
                        # Validate block alignment per TP rank
                        assert logical_size % block_size == 0, f"logical_size {logical_size} not aligned to block_size {block_size}"
                        assert (logical_size // tp_size) % block_size == 0, f"TP sharding splits Q8 block: logical {logical_size}/TP{tp_size}={logical_size//tp_size} % {block_size} !=0"
                        # Convert logical shard to packed-byte shard
                        packed = loaded_weight.shape[1]
                        assert packed == logical_size // block_size * type_size
                        packed_shard = packed // tp_size
                        assert packed % tp_size == 0
                        loaded_weight = loaded_weight.narrow(1, tp_rank * packed_shard, packed_shard)
                    else:
                        shard_size = loaded_weight.shape[1] // tp_size
                        if shard_size > 0:
                            loaded_weight = loaded_weight.narrow(1, tp_rank * shard_size, shard_size)
                else:
                    shard_size = loaded_weight.shape[1] // tp_size
                    if shard_size > 0:
                        loaded_weight = loaded_weight.narrow(1, tp_rank * shard_size, shard_size)
            else:
                shard_size = loaded_weight.shape[1] // tp_size
                if shard_size > 0:
                    loaded_weight = loaded_weight.narrow(1, tp_rank * shard_size, shard_size)
        self._store(loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs):
        shard_id = kwargs.get("shard_id")
        shard_size = kwargs.get("shard_size")
        if (
            shard_size is not None
            and loaded_weight.ndim >= 1
            and shard_size > 0
            and shard_size < loaded_weight.shape[0]
        ):
            tp_rank = get_tensor_model_parallel_rank()
            loaded_weight = loaded_weight.narrow(0, tp_rank * shard_size, shard_size)
        self._store(loaded_weight, shard_id=shard_id)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs):
        shard_id = kwargs.get("shard_id")
        shard_size = kwargs.get("shard_size")
        num_kv_head_replicas = kwargs.get("num_heads", 1)
        if (
            shard_size is not None
            and loaded_weight.ndim >= 1
            and shard_size > 0
            and shard_size < loaded_weight.shape[0]
        ):
            tp_rank = get_tensor_model_parallel_rank()
            effective_tp_rank = (
                tp_rank // num_kv_head_replicas if shard_id in ("k", "v") else tp_rank
            )
            loaded_weight = loaded_weight.narrow(
                0, effective_tp_rank * shard_size, shard_size
            )
        self._store(loaded_weight, shard_id=shard_id)


class GGUFWeightParameter(_GGUFParamLoadMixin, BasevLLMParameter):
    def __init__(
        self,
        *,
        data: torch.Tensor,
        weight_loader,
        input_dim: int,
        output_dim: int,
        tensor_shape: tuple[int, ...],
    ):
        self._input_dim = input_dim
        self._output_dim = output_dim
        self.tensor_shape = tensor_shape
        self.data_container: list[torch.Tensor] = []
        self.shard_id: list[int | str] = []
        self.shard_id_map: dict[int | str, int] = {}
        super().__init__(data=data, weight_loader=weight_loader)

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def _store(
        self,
        loaded_weight: torch.Tensor,
        shard_id: int | str | None = None,
    ) -> None:
        _store_gguf_loaded_weight(self, loaded_weight, shard_id)


class GGUFWeightTypeParameter(_GGUFParamLoadMixin, BasevLLMParameter):
    def __init__(self, *, data: torch.Tensor, weight_loader):
        self.weight_type = 0
        self.shard_weight_type: dict[int | str, int] = {}
        self.num_elements = data.numel()
        super().__init__(data=data, weight_loader=weight_loader)

    def _store(
        self,
        loaded_weight: torch.Tensor,
        shard_id: int | str | None = None,
    ) -> None:
        _store_gguf_weight_type(self, loaded_weight, shard_id)


def _materialize_gguf_weight_parameter(
    layer: torch.nn.Module,
    param_name: str,
    fallback_weight_loader=None,
) -> None:
    raw_param = getattr(layer, param_name)
    if isinstance(raw_param, GGUFWeightParameter):
        return

    if fallback_weight_loader is None:
        fallback_weight_loader = getattr(raw_param, "weight_loader", None)
    weight_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
    assert weight_loader is not None
    if isinstance(raw_param, UninitializedParameter):
        data = torch.empty(0, dtype=torch.uint8, device=raw_param.device)
    else:
        data = raw_param.data
    weight = GGUFWeightParameter(
        data=data,
        weight_loader=weight_loader,
        input_dim=raw_param.input_dim,
        output_dim=raw_param.output_dim,
        tensor_shape=raw_param.tensor_shape,
    )
    weight.data_container = list(raw_param.data_container)
    weight.shard_id = list(raw_param.shard_id)
    weight.shard_id_map = dict(raw_param.shard_id_map)
    if hasattr(raw_param, "ignore_warning"):
        weight.ignore_warning = raw_param.ignore_warning
    # Hand the shard tensors over rather than sharing them: the source param
    # outlives this call, and a second reference to the shards would keep them
    # resident after _create_padded_weight_param builds the concatenated copy,
    # leaving every fused layer in VRAM twice.
    raw_param.data_container.clear()
    raw_param.shard_id.clear()
    raw_param.shard_id_map.clear()
    layer.register_parameter(param_name, weight)


def _materialize_gguf_weight_type_parameter(
    layer: torch.nn.Module,
    param_name: str,
    fallback_weight_loader=None,
) -> None:
    raw_param = getattr(layer, param_name)
    if isinstance(raw_param, GGUFWeightTypeParameter):
        return

    if fallback_weight_loader is None:
        fallback_weight_loader = getattr(raw_param, "weight_loader", None)
    weight_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
    assert weight_loader is not None
    num_elements = getattr(raw_param, "num_elements", 1)
    if isinstance(raw_param, UninitializedParameter):
        data = torch.empty(num_elements, dtype=torch.uint8, device=raw_param.device)
    else:
        data = raw_param.data
    weight_type = GGUFWeightTypeParameter(data=data, weight_loader=weight_loader)
    weight_type.num_elements = num_elements
    weight_type.weight_type = raw_param.weight_type
    weight_type.shard_weight_type = dict(raw_param.shard_weight_type)
    if hasattr(raw_param, "ignore_warning"):
        weight_type.ignore_warning = raw_param.ignore_warning
    layer.register_parameter(param_name, weight_type)


class GGUFUninitializedParameter(_GGUFParamLoadMixin, UninitializedParameter):
    """Base class for uninitialized GGUF parameters."""

    cls_to_become = Parameter


class GGUFUninitializedWeightParameter(GGUFUninitializedParameter):
    data_container: list[torch.Tensor]

    def _store(self, loaded_weight: torch.Tensor, shard_id=None):
        _store_gguf_loaded_weight(self, loaded_weight, shard_id)


class GGUFUninitializedWeightTypeParameter(GGUFUninitializedParameter):
    def _store(self, loaded_weight: torch.Tensor, shard_id=None):
        _store_gguf_weight_type(self, loaded_weight, shard_id)
