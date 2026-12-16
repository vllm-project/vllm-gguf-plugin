# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from math import gcd, prod
from typing import Any

import gguf
import numpy as np
import torch
from vllm.model_executor.models.utils import WeightsMapper

UNQUANTIZED_GGUF_TYPE_NAMES = {"F32", "F16", "BF16"}

# ComfyUI-GGUF flattens tensors whose rows do not fit its storage layout (for
# example a weight whose input size is not a multiple of the quantization
# block) and records the original torch shape under this key prefix. Loaders
# restore the tensor with a row-major ``reshape(orig_shape)``.
COMFY_ORIG_SHAPE_PREFIX = "comfy.gguf.orig_shape."


@dataclass
class MappedTensor:
    name: str
    tensor: Any
    tensor_type: Any
    row_slice: slice | None = None
    swap_scale_shift: bool = False


class DiffusionGGUFAdapter(ABC):
    """Base class for diffusion-model-specific GGUF adapters.

    Decoupled from vllm-omni: uses primitive ``model_class_name`` /
    ``model_type`` strings for compatibility checking instead of
    ``OmniDiffusionConfig``.
    """

    source_prefix = "transformer."
    source_subfolder = "transformer"
    unquantized_modules: tuple[str, ...] = ()

    def __init__(self, gguf_file: str) -> None:
        self.gguf_file = gguf_file

    @staticmethod
    def is_compatible(
        model_class_name: str | None,
        model_type: str | None,
    ) -> bool:
        return False

    @abstractmethod
    def weights_iterator(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        raise NotImplementedError

    def unquantized_weight_names(self) -> Iterable[str]:
        weights: Iterable[tuple[str, None]] = (
            (tensor.name, None)
            for tensor in gguf.GGUFReader(self.gguf_file).tensors
            if tensor.tensor_type.name in UNQUANTIZED_GGUF_TYPE_NAMES
        )
        mapper = getattr(self, "gguf_to_hf_mapper", None)
        if isinstance(mapper, WeightsMapper):
            weights = mapper.apply(weights)

        for name, _ in weights:
            yield name

    def unquantized_module_names(self) -> tuple[str, ...]:
        module_names = set(self.unquantized_modules)
        module_names.update(
            name.removesuffix(".weight")
            for name in self.unquantized_weight_names()
            if name.endswith(".weight")
        )
        return tuple(sorted(module_names))


def gguf_orig_shapes(reader: gguf.GGUFReader) -> dict[str, tuple[int, ...]]:
    """Original torch shapes that ComfyUI-GGUF recorded for reshaped tensors."""
    return {
        key.removeprefix(COMFY_ORIG_SHAPE_PREFIX): tuple(
            int(dim) for dim in field.contents()
        )
        for key, field in reader.fields.items()
        if key.startswith(COMFY_ORIG_SHAPE_PREFIX)
    }


def restore_orig_shape(
    name: str,
    data: np.ndarray,
    tensor_type: gguf.GGMLQuantizationType,
    orig_shape: tuple[int, ...],
) -> np.ndarray:
    """Undo ComfyUI-GGUF's storage reshape of one tensor.

    Unquantized data is reshaped to ``orig_shape``. Quantized data cannot
    take that shape when the input size ``K`` is not a multiple of the
    block size ``B``, so its bytes are regrouped as ``[N / g, g * K]``
    logical rows with ``g = B / gcd(K, B)``: each logical row holds ``g``
    whole original rows. A linear method dequantizes those rows and
    reshapes them to ``[N, K]``, so tensor-parallel row slicing still
    splits on original rows.
    """
    if tensor_type.name in UNQUANTIZED_GGUF_TYPE_NAMES:
        if data.size != prod(orig_shape):
            raise ValueError(
                f"GGUF tensor {name} has {data.size} elements but its "
                f"original shape {list(orig_shape)} needs {prod(orig_shape)}"
            )
        return data.reshape(orig_shape)

    if len(orig_shape) != 2:
        raise ValueError(
            f"GGUF tensor {name}: only 2-D quantized tensors can be restored "
            f"from a ComfyUI-GGUF reshape, got original shape {list(orig_shape)}"
        )
    rows, cols = orig_shape
    block_size, type_size = gguf.GGML_QUANT_SIZES[tensor_type]
    rows_per_group = block_size // gcd(cols, block_size)
    group_cols = rows_per_group * cols
    nbytes = rows * cols // block_size * type_size
    # Whole blocks hold ``rows * cols`` values only when ``rows`` is a
    # multiple of ``rows_per_group``, so this check also keeps groups whole.
    if (rows * cols) % block_size or data.nbytes != nbytes:
        raise ValueError(
            f"GGUF tensor {name} holds {data.nbytes} bytes of "
            f"{tensor_type.name}, which does not match its original shape "
            f"{list(orig_shape)}"
        )
    return data.reshape(rows // rows_per_group, group_cols // block_size * type_size)


def gguf_quant_weights_iterator(
    gguf_file: str,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Two-pass iterator over GGUF quantized weights.

    Pass 1 yields all ``weight_type`` tensors first - weight types MUST
    come before weight data for packed layers with mixed quant types.
    Pass 2 yields all weight data under the original names (quantized
    tensors keep their packed data under the ``weight`` name).
    """

    reader = gguf.GGUFReader(gguf_file)
    orig_shapes = gguf_orig_shapes(reader)

    # Pass 1: weight types first
    for tensor in reader.tensors:
        weight_type = tensor.tensor_type
        name = tensor.name

        if weight_type.name not in UNQUANTIZED_GGUF_TYPE_NAMES:
            weight_type_name = name.replace("weight", "weight_type")
            weight_type = torch.tensor(weight_type)
            yield weight_type_name, weight_type

    # Pass 2: weight data
    for tensor in reader.tensors:
        weight = tensor.data
        weight_type = tensor.tensor_type
        name = tensor.name
        orig_shape = orig_shapes.get(name)
        if weight_type.name == "BF16" and tensor.data.dtype == np.uint8:
            # BF16 is currently the only "quantization" type that isn't
            # actually quantized but is read as a raw byte tensor.
            # Reinterpret as `torch.bfloat16` tensor.
            weight = weight.view(np.uint16)
            if reader.byte_order == "S":
                # GGUF endianness != system endianness
                weight = weight.byteswap()
        if orig_shape is not None:
            weight = restore_orig_shape(name, weight, weight_type, orig_shape)
        param = torch.tensor(weight)
        if weight.dtype == np.uint16 and weight_type.name == "BF16":
            param = param.view(torch.bfloat16)
        if orig_shape is not None and weight_type.name not in (
            UNQUANTIZED_GGUF_TYPE_NAMES
        ):
            # Dense fallbacks dequantize the grouped rows and need the shape
            # to undo the grouping; see ``restore_orig_shape``.
            param.gguf_orig_shape = orig_shape
        yield name, param
