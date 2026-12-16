# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF loader for diffusion models.

Provides the complete GGUF weight-loading path (resolve, iterate, load) so
that the calling framework (e.g. vllm-omni) only needs thin glue. Zero
dependency on vllm-omni.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from gguf import dequantize
from huggingface_hub import hf_hub_download
from torch import nn

from ... import ops
from ...quantization.utils import UNQUANTIZED_TYPES
from ...weight_utils import download_gguf, resolve_local_gguf


def get_diffusion_gguf_adapter(*args, **kwargs):
    from . import get_diffusion_gguf_adapter as _get_adapter

    return _get_adapter(*args, **kwargs)


def get_diffusion_gguf_component_adapter(*args, **kwargs):
    from . import get_diffusion_gguf_component_adapter as _get_adapter

    return _get_adapter(*args, **kwargs)


@dataclass
class DiffusionWeightSource:
    """Minimal description of a diffusion-model weight source."""

    prefix: str
    subfolder: str | None = None


def is_gguf_quant_config(quant_config: object) -> bool:
    """Return True if *quant_config* describes GGUF quantization.

    Uses duck-typing: works with both ``DiffusionGGUFConfig`` objects and
    plain dicts (``{"method": "gguf", ...}``).
    """
    if hasattr(quant_config, "get_name") and quant_config.get_name() == "gguf":
        return True
    return isinstance(quant_config, dict) and quant_config.get("method") == "gguf"


def get_component_gguf_models_from_config(quant_config: object) -> dict[str, str]:
    """Extract ``component_gguf_models`` (component name -> GGUF reference)."""
    if quant_config is None:
        return {}
    if isinstance(quant_config, dict):
        models = quant_config.get("component_gguf_models")
    else:
        models = getattr(quant_config, "component_gguf_models", None)
    return dict(models or {})


def get_gguf_model_from_config(quant_config: object) -> str | None:
    """Extract the ``gguf_model`` path from *quant_config*."""
    if quant_config is None:
        return None
    if isinstance(quant_config, dict):
        return quant_config.get("gguf_model")
    return getattr(quant_config, "gguf_model", None)


def resolve_gguf_model_path(
    gguf_model: str,
    revision: str | None = None,
    download_dir: str | None = None,
    ignore_patterns: str | list[str] | None = None,
) -> str:
    """Resolve a GGUF model reference to a local file path.

    Accepts three formats:
      1. Local file path (``/path/to/model.gguf``)
      2. HuggingFace file (``repo_id/filename.gguf``)
      3. Quant-type selector (``repo_id:Q4_K_M`` or ``/local/dir:Q4_K_M``)
    """
    if os.path.isfile(gguf_model):
        return gguf_model
    # repo_id/filename.gguf
    if "/" in gguf_model and gguf_model.endswith(".gguf"):
        repo_id, filename = gguf_model.rsplit("/", 1)
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=download_dir,
        )
    # repo_id:quant_type or local_dir:quant_type
    if "/" in gguf_model and ":" in gguf_model:
        repo_id, quant_type = gguf_model.rsplit(":", 1)
        if os.path.isdir(repo_id):
            return resolve_local_gguf(repo_id, quant_type)
        return download_gguf(
            repo_id,
            quant_type,
            cache_dir=download_dir,
            revision=revision,
            ignore_patterns=ignore_patterns,
        )
    raise ValueError(
        f"Unrecognized GGUF reference: {gguf_model!r} (expected local file, "
        "<repo_id>/<filename>.gguf, or <repo_id>:<quant_type>)"
    )


def _is_gguf_source(source: DiffusionWeightSource, adapter: object) -> bool:
    source_prefix = getattr(adapter, "source_prefix", "transformer.")
    source_subfolder = getattr(adapter, "source_subfolder", "transformer")
    return source.prefix == source_prefix or source.subfolder == source_subfolder


def _get_loadable_names(model: nn.Module) -> set[str]:
    """Collect loadable names without using ``state_dict()``.

    ``UninitializedParameter`` (used by GGUF) raises during ``detach()``,
    so we collect names directly from ``named_parameters`` / ``named_buffers``.
    """
    return {name for name, _ in model.named_parameters()} | {
        name for name, _ in model.named_buffers()
    }


def _dense_weight_from_gguf_weight(
    weight: torch.Tensor,
    weight_type: int,
) -> torch.Tensor:
    qtype = WeightType(weight_type)
    if qtype in UNQUANTIZED_TYPES:
        return weight

    if not weight.is_cuda:
        weight = dequantize(weight.detach().cpu().numpy(), qtype)
        return torch.from_numpy(weight).to(dtype=torch.float32)

    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    shape = (weight.shape[0], weight.shape[1] // type_size * block_size)
    return ops.ggml_dequantize(weight, int(qtype), *shape, torch.float32)


def _gguf_weights_for_loadable_names(
    weights: Iterable[tuple[str, torch.Tensor]],
    loadable_names: set[str],
) -> Iterable[tuple[str, torch.Tensor]]:
    weight_types: dict[str, int] = {}

    for name, tensor in weights:
        if name.endswith(".weight_type"):
            base_name = name[: -len(".weight_type")]
            weight_types[base_name] = int(tensor.item())
            # Drop only when the module keeps a dense weight and no weight_type
            # parameter (i.e. it intentionally stays unquantized). Names that
            # do not resolve directly may still be remapped inside
            # ``model.load_weights`` (e.g. merged ``w13`` shards), so they must
            # pass through.
            if name in loadable_names or f"{base_name}.weight" not in loadable_names:
                yield name, tensor
            continue

        base_name = name.removesuffix(".weight")
        if base_name not in weight_types:
            # Not a quantized tensor.
            yield name, tensor
            continue

        if name in loadable_names and f"{base_name}.weight_type" not in loadable_names:
            # The module intentionally keeps this parameter unquantized:
            # restore the dense weight from the packed GGUF data.
            dense = _dense_weight_from_gguf_weight(tensor, weight_types[base_name])
            orig_shape = getattr(tensor, "gguf_orig_shape", None)
            if orig_shape is not None:
                dense = dense.reshape(orig_shape)
            yield name, dense
        else:
            # Packed path: the module registers a sibling weight_type
            # parameter, or the name is remapped by ``model.load_weights``.
            yield name, tensor


def _hf_weights_for_loadable_names(
    weights: Iterable[tuple[str, torch.Tensor]],
    loadable_names: set[str],
) -> Iterable[tuple[str, torch.Tensor]]:
    for name, tensor in weights:
        if name in loadable_names:
            yield name, tensor


def load_diffusion_gguf_weights(
    gguf_model: str,
    model: nn.Module,
    model_class_name: str | None,
    model_type: str | None,
    sources: list[DiffusionWeightSource],
    hf_weights_fn: Callable[
        [DiffusionWeightSource], Iterable[tuple[str, torch.Tensor]]
    ],
    revision: str | None = None,
    download_dir: str | None = None,
    ignore_patterns: str | list[str] | None = None,
    component_gguf_models: dict[str, str] | None = None,
) -> set[str]:
    """Load diffusion-model weights from a GGUF file.

    For each source:
      - The adapter-selected GGUF source loads exclusively from GGUF.
        GGUF weights may be restored to dense tensors when the host module
        intentionally keeps that parameter unquantized.
      - A source named in ``component_gguf_models`` (by component name, the
        source prefix without its trailing dot) loads from that GGUF file
        through the component's adapter.
      - All other sources (text encoder, VAE, etc.) load exclusively from HF.

    Args:
        gguf_model: GGUF model reference (local path, ``repo/file.gguf``, or
            ``repo:quant_type``).
        model: The ``nn.Module`` to load weights into.
        model_class_name: Model class name (e.g. ``"QwenImagePipeline"``).
        model_type: Model type string from config (e.g. ``"qwen_image"``).
        sources: Weight sources to load.
        hf_weights_fn: Callback that returns an HF weight iterator for a
            given non-transformer source.
        revision: Optional HuggingFace revision.
        download_dir: Optional download cache directory.
        ignore_patterns: Optional patterns to ignore during download.

    Returns:
        Set of loaded weight names.
    """
    gguf_file = resolve_gguf_model_path(
        gguf_model=gguf_model,
        revision=revision,
        download_dir=download_dir,
        ignore_patterns=ignore_patterns,
    )
    adapter = get_diffusion_gguf_adapter(gguf_file, model_class_name, model_type)
    component_adapters = {
        component.removesuffix(".") + ".": get_diffusion_gguf_component_adapter(
            resolve_gguf_model_path(
                gguf_model=reference,
                revision=revision,
                download_dir=download_dir,
                ignore_patterns=ignore_patterns,
            ),
            component.removesuffix(".") + ".",
            model_class_name,
            model_type,
        )
        for component, reference in (component_gguf_models or {}).items()
    }
    loaded: set[str] = set()
    loadable_names: set[str] | None = None

    for source in sources:
        component_adapter = component_adapters.pop(source.prefix, None)
        if component_adapter is not None:
            loadable_names = loadable_names or _get_loadable_names(model)
            loaded |= model.load_weights(
                _gguf_weights_for_loadable_names(
                    (
                        (source.prefix + name, tensor)
                        for name, tensor in component_adapter.weights_iterator()
                    ),
                    loadable_names,
                )
            )
        elif _is_gguf_source(source, adapter):
            loadable_names = loadable_names or _get_loadable_names(model)
            gguf_iter = (
                (source.prefix + name, tensor)
                for name, tensor in adapter.weights_iterator()
            )
            loaded |= model.load_weights(
                _gguf_weights_for_loadable_names(gguf_iter, loadable_names)
            )
        else:
            # Non-transformer components always load from HF.
            loadable_names = loadable_names or _get_loadable_names(model)
            loaded |= model.load_weights(
                _hf_weights_for_loadable_names(
                    (
                        (name, tensor)
                        for name, tensor in hf_weights_fn(source)
                        if not source.prefix or name.startswith(source.prefix)
                    ),
                    loadable_names,
                )
            )

    if component_adapters:
        raise ValueError(
            "component_gguf_models names components without a weight source: "
            f"{sorted(prefix.removesuffix('.') for prefix in component_adapters)}"
        )
    return loaded
