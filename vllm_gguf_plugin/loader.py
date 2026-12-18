# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.nn as nn
from huggingface_hub import ResolvedRevision, hf_hub_download
from torch.nn.parameter import UninitializedParameter
from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import (
    initialize_model,
    process_weights_after_loading,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from .gguf_files import GGUFModelFiles
from .gguf_utils import (
    detect_gguf_multimodal,
    get_remote_gguf_repo_id,
    resolve_explicit_mm_proj,
)
from .quantization import GGUFConfig, recursive_replace_vocab_modules
from .quantization.utils import is_layer_skipped_gguf
from .weight_utils import (
    download_gguf,
    download_mmproj,
    get_gguf_shard_files,
    get_gguf_tensor_names,
    get_gguf_unquantized_params,
    gguf_quant_weights_iterator_multi,
    resolve_local_gguf,
)
from .weights_adapter import BaseGGUFWeightsAdapter, get_weights_adapter

if TYPE_CHECKING:
    from .quantization.layout import GGUFLinearLayout

logger = init_logger(__name__)


class GGUFLoadPlan(NamedTuple):
    files: GGUFModelFiles
    name_map: dict[str, str]
    unquantized_modules: tuple[str, ...]
    linear_layouts: dict[str, GGUFLinearLayout]


def _revision_for_weights_repo(
    model_config: ModelConfig, weights_repo_id: str
) -> str | None:
    """Return a revision that is valid for the weights repository.

    A ``ResolvedRevision`` is bound to the repository for which vLLM loaded
    the model config. If the GGUF weights live in another repository, reuse
    the user's original revision instead of that repository's resolved SHA.
    An explicitly requested SHA remains unchanged, while ``None`` lets the
    weights repository resolve its own default branch.
    """
    revision = model_config.revision
    if isinstance(revision, ResolvedRevision) and weights_repo_id != model_config.model:
        return revision.initial
    return revision


def _get_unquantized_modules(
    files: GGUFModelFiles,
    name_map: dict[str, str],
    *,
    tie_word_embeddings: bool = False,
) -> tuple[str, ...]:
    unquantized_tensors = get_gguf_unquantized_params(list(files.all_files))
    modules = {
        mapped_name.removesuffix(".weight")
        for gguf_name in unquantized_tensors
        if (mapped_name := name_map.get(gguf_name)) is not None
        and mapped_name.endswith(".weight")
    }
    if tie_word_embeddings and "token_embd.weight" in unquantized_tensors:
        modules.add("lm_head")
    return tuple(sorted(modules))


class GGUFModelLoader(BaseModelLoader):
    """
    Model loader that can load GGUF files. This is useful for loading models
    that are quantized with GGUF and saved in the GGUF format. This loader
    supports loading both full models and sharded models.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra_config = load_config.model_loader_extra_config or {}
        unknown_options = set(extra_config) - {"mm_proj"}
        if unknown_options:
            raise ValueError(
                "Unsupported GGUF model loader extra config options: "
                f"{sorted(unknown_options)}"
            )
        self._mm_proj_reference = extra_config.get("mm_proj")

    def _prepare_weights(self, model_config: ModelConfig):
        model_name_or_path = model_config.model_weights or model_config.model
        if os.path.isfile(model_name_or_path):
            return model_name_or_path
        # local_dir:quant_type (e.g. /path/to/gguf-dir:Q8_0)
        if ":" in model_name_or_path:
            local_dir, quant_type = model_name_or_path.rsplit(":", 1)
            if os.path.isdir(local_dir):
                return resolve_local_gguf(local_dir, quant_type)
            # remote repo_id:quant_type
            return download_gguf(
                local_dir,
                quant_type,
                cache_dir=self.load_config.download_dir,
                revision=_revision_for_weights_repo(model_config, local_dir),
                ignore_patterns=self.load_config.ignore_patterns,
            )
        # repo id/filename.gguf
        if "/" in model_name_or_path and model_name_or_path.endswith(".gguf"):
            repo_id, filename = model_name_or_path.rsplit("/", 1)
            return hf_hub_download(repo_id=repo_id, filename=filename)

        raise ValueError(
            f"Unrecognised GGUF reference: {model_name_or_path} "
            "(expected local file, <local_dir>:<quant_type>, "
            "<repo_id>/<filename>.gguf, or <repo_id>:<quant_type>)"
        )

    def _prepare_model_files(self, model_config: ModelConfig) -> GGUFModelFiles:
        """Resolve backbone shards and the optional multimodal projector."""
        model_path = self._prepare_weights(model_config)

        mm_proj = None
        if self._mm_proj_reference is not None:
            mm_proj = resolve_explicit_mm_proj(
                self._mm_proj_reference,
                model_path,
                cache_dir=self.load_config.download_dir,
                revision=model_config.revision,
            )
        elif detected := detect_gguf_multimodal(model_path):
            mm_proj = str(detected)
        elif getattr(model_config.hf_config, "vision_config", None) is not None:
            repo_id = get_remote_gguf_repo_id(
                model_config.model_weights or model_config.model
            )
            if repo_id is not None:
                mm_proj = download_mmproj(
                    repo_id,
                    cache_dir=self.load_config.download_dir,
                    revision=model_config.revision,
                )

        return GGUFModelFiles(
            backbone=tuple(get_gguf_shard_files(model_path)),
            mm_proj=mm_proj,
        )

    def _prepare_adapter(
        self, model_config: ModelConfig
    ) -> tuple[BaseGGUFWeightsAdapter, GGUFLoadPlan]:
        files = self._prepare_model_files(model_config)
        adapter = get_weights_adapter(model_config.hf_config)
        model_config.hf_config = adapter.patch_hf_config(
            files,
            model_config.hf_config,
        )

        text_config = model_config.hf_config.get_text_config()
        backbone_names = get_gguf_tensor_names(files.backbone)
        tie_word_embeddings = "output.weight" not in backbone_names
        text_config.update({"tie_word_embeddings": tie_word_embeddings})

        name_map = adapter.build_name_map(files, model_config)
        unquantized_modules = _get_unquantized_modules(
            files, name_map, tie_word_embeddings=tie_word_embeddings
        ) + tuple(adapter.extra_unquantized_modules)
        linear_layouts = adapter.get_linear_layouts(files, model_config, name_map)
        return adapter, GGUFLoadPlan(
            files, name_map, unquantized_modules, linear_layouts
        )

    def _iter_weights(
        self,
        adapter: BaseGGUFWeightsAdapter,
        plan: GGUFLoadPlan,
        model_config: ModelConfig,
    ):
        weights = gguf_quant_weights_iterator_multi(
            list(plan.files.all_files),
            plan.name_map,
        )
        return adapter.transform_weights(weights, model_config)

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_model_files(model_config)

    def _verify_weights_loaded(
        self,
        model: nn.Module,
        loaded_weights: Iterable[str] | None,
        adapter: BaseGGUFWeightsAdapter,
    ) -> None:
        if loaded_weights is None:
            return

        loaded = set(loaded_weights)
        weights_to_load: set[str] = set()
        aliases_by_param: dict[int, list[str]] = {}
        for name, param in model.named_parameters(remove_duplicate=False):
            aliases_by_param.setdefault(id(param), []).append(name)

        for name, param in model.named_parameters():
            if not isinstance(param, UninitializedParameter) and param.numel() == 0:
                continue
            weights_to_load.add(name)

        extra_unquantized = list(adapter.extra_unquantized_modules)
        if (
            extra_unquantized
            and (hf_to_vllm_mapper := getattr(model, "hf_to_vllm_mapper", None))
            is not None
        ):
            extra_unquantized = hf_to_vllm_mapper.apply_list(extra_unquantized)
        packed_modules_mapping = getattr(model, "packed_modules_mapping", {})

        for name, module in model.named_modules():
            prefix_dot = f"{name}." if name else ""
            quant_method = getattr(module, "quant_method", None)
            is_exempt = isinstance(quant_method, BaseKVCacheMethod) or (
                bool(extra_unquantized)
                and bool(name)
                and is_layer_skipped_gguf(
                    name, extra_unquantized, packed_modules_mapping
                )
            )
            if is_exempt:
                for param_name, _ in module.named_parameters():
                    loaded.add(f"{prefix_dot}{param_name}")
                continue

            if isinstance(module, StackedColumnParallelLinear):
                pop_missing_shards = getattr(module, "pop_missing_shards", None)
                if callable(pop_missing_shards):
                    weights_to_load.update(
                        f"{prefix_dot}{shard_id}" for shard_id in pop_missing_shards()
                    )
            if (
                isinstance(module, RoutedExperts)
                and getattr(module.moe_config, "is_act_and_mul", True)
                and (w13_weight_type := getattr(module, "w13_weight_type", None))
                is not None
                and (
                    shard_weight_type := getattr(
                        w13_weight_type, "shard_weight_type", None
                    )
                )
            ):
                for shard_id in ("w1", "w3"):
                    if shard_id not in shard_weight_type:
                        weights_to_load.add(f"{prefix_dot}w13_weight.{shard_id}")

        for alias_names in aliases_by_param.values():
            if any(alias in loaded for alias in alias_names):
                loaded.update(alias_names)

        weights_not_loaded = weights_to_load - loaded
        if weights_not_loaded:
            raise ValueError(
                "Following weights were not initialized from "
                f"checkpoint: {weights_not_loaded}"
            )

    def _load_and_verify_weights(
        self,
        model: nn.Module,
        adapter: BaseGGUFWeightsAdapter,
        plan: GGUFLoadPlan,
        model_config: ModelConfig,
    ) -> None:
        loaded_weights = model.load_weights(
            self._iter_weights(adapter, plan, model_config),
        )
        self._verify_weights_loaded(model, loaded_weights, adapter)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        adapter, plan = self._prepare_adapter(model_config)
        self._load_and_verify_weights(model, adapter, plan, model_config)

    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        device_config = vllm_config.device_config
        adapter, plan = self._prepare_adapter(model_config)
        logger.debug("GGUF unquantized modules: %s", plan.unquantized_modules)
        vllm_config.quant_config = cast(GGUFConfig, vllm_config.quant_config)
        vllm_config.quant_config.unquantized_modules.extend(plan.unquantized_modules)
        vllm_config.quant_config.register_linear_layouts(
            plan.linear_layouts,
            prefix=prefix,
        )

        target_device = torch.device(device_config.device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(
                    vllm_config=vllm_config,
                    model_config=model_config,
                    prefix=prefix,
                )
                recursive_replace_vocab_modules(
                    model,
                    vllm_config.quant_config,
                    prefix=prefix,
                )
            self._load_and_verify_weights(model, adapter, plan, model_config)
            process_weights_after_loading(model, model_config, target_device)
        return model
