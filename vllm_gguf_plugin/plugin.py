# SPDX-License-Identifier: Apache-2.0

from functools import wraps
from pathlib import Path

import vllm.engine.arg_utils as arg_utils_module
import vllm.transformers_utils.config as config_module
from vllm.config.load import LoadConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.model_loader import (
    _LOAD_FORMAT_TO_MODEL_LOADER,
    get_model_loader,
    register_model_loader,
)
from vllm.transformers_utils.config import get_config_parser, register_config_parser

from .config_parser import GGUFConfigParser
from .gguf_utils import check_gguf_file, is_gguf, is_remote_gguf, split_remote_gguf
from .loader import GGUFModelLoader
from .quantization import DiffusionGGUFConfig, GGUFConfig
from .weights_adapter.diffusion.integration import _patch_diffusers_loader

logger = init_logger(__name__)

OOTGGUFConfig = GGUFConfig
OOTGGUFModelLoader = GGUFModelLoader


def _is_gguf_reference(model: str | None) -> bool:
    if not model:
        return False
    return model.endswith(".gguf") or is_remote_gguf(model) or is_gguf(model)


def _get_gguf_config_source(
    model: str,
    tokenizer: str | None,
    hf_config_path: str | None,
) -> str:
    if hf_config_path is not None:
        return hf_config_path
    if tokenizer is not None and not _is_gguf_reference(tokenizer):
        return tokenizer
    if is_remote_gguf(model):
        repo_id, _ = split_remote_gguf(model)
        return repo_id
    if check_gguf_file(model):
        return str(Path(model).parent)
    return model


def _check_local_gguf_config_bundle(gguf_model: str) -> None:
    """Fail fast when a local GGUF file has no config bundle to serve from.

    Only the offline-decidable case is checked: the GGUF file's own
    directory has no ``config.json`` and no ``--hf-config-path`` or
    ``--tokenizer`` was given, so config loading would fail much later
    with an unrelated error. Explicit ``--hf-config-path`` setups are
    never rejected: pointing at the original model repo is the supported
    remedy when the GGUF directory does not carry the config files.
    """
    if not check_gguf_file(gguf_model):
        return
    model_dir = Path(gguf_model).parent
    if (model_dir / "config.json").is_file():
        return
    raise ValueError(
        f"No config.json next to the GGUF file {gguf_model}. vLLM serves a"
        " GGUF model from the original model's Hugging Face config and"
        " tokenizer files. Place the original model's config.json (and"
        " tokenizer / chat-template files) in the same directory as the"
        " GGUF file, or point at the original model with --hf-config-path,"
        " e.g. --hf-config-path Qwen/Qwen3-0.6B."
    )


def _patch_engine_args() -> None:
    if getattr(EngineArgs, "_gguf_create_model_config_patched", False):
        return

    original_create_model_config = EngineArgs.create_model_config

    @wraps(original_create_model_config)
    def create_model_config(self, *args, **kwargs):
        if _is_gguf_reference(self.model):
            gguf_model = self.model
            if self.quantization is None:
                self.quantization = "gguf"
            if self.load_format == "auto":
                self.load_format = "gguf"
            if self.config_format == "auto":
                self.config_format = "gguf"
            if not self.model_weights:
                self.model_weights = gguf_model
            if self.served_model_name is None:
                self.served_model_name = [gguf_model]
            # Preserve original GGUF path for config_parser vision stripping
            # (the HF config is resolved from the config source, not the GGUF)
            import vllm_gguf_plugin.config_parser as _cp_mod
            _cp_mod._last_gguf_path = str(gguf_model)
            config_source = _get_gguf_config_source(
                gguf_model,
                self.tokenizer if isinstance(self.tokenizer, str) else None,
                self.hf_config_path,
            )
            explicit_config_source = self.hf_config_path is not None or (
                isinstance(self.tokenizer, str)
                and not _is_gguf_reference(self.tokenizer)
            )
            if not explicit_config_source:
                _check_local_gguf_config_bundle(gguf_model)
            # ModelConfig resolves the HF config and the generation config
            # from `hf_config_path` in preference to `model`, and the
            # tokenizer would otherwise default to the GGUF file itself.
            if self.hf_config_path is None:
                self.hf_config_path = config_source
            if self.tokenizer is None or _is_gguf_reference(self.tokenizer):
                self.tokenizer = config_source
            # ModelConfig validates `model` as a Hugging Face repo id, which a
            # GGUF file path is not. The weights are read from `model_weights`;
            # name them here so the startup log still shows what is served.
            logger.info("Serving GGUF weights %s (config: %s)", gguf_model, config_source)
            self.model = config_source
        return original_create_model_config(self, *args, **kwargs)

    EngineArgs.create_model_config = create_model_config
    EngineArgs._gguf_create_model_config_patched = True

    original_create_speculative_config = EngineArgs.create_speculative_config

    @wraps(original_create_speculative_config)
    def create_speculative_config(self, *args, **kwargs):
        configured_model = getattr(self, "spec_model", None)
        if self.speculative_config is not None:
            configured_model = configured_model or self.speculative_config.get("model")

        # A standalone MTP GGUF has draft weights but no Hugging Face config.
        # Build the draft config from the target's config, then point its
        # weights at the explicit GGUF file. The MTP adapter loads only nextn.
        explicit_gguf_draft = (
            configured_model is not None
            and _is_gguf_reference(configured_model)
            and _is_gguf_reference(self.model_weights)
            and self.speculative_config is not None
            and self.speculative_config.get("method") == "mtp"
        )
        if explicit_gguf_draft:
            target_model_config = args[0] if args else kwargs["target_model_config"]
            saved_spec_model = self.spec_model
            saved_spec_config = self.speculative_config
            self.spec_model = None
            self.speculative_config = {
                **saved_spec_config,
                "model": target_model_config.model,
                "quantization": "gguf",
            }
            try:
                config = original_create_speculative_config(self, *args, **kwargs)
            finally:
                self.spec_model = saved_spec_model
                self.speculative_config = saved_spec_config
        else:
            config = original_create_speculative_config(self, *args, **kwargs)
        gguf_model = self.model_weights
        if (
            config is not None
            and config.method == "mtp"
            and _is_gguf_reference(gguf_model)
        ):
            if configured_model is None:
                config.draft_model_config.model_weights = gguf_model
            elif explicit_gguf_draft:
                config.draft_model_config.model_weights = configured_model
        return config

    EngineArgs.create_speculative_config = create_speculative_config


def _patch_speculator_probe() -> None:
    if getattr(arg_utils_module, "_gguf_speculator_probe_patched", False):
        return

    original_maybe_override = arg_utils_module.maybe_override_with_speculators

    @wraps(original_maybe_override)
    def maybe_override_with_speculators(model, tokenizer, *args, **kwargs):
        if _is_gguf_reference(model):
            return model, tokenizer, kwargs.get("vllm_speculative_config")
        return original_maybe_override(model, tokenizer, *args, **kwargs)

    arg_utils_module.maybe_override_with_speculators = maybe_override_with_speculators
    config_module.maybe_override_with_speculators = maybe_override_with_speculators
    arg_utils_module._gguf_speculator_probe_patched = True
    config_module._gguf_speculator_probe_patched = True


def _register_omni_diffusion_quantization() -> None:
    try:
        from vllm_omni.quantization import register_quantization_override
    except ImportError:
        return

    register_quantization_override("gguf", lambda **kw: DiffusionGGUFConfig(**kw))


def register() -> None:
    """Register the out-of-tree GGUF integration."""
    register_quantization_config("gguf")(GGUFConfig)
    _register_omni_diffusion_quantization()

    if "gguf" not in _LOAD_FORMAT_TO_MODEL_LOADER or not isinstance(
        get_model_loader(LoadConfig(load_format="gguf")), GGUFModelLoader
    ):
        register_model_loader("gguf")(GGUFModelLoader)

    try:
        parser = get_config_parser("gguf")
    except ValueError:
        parser = None
    if not isinstance(parser, GGUFConfigParser):
        register_config_parser("gguf")(GGUFConfigParser)
    _patch_engine_args()
    _patch_speculator_probe()
    _patch_diffusers_loader()
