# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterable

import torch

from .base import DiffusionGGUFAdapter, gguf_quant_weights_iterator


class MiniMaxH3DiffusionGGUFAdapter(DiffusionGGUFAdapter):
    """GGUF adapter for the MiniMax H3 DiT.

    The GGUF keeps the native H3 tensor names, so vLLM-Omni's H3 loader applies
    its own grouped-QKV reorder and fc1 gate/up split. Both act on output rows,
    which GGUF stores as whole byte rows.
    """

    @staticmethod
    def is_compatible(
        model_class_name: str | None,
        model_type: str | None,
    ) -> bool:
        del model_type
        return bool(model_class_name and model_class_name.startswith("MiniMaxH3"))

    def weights_iterator(self) -> Iterable[tuple[str, torch.Tensor]]:
        yield from gguf_quant_weights_iterator(self.gguf_file)


class MiniMaxH3TextEncoderGGUFAdapter(DiffusionGGUFAdapter):
    """GGUF adapter for the MiniMax H3 Qwen3-VL text encoder.

    The GGUF holds the retained decoder layers under ``model.*`` and the vision
    tower under ``visual.*``; H3's encoder loader takes the Hugging Face
    Qwen3-VL names and applies its own QKV and gate/up fusion.
    """

    source_prefix = "text_encoder."
    source_subfolder = "text_encoder"

    @staticmethod
    def is_compatible(
        model_class_name: str | None,
        model_type: str | None,
    ) -> bool:
        del model_type
        return bool(model_class_name and model_class_name.startswith("MiniMaxH3"))

    @staticmethod
    def _hf_name(name: str) -> str:
        if name.startswith("visual."):
            return "model." + name
        if name.startswith("model.") and not name.startswith("model.language_model."):
            return "model.language_model." + name.removeprefix("model.")
        return name

    def weights_iterator(self) -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in gguf_quant_weights_iterator(self.gguf_file):
            yield self._hf_name(name), tensor
