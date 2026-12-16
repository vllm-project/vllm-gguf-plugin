# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the MiniMax H3 diffusion GGUF adapters."""

from __future__ import annotations

import gguf
import numpy as np
import pytest
import torch
from torch import nn

from vllm_gguf_plugin.weights_adapter.diffusion import (
    DiffusionWeightSource,
    MiniMaxH3DiffusionGGUFAdapter,
    MiniMaxH3TextEncoderGGUFAdapter,
    get_diffusion_gguf_adapter,
    get_diffusion_gguf_component_adapter,
    load_diffusion_gguf_weights,
)

pytestmark = [pytest.mark.cpu]


def _write_gguf(path, tensors: dict[str, np.ndarray]) -> str:
    writer = gguf.GGUFWriter(str(path), "minimax_h3")
    for name, value in tensors.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def test_h3_adapters_selected_by_pipeline_class():
    assert isinstance(
        get_diffusion_gguf_adapter("dit.gguf", "MiniMaxH3Pipeline", None),
        MiniMaxH3DiffusionGGUFAdapter,
    )
    assert isinstance(
        get_diffusion_gguf_component_adapter(
            "te.gguf", "text_encoder.", "MiniMaxH3Pipeline", None
        ),
        MiniMaxH3TextEncoderGGUFAdapter,
    )
    with pytest.raises(ValueError, match="No GGUF adapter for component"):
        get_diffusion_gguf_component_adapter(
            "te.gguf", "text_encoder.", "QwenImagePipeline", None
        )


def test_text_encoder_names_map_to_qwen3_vl_checkpoint_names(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm_gguf_plugin.weights_adapter.diffusion.minimax_h3 as h3_module

    monkeypatch.setattr(
        h3_module,
        "gguf_quant_weights_iterator",
        lambda _path: iter(
            [
                ("model.layers.0.self_attn.q_proj.weight_type", torch.tensor(12)),
                ("model.embed_tokens.weight", torch.ones(1)),
                ("model.layers.0.self_attn.q_proj.weight", torch.ones(1)),
                ("visual.blocks.0.attn.qkv.weight", torch.ones(1)),
            ]
        ),
    )

    names = [
        name
        for name, _ in MiniMaxH3TextEncoderGGUFAdapter("te.gguf").weights_iterator()
    ]

    assert names == [
        "model.language_model.layers.0.self_attn.q_proj.weight_type",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.visual.blocks.0.attn.qkv.weight",
    ]


class _TwoComponentModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Linear(2, 2, bias=False)
        self.text_encoder = nn.Linear(2, 2, bias=False)

    def load_weights(self, weights) -> set[str]:
        params = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            params[name].data.copy_(tensor)
            loaded.add(name)
        return loaded


def _patch_loader(monkeypatch: pytest.MonkeyPatch, adapters: dict[str, object]):
    import vllm_gguf_plugin.weights_adapter.diffusion.loader as loader_module

    monkeypatch.setattr(
        loader_module, "resolve_gguf_model_path", lambda **kw: kw["gguf_model"]
    )
    monkeypatch.setattr(
        loader_module,
        "get_diffusion_gguf_adapter",
        lambda path, *a, **kw: adapters[path],
    )
    monkeypatch.setattr(
        loader_module,
        "get_diffusion_gguf_component_adapter",
        lambda path, *a, **kw: adapters[path],
    )


class _Adapter:
    def __init__(self, value: float) -> None:
        self.value = value

    def weights_iterator(self):
        yield "weight", torch.full((2, 2), self.value)


def test_component_gguf_replaces_hf_weights_for_that_component(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_loader(monkeypatch, {"dit.gguf": _Adapter(1.0), "te.gguf": _Adapter(2.0)})
    model = _TwoComponentModel()
    hf_calls: list[str | None] = []

    def hf_fn(source):
        hf_calls.append(source.subfolder)
        return iter(())

    loaded = load_diffusion_gguf_weights(
        gguf_model="dit.gguf",
        model=model,
        model_class_name="MiniMaxH3Pipeline",
        model_type=None,
        sources=[
            DiffusionWeightSource(prefix="transformer.", subfolder="transformer"),
            DiffusionWeightSource(prefix="text_encoder.", subfolder="text_encoder"),
        ],
        hf_weights_fn=hf_fn,
        component_gguf_models={"text_encoder": "te.gguf"},
    )

    assert loaded == {"transformer.weight", "text_encoder.weight"}
    assert hf_calls == []
    assert torch.equal(model.text_encoder.weight, torch.full((2, 2), 2.0))


def test_component_gguf_without_weight_source_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_loader(monkeypatch, {"dit.gguf": _Adapter(1.0), "te.gguf": _Adapter(2.0)})

    with pytest.raises(ValueError, match="without a weight source"):
        load_diffusion_gguf_weights(
            gguf_model="dit.gguf",
            model=_TwoComponentModel(),
            model_class_name="MiniMaxH3Pipeline",
            model_type=None,
            sources=[
                DiffusionWeightSource(prefix="transformer.", subfolder="transformer")
            ],
            hf_weights_fn=lambda source: iter(()),
            component_gguf_models={"text_encoder": "te.gguf"},
        )
