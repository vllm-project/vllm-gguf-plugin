# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
import torch.nn as nn
import vllm.model_executor.parameter as parameter_module
from transformers import Qwen3Config
from vllm.config import set_current_vllm_config
from vllm.config.load import LoadConfig
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.model_loader import get_model_loader

from vllm_gguf_plugin import GGUFConfig, GGUFModelLoader, register
from vllm_gguf_plugin.gguf_files import GGUFModelFiles
from vllm_gguf_plugin.loader import GGUFLoadPlan
from vllm_gguf_plugin.quantization.params import GGUFUninitializedWeightParameter
from vllm_gguf_plugin.weights_adapter import BaseGGUFWeightsAdapter


class _StubAdapter(BaseGGUFWeightsAdapter):
    def __init__(self, extra_unquantized_modules: tuple[str, ...] = ()) -> None:
        self.extra_unquantized_modules = extra_unquantized_modules

    @classmethod
    def matches(cls, config) -> bool:
        del config
        return True

    def build_name_map(self, files, model_config) -> dict[str, str]:
        del files, model_config
        return {}


class _DummyKVCacheMethod(BaseKVCacheMethod):
    def __init__(self) -> None:
        super().__init__(quant_config=None)


def test_load_weights_raises_on_missing_parameter(monkeypatch):
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.loaded_param = nn.Parameter(torch.ones(4))
            self.missing_norm = nn.Parameter(torch.ones(4))
            self.empty_placeholder = nn.Parameter(torch.empty(0))

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            loaded: set[str] = set()
            params = dict(self.named_parameters())
            for name, tensor in weights:
                params[name].data.copy_(tensor)
                loaded.add(name)
            return loaded

    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter = _StubAdapter()
    plan = GGUFLoadPlan(
        files=GGUFModelFiles(backbone=("dummy.gguf",)),
        name_map={},
        unquantized_modules=(),
        linear_layouts={},
    )
    monkeypatch.setattr(loader, "_prepare_adapter", lambda mc: (adapter, plan))
    monkeypatch.setattr(
        loader,
        "_iter_weights",
        lambda a, p, mc: [("loaded_param", torch.full((4,), 2.0))],
    )

    model = _ToyModel()
    with pytest.raises(
        ValueError,
        match=r"Following weights were not initialized from checkpoint:.*missing_norm",
    ):
        loader.load_weights(model, model_config=SimpleNamespace())


def test_verify_weights_handles_uninitialized_and_tied_parameters():
    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter = _StubAdapter()

    class _TiedFirstHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            shared = nn.Parameter(torch.ones(8, 4))
            # Register lm_head before model.embed_tokens so named_parameters()
            # picks lm_head.weight while GGUF loads model.embed_tokens.weight.
            self.lm_head = nn.Module()
            self.lm_head.weight = shared
            self.model = nn.Module()
            self.model.embed_tokens = nn.Module()
            self.model.embed_tokens.weight = shared

    tied_model = _TiedFirstHeadModel()
    loader._verify_weights_loaded(tied_model, {"model.embed_tokens.weight"}, adapter)

    with pytest.raises(ValueError, match="lm_head.weight"):
        loader._verify_weights_loaded(tied_model, set(), adapter)

    class _UninitQuantModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qweight = GGUFUninitializedWeightParameter(requires_grad=False)

    with pytest.raises(ValueError, match="qweight"):
        loader._verify_weights_loaded(_UninitQuantModel(), set(), adapter)


def test_verify_weights_exempts_kv_cache_and_extra_unquantized_modules():
    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter = _StubAdapter(extra_unquantized_modules=("embed_tokens", "lm_head"))

    class _MtpLikeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(8, 4)
            self.lm_head = nn.Linear(4, 8, bias=False)
            self.attn = nn.Module()
            self.attn.quant_method = _DummyKVCacheMethod()
            self.attn.k_scale = nn.Parameter(torch.ones(1))
            self.fc = nn.Linear(8, 4, bias=False)

    model = _MtpLikeModel()
    loader._verify_weights_loaded(model, {"fc.weight"}, adapter)

    with pytest.raises(ValueError, match=r"fc\.weight"):
        loader._verify_weights_loaded(model, set(), adapter)


def test_verify_weights_detects_missing_stacked_and_tuple_shards(monkeypatch):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter = _StubAdapter()

    class _QkvHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv_proj = QKVParallelLinear(
                hidden_size=4,
                head_size=2,
                total_num_heads=2,
                total_num_kv_heads=2,
                bias=False,
                quant_config=GGUFConfig.from_config({}),
                disable_tp=True,
            )

    holder = _QkvHolder()
    for shard_id in ("k", "v"):
        holder.qkv_proj.weight_loader_v2(
            holder.qkv_proj.weight, torch.ones((4, 4), dtype=torch.uint8), shard_id
        )
        holder.qkv_proj.weight_loader_v2(
            holder.qkv_proj.weight_type,
            torch.tensor(8, dtype=torch.uint8),
            shard_id,
        )

    with pytest.raises(ValueError, match=r"qkv_proj\.weight\.q"):
        loader._verify_weights_loaded(
            holder, {"qkv_proj.weight", "qkv_proj.weight_type"}, adapter
        )

    # Tuple shard_id (0, 1, 2) + single shard_id 3 (as in Qwen3.5 in_proj_qkvz)
    # must pass when complete and fail when shard 3 is missing.
    class _GdnHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkvz = MergedColumnParallelLinear(
                input_size=4,
                output_sizes=[4, 4, 4, 4],
                bias=False,
                quant_config=GGUFConfig.from_config({}),
                disable_tp=True,
            )

    gdn_ok = _GdnHolder()
    gdn_ok.in_proj_qkvz.weight_loader_v2(
        gdn_ok.in_proj_qkvz.weight,
        torch.ones((12, 4), dtype=torch.uint8),
        (0, 1, 2),
    )
    gdn_ok.in_proj_qkvz.weight_type.weight_loader(
        gdn_ok.in_proj_qkvz.weight_type,
        torch.tensor(8, dtype=torch.uint8),
        (0, 1, 2),
    )
    gdn_ok.in_proj_qkvz.weight_loader_v2(
        gdn_ok.in_proj_qkvz.weight, torch.ones((4, 4), dtype=torch.uint8), 3
    )
    gdn_ok.in_proj_qkvz.weight_type.weight_loader(
        gdn_ok.in_proj_qkvz.weight_type, torch.tensor(8, dtype=torch.uint8), 3
    )
    loader._verify_weights_loaded(
        gdn_ok, {"in_proj_qkvz.weight", "in_proj_qkvz.weight_type"}, adapter
    )

    gdn_missing = _GdnHolder()
    gdn_missing.in_proj_qkvz.weight_loader_v2(
        gdn_missing.in_proj_qkvz.weight,
        torch.ones((12, 4), dtype=torch.uint8),
        (0, 1, 2),
    )
    gdn_missing.in_proj_qkvz.weight_type.weight_loader(
        gdn_missing.in_proj_qkvz.weight_type,
        torch.tensor(8, dtype=torch.uint8),
        (0, 1, 2),
    )
    with pytest.raises(ValueError, match=r"in_proj_qkvz\.weight\.3"):
        loader._verify_weights_loaded(
            gdn_missing,
            {"in_proj_qkvz.weight", "in_proj_qkvz.weight_type"},
            adapter,
        )


def test_verify_weights_detects_missing_routed_experts_w13_shard():
    loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
    adapter = _StubAdapter()

    class _FakeExperts(RoutedExperts):
        def __init__(self, *, is_act_and_mul: bool) -> None:
            nn.Module.__init__(self)
            self.moe_config = SimpleNamespace(is_act_and_mul=is_act_and_mul)
            self.w13_weight = nn.Parameter(torch.ones(2, 8, 4))
            self.w13_weight_type = nn.Parameter(
                torch.ones(1, dtype=torch.uint8), requires_grad=False
            )
            self.w13_weight_type.shard_weight_type = {"w3": 8}
            self.w2_weight = nn.Parameter(torch.ones(2, 4, 4))
            self.w2_weight_type = nn.Parameter(
                torch.ones(1, dtype=torch.uint8), requires_grad=False
            )

    gated = _FakeExperts(is_act_and_mul=True)
    loaded_names = {
        "w13_weight",
        "w13_weight_type",
        "w2_weight",
        "w2_weight_type",
    }
    with pytest.raises(ValueError, match=r"w13_weight\.w1"):
        loader._verify_weights_loaded(gated, loaded_names, adapter)

    gated.w13_weight_type.shard_weight_type["w1"] = 8
    loader._verify_weights_loaded(gated, loaded_names, adapter)

    non_gated = _FakeExperts(is_act_and_mul=False)
    non_gated.w13_weight_type.shard_weight_type = {"w1": 8}
    loader._verify_weights_loaded(non_gated, loaded_names, adapter)


def _write_synthetic_qwen3_gguf(
    path: Path,
    *,
    quant: str = "Q8_0",
    omit: tuple[str, ...] = (),
    tied: bool = True,
) -> None:
    writer = gguf.GGUFWriter(str(path), "qwen3")
    hidden_size, intermediate_size, num_layers, vocab_size = 64, 128, 2, 128
    num_heads, num_kv_heads, head_dim = 2, 2, 32
    writer.add_context_length(128)
    writer.add_embedding_length(hidden_size)
    writer.add_feed_forward_length(intermediate_size)
    writer.add_block_count(num_layers)
    writer.add_head_count(num_heads)
    writer.add_head_count_kv(num_kv_heads)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_freq_base(10000.0)

    rng = np.random.default_rng(0)

    def add_tensor(name: str, shape: tuple[int, ...], *, is_norm: bool = False) -> None:
        if name in omit:
            return
        arr = (
            np.full(shape, 0.25, dtype=np.float32)
            if is_norm
            else (rng.standard_normal(shape, dtype=np.float32) * 0.05)
        )
        if is_norm or quant == "F16":
            writer.add_tensor(
                name,
                arr.astype(np.float16),
                raw_dtype=gguf.GGMLQuantizationType.F16,
            )
        else:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    add_tensor("token_embd.weight", (vocab_size, hidden_size))
    if not tied:
        add_tensor("output.weight", (vocab_size, hidden_size))
    add_tensor("output_norm.weight", (hidden_size,), is_norm=True)
    for layer_idx in range(num_layers):
        add_tensor(f"blk.{layer_idx}.attn_norm.weight", (hidden_size,), is_norm=True)
        add_tensor(f"blk.{layer_idx}.ffn_norm.weight", (hidden_size,), is_norm=True)
        add_tensor(f"blk.{layer_idx}.attn_q_norm.weight", (head_dim,), is_norm=True)
        add_tensor(f"blk.{layer_idx}.attn_k_norm.weight", (head_dim,), is_norm=True)
        add_tensor(
            f"blk.{layer_idx}.attn_q.weight", (num_heads * head_dim, hidden_size)
        )
        add_tensor(
            f"blk.{layer_idx}.attn_k.weight", (num_kv_heads * head_dim, hidden_size)
        )
        add_tensor(
            f"blk.{layer_idx}.attn_v.weight", (num_kv_heads * head_dim, hidden_size)
        )
        add_tensor(
            f"blk.{layer_idx}.attn_output.weight", (hidden_size, num_heads * head_dim)
        )
        add_tensor(f"blk.{layer_idx}.ffn_gate.weight", (intermediate_size, hidden_size))
        add_tensor(f"blk.{layer_idx}.ffn_up.weight", (intermediate_size, hidden_size))
        add_tensor(f"blk.{layer_idx}.ffn_down.weight", (hidden_size, intermediate_size))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_gguf_model_loader_end_to_end_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    register()
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")

    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    ).save_pretrained(hf_dir)

    dist_file = tmp_path / "dist_init"
    created_dist = not torch.distributed.is_initialized()
    if created_dist:
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{dist_file}",
            local_rank=0,
            backend="nccl",
        )

    def _load(gguf_file: Path) -> nn.Module:
        vllm_config = EngineArgs(
            model=str(gguf_file),
            hf_config_path=str(hf_dir),
            config_format="hf",
            dtype="float16",
            enforce_eager=True,
            skip_tokenizer_init=True,
        ).create_engine_config()
        loader = get_model_loader(vllm_config.load_config)
        with set_current_vllm_config(vllm_config):
            ensure_model_parallel_initialized(1, 1)
            return loader.load_model(
                vllm_config=vllm_config,
                model_config=vllm_config.model_config,
            )

    try:
        intact_q8_tied = tmp_path / "intact_q8_tied.gguf"
        _write_synthetic_qwen3_gguf(intact_q8_tied, quant="Q8_0", tied=True)
        _load(intact_q8_tied)

        intact_q8_untied = tmp_path / "intact_q8_untied.gguf"
        _write_synthetic_qwen3_gguf(intact_q8_untied, quant="Q8_0", tied=False)
        _load(intact_q8_untied)

        intact_f16_tied = tmp_path / "intact_f16_tied.gguf"
        _write_synthetic_qwen3_gguf(intact_f16_tied, quant="F16", tied=True)
        _load(intact_f16_tied)

        missing_norm = tmp_path / "missing_norm.gguf"
        _write_synthetic_qwen3_gguf(
            missing_norm, quant="Q8_0", omit=("blk.0.ffn_norm.weight",)
        )
        with pytest.raises(
            ValueError,
            match=r"model\.layers\.0\.post_attention_layernorm\.weight",
        ):
            _load(missing_norm)

        missing_q_shard = tmp_path / "missing_q_shard.gguf"
        _write_synthetic_qwen3_gguf(
            missing_q_shard, quant="Q8_0", omit=("blk.1.attn_q.weight",)
        )
        with pytest.raises(
            ValueError,
            match=r"model\.layers\.1\.self_attn\.qkv_proj\.weight\.q",
        ):
            _load(missing_q_shard)
    finally:
        if created_dist:
            destroy_model_parallel()
            destroy_distributed_environment()
