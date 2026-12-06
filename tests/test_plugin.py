# SPDX-License-Identifier: Apache-2.0

import gc
import weakref

import pytest
import torch
import vllm.engine.arg_utils as arg_utils_module
import vllm.model_executor.layers.linear as linear_module
import vllm.model_executor.layers.vocab_parallel_embedding as vocab_embedding_module
import vllm.model_executor.parameter as parameter_module
import vllm.transformers_utils.config as config_module
from transformers import PretrainedConfig
from vllm.config.load import LoadConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.linear import (
    WEIGHT_LOADER_V2_SUPPORTED,
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader import get_model_loader
from vllm.transformers_utils.config import get_config_parser

import vllm_gguf_plugin.config_parser as gguf_config_parser_module
import vllm_gguf_plugin.quantization as gguf_quantization
import vllm_gguf_plugin.quantization.params as gguf_params_module
from vllm_gguf_plugin import OOTGGUFConfig, OOTGGUFModelLoader, register
from vllm_gguf_plugin.config_parser import GGUFConfigParser
from vllm_gguf_plugin.quantization import (
    GGUFUninitializedParameter,
    GGUFWeightParameter,
    GGUFWeightTypeParameter,
)


def test_register_overrides_gguf_config():
    register()

    quant_config = get_quantization_config("gguf")

    assert quant_config is OOTGGUFConfig


def test_register_overrides_gguf_loader():
    register()

    model_loader = get_model_loader(LoadConfig(load_format="gguf"))

    assert isinstance(model_loader, OOTGGUFModelLoader)


def test_register_is_idempotent():
    register()
    register()

    assert get_quantization_config("gguf") is OOTGGUFConfig
    assert isinstance(
        get_model_loader(LoadConfig(load_format="gguf")), OOTGGUFModelLoader
    )
    assert isinstance(get_config_parser("gguf"), GGUFConfigParser)


def test_oot_config_reuses_in_tree_behavior():
    quant_config = OOTGGUFConfig.from_config({})

    assert isinstance(quant_config, OOTGGUFConfig)
    assert quant_config.get_name() == "gguf"
    assert repr(quant_config) == "GGUFConfig()"


def test_supported_act_dtypes_includes_bfloat16():
    quant_config = OOTGGUFConfig.from_config({})
    supported = quant_config.get_supported_act_dtypes()

    assert torch.half in supported
    assert torch.bfloat16 in supported
    assert torch.float32 in supported


def test_gguf_linear_uses_weight_loader_v2(monkeypatch):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    quant_config = OOTGGUFConfig.from_config({})
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        quant_config=quant_config,
        disable_tp=True,
    )

    assert "GGUFLinearMethod" in WEIGHT_LOADER_V2_SUPPORTED
    assert isinstance(layer.weight, GGUFUninitializedParameter)
    assert isinstance(layer.weight_type, GGUFUninitializedParameter)
    assert layer.weight.weight_loader.__name__.endswith("weight_loader_v2")

    layer.weight_loader_v2(layer.weight, torch.ones((4, 4), dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight, 2 * torch.ones((4, 4), dtype=torch.uint8), 1)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(4, dtype=torch.uint8), 1)

    assert isinstance(layer.weight, GGUFUninitializedParameter)
    assert len(layer.weight.data_container) == 2
    assert isinstance(layer.weight_type, GGUFUninitializedParameter)

    layer.quant_method.process_weights_after_loading(layer)

    assert isinstance(layer.weight, GGUFWeightParameter)
    assert isinstance(layer.weight_type, GGUFWeightTypeParameter)
    assert layer.weight.shard_id == [0, 1]
    assert layer.weight_type.shard_weight_type == {0: 3, 1: 4}


def test_gguf_embedding_uses_plugin_weight_loader(monkeypatch):
    monkeypatch.setattr(
        vocab_embedding_module, "get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        vocab_embedding_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    layer = VocabParallelEmbedding(
        num_embeddings=10,
        embedding_dim=4,
        org_num_embeddings=10,
        padding_size=8,
        quant_config=OOTGGUFConfig.from_config({}),
    )

    loaded_weight = torch.arange(60, dtype=torch.uint8).reshape(10, 6)
    layer.weight.weight_loader(layer.weight, loaded_weight)
    layer.weight_type.weight_loader(
        layer.weight_type, torch.tensor(7, dtype=torch.uint8)
    )
    layer.quant_method.process_weights_after_loading(layer)

    assert isinstance(layer.weight, GGUFWeightParameter)
    assert isinstance(layer.weight_type, GGUFWeightTypeParameter)
    assert layer.weight.shape == (16, 6)
    assert torch.equal(layer.weight[:10], loaded_weight)
    assert torch.equal(layer.weight[10:], torch.zeros((6, 6), dtype=torch.uint8))
    assert torch.equal(layer.weight_type, torch.tensor([7], dtype=torch.uint8))
    assert layer.weight_type.weight_type == 7


def test_gguf_linear_same_type_shards_skip_concat(monkeypatch):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    quant_config = OOTGGUFConfig.from_config({})
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        quant_config=quant_config,
        disable_tp=True,
    )
    layer.weight_loader_v2(layer.weight, torch.ones((4, 4), dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight, 2 * torch.ones((4, 4), dtype=torch.uint8), 1)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 1)
    layer.quant_method.process_weights_after_loading(layer)

    assert isinstance(layer.weight, torch.nn.Parameter)
    calls: list[tuple[tuple[int, ...], int]] = []

    def fake_fused_mul_mat_gguf(x, weight, weight_type):
        calls.append((tuple(weight.shape), weight_type))
        return torch.zeros(
            (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
        )

    monkeypatch.setattr(
        gguf_quantization, "fused_mul_mat_gguf", fake_fused_mul_mat_gguf
    )
    out = layer.quant_method.apply(layer, torch.ones((2, 4), dtype=torch.float32))

    assert calls == [((8, 4), 3)]
    assert out.shape == (2, 8)


def test_gguf_linear_flattens_leading_dims(monkeypatch):
    """Batched inputs (e.g. from the Transformers modeling backend) reach the
    2D-only kernels flattened and come back with their leading dims."""
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    quant_config = OOTGGUFConfig.from_config({})
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        quant_config=quant_config,
        disable_tp=True,
    )
    layer.weight_loader_v2(layer.weight, torch.ones((4, 4), dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight, 2 * torch.ones((4, 4), dtype=torch.uint8), 1)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 1)
    layer.quant_method.process_weights_after_loading(layer)

    input_shapes: list[tuple[int, ...]] = []

    def fake_fused_mul_mat_gguf(x, weight, weight_type):
        input_shapes.append(tuple(x.shape))
        return torch.zeros(
            (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
        )

    monkeypatch.setattr(
        gguf_quantization, "fused_mul_mat_gguf", fake_fused_mul_mat_gguf
    )
    out = layer.quant_method.apply(layer, torch.ones((1, 3, 4), dtype=torch.float32))

    assert input_shapes == [(3, 4)]
    assert out.shape == (1, 3, 8)


def test_gguf_config_parser_uses_parent_dir_for_local_file(tmp_path, monkeypatch):
    gguf_path = tmp_path / "model.gguf"
    gguf_path.write_bytes(b"GGUF")
    calls = {}

    def fake_parse(
        self, model, trust_remote_code, revision=None, code_revision=None, **kwargs
    ):
        calls["model"] = model
        calls["trust_remote_code"] = trust_remote_code
        return {}, PretrainedConfig(model_type="qwen3_moe")

    monkeypatch.setattr(
        gguf_config_parser_module.HFConfigParser,
        "parse",
        fake_parse,
    )
    monkeypatch.setattr(
        gguf_config_parser_module,
        "maybe_patch_hf_config_from_gguf",
        lambda model, config: config,
    )

    config_dict, config = GGUFConfigParser().parse(gguf_path, trust_remote_code=False)

    assert calls["model"] == gguf_path.parent
    assert calls["trust_remote_code"] is False
    assert config_dict["norm_topk_prob"] is True
    assert config.architectures == ["Qwen3MoeForCausalLM"]


def test_gguf_config_parser_fallback_to_config_architectures(tmp_path, monkeypatch):
    gguf_path = tmp_path / "model.gguf"
    gguf_path.write_bytes(b"GGUF")

    def fake_parse(
        self, model, trust_remote_code, revision=None, code_revision=None, **kwargs
    ):
        cfg = PretrainedConfig(model_type="custom_or_new_model")
        cfg.architectures = ["DeepseekV4ForCausalLM"]
        return {}, cfg

    monkeypatch.setattr(
        gguf_config_parser_module.HFConfigParser,
        "parse",
        fake_parse,
    )
    monkeypatch.setattr(
        gguf_config_parser_module,
        "maybe_patch_hf_config_from_gguf",
        lambda model, config: config,
    )

    config_dict, config = GGUFConfigParser().parse(gguf_path, trust_remote_code=False)
    assert config_dict["architectures"] == ["DeepseekV4ForCausalLM"]
    assert config.architectures == ["DeepseekV4ForCausalLM"]


def test_register_sets_engine_args_for_gguf_model(monkeypatch):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    engine_args = EngineArgs(model="/tmp/model.gguf", tokenizer="/tmp/tokenizer")

    engine_args.create_model_config()

    assert captured["config_format"] == "gguf"
    # ModelConfig validates `model` as a Hugging Face repo id, which a GGUF
    # file path is not; the weights travel in `model_weights` and `model`
    # names the config source. The GGUF reference stays visible through
    # `model_weights` and the startup log line.
    assert captured["model"] == "/tmp/tokenizer"
    assert captured["hf_config_path"] == "/tmp/tokenizer"
    assert captured["tokenizer"] == "/tmp/tokenizer"
    assert captured["model_weights"] == "/tmp/model.gguf"
    assert captured["quantization"] == "gguf"
    assert engine_args.load_format == "gguf"


def test_local_gguf_model_reference_is_preserved(monkeypatch, tmp_path):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    gguf_path = tmp_path / "model.Q4_K_M.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 8)
    (tmp_path / "config.json").write_text("{}")
    engine_args = EngineArgs(model=str(gguf_path))

    engine_args.create_model_config()

    assert captured["model"] == str(tmp_path)
    assert captured["hf_config_path"] == str(tmp_path)
    assert captured["tokenizer"] == str(tmp_path)
    assert captured["model_weights"] == str(gguf_path)


def test_local_gguf_without_config_bundle_fails_fast(monkeypatch, tmp_path):
    register()

    def fake_model_config(**kwargs):
        raise AssertionError("config resolution must not run without config.json")

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    gguf_path = tmp_path / "model.Q4_K_M.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 8)
    engine_args = EngineArgs(model=str(gguf_path))

    with pytest.raises(ValueError, match="config.json"):
        engine_args.create_model_config()


def test_local_gguf_missing_config_ok_with_explicit_hf_config_path(
    monkeypatch, tmp_path
):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    gguf_path = tmp_path / "model.Q4_K_M.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 8)
    engine_args = EngineArgs(
        model=str(gguf_path),
        hf_config_path="Qwen/Qwen3-0.6B",
    )

    engine_args.create_model_config()

    assert captured["model"] == "Qwen/Qwen3-0.6B"
    assert captured["hf_config_path"] == "Qwen/Qwen3-0.6B"


def test_local_gguf_missing_config_ok_with_explicit_tokenizer(monkeypatch, tmp_path):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    gguf_path = tmp_path / "model.Q4_K_M.gguf"
    gguf_path.write_bytes(b"GGUF" + b"\x00" * 8)
    engine_args = EngineArgs(
        model=str(gguf_path),
        tokenizer="Qwen/Qwen3-0.6B",
    )

    engine_args.create_model_config()

    assert captured["model"] == "Qwen/Qwen3-0.6B"
    assert captured["tokenizer"] == "Qwen/Qwen3-0.6B"


def test_remote_gguf_reference_is_preserved(monkeypatch):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    engine_args = EngineArgs(model="Qwen/Qwen3-0.6B-GGUF:Q8_0")

    engine_args.create_model_config()

    assert captured["model"] == "Qwen/Qwen3-0.6B-GGUF"
    assert captured["hf_config_path"] == "Qwen/Qwen3-0.6B-GGUF"
    assert captured["tokenizer"] == "Qwen/Qwen3-0.6B-GGUF"


def test_explicit_hf_config_path_is_kept_for_gguf_model(monkeypatch):
    register()
    captured = {}

    def fake_model_config(**kwargs):
        captured.update(kwargs)
        return kwargs

    monkeypatch.setattr(arg_utils_module, "ModelConfig", fake_model_config)
    engine_args = EngineArgs(
        model="/tmp/model.gguf",
        hf_config_path="Qwen/Qwen3-0.6B",
    )

    engine_args.create_model_config()

    assert captured["model"] == "Qwen/Qwen3-0.6B"
    assert captured["hf_config_path"] == "Qwen/Qwen3-0.6B"
    assert captured["tokenizer"] == "Qwen/Qwen3-0.6B"


def test_register_skips_speculator_probe_for_gguf():
    register()

    model, tokenizer, speculative_config = (
        config_module.maybe_override_with_speculators(
            model="/tmp/model.gguf",
            tokenizer="/tmp/tokenizer",
            trust_remote_code=False,
            revision=None,
            vllm_speculative_config={"foo": "bar"},
            hf_token=None,
        )
    )

    assert model == "/tmp/model.gguf"
    assert tokenizer == "/tmp/tokenizer"
    assert speculative_config == {"foo": "bar"}


def test_gguf_qkv_shards_are_padded_in_qkv_order(monkeypatch):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    layer = QKVParallelLinear(
        hidden_size=4,
        head_size=2,
        total_num_heads=2,
        total_num_kv_heads=1,
        bias=False,
        quant_config=OOTGGUFConfig.from_config({}),
        disable_tp=True,
    )

    q = torch.full((4, 4), 1, dtype=torch.uint8)
    k = torch.full((2, 4), 2, dtype=torch.uint8)
    v = torch.full((2, 4), 3, dtype=torch.uint8)
    # Load out of canonical order to match GGUF tensor iteration order.
    layer.weight_loader_v2(layer.weight, k, "k")
    layer.weight_loader_v2(layer.weight, q, "q")
    layer.weight_loader_v2(layer.weight, v, "v")
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), "k")
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), "q")
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), "v")

    layer.quant_method.process_weights_after_loading(layer)

    assert layer.weight.shard_id == ["q", "k", "v"]
    assert layer.weight.shard_offset_map == {
        "q": (0, 4, 4),
        "k": (4, 6, 4),
        "v": (6, 8, 4),
    }
    assert torch.equal(layer.weight[:4], q)
    assert torch.equal(layer.weight[4:6], k)
    assert torch.equal(layer.weight[6:8], v)


def _patch_tp(monkeypatch, tp_rank: int, tp_size: int):
    """Fake a tp_size-way TP group without initializing a process group."""
    for module in (linear_module, parameter_module, gguf_params_module):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: tp_size
        )


def _load_merged_column_shard(monkeypatch, tp_rank, loaded_weight):
    register()
    _patch_tp(monkeypatch, tp_rank, tp_size=2)
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        quant_config=OOTGGUFConfig.from_config({}),
    )
    layer.weight_loader_v2(layer.weight, loaded_weight, 0)

    return layer.weight.data_container[0]


def _load_qkv_shard(monkeypatch, tp_rank, shard_id, loaded_weight):
    register()
    _patch_tp(monkeypatch, tp_rank, tp_size=2)
    layer = QKVParallelLinear(
        hidden_size=4,
        head_size=2,
        total_num_heads=4,
        total_num_kv_heads=2,
        bias=False,
        quant_config=OOTGGUFConfig.from_config({}),
    )
    layer.weight_loader_v2(layer.weight, loaded_weight, shard_id)

    return layer.weight.data_container[0]


def test_gguf_merged_column_shard_follows_tp_rank(monkeypatch):
    # output_sizes=[4, 4] over tp_size=2 gives shard_size=2, so each rank must
    # take a different half of the 4 rows the GGUF file holds for shard 0.
    loaded_weight = torch.arange(16, dtype=torch.uint8).reshape(4, 4)

    rank0 = _load_merged_column_shard(monkeypatch, 0, loaded_weight)
    rank1 = _load_merged_column_shard(monkeypatch, 1, loaded_weight)

    assert torch.equal(rank0, loaded_weight[0:2])
    assert torch.equal(rank1, loaded_weight[2:4])


def test_gguf_qkv_shard_follows_tp_rank(monkeypatch):
    # total_num_heads=4 and total_num_kv_heads=2 over tp_size=2 gives
    # num_kv_head_replicas=1, q shard_size=4 of 8 rows, k shard_size=2 of 4.
    q = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
    k = torch.arange(16, dtype=torch.uint8).reshape(4, 4)

    q_rank0 = _load_qkv_shard(monkeypatch, 0, "q", q)
    q_rank1 = _load_qkv_shard(monkeypatch, 1, "q", q)
    k_rank0 = _load_qkv_shard(monkeypatch, 0, "k", k)
    k_rank1 = _load_qkv_shard(monkeypatch, 1, "k", k)

    assert torch.equal(q_rank0, q[0:4])
    assert torch.equal(q_rank1, q[4:8])
    assert torch.equal(k_rank0, k[0:2])
    assert torch.equal(k_rank1, k[2:4])


def test_gguf_linear_preserves_cuda_weight_device(monkeypatch):
    if not torch.cuda.is_available():
        return

    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    with torch.device("cuda"):
        layer = MergedColumnParallelLinear(
            input_size=4,
            output_sizes=[4, 4],
            bias=False,
            quant_config=OOTGGUFConfig.from_config({}),
            disable_tp=True,
        )

    layer.weight_loader_v2(layer.weight, torch.ones((4, 4), dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight, 2 * torch.ones((4, 4), dtype=torch.uint8), 1)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 1)
    layer.quant_method.process_weights_after_loading(layer)

    assert layer.weight.device.type == "cuda"
    assert layer.weight_type.device.type == "cuda"


def test_gguf_merged_column_releases_shards_after_concat(monkeypatch):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    quant_config = OOTGGUFConfig.from_config({})
    layer = MergedColumnParallelLinear(
        input_size=4,
        output_sizes=[4, 4],
        bias=False,
        quant_config=quant_config,
        disable_tp=True,
    )
    layer.weight_loader_v2(layer.weight, torch.ones((4, 4), dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight, 2 * torch.ones((4, 4), dtype=torch.uint8), 1)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 0)
    layer.weight_loader_v2(layer.weight_type, torch.tensor(3, dtype=torch.uint8), 1)

    # The loading path keeps the pre-materialization parameter alive past
    # process_weights_after_loading; hold it here so the shards can only be
    # freed if materialization handed its containers over instead of copying.
    source_param = layer.weight
    shard_refs = [weakref.ref(shard) for shard in source_param.data_container]

    layer.quant_method.process_weights_after_loading(layer)
    gc.collect()

    assert layer.weight is not source_param
    assert not source_param.data_container
    assert all(ref() is None for ref in shard_refs)


def test_tied_lm_head_has_no_bias():
    """Tying returns the embedding as `lm_head`, which callers read `bias` from."""
    from vllm_gguf_plugin.quantization.vocal_embeds import GGUFEmbeddingMethod

    embed_tokens = torch.nn.Module()
    lm_head = GGUFEmbeddingMethod.tie_weights(None, torch.nn.Module(), embed_tokens)
    assert lm_head is embed_tokens
    assert lm_head.bias is None


def test_a_floating_shard_is_dispatched_as_its_dtype(monkeypatch):
    """Measured 06/12 on the Qwen4 IQ2_XXS build: the QSA `qkv_proj` fuses Q6_K shards
    with the indexer's bf16 halves, whose recorded type falls back to the layer's Q6_K;
    `ggml_dense` then refuses a bf16 tensor against a quantised type (route 0, the only
    one of the matrix). The bytes ARE bf16, so the type handed to the kernel is."""
    from gguf import GGMLQuantizationType

    from vllm_gguf_plugin.quantization import linear as gguf_linear

    sent: list[int] = []

    def fake_dense(weight, x, weight_type, row):
        sent.append(weight_type)
        return torch.zeros((x.shape[0], row), dtype=x.dtype, device=x.device)

    monkeypatch.setattr(gguf_linear.ops, "cuda_dense_kernel_mode", lambda: "auto")
    monkeypatch.setattr(gguf_linear.ops, "ggml_dense", fake_dense)
    x = torch.ones((2, 8), dtype=torch.bfloat16)
    for dtype, expected in ((torch.bfloat16, GGMLQuantizationType.BF16),
                            (torch.float16, GGMLQuantizationType.F16),
                            (torch.float32, GGMLQuantizationType.F32)):
        w = torch.ones((4, 8), dtype=dtype)
        gguf_linear._fused_mul_mat_gguf(x, w, int(GGMLQuantizationType.Q6_K))
        assert sent[-1] == int(expected)
    # a packed byte shard keeps the type it was recorded with
    gguf_linear._fused_mul_mat_gguf(
        x, torch.zeros((4, 8), dtype=torch.uint8), int(GGMLQuantizationType.Q6_K)
    )
    assert sent[-1] == int(GGMLQuantizationType.Q6_K)
