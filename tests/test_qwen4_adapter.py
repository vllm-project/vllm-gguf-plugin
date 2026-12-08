# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import gguf
import torch

# The Qwen3.5 adapter is unrelated to Qwen4, but the package imports it at
# module load time.  vLLM 0.34 predates those config classes; the Qwen4 tests
# only need the Qwen4 adapter, so provide inert placeholders when absent.
if importlib.util.find_spec("vllm.transformers_utils.configs.qwen3_5") is None:
    qwen35 = types.ModuleType("vllm.transformers_utils.configs.qwen3_5")
    qwen35.Qwen3_5Config = type("Qwen3_5Config", (), {})
    qwen35_moe = types.ModuleType("vllm.transformers_utils.configs.qwen3_5_moe")
    qwen35_moe.Qwen3_5MoeConfig = type("Qwen3_5MoeConfig", (), {})
    sys.modules[qwen35.__name__] = qwen35
    sys.modules[qwen35_moe.__name__] = qwen35_moe

from vllm_gguf_plugin.weights_adapter import qwen4 as qwen4_module
from vllm_gguf_plugin.weights_adapter.qwen4 import Qwen4GGUFAdapter, _ple_fp8_shards

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_gguf_tensor_names.txt"
NAMES = [line.strip() for line in FIXTURE.read_text().splitlines() if line.strip()]
# The PLE table is the only tensor in the second split shard.
if "per_layer_token_embd.weight" not in NAMES:
    NAMES.append("per_layer_token_embd.weight")


def _text_config(**overrides):
    values = {
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _config(model_type="qwen4_moe", **overrides):
    text = _text_config(**overrides)
    return SimpleNamespace(
        model_type=model_type,
        get_text_config=lambda: text,
    )


def _files():
    return SimpleNamespace(all_files=())


def _adapter():
    return Qwen4GGUFAdapter()


def test_qwen4_adapter_matches_qwen4_model_types():
    for model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"):
        assert Qwen4GGUFAdapter.matches(_config(model_type))
    assert not Qwen4GGUFAdapter.matches(_config("qwen3_moe"))
    assert Qwen4GGUFAdapter.architecture(_config()) == "Qwen4ExpForCausalLM"


def test_qwen4_name_map_covers_all_published_tensors(monkeypatch):
    monkeypatch.setattr(qwen4_module, "get_gguf_tensor_names", lambda _files: NAMES)
    model_config = SimpleNamespace(hf_config=_config())
    name_map = _adapter().build_name_map(_files(), model_config)

    # Block 40 is the MTP/NextN draft and is intentionally not part of the
    # target model's weight map.
    assert len(name_map) == 882
    assert all(not name.startswith("blk.40.") for name in name_map)
    assert name_map["token_embd.weight"] == "model.embed_tokens.weight"
    assert (
        name_map["per_layer_token_embd.weight"]
        == "model.layers.1.ple.ple_embedding.ngram_embedding.pending.weight"
    )
    assert (
        name_map["blk.3.indexer.q_proj.weight"]
        == "model.layers.3.self_attn.indexer.index_qk_proj.q"
    )
    assert (
        name_map["blk.0.attn_qkv_gate.weight"]
        == "model.layers.0.linear_attn.in_proj_qkvz.weight"
    )
    assert (
        name_map["blk.0.ssm_beta_alpha.weight"]
        == "model.layers.0.linear_attn.in_proj_ba.weight"
    )
    assert (
        name_map["blk.0.hc_attn_down_inject.weight"]
        == "model.layers.0.attn_hyper_connection."
        "input_mix_weight_down_block_inject.weight"
    )
    # Every layer tensor of the target model maps to a distinct destination,
    # except the two indexer halves, which are fused in transform_weights.
    destinations = list(name_map.values())
    duplicates = {
        name
        for name in destinations
        if destinations.count(name) > 1 and ".index_qk_proj." not in name
    }
    assert not duplicates


def test_qwen4_transform_splits_fused_gdn_qkvz():
    adapter = _adapter()
    config = _config()
    # [out, in] as returned by GGUFReader for this tensor.
    weight = torch.zeros((12288, 2048), dtype=torch.uint8)
    out = dict(
        adapter.transform_weights(
            [("model.layers.0.linear_attn.in_proj_qkvz.weight", weight)],
            SimpleNamespace(hf_config=config),
        )
    )
    assert out["model.layers.0.linear_attn.in_proj_qkv.weight"].shape == (8192, 2048)
    assert out["model.layers.0.linear_attn.in_proj_z.weight"].shape == (4096, 2048)


def test_qwen4_transform_splits_fused_gdn_ba():
    adapter = _adapter()
    config = _config()
    weight = torch.zeros((64, 2048), dtype=torch.uint8)
    out = dict(
        adapter.transform_weights(
            [("model.layers.0.linear_attn.in_proj_ba.weight", weight)],
            SimpleNamespace(hf_config=config),
        )
    )
    assert out["model.layers.0.linear_attn.in_proj_b.weight"].shape == (32, 2048)
    assert out["model.layers.0.linear_attn.in_proj_a.weight"].shape == (32, 2048)


def test_qwen4_transform_fuses_indexer_qk():
    adapter = _adapter()
    config = _config()
    q = torch.zeros((512, 2048), dtype=torch.uint8)
    k = torch.zeros((128, 2048), dtype=torch.uint8)
    out = dict(
        adapter.transform_weights(
            [
                ("model.layers.3.self_attn.indexer.index_qk_proj.q", q),
                ("model.layers.3.self_attn.indexer.index_qk_proj.k", k),
            ],
            SimpleNamespace(hf_config=config),
        )
    )
    assert out["model.layers.3.self_attn.indexer.index_qk_proj.weight"].shape == (
        640,
        2048,
    )


def test_qwen4_ple_table_becomes_fp8_shards():
    config = _text_config(split_ngram_parts=4)
    weight = torch.arange(8 * 128, dtype=torch.float16).reshape(8, 128)
    original = weight.clone()
    shards = dict(_ple_fp8_shards(weight, None, config))
    assert sorted(shards) == [0, 1, 2, 3]
    assert all(shard.shape == (2, 128) for shard in shards.values())
    assert all(shard.dtype == torch.float8_e4m3fn for shard in shards.values())
    expected = original.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(torch.cat(list(shards.values())).float(), expected.float())
    assert torch.equal(weight, original)


def test_qwen4_quantized_ple_table_dequantizes_per_shard():
    config = _text_config(split_ngram_parts=3)
    values = torch.linspace(-2.0, 2.0, 6 * 64).reshape(6, 64)
    qtype = gguf.GGMLQuantizationType.Q8_0
    packed = torch.from_numpy(gguf.quants.quantize(values.numpy(), qtype))
    shards = dict(_ple_fp8_shards(packed, int(qtype), config))
    assert sorted(shards) == [0, 1, 2]
    assert all(shard.shape == (2, 64) for shard in shards.values())
    whole = gguf.quants.dequantize(packed.numpy(), qtype).reshape(6, 64)
    expected = torch.from_numpy(whole).to(torch.float8_e4m3fn)
    assert torch.equal(torch.cat(list(shards.values())).float(), expected.float())


def test_qwen4_splits_hyper_connection_down_and_inject():
    adapter = _adapter()
    config = _config(hc_lowrank=256, hc_count=4)
    weight = torch.zeros((260, 8192), dtype=torch.float16)
    name = (
        "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    )
    out = dict(
        adapter.transform_weights(
            [(name, weight)],
            SimpleNamespace(hf_config=config),
        )
    )
    assert out[
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
    ].shape == (256, 8192)
    assert out[
        "model.layers.0.attn_hyper_connection.block_inject_weight.weight"
    ].shape == (4, 8192)
