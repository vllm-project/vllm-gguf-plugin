# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness and state-machine boundary tests for tiled SoA weight repacking."""

from __future__ import annotations

import gguf
import numpy as np
import pytest
import torch
import vllm.model_executor.layers.linear as linear_module
import vllm.model_executor.layers.vocab_parallel_embedding as vocab_embedding_module
import vllm.model_executor.parameter as parameter_module
from gguf import GGMLQuantizationType
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

import vllm_gguf_plugin.ops as ops
import vllm_gguf_plugin.quantization.params as gguf_params_module
from vllm_gguf_plugin.plugin import OOTGGUFConfig, register
from vllm_gguf_plugin.quantization.diffusion_config import DiffusionGGUFConfig
from vllm_gguf_plugin.quantization.fused_moe import _fused_moe_gguf
from vllm_gguf_plugin.quantization.linear import _fused_mul_mat_gguf
from vllm_gguf_plugin.quantization.utils import MMQ_QUANT_TYPES
from vllm_gguf_plugin.repack import try_repack_tensor

REPACK_TYPES = [
    GGMLQuantizationType.Q8_0,
    GGMLQuantizationType.Q4_0,
    GGMLQuantizationType.Q4_K,
    GGMLQuantizationType.Q5_K,
    GGMLQuantizationType.IQ4_XS,
    GGMLQuantizationType.Q6_K,
]


def _synthesize_quant_array(
    rows: int,
    cols: int,
    qtype: GGMLQuantizationType,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if qtype in (GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_0):
        fp32 = rng.standard_normal((rows, cols), dtype=np.float32) * 0.25
        return np.ascontiguousarray(gguf.quants.quantize(fp32, qtype))

    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    assert cols % block_size == 0
    n_blocks = rows * (cols // block_size)
    raw = rng.integers(0, 256, size=(n_blocks, type_size), dtype=np.uint8)
    if qtype == GGMLQuantizationType.Q4_K:
        d = rng.uniform(1e-4, 4e-4, size=(n_blocks, 1)).astype(np.float16)
        dmin = rng.uniform(1e-4, 3e-4, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:4] = np.concatenate([d, dmin], axis=1).view(np.uint8)
    elif qtype == GGMLQuantizationType.Q5_K:
        d = rng.uniform(0.5e-4, 2e-4, size=(n_blocks, 1)).astype(np.float16)
        dmin = rng.uniform(1e-4, 3e-4, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:4] = np.concatenate([d, dmin], axis=1).view(np.uint8)
    elif qtype == GGMLQuantizationType.Q6_K:
        sc = rng.integers(-16, 16, size=(n_blocks, 16), dtype=np.int8)
        d = rng.uniform(2e-4, 6e-4, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 192:208] = sc.view(np.uint8)
        raw[:, 208:210] = d.view(np.uint8)
    elif qtype == GGMLQuantizationType.IQ4_XS:
        d = rng.uniform(3e-5, 9e-5, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8)
    elif qtype == GGMLQuantizationType.Q3_K:
        d = rng.uniform(2e-4, 6e-4, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 108:110] = d.view(np.uint8)
    else:
        raise NotImplementedError(f"Unsupported test quant synthesizer: {qtype}")
    return np.ascontiguousarray(raw.reshape(rows, -1))


def _make_quant_weight(
    rows: int,
    cols: int,
    qtype: GGMLQuantizationType,
    seed: int = 42,
) -> torch.Tensor:
    qbytes = _synthesize_quant_array(rows, cols, qtype, seed)
    return torch.from_numpy(qbytes).to(device="cuda", dtype=torch.uint8)


def _make_quant_moe_weight(
    experts: int,
    rows: int,
    cols: int,
    qtype: GGMLQuantizationType,
    seed: int = 123,
) -> torch.Tensor:
    qbytes = _synthesize_quant_array(experts * rows, cols, qtype, seed)
    return (
        torch.from_numpy(qbytes)
        .reshape(experts, rows, -1)
        .to(device="cuda", dtype=torch.uint8)
    )


@pytest.mark.parametrize("qtype", REPACK_TYPES)
def test_brick_traits_zero_expansion_and_guards(qtype: GGMLQuantizationType):
    rows, cols = 32, 256
    w = _make_quant_weight(rows, cols, qtype)
    assert ops.ggml_can_repack(int(qtype), rows, cols)
    w_rp, ok = try_repack_tensor(w, int(qtype))
    assert ok
    assert w_rp.shape == w.shape
    assert w_rp.dtype == torch.uint8
    assert w_rp.nbytes == w.nbytes
    # Repacked bytes must actually differ from AoS layout.
    assert not torch.equal(w_rp, w)

    # Unaligned row count (12 is neither a multiple of 8 nor 16) must be rejected.
    w_bad_row = _make_quant_weight(12, 256, qtype)
    assert not ops.ggml_can_repack(int(qtype), 12, 256)
    _, ok_bad = try_repack_tensor(w_bad_row, int(qtype))
    assert not ok_bad

    # Unaligned K column count (< 256) must be rejected cleanly.
    if qtype in (GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_0):
        w_bad_col = _make_quant_weight(32, 128, qtype)
        assert not ops.ggml_can_repack(int(qtype), 32, 128)
        _, ok_bad_col = try_repack_tensor(w_bad_col, int(qtype))
        assert not ok_bad_col

    # Unsupported format (Q3_K) must be rejected cleanly.
    assert not ops.ggml_can_repack(int(GGMLQuantizationType.Q3_K), 32, 256)


@pytest.mark.parametrize(
    "qtype,rows,cols",
    [
        # Non-32-multiple rows exercising MMQ need_check clamping
        (GGMLQuantizationType.Q8_0, 24, 256),
        (GGMLQuantizationType.Q4_0, 40, 256),
        (GGMLQuantizationType.Q4_K, 48, 512),
        (GGMLQuantizationType.Q5_K, 24, 512),
        (GGMLQuantizationType.IQ4_XS, 48, 512),
        (GGMLQuantizationType.Q6_K, 48, 512),
        # Realistic hidden dimensions across all 6 formats
        (GGMLQuantizationType.Q8_0, 256, 1024),
        (GGMLQuantizationType.Q4_0, 256, 1024),
        (GGMLQuantizationType.Q4_K, 256, 1024),
        (GGMLQuantizationType.Q5_K, 256, 1024),
        (GGMLQuantizationType.IQ4_XS, 256, 1024),
        (GGMLQuantizationType.Q6_K, 256, 1024),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_dense_gemv_and_mmq_equivalence(
    qtype: GGMLQuantizationType,
    rows: int,
    cols: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)
    w = _make_quant_weight(rows, cols, qtype)
    w_rp, ok = try_repack_tensor(w, int(qtype))
    assert ok

    tol = {
        torch.float32: (1e-3, 1e-3),
        torch.float16: (1.5e-2, 1.5e-2),
        torch.bfloat16: (3e-2, 3e-2),
    }[dtype]

    # Sweep GEMV NCOLS={1, 2, 4, 8} + tail batches
    for m in (1, 2, 3, 4, 7, 8, 13):
        x = torch.randn((m, cols), device="cuda", dtype=dtype) * 0.5
        ref = ops.ggml_mul_mat_vec_a8(w, x, int(qtype), rows, repacked=False)
        out = ops.ggml_mul_mat_vec_a8(w_rp, x, int(qtype), rows, repacked=True)
        torch.testing.assert_close(out, ref, atol=tol[0], rtol=tol[1])

    # Sweep MMQ MX={8, 16, 32} + tail batches (plus end-to-end _fused_mul_mat_gguf)
    for m in (5, 9, 16, 19, 32, 83, 128):
        x = torch.randn((m, cols), device="cuda", dtype=dtype) * 0.5
        if int(qtype) in MMQ_QUANT_TYPES:
            ref = ops.ggml_mul_mat_a8(w, x, int(qtype), rows, repacked=False)
        else:
            # Stock plugin lacks CUDA MMQ for IQ4_XS; compare against Q8_1 GEMV ref
            ref = ops.ggml_mul_mat_vec_a8(w, x, int(qtype), rows, repacked=False)
        out = ops.ggml_mul_mat_a8(w_rp, x, int(qtype), rows, repacked=True)
        torch.testing.assert_close(out, ref, atol=tol[0], rtol=tol[1])

        ref_fused = _fused_mul_mat_gguf(x, w, int(qtype), repacked=False)
        out_fused = _fused_mul_mat_gguf(x, w_rp, int(qtype), repacked=True)
        # Dequantize+GEMM vs Q8_1 MMQ for IQ4_XS differs slightly by Q8_1 input quant
        fused_tol = (3e-2, 3e-2) if qtype == GGMLQuantizationType.IQ4_XS else tol
        torch.testing.assert_close(
            out_fused, ref_fused, atol=fused_tol[0], rtol=fused_tol[1]
        )


@pytest.mark.parametrize("qtype", REPACK_TYPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_moe_vec_and_mmq_equivalence(
    qtype: GGMLQuantizationType,
    dtype: torch.dtype,
):
    torch.manual_seed(7)
    experts, inter, hidden, top_k = 8, 256, 256, 2
    w13 = _make_quant_moe_weight(experts, 2 * inter, hidden, qtype, seed=11)
    w2 = _make_quant_moe_weight(experts, hidden, inter, qtype, seed=22)
    w13_rp, ok13 = try_repack_tensor(w13, int(qtype))
    w2_rp, ok2 = try_repack_tensor(w2, int(qtype))
    assert ok13 and ok2

    tol = (2.5e-2, 2.5e-2) if dtype == torch.float16 else (5e-2, 5e-2)

    # Sweep tokens=1 (ungrouped), tokens=8 & 24 (grouped), tokens=80 (MMQ)
    for num_tokens in (1, 8, 24, 80):
        x = torch.randn((num_tokens, hidden), device="cuda", dtype=dtype) * 0.3
        logits = torch.randn((num_tokens, experts), device="cuda", dtype=torch.float32)
        topk_weights, topk_ids = torch.topk(
            torch.softmax(logits, dim=-1), top_k, dim=-1
        )
        topk_weights = topk_weights.to(dtype)
        topk_ids = topk_ids.to(torch.int32)

        ref_vec = ops.ggml_moe_a8_vec(
            x, w13, topk_ids, top_k, int(qtype), 2 * inter, num_tokens, False
        )
        out_vec = ops.ggml_moe_a8_vec(
            x, w13_rp, topk_ids, top_k, int(qtype), 2 * inter, num_tokens, True
        )
        torch.testing.assert_close(out_vec, ref_vec, atol=tol[0], rtol=tol[1])

        block_m = ops.ggml_moe_get_block_size(int(qtype), repacked=True)
        sorted_ids, exp_ids, num_padded = moe_align_block_size(
            topk_ids, block_m, experts
        )
        if int(qtype) in MMQ_QUANT_TYPES:
            ref_mmq = ops.ggml_moe_a8(
                x,
                w13,
                sorted_ids,
                exp_ids,
                num_padded,
                int(qtype),
                2 * inter,
                top_k,
                num_tokens,
                False,
            )
        else:
            ref_mmq = ref_vec
        out_mmq = ops.ggml_moe_a8(
            x,
            w13_rp,
            sorted_ids,
            exp_ids,
            num_padded,
            int(qtype),
            2 * inter,
            top_k,
            num_tokens,
            True,
        )
        torch.testing.assert_close(out_mmq, ref_mmq, atol=tol[0], rtol=tol[1])

        ref_e2e = _fused_moe_gguf(
            x,
            w13,
            w2,
            topk_weights,
            topk_ids,
            int(qtype),
            int(qtype),
            "silu",
            False,
            False,
        )
        out_e2e = _fused_moe_gguf(
            x,
            w13_rp,
            w2_rp,
            topk_weights,
            topk_ids,
            int(qtype),
            int(qtype),
            "silu",
            True,
            True,
        )
        torch.testing.assert_close(out_e2e, ref_e2e, atol=tol[0], rtol=tol[1])


@torch.inference_mode()
def test_moe_partial_repack_narrow_intermediate():
    """Verify mixed repacked1=True, repacked2=False when w2 cols < 256."""
    torch.manual_seed(17)
    qtype = GGMLQuantizationType.Q4_0
    experts, inter, hidden, top_k = 4, 128, 256, 2
    w13 = _make_quant_moe_weight(experts, 2 * inter, hidden, qtype, seed=31)
    w2 = _make_quant_moe_weight(experts, hidden, inter, qtype, seed=32)
    w13_rp, ok13 = try_repack_tensor(w13, int(qtype))
    w2_rp, ok2 = try_repack_tensor(w2, int(qtype))
    assert ok13 and not ok2

    for num_tokens in (4, 80):
        x = torch.randn((num_tokens, hidden), device="cuda", dtype=torch.float16) * 0.3
        logits = torch.randn((num_tokens, experts), device="cuda", dtype=torch.float32)
        topk_weights, topk_ids = torch.topk(
            torch.softmax(logits, dim=-1), top_k, dim=-1
        )
        topk_weights = topk_weights.to(torch.float16)
        topk_ids = topk_ids.to(torch.int32)
        ref = _fused_moe_gguf(
            x,
            w13,
            w2,
            topk_weights,
            topk_ids,
            int(qtype),
            int(qtype),
            "silu",
            False,
            False,
        )
        out = _fused_moe_gguf(
            x,
            w13_rp,
            w2_rp,
            topk_weights,
            topk_ids,
            int(qtype),
            int(qtype),
            "silu",
            True,
            False,
        )
        torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)


def _patch_tp_single_rank(monkeypatch) -> None:
    register()
    for mod in (
        parameter_module,
        vocab_embedding_module,
        linear_module,
        gguf_params_module,
    ):
        if hasattr(mod, "get_tensor_model_parallel_rank"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        if hasattr(mod, "get_tensor_model_parallel_world_size"):
            monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)
        if hasattr(mod, "tensor_model_parallel_all_reduce"):
            monkeypatch.setattr(mod, "tensor_model_parallel_all_reduce", lambda x: x)


@torch.inference_mode()
def test_layer_hooks_mixed_and_uniform_merged(monkeypatch):
    _patch_tp_single_rank(monkeypatch)
    torch.manual_seed(99)
    x_shared = torch.randn((4, 256), device="cuda", dtype=torch.float16) * 0.4

    def build_and_run_qkv(
        enable_repack: str,
    ) -> tuple[torch.Tensor, QKVParallelLinear]:
        monkeypatch.setenv("VLLM_GGUF_REPACK_WEIGHTS", enable_repack)
        with torch.device("cuda"):
            layer = QKVParallelLinear(
                hidden_size=256,
                head_size=64,
                total_num_heads=4,
                total_num_kv_heads=2,
                bias=False,
                quant_config=OOTGGUFConfig.from_config({}),
                params_dtype=torch.float16,
                disable_tp=True,
            )
        wq = _make_quant_weight(256, 256, GGMLQuantizationType.Q4_K, seed=1)
        wk = _make_quant_weight(128, 256, GGMLQuantizationType.Q3_K, seed=2)
        wv = _make_quant_weight(128, 256, GGMLQuantizationType.Q6_K, seed=3)
        layer.weight_loader_v2(layer.weight, wq, "q")
        layer.weight_loader_v2(layer.weight, wk, "k")
        layer.weight_loader_v2(layer.weight, wv, "v")
        for sid, qtype in (
            ("q", GGMLQuantizationType.Q4_K),
            ("k", GGMLQuantizationType.Q3_K),
            ("v", GGMLQuantizationType.Q6_K),
        ):
            layer.weight_loader_v2(
                layer.weight_type,
                torch.tensor(int(qtype), dtype=torch.uint8),
                sid,
            )
        layer.quant_method.process_weights_after_loading(layer)
        out, _ = layer(x_shared)
        return out, layer

    out_off, layer_off = build_and_run_qkv("0")
    out_on, layer_on = build_and_run_qkv("1")
    assert layer_off.gguf_mixed_shard_specs is None
    assert layer_on.gguf_mixed_shard_specs == [
        ("_gguf_repacked_shard_q", int(GGMLQuantizationType.Q4_K), True),
        ("_gguf_repacked_shard_k", int(GGMLQuantizationType.Q3_K), False),
        ("_gguf_repacked_shard_v", int(GGMLQuantizationType.Q6_K), True),
    ]
    torch.testing.assert_close(out_on, out_off, atol=2e-2, rtol=2e-2)

    monkeypatch.setenv("VLLM_GGUF_REPACK_WEIGHTS", "1")
    with torch.device("cuda"):
        gate_up = MergedColumnParallelLinear(
            input_size=256,
            output_sizes=[128, 128],
            bias=False,
            quant_config=OOTGGUFConfig.from_config({}),
            params_dtype=torch.float16,
            disable_tp=True,
        )
    w0 = _make_quant_weight(128, 256, GGMLQuantizationType.Q4_K, seed=7)
    w1 = _make_quant_weight(128, 256, GGMLQuantizationType.Q4_K, seed=8)
    gate_up.weight_loader_v2(gate_up.weight, w0, 0)
    gate_up.weight_loader_v2(gate_up.weight, w1, 1)
    for sid in (0, 1):
        gate_up.weight_loader_v2(
            gate_up.weight_type,
            torch.tensor(int(GGMLQuantizationType.Q4_K), dtype=torch.uint8),
            sid,
        )
    gate_up.quant_method.process_weights_after_loading(gate_up)
    assert gate_up.gguf_repacked is True


@torch.inference_mode()
def test_layer_hooks_embedding_and_diffusion_isolation(monkeypatch):
    _patch_tp_single_rank(monkeypatch)
    monkeypatch.setenv("VLLM_GGUF_REPACK_WEIGHTS", "1")

    with torch.device("cuda"):
        emb = VocabParallelEmbedding(
            num_embeddings=64,
            embedding_dim=256,
            params_dtype=torch.float16,
            quant_config=OOTGGUFConfig.from_config({}),
        )
    w_emb = _make_quant_weight(64, 256, GGMLQuantizationType.Q8_0, seed=5)
    emb.weight.weight_loader(emb.weight, w_emb)
    emb.weight_type.weight_loader(
        emb.weight_type,
        torch.tensor(int(GGMLQuantizationType.Q8_0), dtype=torch.uint8),
    )
    emb.quant_method.process_weights_after_loading(emb)
    assert not getattr(emb, "gguf_repacked", False)
    ids = torch.tensor([0, 7, 31, 63], device="cuda", dtype=torch.long)
    assert emb(ids).shape == (4, 256)

    with torch.device("cuda"):
        diff_lin = RowParallelLinear(
            input_size=256,
            output_size=64,
            bias=False,
            quant_config=DiffusionGGUFConfig(),
            params_dtype=torch.float16,
            disable_tp=True,
        )
    w_diff = _make_quant_weight(64, 256, GGMLQuantizationType.Q8_0, seed=6)
    diff_lin.weight_loader_v2(diff_lin.weight, w_diff)
    diff_lin.weight_loader_v2(
        diff_lin.weight_type,
        torch.tensor(int(GGMLQuantizationType.Q8_0), dtype=torch.uint8),
    )
    diff_lin.quant_method.process_weights_after_loading(diff_lin)
    assert not getattr(diff_lin, "gguf_repacked", False)
    x_diff = torch.randn((2, 3, 256), device="cuda", dtype=torch.float16)
    diff_out, _ = diff_lin(x_diff)
    assert diff_out.shape == (2, 3, 64)


@torch.inference_mode()
def test_moe_negative_expert_id_cudagraph_padding_safety():
    w13 = _make_quant_moe_weight(4, 64, 256, GGMLQuantizationType.Q4_K, seed=31)
    w13_rp, ok = try_repack_tensor(w13, int(GGMLQuantizationType.Q4_K))
    assert ok
    x = torch.randn((4, 256), device="cuda", dtype=torch.float16)
    ti = torch.tensor(
        [[0, 1], [-1, -1], [2, -1], [-1, 3]], device="cuda", dtype=torch.int32
    )
    out = ops.ggml_moe_a8_vec(
        x, w13_rp, ti, 2, int(GGMLQuantizationType.Q4_K), 64, 4, True
    )
    for padded_pair in (2, 3, 5, 6):
        assert torch.all(out[padded_pair] == 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_iq4_xs_repacked_dequantize_and_large_prefill(dtype: torch.dtype):
    qtype = int(GGMLQuantizationType.IQ4_XS)
    w = _make_quant_weight(64, 512, GGMLQuantizationType.IQ4_XS, seed=37)
    w_rp, ok = try_repack_tensor(w, qtype)
    assert ok
    ref_dq = ops.ggml_dequantize(w, qtype, 64, 512, dtype)
    got_dq = ops.ggml_dequantize(w_rp, qtype, 64, 512, dtype, True)
    torch.testing.assert_close(got_dq, ref_dq, rtol=0, atol=0)
    if dtype != torch.float32:
        x = torch.randn((128, 512), device="cuda", dtype=dtype)
        ref_y = _fused_mul_mat_gguf(x, w, qtype, False)
        got_y = _fused_mul_mat_gguf(x, w_rp, qtype, True)
        torch.testing.assert_close(got_y, ref_y, rtol=0, atol=0)
