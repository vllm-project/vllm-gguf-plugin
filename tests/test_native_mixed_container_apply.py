# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native mixed-container CUDA ops with an independent CPU oracle."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as Q

from tests.test_mixed_container_apply import _single_rank


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
@pytest.mark.parametrize("dense_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "activation_dtype", [torch.bfloat16, torch.float16, torch.float32]
)
@pytest.mark.parametrize("qtype", [Q.Q4_0, Q.Q6_K])
@pytest.mark.parametrize(
    "lead_shape,with_bias", [((1,), False), ((2, 3), True), ((0,), True)]
)
def test_native_mixed_container_apply(
    monkeypatch, dense_dtype, activation_dtype, qtype, lead_shape, with_bias
):
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.quantization.linear import GGUFLinearMethod
    from vllm_gguf_plugin.quantization.params import GGUFWeightParameter

    _single_rank(monkeypatch)
    monkeypatch.setenv("VLLM_GGUF_CUDA_DENSE_KERNEL", "upstream")
    rng = np.random.default_rng(456)
    rows, cols = 2, 256
    if qtype == Q.Q4_0:
        packed = gguf.quantize(
            rng.standard_normal((rows, cols), dtype=np.float32), qtype
        )
    else:
        packed = rng.integers(0, 256, (rows, 210), dtype=np.uint8)
        packed[:, -2:] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    dense = torch.from_numpy(rng.standard_normal((3, cols), dtype=np.float32)).to(
        dense_dtype
    )
    raw = torch.from_numpy(packed.copy())
    sources = {0: raw.cuda(), 1: dense.cuda(), 2: raw.flip(0).contiguous().cuda()}
    weight = GGUFWeightParameter(
        data=torch.empty(0, dtype=torch.uint8, device="cuda"),
        weight_loader=lambda *args: None,
        input_dim=1,
        output_dim=0,
        tensor_shape=(7, cols),
    )
    order = [2, 0, 1]
    weight.data_container = [sources[i] for i in order]
    weight.shard_id = order.copy()
    weight.shard_id_map = {i: order.index(i) for i in order}
    layer = torch.nn.Module()
    layer.register_parameter("weight", weight)
    layer.weight_type = SimpleNamespace(
        weight_type=qtype, shard_weight_type={0: qtype, 2: qtype}
    )
    method = GGUFLinearMethod(None)
    method._create_padded_weight_param(layer)
    assert layer.weight.shard_id == [0, 1, 2]
    assert layer.weight.shard_dtype_map == {1: dense_dtype}

    native_weights = []
    for i in [0, 1, 2]:
        offset, nrows, row_bytes = layer.weight.shard_storage_map[i]
        assert offset % sources[i].element_size() == 0
        block = layer.weight.narrow(0, offset, nrows * row_bytes)
        matrix = block.view(sources[i].dtype).view_as(sources[i])
        torch.testing.assert_close(matrix, sources[i], atol=0, rtol=0)
        native_weights.append(matrix)
    x_cpu = torch.from_numpy(
        rng.standard_normal((*lead_shape, cols), dtype=np.float32) * 0.1
    ).to(activation_dtype)
    x = x_cpu.cuda()
    bias_cpu = torch.arange(7, dtype=activation_dtype) / 8 if with_bias else None
    bias = bias_cpu.cuda() if bias_cpu is not None else None
    actual = method.apply(layer, x, bias)
    assert actual.shape == (*lead_shape, 7)
    assert actual.dtype == activation_dtype

    max_abs = normalized_l2 = 0.0
    if x.numel():
        float_type = {
            torch.bfloat16: Q.BF16,
            torch.float16: Q.F16,
            torch.float32: Q.F32,
        }[dense_dtype]
        # Compare merged routing to independent real per-shard CUDA calls.
        routed = torch.cat(
            [
                ops.ggml_dense(w, x.reshape(-1, cols), int(t), w.shape[0])
                for w, t in zip(native_weights, [qtype, float_type, qtype])
            ],
            dim=-1,
        )
        if bias is not None:
            routed.add_(bias)
        torch.testing.assert_close(actual.reshape_as(routed), routed, atol=0, rtol=0)
        matrices = [
            torch.from_numpy(gguf.dequantize(packed, qtype).copy()),
            dense.float(),
            torch.from_numpy(gguf.dequantize(packed[::-1].copy(), qtype).copy()),
        ]
        reference = torch.cat([x_cpu.float() @ matrix.T for matrix in matrices], dim=-1)
        if bias_cpu is not None:
            reference += bias_cpu.float()
        got = actual.cpu().float()
        assert torch.isfinite(got).all()
        # Same quantized-kernel reference bar as the author's native dense tests.
        torch.testing.assert_close(got, reference, atol=1.5, rtol=0.2)
        delta = (got - reference).double()
        max_abs = float(delta.abs().max())
        normalized_l2 = float(delta.norm() / reference.double().norm().clamp_min(1e-12))
    artifact = os.environ.get("B456_RESULTS_JSONL")
    if artifact:
        with Path(artifact).open("a") as out:
            out.write(
                json.dumps(
                    dict(
                        qtype=qtype.name,
                        dense_dtype=str(dense_dtype),
                        activation_dtype=str(activation_dtype),
                        shape=list(lead_shape),
                        bias=with_bias,
                        max_abs=max_abs,
                        normalized_l2=normalized_l2,
                        merged_vs_individual_native_exact=True,
                    )
                )
                + "\n"
            )
