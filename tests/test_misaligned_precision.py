# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired native cuBLAS accumulation settings on identical misaligned F16 input."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as Q


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_misaligned_precision_pair(monkeypatch, seed):
    from vllm_gguf_plugin import ops
    from vllm_gguf_plugin.quantization.linear import _fused_mul_mat_gguf

    rng = np.random.default_rng(seed)
    source = torch.from_numpy(
        rng.standard_normal(64 * 256 + 1, dtype=np.float32)
    ).half()
    x_cpu = torch.from_numpy(rng.standard_normal((1, 256), dtype=np.float32)).half()
    storage = source.cuda()
    weight = storage[1:].view(64, 256)
    x = x_cpu.cuda()
    assert ops.dense_supported_methods(weight, x, int(Q.F16), 64) == ops.DENSE_BLAS
    reference = x_cpu.double() @ source[1:].view(64, 256).double().T
    values = {}
    for mode in ["auto", "f32"]:
        monkeypatch.setenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE", mode)
        monkeypatch.setenv("VLLM_GGUF_CUDA_DENSE_KERNEL", "upstream")
        actual = _fused_mul_mat_gguf(x, weight, int(Q.F16))
        direct = ops.ggml_dense_blas(weight, x, int(Q.F16), 64)
        torch.testing.assert_close(actual, direct, atol=0, rtol=0)
        got = actual.cpu()
        assert torch.isfinite(got).all()
        error = got.double() - reference
        values[mode] = dict(
            output=got.tolist(),
            max_abs=float(error.abs().max()),
            normalized_l2=float(error.norm() / reference.norm()),
        )
        if mode == "f32":
            torch.testing.assert_close(got, reference.half())
    artifact = os.environ.get("B456_PRECISION_JSONL")
    if artifact:
        with Path(artifact).open("a") as out:
            out.write(
                json.dumps(
                    dict(
                        seed=seed,
                        shape=[64, 256],
                        weight_offset_elements=1,
                        reference_fp64=reference.tolist(),
                        settings=values,
                        strict_f32_reference_passed=True,
                        native_blas_route_exact=True,
                    )
                )
                + "\n"
            )
