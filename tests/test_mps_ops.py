# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF op dispatch to vllm-metal's kernels for weights on MPS."""

from __future__ import annotations

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin import ops

QT = gguf.GGMLQuantizationType


def test_non_mps_weights_keep_the_existing_backends():
    assert ops._mps_ops(torch.zeros(1, 34, dtype=torch.uint8), int(QT.Q8_0)) is None


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_weights_dequantize_with_metal_kernels():
    pytest.importorskip("vllm_metal.pytorch_backend.gguf_ops")
    weight = np.random.default_rng(0).standard_normal((4, 64)).astype(np.float32)
    packed = gguf.quants.quantize(weight, QT.Q8_0)
    expected = torch.from_numpy(gguf.quants.dequantize(packed, QT.Q8_0))

    out = ops.ggml_dequantize(
        torch.from_numpy(packed).to("mps"), int(QT.Q8_0), 4, 64, torch.float32
    )

    assert torch.equal(out.cpu(), expected.reshape(4, 64))
    with pytest.raises(NotImplementedError, match="not supported on MPS"):
        ops.ggml_dequantize(
            torch.zeros(4, 18, dtype=torch.uint8, device="mps"),
            int(QT.Q4_0),
            4,
            32,
            torch.float16,
        )
