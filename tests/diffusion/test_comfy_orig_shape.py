# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensors that ComfyUI-GGUF stored under a ``comfy.gguf.orig_shape`` reshape."""

from __future__ import annotations

import gguf
import numpy as np
import pytest
import torch

from vllm_gguf_plugin import ops
from vllm_gguf_plugin.quantization.diffusion_config import dequant_gemm_gguf
from vllm_gguf_plugin.weights_adapter.diffusion.base import (
    COMFY_ORIG_SHAPE_PREFIX,
    gguf_quant_weights_iterator,
    restore_orig_shape,
)
from vllm_gguf_plugin.weights_adapter.diffusion.loader import (
    _gguf_weights_for_loadable_names,
)

QT = gguf.GGMLQuantizationType


def _q3_k_blocks(num_blocks: int, seed: int = 0) -> np.ndarray:
    """Random Q3_K blocks with a finite super-block scale."""
    _, type_size = gguf.GGML_QUANT_SIZES[QT.Q3_K]
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(num_blocks, type_size), dtype=np.uint8)
    # ``d`` is the trailing float16 of each 110-byte block.
    blocks[:, -2:] = np.array([0.01], dtype=np.float16).view(np.uint8)
    return blocks


def _write_comfy_gguf(path, tensors) -> None:
    """Write ``(name, stored, raw_dtype, orig_shape)`` like ComfyUI-GGUF does."""
    writer = gguf.GGUFWriter(str(path), "wan")
    for name, stored, raw_dtype, orig_shape in tensors:
        if orig_shape is not None:
            writer.add_array(COMFY_ORIG_SHAPE_PREFIX + name, list(orig_shape))
        writer.add_tensor(name, stored, raw_dtype=raw_dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _dense(stored: np.ndarray, qtype: QT, orig_shape) -> torch.Tensor:
    return torch.from_numpy(gguf.quants.dequantize(stored, qtype)).reshape(orig_shape)


def test_iterator_restores_reshaped_tensors(tmp_path):
    # Two rows of 384 values: 384 is not a multiple of the 256-value Q3_K
    # block, so ComfyUI-GGUF stores the weight as three flat blocks.
    adaln_shape = (2, 384)
    adaln = _q3_k_blocks(3)
    bias = np.arange(5 * 64, dtype=np.float16)
    _write_comfy_gguf(
        tmp_path / "model.gguf",
        [
            ("blocks.0.adaln.weight", adaln, QT.Q3_K, adaln_shape),
            ("proj.weight", bias.reshape(-1, 64), None, (64, 5)),
            ("plain.weight", np.ones((3, 4), dtype=np.float32), None, None),
        ],
    )

    weights = dict(gguf_quant_weights_iterator(str(tmp_path / "model.gguf")))

    assert int(weights["blocks.0.adaln.weight_type"].item()) == QT.Q3_K
    packed = weights["blocks.0.adaln.weight"]
    # One logical row holds both original rows: 768 values, three blocks.
    assert tuple(packed.shape) == (1, 3 * 110)
    assert packed.gguf_orig_shape == adaln_shape
    assert torch.equal(packed.flatten(), torch.from_numpy(adaln).flatten())
    assert torch.equal(weights["proj.weight"], torch.from_numpy(bias).reshape(64, 5))
    assert tuple(weights["plain.weight"].shape) == (3, 4)
    assert not hasattr(weights["plain.weight"], "gguf_orig_shape")


@pytest.mark.parametrize(
    ("qtype", "orig_shape", "stored_rows"),
    [
        # gcd(384, 256) = 128: two original rows per logical row.
        (QT.Q3_K, (6, 384), 3),
        # 2688 = 21 * 128: H3's AdaLN input size, two rows per logical row.
        (QT.Q3_K, (4, 2688), 2),
        # Q8_0 blocks hold 32 values; gcd(48, 32) = 16 gives two rows.
        (QT.Q8_0, (6, 48), 3),
        # A block-aligned input keeps one original row per logical row.
        (QT.Q8_0, (3, 64), 3),
    ],
)
def test_grouped_rows_dequantize_to_the_original_weight(
    monkeypatch, qtype, orig_shape, stored_rows
):
    rows, cols = orig_shape
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    if qtype == QT.Q3_K:
        flat = _q3_k_blocks(rows * cols // block_size, seed=rows)
    else:
        values = np.random.default_rng(1).standard_normal((1, rows * cols))
        flat = gguf.quants.quantize(values.astype(np.float32), qtype)
    flat = flat.reshape(-1, type_size)
    expected = _dense(flat, qtype, orig_shape)

    grouped = restore_orig_shape("w", flat, qtype, orig_shape)
    assert grouped.shape[0] == stored_rows

    def numpy_dequantize(weight, quant_type, m, n, dtype):
        out = gguf.quants.dequantize(weight.numpy(), QT(quant_type))
        return torch.from_numpy(out).reshape(m, n).to(dtype)

    monkeypatch.setattr(ops, "ggml_dequantize", numpy_dequantize)
    x = torch.randn(3, cols, dtype=torch.float32)
    out = dequant_gemm_gguf(x, torch.from_numpy(grouped), int(qtype))

    torch.testing.assert_close(out, x @ expected.T)


def test_shapes_that_do_not_match_the_data_are_rejected():
    flat = _q3_k_blocks(3)
    # Three rows of 384 values are not whole Q3_K blocks.
    with pytest.raises(ValueError, match="does not match its original shape"):
        restore_orig_shape("w", flat, QT.Q3_K, (3, 384))
    with pytest.raises(ValueError, match="does not match its original shape"):
        restore_orig_shape("w", flat, QT.Q3_K, (4, 384))
    with pytest.raises(ValueError, match="only 2-D"):
        restore_orig_shape("w", flat, QT.Q3_K, (2, 3, 128))
    with pytest.raises(ValueError, match="needs 6"):
        restore_orig_shape("b", np.zeros(4, dtype=np.float16), QT.F16, (2, 3))


def test_dense_fallback_restores_the_original_shape():
    orig_shape = (2, 384)
    flat = _q3_k_blocks(3)
    packed = torch.from_numpy(restore_orig_shape("w", flat, QT.Q3_K, orig_shape))
    packed.gguf_orig_shape = orig_shape
    weights = [
        ("adaln.weight_type", torch.tensor(int(QT.Q3_K))),
        ("adaln.weight", packed),
    ]

    loaded = dict(_gguf_weights_for_loadable_names(weights, {"adaln.weight"}))

    torch.testing.assert_close(
        loaded["adaln.weight"], _dense(flat, QT.Q3_K, orig_shape).float()
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_grouped_q3_k_rows_on_mps():
    pytest.importorskip("vllm_metal.pytorch_backend.gguf_ops")
    orig_shape = (4, 2688)
    flat = _q3_k_blocks(4 * 2688 // 256, seed=3)
    grouped = torch.from_numpy(restore_orig_shape("w", flat, QT.Q3_K, orig_shape))
    expected = _dense(flat, QT.Q3_K, orig_shape)
    x = torch.randn(5, 2688, dtype=torch.float32)

    out = dequant_gemm_gguf(x.to("mps"), grouped.to("mps"), int(QT.Q3_K))

    torch.testing.assert_close(out.cpu(), x @ expected.T, rtol=1e-4, atol=1e-4)
