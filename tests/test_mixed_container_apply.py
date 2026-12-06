"""Mixed byte-container storage and Python dispatch, checked on CPU.

The CUDA kernel is replaced by a dequantize-and-matmul reference, so these tests
cover storage offsets and dispatch, not native kernel output.
"""

from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as Q


def _single_rank(monkeypatch):
    for module in (
        "vllm_gguf_plugin.quantization.params",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{module}.get_tensor_model_parallel_world_size", lambda: 1)


def _cpu_dispatch(monkeypatch, kernel):
    import vllm_gguf_plugin.quantization as package
    import vllm_gguf_plugin.quantization.linear as linear

    monkeypatch.setattr(linear.ops, "cuda_dense_kernel_mode", lambda: "auto")
    monkeypatch.setattr(linear.ops, "ggml_dense", kernel)
    # The registered custom op is CUDA-only; call the Python dispatch directly.
    monkeypatch.setattr(package, "fused_mul_mat_gguf", linear._fused_mul_mat_gguf)


@pytest.mark.parametrize("dense_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("qtype", [Q.Q4_0, Q.Q6_K])
@pytest.mark.parametrize(
    "lead_shape,with_bias", [((1,), False), ((2, 3), True), ((0,), True)]
)
def test_mixed_container_apply_preserves_all_shards(
    monkeypatch, dense_dtype, qtype, lead_shape, with_bias
):
    """Two Q6_K rows plus their padding end at byte 630: an fp32 shard placed
    there must be aligned before it can be viewed as fp32."""
    from vllm_gguf_plugin.quantization.linear import GGUFLinearMethod
    from vllm_gguf_plugin.quantization.params import GGUFWeightParameter

    _single_rank(monkeypatch)
    rng = np.random.default_rng(442)
    rows, cols = 2, 256
    if qtype == Q.Q4_0:
        packed = gguf.quantize(
            rng.standard_normal((rows, cols), dtype=np.float32), qtype
        )
    else:
        # Valid Q6_K blocks: random quant bytes and a finite fp16 scale.
        packed = rng.integers(0, 256, (rows, 210), dtype=np.uint8)
        packed[:, -2:] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    quantized = torch.from_numpy(packed.copy())
    dense = torch.from_numpy(rng.standard_normal((3, cols), dtype=np.float32)).to(
        dense_dtype
    )
    sources = {0: quantized, 1: dense, 2: quantized.flip(0).clone()}
    weight = GGUFWeightParameter(
        data=torch.empty(0, dtype=torch.uint8),
        weight_loader=lambda *args: None,
        input_dim=1,
        output_dim=0,
        tensor_shape=(7, cols),
    )
    # A non-canonical load order must not change offsets or concatenation.
    order = [2, 0, 1]
    weight.data_container = [sources[i] for i in order]
    weight.shard_id = order.copy()
    weight.shard_id_map = {i: order.index(i) for i in order}
    layer = torch.nn.Module()
    layer.register_parameter("weight", weight)
    # Qwen4 records no GGUF weight type for its dense indexer shard.
    layer.weight_type = SimpleNamespace(
        weight_type=qtype, shard_weight_type={0: qtype, 2: qtype}
    )
    method = GGUFLinearMethod(None)
    method._create_padded_weight_param(layer)

    assert layer.weight.shard_id == [0, 1, 2]
    assert layer.weight.shard_dtype_map == {1: dense_dtype}
    assert layer.weight.dtype == torch.uint8

    calls = []

    def reference_kernel(w, x, weight_type, nrows):
        calls.append(int(weight_type))
        if w.is_floating_point():
            expected = {
                torch.bfloat16: Q.BF16,
                torch.float16: Q.F16,
                torch.float32: Q.F32,
            }[w.dtype]
            assert int(weight_type) == int(expected)
            matrix = w.to(x.dtype)
        else:
            assert int(weight_type) == int(qtype)
            matrix = torch.from_numpy(gguf.dequantize(w.numpy(), qtype).copy())
        return x @ matrix.to(x.dtype).T

    _cpu_dispatch(monkeypatch, reference_kernel)
    x = torch.from_numpy(rng.standard_normal((*lead_shape, cols), dtype=np.float32))
    bias = torch.arange(7, dtype=x.dtype) / 8 if with_bias else None
    out = method.apply(layer, x, bias)

    matrices = [
        torch.from_numpy(gguf.dequantize(packed, qtype).copy()),
        dense.float(),
        torch.from_numpy(gguf.dequantize(packed[::-1].copy(), qtype).copy()),
    ]
    expected = torch.cat([x @ m.T for m in matrices], dim=-1)
    if bias is not None:
        expected += bias
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert tuple(out.shape) == (*lead_shape, 7)
    assert len(calls) == (0 if x.numel() == 0 else 3)


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("lead_shape", [(0,), (2, 0)])
def test_empty_batch_keeps_output_width(monkeypatch, merged, lead_shape):
    from vllm_gguf_plugin.quantization.linear import GGUFLinearMethod
    from vllm_gguf_plugin.quantization.params import GGUFWeightParameter

    _single_rank(monkeypatch)
    weight = GGUFWeightParameter(
        data=torch.empty(0 if merged else (5, 144), dtype=torch.uint8),
        weight_loader=lambda *args: None,
        input_dim=1,
        output_dim=0,
        tensor_shape=(5, 256),
    )
    if merged:
        weight.data_container = [
            torch.zeros((2, 144), dtype=torch.uint8),
            torch.zeros((3, 144), dtype=torch.uint8),
        ]
        weight.shard_id = [0, 1]
        weight.shard_id_map = {0: 0, 1: 1}
    else:
        weight.data_container = []
        weight.shard_id = []
        weight.shard_id_map = {}
    layer = torch.nn.Module()
    layer.register_parameter("weight", weight)
    layer.weight_type = SimpleNamespace(weight_type=Q.Q4_0, shard_weight_type={})
    method = GGUFLinearMethod(None)
    method._create_padded_weight_param(layer)

    def no_kernel(*args, **kwargs):
        raise AssertionError("an empty batch must not reach a kernel")

    _cpu_dispatch(monkeypatch, no_kernel)
    out = method.apply(layer, torch.empty((*lead_shape, 256)), torch.zeros(5))
    assert tuple(out.shape) == (*lead_shape, 5)
