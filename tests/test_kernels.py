import pytest
import torch
from gguf import GGMLQuantizationType, dequantize
from vllm.model_executor.layers.fused_moe import fused_experts
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

import vllm_gguf_plugin.ops as ops
from vllm_gguf_plugin.kernel_support import upstream_storage_padding_bytes
from vllm_gguf_plugin.quantization import linear as gguf_linear
from vllm_gguf_plugin.quantization.fused_moe import _fused_moe_gguf
from vllm_gguf_plugin.quantization.vocal_embeds import apply_gguf_embedding
from vllm_gguf_plugin.triton.fused_moe import ggml_moe_a8_triton
from vllm_gguf_plugin.triton.fused_moe.utils import get_triton_moe_block_m
from vllm_gguf_plugin.triton.gemm.interface import ggml_mul_mat_a8_triton

from .utils import get_gguf_moe_tensors, get_gguf_sample_tensors, seed_everything

DTYPES = [torch.half, torch.bfloat16, torch.float32]
# Hidden_size for testing, must match the sample file in HF repo,
# we have `hidden_size = 256, 1024` for test in HF repo currently.
BATCH_SIZES = [2, 4, 8]
HIDDEN_SIZES = [256, 1024]
NUM_TOKENS = [7, 83, 128, 2048]  # Arbitrary values for testing
SEEDS = [0]
QUANT_TYPES = [
    # i-matrix
    GGMLQuantizationType.IQ1_M,
    GGMLQuantizationType.IQ1_S,
    GGMLQuantizationType.IQ2_XXS,
    GGMLQuantizationType.IQ2_S,
    GGMLQuantizationType.IQ2_XS,
    GGMLQuantizationType.IQ3_S,
    GGMLQuantizationType.IQ3_XXS,
    GGMLQuantizationType.IQ4_NL,
    GGMLQuantizationType.IQ4_XS,
    # k-quants
    GGMLQuantizationType.Q2_K,
    GGMLQuantizationType.Q3_K,
    GGMLQuantizationType.Q4_K,
    GGMLQuantizationType.Q5_K,
    GGMLQuantizationType.Q6_K,
    # standard quantization
    GGMLQuantizationType.Q4_0,
    GGMLQuantizationType.Q5_0,
    GGMLQuantizationType.Q8_0,
]
TRITON_MOE_QUANT_TYPES = [
    GGMLQuantizationType.IQ1_M,
    GGMLQuantizationType.IQ1_S,
    GGMLQuantizationType.IQ2_XXS,
    GGMLQuantizationType.IQ2_S,
    GGMLQuantizationType.IQ2_XS,
    GGMLQuantizationType.IQ3_S,
    GGMLQuantizationType.IQ3_XXS,
    GGMLQuantizationType.IQ4_NL,
    GGMLQuantizationType.IQ4_XS,
    GGMLQuantizationType.Q2_K,
    GGMLQuantizationType.Q3_K,
    GGMLQuantizationType.Q4_K,
    GGMLQuantizationType.Q5_K,
    GGMLQuantizationType.Q6_K,
    GGMLQuantizationType.Q4_0,
    GGMLQuantizationType.Q5_0,
    GGMLQuantizationType.Q8_0,
]


def _dense_cuda_weight(data, quant_type: GGMLQuantizationType) -> torch.Tensor:
    raw = torch.tensor(data, device="cuda")
    padding_bytes = upstream_storage_padding_bytes(quant_type, raw.shape[-1])
    if padding_bytes == 0:
        return raw
    storage = torch.empty(
        raw.numel() + padding_bytes,
        dtype=raw.dtype,
        device=raw.device,
    )
    storage[: raw.numel()].copy_(raw.reshape(-1))
    storage[raw.numel() :].zero_()
    return storage[: raw.numel()].view_as(raw)


def _silu_and_mul(inp: torch.Tensor) -> torch.Tensor:
    d = inp.shape[-1] // 2
    out = torch.empty(inp.shape[:-1] + (d,), dtype=inp.dtype, device=inp.device)
    apply_moe_activation(MoEActivation.SILU, out, inp)
    return out


@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_dequantize(
    hidden_size: int, dtype: torch.dtype, quant_type: GGMLQuantizationType
):
    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    for tensor in tensors:
        shape_str = tensor.name.split("_")[-1]
        shape = map(int, shape_str.split("x"))

        ref_output = torch.tensor(
            dequantize(tensor.data, quant_type), device="cuda"
        ).to(dtype)
        output = ops.ggml_dequantize(
            torch.tensor(tensor.data, device="cuda"),
            quant_type,
            *list(shape),
            dtype=dtype,
        )

        torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=4e-2)


@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_gguf_embedding(
    hidden_size: int, dtype: torch.dtype, quant_type: GGMLQuantizationType
):
    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    for tensor in tensors:
        weight = torch.tensor(tensor.data, device="cuda")
        dense_weight = torch.tensor(
            dequantize(tensor.data, quant_type), device="cuda"
        ).to(dtype)
        ids = torch.tensor(
            [[0, dense_weight.shape[0] - 1], [dense_weight.shape[0] // 2, 0]],
            device="cuda",
            dtype=torch.long,
        )

        output = apply_gguf_embedding(ids, weight, quant_type, hidden_size, dtype=dtype)
        ref_output = torch.embedding(dense_weight, ids)

        torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=4e-2)


def test_gguf_embedding_q4_k_empty_input():
    tensor = get_gguf_sample_tensors(256, GGMLQuantizationType.Q4_K)[0]
    weight = torch.tensor(tensor.data, device="cuda")
    ids = torch.empty((2, 0), device="cuda", dtype=torch.long)

    output = apply_gguf_embedding(ids, weight, GGMLQuantizationType.Q4_K, 256)

    assert output.shape == (2, 0, 256)
    assert output.dtype == torch.float16


def test_gguf_embedding_q4_k_noncontiguous_ids():
    tensor = get_gguf_sample_tensors(256, GGMLQuantizationType.Q4_K)[0]
    weight = torch.tensor(tensor.data, device="cuda")
    dense_weight = torch.tensor(
        dequantize(tensor.data, GGMLQuantizationType.Q4_K), device="cuda"
    ).to(torch.float16)
    ids = torch.arange(12, device="cuda").view(3, 4).t()
    assert not ids.is_contiguous()

    output = apply_gguf_embedding(ids, weight, GGMLQuantizationType.Q4_K, 256)

    torch.testing.assert_close(
        output, torch.embedding(dense_weight, ids), atol=1e-2, rtol=4e-2
    )


@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_mmvq(hidden_size: int, dtype: torch.dtype, quant_type: GGMLQuantizationType):
    seed_everything(0)

    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    x = torch.rand((1, hidden_size), dtype=dtype, device="cuda")
    for tensor in tensors:
        weight = torch.tensor(dequantize(tensor.data, quant_type), device="cuda").to(
            dtype
        )
        ref_output = x @ weight.T

        weight = _dense_cuda_weight(tensor.data, quant_type)
        output = ops.ggml_mul_mat_vec_a8(weight, x, quant_type, weight.shape[0]).to(
            dtype
        )

        torch.testing.assert_close(output, ref_output, atol=1, rtol=1e-1)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "quant_type, name",
    [
        # k-quants
        (GGMLQuantizationType.Q2_K, "Q2_K"),
        (GGMLQuantizationType.Q3_K, "Q3_K"),
        (GGMLQuantizationType.Q4_K, "Q4_K"),
        (GGMLQuantizationType.Q5_K, "Q5_K"),
        (GGMLQuantizationType.Q6_K, "Q6_K"),
        # standard quants
        (GGMLQuantizationType.Q4_0, "Q4_0"),
        (GGMLQuantizationType.Q5_0, "Q5_0"),
        (GGMLQuantizationType.Q8_0, "Q8_0"),
    ],
)
@torch.inference_mode()
def test_mmq(
    name: str,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
):
    seed_everything(0)

    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    x = torch.rand((num_tokens, hidden_size), dtype=dtype, device="cuda")
    for tensor in tensors:
        weight = torch.tensor(dequantize(tensor.data, quant_type), device="cuda").to(
            dtype
        )
        ref_output = x @ weight.T

        weight = _dense_cuda_weight(tensor.data, quant_type)
        output = ops.ggml_mul_mat_a8(weight, x, quant_type, weight.shape[0]).to(dtype)

        atols = {torch.half: 1, torch.bfloat16: 1.5, torch.float: 1.2}
        atol = atols[dtype]
        if dtype == torch.half and quant_type in {
            GGMLQuantizationType.Q4_K,
            GGMLQuantizationType.Q5_K,
        }:
            atol = 1.1
        # test matrix has inputs centered around 0 and lower precision from
        # bfloat16 tends to accumulate and can greatly inflate rtol
        # since outputs are also very close to 0
        rtols = {torch.half: 1e-1, torch.bfloat16: 1e4, torch.float: 2e1}
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtols[dtype])


MMQ_DISPATCH_TYPES = [
    GGMLQuantizationType.Q2_K,
    GGMLQuantizationType.Q4_K,
    GGMLQuantizationType.Q6_K,
    GGMLQuantizationType.Q4_0,
    GGMLQuantizationType.Q8_0,
]


@pytest.mark.parametrize("num_tokens", [7, 23, 24, 83, 2048])
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("quant_type", MMQ_DISPATCH_TYPES)
@pytest.mark.parametrize("chunked", [False, True])
@torch.inference_mode()
def test_fused_mul_mat_dequant_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
    chunked: bool,
):
    """Batches of at least the dequantize threshold take the dequantize + GEMM
    path, optionally in row chunks; smaller ones keep MMQ."""
    seed_everything(0)
    # The upstream backend selects its dense method in C++.
    monkeypatch.setenv("VLLM_GGUF_CUDA_DENSE_KERNEL", "legacy")
    monkeypatch.setattr(gguf_linear, "_DEQUANT_MIN_TOKENS", 24)
    if chunked:  # a few rows per chunk, with a ragged last chunk
        monkeypatch.setattr(
            gguf_linear, "_DEQUANT_CHUNK_BYTES", 7 * hidden_size * dtype.itemsize
        )

    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    x = torch.rand((num_tokens, hidden_size), dtype=dtype, device="cuda")
    atols = {torch.half: 1, torch.bfloat16: 1.5}
    rtols = {torch.half: 1e-1, torch.bfloat16: 1e4}
    for tensor in tensors:
        weight = torch.tensor(dequantize(tensor.data, quant_type), device="cuda").to(
            dtype
        )
        ref_output = x @ weight.T

        weight = torch.tensor(tensor.data, device="cuda")
        output = gguf_linear._fused_mul_mat_gguf(x, weight, quant_type)
        assert output.shape == ref_output.shape
        torch.testing.assert_close(
            output, ref_output, atol=atols[dtype], rtol=rtols[dtype]
        )
        if num_tokens >= 24:
            # the chunked or whole dequantize + GEMM path matches one GEMM with
            # the plugin's own dequantized weight up to GEMM rounding (a few
            # output ulps: the chunks may use different GEMM kernels)
            rows = weight.shape[0]
            cols = hidden_size
            dq = ops.ggml_dequantize(weight, quant_type, rows, cols, dtype)
            ref_dq = (x @ dq.T).float()
            atol = 4 * torch.finfo(dtype).eps * ref_dq.abs().max().item()
            torch.testing.assert_close(output.float(), ref_dq, atol=atol, rtol=0)


@pytest.mark.parametrize("rocm", [False, True])
def test_dequant_threshold_platform(monkeypatch: pytest.MonkeyPatch, rocm: bool):
    """Without VLLM_GGUF_DEQUANT_MIN_TOKENS: the per-type thresholds on CUDA, every
    batch above the MMVQ limit on ROCm; the variable overrides both."""
    monkeypatch.setattr(gguf_linear, "_DEQUANT_MIN_TOKENS", None)
    monkeypatch.setattr(gguf_linear.current_platform, "is_rocm", lambda: rocm)
    assert gguf_linear._use_dequant(1, GGMLQuantizationType.Q4_K) is rocm
    assert gguf_linear._use_dequant(23, GGMLQuantizationType.Q6_K) is rocm
    assert gguf_linear._use_dequant(32, GGMLQuantizationType.Q4_K)
    monkeypatch.setattr(gguf_linear, "_DEQUANT_MIN_TOKENS", 0)
    assert not gguf_linear._use_dequant(2048, GGMLQuantizationType.Q4_K)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "quant_type, name",
    [
        # i-matrix quants
        (GGMLQuantizationType.IQ1_M, "IQ1_M"),
        (GGMLQuantizationType.IQ1_S, "IQ1_S"),
        (GGMLQuantizationType.IQ2_XXS, "IQ2_XXS"),
        (GGMLQuantizationType.IQ2_S, "IQ2_S"),
        (GGMLQuantizationType.IQ2_XS, "IQ2_XS"),
        (GGMLQuantizationType.IQ3_S, "IQ3_S"),
        (GGMLQuantizationType.IQ3_XXS, "IQ3_XXS"),
        (GGMLQuantizationType.IQ4_NL, "IQ4_NL"),
        (GGMLQuantizationType.IQ4_XS, "IQ4_XS"),
        # k-quants
        (GGMLQuantizationType.Q2_K, "Q2_K"),
        (GGMLQuantizationType.Q3_K, "Q3_K"),
        (GGMLQuantizationType.Q4_K, "Q4_K"),
        (GGMLQuantizationType.Q5_K, "Q5_K"),
        (GGMLQuantizationType.Q6_K, "Q6_K"),
        # standard quants
        (GGMLQuantizationType.Q4_0, "Q4_0"),
        (GGMLQuantizationType.Q5_0, "Q5_0"),
        (GGMLQuantizationType.Q8_0, "Q8_0"),
    ],
)
@torch.inference_mode()
def test_mmq_triton_dispatch(
    name: str,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
):
    seed_everything(0)

    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    x = torch.rand((num_tokens, hidden_size), dtype=dtype, device="cuda")
    for tensor in tensors:
        weight = torch.tensor(dequantize(tensor.data, quant_type), device="cuda").to(
            dtype
        )
        ref_output = x @ weight.T

        weight = torch.tensor(tensor.data, device="cuda")
        output = ggml_mul_mat_a8_triton(weight, x, quant_type, weight.shape[0])

        atols = {torch.half: 1, torch.bfloat16: 5, torch.float: 1.2}
        # test matrix has inputs centered around 0 and lower precision from
        # bfloat16 tends to accumulate and can greatly inflate rtol
        # since outputs are also very close to 0
        rtols = {torch.half: 1e-1, torch.bfloat16: 1e4, torch.float: 2e1}
        torch.testing.assert_close(
            output, ref_output, atol=atols[dtype], rtol=rtols[dtype]
        )


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "quant_type, name",
    [
        # k-quants
        (GGMLQuantizationType.Q2_K, "Q2_K"),
        (GGMLQuantizationType.Q3_K, "Q3_K"),
        (GGMLQuantizationType.Q4_K, "Q4_K"),
        (GGMLQuantizationType.Q5_K, "Q5_K"),
        (GGMLQuantizationType.Q6_K, "Q6_K"),
        # standard quants
        (GGMLQuantizationType.Q4_0, "Q4_0"),
        (GGMLQuantizationType.Q5_0, "Q5_0"),
        (GGMLQuantizationType.Q8_0, "Q8_0"),
    ],
)
@pytest.mark.skip(reason="Current CUDA Kernel hasn't supported invarlen")
@torch.inference_mode()
def test_mmq_batching(
    name: str,
    batch_size: int,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
):
    seed_everything(0)

    tensors = get_gguf_sample_tensors(hidden_size, quant_type)
    x = torch.rand((batch_size, num_tokens, hidden_size), dtype=dtype, device="cuda")
    for tensor in tensors:
        weight = torch.tensor(dequantize(tensor.data, quant_type), device="cuda").to(
            dtype
        )
        ref_output = x @ weight.T

        weight = torch.tensor(tensor.data, device="cuda")
        output = ops.ggml_mul_mat_a8(weight, x, quant_type, weight.shape[0]).to(dtype)

        atols = {torch.half: 1, torch.bfloat16: 2, torch.float: 1}
        # test matrix has inputs centered around 0 and lower precision from
        # bfloat16 tends to accumulate and can greatly inflate rtol
        # since outputs are also very close to 0
        rtols = {torch.half: 1e-1, torch.bfloat16: 1e-1, torch.float: 2e-1}
        torch.testing.assert_close(
            output, ref_output, atol=atols[dtype], rtol=rtols[dtype]
        )
    # FIXME: X will cause nan values in full test suite, need to investigate
    del x
    torch.cuda.empty_cache()


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_moe(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
    top_k: int,
):
    seed_everything(0)
    H, E = 1024, 256

    x = torch.rand((num_tokens, H), dtype=dtype, device="cuda")

    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=dtype)
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )

    tensors = get_gguf_moe_tensors(hidden_size, quant_type)

    w13 = tensors[0]
    w2 = tensors[1]

    w13_dequant = torch.tensor(dequantize(w13.data, quant_type), device="cuda").to(
        dtype
    )

    w2_dequant = torch.tensor(dequantize(w2.data, quant_type), device="cuda").to(dtype)

    output = _fused_moe_gguf(
        x,
        torch.tensor(w13.data, device="cuda"),
        torch.tensor(w2.data, device="cuda"),
        topk_weights,
        topk_ids,
        quant_type,
        quant_type,
        "silu",
    )

    ref_output = fused_experts(
        x, w13_dequant, w2_dequant, topk_weights, topk_ids
    ).reshape(output.shape)
    torch.testing.assert_close(output, ref_output, atol=1, rtol=1e-1)


@pytest.mark.parametrize("num_tokens", [9000])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("top_k", [8])
@pytest.mark.parametrize("dtype", [torch.half])
@pytest.mark.parametrize(
    "quant_type", [GGMLQuantizationType.IQ1_M, GGMLQuantizationType.Q4_0]
)
@torch.inference_mode()
def test_moe_large_batch(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
    top_k: int,
):
    # num_tokens * top_k exceeds the 65535 gridDim.z limit of the MMVQ MoE
    # kernel, exercising the chunked launch path.
    seed_everything(0)
    H, E = 1024, 256

    x = torch.rand((num_tokens, H), dtype=dtype, device="cuda")

    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=dtype)
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )

    tensors = get_gguf_moe_tensors(hidden_size, quant_type)

    w13 = tensors[0]
    w2 = tensors[1]

    w13_dequant = torch.tensor(dequantize(w13.data, quant_type), device="cuda").to(
        dtype
    )

    w2_dequant = torch.tensor(dequantize(w2.data, quant_type), device="cuda").to(dtype)

    output = _fused_moe_gguf(
        x,
        torch.tensor(w13.data, device="cuda"),
        torch.tensor(w2.data, device="cuda"),
        topk_weights,
        topk_ids,
        quant_type,
        quant_type,
        "silu",
    )

    ref_output = fused_experts(
        x, w13_dequant, w2_dequant, topk_weights, topk_ids
    ).reshape(output.shape)
    torch.testing.assert_close(output, ref_output, atol=1, rtol=1e-1)


def _with_leading_expert(w: torch.Tensor) -> torch.Tensor:
    # A copy of the last expert sits right before the weights, so a kernel that
    # reads expert -1 gets finite values instead of an illegal address.
    return torch.cat([w[-1:], w])[1:]


def _skipped_routes(num_tokens: int, top_k: int) -> torch.Tensor:
    # Half the routes of every token, and every route of the last quarter of
    # the tokens (CUDA-graph padding), carry vLLM's -1 expert id.
    skipped = torch.rand(num_tokens, top_k, device="cuda").argsort(1) < top_k // 2
    skipped[3 * num_tokens // 4 :] = True
    return skipped


@pytest.mark.parametrize("num_tokens", [16, 128])
@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("cuda_graph", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_moe_vec_negative_expert_ids(
    num_tokens: int,
    top_k: int,
    cuda_graph: bool,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
    monkeypatch,
):
    # The per-row MMVQ selector is a legacy entry point; the upstream kernels
    # expose the decision interface ops.ggml_moe instead.
    monkeypatch.setenv("VLLM_GGUF_CUDA_MOE_KERNEL", "legacy")
    seed_everything(0)
    H, E = 1024, 16

    w13 = get_gguf_moe_tensors(512, quant_type)[0]
    w = _with_leading_expert(torch.tensor(w13.data[:E], device="cuda"))
    N = w.shape[1]
    x = torch.rand((num_tokens, H), dtype=dtype, device="cuda")
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    skipped = _skipped_routes(num_tokens, top_k)
    masked_ids = topk_ids.masked_fill(skipped, -1)

    def run(ids: torch.Tensor) -> torch.Tensor:
        return ops.ggml_moe_a8_vec(x, w, ids, top_k, quant_type, N, num_tokens)

    if cuda_graph:
        run(masked_ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(masked_ids)
        graph.replay()
    else:
        output = run(masked_ids)
    ref_output = run(topk_ids)

    skipped = skipped.flatten()
    assert torch.count_nonzero(output[skipped]) == 0
    torch.testing.assert_close(output[~skipped], ref_output[~skipped], atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [16, 128])
@pytest.mark.parametrize("top_k", [4, 8])
# The float32 `fused_experts` reference exceeds SM89 shared memory at 16 tokens.
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("quant_type", QUANT_TYPES)
@torch.inference_mode()
def test_moe_negative_expert_ids(
    num_tokens: int,
    top_k: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
):
    seed_everything(0)
    H, E = 1024, 16

    w13, w2 = get_gguf_moe_tensors(512, quant_type)
    w13_dequant = torch.tensor(dequantize(w13.data[:E], quant_type), device="cuda").to(
        dtype
    )
    w2_dequant = torch.tensor(dequantize(w2.data[:E], quant_type), device="cuda").to(
        dtype
    )
    x = torch.rand((num_tokens, H), dtype=dtype, device="cuda")
    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=dtype)
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    skipped = _skipped_routes(num_tokens, top_k)

    output = _fused_moe_gguf(
        x,
        _with_leading_expert(torch.tensor(w13.data[:E], device="cuda")),
        _with_leading_expert(torch.tensor(w2.data[:E], device="cuda")),
        topk_weights,
        topk_ids.masked_fill(skipped, -1),
        quant_type,
        quant_type,
        "silu",
    )

    # A skipped route contributes nothing, whatever its weight.
    ref_output = fused_experts(
        x,
        w13_dequant,
        w2_dequant,
        topk_weights.masked_fill(skipped, 0),
        topk_ids.masked_fill(skipped, 0),
    ).reshape(output.shape)
    assert torch.count_nonzero(output[3 * num_tokens // 4 :]) == 0
    torch.testing.assert_close(output, ref_output, atol=1, rtol=1e-1)


@pytest.mark.parametrize("num_tokens", [83, 128])
@pytest.mark.parametrize("hidden_size", [512])
@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("quant_type", TRITON_MOE_QUANT_TYPES)
@torch.inference_mode()
def test_moe_triton(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    quant_type: GGMLQuantizationType,
    top_k: int,
):
    seed_everything(0)
    H, E = 1024, 256

    x = torch.rand((num_tokens, H), dtype=dtype, device="cuda")
    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=dtype)
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )

    w13, w2 = get_gguf_moe_tensors(hidden_size, quant_type)
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    w13_dequant = torch.tensor(dequantize(w13.data, quant_type), device="cuda").to(
        dtype
    )
    w2_dequant = torch.tensor(dequantize(w2.data, quant_type), device="cuda").to(dtype)

    block_size = get_triton_moe_block_m(quant_type)
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_size, E
    )

    out = ggml_moe_a8_triton(
        x,
        w13_q,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        quant_type,
        w13_q.shape[1],
        top_k,
        num_tokens,
    )
    out = _silu_and_mul(out)
    out = ggml_moe_a8_triton(
        out,
        w2_q,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        quant_type,
        w2_q.shape[1],
        1,
        num_tokens * top_k,
    )
    out = out.reshape(num_tokens, top_k, w2_q.shape[1]).mul_(
        topk_weights.view(num_tokens, top_k, 1)
    )
    output = torch.empty_like(x)
    ops.moe_sum(out, output)

    ref_output = fused_experts(
        x, w13_dequant, w2_dequant, topk_weights, topk_ids
    ).reshape(output.shape)
    torch.testing.assert_close(output, ref_output, atol=1, rtol=1e-1)
