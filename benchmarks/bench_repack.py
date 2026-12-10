# SPDX-License-Identifier: Apache-2.0
"""Cold-L2 CUDA Graph microbenchmark for GGUF tiled SoA weight repacking."""

from __future__ import annotations

import argparse
import statistics

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType

from vllm_gguf_plugin.quantization.fused_moe import _fused_moe_gguf
from vllm_gguf_plugin.quantization.linear import _fused_mul_mat_gguf
from vllm_gguf_plugin.repack import try_repack_tensor

BENCH_TYPES = [
    ("Q8_0", GGMLQuantizationType.Q8_0),
    ("Q4_0", GGMLQuantizationType.Q4_0),
    ("Q4_K", GGMLQuantizationType.Q4_K),
    ("Q5_K", GGMLQuantizationType.Q5_K),
    ("IQ4_XS", GGMLQuantizationType.IQ4_XS),
    ("Q6_K", GGMLQuantizationType.Q6_K),
]


def _synthesize_quant_bytes(
    rows: int, cols: int, qtype: GGMLQuantizationType, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    n_blocks = rows * (cols // block_size)
    raw = rng.integers(0, 256, size=(n_blocks, type_size), dtype=np.uint8)
    if qtype == GGMLQuantizationType.Q8_0:
        d = rng.uniform(1e-3, 3e-3, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8)
    elif qtype == GGMLQuantizationType.Q4_0:
        d = rng.uniform(1e-2, 3e-2, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8)
    elif qtype == GGMLQuantizationType.IQ4_XS:
        d = rng.uniform(3e-5, 9e-5, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8)
    elif qtype in (GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q5_K):
        dm = rng.uniform(1e-4, 3e-4, size=(n_blocks, 2)).astype(np.float16)
        raw[:, 0:4] = dm.view(np.uint8)
    elif qtype == GGMLQuantizationType.Q6_K:
        sc = rng.integers(-16, 16, size=(n_blocks, 16), dtype=np.int8)
        d = rng.uniform(2e-4, 6e-4, size=(n_blocks, 1)).astype(np.float16)
        raw[:, 192:208] = sc.view(np.uint8)
        raw[:, 208:210] = d.view(np.uint8)
    return np.ascontiguousarray(raw.reshape(rows, -1))


def _make_weight(rows: int, cols: int, qtype: GGMLQuantizationType) -> torch.Tensor:
    return torch.from_numpy(_synthesize_quant_bytes(rows, cols, qtype, 0)).to(
        device="cuda", dtype=torch.uint8
    )


def _make_moe_weight(
    experts: int, rows: int, cols: int, qtype: GGMLQuantizationType
) -> torch.Tensor:
    return (
        torch.from_numpy(_synthesize_quant_bytes(experts * rows, cols, qtype, 1))
        .reshape(experts, rows, -1)
        .to(device="cuda", dtype=torch.uint8)
    )


def _bench_rotating_graph(
    fn,
    weight_pool: list,
    warmup: int = 5,
    iters: int = 30,
) -> float:
    """Time cold-L2 execution across rotating weight buffers with CUDA Graphs."""
    n_pool = len(weight_pool)
    for i in range(warmup):
        fn(weight_pool[i % n_pool])
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for w in weight_pool:
            fn(w)
    torch.cuda.synchronize()

    samples_us: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        g.replay()
        end_ev.record()
        torch.cuda.synchronize()
        samples_us.append(start_ev.elapsed_time(end_ev) * 1000.0 / n_pool)
    return statistics.median(samples_us)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--pool-mib", type=int, default=192)
    parser.add_argument("--moe-experts", type=int, default=32)
    parser.add_argument("--moe-inter", type=int, default=512)
    parser.add_argument("--moe-hidden", type=int, default=2048)
    parser.add_argument("--moe-topk", type=int, default=4)
    args = parser.parse_args()

    dev_name = torch.cuda.get_device_name(0)
    print(f"GPU: {dev_name} | PyTorch: {torch.__version__}")
    print(
        f"Dense shape: [{args.rows}, {args.cols}], dtype=float16, "
        f"rotating cold-L2 pool >= {args.pool_mib} MiB"
    )
    print("-" * 90)
    print(
        f"{'Quant':<7} {'M':>5} {'Op':<6} {'Base (us)':>11} {'Repack (us)':>12} "
        f"{'Base GB/s':>10} {'Repack GB/s':>12} {'Speedup':>9}"
    )
    print("-" * 90)

    for qname, qtype in BENCH_TYPES:
        w0 = _make_weight(args.rows, args.cols, qtype)
        w0_rp, ok = try_repack_tensor(w0, int(qtype))
        assert ok
        n_copies = max(2, (args.pool_mib * 1024 * 1024 + w0.nbytes - 1) // w0.nbytes)
        base_pool = [w0.clone() for _ in range(n_copies)]
        rp_pool = [w0_rp.clone() for _ in range(n_copies)]

        for m in (1, 2, 4, 6, 8, 32, 128, 512):
            x = torch.randn((m, args.cols), device="cuda", dtype=torch.float16)
            bytes_moved = w0.nbytes + x.nbytes + m * args.rows * 2
            op_label = "GEMV" if m <= 8 else "MMQ"

            def run_base(w, _x=x, _qt=int(qtype)):
                return _fused_mul_mat_gguf(_x, w, _qt, False)

            def run_rp(w, _x=x, _qt=int(qtype)):
                return _fused_mul_mat_gguf(_x, w, _qt, True)

            t_base = _bench_rotating_graph(run_base, base_pool)
            t_rp = _bench_rotating_graph(run_rp, rp_pool)
            gb_base = (bytes_moved / 1e9) / (t_base / 1e6)
            gb_rp = (bytes_moved / 1e9) / (t_rp / 1e6)
            print(
                f"{qname:<7} {m:>5} {op_label:<6} {t_base:>11.2f} {t_rp:>12.2f} "
                f"{gb_base:>10.1f} {gb_rp:>12.1f} {t_base / t_rp:>8.2f}x"
            )
    _bench_moe(args)


def _bench_moe(args: argparse.Namespace) -> None:
    print(
        f"\nMoE shape: E={args.moe_experts}, top_k={args.moe_topk}, "
        f"hidden={args.moe_hidden}, inter={args.moe_inter}, dtype=float16"
    )
    print("-" * 70)
    print(
        f"{'Quant':<7} {'Tokens':>7} {'Base (us)':>12} "
        f"{'Repack (us)':>13} {'Speedup':>10}"
    )
    print("-" * 70)
    for qname, qtype in (
        ("Q4_K", GGMLQuantizationType.Q4_K),
        ("IQ4_XS", GGMLQuantizationType.IQ4_XS),
        ("Q8_0", GGMLQuantizationType.Q8_0),
    ):
        w13 = _make_moe_weight(
            args.moe_experts, 2 * args.moe_inter, args.moe_hidden, qtype
        )
        w2 = _make_moe_weight(args.moe_experts, args.moe_hidden, args.moe_inter, qtype)
        w13_rp, ok1 = try_repack_tensor(w13, int(qtype))
        w2_rp, ok2 = try_repack_tensor(w2, int(qtype))
        assert ok1 and ok2
        pair_bytes = w13.nbytes + w2.nbytes
        n_copies = max(2, (args.pool_mib * 1024 * 1024 + pair_bytes - 1) // pair_bytes)
        base_pool = [(w13.clone(), w2.clone()) for _ in range(n_copies)]
        rp_pool = [(w13_rp.clone(), w2_rp.clone()) for _ in range(n_copies)]

        for num_tokens in (1, 4, 8, 32, 128):
            torch.manual_seed(num_tokens)
            x = torch.randn(
                (num_tokens, args.moe_hidden), device="cuda", dtype=torch.float16
            )
            logits = torch.randn(
                (num_tokens, args.moe_experts), device="cuda", dtype=torch.float32
            )
            tw, ti = torch.topk(torch.softmax(logits, dim=-1), args.moe_topk, dim=-1)
            tw = tw.to(torch.float16)
            ti = ti.to(torch.int32)

            def run_moe_base(wp, _x=x, _tw=tw, _ti=ti, _qt=int(qtype)):
                return _fused_moe_gguf(
                    _x, wp[0], wp[1], _tw, _ti, _qt, _qt, "silu", False, False
                )

            def run_moe_rp(wp, _x=x, _tw=tw, _ti=ti, _qt=int(qtype)):
                return _fused_moe_gguf(
                    _x, wp[0], wp[1], _tw, _ti, _qt, _qt, "silu", True, True
                )

            t_base = _bench_rotating_graph(run_moe_base, base_pool)
            t_rp = _bench_rotating_graph(run_moe_rp, rp_pool)
            print(
                f"{qname:<7} {num_tokens:>7} {t_base:>12.2f} {t_rp:>13.2f} "
                f"{t_base / t_rp:>9.2f}x"
            )


if __name__ == "__main__":
    main()
