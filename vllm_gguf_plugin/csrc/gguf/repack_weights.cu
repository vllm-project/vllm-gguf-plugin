// SPDX-License-Identifier: Apache-2.0
#include <optional>

#include "repack.cuh"
#include "ggml-common.h"

using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using torch::stable::accelerator::DeviceGuard;

namespace vllm_gguf {

#ifndef USE_ROCM

static __global__ void repack_q8_0_kernel(const uint8_t* __restrict__ src,
                                          gguf_brick_q8_0* __restrict__ dst,
                                          int64_t num_k_bricks,
                                          int64_t row_bytes,
                                          int64_t batch_stride_bytes,
                                          int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_q8_0* out = dst + b * batch_bricks + brick_idx;

  const int m = lane >> 3;
  const int kb_bit = (lane >> 2) & 1;
  const int c = lane & 3;
  const int64_t r0 = rb * 8 + 2 * m;
  const int64_t r1 = r0 + 1;

  #pragma unroll
  for (int hk = 0; hk < 2; ++hk) {
  #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int64_t blk = 8 * kb0 + 4 * hk + 2 * sub + kb_bit;
      const int64_t blk_off = blk * sizeof(block_q8_0);
      const uint8_t* p0 = base + r0 * row_bytes + blk_off + 2 + 8 * c;
      const uint8_t* p1 = base + r1 * row_bytes + blk_off + 2 + 8 * c;
      out->qs[hk][sub][lane] =
          make_uint4(read_u32_unaligned(p0), read_u32_unaligned(p0 + 4),
                     read_u32_unaligned(p1), read_u32_unaligned(p1 + 4));
    }
  }

  const int r = lane >> 2;
  const int pair_idx = lane & 3;
  const uint8_t* pr = base + (rb * 8 + r) * row_bytes +
                      (8 * kb0 + 2 * pair_idx) * sizeof(block_q8_0);
  const uint32_t dp =
      static_cast<uint32_t>(read_u16_aligned(pr)) |
      (static_cast<uint32_t>(read_u16_aligned(pr + sizeof(block_q8_0))) << 16);
  reinterpret_cast<uint32_t*>(out->d)[lane] = dp;
}

static __global__ void repack_q4_0_kernel(const uint8_t* __restrict__ src,
                                          gguf_brick_q4_0* __restrict__ dst,
                                          int64_t num_k_bricks,
                                          int64_t row_bytes,
                                          int64_t batch_stride_bytes,
                                          int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_q4_0* out = dst + b * batch_bricks + brick_idx;

  const int m = lane >> 3;
  const int kb_in_half = (lane >> 1) & 3;
  const int c = lane & 1;
  const int64_t r0 = rb * 8 + 2 * m;
  const int64_t r1 = r0 + 1;

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int64_t blk = 8 * kb0 + 4 * step + kb_in_half;
    const int64_t blk_off = blk * sizeof(block_q4_0);
    const uint8_t* p0 = base + r0 * row_bytes + blk_off + 2 + 8 * c;
    const uint8_t* p1 = base + r1 * row_bytes + blk_off + 2 + 8 * c;
    out->qs[step][lane] =
        make_uint4(read_u32_unaligned(p0), read_u32_unaligned(p0 + 4),
                   read_u32_unaligned(p1), read_u32_unaligned(p1 + 4));
  }

  const int r = lane >> 2;
  const int pair_idx = lane & 3;
  const uint8_t* pr = base + (rb * 8 + r) * row_bytes +
                      (8 * kb0 + 2 * pair_idx) * sizeof(block_q4_0);
  const uint32_t dp =
      static_cast<uint32_t>(read_u16_aligned(pr)) |
      (static_cast<uint32_t>(read_u16_aligned(pr + sizeof(block_q4_0))) << 16);
  reinterpret_cast<uint32_t*>(out->d)[lane] = dp;
}

static __global__ void repack_q4_K_kernel(const uint8_t* __restrict__ src,
                                          gguf_brick_q4_K* __restrict__ dst,
                                          int64_t num_k_bricks,
                                          int64_t row_bytes,
                                          int64_t batch_stride_bytes,
                                          int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_q4_K* out = dst + b * batch_bricks + brick_idx;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int off = 8 * (sl >> 2) + (sl & 3);
  const int64_t blk_off = kb0 * sizeof(block_q4_K);

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int m = 2 * h + step;
    const int64_t r0 = rb * 8 + 2 * m;
    const int64_t r1 = r0 + 1;
    const auto* b0 =
        reinterpret_cast<const block_q4_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 =
        reinterpret_cast<const block_q4_K*>(base + r1 * row_bytes + blk_off);
    const auto* q0 = reinterpret_cast<const uint32_t*>(b0->qs);
    const auto* q1 = reinterpret_cast<const uint32_t*>(b1->qs);
    out->qs[step][lane] =
        make_uint4(q0[off], q0[off + 4], q1[off], q1[off + 4]);
  }

  if (lane < 8) {
    const int64_t r = rb * 8 + lane;
    const auto* br =
        reinterpret_cast<const block_q4_K*>(base + r * row_bytes + blk_off);
    const auto* sc32 = reinterpret_cast<const uint32_t*>(br->scales);
    const uint32_t dm32 = *reinterpret_cast<const uint32_t*>(&br->dm);
    out->scdm[lane] = make_uint4(sc32[0], sc32[1], sc32[2], dm32);
  }
}

static __global__ void repack_q5_K_kernel(const uint8_t* __restrict__ src,
                                          gguf_brick_q5_K* __restrict__ dst,
                                          int64_t num_k_bricks,
                                          int64_t row_bytes,
                                          int64_t batch_stride_bytes,
                                          int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_q5_K* out = dst + b * batch_bricks + brick_idx;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int off = 8 * (sl >> 2) + (sl & 3);
  const int64_t blk_off = kb0 * sizeof(block_q5_K);

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int m = 2 * h + step;
    const int64_t r0 = rb * 8 + 2 * m;
    const int64_t r1 = r0 + 1;
    const auto* b0 =
        reinterpret_cast<const block_q5_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 =
        reinterpret_cast<const block_q5_K*>(base + r1 * row_bytes + blk_off);
    const auto* q0 = reinterpret_cast<const uint32_t*>(b0->qs);
    const auto* q1 = reinterpret_cast<const uint32_t*>(b1->qs);
    out->ql[step][lane] =
        make_uint4(q0[off], q0[off + 4], q1[off], q1[off + 4]);
  }

  if (lane < 16) {
    const int m = lane >> 2;
    const int rem = lane & 3;
    const int64_t r0 = rb * 8 + 2 * m;
    const int64_t r1 = r0 + 1;
    const auto* b0 =
        reinterpret_cast<const block_q5_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 =
        reinterpret_cast<const block_q5_K*>(base + r1 * row_bytes + blk_off);
    const auto* h0 = reinterpret_cast<const uint32_t*>(b0->qh);
    const auto* h1 = reinterpret_cast<const uint32_t*>(b1->qh);
    out->qh[lane] = make_uint4(h0[rem], h0[rem + 4], h1[rem], h1[rem + 4]);
  }

  if (lane < 8) {
    const int64_t r = rb * 8 + lane;
    const auto* br =
        reinterpret_cast<const block_q5_K*>(base + r * row_bytes + blk_off);
    const auto* sc32 = reinterpret_cast<const uint32_t*>(br->scales);
    const uint32_t dm32 = *reinterpret_cast<const uint32_t*>(&br->dm);
    out->scdm[lane] = make_uint4(sc32[0], sc32[1], sc32[2], dm32);
  }
}

static __global__ void repack_iq4_xs_kernel(const uint8_t* __restrict__ src,
                                            gguf_brick_iq4_xs* __restrict__ dst,
                                            int64_t num_k_bricks,
                                            int64_t row_bytes,
                                            int64_t batch_stride_bytes,
                                            int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_iq4_xs* out = dst + b * batch_bricks + brick_idx;

  const int grp = lane >> 3;
  const int ib32 = lane & 7;
  const int64_t blk_off = kb0 * sizeof(block_iq4_xs);

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int64_t r = rb * 16 + 4 * grp + step;
    const auto* br =
        reinterpret_cast<const block_iq4_xs*>(base + r * row_bytes + blk_off);
    const uint8_t* q_ptr = br->qs + 16 * ib32;
    out->qs[step][lane] = make_uint4(
        read_u32_unaligned(q_ptr + 0), read_u32_unaligned(q_ptr + 4),
        read_u32_unaligned(q_ptr + 8), read_u32_unaligned(q_ptr + 12));
  }

  if (lane < 8) {
    const int64_t r0 = rb * 16 + 2 * lane;
    const auto* b0 =
        reinterpret_cast<const block_iq4_xs*>(base + r0 * row_bytes + blk_off);
    const auto* b1 = reinterpret_cast<const block_iq4_xs*>(
        base + (r0 + 1) * row_bytes + blk_off);
    const uint32_t m0_lo = static_cast<uint32_t>(read_u16_aligned(&b0->d)) |
                           (static_cast<uint32_t>(b0->scales_h) << 16);
    const uint32_t m0_hi = read_u32_unaligned(b0->scales_l);
    const uint32_t m1_lo = static_cast<uint32_t>(read_u16_aligned(&b1->d)) |
                           (static_cast<uint32_t>(b1->scales_h) << 16);
    const uint32_t m1_hi = read_u32_unaligned(b1->scales_l);
    out->meta[lane] = make_uint4(m0_lo, m0_hi, m1_lo, m1_hi);
  }
}

static __global__ void repack_q6_K_kernel(const uint8_t* __restrict__ src,
                                          gguf_brick_q6_K* __restrict__ dst,
                                          int64_t num_k_bricks,
                                          int64_t row_bytes,
                                          int64_t batch_stride_bytes,
                                          int64_t batch_bricks) {
  const int64_t brick_idx = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const uint8_t* base = src + b * batch_stride_bytes;
  gguf_brick_q6_K* out = dst + b * batch_bricks + brick_idx;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int64_t blk_off = kb0 * sizeof(block_q6_K);

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int m = 4 * h + step;
    const int64_t r0 = rb * 16 + 2 * m;
    const int64_t r1 = r0 + 1;
    const auto* b0 =
        reinterpret_cast<const block_q6_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 =
        reinterpret_cast<const block_q6_K*>(base + r1 * row_bytes + blk_off);
    out->ql[step][lane] = make_uint4(read_u32_unaligned(b0->ql + 8 * sl),
                                     read_u32_unaligned(b0->ql + 8 * sl + 4),
                                     read_u32_unaligned(b1->ql + 8 * sl),
                                     read_u32_unaligned(b1->ql + 8 * sl + 4));
  }

  const int sub_step = sl >> 3;
  const int p = sl & 7;
  #pragma unroll
  for (int qp = 0; qp < 2; ++qp) {
    const int m = 4 * h + 2 * qp + sub_step;
    const int64_t r0 = rb * 16 + 2 * m;
    const int64_t r1 = r0 + 1;
    const auto* b0 =
        reinterpret_cast<const block_q6_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 =
        reinterpret_cast<const block_q6_K*>(base + r1 * row_bytes + blk_off);
    out->qh[qp][lane] = make_uint4(read_u32_unaligned(b0->qh + 8 * p),
                                   read_u32_unaligned(b0->qh + 8 * p + 4),
                                   read_u32_unaligned(b1->qh + 8 * p),
                                   read_u32_unaligned(b1->qh + 8 * p + 4));
  }

  if (lane < 16) {
    const int64_t r = rb * 16 + lane;
    const auto* br =
        reinterpret_cast<const block_q6_K*>(base + r * row_bytes + blk_off);
    out->sc[lane] = make_uint4(read_u32_unaligned(br->scales + 0),
                               read_u32_unaligned(br->scales + 4),
                               read_u32_unaligned(br->scales + 8),
                               read_u32_unaligned(br->scales + 12));
  }
  if (lane < 8) {
    const int64_t r0 = rb * 16 + 2 * lane;
    const auto* b0 =
        reinterpret_cast<const block_q6_K*>(base + r0 * row_bytes + blk_off);
    const auto* b1 = reinterpret_cast<const block_q6_K*>(
        base + (r0 + 1) * row_bytes + blk_off);
    const uint32_t pair_d =
        static_cast<uint32_t>(read_u16_aligned(&b0->d)) |
        (static_cast<uint32_t>(read_u16_aligned(&b1->d)) << 16);
    reinterpret_cast<uint32_t*>(out->d)[lane] = pair_d;
  }
}

template <typename scalar_t>
struct alignas(sizeof(scalar_t) * 4) DequantVec4 {
  scalar_t val[4];
};

template <typename scalar_t>
static __global__ void dequantize_iq4_xs_repacked_kernel(
    const gguf_brick_iq4_xs* __restrict__ bricks, scalar_t* __restrict__ dst,
    int64_t total_bricks, int64_t num_k_bricks, int64_t cols) {
  const int64_t brick_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (brick_idx >= total_bricks) {
    return;
  }
  const int lane = threadIdx.x;
  const int grp = lane >> 3;
  const int ib32 = lane & 7;
  const int64_t rb = brick_idx / num_k_bricks;
  const int64_t kb0 = brick_idx % num_k_bricks;
  const gguf_brick_iq4_xs* br = bricks + brick_idx;
  const uint4 mv = (lane < 8) ? br->meta[lane] : make_uint4(0, 0, 0, 0);
  const int64_t col_base = kb0 * 256 + 32 * ib32;

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int r = 4 * grp + step;
    const uint4 m_pair = make_uint4(__shfl_sync(0xFFFFFFFFu, mv.x, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.y, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.z, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.w, r >> 1));
    const uint32_t m_lo = (r & 1) ? m_pair.z : m_pair.x;
    const uint32_t m_hi = (r & 1) ? m_pair.w : m_pair.y;
    const float df =
        __half2float(__ushort_as_half(static_cast<uint16_t>(m_lo & 0xFFFFu)));
    const int ls = static_cast<int>(((m_hi >> (4 * ib32)) & 0xFu) |
                                    ((((m_lo >> 16) >> (2 * ib32)) & 3u) << 4));
    const float scale = df * static_cast<float>(ls - 32);
    const uint4 q4 = br->qs[step][lane];
    const uint32_t q4_arr[4] = {q4.x, q4.y, q4.z, q4.w};
    auto* row_vec = reinterpret_cast<DequantVec4<scalar_t>*>(
        dst + (rb * 16 + r) * cols + col_base);
  #pragma unroll
    for (int w = 0; w < 4; ++w) {
      int v_lo, v_hi;
      unpack_iq4nl_bytes(q4_arr[w], v_lo, v_hi);
      DequantVec4<scalar_t> out_lo, out_hi;
      const auto* b_lo = reinterpret_cast<const int8_t*>(&v_lo);
      const auto* b_hi = reinterpret_cast<const int8_t*>(&v_hi);
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        out_lo.val[j] =
            static_cast<scalar_t>(scale * static_cast<float>(b_lo[j]));
        out_hi.val[j] =
            static_cast<scalar_t>(scale * static_cast<float>(b_hi[j]));
      }
      row_vec[w] = out_lo;
      row_vec[w + 4] = out_hi;
    }
  }
}

template <typename scalar_t>
static inline void launch_dequantize_iq4_xs_repacked(
    const void* bricks, scalar_t* dst, int64_t total_bricks,
    int64_t num_k_bricks, int64_t cols, cudaStream_t stream) {
  const dim3 block(32, 4, 1);
  const dim3 grid((total_bricks + 3) / 4, 1, 1);
  dequantize_iq4_xs_repacked_kernel<scalar_t><<<grid, block, 0, stream>>>(
      static_cast<const gguf_brick_iq4_xs*>(bricks), dst, total_bricks,
      num_k_bricks, cols);
}

#endif  // USE_ROCM

}  // namespace vllm_gguf

bool ggml_can_repack(int64_t type, int64_t rows, int64_t cols) {
  return vllm_gguf::can_repack_shape(type, rows, cols);
}

Tensor ggml_repack_weight(Tensor W, int64_t type, int64_t rows, int64_t cols) {
  STD_TORCH_CHECK(vllm_gguf::can_repack_shape(type, rows, cols),
                  "Unsupported shape or quant type for ggml_repack_weight");
  STD_TORCH_CHECK(W.is_contiguous(), "Weight tensor must be contiguous");
  STD_TORCH_CHECK(W.dim() == 2 || W.dim() == 3,
                  "Weight tensor must be 2D or 3D");

#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_repack_weight is only enabled on CUDA");
  return W;
#else
  const int32_t device_idx = W.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);

  const int64_t outer = (W.dim() == 3) ? W.sizes()[0] : 1;
  const int64_t row_bytes = W.sizes()[W.dim() - 1];
  const int64_t batch_stride_bytes = rows * row_bytes;
  const int64_t num_k_bricks = cols / 256;
  Tensor out = torch::stable::new_empty(W, W.sizes(), ScalarType::Byte);

  const auto* src_ptr = static_cast<const uint8_t*>(W.data_ptr());
  auto* dst_ptr = out.data_ptr();

  #define GGUF_LAUNCH_REPACK(R_B, KERN, BRICK_T)                             \
    do {                                                                     \
      const int64_t batch_bricks = (rows / (R_B)) * num_k_bricks;            \
      const dim3 grid(batch_bricks, outer, 1);                               \
      KERN<<<grid, 32, 0, stream>>>(src_ptr, static_cast<BRICK_T*>(dst_ptr), \
                                    num_k_bricks, row_bytes,                 \
                                    batch_stride_bytes, batch_bricks);       \
    } while (0)

  switch (type) {
    case vllm_gguf::GGUF_TYPE_Q8_0:
      GGUF_LAUNCH_REPACK(8, vllm_gguf::repack_q8_0_kernel,
                         vllm_gguf::gguf_brick_q8_0);
      break;
    case vllm_gguf::GGUF_TYPE_Q4_0:
      GGUF_LAUNCH_REPACK(8, vllm_gguf::repack_q4_0_kernel,
                         vllm_gguf::gguf_brick_q4_0);
      break;
    case vllm_gguf::GGUF_TYPE_Q4_K:
      GGUF_LAUNCH_REPACK(8, vllm_gguf::repack_q4_K_kernel,
                         vllm_gguf::gguf_brick_q4_K);
      break;
    case vllm_gguf::GGUF_TYPE_Q5_K:
      GGUF_LAUNCH_REPACK(8, vllm_gguf::repack_q5_K_kernel,
                         vllm_gguf::gguf_brick_q5_K);
      break;
    case vllm_gguf::GGUF_TYPE_IQ4_XS:
      GGUF_LAUNCH_REPACK(16, vllm_gguf::repack_iq4_xs_kernel,
                         vllm_gguf::gguf_brick_iq4_xs);
      break;
    case vllm_gguf::GGUF_TYPE_Q6_K:
      GGUF_LAUNCH_REPACK(16, vllm_gguf::repack_q6_K_kernel,
                         vllm_gguf::gguf_brick_q6_K);
      break;
    default:
      STD_TORCH_CHECK(false, "Unsupported quant type in ggml_repack_weight");
  }
  #undef GGUF_LAUNCH_REPACK
  return out;
#endif
}

Tensor ggml_dequantize_repacked(Tensor W, int64_t type, int64_t m, int64_t n,
                                std::optional<ScalarType> dtype) {
  STD_TORCH_CHECK(type == vllm_gguf::GGUF_TYPE_IQ4_XS &&
                      vllm_gguf::can_repack_shape(type, m, n),
                  "Unsupported type or shape for ggml_dequantize_repacked");
  STD_TORCH_CHECK(W.is_contiguous(), "Weight tensor must be contiguous");

#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_dequantize_repacked is only enabled on CUDA");
  return W;
#else
  const int32_t device_idx = W.get_device_index();
  const DeviceGuard device_guard(device_idx);
  const auto dtype_ = dtype.value_or(ScalarType::Half);
  Tensor out = torch::stable::new_empty(W, {m, n}, dtype_);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);
  const int64_t num_k_bricks = n / 256;
  const int64_t total_bricks = (m / 16) * num_k_bricks;

  VLLM_DISPATCH_FLOATING_TYPES(
      out.scalar_type(), "ggml_dequantize_repacked", [&] {
        vllm_gguf::launch_dequantize_iq4_xs_repacked<scalar_t>(
            W.data_ptr(), static_cast<scalar_t*>(out.data_ptr()), total_bricks,
            num_k_bricks, n, stream);
      });
  return out;
#endif
}
