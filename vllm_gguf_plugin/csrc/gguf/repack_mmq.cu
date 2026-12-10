// SPDX-License-Identifier: Apache-2.0
#include "repack.cuh"
#include "ggml-common.h"
#include "vecdotq.cuh"

using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using torch::stable::accelerator::DeviceGuard;

namespace vllm_gguf {

#ifndef USE_ROCM

constexpr int REPACK_MMQ_Y = 32;
constexpr int REPACK_MMQ_WARPS = 4;
constexpr int REPACK_MOE_X = 4;

static __device__ __forceinline__ void unpack_q45_scales_smem(const uint4& sd,
                                                              int* x_sc_row,
                                                              half2& dm_out) {
  x_sc_row[0] = static_cast<int>(sd.x & 0x3F3F3F3Fu);
  x_sc_row[1] =
      static_cast<int>((sd.z & 0x0F0F0F0Fu) | ((sd.x >> 2) & 0x30303030u));
  x_sc_row[2] = static_cast<int>(sd.y & 0x3F3F3F3Fu);
  x_sc_row[3] = static_cast<int>(((sd.z >> 4) & 0x0F0F0F0Fu) |
                                 ((sd.y >> 2) & 0x30303030u));
  dm_out = *reinterpret_cast<const half2*>(&sd.w);
}

static __device__ __forceinline__ void write_q5k_smem_word(int* x_ql, int row_i,
                                                           int kqsx,
                                                           uint32_t ql_w,
                                                           uint32_t qh_w) {
  const int ky = 2 * kqsx;
  const int ql0 = static_cast<int>(ql_w & 0x0F0F0F0Fu);
  const int ql1 = static_cast<int>((ql_w >> 4) & 0x0F0F0F0Fu);
  const int qh0 =
      static_cast<int>(((qh_w >> (2 * (kqsx / 8) + 0)) << 4) & 0x10101010u);
  const int qh1 =
      static_cast<int>(((qh_w >> (2 * (kqsx / 8) + 1)) << 4) & 0x10101010u);
  const int kq0 = ky - (ky % 16) + (kqsx % 8);
  x_ql[row_i * 65 + kq0] = ql0 | qh0;
  x_ql[row_i * 65 + kq0 + 8] = ql1 | qh1;
}

static __device__ __forceinline__ void write_q6k_smem_word(int* x_ql, int row_i,
                                                           int kqsx,
                                                           uint32_t ql_w,
                                                           uint32_t qh_w) {
  const int ky = 2 * kqsx;
  const int shift = 2 * ((kqsx % 16) / 8);
  const uint32_t ql0 = ql_w & 0x0F0F0F0Fu;
  const uint32_t ql1 = (ql_w >> 4) & 0x0F0F0F0Fu;
  const uint32_t qh0 = ((qh_w >> shift) << 4) & 0x30303030u;
  const uint32_t qh1 = (qh_w >> shift) & 0x30303030u;
  const int kq0 = ky - (ky % 32) + (kqsx % 16);
  x_ql[row_i * 65 + kq0] = q6_sub32_bytes(ql0 | qh0);
  x_ql[row_i * 65 + kq0 + 16] = q6_sub32_bytes(ql1 | qh1);
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_q8_0(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  (void)x_sc;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int eff_br_r = need_check ? min(warp_id, i_max / 8) : warp_id;
  const int ib_brick = ib0 / 8;
  const int hk = (ib0 / 4) & 1;
  const auto* br = static_cast<const gguf_brick_q8_0*>(vx) +
                   static_cast<size_t>(row_x_0 / 8 + eff_br_r) * num_k_bricks +
                   ib_brick;
  float* x_dmf = reinterpret_cast<float*>(x_dm);
  const int m = lane >> 3;
  const int kb_bit = (lane >> 2) & 1;
  const int c = lane & 3;
  const int i0 = 8 * warp_id + 2 * m;
  const int i1 = i0 + 1;

  #pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const uint4 qv = br->qs[hk][sub][lane];
    const int k0 = (2 * sub + kb_bit) * 8 + 2 * c;
    x_ql[i0 * 33 + k0 + 0] = static_cast<int>(qv.x);
    x_ql[i0 * 33 + k0 + 1] = static_cast<int>(qv.y);
    x_ql[i1 * 33 + k0 + 0] = static_cast<int>(qv.z);
    x_ql[i1 * 33 + k0 + 1] = static_cast<int>(qv.w);
  }
  if (lane < 16) {
    const int r = lane >> 1;
    const int pair_in_hk = lane & 1;
    const uint32_t dp =
        reinterpret_cast<const uint32_t*>(br->d)[4 * r + 2 * hk + pair_in_hk];
    const int row_i = 8 * warp_id + r;
    x_dmf[row_i * 4 + row_i / 8 + 2 * pair_in_hk + 0] =
        __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xFFFFu)));
    x_dmf[row_i * 4 + row_i / 8 + 2 * pair_in_hk + 1] =
        __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16)));
  }
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_q4_0(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  (void)x_sc;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int eff_br_r = need_check ? min(warp_id, i_max / 8) : warp_id;
  const int ib_brick = ib0 / 8;
  const auto* br = static_cast<const gguf_brick_q4_0*>(vx) +
                   static_cast<size_t>(row_x_0 / 8 + eff_br_r) * num_k_bricks +
                   ib_brick;
  float* x_dmf = reinterpret_cast<float*>(x_dm);
  const int m = lane >> 3;
  const int kb_in_half = (lane >> 1) & 3;
  const int c = lane & 1;
  const int i0 = 8 * warp_id + 2 * m;
  const int i1 = i0 + 1;

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const uint4 qv = br->qs[step][lane];
    const int k0 = (4 * step + kb_in_half) * 4 + 2 * c;
    x_ql[i0 * 33 + k0 + 0] = static_cast<int>(qv.x);
    x_ql[i0 * 33 + k0 + 1] = static_cast<int>(qv.y);
    x_ql[i1 * 33 + k0 + 0] = static_cast<int>(qv.z);
    x_ql[i1 * 33 + k0 + 1] = static_cast<int>(qv.w);
  }
  const int r = lane >> 2;
  const int pair_idx = lane & 3;
  const uint32_t dp = reinterpret_cast<const uint32_t*>(br->d)[lane];
  const int row_i = 8 * warp_id + r;
  x_dmf[row_i * 8 + row_i / 4 + 2 * pair_idx + 0] =
      __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xFFFFu)));
  x_dmf[row_i * 8 + row_i / 4 + 2 * pair_idx + 1] =
      __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16)));
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_q4_K(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int eff_br_r = need_check ? min(warp_id, i_max / 8) : warp_id;
  const auto* br = static_cast<const gguf_brick_q4_K*>(vx) +
                   static_cast<size_t>(row_x_0 / 8 + eff_br_r) * num_k_bricks +
                   ib0;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int off = 8 * (sl >> 2) + (sl & 3);
  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int m = 2 * h + step;
    const int i0 = 8 * warp_id + 2 * m;
    const int i1 = i0 + 1;
    const uint4 qv = br->qs[step][lane];
    x_ql[i0 * 33 + off] = static_cast<int>(qv.x);
    x_ql[i0 * 33 + off + 4] = static_cast<int>(qv.y);
    x_ql[i1 * 33 + off] = static_cast<int>(qv.z);
    x_ql[i1 * 33 + off + 4] = static_cast<int>(qv.w);
  }
  if (lane < 8) {
    const int row_i = 8 * warp_id + lane;
    unpack_q45_scales_smem(br->scdm[lane], &x_sc[row_i * 4 + row_i / 8],
                           x_dm[row_i]);
  }
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_q5_K(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int eff_br_r = need_check ? min(warp_id, i_max / 8) : warp_id;
  const auto* br = static_cast<const gguf_brick_q5_K*>(vx) +
                   static_cast<size_t>(row_x_0 / 8 + eff_br_r) * num_k_bricks +
                   ib0;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int lane0 = 16 * h;
  const uint32_t hm = (h == 0) ? 0x0000FFFFu : 0xFFFF0000u;
  const int off = 8 * (sl >> 2) + (sl & 3);
  const int rem = sl & 3;
  const uint4 qh_lane = (sl < 8) ? br->qh[8 * h + sl] : make_uint4(0, 0, 0, 0);

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const uint4 qlv = br->ql[step][lane];
    const int src_ln = lane0 + 4 * step + rem;
    const uint32_t h00 = __shfl_sync(hm, qh_lane.x, src_ln);
    const uint32_t h01 = __shfl_sync(hm, qh_lane.y, src_ln);
    const uint32_t h10 = __shfl_sync(hm, qh_lane.z, src_ln);
    const uint32_t h11 = __shfl_sync(hm, qh_lane.w, src_ln);
    const int i0 = 8 * warp_id + 2 * (2 * h + step);
    const int i1 = i0 + 1;
    write_q5k_smem_word(x_ql, i0, off, qlv.x, h00);
    write_q5k_smem_word(x_ql, i0, off + 4, qlv.y, h01);
    write_q5k_smem_word(x_ql, i1, off, qlv.z, h10);
    write_q5k_smem_word(x_ql, i1, off + 4, qlv.w, h11);
  }
  if (lane < 8) {
    const int row_i = 8 * warp_id + lane;
    unpack_q45_scales_smem(br->scdm[lane], &x_sc[row_i * 4 + row_i / 8],
                           x_dm[row_i]);
  }
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_iq4_xs(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  (void)x_sc;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int br_r = warp_id >> 1;
  const int sub_w = warp_id & 1;
  const int eff_br_r = need_check ? min(br_r, i_max / 16) : br_r;
  const int ib_brick = ib0 / 8;
  const int hk = (ib0 / 4) & 1;
  const auto* br = static_cast<const gguf_brick_iq4_xs*>(vx) +
                   static_cast<size_t>(row_x_0 / 16 + eff_br_r) * num_k_bricks +
                   ib_brick;

  const int step = 2 * sub_w + (lane >> 4);
  const int grp = (lane >> 2) & 3;
  const int sub_ib = lane & 3;
  const int row_i = 16 * br_r + 4 * grp + step;
  const uint4 q4 = br->qs[step][8 * grp + 4 * hk + sub_ib];
  const uint32_t q4_arr[4] = {q4.x, q4.y, q4.z, q4.w};
  int* dst_ql = &x_ql[row_i * 33 + 8 * sub_ib];
  #pragma unroll
  for (int w = 0; w < 4; ++w) {
    int v_lo, v_hi;
    unpack_iq4nl_bytes(q4_arr[w], v_lo, v_hi);
    dst_ql[w + 0] = v_lo;
    dst_ql[w + 4] = v_hi;
  }
  if (sub_w == 0 && lane < 16) {
    const int r_i = 16 * br_r + lane;
    const uint4 mv = br->meta[lane >> 1];
    const uint32_t m_lo = (lane & 1) ? mv.z : mv.x;
    const uint32_t m_hi = (lane & 1) ? mv.w : mv.y;
    const float d_f =
        __half2float(__ushort_as_half(static_cast<uint16_t>(m_lo & 0xFFFFu)));
    const uint32_t sh = m_lo >> 16;
    float* dst_dm = reinterpret_cast<float*>(x_dm) + r_i * 4 + r_i / 8;
  #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ib = 4 * hk + k;
      const int ls = static_cast<int>(((m_hi >> (4 * ib)) & 0xFu) |
                                      (((sh >> (2 * ib)) & 0x3u) << 4));
      dst_dm[k] = d_f * static_cast<float>(ls - 32);
    }
  }
}

template <bool need_check>
static __device__ __forceinline__ void load_tiles_repacked_q6_K(
    const void* __restrict__ vx, int row_x_0, int ib0, int num_k_bricks,
    int i_max, int* __restrict__ x_ql, half2* __restrict__ x_dm,
    int* __restrict__ x_qh, int* __restrict__ x_sc) {
  (void)x_qh;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  const int br_r = warp_id >> 1;
  const int qp = warp_id & 1;
  const int eff_br_r = need_check ? min(br_r, i_max / 16) : br_r;
  const auto* br = static_cast<const gguf_brick_q6_K*>(vx) +
                   static_cast<size_t>(row_x_0 / 16 + eff_br_r) * num_k_bricks +
                   ib0;

  const int h = lane >> 4;
  const int sl = lane & 15;
  const int lane0 = 16 * h;
  const uint32_t hm = (h == 0) ? 0x0000FFFFu : 0xFFFF0000u;
  const int p = 4 * (sl >> 3) + (sl & 3);
  const uint4 qhc = br->qh[qp][lane];

  #pragma unroll
  for (int sub_s = 0; sub_s < 2; ++sub_s) {
    const int step = 2 * qp + sub_s;
    const uint4 qlv = br->ql[step][lane];
    const int src_ln = lane0 + 8 * sub_s + p;
    const uint32_t h00 = __shfl_sync(hm, qhc.x, src_ln);
    const uint32_t h01 = __shfl_sync(hm, qhc.y, src_ln);
    const uint32_t h10 = __shfl_sync(hm, qhc.z, src_ln);
    const uint32_t h11 = __shfl_sync(hm, qhc.w, src_ln);
    const int m = 4 * h + step;
    const int i0 = 16 * br_r + 2 * m;
    const int i1 = i0 + 1;
    write_q6k_smem_word(x_ql, i0, 2 * sl, qlv.x, h00);
    write_q6k_smem_word(x_ql, i0, 2 * sl + 1, qlv.y, h01);
    write_q6k_smem_word(x_ql, i1, 2 * sl, qlv.z, h10);
    write_q6k_smem_word(x_ql, i1, 2 * sl + 1, qlv.w, h11);
  }
  if (qp == 0 && lane < 16) {
    const int row_i = 16 * br_r + lane;
    const uint4 sv = br->sc[lane];
    int* sc_dst = &x_sc[row_i * 4 + row_i / 8];
    sc_dst[0] = static_cast<int>(sv.x);
    sc_dst[1] = static_cast<int>(sv.y);
    sc_dst[2] = static_cast<int>(sv.z);
    sc_dst[3] = static_cast<int>(sv.w);
    const uint4 dv = br->d[lane >> 3];
    const uint16_t dh = reinterpret_cast<const uint16_t*>(&dv)[lane & 7];
    reinterpret_cast<float*>(x_dm)[row_i] = __half2float(__ushort_as_half(dh));
  }
}

template <int Type, bool need_check>
static __device__ __forceinline__ void dispatch_load_tiles_repacked(
    const void* vx, int row_x_0, int ib0, int num_k_bricks, int i_max,
    int* x_ql, half2* x_dm, int* x_qh, int* x_sc) {
  if constexpr (Type == GGUF_TYPE_Q8_0) {
    load_tiles_repacked_q8_0<need_check>(vx, row_x_0, ib0, num_k_bricks, i_max,
                                         x_ql, x_dm, x_qh, x_sc);
  } else if constexpr (Type == GGUF_TYPE_Q4_0) {
    load_tiles_repacked_q4_0<need_check>(vx, row_x_0, ib0, num_k_bricks, i_max,
                                         x_ql, x_dm, x_qh, x_sc);
  } else if constexpr (Type == GGUF_TYPE_Q4_K) {
    load_tiles_repacked_q4_K<need_check>(vx, row_x_0, ib0, num_k_bricks, i_max,
                                         x_ql, x_dm, x_qh, x_sc);
  } else if constexpr (Type == GGUF_TYPE_Q5_K) {
    load_tiles_repacked_q5_K<need_check>(vx, row_x_0, ib0, num_k_bricks, i_max,
                                         x_ql, x_dm, x_qh, x_sc);
  } else if constexpr (Type == GGUF_TYPE_IQ4_XS) {
    load_tiles_repacked_iq4_xs<need_check>(vx, row_x_0, ib0, num_k_bricks,
                                           i_max, x_ql, x_dm, x_qh, x_sc);
  } else if constexpr (Type == GGUF_TYPE_Q6_K) {
    load_tiles_repacked_q6_K<need_check>(vx, row_x_0, ib0, num_k_bricks, i_max,
                                         x_ql, x_dm, x_qh, x_sc);
  }
}

template <typename scalar_t, int Type, int qk, int qr, int qi, bool need_sum,
          int mmq_x, int vdr, allocate_tiles_cuda_t allocate_tiles,
          vec_dot_q_mul_mat_cuda_t vec_dot, bool need_check>
static __global__ void mul_mat_q_repacked_kernel(const void* __restrict__ vx,
                                                 const void* __restrict__ vy,
                                                 scalar_t* __restrict__ dst,
                                                 int ncols_x, int nrows_x,
                                                 int ncols_y, int nrows_y,
                                                 int nrows_dst) {
  constexpr int mmq_y = REPACK_MMQ_Y;
  constexpr int nwarps = REPACK_MMQ_WARPS;
  using Traits = BrickTraits<Type>;

  const auto* y = static_cast<const block_q8_1*>(vy);
  const int blocks_per_row_x = ncols_x / qk;
  const int num_k_bricks = ncols_x / Traits::K_BRICK;
  const int blocks_per_col_y = nrows_y / QK8_1;
  const int blocks_per_warp = WARP_SIZE_GGUF / qi;

  const int row_x_0 = blockIdx.x * mmq_y;
  const int col_y_0 = blockIdx.y * mmq_x;

  int* tile_x_ql = nullptr;
  half2* tile_x_dm = nullptr;
  int* tile_x_qh = nullptr;
  int* tile_x_sc = nullptr;
  allocate_tiles(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);

  __shared__ int tile_y_qs[mmq_x * WARP_SIZE_GGUF];
  __shared__ half2 tile_y_ds[mmq_x * (WARP_SIZE_GGUF / QI8_1)];

  float sum[mmq_y / WARP_SIZE_GGUF][mmq_x / nwarps] = {{0.0f}};
  const int linear_tid = threadIdx.y * WARP_SIZE_GGUF + threadIdx.x;

  for (int ib0 = 0; ib0 < blocks_per_row_x; ib0 += blocks_per_warp) {
    dispatch_load_tiles_repacked<Type, need_check>(
        vx, row_x_0, ib0, num_k_bricks, nrows_x - row_x_0 - 1, tile_x_ql,
        tile_x_dm, tile_x_qh, tile_x_sc);

  #pragma unroll
    for (int ir = 0;
         ir < qr && ib0 + ir * blocks_per_warp / qr < blocks_per_row_x; ++ir) {
      const int kqs = ir * WARP_SIZE_GGUF + threadIdx.x;
      const int kbxd = kqs / QI8_1;
  #pragma unroll
      for (int i = 0; i < mmq_x; i += nwarps) {
        const int col_y_eff =
            min(col_y_0 + static_cast<int>(threadIdx.y) + i, ncols_y - 1);
        const block_q8_1* by0 =
            &y[static_cast<size_t>(col_y_eff) * blocks_per_col_y +
               ib0 * (qk / QK8_1) + kbxd];
        tile_y_qs[(threadIdx.y + i) * WARP_SIZE_GGUF + kqs % WARP_SIZE_GGUF] =
            get_int_from_int8_aligned(by0->qs, threadIdx.x % QI8_1);
      }

      for (int idx = linear_tid; idx < mmq_x * (WARP_SIZE_GGUF / QI8_1);
           idx += nwarps * WARP_SIZE_GGUF) {
        const int ids = idx / (WARP_SIZE_GGUF / QI8_1);
        const int kby = idx % (WARP_SIZE_GGUF / QI8_1);
        const int col_y_eff = min(col_y_0 + ids, ncols_y - 1);
        const half2 dsi =
            y[static_cast<size_t>(col_y_eff) * blocks_per_col_y +
              ib0 * (qk / QK8_1) + ir * (WARP_SIZE_GGUF / QI8_1) + kby]
                .ds;
        half2* dsi_dst = &tile_y_ds[idx];
        if constexpr (need_sum) {
          *dsi_dst = dsi;
        } else {
          *reinterpret_cast<float*>(dsi_dst) = __low2float(dsi);
        }
      }
      __syncthreads();

      for (int k = ir * WARP_SIZE_GGUF / qr; k < (ir + 1) * WARP_SIZE_GGUF / qr;
           k += vdr) {
  #pragma unroll
        for (int j = 0; j < mmq_x; j += nwarps) {
          sum[0][j / nwarps] +=
              vec_dot(tile_x_ql, tile_x_dm, tile_x_qh, tile_x_sc, tile_y_qs,
                      tile_y_ds, threadIdx.x, threadIdx.y + j, k);
        }
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int j = 0; j < mmq_x; j += nwarps) {
    const int col_dst = col_y_0 + j + threadIdx.y;
    if (col_dst >= ncols_y) {
      return;
    }
    const int row_dst = row_x_0 + threadIdx.x;
    if (row_dst < nrows_dst) {
      dst[static_cast<size_t>(col_dst) * nrows_dst + row_dst] =
          static_cast<scalar_t>(sum[0][j / nwarps]);
    }
  }
}

template <typename scalar_t, int Type, int qk, int qr, int qi, bool need_sum,
          int vdr, allocate_tiles_cuda_t allocate_tiles,
          vec_dot_q_mul_mat_cuda_t vec_dot, bool need_check>
static __global__ void moe_q_repacked_kernel(
    const void* __restrict__ vx, const void* __restrict__ vy,
    scalar_t* __restrict__ dst, const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded, size_t exp_stride_bytes,
    int num_experts, int ncols_x, int nrows_x, int ncols_y, int nrows_y,
    int nrows_dst, int top_k) {
  constexpr int mmq_x = REPACK_MOE_X;
  constexpr int mmq_y = REPACK_MMQ_Y;
  using Traits = BrickTraits<Type>;

  const int col_dst_0 = blockIdx.y * mmq_x;
  if (col_dst_0 >= num_tokens_post_padded[0]) {
    return;
  }
  const int exp_idx = expert_ids[blockIdx.y];
  if (exp_idx < 0 || exp_idx >= num_experts) {
    return;
  }

  const int token_off = sorted_token_ids[col_dst_0 + threadIdx.y];
  const int ncols_dst = ncols_y * top_k;
  const int row_x_0 = blockIdx.x * mmq_y;
  const int blocks_per_row_x = ncols_x / qk;
  const int num_k_bricks = ncols_x / Traits::K_BRICK;
  const int blocks_per_col_y = nrows_y / QK8_1;
  const int blocks_per_warp = WARP_SIZE_GGUF / qi;

  const void* x_exp = static_cast<const char*>(vx) +
                      static_cast<size_t>(exp_idx) * exp_stride_bytes;
  const auto* y = static_cast<const block_q8_1*>(vy);

  int* tile_x_ql = nullptr;
  half2* tile_x_dm = nullptr;
  int* tile_x_qh = nullptr;
  int* tile_x_sc = nullptr;
  allocate_tiles(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);

  __shared__ int tile_y_qs[mmq_x * WARP_SIZE_GGUF];
  __shared__ half2 tile_y_ds[mmq_x * (WARP_SIZE_GGUF / QI8_1)];

  float sum = 0.0f;
  const int n_per_r = (qk * blocks_per_warp) / qr;

  for (int ib0 = 0; ib0 < blocks_per_row_x; ib0 += blocks_per_warp) {
    dispatch_load_tiles_repacked<Type, need_check>(
        x_exp, row_x_0, ib0, num_k_bricks, nrows_x - row_x_0 - 1, tile_x_ql,
        tile_x_dm, tile_x_qh, tile_x_sc);

  #pragma unroll
    for (int ir = 0; ir < qr && ib0 * qk + ir * n_per_r < ncols_x; ++ir) {
      const int kqs = ir * WARP_SIZE_GGUF + threadIdx.x;
      const int kbxd = kqs / QI8_1;
      const int col_y_eff = token_off / top_k;
      const int block_x = ib0 * (qk / QK8_1) + kbxd;
      if (col_y_eff < ncols_y && block_x < blocks_per_col_y) {
        const block_q8_1* by0 =
            &y[static_cast<size_t>(col_y_eff) * blocks_per_col_y + block_x];
        tile_y_qs[threadIdx.y * WARP_SIZE_GGUF + kqs % WARP_SIZE_GGUF] =
            get_int_from_int8_aligned(by0->qs, threadIdx.x % QI8_1);
      }

      if (threadIdx.x < n_per_r / QK8_1) {
        const int kby = threadIdx.x % (WARP_SIZE_GGUF / QI8_1);
        const int bx_ds =
            ib0 * (qk / QK8_1) + ir * (WARP_SIZE_GGUF / QI8_1) + kby;
        if (col_y_eff < ncols_y && bx_ds < blocks_per_col_y) {
          const half2 dsi =
              y[static_cast<size_t>(col_y_eff) * blocks_per_col_y + bx_ds].ds;
          half2* dsi_dst =
              &tile_y_ds[threadIdx.y * (WARP_SIZE_GGUF / QI8_1) + kby];
          if constexpr (need_sum) {
            *dsi_dst = dsi;
          } else {
            *reinterpret_cast<float*>(dsi_dst) = __low2float(dsi);
          }
        }
      }
      __syncthreads();

      for (int k = ir * WARP_SIZE_GGUF / qr; k < (ir + 1) * WARP_SIZE_GGUF / qr;
           k += vdr) {
        sum += vec_dot(tile_x_ql, tile_x_dm, tile_x_qh, tile_x_sc, tile_y_qs,
                       tile_y_ds, threadIdx.x, threadIdx.y, k);
      }
      __syncthreads();
    }
  }

  if (token_off < ncols_dst) {
    const int row_dst = row_x_0 + threadIdx.x;
    if (row_dst < nrows_dst) {
      dst[static_cast<size_t>(token_off) * nrows_dst + row_dst] =
          static_cast<scalar_t>(sum);
    }
  }
}

template <typename scalar_t, int Type, int qk, int qr, int qi, bool need_sum,
          int vdr, allocate_tiles_cuda_t allocate_tiles,
          vec_dot_q_mul_mat_cuda_t vec_dot>
static void launch_mmq_repacked(const void* vx, const void* vy, scalar_t* dst,
                                int cols, int rows, int batch, int padded,
                                cudaStream_t stream) {
  const int grid_x = (rows + REPACK_MMQ_Y - 1) / REPACK_MMQ_Y;
  const dim3 block(WARP_SIZE_GGUF, REPACK_MMQ_WARPS, 1);
  const bool aligned_rows = (rows % REPACK_MMQ_Y == 0);

  auto run = [&](auto mmq_x_tag) {
    constexpr int MX = decltype(mmq_x_tag)::value;
    const dim3 grid(grid_x, (batch + MX - 1) / MX, 1);
    if (aligned_rows) {
      mul_mat_q_repacked_kernel<scalar_t, Type, qk, qr, qi, need_sum, MX, vdr,
                                allocate_tiles, vec_dot, false>
          <<<grid, block, 0, stream>>>(vx, vy, dst, cols, rows, batch, padded,
                                       rows);
    } else {
      mul_mat_q_repacked_kernel<scalar_t, Type, qk, qr, qi, need_sum, MX, vdr,
                                allocate_tiles, vec_dot, true>
          <<<grid, block, 0, stream>>>(vx, vy, dst, cols, rows, batch, padded,
                                       rows);
    }
  };

  if (batch >= 32) {
    run(std::integral_constant<int, 32>{});
  } else if (batch >= 16) {
    run(std::integral_constant<int, 16>{});
  } else {
    run(std::integral_constant<int, 8>{});
  }
}

template <typename scalar_t, int Type, int qk, int qr, int qi, bool need_sum,
          int vdr, allocate_tiles_cuda_t allocate_tiles,
          vec_dot_q_mul_mat_cuda_t vec_dot>
static void launch_moe_mmq_repacked(
    const void* vx, const void* vy, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    size_t exp_stride_bytes, int num_experts, int cols, int rows, int tokens,
    int padded, int top_k, int tokens_post_padded, cudaStream_t stream) {
  const dim3 grid((rows + REPACK_MMQ_Y - 1) / REPACK_MMQ_Y,
                  (tokens_post_padded + REPACK_MOE_X - 1) / REPACK_MOE_X, 1);
  const dim3 block(WARP_SIZE_GGUF, REPACK_MMQ_WARPS, 1);
  if (rows % REPACK_MMQ_Y == 0) {
    moe_q_repacked_kernel<scalar_t, Type, qk, qr, qi, need_sum, vdr,
                          allocate_tiles, vec_dot, false>
        <<<grid, block, 0, stream>>>(vx, vy, dst, sorted_token_ids, expert_ids,
                                     num_tokens_post_padded, exp_stride_bytes,
                                     num_experts, cols, rows, tokens, padded,
                                     rows, top_k);
  } else {
    moe_q_repacked_kernel<scalar_t, Type, qk, qr, qi, need_sum, vdr,
                          allocate_tiles, vec_dot, true>
        <<<grid, block, 0, stream>>>(vx, vy, dst, sorted_token_ids, expert_ids,
                                     num_tokens_post_padded, exp_stride_bytes,
                                     num_experts, cols, rows, tokens, padded,
                                     rows, top_k);
  }
}

#endif  // USE_ROCM

}  // namespace vllm_gguf

Tensor ggml_mul_mat_a8_repacked(Tensor W, Tensor X, int64_t type, int64_t row) {
#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_mul_mat_a8_repacked is CUDA-only");
  return X;
#else
  const int64_t col = X.sizes()[1];
  const int64_t padded = (col + 511) / 512 * 512;
  const int64_t batch = X.sizes()[0];
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);

  Tensor Y = torch::stable::new_empty(W, {batch, row}, X.scalar_type());
  Tensor quant_X =
      torch::stable::new_empty(W, {batch, padded / 32 * 9}, ScalarType::Int);

  VLLM_DISPATCH_FLOATING_TYPES(
      X.scalar_type(), "ggml_mul_mat_a8_repacked", ([&] {
        vllm_gguf::quantize_q8_1_repack_cuda<scalar_t>(
            static_cast<const scalar_t*>(X.data_ptr()), quant_X.data_ptr(), col,
            batch, stream);
        const void* w_ptr = W.data_ptr();
        const void* qx_ptr = quant_X.data_ptr();
        auto* y_ptr = static_cast<scalar_t*>(Y.data_ptr());

        switch (type) {
          case vllm_gguf::GGUF_TYPE_Q4_0:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q4_0, QK4_0, QR4_0, QI4_0, true,
                VDR_Q4_0_Q8_1_MMQ, allocate_tiles_q4_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q4_0_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q8_0:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q8_0, QK8_0, QR8_0, QI8_0, false,
                VDR_Q8_0_Q8_1_MMQ, allocate_tiles_q8_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q8_0_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q4_K:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q4_K, QK_K, QR4_K, QI4_K, true,
                VDR_Q4_K_Q8_1_MMQ, allocate_tiles_q4_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q4_K_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q5_K:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q5_K, QK_K, QR5_K, QI5_K, true,
                VDR_Q5_K_Q8_1_MMQ, allocate_tiles_q5_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q5_K_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_IQ4_XS:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_IQ4_XS, QK8_0, QR8_0, QI8_0,
                false, VDR_Q8_0_Q8_1_MMQ,
                allocate_tiles_q8_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q8_0_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q6_K:
            vllm_gguf::launch_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q6_K, QK_K, QR6_K, QI6_K, false,
                VDR_Q6_K_Q8_1_MMQ, allocate_tiles_q6_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q6_K_q8_1_mul_mat>(w_ptr, qx_ptr, y_ptr, col, row,
                                           batch, padded, stream);
            break;
          default:
            STD_TORCH_CHECK(false, "Unsupported repacked MMQ quant type");
        }
      }));
  return Y;
#endif
}

Tensor ggml_moe_a8_repacked(Tensor X, Tensor W, Tensor sorted_token_ids,
                            Tensor expert_ids, Tensor num_tokens_post_padded,
                            int64_t type, int64_t row, int64_t top_k,
                            int64_t tokens) {
#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_moe_a8_repacked is CUDA-only");
  return X;
#else
  const int64_t col = X.sizes()[1];
  const int64_t padded = (col + 511) / 512 * 512;
  const int64_t num_experts = W.sizes()[0];
  const size_t exp_stride_bytes = static_cast<size_t>(W.stride(0));
  const int64_t tokens_post_padded = sorted_token_ids.sizes()[0];
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);

  Tensor Y =
      torch::stable::new_zeros(W, {tokens * top_k, row}, X.scalar_type());
  Tensor quant_X =
      torch::stable::new_empty(W, {tokens, padded / 32 * 9}, ScalarType::Int);

  VLLM_DISPATCH_FLOATING_TYPES(
      X.scalar_type(), "ggml_moe_a8_repacked", ([&] {
        vllm_gguf::quantize_q8_1_repack_cuda<scalar_t>(
            static_cast<const scalar_t*>(X.data_ptr()), quant_X.data_ptr(), col,
            tokens, stream);
        const void* w_ptr = W.data_ptr();
        const void* qx_ptr = quant_X.data_ptr();
        auto* y_ptr = static_cast<scalar_t*>(Y.data_ptr());
        const auto* sorted_ptr =
            static_cast<const int*>(sorted_token_ids.data_ptr());
        const auto* exp_ptr = static_cast<const int*>(expert_ids.data_ptr());
        const auto* num_pad_ptr =
            static_cast<const int*>(num_tokens_post_padded.data_ptr());

        switch (type) {
          case vllm_gguf::GGUF_TYPE_Q4_0:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q4_0, QK4_0, QR4_0, QI4_0, true,
                VDR_Q4_0_Q8_1_MMQ, allocate_tiles_q4_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q4_0_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q8_0:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q8_0, QK8_0, QR8_0, QI8_0, false,
                VDR_Q8_0_Q8_1_MMQ, allocate_tiles_q8_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q8_0_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q4_K:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q4_K, QK_K, QR4_K, QI4_K, true,
                VDR_Q4_K_Q8_1_MMQ, allocate_tiles_q4_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q4_K_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q5_K:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q5_K, QK_K, QR5_K, QI5_K, true,
                VDR_Q5_K_Q8_1_MMQ, allocate_tiles_q5_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q5_K_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_IQ4_XS:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_IQ4_XS, QK8_0, QR8_0, QI8_0,
                false, VDR_Q8_0_Q8_1_MMQ,
                allocate_tiles_q8_0<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q8_0_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          case vllm_gguf::GGUF_TYPE_Q6_K:
            vllm_gguf::launch_moe_mmq_repacked<
                scalar_t, vllm_gguf::GGUF_TYPE_Q6_K, QK_K, QR6_K, QI6_K, false,
                VDR_Q6_K_Q8_1_MMQ, allocate_tiles_q6_K<vllm_gguf::REPACK_MMQ_Y>,
                vec_dot_q6_K_q8_1_mul_mat>(
                w_ptr, qx_ptr, y_ptr, sorted_ptr, exp_ptr, num_pad_ptr,
                exp_stride_bytes, num_experts, col, row, tokens, padded, top_k,
                tokens_post_padded, stream);
            break;
          default:
            STD_TORCH_CHECK(false, "Unsupported repacked MoE MMQ quant type");
        }
      }));
  return Y;
#endif
}
