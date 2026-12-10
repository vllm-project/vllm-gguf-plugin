// SPDX-License-Identifier: Apache-2.0
#include "repack.cuh"
#include "ggml-common.h"

using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using torch::stable::accelerator::DeviceGuard;

namespace vllm_gguf {

#ifndef USE_ROCM

constexpr int GEMV_WARPS_K = 4;

template <int NCOLS>
static __device__ __forceinline__ void step_q8_0(
    const gguf_brick_q8_0* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][2]) {
  const int lane = threadIdx.x;
  const int m = lane >> 3;
  const int kb_bit = (lane >> 2) & 1;
  const int c = lane & 3;
  const uint32_t dp_lane = reinterpret_cast<const uint32_t*>(br->d)[lane];
  #pragma unroll
  for (int hk = 0; hk < 2; ++hk) {
  #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int blk_in_row = 4 * hk + 2 * sub + kb_bit;
      int u0[NCOLS], u1[NCOLS];
      float dy[NCOLS];
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        const int je = (j < ncols_eff) ? j : 0;
        const block_q8_1* bq8 = y_cols[je] + (8 * kb_brick + blk_in_row);
        const auto* q8 = reinterpret_cast<const int*>(bq8->qs);
        u0[j] = q8[2 * c + 0];
        u1[j] = q8[2 * c + 1];
        dy[j] = __low2float(bq8->ds);
      }
      const uint4 qv = br->qs[hk][sub][lane];
      const int pair_idx = 2 * hk + sub;
      const uint32_t dp0 =
          __shfl_sync(0xFFFFFFFFu, dp_lane, 4 * (2 * m + 0) + pair_idx);
      const uint32_t dp1 =
          __shfl_sync(0xFFFFFFFFu, dp_lane, 4 * (2 * m + 1) + pair_idx);
      const int shift = 16 * kb_bit;
      const float d0 =
          __half2float(__ushort_as_half(static_cast<uint16_t>(dp0 >> shift)));
      const float d1 =
          __half2float(__ushort_as_half(static_cast<uint16_t>(dp1 >> shift)));
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        int s0 = __dp4a(static_cast<int>(qv.x), u0[j], 0);
        s0 = __dp4a(static_cast<int>(qv.y), u1[j], s0);
        int s1 = __dp4a(static_cast<int>(qv.z), u0[j], 0);
        s1 = __dp4a(static_cast<int>(qv.w), u1[j], s1);
        acc[j][0] += (d0 * dy[j]) * static_cast<float>(s0);
        acc[j][1] += (d1 * dy[j]) * static_cast<float>(s1);
      }
    }
  }
}

template <int NCOLS>
static __device__ __forceinline__ void step_q4_0(
    const gguf_brick_q4_0* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][2]) {
  const int lane = threadIdx.x;
  const int m = lane >> 3;
  const int kb_in_half = (lane >> 1) & 3;
  const int c = lane & 1;
  const uint32_t dp_lane = reinterpret_cast<const uint32_t*>(br->d)[lane];
  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int blk_in_row = 4 * step + kb_in_half;
    int u00[NCOLS], u01[NCOLS], u10[NCOLS], u11[NCOLS];
    float2 ds8[NCOLS];
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      const int je = (j < ncols_eff) ? j : 0;
      const block_q8_1* bq8 = y_cols[je] + (8 * kb_brick + blk_in_row);
      const auto* q8 = reinterpret_cast<const int*>(bq8->qs);
      u00[j] = q8[2 * c + 0];
      u01[j] = q8[2 * c + 4];
      u10[j] = q8[2 * c + 1];
      u11[j] = q8[2 * c + 5];
      ds8[j] = __half22float2(bq8->ds);
    }
    const uint4 qv = br->qs[step][lane];
    const int pair_idx = 2 * step + (kb_in_half >> 1);
    const int shift = 16 * (kb_in_half & 1);
    const uint32_t dp0 =
        __shfl_sync(0xFFFFFFFFu, dp_lane, 4 * (2 * m + 0) + pair_idx);
    const uint32_t dp1 =
        __shfl_sync(0xFFFFFFFFu, dp_lane, 4 * (2 * m + 1) + pair_idx);
    const float d0 =
        __half2float(__ushort_as_half(static_cast<uint16_t>(dp0 >> shift)));
    const float d1 =
        __half2float(__ushort_as_half(static_cast<uint16_t>(dp1 >> shift)));
    const int r0_l0 = static_cast<int>(qv.x & 0x0F0F0F0Fu);
    const int r0_h0 = static_cast<int>((qv.x >> 4) & 0x0F0F0F0Fu);
    const int r0_l1 = static_cast<int>(qv.y & 0x0F0F0F0Fu);
    const int r0_h1 = static_cast<int>((qv.y >> 4) & 0x0F0F0F0Fu);
    const int r1_l0 = static_cast<int>(qv.z & 0x0F0F0F0Fu);
    const int r1_h0 = static_cast<int>((qv.z >> 4) & 0x0F0F0F0Fu);
    const int r1_l1 = static_cast<int>(qv.w & 0x0F0F0F0Fu);
    const int r1_h1 = static_cast<int>((qv.w >> 4) & 0x0F0F0F0Fu);
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      int s0 = __dp4a(r0_l0, u00[j], 0);
      s0 = __dp4a(r0_h0, u01[j], s0);
      s0 = __dp4a(r0_l1, u10[j], s0);
      s0 = __dp4a(r0_h1, u11[j], s0);
      int s1 = __dp4a(r1_l0, u00[j], 0);
      s1 = __dp4a(r1_h0, u01[j], s1);
      s1 = __dp4a(r1_l1, u10[j], s1);
      s1 = __dp4a(r1_h1, u11[j], s1);
      acc[j][0] += d0 * (static_cast<float>(s0) * ds8[j].x - 4.0f * ds8[j].y);
      acc[j][1] += d1 * (static_cast<float>(s1) * ds8[j].x - 4.0f * ds8[j].y);
    }
  }
}

template <int NCOLS>
static __device__ __forceinline__ void load_q8_1_pair_cols(
    const block_q8_1* const (&y_cols)[NCOLS], int kb_brick, int bq8_off,
    int rem, int ncols_eff, int (&u00)[NCOLS], int (&u01)[NCOLS],
    int (&u10)[NCOLS], int (&u11)[NCOLS], int (&dt0)[NCOLS], int (&dt1)[NCOLS],
    float (&d80)[NCOLS], float (&d81)[NCOLS]) {
  #pragma unroll
  for (int j = 0; j < NCOLS; ++j) {
    const int je = (j < ncols_eff) ? j : 0;
    const block_q8_1* bq8 = y_cols[je] + 8 * kb_brick + bq8_off;
    const int* q80 = reinterpret_cast<const int*>(bq8[0].qs) + rem;
    const int* q81 = reinterpret_cast<const int*>(bq8[1].qs) + rem;
    u00[j] = q80[0];
    u01[j] = q80[4];
    d80[j] = __low2float(bq8[0].ds);
    u10[j] = q81[0];
    u11[j] = q81[4];
    d81[j] = __low2float(bq8[1].ds);
    dt0[j] = __dp4a(0x01010101, u01[j], __dp4a(0x01010101, u00[j], 0));
    dt1[j] = __dp4a(0x01010101, u11[j], __dp4a(0x01010101, u10[j], 0));
  }
}

template <int NCOLS>
static __device__ __forceinline__ void step_q4_K(
    const gguf_brick_q4_K* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][4]) {
  const int lane = threadIdx.x;
  const int h = lane >> 4;
  const int sl = lane & 15;
  const int lane0 = 16 * h;
  const uint32_t hm = (h == 0) ? 0x0000FFFFu : 0xFFFF0000u;
  const int bq8_off = 2 * (sl >> 2);
  const int rem = sl & 3;

  int u00[NCOLS], u01[NCOLS], u10[NCOLS], u11[NCOLS], dt0[NCOLS], dt1[NCOLS];
  float d80[NCOLS], d81[NCOLS];
  load_q8_1_pair_cols<NCOLS>(y_cols, kb_brick, bq8_off, rem, ncols_eff, u00,
                             u01, u10, u11, dt0, dt1, d80, d81);

  const uint4 sd_lane =
      (sl < 4) ? br->scdm[4 * h + sl] : make_uint4(0, 0, 0, 0);

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const uint4 qv = br->qs[step][lane];
  #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int r_loc = 2 * step + s;
      const uint4 sd = make_uint4(__shfl_sync(hm, sd_lane.x, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.y, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.z, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.w, lane0 + r_loc));
      uint32_t sc0, sc1, m0, m1;
      float2 dmf;
      decode_q45_scales(sd, bq8_off, sc0, sc1, m0, m1, dmf);
      const uint32_t q0 = (s == 0) ? qv.x : qv.z;
      const uint32_t q1 = (s == 0) ? qv.y : qv.w;
      const int v00 = static_cast<int>(q0 & 0x0F0F0F0Fu);
      const int v10 = static_cast<int>(q1 & 0x0F0F0F0Fu);
      const int v01 = static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu);
      const int v11 = static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu);
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        const int dot0 = __dp4a(v10, u01[j], __dp4a(v00, u00[j], 0));
        const int dot1 = __dp4a(v11, u11[j], __dp4a(v01, u10[j], 0));
        const float sum_d =
            d80[j] * static_cast<float>(dot0 * static_cast<int>(sc0)) +
            d81[j] * static_cast<float>(dot1 * static_cast<int>(sc1));
        const float sum_m =
            d80[j] * static_cast<float>(dt0[j] * static_cast<int>(m0)) +
            d81[j] * static_cast<float>(dt1[j] * static_cast<int>(m1));
        acc[j][r_loc] += dmf.x * sum_d - dmf.y * sum_m;
      }
    }
  }
}

template <int NCOLS>
static __device__ __forceinline__ void step_q5_K(
    const gguf_brick_q5_K* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][4]) {
  const int lane = threadIdx.x;
  const int h = lane >> 4;
  const int sl = lane & 15;
  const int lane0 = 16 * h;
  const uint32_t hm = (h == 0) ? 0x0000FFFFu : 0xFFFF0000u;
  const int bq8_off = 2 * (sl >> 2);
  const int rem = sl & 3;

  int u00[NCOLS], u01[NCOLS], u10[NCOLS], u11[NCOLS], dt0[NCOLS], dt1[NCOLS];
  float d80[NCOLS], d81[NCOLS];
  load_q8_1_pair_cols<NCOLS>(y_cols, kb_brick, bq8_off, rem, ncols_eff, u00,
                             u01, u10, u11, dt0, dt1, d80, d81);

  const uint4 sd_lane =
      (sl < 4) ? br->scdm[4 * h + sl] : make_uint4(0, 0, 0, 0);
  const uint4 qh_lane = (sl < 8) ? br->qh[8 * h + sl] : make_uint4(0, 0, 0, 0);

  #pragma unroll
  for (int step = 0; step < 2; ++step) {
    const uint4 qlv = br->ql[step][lane];
    const int src_ln = lane0 + 4 * step + rem;
    const uint32_t h00 = __shfl_sync(hm, qh_lane.x, src_ln) >> bq8_off;
    const uint32_t h01 = __shfl_sync(hm, qh_lane.y, src_ln) >> bq8_off;
    const uint32_t h10 = __shfl_sync(hm, qh_lane.z, src_ln) >> bq8_off;
    const uint32_t h11 = __shfl_sync(hm, qh_lane.w, src_ln) >> bq8_off;

  #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int r_loc = 2 * step + s;
      const uint4 sd = make_uint4(__shfl_sync(hm, sd_lane.x, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.y, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.z, lane0 + r_loc),
                                  __shfl_sync(hm, sd_lane.w, lane0 + r_loc));
      uint32_t sc0, sc1, m0, m1;
      float2 dmf;
      decode_q45_scales(sd, bq8_off, sc0, sc1, m0, m1, dmf);
      const uint32_t q0 = (s == 0) ? qlv.x : qlv.z;
      const uint32_t q1 = (s == 0) ? qlv.y : qlv.w;
      const uint32_t vh0 = (s == 0) ? h00 : h10;
      const uint32_t vh1 = (s == 0) ? h01 : h11;

      const int v00 =
          static_cast<int>((q0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x10101010u));
      const int v10 =
          static_cast<int>((q1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x10101010u));
      const int v01 = static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) |
                                       ((vh0 << 3) & 0x10101010u));
      const int v11 = static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) |
                                       ((vh1 << 3) & 0x10101010u));
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        const int dot0 = __dp4a(v00, u00[j], __dp4a(v10, u01[j], 0));
        const int dot1 = __dp4a(v01, u10[j], __dp4a(v11, u11[j], 0));
        const float sum_d =
            d80[j] * static_cast<float>(dot0 * static_cast<int>(sc0)) +
            d81[j] * static_cast<float>(dot1 * static_cast<int>(sc1));
        const float sum_m =
            d80[j] * static_cast<float>(dt0[j] * static_cast<int>(m0)) +
            d81[j] * static_cast<float>(dt1[j] * static_cast<int>(m1));
        acc[j][r_loc] += dmf.x * sum_d - dmf.y * sum_m;
      }
    }
  }
}

template <int NCOLS>
static __device__ __forceinline__ void step_iq4_xs(
    const gguf_brick_iq4_xs* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][4]) {
  const int lane = threadIdx.x;
  const int grp = lane >> 3;
  const int ib32 = lane & 7;

  int q8_v[NCOLS][8];
  float dy[NCOLS];
  #pragma unroll
  for (int j = 0; j < NCOLS; ++j) {
    const int je = (j < ncols_eff) ? j : 0;
    const block_q8_1* bq8 = y_cols[je] + 8 * kb_brick + ib32;
    const auto* q8 = reinterpret_cast<const int*>(bq8->qs);
  #pragma unroll
    for (int w = 0; w < 8; ++w) {
      q8_v[j][w] = q8[w];
    }
    dy[j] = __low2float(bq8->ds);
  }

  const uint4 mv = (lane < 8) ? br->meta[lane] : make_uint4(0, 0, 0, 0);

  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    const uint4 q4 = br->qs[step][lane];
    const int r = 4 * grp + step;
    const uint4 m_pair = make_uint4(__shfl_sync(0xFFFFFFFFu, mv.x, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.y, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.z, r >> 1),
                                    __shfl_sync(0xFFFFFFFFu, mv.w, r >> 1));
    const uint32_t m_lo = (r & 1) ? m_pair.z : m_pair.x;
    const uint32_t m_hi = (r & 1) ? m_pair.w : m_pair.y;
    const float df =
        __half2float(__ushort_as_half(static_cast<uint16_t>(m_lo & 0xFFFFu)));
    const uint32_t sh = m_lo >> 16;
    const int ls = static_cast<int>(((m_hi >> (4 * ib32)) & 0xFu) |
                                    (((sh >> (2 * ib32)) & 0x3u) << 4));
    const float scale = df * static_cast<float>(ls - 32);

    const uint32_t q4_arr[4] = {q4.x, q4.y, q4.z, q4.w};
    int v_lo[4], v_hi[4];
  #pragma unroll
    for (int w = 0; w < 4; ++w) {
      unpack_iq4nl_bytes(q4_arr[w], v_lo[w], v_hi[w]);
    }
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      int sumi = 0;
  #pragma unroll
      for (int w = 0; w < 4; ++w) {
        sumi = __dp4a(v_lo[w], q8_v[j][w + 0], sumi);
        sumi = __dp4a(v_hi[w], q8_v[j][w + 4], sumi);
      }
      acc[j][step] += (scale * dy[j]) * static_cast<float>(sumi);
    }
  }
}

template <int NCOLS>
static __device__ __forceinline__ void step_q6_K(
    const gguf_brick_q6_K* br, const block_q8_1* const (&y_cols)[NCOLS],
    int kb_brick, int ncols_eff, float (&acc)[NCOLS][8]) {
  const int lane = threadIdx.x;
  const int h = lane >> 4;
  const int sl = lane & 15;
  const int lane0 = 16 * h;
  const uint32_t hm = (h == 0) ? 0x0000FFFFu : 0xFFFF0000u;
  const int bq8_off = 4 * (sl >> 3) + ((sl >> 2) & 1);
  const int vh_shift = 2 * ((sl >> 2) & 1);
  const int p = 4 * (sl >> 3) + (sl & 3);
  const int rem8 = 2 * (sl & 3);
  const int bshift = 8 * ((sl >> 1) & 3);

  int u00[NCOLS], u01[NCOLS], u10[NCOLS], u11[NCOLS];
  float d80[NCOLS], d81[NCOLS];
  #pragma unroll
  for (int j = 0; j < NCOLS; ++j) {
    const int je = (j < ncols_eff) ? j : 0;
    const block_q8_1* bq8 = y_cols[je] + 8 * kb_brick + bq8_off;
    const auto* q80 = reinterpret_cast<const int*>(bq8[0].qs);
    const auto* q82 = reinterpret_cast<const int*>(bq8[2].qs);
    u00[j] = q80[rem8 + 0];
    u01[j] = q80[rem8 + 1];
    d80[j] = __low2float(bq8[0].ds);
    u10[j] = q82[rem8 + 0];
    u11[j] = q82[rem8 + 1];
    d81[j] = __low2float(bq8[2].ds);
  }

  const uint4 sc_lane = (sl < 8) ? br->sc[8 * h + sl] : make_uint4(0, 0, 0, 0);
  const uint4 dv = br->d[h];
  const auto* d_halves = reinterpret_cast<const uint16_t*>(&dv);

  #pragma unroll
  for (int qp = 0; qp < 2; ++qp) {
    const uint4 qhc = br->qh[qp][lane];
  #pragma unroll
    for (int sub_s = 0; sub_s < 2; ++sub_s) {
      const int step = 2 * qp + sub_s;
      const uint4 qlv = br->ql[step][lane];
      const int src_ln = lane0 + 8 * sub_s + p;
      const uint32_t h00 = __shfl_sync(hm, qhc.x, src_ln) >> vh_shift;
      const uint32_t h01 = __shfl_sync(hm, qhc.y, src_ln) >> vh_shift;
      const uint32_t h10 = __shfl_sync(hm, qhc.z, src_ln) >> vh_shift;
      const uint32_t h11 = __shfl_sync(hm, qhc.w, src_ln) >> vh_shift;

  #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int r_loc = 2 * step + s;
        const uint4 sc_row =
            make_uint4(__shfl_sync(hm, sc_lane.x, lane0 + r_loc),
                       __shfl_sync(hm, sc_lane.y, lane0 + r_loc),
                       __shfl_sync(hm, sc_lane.z, lane0 + r_loc),
                       __shfl_sync(hm, sc_lane.w, lane0 + r_loc));
        const uint32_t w0 = (sl & 8) ? sc_row.z : sc_row.x;
        const uint32_t w1 = (sl & 8) ? sc_row.w : sc_row.y;
        const int sc0 = static_cast<int>(static_cast<int8_t>(w0 >> bshift));
        const int sc1 = static_cast<int>(static_cast<int8_t>(w1 >> bshift));
        const float df = __half2float(__ushort_as_half(d_halves[r_loc]));

        const uint32_t ql0 = (s == 0) ? qlv.x : qlv.z;
        const uint32_t ql1 = (s == 0) ? qlv.y : qlv.w;
        const uint32_t vh0 = (s == 0) ? h00 : h10;
        const uint32_t vh1 = (s == 0) ? h01 : h11;

        const int v00 =
            q6_sub32_bytes((ql0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u));
        const int v01 =
            q6_sub32_bytes((ql1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u));
        const int v10 =
            q6_sub32_bytes(((ql0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u));
        const int v11 =
            q6_sub32_bytes(((ql1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u));
  #pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
          const int dot0 = __dp4a(v00, u00[j], __dp4a(v01, u01[j], 0));
          const int dot1 = __dp4a(v10, u10[j], __dp4a(v11, u11[j], 0));
          acc[j][r_loc] += df * (d80[j] * static_cast<float>(dot0 * sc0) +
                                 d81[j] * static_cast<float>(dot1 * sc1));
        }
      }
    }
  }
}

template <int Type>
struct AccRows {
  static constexpr int VALUE =
      (Type == GGUF_TYPE_Q8_0 || Type == GGUF_TYPE_Q4_0)
          ? 2
          : ((Type == GGUF_TYPE_IQ4_XS) ? 4 : (BrickTraits<Type>::R_BRICK / 2));
};

template <int Type, int NCOLS>
static __device__ __forceinline__ void warp_reduce_acc(
    float (&acc)[NCOLS][AccRows<Type>::VALUE]) {
  if constexpr (Type == GGUF_TYPE_Q8_0 || Type == GGUF_TYPE_Q4_0 ||
                Type == GGUF_TYPE_IQ4_XS) {
    constexpr int N_ROWS = AccRows<Type>::VALUE;
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
  #pragma unroll
      for (int r = 0; r < N_ROWS; ++r) {
  #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          acc[j][r] += __shfl_xor_sync(0xFFFFFFFFu, acc[j][r], off, 8);
        }
      }
    }
  } else {
    constexpr int R_HALF = BrickTraits<Type>::R_BRICK / 2;
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
  #pragma unroll
      for (int r = 0; r < R_HALF; ++r) {
  #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          acc[j][r] += __shfl_xor_sync(0xFFFFFFFFu, acc[j][r], off, 16);
        }
      }
    }
  }
}

template <int Type, int NCOLS, typename scalar_t>
static __device__ __forceinline__ void reduce_and_write_brick(
    float (&smem)[GEMV_WARPS_K][BrickTraits<Type>::R_BRICK][NCOLS],
    const int (&out_rows)[NCOLS], int ncols_eff, int row_base, int nrows,
    scalar_t* dst, float (&acc)[NCOLS][AccRows<Type>::VALUE]) {
  constexpr int R_BRICK = BrickTraits<Type>::R_BRICK;
  const int lane = threadIdx.x;
  const int warp_id = threadIdx.y;
  warp_reduce_acc<Type, NCOLS>(acc);

  if constexpr (Type == GGUF_TYPE_Q8_0 || Type == GGUF_TYPE_Q4_0 ||
                Type == GGUF_TYPE_IQ4_XS) {
    constexpr int N_ROWS = AccRows<Type>::VALUE;
    if ((lane & 7) == 0) {
      const int base_r = N_ROWS * (lane >> 3);
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
  #pragma unroll
        for (int r = 0; r < N_ROWS; ++r) {
          smem[warp_id][base_r + r][j] = acc[j][r];
        }
      }
    }
  } else {
    constexpr int R_HALF = R_BRICK / 2;
    if ((lane & 15) == 0) {
      const int base_r = R_HALF * (lane >> 4);
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
  #pragma unroll
        for (int r = 0; r < R_HALF; ++r) {
          smem[warp_id][base_r + r][j] = acc[j][r];
        }
      }
    }
  }

  __syncthreads();
  if (warp_id == 0 && lane < R_BRICK) {
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      if (j < ncols_eff) {
        float sum = smem[0][lane][j] + smem[1][lane][j] + smem[2][lane][j] +
                    smem[3][lane][j];
        dst[static_cast<size_t>(out_rows[j]) * nrows + row_base + lane] =
            static_cast<scalar_t>(sum);
      }
    }
  }
}

template <int Type, int NCOLS, typename scalar_t>
static __device__ __forceinline__ void write_brick_single_warp(
    const int (&out_rows)[NCOLS], int ncols_eff, int row_base, int nrows,
    scalar_t* dst, float (&acc)[NCOLS][AccRows<Type>::VALUE]) {
  constexpr int R_BRICK = BrickTraits<Type>::R_BRICK;
  const int lane = threadIdx.x;
  warp_reduce_acc<Type, NCOLS>(acc);

  if constexpr (Type == GGUF_TYPE_Q8_0 || Type == GGUF_TYPE_Q4_0 ||
                Type == GGUF_TYPE_IQ4_XS) {
    constexpr int N_ROWS = AccRows<Type>::VALUE;
    if ((lane & 7) == 0) {
      const int base_r = N_ROWS * (lane >> 3);
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        if (j < ncols_eff) {
          const size_t idx =
              static_cast<size_t>(out_rows[j]) * nrows + row_base;
  #pragma unroll
          for (int r = 0; r < N_ROWS; ++r) {
            dst[idx + base_r + r] = static_cast<scalar_t>(acc[j][r]);
          }
        }
      }
    }
  } else {
    constexpr int R_HALF = R_BRICK / 2;
    if ((lane & 15) == 0) {
      const int base_r = R_HALF * (lane >> 4);
  #pragma unroll
      for (int j = 0; j < NCOLS; ++j) {
        if (j < ncols_eff) {
          const size_t idx =
              static_cast<size_t>(out_rows[j]) * nrows + row_base;
  #pragma unroll
          for (int r = 0; r < R_HALF; ++r) {
            dst[idx + base_r + r] = static_cast<scalar_t>(acc[j][r]);
          }
        }
      }
    }
  }
}

template <int Type, int NCOLS>
static __device__ __forceinline__ void step_brick_dispatch(
    const typename BrickTraits<Type>::Brick* br,
    const block_q8_1* (&y_cols)[NCOLS], int kb, int ncols_eff,
    float (&acc)[NCOLS][AccRows<Type>::VALUE]) {
  if constexpr (Type == GGUF_TYPE_Q8_0) {
    step_q8_0<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  } else if constexpr (Type == GGUF_TYPE_Q4_0) {
    step_q4_0<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  } else if constexpr (Type == GGUF_TYPE_Q4_K) {
    step_q4_K<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  } else if constexpr (Type == GGUF_TYPE_Q5_K) {
    step_q5_K<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  } else if constexpr (Type == GGUF_TYPE_IQ4_XS) {
    step_iq4_xs<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  } else if constexpr (Type == GGUF_TYPE_Q6_K) {
    step_q6_K<NCOLS>(br, y_cols, kb, ncols_eff, acc);
  }
}

template <typename scalar_t, int Type, int NCOLS>
static __global__ void gemv_repacked_kernel(const void* __restrict__ vx,
                                            const void* __restrict__ vy,
                                            scalar_t* __restrict__ dst,
                                            int num_k_bricks, int nrows,
                                            int nvecs, int y_stride_blocks) {
  using Traits = BrickTraits<Type>;
  using Brick = typename Traits::Brick;
  constexpr int R_BRICK = Traits::R_BRICK;
  constexpr int ACC_ROWS = AccRows<Type>::VALUE;

  const int rb = blockIdx.x;
  const int col0 = blockIdx.y * NCOLS;
  const int ncols_eff = min(NCOLS, nvecs - col0);
  if (ncols_eff <= 0) {
    return;
  }

  const auto* y_base = static_cast<const block_q8_1*>(vy);
  const block_q8_1* y_cols[NCOLS];
  int out_rows[NCOLS];
  #pragma unroll
  for (int j = 0; j < NCOLS; ++j) {
    const int col = min(col0 + j, nvecs - 1);
    y_cols[j] = y_base + static_cast<size_t>(col) * y_stride_blocks;
    out_rows[j] = col;
  }

  float acc[NCOLS][ACC_ROWS] = {{0.0f}};
  const Brick* br_row =
      static_cast<const Brick*>(vx) + static_cast<size_t>(rb) * num_k_bricks;

  for (int kb = threadIdx.y; kb < num_k_bricks; kb += GEMV_WARPS_K) {
    step_brick_dispatch<Type, NCOLS>(br_row + kb, y_cols, kb, ncols_eff, acc);
  }

  __shared__ float smem[GEMV_WARPS_K][R_BRICK][NCOLS];
  reduce_and_write_brick<Type, NCOLS>(smem, out_rows, ncols_eff, rb * R_BRICK,
                                      nrows, dst, acc);
}

struct MoePairGroup {
  int expert;
  int count;
  int pairs[8];
};

static __global__ void group_moe_pairs_kernel(
    const int* __restrict__ topk_ids, int num_pairs, int num_experts,
    int max_group, MoePairGroup* __restrict__ groups,
    int* __restrict__ out_num_groups) {
  __shared__ int open_grp[1025];
  const int cap_e = min(num_experts, 1024);
  for (int e = threadIdx.x; e < cap_e; e += 32) {
    open_grp[e] = -1;
  }
  if (threadIdx.x == 0) {
    open_grp[1024] = -1;
  }
  __syncwarp();
  if (threadIdx.x != 0) {
    return;
  }
  int ng = 0;
  for (int p = 0; p < num_pairs; ++p) {
    const int raw_exp = topk_ids[p];
    const int exp = (raw_exp < 0 || raw_exp >= num_experts) ? -1 : raw_exp;
    const int slot = (exp < 0) ? 1024 : exp;
    int found = (slot <= 1024) ? open_grp[slot] : -1;
    if (found < 0 && slot > 1024) {
      for (int g = ng - 1; g >= 0; --g) {
        if (groups[g].expert == exp && groups[g].count < max_group) {
          found = g;
          break;
        }
      }
    }
    if (found >= 0) {
      const int c = groups[found].count;
      groups[found].pairs[c] = p;
      groups[found].count = c + 1;
      if (c + 1 >= max_group && slot <= 1024) {
        open_grp[slot] = -1;
      }
    } else {
      const int g = ng++;
      groups[g].expert = exp;
      groups[g].count = 1;
      groups[g].pairs[0] = p;
      if (slot <= 1024 && max_group > 1) {
        open_grp[slot] = g;
      }
    }
  }
  *out_num_groups = ng;
}

template <typename scalar_t, int Type, int NCOLS>
static __global__ void moe_gemv_repacked_wk1_kernel(
    const void* __restrict__ vx, const void* __restrict__ vy,
    scalar_t* __restrict__ dst, const int* __restrict__ topk_ids,
    const MoePairGroup* __restrict__ groups,
    const int* __restrict__ d_num_groups, int top_k, int num_r_bricks,
    int num_k_bricks, int nrows, int num_experts, size_t exp_stride_bytes,
    int token_stride_ints) {
  using Traits = BrickTraits<Type>;
  using Brick = typename Traits::Brick;
  constexpr int R_BRICK = Traits::R_BRICK;
  constexpr int ACC_ROWS = AccRows<Type>::VALUE;

  const int rb = blockIdx.x * 4 + threadIdx.y;
  if (rb >= num_r_bricks) {
    return;
  }
  const int gz = blockIdx.z;
  int expert = -1;
  int ncols_eff = 1;
  int out_rows[NCOLS];
  const block_q8_1* y_cols[NCOLS];

  if (groups == nullptr) {
    expert = topk_ids[gz];
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      out_rows[j] = gz;
    }
  } else {
    if (gz >= *d_num_groups) {
      return;
    }
    const MoePairGroup grp = groups[gz];
    expert = grp.expert;
    ncols_eff = grp.count;
  #pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
      out_rows[j] = grp.pairs[(j < ncols_eff) ? j : 0];
    }
  }

  if (expert < 0 || expert >= num_experts) {
    if (threadIdx.x < R_BRICK) {
      for (int j = 0; j < ncols_eff; ++j) {
        dst[static_cast<size_t>(out_rows[j]) * nrows + rb * R_BRICK +
            threadIdx.x] = static_cast<scalar_t>(0.0f);
      }
    }
    return;
  }

  #pragma unroll
  for (int j = 0; j < NCOLS; ++j) {
    y_cols[j] = reinterpret_cast<const block_q8_1*>(
        static_cast<const int*>(vy) +
        static_cast<size_t>(out_rows[j] / top_k) * token_stride_ints);
  }

  float acc[NCOLS][ACC_ROWS] = {{0.0f}};
  const auto* exp_base = static_cast<const char*>(vx) +
                         static_cast<size_t>(expert) * exp_stride_bytes;
  const Brick* br_row = reinterpret_cast<const Brick*>(exp_base) +
                        static_cast<size_t>(rb) * num_k_bricks;

  for (int kb = 0; kb < num_k_bricks; ++kb) {
    step_brick_dispatch<Type, NCOLS>(br_row + kb, y_cols, kb, ncols_eff, acc);
  }

  write_brick_single_warp<Type, NCOLS>(out_rows, ncols_eff, rb * R_BRICK, nrows,
                                       dst, acc);
}

template <typename scalar_t, int Type>
static __global__ void moe_gemv_repacked_wk4_kernel(
    const void* __restrict__ vx, const void* __restrict__ vy,
    scalar_t* __restrict__ dst, const int* __restrict__ topk_ids, int top_k,
    int num_k_bricks, int nrows, int num_experts, size_t exp_stride_bytes,
    int token_stride_ints) {
  using Traits = BrickTraits<Type>;
  using Brick = typename Traits::Brick;
  constexpr int R_BRICK = Traits::R_BRICK;
  constexpr int ACC_ROWS = AccRows<Type>::VALUE;

  const int rb = blockIdx.x;
  const int gz = blockIdx.z;
  const int expert = topk_ids[gz];
  if (expert < 0 || expert >= num_experts) {
    if (threadIdx.y == 0 && threadIdx.x < R_BRICK) {
      dst[static_cast<size_t>(gz) * nrows + rb * R_BRICK + threadIdx.x] =
          static_cast<scalar_t>(0.0f);
    }
    return;
  }
  const int out_rows[1] = {gz};
  const block_q8_1* y_cols[1] = {reinterpret_cast<const block_q8_1*>(
      static_cast<const int*>(vy) +
      static_cast<size_t>(gz / top_k) * token_stride_ints)};

  float acc[1][ACC_ROWS] = {{0.0f}};
  const auto* exp_base = static_cast<const char*>(vx) +
                         static_cast<size_t>(expert) * exp_stride_bytes;
  const Brick* br_row = reinterpret_cast<const Brick*>(exp_base) +
                        static_cast<size_t>(rb) * num_k_bricks;

  for (int kb = threadIdx.y; kb < num_k_bricks; kb += GEMV_WARPS_K) {
    step_brick_dispatch<Type, 1>(br_row + kb, y_cols, kb, 1, acc);
  }

  __shared__ float smem[GEMV_WARPS_K][R_BRICK][1];
  reduce_and_write_brick<Type, 1>(smem, out_rows, 1, rb * R_BRICK, nrows, dst,
                                  acc);
}

template <typename scalar_t, int Type>
static void launch_gemv_repacked(const void* vx, const void* vy, scalar_t* dst,
                                 int cols, int rows, int vecs,
                                 cudaStream_t stream) {
  using Traits = BrickTraits<Type>;
  const int num_r_bricks = rows / Traits::R_BRICK;
  const int num_k_bricks = cols / Traits::K_BRICK;
  const int y_stride_blocks = ((cols + 511) / 512 * 512) / 32;
  const dim3 block(32, GEMV_WARPS_K, 1);
  auto run = [&](auto nc_tag, int gy) {
    gemv_repacked_kernel<scalar_t, Type, decltype(nc_tag)::value>
        <<<dim3(num_r_bricks, gy, 1), block, 0, stream>>>(
            vx, vy, dst, num_k_bricks, rows, vecs, y_stride_blocks);
  };
  if (vecs == 1) {
    run(std::integral_constant<int, 1>{}, 1);
  } else if (vecs == 2) {
    run(std::integral_constant<int, 2>{}, 1);
  } else if (vecs <= 4) {
    run(std::integral_constant<int, 4>{}, 1);
  } else {
    run(std::integral_constant<int, 8>{}, (vecs + 7) / 8);
  }
}

template <typename scalar_t, int Type>
static void launch_moe_gemv_repacked(
    const void* vx, const void* vy, scalar_t* dst, const int* topk_ids,
    const MoePairGroup* groups, const int* d_num_groups, int max_group,
    int top_k, int num_pairs, int cols, int rows, int num_experts,
    size_t exp_stride_bytes, int token_stride_ints, cudaStream_t stream) {
  using Traits = BrickTraits<Type>;
  const int num_r_bricks = rows / Traits::R_BRICK;
  const int num_k_bricks = cols / Traits::K_BRICK;
  const dim3 block(32, GEMV_WARPS_K, 1);
  const dim3 grid_wk1((num_r_bricks + 3) / 4, 1, num_pairs);
  auto run_wk1 = [&](auto nc_tag, const MoePairGroup* g, const int* ng) {
    moe_gemv_repacked_wk1_kernel<scalar_t, Type, decltype(nc_tag)::value>
        <<<grid_wk1, block, 0, stream>>>(
            vx, vy, dst, topk_ids, g, ng, top_k, num_r_bricks, num_k_bricks,
            rows, num_experts, exp_stride_bytes, token_stride_ints);
  };
  if (groups == nullptr) {
    if (num_r_bricks * num_pairs >= 512 || num_k_bricks < 4) {
      run_wk1(std::integral_constant<int, 1>{}, nullptr, nullptr);
    } else {
      const dim3 grid(num_r_bricks, 1, num_pairs);
      moe_gemv_repacked_wk4_kernel<scalar_t, Type><<<grid, block, 0, stream>>>(
          vx, vy, dst, topk_ids, top_k, num_k_bricks, rows, num_experts,
          exp_stride_bytes, token_stride_ints);
    }
  } else if (max_group <= 2) {
    run_wk1(std::integral_constant<int, 2>{}, groups, d_num_groups);
  } else if (max_group <= 4) {
    run_wk1(std::integral_constant<int, 4>{}, groups, d_num_groups);
  } else {
    run_wk1(std::integral_constant<int, 8>{}, groups, d_num_groups);
  }
}

  #define GGUF_DISPATCH_REPACK_TYPES(TYPE_VAL, CALL_MACRO)              \
    switch (TYPE_VAL) {                                                 \
      case GGUF_TYPE_Q8_0:                                              \
        CALL_MACRO(GGUF_TYPE_Q8_0);                                     \
        break;                                                          \
      case GGUF_TYPE_Q4_0:                                              \
        CALL_MACRO(GGUF_TYPE_Q4_0);                                     \
        break;                                                          \
      case GGUF_TYPE_Q4_K:                                              \
        CALL_MACRO(GGUF_TYPE_Q4_K);                                     \
        break;                                                          \
      case GGUF_TYPE_Q5_K:                                              \
        CALL_MACRO(GGUF_TYPE_Q5_K);                                     \
        break;                                                          \
      case GGUF_TYPE_IQ4_XS:                                            \
        CALL_MACRO(GGUF_TYPE_IQ4_XS);                                   \
        break;                                                          \
      case GGUF_TYPE_Q6_K:                                              \
        CALL_MACRO(GGUF_TYPE_Q6_K);                                     \
        break;                                                          \
      default:                                                          \
        STD_TORCH_CHECK(false, "Unsupported repacked GEMV quant type"); \
    }

template <typename scalar_t>
static void dispatch_gemv_repacked(int64_t type, const void* w_ptr,
                                   const scalar_t* x_ptr, void* qx_ptr,
                                   scalar_t* y_ptr, int64_t col, int64_t row,
                                   int64_t vecs, cudaStream_t stream) {
  quantize_q8_1_repack_cuda<scalar_t>(x_ptr, qx_ptr, col, vecs, stream);
  #define CALL_DENSE_GEMV(QT)                                                \
    launch_gemv_repacked<scalar_t, QT>(w_ptr, qx_ptr, y_ptr, col, row, vecs, \
                                       stream)
  GGUF_DISPATCH_REPACK_TYPES(type, CALL_DENSE_GEMV);
  #undef CALL_DENSE_GEMV
}

template <typename scalar_t>
static void dispatch_moe_gemv_repacked(
    int64_t type, const void* w_ptr, const scalar_t* x_ptr, void* qx_ptr,
    scalar_t* y_ptr, const int* ids_ptr, const MoePairGroup* groups_ptr,
    const int* num_groups_ptr, int max_group, int64_t top_k, int64_t tokens,
    int64_t num_pairs, int64_t col, int64_t row, int64_t num_experts,
    size_t exp_stride_bytes, int tok_stride, cudaStream_t stream) {
  quantize_q8_1_repack_cuda<scalar_t>(x_ptr, qx_ptr, col, tokens, stream);
  #define CALL_MOE_GEMV(QT)                                                    \
    launch_moe_gemv_repacked<scalar_t, QT>(                                    \
        w_ptr, qx_ptr, y_ptr, ids_ptr, groups_ptr, num_groups_ptr, max_group,  \
        top_k, num_pairs, col, row, num_experts, exp_stride_bytes, tok_stride, \
        stream)
  GGUF_DISPATCH_REPACK_TYPES(type, CALL_MOE_GEMV);
  #undef CALL_MOE_GEMV
}

  #undef GGUF_DISPATCH_REPACK_TYPES

#endif  // USE_ROCM

}  // namespace vllm_gguf

Tensor ggml_mul_mat_vec_a8_repacked(Tensor W, Tensor X, int64_t type,
                                    int64_t row) {
#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_mul_mat_vec_a8_repacked is CUDA-only");
  return X;
#else
  const int64_t col = X.sizes()[1];
  const int64_t vecs = X.sizes()[0];
  const int64_t padded = (col + 511) / 512 * 512;
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);

  Tensor Y = torch::stable::new_empty(W, {vecs, row}, X.scalar_type());
  Tensor quant_X =
      torch::stable::new_empty(W, {vecs, padded / 32 * 9}, ScalarType::Int);

  VLLM_DISPATCH_FLOATING_TYPES(
      X.scalar_type(), "ggml_mul_mat_vec_a8_repacked", ([&] {
        vllm_gguf::dispatch_gemv_repacked<scalar_t>(
            type, W.data_ptr(), static_cast<const scalar_t*>(X.data_ptr()),
            quant_X.data_ptr(), static_cast<scalar_t*>(Y.data_ptr()), col, row,
            vecs, stream);
      }));
  return Y;
#endif
}

Tensor ggml_moe_a8_vec_repacked(Tensor X, Tensor W, Tensor topk_ids,
                                int64_t top_k, int64_t type, int64_t row,
                                int64_t tokens) {
#ifdef USE_ROCM
  STD_TORCH_CHECK(false, "ggml_moe_a8_vec_repacked is CUDA-only");
  return X;
#else
  const int64_t col = X.sizes()[1];
  const int64_t padded = (col + 511) / 512 * 512;
  const int64_t num_pairs = tokens * top_k;
  const int64_t num_experts = W.sizes()[0];
  const size_t exp_stride_bytes = static_cast<size_t>(W.stride(0));
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = vllm_gguf::get_repack_cuda_stream(device_idx);

  Tensor Y = torch::stable::new_empty(W, {num_pairs, row}, X.scalar_type());
  if (num_pairs == 0) {
    return Y;
  }
  Tensor quant_X =
      torch::stable::new_empty(W, {tokens, padded / 32 * 9}, ScalarType::Int);

  const int64_t real_tokens =
      (topk_ids.dim() >= 2) ? topk_ids.sizes()[0] : tokens;
  int max_group = 1;
  if (real_tokens >= 2 && num_pairs * 2 >= num_experts && num_pairs <= 1024) {
    max_group = (real_tokens == 2) ? 2 : ((real_tokens <= 4) ? 4 : 8);
  }

  Tensor group_buf;
  const vllm_gguf::MoePairGroup* groups_ptr = nullptr;
  const int* num_groups_ptr = nullptr;
  if (max_group > 1) {
    const int64_t bytes =
        num_pairs * static_cast<int64_t>(sizeof(vllm_gguf::MoePairGroup)) + 16;
    group_buf = torch::stable::new_empty(W, {bytes}, ScalarType::Byte);
    auto* g_out =
        reinterpret_cast<vllm_gguf::MoePairGroup*>(group_buf.data_ptr());
    auto* ng_out =
        reinterpret_cast<int*>(static_cast<char*>(group_buf.data_ptr()) +
                               num_pairs * sizeof(vllm_gguf::MoePairGroup));
    vllm_gguf::group_moe_pairs_kernel<<<1, 32, 0, stream>>>(
        static_cast<const int*>(topk_ids.data_ptr()), num_pairs, num_experts,
        max_group, g_out, ng_out);
    groups_ptr = g_out;
    num_groups_ptr = ng_out;
  }

  VLLM_DISPATCH_FLOATING_TYPES(
      X.scalar_type(), "ggml_moe_a8_vec_repacked", ([&] {
        vllm_gguf::dispatch_moe_gemv_repacked<scalar_t>(
            type, W.data_ptr(), static_cast<const scalar_t*>(X.data_ptr()),
            quant_X.data_ptr(), static_cast<scalar_t*>(Y.data_ptr()),
            static_cast<const int*>(topk_ids.data_ptr()), groups_ptr,
            num_groups_ptr, max_group, top_k, tokens, num_pairs, col, row,
            num_experts, exp_stride_bytes, quant_X.stride(0), stream);
      }));
  return Y;
#endif
}
