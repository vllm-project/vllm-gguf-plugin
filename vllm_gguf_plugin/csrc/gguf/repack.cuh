// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/macros/Macros.h>

#include "../cuda_compat.h"
#include "../dispatch_utils.h"

namespace vllm_gguf {

constexpr int GGUF_TYPE_Q4_0 = 2;
constexpr int GGUF_TYPE_Q8_0 = 8;
constexpr int GGUF_TYPE_Q4_K = 12;
constexpr int GGUF_TYPE_Q5_K = 13;
constexpr int GGUF_TYPE_Q6_K = 14;
constexpr int GGUF_TYPE_IQ4_XS = 23;

// Per-format tiled SoA brick layouts (0-byte expansion, L1 32B / L2 128B
// aligned):
// - Q8_0:   8 x 256  (2176 B = 17 x 128 B L2 cachelines)
// - Q4_0:   8 x 256  (1152 B =  9 x 128 B L2 cachelines)
// - Q4_K:   8 x 256  (1152 B =  9 x 128 B L2 cachelines)
// - Q5_K:   8 x 256  (1408 B = 11 x 128 B L2 cachelines)
// - IQ4_XS: 16 x 256 (2176 B = 17 x 128 B L2 cachelines)
// - Q6_K:   16 x 256 (3360 B = 105 x 32 B L1 sectors)

struct alignas(16) gguf_brick_q8_0 {
  uint4 qs[2][2][32];  // 2048 B: half_k=0..1 (128 cols), sub=0..1, lane=0..31
  uint4 d[8];          //  128 B: r=0..7 -> 8 x half scales (blocks 0..7)
};
static_assert(sizeof(gguf_brick_q8_0) == 8 * 8 * 34,
              "gguf_brick_q8_0 size mismatch");
static_assert(sizeof(gguf_brick_q8_0) % 128 == 0,
              "gguf_brick_q8_0 L2 alignment mismatch");

struct alignas(16) gguf_brick_q4_0 {
  uint4 qs[2][32];  // 1024 B: step=0..1 (128 cols), lane=0..31
  uint4 d[8];       //  128 B: r=0..7 -> 8 x half scales (blocks 0..7)
};
static_assert(sizeof(gguf_brick_q4_0) == 8 * 8 * 18,
              "gguf_brick_q4_0 size mismatch");
static_assert(sizeof(gguf_brick_q4_0) % 128 == 0,
              "gguf_brick_q4_0 L2 alignment mismatch");

struct alignas(16) gguf_brick_q4_K {
  uint4 qs[2][32];  // 1024 B: step=0..1, lane -> h=lane>>4, sl=lane&15
  uint4 scdm[8];    //  128 B: r=0..7 -> {scales_u32[0..2], dm_u32}
};
static_assert(sizeof(gguf_brick_q4_K) == 8 * 144,
              "gguf_brick_q4_K size mismatch");
static_assert(sizeof(gguf_brick_q4_K) % 128 == 0,
              "gguf_brick_q4_K L2 alignment mismatch");

struct alignas(16) gguf_brick_q5_K {
  uint4 ql[2][32];  // 1024 B: step=0..1, lane -> h=lane>>4, sl=lane&15
  uint4 qh[16];     //  256 B: idx=4*m+rem -> {r0.qh[rem,+4], r1.qh[rem,+4]}
  uint4 scdm[8];    //  128 B: r=0..7 -> {scales_u32[0..2], dm_u32}
};
static_assert(sizeof(gguf_brick_q5_K) == 8 * 176,
              "gguf_brick_q5_K size mismatch");
static_assert(sizeof(gguf_brick_q5_K) % 128 == 0,
              "gguf_brick_q5_K L2 alignment mismatch");

struct alignas(16) gguf_brick_iq4_xs {
  uint4 qs[4][32];  // 2048 B: step=0..3, lane -> grp=lane>>3, ib32=lane&7
  uint4 meta[8];  //  128 B: uint2 meta_row[16] -> {d|(scales_h<<16), scales_l}
};
static_assert(sizeof(gguf_brick_iq4_xs) == 16 * 136,
              "gguf_brick_iq4_xs size mismatch");
static_assert(sizeof(gguf_brick_iq4_xs) % 128 == 0,
              "gguf_brick_iq4_xs L2 alignment mismatch");

struct alignas(16) gguf_brick_q6_K {
  uint4 ql[4][32];  // 2048 B: step=0..3, lane -> h=lane>>4, sl=lane&15
  uint4 qh[2]
          [32];  // 1024 B: q_pass=0..1, lane -> h=lane>>4, sub=(sl>>3), p=sl&7
  uint4 sc[16];  //  256 B: r=0..15 -> int8 scales[16]
  uint4 d[2];    //   32 B: 16 x half d (d[0] for r=0..7, d[1] for r=8..15)
};
static_assert(sizeof(gguf_brick_q6_K) == 16 * 210,
              "gguf_brick_q6_K size mismatch");
static_assert(sizeof(gguf_brick_q6_K) % 32 == 0,
              "gguf_brick_q6_K L1 sector alignment mismatch");

template <int Type>
struct BrickTraits;

template <>
struct BrickTraits<GGUF_TYPE_Q8_0> {
  using Brick = gguf_brick_q8_0;
  static constexpr int R_BRICK = 8;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 32;
  static constexpr int BLOCK_BYTES = 34;
};

template <>
struct BrickTraits<GGUF_TYPE_Q4_0> {
  using Brick = gguf_brick_q4_0;
  static constexpr int R_BRICK = 8;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 32;
  static constexpr int BLOCK_BYTES = 18;
};

template <>
struct BrickTraits<GGUF_TYPE_Q4_K> {
  using Brick = gguf_brick_q4_K;
  static constexpr int R_BRICK = 8;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 256;
  static constexpr int BLOCK_BYTES = 144;
};

template <>
struct BrickTraits<GGUF_TYPE_Q5_K> {
  using Brick = gguf_brick_q5_K;
  static constexpr int R_BRICK = 8;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 256;
  static constexpr int BLOCK_BYTES = 176;
};

template <>
struct BrickTraits<GGUF_TYPE_IQ4_XS> {
  using Brick = gguf_brick_iq4_xs;
  static constexpr int R_BRICK = 16;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 256;
  static constexpr int BLOCK_BYTES = 136;
};

template <>
struct BrickTraits<GGUF_TYPE_Q6_K> {
  using Brick = gguf_brick_q6_K;
  static constexpr int R_BRICK = 16;
  static constexpr int K_BRICK = 256;
  static constexpr int QK = 256;
  static constexpr int BLOCK_BYTES = 210;
};

static inline cudaStream_t get_repack_cuda_stream(int32_t device_index) {
  void* raw_stream = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_cuda_stream(device_index, &raw_stream));
  return static_cast<cudaStream_t>(raw_stream);
}

static inline bool can_repack_shape(int64_t type, int64_t rows, int64_t cols) {
#ifdef USE_ROCM
  (void)type;
  (void)rows;
  (void)cols;
  return false;
#else
  if (rows <= 0 || cols <= 0 || (cols % 256 != 0)) {
    return false;
  }
  switch (type) {
    case GGUF_TYPE_Q8_0:
    case GGUF_TYPE_Q4_0:
    case GGUF_TYPE_Q4_K:
    case GGUF_TYPE_Q5_K:
      return (rows % 8 == 0);
    case GGUF_TYPE_IQ4_XS:
    case GGUF_TYPE_Q6_K:
      return (rows % 16 == 0);
    default:
      return false;
  }
#endif
}

#ifndef USE_ROCM
static __device__ __forceinline__ uint32_t read_u32_unaligned(const void* ptr) {
  const uint8_t* b = static_cast<const uint8_t*>(ptr);
  return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) |
         (static_cast<uint32_t>(b[3]) << 24);
}

static __device__ __forceinline__ uint16_t read_u16_aligned(const void* ptr) {
  return *static_cast<const uint16_t*>(ptr);
}

static __device__ __forceinline__ void decode_q45_scales(
    const uint4& sd, int bq8_off, uint32_t& sc0, uint32_t& sc1, uint32_t& m0,
    uint32_t& m1, float2& dmf) {
  const uint32_t s_arr[3] = {sd.x, sd.y, sd.z};
  const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(s_arr);
  uint16_t aux0, aux1;
  const int j = bq8_off >> 1;
  if (j < 2) {
    aux0 = sc16[j + 0] & 0x3f3fu;
    aux1 = sc16[j + 2] & 0x3f3fu;
  } else {
    aux0 = ((sc16[j + 2] >> 0) & 0x0f0fu) | ((sc16[j - 2] & 0xc0c0u) >> 2);
    aux1 = ((sc16[j + 2] >> 4) & 0x0f0fu) | ((sc16[j - 0] & 0xc0c0u) >> 2);
  }
  sc0 = aux0 & 0xFFu;
  sc1 = (aux0 >> 8) & 0xFFu;
  m0 = aux1 & 0xFFu;
  m1 = (aux1 >> 8) & 0xFFu;
  dmf = __half22float2(*reinterpret_cast<const half2*>(&sd.w));
}

static __device__ __forceinline__ int q6_sub32_bytes(uint32_t u) {
  return static_cast<int>((u & 0x1F1F1F1Fu) | (((~u) & 0x20202020u) * 7u));
}

static __device__ __forceinline__ void unpack_iq4nl_bytes(uint32_t q4,
                                                          int& v_lo,
                                                          int& v_hi) {
  // Exact 16-entry non-linear IQ4_NL lookup table via hardware PRMT:
  // {-127,-104,-83,-65,-49,-35,-22,-10, 1, 13, 25, 38, 53, 69, 89, 113}
  constexpr uint32_t LUT0 = 0xBFAD9881u;
  constexpr uint32_t LUT1 = 0xF6EADDCFu;
  constexpr uint32_t LUT2 = 0x26190D01u;
  constexpr uint32_t LUT3 = 0x71594535u;

  auto lookup4 = [&](uint32_t b4) -> int {
    const uint32_t s7 = b4 & 0x07070707u;
    const uint32_t s = __byte_perm(s7 | (s7 >> 4), 0u, 0x4420u);
    const uint32_t lo = __byte_perm(LUT0, LUT1, s);
    const uint32_t hi = __byte_perm(LUT2, LUT3, s);
    const uint32_t m = ((b4 >> 3) & 0x01010101u) * 0xFFu;
    return static_cast<int>((lo & ~m) | (hi & m));
  };

  v_lo = lookup4(q4 & 0x0F0F0F0Fu);
  v_hi = lookup4((q4 >> 4) & 0x0F0F0F0Fu);
}

template <typename scalar_t>
static __global__ void repack_quantize_q8_1_kernel(
    const scalar_t* __restrict__ x, int32_t* __restrict__ vy, int kx,
    int kx_padded) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const int iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;
  const int ib = i_padded / 32;
  const int iqs = i_padded % 32;

  const float xi = ix < kx ? static_cast<float>(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
  }

  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
  int8_t* qs_ptr = reinterpret_cast<int8_t*>(vy + ib * 9 + 1);
  qs_ptr[iqs] = q;
  if (iqs == 0) {
    half2* ds_ptr = reinterpret_cast<half2*>(vy + ib * 9);
    ds_ptr->x = __float2half(d);
    ds_ptr->y = __float2half(sum);
  }
}

template <typename scalar_t>
static inline void quantize_q8_1_repack_cuda(const scalar_t* x, void* vy,
                                             int kx, int ky,
                                             cudaStream_t stream) {
  const int kx_padded = (kx + 511) / 512 * 512;
  const int block_num_x = (kx_padded + 255) / 256;
  constexpr int MAX_GRID_Y = 65535;
  for (int off = 0; off < ky; off += MAX_GRID_Y) {
    const int cur_y = (ky - off < MAX_GRID_Y) ? (ky - off) : MAX_GRID_Y;
    const dim3 grid(block_num_x, cur_y, 1);
    const dim3 block(256, 1, 1);
    repack_quantize_q8_1_kernel<<<grid, block, 0, stream>>>(
        x + static_cast<size_t>(off) * kx,
        static_cast<int32_t*>(vy) +
            static_cast<size_t>(off) * (kx_padded / 32 * 9),
        kx, kx_padded);
  }
}
#endif  // USE_ROCM

}  // namespace vllm_gguf
