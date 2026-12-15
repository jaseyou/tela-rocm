#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/find_mod.cuh"

#include <cute/arch/mma_sm120.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::linear::nvfp4::detail {
namespace {

constexpr int k_bm = 128;
constexpr int k_bn = 256;
constexpr int k_a8_bm = 256;
constexpr int k_a8_bn = 128;
constexpr int k_bk = 128;
constexpr int k_bk_bytes = k_bk / 2;
constexpr int k_stages = 3;
constexpr int k_threads = 256;
constexpr int k_max_branches = 4;

struct SmemMain {
  alignas(128) std::uint8_t A[k_stages][k_bm * k_bk_bytes];
  alignas(128) std::uint8_t B[k_stages][k_bn * k_bk_bytes];
  alignas(128) std::uint32_t sA[k_stages][2][k_bm];
  alignas(128) std::uint32_t sB[k_stages][2][k_bn];
};

struct SmemA8Main {
  alignas(128) std::uint8_t A[k_stages][k_a8_bm * 64];
  alignas(128) std::uint8_t B_e4m3[k_stages][k_a8_bn * 64];
  alignas(128) std::uint16_t sA[k_stages][k_a8_bm];
  alignas(128) std::uint16_t sB[k_stages][k_a8_bn];
};

struct SmemEpilogue {
  alignas(128) __nv_bfloat16 buf[k_bm * 136];
};

union SmemUnion {
  SmemMain main;
  SmemEpilogue epi;
};

union SmemA8Union {
  SmemA8Main main;
  SmemEpilogue epi;
};

constexpr std::size_t k_smem_bytes = sizeof(SmemUnion);
constexpr std::size_t k_smem_a8_bytes = sizeof(SmemA8Union);
static_assert(k_smem_bytes == 82944 && k_smem_bytes >= 24576 && k_smem_bytes <= 101376);
static_assert(k_smem_a8_bytes == 76032 && k_smem_a8_bytes <= 101376);

struct GemmArgs {
  const std::uint8_t* q_x;
  const std::uint32_t* s_x_u32;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank;
  bool small_l2;
  bool m_major;
};

struct GemmA8Args {
  const std::uint8_t* q_x;
  const std::uint16_t* s_x_u16;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  SwiGLUBranch branches[k_max_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank;
  bool small_l2;
};

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint32_t sfa,
                                                   std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // SM120/SM121 block-scaled E2M1xE2M1 UE4M3 4X MMA (m16n8k64, tidA=0, tidB=0).
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

template <std::uint16_t kBidA, std::uint16_t kBidB>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(float& d0, float& d1, float& d2, float& d3, std::uint32_t a0,
                                                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                                   std::uint32_t b0, std::uint32_t b1, std::uint32_t sfa,
                                                   std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr std::uint16_t kTid = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(d0), "f"(d1), "f"(d2), "f"(d3),
        "r"(sfa), "h"(kBidA), "h"(kTid), "r"(sfb), "h"(kBidB), "h"(kTid));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ uint2 build_e4m3_lut(float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint16_t e01, e23, e45, e67;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(s * 0.5f), "f"(0.0f));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(s * 1.5f), "f"(s));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e45) : "f"(s * 3.0f), "f"(s * 2.0f));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e67) : "f"(s * 6.0f), "f"(s * 4.0f));
  return make_uint2(std::uint32_t(e01) | (std::uint32_t(e23) << 16),
                    std::uint32_t(e45) | (std::uint32_t(e67) << 16));
#else
  (void)s;
  __trap();
  return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ std::uint32_t prmt_e2m1x8_to_e4m3x8(std::uint32_t w, uint2 lut, std::uint32_t& out_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint32_t shl = w << 4;
  std::uint32_t mag_lo, sgn_lo, out_lo, mag_hi, sgn_hi;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag_lo) : "r"(lut.x), "r"(lut.y), "r"(w & 0x7777u));
  asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(sgn_lo) : "r"(w), "r"(shl));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xF8;" : "=r"(out_lo) : "r"(mag_lo), "r"(sgn_lo));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag_hi) : "r"(lut.x), "r"(lut.y), "r"((w >> 16) & 0x7777u));
  asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(sgn_hi) : "r"(w), "r"(shl));
  asm("lop3.b32 %0, %1, %2, 0x80808080, 0xF8;" : "=r"(out_hi) : "r"(mag_hi), "r"(sgn_hi));
  return out_lo;
#else
  (void)w; (void)lut;
  out_hi = 0u;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ float2 rescale_sf_pair(std::uint16_t sf_pair, std::uint16_t* sb_dst, int row, int b_h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t sf_h2_u32;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_h2_u32) : "h"(sf_pair));
  __half2 sf_h2;
  std::memcpy(&sf_h2, &sf_h2_u32, sizeof(sf_h2));
  const float2 f01 = __half22float2(sf_h2);
  const float fmax = fmaxf(f01.x, f01.y);
  const bool nz = (fmax > 0.0f);
  const std::uint32_t t_bits = __float_as_uint(fmax * (k_e2m1_max / k_ue4m3_max));
  const std::uint32_t e_sh = nz ? ((t_bits + 0x7FFFFFu) >> 23) : 127u;
  const float inv_sh = nz ? __uint_as_float((254u - e_sh) << 23) : 0.0f;
  const std::uint32_t e_hi = __shfl_down_sync(0xffffffffu, e_sh, 1);
  if (b_h == 0) sb_dst[row] = static_cast<std::uint16_t>(e_sh | (e_hi << 8));
  return make_float2(f01.x * inv_sh, f01.y * inv_sh);
#else
  (void)sf_pair; (void)sb_dst; (void)row; (void)b_h;
  __trap();
  return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ void store_lut_16(std::uint32_t w0, std::uint32_t w1, uint2 lut, std::uint8_t* dst) {
  uint4 u;
  u.x = prmt_e2m1x8_to_e4m3x8(w0, lut, u.y);
  u.z = prmt_e2m1x8_to_e4m3x8(w1, lut, u.w);
  *reinterpret_cast<uint4*>(dst) = u;
}

template <bool k_dual>
__device__ __forceinline__ int map_n_row_a8(int bn, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r) : (n_half + bn + (r - 64));
  else return bn + r;
}

template <bool k_dual>
__device__ __forceinline__ bool valid_n_row_a8(int bn, int N, int n_half, int r) {
  if constexpr (k_dual) return (r < 64) ? (bn + r < n_half) : (bn + (r - 64) < n_half);
  else return (bn + r) < N;
}

template <bool k_dual>
__device__ __forceinline__ int warp_n_base_a8(int wn, int ni) {
  if constexpr (k_dual) return (ni < 4) ? (wn * 32 + ni * 8) : (64 + wn * 32 + (ni - 4) * 8);
  else return wn * 64 + ni * 8;
}

template <bool k_dual>
__device__ __forceinline__ constexpr int b_ni2_delta_a8(int ni2) {
  if constexpr (k_dual) return (ni2 < 2) ? (ni2 * 1024) : (4096 + (ni2 - 2) * 1024);
  else return ni2 * 1024;
}

template <bool k_dual>
__device__ __forceinline__ void run_a8_mainloop(SmemA8Main& main, const std::uint8_t* q_x,
                                                const std::uint16_t* s_x_u16, const std::uint8_t* q_w,
                                                const std::uint32_t* s_w_u32, int M, int N, int K, int s_x_stride,
                                                int s_w_stride, int bm, int bn, float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1, k_bytes = K >> 1, num_k_tiles = K >> 6;

  const int a_r0 = tid >> 2, a_c = tid & 3;
  const int a_sm0 = int4::detail::swizzle64_offset(a_r0, a_c);
  const int b_r0 = tid >> 1, b_h = tid & 1;
  const int bs8_0a = int4::detail::swizzle64_offset(b_r0, b_h * 2);

  const bool a_v0 = (bm + a_r0) < M;
  const bool a_v1 = (bm + a_r0 + 64) < M;
  const bool a_v2 = (bm + a_r0 + 128) < M;
  const bool a_v3 = (bm + a_r0 + 192) < M;
  const int a_gr0 = min(bm + a_r0, M - 1);
  const int a_gr1 = min(bm + a_r0 + 64, M - 1);
  const int a_gr2 = min(bm + a_r0 + 128, M - 1);
  const int a_gr3 = min(bm + a_r0 + 192, M - 1);
  const bool b_v0 = valid_n_row_a8<k_dual>(bn, N, n_half, b_r0);
  const int b_gr0 = min(map_n_row_a8<k_dual>(bn, n_half, b_r0), N - 1);

  auto issue_a = [&](int kt, int st) {
    const int k_col = kt * 64 + a_c * 16;
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0, q_x + w4a8::detail::wide_off(a_gr0, K, k_col), a_v0);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 4096, q_x + w4a8::detail::wide_off(a_gr1, K, k_col), a_v1);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 8192, q_x + w4a8::detail::wide_off(a_gr2, K, k_col), a_v2);
    w4a8::detail::cp_async_l2(main.A[st] + a_sm0 + 12288, q_x + w4a8::detail::wide_off(a_gr3, K, k_col), a_v3);
    if (tid < 32) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      w4a8::detail::cp_async_l2(&main.sA[st][r],
                                s_x_u16 + w4a8::detail::wide_off(kt, s_x_stride, pred ? (bm + r) : 0), pred);
    }
    int4::detail::cp_async_commit();
  };

  auto load_b = [&](int kt, uint4& p0, std::uint16_t& sw0) {
    const int k_col = kt * 32 + b_h * 16;
    p0 = b_v0 ? __ldg(reinterpret_cast<const uint4*>(q_w + w4a8::detail::wide_off(b_gr0, k_bytes, k_col)))
              : make_uint4(0u, 0u, 0u, 0u);
    const std::uint32_t w0 = b_v0 ? __ldg(s_w_u32 + w4a8::detail::wide_off(kt, s_w_stride, b_gr0)) : 0u;
    sw0 = static_cast<std::uint16_t>(b_h == 0 ? (w0 & 0xFFFFu) : (w0 >> 16));
  };

  auto unpack_full = [&](const uint4& p0, std::uint16_t sw0, int st) {
    const float2 sc0 = rescale_sf_pair(sw0, main.sB[st], b_r0, b_h);
    store_lut_16(p0.x, p0.y, build_e4m3_lut(sc0.x), main.B_e4m3[st] + bs8_0a);
    store_lut_16(p0.z, p0.w, build_e4m3_lut(sc0.y), main.B_e4m3[st] + (bs8_0a ^ 16));
  };

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

  uint4 bp0 = make_uint4(0u, 0u, 0u, 0u);
  std::uint16_t sw0 = 0u;

  issue_a(0, 0);
  load_b(0, bp0, sw0);
  if (num_k_tiles > 1) issue_a(1, 1);
  else int4::detail::cp_async_commit();
  unpack_full(bp0, sw0, 0);
  if (num_k_tiles > 1) {
    load_b(1, bp0, sw0);
    unpack_full(bp0, sw0, 1);
  }
  if (num_k_tiles > 2) load_b(2, bp0, sw0);
  int4::detail::cp_async_wait<1>();
  __syncthreads();

  // swizzle64_offset XOR bit 5 (32 B) switches between k_sub=0 [0..31] and k_sub=1 [32..63].
  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      warp_n_base_a8<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  std::uint32_t fa[4][4], fb[4][4];
  std::uint32_t sfa[4];
  std::uint32_t sfb[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], main.A[0] + a_off0 + mi * 1024);
    sfa[mi] = main.sA[0][wm * 64 + mi * 16 + sfa_lane];
  }
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int b_base = warp_n_base_a8<k_dual>(wn, ni2 * 2);
    int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                              main.B_e4m3[0] + b_off0 + b_ni2_delta_a8<k_dual>(ni2));
    sfb[ni2][0] = main.sB[0][b_base + sfb_lane];
    sfb[ni2][1] = main.sB[0][b_base + 8 + sfb_lane];
  }

  int st = 0;
#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st_nxt = (st == 2) ? 0 : (st + 1);
    const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
    const std::uint8_t* sA = main.A[st];
    const std::uint8_t* sB = main.B_e4m3[st];
    std::uint8_t* dstB = main.B_e4m3[st_iss];

    if (kt + 2 < num_k_tiles) issue_a(kt + 2, st_iss);
    else int4::detail::cp_async_commit();

    float2 sc = make_float2(0.0f, 0.0f);
    uint2 lut = make_uint2(0u, 0u);
    uint4 u = make_uint4(0u, 0u, 0u, 0u);
    const bool has_nxt_ld = (kt + 3 < num_k_tiles);
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<0, 0>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 0 && mi == 0) sc = rescale_sf_pair(sw0, main.sB[st_iss], b_r0, b_h);
        else if (ni2 == 0 && mi == 2) lut = build_e4m3_lut(sc.x);
        else if (ni2 == 1 && mi == 0) u.x = prmt_e2m1x8_to_e4m3x8(bp0.x, lut, u.y);
        else if (ni2 == 1 && mi == 2) {
          u.z = prmt_e2m1x8_to_e4m3x8(bp0.y, lut, u.w);
          *reinterpret_cast<uint4*>(dstB + bs8_0a) = u;
        }
        if (ni2 == 3) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + (a_off0 ^ 32) + m * 1024);
        }
      }
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sB + (b_off0 ^ 32) + b_ni2_delta_a8<k_dual>(ni2));
    }

    int4::detail::cp_async_wait<1>();
    __syncthreads();
    const std::uint8_t* sA_n = main.A[st_nxt];
    const std::uint8_t* sB_n = main.B_e4m3[st_nxt];

#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int n0 = ni2 * 2;
      const int n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int m = (ni2 & 1) ? (3 - mi) : mi;
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
        mma_mxfp8_m16n8k32<1, 1>(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
        if (ni2 == 0 && mi == 0) lut = build_e4m3_lut(sc.y);
        else if (ni2 == 0 && mi == 2) u.x = prmt_e2m1x8_to_e4m3x8(bp0.z, lut, u.y);
        else if (ni2 == 1 && mi == 0) {
          u.z = prmt_e2m1x8_to_e4m3x8(bp0.w, lut, u.w);
          *reinterpret_cast<uint4*>(dstB + (bs8_0a ^ 16)) = u;
        }
        if (ni2 == 2 && mi == 0 && has_nxt_ld) load_b(kt + 3, bp0, sw0);
        if (ni2 == 3 && kt + 1 < num_k_tiles) {
          int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
          sfa[m] = main.sA[st_nxt][wm * 64 + m * 16 + sfa_lane];
        }
      }
      if (kt + 1 < num_k_tiles) {
        const int b_base = warp_n_base_a8<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_n + b_off0 + b_ni2_delta_a8<k_dual>(ni2));
        sfb[ni2][0] = main.sB[st_nxt][b_base + sfb_lane];
        sfb[ni2][1] = main.sB[st_nxt][b_base + 8 + sfb_lane];
      }
    }
    st = st_nxt;
  }
  int4::detail::cp_async_wait<0>();
  __syncthreads();
}

template <bool k_dual>
__device__ __forceinline__ void add_lowrank_a8(std::uint8_t* smem_raw, const __nv_bfloat16* mid,
                                               const __nv_bfloat16* up, int M, int N, int rank, int bm, int bn,
                                               float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int n_half = N >> 1;
  auto* sT = smem_raw;
  auto* sL = sT + k_a8_bm * 64;

  for (int r0 = 0; r0 < rank; r0 += 32) {
    const int r_rem = min(32, rank - r0);
    const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, c4 = idx & 3;
      const int g_row = bm + row;
      const bool pred = (g_row < M) && (c4 < r_chunks);
      int4::detail::cp_async_cg_16(sT + int4::detail::swizzle64_offset(row, c4),
                                   mid + std::size_t(min(g_row, M - 1)) * rank + (pred ? r0 + c4 * 8 : 0), pred);
    }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * k_threads, row = idx >> 2, c4 = idx & 3;
      const int g_row = map_n_row_a8<k_dual>(bn, n_half, row);
      const bool pred = valid_n_row_a8<k_dual>(bn, N, n_half, row) && (c4 < r_chunks);
      int4::detail::cp_async_cg_16(sL + int4::detail::swizzle64_offset(row, c4),
                                   up + std::size_t(min(g_row, N - 1)) * rank + (pred ? r0 + c4 * 8 : 0), pred);
    }
    int4::detail::cp_async_commit();
    int4::detail::cp_async_wait<0>();
    __syncthreads();

    const int k_steps = (r_rem + 15) >> 4;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int br = warp_n_base_a8<k_dual>(wn, ni2 * 2) + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t lb00, lb10, lb01, lb11;
        int4::detail::ldmatrix_x4(lb00, lb10, lb01, lb11,
                                  sL + int4::detail::swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          std::uint32_t a0, a1, a2, a3;
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          int4::detail::ldmatrix_x4(a0, a1, a2, a3, sT + int4::detail::swizzle64_offset(ra, ks * 2 + (lane >> 4)));
          int4::detail::mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                          a0, a1, a2, a3, lb00, lb10);
          int4::detail::mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                          a0, a1, a2, a3, lb01, lb11);
        }
      }
    }
    __syncthreads();
  }
}

template <EpilogueKind Epilogue, bool HasBias>
__device__ __forceinline__ void store_epilogue_a8(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                                  const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                                  int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                                  int t4) {
  const int warp = tid >> 5, lane = tid & 31;
  const int n_half = N >> 1;
  if constexpr (Epilogue == EpilogueKind::dual_swiglu) {
    constexpr int kLD = 72;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((wm >> 1) == half_m) {
        const int row_base = (wm & 1) * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const int c = wn * 32 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(
                swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]), swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]));
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(
                swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]), swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]));
          }
        }
      }
      __syncthreads();
      const int t8 = tid & 7, r_base = tid >> 3;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 32, c = t8 * 8;
        const int g_row = bm + half_m * 128 + r, g_col = bn + c;
        if (g_row < M && g_col < n_half) {
          const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
          l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * n_half + g_col), vo);
        }
      }
      if (half_m == 0) __syncthreads();
    }
  } else {
    constexpr int kLD = 136;
    const int warp_n = bn + wn * 64;
    const int t16 = tid & 15, sub = (lane >> 4) & 1;
    const unsigned hmask = sub ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
      if ((wm >> 1) == half_m) {
        const int row_base = (wm & 1) * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
            if constexpr (HasBias) {
              const int c0 = warp_n + ni * 8 + t4 * 2;
              if (c0 + 1 < N) {
                const float2 b01 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bias + c0)));
                v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
              }
            }
            const int c = wn * 64 + ni * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(sC + r0 * kLD + c) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(sC + r1 * kLD + c) = __floats2bfloat162_rn(v2, v3);
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int r = warp * 2 + sub + it * 16, c = t16 * 8;
        const int g_row = bm + half_m * 128 + r, g_col = bn + c;
        if constexpr (Epilogue == EpilogueKind::gate) {
          int mod = 0;
          if (t16 == 0 && g_row < M)
            mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + g_row);
          mod = __shfl_sync(hmask, mod, sub * 16);
          if (g_row < M && g_col < N) int4::detail::apply_gate_epilogue8(sC + r * kLD + c, gate, g_row, g_col, N, mod);
        } else {
          if (g_row < M && g_col < N) {
            const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
            l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * N + g_col), vo);
          }
        }
      }
      if (half_m == 0) __syncthreads();
    }
  }
}

template <EpilogueKind Epilogue, bool HasBias>
__device__ __forceinline__ void store_epilogue(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                               const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                               int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                               int t4) {
  w4a8::detail::store_epilogue_256<Epilogue == EpilogueKind::dual_swiglu, Epilogue == EpilogueKind::gate, HasBias>(
      sC, acc, bias, y, gate, M, N, bm, bn, tid, wm, wn, gid, t4);
}

template <bool IsDualSwiGLU, bool HasBranch, bool DoubleBuf = true>
__device__ __forceinline__ void add_branches(std::uint8_t* smem_raw, const SwiGLUBranch (&branches)[k_max_branches],
                                             int branch_count, int M, int N, int bm, int bn, float (&acc)[4][8][4]) {
  if constexpr (HasBranch)
    w4a8::detail::add_branches_bf16<IsDualSwiGLU, DoubleBuf>(smem_raw, branches, branch_count, M, N, bm, bn, acc);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_kernel(TELA_GRID_CONSTANT GemmArgs a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnion& sm = *reinterpret_cast<SmemUnion*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 127) / 128) : ((a.N + k_bn - 1) / k_bn);
  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  const int total_tiles = m_tiles * n_tiles;
  if (int(blockIdx.x) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;

  const int ab_r0 = tid >> 2;
  const int ab_c = tid & 3;
  const int ab_sm0 = int4::detail::swizzle64_offset(ab_r0, ab_c);
  const bool is_sf_a = tid < 64;
  const bool is_sf_b = (tid >= 64) && (tid < 192);
  const int sa_sub = tid >> 5;
  const int sa_r = (tid & 31) * 4;
  const int t_sb = tid - 64;
  const int sb_sub = t_sb >> 6;
  const int sb_r = (t_sb & 63) * 4;

  // swizzle64_offset XOR bit 5 (32 B) switches between k_sub=0 [0..31] and k_sub=1 [32..63].
  const int a_off0 = int4::detail::swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = int4::detail::swizzle64_offset(
      w4a8::detail::warp_n_base<k_dual>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfa_lane = sf_a_row(lane);
  const int sfb_lane = sf_b_row(lane);

  kernels::pdl_wait();

  for (int cta_id = int(blockIdx.x); cta_id < total_tiles; cta_id += int(gridDim.x)) {
    int tile_m = 0, tile_n = 0;
    if (a.m_major) w4a8::detail::map_cta(cta_id, n_tiles, m_tiles, a.small_l2, tile_n, tile_m);
    else w4a8::detail::map_cta(cta_id, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

    const int bm = tile_m * k_bm;
    const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);

    const bool a_v0 = (bm + ab_r0) < a.M;
    const bool a_v1 = (bm + ab_r0 + 64) < a.M;
    const std::uint8_t* a_row0 = a.q_x + w4a8::detail::wide_off(min(bm + ab_r0, a.M - 1), k_bytes, ab_c * 16);
    const std::uint8_t* a_row1 = a.q_x + w4a8::detail::wide_off(min(bm + ab_r0 + 64, a.M - 1), k_bytes, ab_c * 16);

    const std::uint8_t* b_row[4];
    std::uint32_t b_vmask = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int r = ab_r0 + q * 64;
      if (w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, r)) b_vmask |= (1u << q);
      const int b_gr = min(w4a8::detail::map_n_row<k_dual>(bn, n_half, r), a.N - 1);
      b_row[q] = a.q_w + w4a8::detail::wide_off(b_gr, k_bytes, ab_c * 16);
    }

    const bool sa_row_v = (bm + sa_r) < a.M;
    const int sa_gr = sa_row_v ? (bm + sa_r) : 0;
    const bool sb_row_v = is_sf_b && w4a8::detail::valid_n_row<k_dual>(bn, a.N, n_half, sb_r);
    const int sb_gr = sb_row_v ? w4a8::detail::map_n_row<k_dual>(bn, n_half, sb_r) : 0;

    auto issue_a = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0, c_valid ? (a_row0 + k_off) : a.q_x, a_v0 && c_valid);
      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0 + 4096, c_valid ? (a_row1 + k_off) : a.q_x, a_v1 && c_valid);
    };
    auto issue_b01 = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0, c_valid ? (b_row[0] + k_off) : a.q_w,
                                ((b_vmask & 1u) != 0u) && c_valid);
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 4096, c_valid ? (b_row[1] + k_off) : a.q_w,
                                ((b_vmask & 2u) != 0u) && c_valid);
    };
    auto issue_b23 = [&](int kt, int st) {
      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);
      const int k_off = kt * k_bk_bytes;
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 8192, c_valid ? (b_row[2] + k_off) : a.q_w,
                                ((b_vmask & 4u) != 0u) && c_valid);
      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0 + 12288, c_valid ? (b_row[3] + k_off) : a.q_w,
                                ((b_vmask & 8u) != 0u) && c_valid);
    };
    auto issue_sf_commit = [&](int kt, int st) {
      const int k64_0 = kt * 2;
      const bool has_k64_1 = (k64_0 + 1) < num_k64;
      if (is_sf_a) {
        const bool pred = sa_row_v && (sa_sub == 0 || has_k64_1);
        const int k64 = pred ? (k64_0 + sa_sub) : 0;
        w4a8::detail::cp_async_l2(&sm.main.sA[st][sa_sub][sa_r],
                                  a.s_x_u32 + w4a8::detail::wide_off(k64, a.s_x_stride, pred ? sa_gr : 0), pred);
      } else if (is_sf_b) {
        const bool pred = sb_row_v && (sb_sub == 0 || has_k64_1);
        const int k64 = pred ? (k64_0 + sb_sub) : 0;
        w4a8::detail::cp_async_l2(&sm.main.sB[st][sb_sub][sb_r],
                                  a.s_w_u32 + w4a8::detail::wide_off(k64, a.s_w_stride, pred ? sb_gr : 0), pred);
      }
      int4::detail::cp_async_commit();
    };
    auto issue_tile = [&](int kt, int st) {
      issue_a(kt, st);
      issue_b01(kt, st);
      issue_b23(kt, st);
      issue_sf_commit(kt, st);
    };

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;

    issue_tile(0, 0);
    if (num_k_tiles > 1) issue_tile(1, 1);
    else int4::detail::cp_async_commit();
    int4::detail::cp_async_wait<1>();
    __syncthreads();

    std::uint32_t fa[4][4];
    std::uint32_t sfa[4];
    std::uint32_t fb[4][4];
    std::uint32_t sfb[4][2];

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int4::detail::ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sm.main.A[0] + a_off0 + mi * 1024);
      sfa[mi] = sm.main.sA[0][0][wm * 64 + mi * 16 + sfa_lane];
    }
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
      int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                sm.main.B[0] + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
      sfb[ni2][0] = sm.main.sB[0][0][b_base + sfb_lane];
      sfb[ni2][1] = sm.main.sB[0][0][b_base + 8 + sfb_lane];
    }

    int st = 0;
#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
      const int st_nxt = (st == 2) ? 0 : (st + 1);
      const int st_iss = (st_nxt == 2) ? 0 : (st_nxt + 1);
      const bool has_k2 = (kt + 2 < num_k_tiles);

      const std::uint8_t* sA_ptr = sm.main.A[st];
      const std::uint8_t* sB_ptr = sm.main.B[st];

#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int n0 = ni2 * 2;
        const int n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
          mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
          if (mi == 0) {
            if (ni2 == 0 && has_k2) issue_a(kt + 2, st_iss);
            else if (ni2 == 1 && has_k2) issue_b01(kt + 2, st_iss);
            else if (ni2 == 2 && has_k2) issue_b23(kt + 2, st_iss);
            else if (ni2 == 3) {
              if (has_k2) issue_sf_commit(kt + 2, st_iss);
              else int4::detail::cp_async_commit();
            }
          }
          if (ni2 == 3) {
            int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_ptr + (a_off0 ^ 32) + m * 1024);
            sfa[m] = sm.main.sA[st][1][wm * 64 + m * 16 + sfa_lane];
          }
        }
        const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
        int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                  sB_ptr + (b_off0 ^ 32) + w4a8::detail::b_ni2_delta<k_dual>(ni2));
        sfb[ni2][0] = sm.main.sB[st][1][b_base + sfb_lane];
        sfb[ni2][1] = sm.main.sB[st][1][b_base + 8 + sfb_lane];
      }

      int4::detail::cp_async_wait<1>();
      __syncthreads();
      const std::uint8_t* sA_n = sm.main.A[st_nxt];
      const std::uint8_t* sB_n = sm.main.B[st_nxt];

#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int n0 = ni2 * 2;
        const int n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          mma_nvfp4_m16n8k64(acc[m][n0][0], acc[m][n0][1], acc[m][n0][2], acc[m][n0][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1], sfa[m], sfb[ni2][0]);
          mma_nvfp4_m16n8k64(acc[m][n1][0], acc[m][n1][1], acc[m][n1][2], acc[m][n1][3],
                             fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3], sfa[m], sfb[ni2][1]);
          if (ni2 == 3 && kt + 1 < num_k_tiles) {
            int4::detail::ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
            sfa[m] = sm.main.sA[st_nxt][0][wm * 64 + m * 16 + sfa_lane];
          }
        }
        if (kt + 1 < num_k_tiles) {
          const int b_base = w4a8::detail::warp_n_base<k_dual>(wn, ni2 * 2);
          int4::detail::ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                                    sB_n + b_off0 + w4a8::detail::b_ni2_delta<k_dual>(ni2));
          sfb[ni2][0] = sm.main.sB[st_nxt][0][b_base + sfb_lane];
          sfb[ni2][1] = sm.main.sB[st_nxt][0][b_base + 8 + sfb_lane];
        }
      }
      st = st_nxt;
    }
    int4::detail::cp_async_wait<0>();
    __syncthreads();

    const float w_s2 = *a.w_scale_2;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int gr0 = bm + wm * 64 + mi * 16 + gid;
      const int gr1 = gr0 + 8;
      const float sc0 = (gr0 < a.M ? a.x_scale_2[gr0] : 0.0f) * w_s2;
      const float sc1 = (gr1 < a.M ? a.x_scale_2[gr1] : 0.0f) * w_s2;
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        acc[mi][ni][0] *= sc0;
        acc[mi][ni][1] *= sc0;
        acc[mi][ni][2] *= sc1;
        acc[mi][ni][3] *= sc1;
      }
    }
    if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
      w4a8::detail::add_svd_r32<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);
    add_branches<k_dual, HasBranch>(smem_raw, a.branches, a.branch_count, a.M, a.N, bm, bn, acc);

    store_epilogue<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
    if (cta_id + int(gridDim.x) < total_tiles) __syncthreads();
  }
  kernels::pdl_launch_dependents();
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
__global__ void __launch_bounds__(k_threads, 1) nvfp4a8_gemm_kernel(GemmA8Args a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  extern __shared__ std::uint8_t smem_raw[];
  SmemA8Union& sm = *reinterpret_cast<SmemA8Union*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = k_dual ? ((n_half + 63) / 64) : ((a.N + k_a8_bn - 1) / k_a8_bn);
  const int m_tiles = (a.M + k_a8_bm - 1) / k_a8_bm;
  int tile_m = 0, tile_n = 0;
  w4a8::detail::map_cta(blockIdx.x, m_tiles, n_tiles, a.small_l2, tile_m, tile_n);

  const int bm = tile_m * k_a8_bm;
  const int bn = k_dual ? (tile_n * 64) : (tile_n * k_a8_bn);
  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<1>();

  if constexpr (!HasBranch) kernels::pdl_wait();

  float acc[4][8][4];
  run_a8_mainloop<k_dual>(sm.main, a.q_x, a.s_x_u16, a.q_w, a.s_w_u32, a.M, a.N, a.K, a.s_x_stride, a.s_w_stride, bm,
                          bn, acc);

  const float w_s2 = *a.w_scale_2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] *= w_s2;

  if (a.rank == k_default_rank && a.lora_t != nullptr && a.lora_up != nullptr)
    add_lowrank_a8<k_dual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, k_default_rank, bm, bn, acc);
  if constexpr (HasBranch) {
    kernels::pdl_wait();
#pragma unroll 1
    for (int bi = 0; bi < a.branch_count; ++bi) {
      const auto& br = a.branches[bi];
      add_lowrank_a8<k_dual>(smem_raw, br.mid, br.up, a.M, a.N, br.rank, bm, bn, acc);
    }
  }

  store_epilogue_a8<Epilogue, HasBias>(sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, int s_x_stride, cudaStream_t stream,
                  Path path, const SwiGLUBranch* branches = nullptr, int branch_count = 0) {
  const bool pdl = kernels::device_supports_pdl();

  if (path == Path::w4a8) {
    const int m_tiles = (x.rows + k_a8_bm - 1) / k_a8_bm;
    const int n_tiles =
        (Epilogue == EpilogueKind::dual_swiglu) ? (((w.rows / 2) + 63) / 64) : ((w.rows + k_a8_bn - 1) / k_a8_bn);
    const int grid = m_tiles * n_tiles;
    if (grid <= 0) return;
    const int dev = kernels::configure_smem<nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_a8_bytes));
    GemmA8Args args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint16_t*>(x.block_scale),
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride,
        scale_row_stride(w.scale_stride > 0 ? w.scale_stride : w.rows), w.rank, int4::detail::use_n_serpentine_swizzle(dev),
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
    CUDA_CHECK(kernels::pdl_launch(nvfp4a8_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_a8_bytes, stream, pdl, args));
  } else {
    const int sm_count = kernels::device_sm_count();
    const std::size_t l2_bytes = kernels::device_l2_bytes();
    const std::size_t b_bytes = std::size_t(w.rows) * std::size_t(w.cols) / 2;
    const int m_tiles = (x.rows + k_bm - 1) / k_bm;
    const int n_tiles =
        (Epilogue == EpilogueKind::dual_swiglu) ? (((w.rows / 2) + 127) / 128) : ((w.rows + k_bn - 1) / k_bn);
    const int total_tiles = m_tiles * n_tiles;
    if (total_tiles <= 0) return;
    const std::size_t a_bytes = std::size_t(x.rows) * std::size_t(w.cols) / 2;
    const bool m_major = (b_bytes <= l2_bytes) && (a_bytes > b_bytes) && (m_tiles > n_tiles);
    const int grid = std::min(total_tiles, sm_count);
    const int dev = kernels::configure_smem<nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, true>(int(k_smem_bytes));
    GemmArgs args{
        static_cast<const std::uint8_t*>(x.codes), reinterpret_cast<const std::uint32_t*>(x.block_scale), x.scale,
        static_cast<const std::uint8_t*>(w.codes), reinterpret_cast<const std::uint32_t*>(w.block_scale), w.scale,
        x.lora_t, w.lora_up, w.bias, y, gate, {}, branch_count, x.rows, w.rows, w.cols, s_x_stride,
        scale_row_stride(w.scale_stride > 0 ? w.scale_stride : w.rows), w.rank, int4::detail::use_n_serpentine_swizzle(dev),
        m_major,
    };
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
    CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_kernel<Epilogue, HasBias, HasBranch>, dim3(grid), dim3(k_threads),
                                   k_smem_bytes, stream, pdl, args));
  }
}

void validate_rank_pair(const Coded& x, const Weight& w, const char* fn) {
  if (w.rank == 0) return;
  if (w.rank != k_default_rank)
    throw std::invalid_argument(std::string(fn) + ": unsupported rank " + std::to_string(w.rank) + " (expected 0 or 32)");
  if (x.rank != w.rank || !x.lora_t || !w.lora_up || !is_aligned_16(x.lora_t) || !is_aligned_16(w.lora_up))
    throw std::invalid_argument(std::string(fn) + ": rank-32 weight requires matching 16-byte-aligned x.lora_t and w.lora_up");
}

}

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path, const SwiGLUBranch* branches, int branch_count) {
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemm: invalid dimensions");
  if (branch_count < 0 || branch_count > k_max_branches || (branch_count > 0 && !branches))
    throw std::invalid_argument("nvfp4 gemm: invalid branch count");
  if (x.cols != w.cols)
    throw std::runtime_error("nvfp4 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.hadamard != w.hadamard)
    throw std::invalid_argument("nvfp4 gemm: activation hadamard (" + std::to_string(x.hadamard) +
                                ") disagrees with weight hadamard (" + std::to_string(w.hadamard) + ")");
  if (epilogue == EpilogueKind::dual_swiglu && w.bias)
    throw std::invalid_argument("nvfp4 gemm: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % k_mma_k != 0)
    throw std::runtime_error("nvfp4 gemm: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemm: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  const bool is_a8 = (path == Path::w4a8);
  if (!x.codes || !x.block_scale || (!is_a8 && !x.scale) || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemm: null operand or scale pointer");
  if (is_a8 && x.group_size != k_mxfp8_block)
    throw std::invalid_argument("nvfp4a8 gemm: expected MXFP8 coded activations (group_size=32)");
  if (!is_a8 && x.group_size != 0 && x.group_size != k_block_elems)
    throw std::invalid_argument("nvfp4 gemm: expected NVFP4 coded activations (group_size=16)");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes) || !is_aligned_16(x.block_scale) ||
      !is_aligned_16(w.block_scale))
    throw std::invalid_argument("nvfp4 gemm: operand codes and block_scale must be 16-byte aligned");
  validate_rank_pair(x, w, "nvfp4 gemm");
  const int stride_align = is_a8 ? 8 : 4;
  const int s_x_stride = (x.scale_stride > 0) ? x.scale_stride : (is_a8 ? mxfp8_scale_stride(x.rows) : scale_row_stride(x.rows));
  if (s_x_stride < x.rows || (s_x_stride % stride_align) != 0)
    throw std::invalid_argument("nvfp4 gemm: invalid activation scale_stride");
  if (epilogue == EpilogueKind::gate) {
    if (!gate.h || !gate.table || (!gate.ranges && !gate.row_mod) || gate.count < 0 || gate.begin < 0 ||
        (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemm: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemm: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::gate, true>(x, w, y, gate, s_x_stride, stream, path);
    else launch_typed<EpilogueKind::gate, false>(x, w, y, gate, s_x_stride, stream, path);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemm: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemm: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::dual_swiglu) {
      if ((w.rows % 16) != 0)
        throw std::runtime_error("nvfp4 gemm: DualSwiGLU rows (" + std::to_string(w.rows) + ") must be divisible by 16");
      if (branch_count > 0)
        launch_typed<EpilogueKind::dual_swiglu, false, true>(x, w, y, gate, s_x_stride, stream, path, branches, branch_count);
      else
        launch_typed<EpilogueKind::dual_swiglu, false, false>(x, w, y, gate, s_x_stride, stream, path);
    } else {
      if (w.bias) launch_typed<EpilogueKind::plain, true>(x, w, y, gate, s_x_stride, stream, path);
      else launch_typed<EpilogueKind::plain, false>(x, w, y, gate, s_x_stride, stream, path);
    }
  }
}

}
