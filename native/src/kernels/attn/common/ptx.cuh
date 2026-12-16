#pragma once

#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tela::attn::ptx {

#if defined(TELA_ROCM)

using lds_u8_p = __attribute__((address_space(3))) std::uint8_t*;
using lds_u16_p = __attribute__((address_space(3))) std::uint16_t*;
using lds_u32_p = __attribute__((address_space(3))) std::uint32_t*;
using lds_u4_p = __attribute__((address_space(3))) uint4*;
using lds_void_cp = const __attribute__((address_space(3))) void*;

__device__ __forceinline__ std::uint32_t to_smem(const void* p) {
  auto lp = (lds_void_cp)p;
  return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(lp));
}

using tela::l2::cp_async16;

__device__ __forceinline__ void cp_async16_z(std::uint32_t dst, const void* src, int src_bytes) {
  if (src_bytes >= 16) {
    const uint4 v = *static_cast<const uint4*>(src);
    auto* lp = reinterpret_cast<lds_u32_p>(static_cast<std::uintptr_t>(dst));
    lp[0] = v.x;
    lp[1] = v.y;
    lp[2] = v.z;
    lp[3] = v.w;
  } else if (src_bytes <= 0) {
    auto* lp = reinterpret_cast<lds_u32_p>(static_cast<std::uintptr_t>(dst));
    lp[0] = 0u;
    lp[1] = 0u;
    lp[2] = 0u;
    lp[3] = 0u;
  } else {
    auto* d = reinterpret_cast<lds_u8_p>(static_cast<std::uintptr_t>(dst));
    const auto* s = static_cast<const std::uint8_t*>(src);
#pragma unroll
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : std::uint8_t(0);
  }
}

__device__ __forceinline__ void cp_commit() {}

template <int N>
__device__ __forceinline__ void cp_wait() {}

__device__ __forceinline__ void ldsm2(std::uint32_t (&r)[2], std::uint32_t addr) {
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const std::uint32_t a = __shfl_sync(0xffffffffu, addr, m * 8 + gid);
    r[m] = reinterpret_cast<lds_u32_p>(static_cast<std::uintptr_t>(a))[t4];
  }
}

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], std::uint32_t addr) {
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const std::uint32_t a = __shfl_sync(0xffffffffu, addr, m * 8 + gid);
    r[m] = reinterpret_cast<lds_u32_p>(static_cast<std::uintptr_t>(a))[t4];
  }
}

__device__ __forceinline__ void ldsm4_t(std::uint32_t (&r)[4], std::uint32_t addr) {
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const std::uint32_t a0 = __shfl_sync(0xffffffffu, addr, m * 8 + 2 * t4);
    const std::uint32_t a1 = __shfl_sync(0xffffffffu, addr, m * 8 + 2 * t4 + 1);
    const std::uint16_t lo = reinterpret_cast<lds_u16_p>(static_cast<std::uintptr_t>(a0))[gid];
    const std::uint16_t hi = reinterpret_cast<lds_u16_p>(static_cast<std::uintptr_t>(a1))[gid];
    r[m] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
  }
}

__device__ __forceinline__ std::int32_t rocm_dp4a_s8s8(std::uint32_t a, std::uint32_t b) {
  std::int32_t sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int va = static_cast<std::int8_t>((a >> (8 * i)) & 0xFFu);
    const int vb = static_cast<std::int8_t>((b >> (8 * i)) & 0xFFu);
    sum += va * vb;
  }
  return sum;
}

__device__ __forceinline__ std::int32_t rocm_dp4a_u8s8(std::uint32_t a, std::uint32_t b) {
  std::int32_t sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int va = static_cast<std::uint8_t>((a >> (8 * i)) & 0xFFu);
    const int vb = static_cast<std::int8_t>((b >> (8 * i)) & 0xFFu);
    sum += va * vb;
  }
  return sum;
}

__device__ __forceinline__ float rocm_dp2_f16(std::uint32_t a, std::uint32_t b) {
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
  return fmaf(fa.x, fb.x, fa.y * fb.y);
}

__device__ __forceinline__ float rocm_dp2_bf16(std::uint32_t a, std::uint32_t b) {
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  return fmaf(fa.x, fb.x, fa.y * fb.y);
}

using rocm_half8 = _Float16 __attribute__((ext_vector_type(8)));
using rocm_half16 = _Float16 __attribute__((ext_vector_type(16)));
using rocm_bf16_8 = short __attribute__((ext_vector_type(8)));
using rocm_bf16_16 = short __attribute__((ext_vector_type(16)));
using rocm_float8 = float __attribute__((ext_vector_type(8)));
using rocm_int8v = int __attribute__((ext_vector_type(8)));
using rocm_int2v = int __attribute__((ext_vector_type(2)));
using rocm_int4v = int __attribute__((ext_vector_type(4)));

template <bool AUnsigned>
__device__ __forceinline__ void rocm_wmma_i8_impl(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                                  std::uint32_t b1) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  const int s0 = a_row_gid * 4 + k_hi * 2;
  const int s1 = s0 + 1;
  const int bs0 = (m_idx & 7) * 4 + k_hi * 2;
  const int bs1 = bs0 + 1;

  rocm_int2v va0, vb0;
  {
    const std::uint32_t t0 = __shfl(a[0], s0), t1 = __shfl(a[1], s0);
    const std::uint32_t u0 = __shfl(a[0], s1), u1 = __shfl(a[1], s1);
    va0[0] = static_cast<int>(a_is_bot ? t1 : t0);
    va0[1] = static_cast<int>(a_is_bot ? u1 : u0);
    vb0[0] = static_cast<int>(__shfl(b0, bs0));
    vb0[1] = static_cast<int>(__shfl(b0, bs1));
  }
  rocm_int8v vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb0, !AUnsigned, va0, vc, false);

  rocm_int2v va1, vb1;
  {
    const std::uint32_t t0 = __shfl(a[2], s0), t1 = __shfl(a[3], s0);
    const std::uint32_t u0 = __shfl(a[2], s1), u1 = __shfl(a[3], s1);
    va1[0] = static_cast<int>(a_is_bot ? t1 : t0);
    va1[1] = static_cast<int>(a_is_bot ? u1 : u0);
    vb1[0] = static_cast<int>(__shfl(b1, bs0));
    vb1[1] = static_cast<int>(__shfl(b1, bs1));
  }
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb1, !AUnsigned, va1, vc, false);

  const int gid = lane >> 2;
  const int t4 = lane & 3;
  int r_top[8], r_bot[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r_top[i] = __shfl(vc[i], gid);
    r_bot[i] = __shfl(vc[i], gid + 8);
  }
  d[0] += (t4 == 0) ? r_top[0] : (t4 == 1) ? r_top[2] : (t4 == 2) ? r_top[4] : r_top[6];
  d[1] += (t4 == 0) ? r_top[1] : (t4 == 1) ? r_top[3] : (t4 == 2) ? r_top[5] : r_top[7];
  d[2] += (t4 == 0) ? r_bot[0] : (t4 == 1) ? r_bot[2] : (t4 == 2) ? r_bot[4] : r_bot[6];
  d[3] += (t4 == 0) ? r_bot[1] : (t4 == 1) ? r_bot[3] : (t4 == 2) ? r_bot[5] : r_bot[7];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  rocm_int4v va0, vb0, va1, vb1;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t t0 = __shfl(a[0], sa), t1 = __shfl(a[1], sa);
    const std::uint32_t t2 = __shfl(a[2], sa), t3 = __shfl(a[3], sa);
    va0[kk] = static_cast<int>(a_is_bot ? t1 : t0);
    va1[kk] = static_cast<int>(a_is_bot ? t3 : t2);
    vb0[kk] = static_cast<int>(__shfl(b0, sb));
    vb1[kk] = static_cast<int>(__shfl(b1, sb));
  }
  rocm_int8v vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb0, !AUnsigned, va0, vc, false);
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb1, !AUnsigned, va1, vc, false);
  // On gfx11 wmma, C[row=2*i + (lane>>4), col=lane&15] => for C^T=B*A^T: col_m=lane&15, row_n=2*i + (lane>>4)
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  int r_top_e[4], r_top_o[4], r_bot_e[4], r_bot_o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r_top_e[i] = __shfl(vc[i], gid);
    r_top_o[i] = __shfl(vc[i], gid + 16);
    r_bot_e[i] = __shfl(vc[i], gid + 8);
    r_bot_o[i] = __shfl(vc[i], gid + 24);
  }
  d[0] += (t4 == 0) ? r_top_e[0] : (t4 == 1) ? r_top_e[1] : (t4 == 2) ? r_top_e[2] : r_top_e[3];
  d[1] += (t4 == 0) ? r_top_o[0] : (t4 == 1) ? r_top_o[1] : (t4 == 2) ? r_top_o[2] : r_top_o[3];
  d[2] += (t4 == 0) ? r_bot_e[0] : (t4 == 1) ? r_bot_e[1] : (t4 == 2) ? r_bot_e[2] : r_bot_e[3];
  d[3] += (t4 == 0) ? r_bot_o[0] : (t4 == 1) ? r_bot_o[1] : (t4 == 2) ? r_bot_o[2] : r_bot_o[3];
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk;
    const int lb0 = (2 * t4) * 4 + kk;
    const int lb1 = (2 * t4 + 1) * 4 + kk;
    const std::uint32_t ra0 = __shfl_sync(0xffffffffu, a[0], la);
    const std::uint32_t ra1 = __shfl_sync(0xffffffffu, a[1], la);
    const std::uint32_t ra2 = __shfl_sync(0xffffffffu, a[2], la);
    const std::uint32_t ra3 = __shfl_sync(0xffffffffu, a[3], la);
    const std::uint32_t rb0_0 = __shfl_sync(0xffffffffu, b0, lb0);
    const std::uint32_t rb1_0 = __shfl_sync(0xffffffffu, b1, lb0);
    const std::uint32_t rb0_1 = __shfl_sync(0xffffffffu, b0, lb1);
    const std::uint32_t rb1_1 = __shfl_sync(0xffffffffu, b1, lb1);
    if constexpr (AUnsigned) {
      d[0] += rocm_dp4a_u8s8(ra0, rb0_0) + rocm_dp4a_u8s8(ra2, rb1_0);
      d[1] += rocm_dp4a_u8s8(ra0, rb0_1) + rocm_dp4a_u8s8(ra2, rb1_1);
      d[2] += rocm_dp4a_u8s8(ra1, rb0_0) + rocm_dp4a_u8s8(ra3, rb1_0);
      d[3] += rocm_dp4a_u8s8(ra1, rb0_1) + rocm_dp4a_u8s8(ra3, rb1_1);
    } else {
      d[0] += rocm_dp4a_s8s8(ra0, rb0_0) + rocm_dp4a_s8s8(ra2, rb1_0);
      d[1] += rocm_dp4a_s8s8(ra0, rb0_1) + rocm_dp4a_s8s8(ra2, rb1_1);
      d[2] += rocm_dp4a_s8s8(ra1, rb0_0) + rocm_dp4a_s8s8(ra3, rb1_0);
      d[3] += rocm_dp4a_s8s8(ra1, rb0_1) + rocm_dp4a_s8s8(ra3, rb1_1);
    }
  }
#endif
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  rocm_wmma_i8_impl<false>(d, a, b0, b1);
}

__device__ __forceinline__ void mma_s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                           std::uint32_t b1) {
  rocm_wmma_i8_impl<false>(d, a, b0, b1);
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  rocm_wmma_i8_impl<true>(d, a, b0, b1);
}

__device__ __forceinline__ void mma_u8s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
  rocm_wmma_i8_impl<true>(d, a, b0, b1);
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[4], b_u32[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = k_hi ? (a_is_bot ? v3 : v2) : (a_is_bot ? v1 : v0);
    const std::uint32_t vb0 = __shfl(b0, sb), vb1 = __shfl(b1, sb);
    b_u32[kk] = k_hi ? vb1 : vb0;
  }
  const rocm_half8 va = *reinterpret_cast<const rocm_half8*>(a_u32);
  const rocm_half8 vb = *reinterpret_cast<const rocm_half8*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r_top[8], r_bot[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r_top[i] = __shfl(vc[i], gid);
    r_bot[i] = __shfl(vc[i], gid + 8);
  }
  d[0] += (t4 == 0) ? r_top[0] : (t4 == 1) ? r_top[2] : (t4 == 2) ? r_top[4] : r_top[6];
  d[1] += (t4 == 0) ? r_top[1] : (t4 == 1) ? r_top[3] : (t4 == 2) ? r_top[5] : r_top[7];
  d[2] += (t4 == 0) ? r_bot[0] : (t4 == 1) ? r_bot[2] : (t4 == 2) ? r_bot[4] : r_bot[6];
  d[3] += (t4 == 0) ? r_bot[1] : (t4 == 1) ? r_bot[3] : (t4 == 2) ? r_bot[5] : r_bot[7];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[8], b_u32[8];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = a_is_bot ? v1 : v0;
    a_u32[kk + 4] = a_is_bot ? v3 : v2;
    b_u32[kk] = __shfl(b0, sb);
    b_u32[kk + 4] = __shfl(b1, sb);
  }
  const rocm_half16 va = *reinterpret_cast<const rocm_half16*>(a_u32);
  const rocm_half16 vb = *reinterpret_cast<const rocm_half16*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r_top_e[4], r_top_o[4], r_bot_e[4], r_bot_o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r_top_e[i] = __shfl(vc[i], gid);
    r_top_o[i] = __shfl(vc[i], gid + 16);
    r_bot_e[i] = __shfl(vc[i], gid + 8);
    r_bot_o[i] = __shfl(vc[i], gid + 24);
  }
  d[0] += (t4 == 0) ? r_top_e[0] : (t4 == 1) ? r_top_e[1] : (t4 == 2) ? r_top_e[2] : r_top_e[3];
  d[1] += (t4 == 0) ? r_top_o[0] : (t4 == 1) ? r_top_o[1] : (t4 == 2) ? r_top_o[2] : r_top_o[3];
  d[2] += (t4 == 0) ? r_bot_e[0] : (t4 == 1) ? r_bot_e[1] : (t4 == 2) ? r_bot_e[2] : r_bot_e[3];
  d[3] += (t4 == 0) ? r_bot_o[0] : (t4 == 1) ? r_bot_o[1] : (t4 == 2) ? r_bot_o[2] : r_bot_o[3];
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk;
    const int lb0 = (2 * t4) * 4 + kk;
    const int lb1 = (2 * t4 + 1) * 4 + kk;
    const std::uint32_t ra0 = __shfl_sync(0xffffffffu, a[0], la);
    const std::uint32_t ra1 = __shfl_sync(0xffffffffu, a[1], la);
    const std::uint32_t ra2 = __shfl_sync(0xffffffffu, a[2], la);
    const std::uint32_t ra3 = __shfl_sync(0xffffffffu, a[3], la);
    const std::uint32_t rb0_0 = __shfl_sync(0xffffffffu, b0, lb0);
    const std::uint32_t rb1_0 = __shfl_sync(0xffffffffu, b1, lb0);
    const std::uint32_t rb0_1 = __shfl_sync(0xffffffffu, b0, lb1);
    const std::uint32_t rb1_1 = __shfl_sync(0xffffffffu, b1, lb1);
    d[0] += rocm_dp2_f16(ra0, rb0_0) + rocm_dp2_f16(ra2, rb1_0);
    d[1] += rocm_dp2_f16(ra0, rb0_1) + rocm_dp2_f16(ra2, rb1_1);
    d[2] += rocm_dp2_f16(ra1, rb0_0) + rocm_dp2_f16(ra3, rb1_0);
    d[3] += rocm_dp2_f16(ra1, rb0_1) + rocm_dp2_f16(ra3, rb1_1);
  }
#endif
}

// Paired 16x16x16 f16 MMA: computes d0 (cols 0..7) and d1 (cols 8..15) in ONE hardware v_wmma!
__device__ __forceinline__ void mma_f16_x2(float (&d0)[4], float (&d1)[4], const std::uint32_t (&a)[4],
                                           std::uint32_t b0, std::uint32_t b1, std::uint32_t b2, std::uint32_t b3) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[4], b_u32[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = k_hi ? (a_is_bot ? v3 : v2) : (a_is_bot ? v1 : v0);
    const std::uint32_t vb0 = __shfl(b0, sb), vb1 = __shfl(b1, sb);
    const std::uint32_t vb2 = __shfl(b2, sb), vb3 = __shfl(b3, sb);
    b_u32[kk] = a_is_bot ? (k_hi ? vb3 : vb2) : (k_hi ? vb1 : vb0);
  }
  const rocm_half8 va = *reinterpret_cast<const rocm_half8*>(a_u32);
  const rocm_half8 vb = *reinterpret_cast<const rocm_half8*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb, va, vc);
  // C^T = B * A^T: lane m (0..15) holds cols 0..7 in vc[0..7]; lane m+16 (16..31) holds cols 8..15 in vc[0..7]!
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r0t[8], r0b[8], r1t[8], r1b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r0t[i] = __shfl(vc[i], gid);
    r0b[i] = __shfl(vc[i], gid + 8);
    r1t[i] = __shfl(vc[i], gid + 16);
    r1b[i] = __shfl(vc[i], gid + 24);
  }
  d0[0] += (t4 == 0) ? r0t[0] : (t4 == 1) ? r0t[2] : (t4 == 2) ? r0t[4] : r0t[6];
  d0[1] += (t4 == 0) ? r0t[1] : (t4 == 1) ? r0t[3] : (t4 == 2) ? r0t[5] : r0t[7];
  d0[2] += (t4 == 0) ? r0b[0] : (t4 == 1) ? r0b[2] : (t4 == 2) ? r0b[4] : r0b[6];
  d0[3] += (t4 == 0) ? r0b[1] : (t4 == 1) ? r0b[3] : (t4 == 2) ? r0b[5] : r0b[7];
  d1[0] += (t4 == 0) ? r1t[0] : (t4 == 1) ? r1t[2] : (t4 == 2) ? r1t[4] : r1t[6];
  d1[1] += (t4 == 0) ? r1t[1] : (t4 == 1) ? r1t[3] : (t4 == 2) ? r1t[5] : r1t[7];
  d1[2] += (t4 == 0) ? r1b[0] : (t4 == 1) ? r1b[2] : (t4 == 2) ? r1b[4] : r1b[6];
  d1[3] += (t4 == 0) ? r1b[1] : (t4 == 1) ? r1b[3] : (t4 == 2) ? r1b[5] : r1b[7];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[8], b_u32[8];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = a_is_bot ? v1 : v0;
    a_u32[kk + 4] = a_is_bot ? v3 : v2;
    const std::uint32_t vb0 = __shfl(b0, sb), vb1 = __shfl(b1, sb);
    const std::uint32_t vb2 = __shfl(b2, sb), vb3 = __shfl(b3, sb);
    b_u32[kk] = a_is_bot ? vb2 : vb0;
    b_u32[kk + 4] = a_is_bot ? vb3 : vb1;
  }
  const rocm_half16 va = *reinterpret_cast<const rocm_half16*>(a_u32);
  const rocm_half16 vb = *reinterpret_cast<const rocm_half16*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r0te[4], r0to[4], r0be[4], r0bo[4];
  float r1te[4], r1to[4], r1be[4], r1bo[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r0te[i] = __shfl(vc[i], gid);
    r0to[i] = __shfl(vc[i], gid + 16);
    r0be[i] = __shfl(vc[i], gid + 8);
    r0bo[i] = __shfl(vc[i], gid + 24);
    r1te[i] = __shfl(vc[i + 4], gid);
    r1to[i] = __shfl(vc[i + 4], gid + 16);
    r1be[i] = __shfl(vc[i + 4], gid + 8);
    r1bo[i] = __shfl(vc[i + 4], gid + 24);
  }
  d0[0] += (t4 == 0) ? r0te[0] : (t4 == 1) ? r0te[1] : (t4 == 2) ? r0te[2] : r0te[3];
  d0[1] += (t4 == 0) ? r0to[0] : (t4 == 1) ? r0to[1] : (t4 == 2) ? r0to[2] : r0to[3];
  d0[2] += (t4 == 0) ? r0be[0] : (t4 == 1) ? r0be[1] : (t4 == 2) ? r0be[2] : r0be[3];
  d0[3] += (t4 == 0) ? r0bo[0] : (t4 == 1) ? r0bo[1] : (t4 == 2) ? r0bo[2] : r0bo[3];
  d1[0] += (t4 == 0) ? r1te[0] : (t4 == 1) ? r1te[1] : (t4 == 2) ? r1te[2] : r1te[3];
  d1[1] += (t4 == 0) ? r1to[0] : (t4 == 1) ? r1to[1] : (t4 == 2) ? r1to[2] : r1to[3];
  d1[2] += (t4 == 0) ? r1be[0] : (t4 == 1) ? r1be[1] : (t4 == 2) ? r1be[2] : r1be[3];
  d1[3] += (t4 == 0) ? r1bo[0] : (t4 == 1) ? r1bo[1] : (t4 == 2) ? r1bo[2] : r1bo[3];
#else
  mma_f16(d0, a, b0, b1);
  mma_f16(d1, a, b2, b3);
#endif
}

__device__ __forceinline__ void mma_f16_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d[0]));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d[1]));
  float acc[4] = {f0.x, f0.y, f1.x, f1.y};
  mma_f16(acc, a, b0, b1);
  const __half2 h0 = __floats2half2_rn(acc[0], acc[1]);
  const __half2 h1 = __floats2half2_rn(acc[2], acc[3]);
  d[0] = *reinterpret_cast<const std::uint32_t*>(&h0);
  d[1] = *reinterpret_cast<const std::uint32_t*>(&h1);
}

__device__ __forceinline__ void mma_f16_f16_x2(std::uint32_t (&d0)[2], std::uint32_t (&d1)[2],
                                               const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1,
                                               std::uint32_t b2, std::uint32_t b3) {
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
  const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
  const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
  float f0[4] = {a0.x, a0.y, a1.x, a1.y};
  float f1[4] = {c0.x, c0.y, c1.x, c1.y};
  mma_f16_x2(f0, f1, a, b0, b1, b2, b3);
  const __half2 h00 = __floats2half2_rn(f0[0], f0[1]);
  const __half2 h01 = __floats2half2_rn(f0[2], f0[3]);
  const __half2 h10 = __floats2half2_rn(f1[0], f1[1]);
  const __half2 h11 = __floats2half2_rn(f1[2], f1[3]);
  d0[0] = *reinterpret_cast<const std::uint32_t*>(&h00);
  d0[1] = *reinterpret_cast<const std::uint32_t*>(&h01);
  d1[0] = *reinterpret_cast<const std::uint32_t*>(&h10);
  d1[1] = *reinterpret_cast<const std::uint32_t*>(&h11);
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[4], b_u32[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = k_hi ? (a_is_bot ? v3 : v2) : (a_is_bot ? v1 : v0);
    const std::uint32_t vb0 = __shfl(b0, sb), vb1 = __shfl(b1, sb);
    b_u32[kk] = k_hi ? vb1 : vb0;
  }
  const rocm_bf16_8 va = *reinterpret_cast<const rocm_bf16_8*>(a_u32);
  const rocm_bf16_8 vb = *reinterpret_cast<const rocm_bf16_8*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r_top[8], r_bot[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r_top[i] = __shfl(vc[i], gid);
    r_bot[i] = __shfl(vc[i], gid + 8);
  }
  d[0] += (t4 == 0) ? r_top[0] : (t4 == 1) ? r_top[2] : (t4 == 2) ? r_top[4] : r_top[6];
  d[1] += (t4 == 0) ? r_top[1] : (t4 == 1) ? r_top[3] : (t4 == 2) ? r_top[5] : r_top[7];
  d[2] += (t4 == 0) ? r_bot[0] : (t4 == 1) ? r_bot[2] : (t4 == 2) ? r_bot[4] : r_bot[6];
  d[3] += (t4 == 0) ? r_bot[1] : (t4 == 1) ? r_bot[3] : (t4 == 2) ? r_bot[5] : r_bot[7];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  const int lane = threadIdx.x & 31;
  const int m_idx = lane & 15;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  std::uint32_t a_u32[8], b_u32[8];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk;
    const int sb = (m_idx & 7) * 4 + kk;
    const std::uint32_t v0 = __shfl(a[0], sa), v1 = __shfl(a[1], sa);
    const std::uint32_t v2 = __shfl(a[2], sa), v3 = __shfl(a[3], sa);
    a_u32[kk] = a_is_bot ? v1 : v0;
    a_u32[kk + 4] = a_is_bot ? v3 : v2;
    b_u32[kk] = __shfl(b0, sb);
    b_u32[kk + 4] = __shfl(b1, sb);
  }
  const rocm_bf16_16 va = *reinterpret_cast<const rocm_bf16_16*>(a_u32);
  const rocm_bf16_16 vb = *reinterpret_cast<const rocm_bf16_16*>(b_u32);
  rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r_top_e[4], r_top_o[4], r_bot_e[4], r_bot_o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r_top_e[i] = __shfl(vc[i], gid);
    r_top_o[i] = __shfl(vc[i], gid + 16);
    r_bot_e[i] = __shfl(vc[i], gid + 8);
    r_bot_o[i] = __shfl(vc[i], gid + 24);
  }
  d[0] += (t4 == 0) ? r_top_e[0] : (t4 == 1) ? r_top_e[1] : (t4 == 2) ? r_top_e[2] : r_top_e[3];
  d[1] += (t4 == 0) ? r_top_o[0] : (t4 == 1) ? r_top_o[1] : (t4 == 2) ? r_top_o[2] : r_top_o[3];
  d[2] += (t4 == 0) ? r_bot_e[0] : (t4 == 1) ? r_bot_e[1] : (t4 == 2) ? r_bot_e[2] : r_bot_e[3];
  d[3] += (t4 == 0) ? r_bot_o[0] : (t4 == 1) ? r_bot_o[1] : (t4 == 2) ? r_bot_o[2] : r_bot_o[3];
#else
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk;
    const int lb0 = (2 * t4) * 4 + kk;
    const int lb1 = (2 * t4 + 1) * 4 + kk;
    const std::uint32_t ra0 = __shfl_sync(0xffffffffu, a[0], la);
    const std::uint32_t ra1 = __shfl_sync(0xffffffffu, a[1], la);
    const std::uint32_t ra2 = __shfl_sync(0xffffffffu, a[2], la);
    const std::uint32_t ra3 = __shfl_sync(0xffffffffu, a[3], la);
    const std::uint32_t rb0_0 = __shfl_sync(0xffffffffu, b0, lb0);
    const std::uint32_t rb1_0 = __shfl_sync(0xffffffffu, b1, lb0);
    const std::uint32_t rb0_1 = __shfl_sync(0xffffffffu, b0, lb1);
    const std::uint32_t rb1_1 = __shfl_sync(0xffffffffu, b1, lb1);
    d[0] += rocm_dp2_bf16(ra0, rb0_0) + rocm_dp2_bf16(ra2, rb1_0);
    d[1] += rocm_dp2_bf16(ra0, rb0_1) + rocm_dp2_bf16(ra2, rb1_1);
    d[2] += rocm_dp2_bf16(ra1, rb0_0) + rocm_dp2_bf16(ra3, rb1_0);
    d[3] += rocm_dp2_bf16(ra1, rb0_1) + rocm_dp2_bf16(ra3, rb1_1);
  }
#endif
}

__device__ __forceinline__ void mma_e4m3_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  __trap();
}

__device__ __forceinline__ float ex2(float x) { return exp2f(x); }

__device__ __forceinline__ std::uint32_t pack_u8(float a, float b, float c, float d) {
  auto clamp_u8 = [](float x) -> std::uint32_t {
    int v = __float2int_rn(x);
    v = v < 0 ? 0 : (v > 255 ? 255 : v);
    return static_cast<std::uint32_t>(v);
  };
  return clamp_u8(a) | (clamp_u8(b) << 8) | (clamp_u8(c) << 16) | (clamp_u8(d) << 24);
}

__device__ __forceinline__ std::uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint16_t pack_e4m3x2(float a, float b) {
  (void)a;
  (void)b;
  __trap();
  return 0u;
}

__device__ __forceinline__ std::uint32_t pack_e4m3(float a, float b, float c, float d) {
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
  return 0u;
}

#else
__device__ __forceinline__ std::uint32_t to_smem(const void* p) {
  return tela::kernels::smem_addr(p);
}

using tela::l2::cp_async16;

template <tela::l2::Evict E>
__device__ __forceinline__ void cp_async16_evict(std::uint32_t dst, const void* src, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (tela::l2::k_hinted<E>) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol)
                 : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  }
#else
  (void)pol;
  cp_async16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async16_z(std::uint32_t dst, const void* src, int src_bytes) {
  tela::kernels::cp_async16(dst, src, src_bytes);
}

__device__ __forceinline__ void cp_commit() { tela::kernels::cp_async_commit(); }

template <int N>
__device__ __forceinline__ void cp_wait() {
  tela::kernels::cp_async_wait<N>();
}

__device__ __forceinline__ void ldsm2(std::uint32_t (&r)[2], std::uint32_t addr) {
  tela::kernels::ldmatrix_x2(r, addr);
}

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], std::uint32_t addr) {
  tela::kernels::ldmatrix_x4(r, addr);
}

__device__ __forceinline__ void ldsm4_t(std::uint32_t (&r)[4], std::uint32_t addr) {
  tela::kernels::ldmatrix_x4_trans(r, addr);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  tela::kernels::mma_m16n8k32_s8(d, a, b0, b1);
}

__device__ __forceinline__ void mma_s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                           std::uint32_t b1) {
  tela::kernels::mma_m16n8k32_s8_sat(d, a, b0, b1);
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_u8s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  tela::kernels::mma_m16n8k16_f16(d, a, b0, b1);
}

__device__ __forceinline__ void mma_f16_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  tela::kernels::mma_m16n8k16_bf16(d, a, b0, b1);
}

__device__ __forceinline__ void mma_e4m3_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint32_t pack_u8(float a, float b, float c, float d) {
  std::uint32_t qa, qb, qc, qd, hi, packed;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qa) : "f"(a));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qb) : "f"(b));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qc) : "f"(c));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qd) : "f"(d));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(hi) : "r"(qd), "r"(qc));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(qb), "r"(qa), "r"(hi));
  return packed;
}

__device__ __forceinline__ std::uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint16_t pack_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
  std::uint16_t lo;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  return lo;
#else
  (void)a;
  (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e4m3(float a, float b, float c, float d) {
#if __CUDA_ARCH__ >= 890
  const std::uint16_t lo = pack_e4m3x2(a, b);
  const std::uint16_t hi = pack_e4m3x2(c, d);
  return std::uint32_t(lo) | (std::uint32_t(hi) << 16);
#else
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
  return 0u;
#endif
}
#endif

// XOR swizzle of 16-byte chunks: 8-row bank-conflict-free layout for >=128-byte rows.
__device__ __forceinline__ std::uint32_t swizzle_xor8(int r, int c, int row_bytes) {
  return static_cast<std::uint32_t>(r * row_bytes + ((c ^ (r & 7)) << 4));
}

// XOR swizzle of 16-byte chunks for 64-byte rows (4 chunks/row; pairs of rows span 128B lines).
__device__ __forceinline__ std::uint32_t swizzle64(int r, int c) {
  return static_cast<std::uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

template <int N>
__device__ __forceinline__ void flush_f16(std::uint32_t (&o16)[N][2], float (&o)[N][4]) {
#pragma unroll
  for (int nt = 0; nt < N; ++nt) {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][0]));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][1]));
    o[nt][0] += p0.x, o[nt][1] += p0.y, o[nt][2] += p1.x, o[nt][3] += p1.y;
    o16[nt][0] = 0u, o16[nt][1] = 0u;
  }
}

template <int OutTiles>
__device__ __forceinline__ void rescale_o16(bool up0, bool up1, float top0, float top1, float (&m)[2], float (&l)[2],
                                            std::uint32_t (&o16)[OutTiles][2]) {
  // m16n8k32 quads share a query row across 4 lanes; OR-reduce partial-l overflow to keep m/l/o16 locked.
  unsigned over = (l[0] > 4096.f ? 1u : 0u) | (l[1] > 4096.f ? 2u : 0u);
  over |= __shfl_xor_sync(0xffffffffu, over, 1);
  over |= __shfl_xor_sync(0xffffffffu, over, 2);
  const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
  if (__any_sync(0xffffffffu, up0 || up1 || over0 || over1)) {
    const float a0 = up0 ? ex2(m[0] - top0) : (over0 ? 0.25f : 1.f);
    const float a1 = up1 ? ex2(m[1] - top1) : (over1 ? 0.25f : 1.f);
    m[0] = up0 ? top0 : (over0 ? m[0] + 2.0f : m[0]);
    m[1] = up1 ? top1 : (over1 ? m[1] + 2.0f : m[1]);
    l[0] *= a0;
    l[1] *= a1;
    const __half2 h0 = __float2half2_rn(a0), h1 = __float2half2_rn(a1);
#pragma unroll
    for (int nt = 0; nt < OutTiles; ++nt) {
      *reinterpret_cast<__half2*>(&o16[nt][0]) = __hmul2(*reinterpret_cast<__half2*>(&o16[nt][0]), h0);
      *reinterpret_cast<__half2*>(&o16[nt][1]) = __hmul2(*reinterpret_cast<__half2*>(&o16[nt][1]), h1);
    }
  }
}

template <bool ClampDen, bool AddMean, class ScaleFn>
__device__ __forceinline__ void store_dense_output(const float (&o)[16][4], float (&l)[2], int row0, int gid, int t4,
                                                   int h, int rows, int queries, int out_heads, const std::int32_t* order,
                                                   __nv_bfloat16* out, ScaleFn v_scale2, const float* v_mean = nullptr) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row0 + gid + 8 * rr, e = r < rows ? (order ? order[std::size_t(h) * rows + r] : r) : -1;
    if (e < 0 || e >= queries) continue;
    const float inv = ClampDen ? (1.f / fmaxf(l[rr], 1e-30f)) : (1.f / l[rr]);
    __nv_bfloat16* dst = out + std::size_t(e) * (out_heads * 128) + h * 128 + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = nt * 8 + 2 * t4;
      const float2 vs = v_scale2(d);
      float y0 = o[nt][2 * rr] * inv * vs.x;
      float y1 = o[nt][2 * rr + 1] * inv * vs.y;
      if constexpr (AddMean) {
        const float2 vm = *reinterpret_cast<const float2*>(v_mean + h * 128 + d);
        y0 += vm.x;
        y1 += vm.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

__device__ __forceinline__ void accumulate_pv_fp8(const float (&p)[8][4], std::uint32_t v, int lane,
                                                  std::uint32_t (&o16)[16][2]) {
  std::uint32_t a[2][4];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int n = 4 * kk;
    a[kk][0] = pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
    a[kk][1] = pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
    a[kk][2] = pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
    a[kk][3] = pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
  }
  const std::uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
  std::uint32_t b0[4], b1[4];
  ldsm4(b0, v0);
#pragma unroll
  for (int np = 0; np < 8; ++np) {
    const int nt0 = 2 * np, nt1 = nt0 + 1;
    ldsm4(b1, v0 + std::uint32_t(nt1 * 8 * 64));
    mma_e4m3_f16(o16[nt0], a[0], b0[0], b0[1]);
    mma_e4m3_f16(o16[nt1], a[0], b1[0], b1[1]);
    mma_e4m3_f16(o16[nt0], a[1], b0[2], b0[3]);
    if (np + 1 < 8) ldsm4(b0, v0 + std::uint32_t((nt0 + 2) * 8 * 64));
    mma_e4m3_f16(o16[nt1], a[1], b1[2], b1[3]);
  }
}

template <int o_ntiles>
__device__ __forceinline__ void online_softmax_rescale(const float (&s)[8][4], float scale_log2, float (&m)[2],
                                                       float (&l)[2], float (&o)[o_ntiles][4]) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    top[r] *= scale_log2;
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
      m[r] = up[r] ? top[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < o_ntiles; ++nt) {
        o[nt][2 * r] *= alpha;
        o[nt][2 * r + 1] *= alpha;
      }
    }
  }
}

template <auto Pack2>
__device__ __forceinline__ void pack_p_chunk(const float (&s)[8][4], int kk, float scale_log2, float ref0, float ref1,
                                             float (&sum)[2], std::uint32_t (&pa)[4]) {
  const int n0 = 2 * kk, n1 = n0 + 1;
  const float p00 = ex2(fmaf(s[n0][0], scale_log2, ref0));
  const float p01 = ex2(fmaf(s[n0][1], scale_log2, ref0));
  const float p02 = ex2(fmaf(s[n0][2], scale_log2, ref1));
  const float p03 = ex2(fmaf(s[n0][3], scale_log2, ref1));
  const float p10 = ex2(fmaf(s[n1][0], scale_log2, ref0));
  const float p11 = ex2(fmaf(s[n1][1], scale_log2, ref0));
  const float p12 = ex2(fmaf(s[n1][2], scale_log2, ref1));
  const float p13 = ex2(fmaf(s[n1][3], scale_log2, ref1));
  sum[0] += p00 + p01;
  sum[0] += p10 + p11;
  sum[1] += p02 + p03;
  sum[1] += p12 + p13;
  pa[0] = Pack2(p00, p01);
  pa[1] = Pack2(p02, p03);
  pa[2] = Pack2(p10, p11);
  pa[3] = Pack2(p12, p13);
}

inline constexpr float k_i2f_bias = 12582912.f;

__device__ __forceinline__ float s32_to_f32_biased(int x) {
  return __int_as_float(int(unsigned(x) + 0x4B400000u));
}

using tela::kernels::configure_smem;
using tela::kernels::device_cc;
using tela::kernels::device_has_fp4;
using tela::kernels::device_has_fp8;
using tela::kernels::device_sm_count;
using tela::kernels::device_smem_per_block_optin;

inline int wave_split(int base_ctas, int k_tiles, int sms, int ctas_per_sm, int max_splits, int min_tiles_per_split) {
  if (base_ctas <= 0 || sms <= 0 || ctas_per_sm <= 0 || max_splits <= 1) return 1;
  const int cap = sms * ctas_per_sm;
  const int max_by_k = k_tiles / (min_tiles_per_split > 0 ? min_tiles_per_split : 1);
  const int limit = max_splits < max_by_k ? max_splits : max_by_k;
  if (limit <= 1) return 1;
  auto score = [&](int sp) {
    const int ctas = base_ctas * sp;
    const int waves = (ctas + cap - 1) / cap;
    const float eff = float(ctas) / float(waves * cap);
    return eff - 0.015f * float(sp - 1);
  };
  int best = 1;
  float best_score = score(1);
  if (best_score >= 0.92f) return 1;
  for (int sp = 2; sp <= limit; ++sp) {
    const float sc = score(sp);
    if (sc > best_score + 0.04f) {
      best_score = sc;
      best = sp;
    }
  }
  return best;
}

}
