#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::kernels {

#if defined(TELA_ROCM)

using _rocm_lds_u8_p = __attribute__((address_space(3))) std::uint8_t*;
using _rocm_lds_u16_p = __attribute__((address_space(3))) std::uint16_t*;
using _rocm_lds_u32_p = __attribute__((address_space(3))) std::uint32_t*;
using _rocm_lds_void_cp = const __attribute__((address_space(3))) void*;

using _rocm_half8 = _Float16 __attribute__((ext_vector_type(8)));
using _rocm_half16 = _Float16 __attribute__((ext_vector_type(16)));
using _rocm_bf16_8 = short __attribute__((ext_vector_type(8)));
using _rocm_bf16_16 = short __attribute__((ext_vector_type(16)));
using _rocm_float8 = float __attribute__((ext_vector_type(8)));
using _rocm_int8v = int __attribute__((ext_vector_type(8)));
using _rocm_int2v = int __attribute__((ext_vector_type(2)));
using _rocm_int4v = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  auto lp = (_rocm_lds_void_cp)ptr;
  return static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(lp));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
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
  const _rocm_bf16_8 va = *reinterpret_cast<const _rocm_bf16_8*>(a_u32);
  const _rocm_bf16_8 vb = *reinterpret_cast<const _rocm_bf16_8*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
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
  const _rocm_bf16_16 va = *reinterpret_cast<const _rocm_bf16_16*>(a_u32);
  const _rocm_bf16_16 vb = *reinterpret_cast<const _rocm_bf16_16*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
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
  auto dp2 = [](uint32_t x, uint32_t y) {
    const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y));
    return fmaf(fx.x, fy.x, fx.y * fy.y);
  };
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk, lb0 = (2 * t4) * 4 + kk, lb1 = (2 * t4 + 1) * 4 + kk;
    const uint32_t ra0 = __shfl(a[0], la), ra1 = __shfl(a[1], la), ra2 = __shfl(a[2], la), ra3 = __shfl(a[3], la);
    const uint32_t rb0_0 = __shfl(b0, lb0), rb1_0 = __shfl(b1, lb0), rb0_1 = __shfl(b0, lb1), rb1_1 = __shfl(b1, lb1);
    d[0] += dp2(ra0, rb0_0) + dp2(ra2, rb1_0);
    d[1] += dp2(ra0, rb0_1) + dp2(ra2, rb1_1);
    d[2] += dp2(ra1, rb0_0) + dp2(ra3, rb1_0);
    d[3] += dp2(ra1, rb0_1) + dp2(ra3, rb1_1);
  }
#endif
}

// 成对 16x16x16 BF16 MMA：单条硬件 v_wmma 同时计算 d0（0..7 列）与 d1（8..15 列）
__device__ __forceinline__ void mma_m16n8k16_bf16_x2(float (&d0)[4], float (&d1)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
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
  const _rocm_bf16_8 va = *reinterpret_cast<const _rocm_bf16_8*>(a_u32);
  const _rocm_bf16_8 vb = *reinterpret_cast<const _rocm_bf16_8*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, va, vc);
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
  const _rocm_bf16_16 va = *reinterpret_cast<const _rocm_bf16_16*>(a_u32);
  const _rocm_bf16_16 vb = *reinterpret_cast<const _rocm_bf16_16*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vb, va, vc);
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  float r0t_e[4], r0t_o[4], r0b_e[4], r0b_o[4];
  float r1t_e[4], r1t_o[4], r1b_e[4], r1b_o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r0t_e[i] = __shfl(vc[i], gid);       r0t_o[i] = __shfl(vc[i], gid + 16);
    r0b_e[i] = __shfl(vc[i], gid + 8);   r0b_o[i] = __shfl(vc[i], gid + 24);
    r1t_e[i] = __shfl(vc[i + 4], gid);   r1t_o[i] = __shfl(vc[i + 4], gid + 16);
    r1b_e[i] = __shfl(vc[i + 4], gid + 8); r1b_o[i] = __shfl(vc[i + 4], gid + 24);
  }
  d0[0] += (t4 == 0) ? r0t_e[0] : (t4 == 1) ? r0t_e[1] : (t4 == 2) ? r0t_e[2] : r0t_e[3];
  d0[1] += (t4 == 0) ? r0t_o[0] : (t4 == 1) ? r0t_o[1] : (t4 == 2) ? r0t_o[2] : r0t_o[3];
  d0[2] += (t4 == 0) ? r0b_e[0] : (t4 == 1) ? r0b_e[1] : (t4 == 2) ? r0b_e[2] : r0b_e[3];
  d0[3] += (t4 == 0) ? r0b_o[0] : (t4 == 1) ? r0b_o[1] : (t4 == 2) ? r0b_o[2] : r0b_o[3];
  d1[0] += (t4 == 0) ? r1t_e[0] : (t4 == 1) ? r1t_e[1] : (t4 == 2) ? r1t_e[2] : r1t_e[3];
  d1[1] += (t4 == 0) ? r1t_o[0] : (t4 == 1) ? r1t_o[1] : (t4 == 2) ? r1t_o[2] : r1t_o[3];
  d1[2] += (t4 == 0) ? r1b_e[0] : (t4 == 1) ? r1b_e[1] : (t4 == 2) ? r1b_e[2] : r1b_e[3];
  d1[3] += (t4 == 0) ? r1b_o[0] : (t4 == 1) ? r1b_o[1] : (t4 == 2) ? r1b_o[2] : r1b_o[3];
#else
  mma_m16n8k16_bf16(d0, a, b0, b1);
  mma_m16n8k16_bf16(d1, a, b2, b3);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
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
  const _rocm_half8 va = *reinterpret_cast<const _rocm_half8*>(a_u32);
  const _rocm_half8 vb = *reinterpret_cast<const _rocm_half8*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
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
  const _rocm_half16 va = *reinterpret_cast<const _rocm_half16*>(a_u32);
  const _rocm_half16 vb = *reinterpret_cast<const _rocm_half16*>(b_u32);
  _rocm_float8 vc = {0, 0, 0, 0, 0, 0, 0, 0};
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
  auto dp2 = [](uint32_t x, uint32_t y) {
    const float2 fx = __half22float2(*reinterpret_cast<const __half2*>(&x));
    const float2 fy = __half22float2(*reinterpret_cast<const __half2*>(&y));
    return fmaf(fx.x, fy.x, fx.y * fy.y);
  };
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk, lb0 = (2 * t4) * 4 + kk, lb1 = (2 * t4 + 1) * 4 + kk;
    const uint32_t ra0 = __shfl(a[0], la), ra1 = __shfl(a[1], la), ra2 = __shfl(a[2], la), ra3 = __shfl(a[3], la);
    const uint32_t rb0_0 = __shfl(b0, lb0), rb1_0 = __shfl(b1, lb0), rb0_1 = __shfl(b0, lb1), rb1_1 = __shfl(b1, lb1);
    d[0] += dp2(ra0, rb0_0) + dp2(ra2, rb1_0);
    d[1] += dp2(ra0, rb0_1) + dp2(ra2, rb1_1);
    d[2] += dp2(ra1, rb0_0) + dp2(ra3, rb1_0);
    d[3] += dp2(ra1, rb0_1) + dp2(ra3, rb1_1);
  }
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const int lane = threadIdx.x & 31, m_idx = lane & 15, k_hi = lane >> 4;
  const int a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  const int s0 = a_row_gid * 4 + k_hi * 2, s1 = s0 + 1;
  const int bs0 = (m_idx & 7) * 4 + k_hi * 2, bs1 = bs0 + 1;
  _rocm_int2v va0, vb0, va1, vb1;
  {
    const uint32_t t0 = __shfl(a[0], s0), t1 = __shfl(a[1], s0), u0 = __shfl(a[0], s1), u1 = __shfl(a[1], s1);
    va0[0] = static_cast<int>(a_is_bot ? t1 : t0);
    va0[1] = static_cast<int>(a_is_bot ? u1 : u0);
    vb0[0] = static_cast<int>(__shfl(b0, bs0));
    vb0[1] = static_cast<int>(__shfl(b0, bs1));
  }
  _rocm_int8v vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb0, true, va0, vc, false);
  {
    const uint32_t t0 = __shfl(a[2], s0), t1 = __shfl(a[3], s0), u0 = __shfl(a[2], s1), u1 = __shfl(a[3], s1);
    va1[0] = static_cast<int>(a_is_bot ? t1 : t0);
    va1[1] = static_cast<int>(a_is_bot ? u1 : u0);
    vb1[0] = static_cast<int>(__shfl(b1, bs0));
    vb1[1] = static_cast<int>(__shfl(b1, bs1));
  }
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb1, true, va1, vc, false);
  const int gid = lane >> 2, t4 = lane & 3;
  int r_top[8], r_bot[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { r_top[i] = __shfl(vc[i], gid); r_bot[i] = __shfl(vc[i], gid + 8); }
  d[0] += (t4 == 0) ? r_top[0] : (t4 == 1) ? r_top[2] : (t4 == 2) ? r_top[4] : r_top[6];
  d[1] += (t4 == 0) ? r_top[1] : (t4 == 1) ? r_top[3] : (t4 == 2) ? r_top[5] : r_top[7];
  d[2] += (t4 == 0) ? r_bot[0] : (t4 == 1) ? r_bot[2] : (t4 == 2) ? r_bot[4] : r_bot[6];
  d[3] += (t4 == 0) ? r_bot[1] : (t4 == 1) ? r_bot[3] : (t4 == 2) ? r_bot[5] : r_bot[7];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  const int lane = threadIdx.x & 31, m_idx = lane & 15, a_row_gid = m_idx & 7;
  const bool a_is_bot = (m_idx >= 8);
  _rocm_int4v va0, vb0, va1, vb1;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int sa = a_row_gid * 4 + kk, sb = (m_idx & 7) * 4 + kk;
    const uint32_t t0 = __shfl(a[0], sa), t1 = __shfl(a[1], sa), t2 = __shfl(a[2], sa), t3 = __shfl(a[3], sa);
    va0[kk] = static_cast<int>(a_is_bot ? t1 : t0);
    va1[kk] = static_cast<int>(a_is_bot ? t3 : t2);
    vb0[kk] = static_cast<int>(__shfl(b0, sb));
    vb1[kk] = static_cast<int>(__shfl(b1, sb));
  }
  _rocm_int8v vc = {0, 0, 0, 0, 0, 0, 0, 0};
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb0, true, va0, vc, false);
  vc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb1, true, va1, vc, false);
  const int gid = lane >> 2, t4 = lane & 3;
  int r_top_e[4], r_top_o[4], r_bot_e[4], r_bot_o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r_top_e[i] = __shfl(vc[i], gid); r_top_o[i] = __shfl(vc[i], gid + 16);
    r_bot_e[i] = __shfl(vc[i], gid + 8); r_bot_o[i] = __shfl(vc[i], gid + 24);
  }
  d[0] += (t4 == 0) ? r_top_e[0] : (t4 == 1) ? r_top_e[1] : (t4 == 2) ? r_top_e[2] : r_top_e[3];
  d[1] += (t4 == 0) ? r_top_o[0] : (t4 == 1) ? r_top_o[1] : (t4 == 2) ? r_top_o[2] : r_top_o[3];
  d[2] += (t4 == 0) ? r_bot_e[0] : (t4 == 1) ? r_bot_e[1] : (t4 == 2) ? r_bot_e[2] : r_bot_e[3];
  d[3] += (t4 == 0) ? r_bot_o[0] : (t4 == 1) ? r_bot_o[1] : (t4 == 2) ? r_bot_o[2] : r_bot_o[3];
#else
  auto dp4 = [](uint32_t x, uint32_t y) {
    int32_t s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      s += int(static_cast<int8_t>((x >> (8 * i)) & 0xFFu)) * int(static_cast<int8_t>((y >> (8 * i)) & 0xFFu));
    return s;
  };
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int la = gid * 4 + kk, lb0 = (2 * t4) * 4 + kk, lb1 = (2 * t4 + 1) * 4 + kk;
    const uint32_t ra0 = __shfl(a[0], la), ra1 = __shfl(a[1], la), ra2 = __shfl(a[2], la), ra3 = __shfl(a[3], la);
    const uint32_t rb0_0 = __shfl(b0, lb0), rb1_0 = __shfl(b1, lb0), rb0_1 = __shfl(b0, lb1), rb1_1 = __shfl(b1, lb1);
    d[0] += dp4(ra0, rb0_0) + dp4(ra2, rb1_0);
    d[1] += dp4(ra0, rb0_1) + dp4(ra2, rb1_1);
    d[2] += dp4(ra1, rb0_0) + dp4(ra3, rb1_0);
    d[3] += dp4(ra1, rb0_1) + dp4(ra3, rb1_1);
  }
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_sat(int32_t (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
  mma_m16n8k32_s8(d, a, b0, b1);
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const uint32_t a = __shfl(addr, m * 8 + gid);
    r[m] = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(a))[t4];
  }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t a = __shfl(addr, m * 8 + gid);
    r[m] = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(a))[t4];
  }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  const int lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t a0 = __shfl(addr, m * 8 + 2 * t4);
    const uint32_t a1 = __shfl(addr, m * 8 + 2 * t4 + 1);
    const uint16_t lo = reinterpret_cast<_rocm_lds_u16_p>(static_cast<std::uintptr_t>(a0))[gid];
    const uint16_t hi = reinterpret_cast<_rocm_lds_u16_p>(static_cast<std::uintptr_t>(a1))[gid];
    r[m] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
  if (src_bytes >= 16) {
    const uint4 v = *static_cast<const uint4*>(gmem_src);
    auto* lp = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst));
    lp[0] = v.x; lp[1] = v.y; lp[2] = v.z; lp[3] = v.w;
  } else if (src_bytes <= 0) {
    auto* lp = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst));
    lp[0] = 0u; lp[1] = 0u; lp[2] = 0u; lp[3] = 0u;
  } else {
    auto* d = reinterpret_cast<_rocm_lds_u8_p>(static_cast<std::uintptr_t>(smem_dst));
    const auto* s = static_cast<const uint8_t*>(gmem_src);
#pragma unroll
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : uint8_t(0);
  }
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
  if (src_bytes >= 8) {
    const uint2 v = *static_cast<const uint2*>(gmem_src);
    auto* lp = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst));
    lp[0] = v.x; lp[1] = v.y;
  } else if (src_bytes <= 0) {
    auto* lp = reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst));
    lp[0] = 0u; lp[1] = 0u;
  } else {
    auto* d = reinterpret_cast<_rocm_lds_u8_p>(static_cast<std::uintptr_t>(smem_dst));
    const auto* s = static_cast<const uint8_t*>(gmem_src);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = (i < src_bytes) ? s[i] : uint8_t(0);
  }
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
  cp_async8(smem_addr(smem_dst), gmem_src, 8);
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
  if (src_bytes >= 4) {
    *reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst)) = *static_cast<const uint32_t*>(gmem_src);
  } else if (src_bytes <= 0) {
    *reinterpret_cast<_rocm_lds_u32_p>(static_cast<std::uintptr_t>(smem_dst)) = 0u;
  } else {
    auto* d = reinterpret_cast<_rocm_lds_u8_p>(static_cast<std::uintptr_t>(smem_dst));
    const auto* s = static_cast<const uint8_t*>(gmem_src);
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = (i < src_bytes) ? s[i] : uint8_t(0);
  }
}

__device__ __forceinline__ void cp_async_commit() {}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {}

#else

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t pack_f16x2_scaled(float2 f, float s) {
  const __half2 h = __floats2half2_rn(f.x * s, f.y * s);
  return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  // Turing lacks BF16 MMA; warp-scale operands above 16384 so BF16->FP16 avoids Inf/NaN overflow (>65504).
  const float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[0]));
  const float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[1]));
  const float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[2]));
  const float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[3]));
  const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0));
  const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1));
  float amax_a = fmaxf(fmaxf(fmaxf(fabsf(fa0.x), fabsf(fa0.y)), fmaxf(fabsf(fa1.x), fabsf(fa1.y))),
                       fmaxf(fmaxf(fabsf(fa2.x), fabsf(fa2.y)), fmaxf(fabsf(fa3.x), fabsf(fa3.y))));
  float amax_b = fmaxf(fmaxf(fabsf(fb0.x), fabsf(fb0.y)), fmaxf(fabsf(fb1.x), fabsf(fb1.y)));
  if (__any_sync(0xffffffffu, amax_a > 16384.f || amax_b > 16384.f)) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, mask));
      amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, mask));
    }
    const bool sca = amax_a > 16384.f;
    const bool scb = amax_b > 16384.f;
    const float sa = sca ? (16384.f / amax_a) : 1.f;
    const float sb = scb ? (16384.f / amax_b) : 1.f;
    const float inv_a = sca ? (amax_a * (1.f / 16384.f)) : 1.f;
    const float inv_b = scb ? (amax_b * (1.f / 16384.f)) : 1.f;
    const uint32_t ha[4] = {pack_f16x2_scaled(fa0, sa), pack_f16x2_scaled(fa1, sa),
                            pack_f16x2_scaled(fa2, sa), pack_f16x2_scaled(fa3, sa)};
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k16_f16(t, ha, pack_f16x2_scaled(fb0, sb), pack_f16x2_scaled(fb1, sb));
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = fmaf(t[i] * inv_a, inv_b, d[i]);
    return;
  }
  const uint32_t ha[4] = {pack_f16x2_scaled(fa0, 1.f), pack_f16x2_scaled(fa1, 1.f),
                          pack_f16x2_scaled(fa2, 1.f), pack_f16x2_scaled(fa3, 1.f)};
  mma_m16n8k16_f16(d, ha, pack_f16x2_scaled(fb0, 1.f), pack_f16x2_scaled(fb1, 1.f));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_x2(float (&d0)[4], float (&d1)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
  mma_m16n8k16_bf16(d0, a, b0, b1);
  mma_m16n8k16_bf16(d1, a, b2, b3);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); volatile stops sm_120 fragment hoisting spills.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[2]), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3])
               : "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(d[2]), "+r"(d[3])
               : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8_sat(int32_t (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr)
               : "memory");
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
__device__ __forceinline__ uint32_t load_u32_partial(const void* gmem_src, int off, int src_bytes) {
  const auto* s = static_cast<const uint8_t*>(gmem_src);
  uint32_t w = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (off + i < src_bytes) w |= static_cast<uint32_t>(s[off + i]) << (i * 8);
  }
  return w;
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_dst), "l"(gmem_src) : "memory");
#else
  const uint4 v = *static_cast<const uint4*>(gmem_src);
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
  cp_async16(smem_addr(smem_dst), gmem_src);
}

__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (src_bytes >= 16) {
    v = *static_cast<const uint4*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint4(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes),
                   load_u32_partial(gmem_src, 8, src_bytes), load_u32_partial(gmem_src, 12, src_bytes));
  }
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes) {
  cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async4(uint32_t smem_dst, const void* gmem_src, int src_bytes = 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint32_t v = 0u;
  if (src_bytes >= 4) v = *static_cast<const uint32_t*>(gmem_src);
  else if (src_bytes > 0) v = load_u32_partial(gmem_src, 0, src_bytes);
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_dst), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(uint32_t smem_dst, const void* gmem_src, int src_bytes = 8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
               : "memory");
#else
  uint2 v = make_uint2(0u, 0u);
  if (src_bytes >= 8) {
    v = *static_cast<const uint2*>(gmem_src);
  } else if (src_bytes > 0) {
    v = make_uint2(load_u32_partial(gmem_src, 0, src_bytes), load_u32_partial(gmem_src, 4, src_bytes));
  }
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(smem_dst), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
               :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
               : "memory");
#else
  *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
#endif
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
#endif
}

#endif  // TELA_ROCM

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace tela::kernels
