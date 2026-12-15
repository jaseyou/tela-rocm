#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/linear/nvfp4_format.h"

#include <cute/arch/mma_sm120.hpp>

#include <cstdint>

namespace tela::attn::fp4 {

inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_ue4m3_max = 448.0f;
inline constexpr float k_s2_denom = 4.0f * k_ue4m3_max;
inline constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
inline constexpr int k_row_bytes = 64;
inline constexpr int k_vt_row_bytes = 32;

// Self-inverse 6-bit permutation matching Q*K^T m16n8 output slots to P*V m16n8k64 A registers without shuffles.
__host__ __device__ constexpr int slot_fp4(int k) {
  return (((k >> 5) << 2) | ((k >> 1) & 3)) * 8 + (((k >> 3) & 3) << 1) + (k & 1);
}

// XOR swizzle of 16-byte chunks for 32-byte rows (2 chunks/row; 4 rows span 128B).
__device__ __forceinline__ std::uint32_t swizzle32(int r, int c) {
  return static_cast<std::uint32_t>(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}

// SM120 m16n8k64 scale_vec::4X (tidA=0, tidB=0): A row = (lane>>2) + (lane&1)*8, B row = lane>>2.
__device__ __forceinline__ int sf_a_row(int lane) { return (lane >> 2) + (lane & 1) * 8; }
__device__ __forceinline__ int sf_b_row(int lane) { return lane >> 2; }

__device__ __forceinline__ void mma_nvfp4(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                          std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  using MmaAtom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float,
                                                                cute::float_ue4m3_t, 16>;
  MmaAtom::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3], sfa, sfb);
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  (void)sfa;
  (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ std::uint16_t pack_e2m1x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint16_t out;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "mov.b16 %0, {b0, b1};\n"
      "}\n"
      : "=h"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
  return out;
#else
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e2m1x8(float f0, float f1, float f2, float f3, float f4, float f5,
                                                     float f6, float f7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t out;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
#else
  (void)f0;
  (void)f1;
  (void)f2;
  (void)f3;
  (void)f4;
  (void)f5;
  (void)f6;
  (void)f7;
  __trap();
  return 0u;
#endif
}

using linear::nvfp4::decode_ue4m3;
using linear::nvfp4::encode_ue4m3;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void decode_e2m1x4(std::uint16_t w, float (&out)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t h0, h1;
  asm("{\n"
      ".reg .b8 b0, b1;\n"
      "mov.b16 {b0, b1}, %2;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "}\n"
      : "=r"(h0), "=r"(h1)
      : "h"(w));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  out[0] = f0.x, out[1] = f0.y, out[2] = f1.x, out[3] = f1.y;
#else
  out[0] = linear::nvfp4::decode_e2m1(w & 0xFu);
  out[1] = linear::nvfp4::decode_e2m1((w >> 4) & 0xFu);
  out[2] = linear::nvfp4::decode_e2m1((w >> 8) & 0xFu);
  out[3] = linear::nvfp4::decode_e2m1((w >> 12) & 0xFu);
#endif
}

__device__ __forceinline__ void unrotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int col = 4 * lane + i;
    const float v = x[i] * 0.08838834764831845f;
    x[i] = ((col < 64 ? lo >> col : hi >> (col - 64)) & 1) ? -v : v;
  }
}

__device__ __forceinline__ std::uint16_t quantize_row_128(const float (&x)[4], float s2, std::uint32_t& sf0_out,
                                                          std::uint32_t& sf1_out) {
  float bmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
  const float inv_s2 = s2 > 0.f ? rcp_approx(s2) : 0.f;
  const std::uint8_t sf6 = encode_ue4m3(bmax * (inv_s2 * (1.f / 6.0f)));
  const std::uint8_t sf4 = encode_ue4m3(bmax * (inv_s2 * (1.f / 4.0f)));
  const float eff6 = decode_ue4m3(sf6) * s2;
  const float inv6 = eff6 > 0.f ? rcp_approx(eff6) : 0.f;
  std::uint16_t q_best = pack_e2m1x4(x[0] * inv6, x[1] * inv6, x[2] * inv6, x[3] * inv6);
  std::uint8_t sf_best = sf6;
  if (sf4 != sf6) {
    const float eff4 = decode_ue4m3(sf4) * s2;
    const float inv4 = eff4 > 0.f ? rcp_approx(eff4) : 0.f;
    const std::uint16_t q4 = pack_e2m1x4(x[0] * inv4, x[1] * inv4, x[2] * inv4, x[3] * inv4);
    float d6[4], d4[4];
    decode_e2m1x4(q_best, d6);
    decode_e2m1x4(q4, d4);
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float r6 = fmaf(d6[i], eff6, -x[i]);
      const float r4 = fmaf(d4[i], eff4, -x[i]);
      e6 = fmaf(r6, r6, e6);
      e4 = fmaf(r4, r4, e4);
    }
    e6 += __shfl_xor_sync(0xffffffffu, e6, 1);
    e6 += __shfl_xor_sync(0xffffffffu, e6, 2);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 1);
    e4 += __shfl_xor_sync(0xffffffffu, e4, 2);
    if (e4 < e6) {
      q_best = q4;
      sf_best = sf4;
    }
  }
  const std::uint32_t s0 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 0);
  const std::uint32_t s1 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 4);
  const std::uint32_t s2b = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 8);
  const std::uint32_t s3 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 12);
  const std::uint32_t s4 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 16);
  const std::uint32_t s5 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 20);
  const std::uint32_t s6 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 24);
  const std::uint32_t s7 = __shfl_sync(0xffffffffu, std::uint32_t(sf_best), 28);
  sf0_out = s0 | (s1 << 8) | (s2b << 16) | (s3 << 24);
  sf1_out = s4 | (s5 << 8) | (s6 << 16) | (s7 << 24);
  return q_best;
}

__device__ __forceinline__ void store_row_64(std::uint8_t* dst, std::uint16_t q4, int lane) {
  const std::uint32_t w0 =
      std::uint32_t(q4) | (std::uint32_t(__shfl_xor_sync(0xffffffffu, std::uint32_t(q4), 1)) << 16);
  const std::uint32_t w1 = __shfl_xor_sync(0xffffffffu, w0, 2);
  const std::uint32_t w2 = __shfl_xor_sync(0xffffffffu, w0, 4);
  const std::uint32_t w3 = __shfl_xor_sync(0xffffffffu, w1, 4);
  if ((lane & 7) == 0) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    l2::st16<l2::Evict::first>(dst + 2 * lane, make_uint4(w0, w1, w2, w3), pol);
  }
}

__device__ __forceinline__ std::uint32_t pack_sfa_p(std::uint8_t sf0_lo, std::uint8_t sf0_hi, std::uint8_t sf1_lo,
                                                    std::uint8_t sf1_hi, int lane) {
  const int t4 = lane & 3;
  const std::uint32_t my_lo = (t4 & 1) ? std::uint32_t(sf1_lo) : std::uint32_t(sf0_lo);
  const std::uint32_t my_hi = (t4 & 1) ? std::uint32_t(sf1_hi) : std::uint32_t(sf0_hi);
  const std::uint32_t ot_lo = __shfl_xor_sync(0xffffffffu, my_lo, 2);
  const std::uint32_t ot_hi = __shfl_xor_sync(0xffffffffu, my_hi, 2);
  const std::uint32_t b0 = (t4 & 2) ? ot_lo : my_lo;
  const std::uint32_t b1 = (t4 & 2) ? my_lo : ot_lo;
  const std::uint32_t b2 = (t4 & 2) ? ot_hi : my_hi;
  const std::uint32_t b3 = (t4 & 2) ? my_hi : ot_hi;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void accumulate_pv_fp4(const std::uint32_t (&a)[4], std::uint32_t (&vb)[2][4],
                                                  std::uint32_t v_base, std::uint32_t v_off0,
                                                  const std::uint32_t* vsf, std::uint8_t sf0_lo, std::uint8_t sf0_hi,
                                                  std::uint8_t sf1_lo, std::uint8_t sf1_hi, int lane,
                                                  float (&o)[16][4]) {
  const std::uint32_t sfa_p = pack_sfa_p(sf0_lo, sf0_hi, sf1_lo, sf1_hi, lane);

  const int sfb_l = sf_b_row(lane);
#pragma unroll
  for (int ni2 = 0; ni2 < 8; ++ni2) {
    const int cur = ni2 & 1;
    if (ni2 + 1 < 8) ptx::ldsm4(vb[cur ^ 1], v_base + v_off0 + std::uint32_t((ni2 + 1) * 16 * k_vt_row_bytes));
    const std::uint32_t sfb0 = vsf[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1 = vsf[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(o[2 * ni2], a, vb[cur][0], vb[cur][1], sfa_p, sfb0);
    mma_nvfp4(o[2 * ni2 + 1], a, vb[cur][2], vb[cur][3], sfa_p, sfb1);
  }
}

__device__ __forceinline__ void unpack_row_128(const std::uint8_t* codes, std::uint32_t sf0, std::uint32_t sf1,
                                               float s2, int lane, float (&out)[4]) {
  const std::uint16_t w = *reinterpret_cast<const std::uint16_t*>(codes + 2 * lane);
  const int blk = lane >> 2;
  const std::uint8_t sf = static_cast<std::uint8_t>(((blk < 4 ? sf0 : sf1) >> ((blk & 3) * 8)) & 0xFFu);
  const float eff = decode_ue4m3(sf) * s2;
  decode_e2m1x4(w, out);
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] *= eff;
}

}
