#pragma once

#include "core/cast.cuh"

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#define TELA_NVFP4_HD __host__ __device__ __forceinline__
#else
#define TELA_NVFP4_HD inline
#endif

#if defined(__CUDA_ARCH__)
#define TELA_NVFP4_UNROLL _Pragma("unroll")
#else
#define TELA_NVFP4_UNROLL
#endif

namespace tela::linear::nvfp4 {

inline constexpr int k_block_elems = 16;
inline constexpr int k_mxfp8_block = 32;
inline constexpr int k_mma_k = 64;
inline constexpr int k_default_rank = 32;
inline constexpr int k_max_rank = 64;
inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_ue4m3_max = 448.0f;
inline constexpr float k_scale_min = 1e-12f;
inline constexpr float k_smooth_min = 0.125f;
inline constexpr float k_smooth_max = 16.0f;
inline constexpr float k_hsvd_tikhonov_lambda = 0.01f;
inline constexpr int k_hsvd_iters = 2;
inline constexpr const char* k_calib_name_v2 = "hsvd_nvfp4_r32_v3";
inline constexpr const char* k_calib_cache_tag_h0 = "h3_nvfp4_hsvd_r32_v3|hadamard=none|";
inline constexpr const char* k_calib_cache_tag_h16 = "h3_nvfp4_hsvd_r32_v3|hadamard=16|";
inline constexpr const char* k_calib_cache_tag = k_calib_cache_tag_h0;

constexpr const char* calib_cache_tag(int hadamard) {
  return hadamard == k_block_elems ? k_calib_cache_tag_h16 : k_calib_cache_tag_h0;
}

TELA_NVFP4_HD float global_scale_from_amax(float amax) {
  if (!(amax > 0.0f)) return 1.0f;
  const float raw = amax / (k_e2m1_max * k_ue4m3_max);
  return raw > k_scale_min ? raw : k_scale_min;
}

TELA_NVFP4_HD std::uint32_t float_to_bits(float x) { return ::tela::f32_to_bits(x); }

TELA_NVFP4_HD float bits_to_float(std::uint32_t u) { return ::tela::bits_to_f32(u); }

TELA_NVFP4_HD float decode_e2m1(std::uint8_t code) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(code) & 0x8u) << 28;
  const std::uint32_t mag = static_cast<std::uint32_t>(code) & 0x7u;
  const std::uint32_t exp = mag >> 1;
  const std::uint32_t mant = mag & 1u;
  const std::uint32_t bits =
      exp == 0u ? (mant ? 0x3f000000u : 0u) : (((exp + 126u) << 23) | (mant << 22));
  return bits_to_float(sign | bits);
}

TELA_NVFP4_HD std::uint8_t encode_e2m1(float x) {
  const std::uint32_t bits = float_to_bits(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 28) & 0x8u);
  const float a = bits_to_float(bits & 0x7fffffffu);
  if (!(a >= 0.0f)) return sign;
  std::uint8_t mag = 7u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  return static_cast<std::uint8_t>(sign | mag);
}

TELA_NVFP4_HD std::uint8_t pack_e2m1_pair(std::uint8_t lo, std::uint8_t hi) {
  return static_cast<std::uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
}

TELA_NVFP4_HD std::uint8_t unpack_e2m1_lo(std::uint8_t byte) { return static_cast<std::uint8_t>(byte & 0xFu); }

TELA_NVFP4_HD std::uint8_t unpack_e2m1_hi(std::uint8_t byte) { return static_cast<std::uint8_t>((byte >> 4) & 0xFu); }

TELA_NVFP4_HD float decode_ue4m3(std::uint8_t code) { return tela::decode_ue4m3(code); }

TELA_NVFP4_HD std::uint8_t encode_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(0.0f), "f"(x));
  return static_cast<std::uint8_t>(out & 0x7Fu);
#else
  if (x >= k_ue4m3_max) return 0x7Eu;
  const std::uint32_t bits = float_to_bits(x);
  const int fp32_exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (fp32_exp < -6) {
    const float u = x * 512.0f;
    int q = static_cast<int>(u);
    const float frac = u - static_cast<float>(q);
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
    return static_cast<std::uint8_t>(q);
  }
  const std::uint32_t fp32_mant = bits & 0x7FFFFFu;
  const std::uint32_t m3 = fp32_mant >> 20;
  const std::uint32_t rem = fp32_mant & 0xFFFFFu;
  const std::uint32_t round_up = (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u;
  std::uint32_t out = (static_cast<std::uint32_t>(fp32_exp + 7) << 3) | m3;
  out += round_up;
  return static_cast<std::uint8_t>(out > 0x7Eu ? 0x7Eu : out);
#endif
}

TELA_NVFP4_HD float decode_e4m3(std::uint8_t code) { return tela::decode_e4m3(code); }

TELA_NVFP4_HD std::uint8_t encode_e4m3(float x) {
  const std::uint32_t bits = float_to_bits(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24) & 0x80u);
  const float a = bits_to_float(bits & 0x7FFFFFFFu);
  return static_cast<std::uint8_t>(sign | encode_ue4m3(a));
}

TELA_NVFP4_HD std::uint8_t encode_ue8m0_ceil(float x) {
  if (!(x > 0.0f)) return 127u;
  const std::uint32_t bits = float_to_bits(x);
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  const std::uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0u) return (mant > 0x400000u) ? 1u : 0u;
  const std::uint32_t e = exp + (mant != 0u ? 1u : 0u);
  return static_cast<std::uint8_t>(e > 254u ? 254u : e);
}

TELA_NVFP4_HD float decode_ue8m0(std::uint8_t e) {
  if (e == 255u) return bits_to_float(0x7fc00000u);
  if (e == 0u) return bits_to_float(0x00400000u);
  return bits_to_float(static_cast<std::uint32_t>(e) << 23);
}

TELA_NVFP4_HD std::uint32_t pack_sf4(std::uint8_t s0, std::uint8_t s1, std::uint8_t s2, std::uint8_t s3) {
  return static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 8) |
         (static_cast<std::uint32_t>(s2) << 16) | (static_cast<std::uint32_t>(s3) << 24);
}

// SM120 m16n8k64 scale_vec::4X (tidA=0, tidB=0): A row = (lane>>2) + (lane&1)*8, B row = lane>>2.
TELA_NVFP4_HD int sf_a_row(int lane) { return (lane >> 2) + (lane & 1) * 8; }
TELA_NVFP4_HD int sf_b_row(int lane) { return lane >> 2; }

TELA_NVFP4_HD void hadamard16(float (&v)[16]) {
  TELA_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  TELA_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 4) {
    TELA_NVFP4_UNROLL
    for (int j = 0; j < 2; ++j) {
      const float a = v[i + j], b = v[i + j + 2];
      v[i + j] = a + b;
      v[i + j + 2] = a - b;
    }
  }
  TELA_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 8) {
    TELA_NVFP4_UNROLL
    for (int j = 0; j < 4; ++j) {
      const float a = v[i + j], b = v[i + j + 4];
      v[i + j] = a + b;
      v[i + j + 4] = a - b;
    }
  }
  TELA_NVFP4_UNROLL
  for (int j = 0; j < 8; ++j) {
    const float a = v[j], b = v[j + 8];
    v[j] = (a + b) * 0.25f;
    v[j + 8] = (a - b) * 0.25f;
  }
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
#define TELA_NVFP4_SM120A 1
#else
#define TELA_NVFP4_SM120A 0
#endif

#if TELA_NVFP4_SM120A
TELA_NVFP4_HD std::uint32_t pack_e2m1x8_sm120(float v0, float v1, float v2, float v3, float v4, float v5, float v6,
                                            float v7) {
  std::uint32_t out;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  return out;
}

TELA_NVFP4_HD void decode_e2m1x8_f32_sm120(std::uint32_t w, float (&out)[8]) {
  std::uint32_t h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w));
  __half2 p0, p1, p2, p3;
  std::memcpy(&p0, &h0, sizeof(p0));
  std::memcpy(&p1, &h1, sizeof(p1));
  std::memcpy(&p2, &h2, sizeof(p2));
  std::memcpy(&p3, &h3, sizeof(p3));
  const float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2), f3 = __half22float2(p3);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

TELA_NVFP4_HD std::uint32_t pack_and_decode_e2m1x8_sm120(float v0, float v1, float v2, float v3, float v4, float v5,
                                                       float v6, float v7, float (&out)[8]) {
  std::uint32_t packed, h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %8, %7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %10, %9;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %12, %11;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "cvt.rn.f16x2.e2m1x2 %1, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %4, b3;\n"
      "}\n"
      : "=r"(packed), "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
  __half2 p0, p1, p2, p3;
  std::memcpy(&p0, &h0, sizeof(p0));
  std::memcpy(&p1, &h1, sizeof(p1));
  std::memcpy(&p2, &h2, sizeof(p2));
  std::memcpy(&p3, &h3, sizeof(p3));
  const float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2), f3 = __half22float2(p3);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
  return packed;
}
#endif

TELA_NVFP4_HD std::uint8_t choose_sf_4over6(const float (&v)[16], float blk_max, float s2) {
  const std::uint8_t sf6 = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  const std::uint8_t sf4 = encode_ue4m3(blk_max / (4.0f * s2));
  if (sf4 == sf6) return sf6;
  auto block_mse = [&](std::uint8_t sf) {
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    float mse = 0.0f;
#if TELA_NVFP4_SM120A
    const std::uint32_t w0 = pack_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                               v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    const std::uint32_t w1 = pack_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                                               v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    float q0[8], q1[8];
    decode_e2m1x8_f32_sm120(w0, q0);
    decode_e2m1x8_f32_sm120(w1, q1);
    TELA_NVFP4_UNROLL
    for (int j = 0; j < 8; ++j) {
      const float d0 = fmaf(q0[j], eff, -v[j]);
      const float d1 = fmaf(q1[j], eff, -v[8 + j]);
      mse = fmaf(d0, d0, fmaf(d1, d1, mse));
    }
#else
    TELA_NVFP4_UNROLL
    for (int j = 0; j < k_block_elems; ++j) {
      const float d = decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j];
      mse += d * d;
    }
#endif
    return mse;
  };
  return (block_mse(sf4) < block_mse(sf6)) ? sf4 : sf6;
}

TELA_NVFP4_HD std::uint8_t choose_sf_weighted(const float (&v)[16], const float (&a_sq)[16], float blk_max, float s2) {
  auto eval_sf = [&](std::uint8_t sf) {
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    float err = 0.0f;
#if TELA_NVFP4_SM120A
    const std::uint32_t w0 = pack_e2m1x8_sm120(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
                                               v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    const std::uint32_t w1 = pack_e2m1x8_sm120(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
                                               v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
    float q0[8], q1[8];
    decode_e2m1x8_f32_sm120(w0, q0);
    decode_e2m1x8_f32_sm120(w1, q1);
    TELA_NVFP4_UNROLL
    for (int j = 0; j < 8; ++j) {
      const float d0 = fmaf(q0[j], eff, -v[j]);
      const float d1 = fmaf(q1[j], eff, -v[8 + j]);
      err = fmaf(a_sq[j], d0 * d0, fmaf(a_sq[8 + j], d1 * d1, err));
    }
#else
    TELA_NVFP4_UNROLL
    for (int j = 0; j < k_block_elems; ++j) {
      const float d = decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j];
      err += a_sq[j] * d * d;
    }
#endif
    return err;
  };
  std::uint8_t best_sf = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  float best_err = 3.4e38f;
  std::uint64_t seen_lo = 0ull, seen_hi = 0ull;
  auto try_cand = [&](std::uint8_t sf) {
    const std::uint64_t bit = 1ull << (sf & 63u);
    if (sf < 64u) {
      if ((seen_lo & bit) != 0ull) return;
      seen_lo |= bit;
    } else {
      if ((seen_hi & bit) != 0ull) return;
      seen_hi |= bit;
    }
    const float err = eval_sf(sf);
    if (err < best_err) {
      best_err = err;
      best_sf = sf;
    }
  };
  try_cand(encode_ue4m3(blk_max / (6.0f * s2)));
  try_cand(encode_ue4m3(blk_max / (5.0f * s2)));
  try_cand(encode_ue4m3(blk_max / (4.0f * s2)));
  try_cand(encode_ue4m3(blk_max / (3.5f * s2)));
  const std::uint8_t center = best_sf;
  if (center > 0u) try_cand(static_cast<std::uint8_t>(center - 1u));
  if (center < 0x7Eu) try_cand(static_cast<std::uint8_t>(center + 1u));
  return best_sf;
}

TELA_NVFP4_HD int scale_row_stride(int rows) { return (rows + 3) & ~3; }
TELA_NVFP4_HD int mxfp8_scale_stride(int rows) { return (rows + 7) & ~7; }
TELA_NVFP4_HD int scale_k64_count(int cols) { return (cols + k_mma_k - 1) / k_mma_k; }

}

#undef TELA_NVFP4_HD
#undef TELA_NVFP4_UNROLL
#undef TELA_NVFP4_SM120A
