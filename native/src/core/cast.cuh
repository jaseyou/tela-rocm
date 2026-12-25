#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TELA_CAST_HD __host__ __device__ __forceinline__
#else
#define TELA_CAST_HD inline
#endif

namespace tela {

TELA_CAST_HD std::uint32_t f32_to_bits(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(x);
#else
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

TELA_CAST_HD float bits_to_f32(std::uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

TELA_CAST_HD float to_f32(float v) { return v; }
TELA_CAST_HD float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
TELA_CAST_HD float to_f32(__half v) { return __half2float(v); }

template <class T>
TELA_CAST_HD T from_f32(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(v);
  else return __float2half_rn(v);
}

TELA_CAST_HD float decode_ue4m3(std::uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<std::uint16_t>(code & 0x7Fu)));
  return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
  const std::uint8_t c = static_cast<std::uint8_t>(code & 0x7Fu);
  if (c == 0x7Fu) return bits_to_f32(0x7fc00000u);
  const std::uint32_t exp = (c >> 3) & 0xFu;
  const std::uint32_t mant = c & 0x7u;
  if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
  return bits_to_f32(((exp + 120u) << 23) | (mant << 20));
#endif
}

TELA_CAST_HD float decode_e4m3(std::uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<std::uint16_t>(code)));
  return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
  const std::uint32_t sign = (static_cast<std::uint32_t>(code) & 0x80u) << 24;
  const std::uint8_t c = static_cast<std::uint8_t>(code & 0x7Fu);
  if (c == 0x7Fu) return bits_to_f32(sign | 0x7fc00000u);
  const std::uint32_t exp = (c >> 3) & 0xFu;
  const std::uint32_t mant = c & 0x7u;
  if (exp == 0u) return bits_to_f32(sign | f32_to_bits(static_cast<float>(mant) * (1.0f / 512.0f)));
  return bits_to_f32(sign | ((exp + 120u) << 23) | (mant << 20));
#endif
}

}

#undef TELA_CAST_HD
