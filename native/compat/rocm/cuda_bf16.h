#pragma once
#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using __nv_bfloat16_raw = __hip_bfloat16_raw;
using nv_bfloat16 = __hip_bfloat16;
using nv_bfloat162 = __hip_bfloat162;

#if defined(__HIPCC__)
#define TELA_BF16_HD __host__ __device__ static inline
#else
#define TELA_BF16_HD static inline
#endif

TELA_BF16_HD __nv_bfloat16 __float2bfloat16_rn(float f) {
  return __float2bfloat16(f);
}
TELA_BF16_HD __nv_bfloat162 __float2bfloat162_rn(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  return __nv_bfloat162{h, h};
}
TELA_BF16_HD __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __nv_bfloat162{__float2bfloat16(a), __float2bfloat16(b)};
}
#undef TELA_BF16_HD
