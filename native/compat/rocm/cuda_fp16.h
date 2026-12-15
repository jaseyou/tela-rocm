#pragma once
#include <hip/hip_fp16.h>
#if defined(__HIPCC__)
__device__ __forceinline__ __half2 __hmax2(const __half2 a, const __half2 b) {
  const float2 fa = __half22float2(a);
  const float2 fb = __half22float2(b);
  return __floats2half2_rn(fmaxf(fa.x, fb.x), fmaxf(fa.y, fb.y));
}
#endif
