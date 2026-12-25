#if defined(TELA_ROCM)

#include "kernels/linear/blas.h"
#include "core/check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace tela::linear {
namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
__global__ void add_bias_colmajor_2d_kernel(T* __restrict__ y, const T* __restrict__ bias,
                                            int n, int m, int batches,
                                            std::int64_t ldy, std::int64_t stride_y) {
  const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  const int b = static_cast<int>(blockIdx.z);
  const float bv = to_f32<T>(bias[row]);
  T* base = y + std::int64_t(b) * stride_y + row;
  const int col0 = static_cast<int>(blockIdx.y) * 4;
  for (int col = col0; col < m; col += static_cast<int>(gridDim.y) * 4) {
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int c = col + dc;
      if (c >= m) break;
      T* dst = base + std::int64_t(c) * ldy;
      *dst = from_f32<T>(to_f32<T>(*dst) + bv);
    }
  }
}

__global__ void add_bias_colmajor_f32_vec4_kernel(float* __restrict__ y, const float* __restrict__ bias,
                                                  int n, int m, int batches,
                                                  std::int64_t ldy, std::int64_t stride_y) {
  const int row = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) << 2;
  if (row >= n) return;
  const int b = static_cast<int>(blockIdx.z);
  const float4 bv = *reinterpret_cast<const float4*>(bias + row);
  float* base = y + std::int64_t(b) * stride_y + row;
  const int col0 = static_cast<int>(blockIdx.y) * 4;
  for (int col = col0; col < m; col += static_cast<int>(gridDim.y) * 4) {
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int c = col + dc;
      if (c >= m) break;
      float* dst = base + std::int64_t(c) * ldy;
      float4 v = *reinterpret_cast<const float4*>(dst);
      v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
      *reinterpret_cast<float4*>(dst) = v;
    }
  }
}

__global__ void add_bias_colmajor_bf16_vec8_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                                                   int n, int m, int batches,
                                                   std::int64_t ldy, std::int64_t stride_y) {
  const int row = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) << 3;
  if (row >= n) return;
  const int b = static_cast<int>(blockIdx.z);
  const uint4 braw = *reinterpret_cast<const uint4*>(bias + row);
  const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&braw);
  const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
  const float2 b2 = __bfloat1622float2(bp[2]), b3 = __bfloat1622float2(bp[3]);
  __nv_bfloat16* base = y + std::int64_t(b) * stride_y + row;
  const int col0 = static_cast<int>(blockIdx.y) * 4;
  for (int col = col0; col < m; col += static_cast<int>(gridDim.y) * 4) {
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int c = col + dc;
      if (c >= m) break;
      __nv_bfloat16* dst = base + std::int64_t(c) * ldy;
      const uint4 raw = *reinterpret_cast<const uint4*>(dst);
      const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);
      const float2 v2 = __bfloat1622float2(vp[2]), v3 = __bfloat1622float2(vp[3]);
      uint4 out;
      auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
      op[0] = __floats2bfloat162_rn(v0.x + b0.x, v0.y + b0.y);
      op[1] = __floats2bfloat162_rn(v1.x + b1.x, v1.y + b1.y);
      op[2] = __floats2bfloat162_rn(v2.x + b2.x, v2.y + b2.y);
      op[3] = __floats2bfloat162_rn(v3.x + b3.x, v3.y + b3.y);
      *reinterpret_cast<uint4*>(dst) = out;
    }
  }
}

__global__ void add_bias_colmajor_f16_vec8_kernel(__half* __restrict__ y, const __half* __restrict__ bias,
                                                  int n, int m, int batches,
                                                  std::int64_t ldy, std::int64_t stride_y) {
  const int row = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) << 3;
  if (row >= n) return;
  const int b = static_cast<int>(blockIdx.z);
  const uint4 braw = *reinterpret_cast<const uint4*>(bias + row);
  const auto* bp = reinterpret_cast<const __half2*>(&braw);
  const float2 b0 = __half22float2(bp[0]), b1 = __half22float2(bp[1]);
  const float2 b2 = __half22float2(bp[2]), b3 = __half22float2(bp[3]);
  __half* base = y + std::int64_t(b) * stride_y + row;
  const int col0 = static_cast<int>(blockIdx.y) * 4;
  for (int col = col0; col < m; col += static_cast<int>(gridDim.y) * 4) {
#pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
      const int c = col + dc;
      if (c >= m) break;
      __half* dst = base + std::int64_t(c) * ldy;
      const uint4 raw = *reinterpret_cast<const uint4*>(dst);
      const auto* vp = reinterpret_cast<const __half2*>(&raw);
      const float2 v0 = __half22float2(vp[0]), v1 = __half22float2(vp[1]);
      const float2 v2 = __half22float2(vp[2]), v3 = __half22float2(vp[3]);
      uint4 out;
      auto* op = reinterpret_cast<__half2*>(&out);
      op[0] = __floats2half2_rn(v0.x + b0.x, v0.y + b0.y);
      op[1] = __floats2half2_rn(v1.x + b1.x, v1.y + b1.y);
      op[2] = __floats2half2_rn(v2.x + b2.x, v2.y + b2.y);
      op[3] = __floats2half2_rn(v3.x + b3.x, v3.y + b3.y);
      *reinterpret_cast<uint4*>(dst) = out;
    }
  }
}

}  // namespace

void rocm_add_bias_epilogue(void* y, const void* bias, cudaDataType cd_type,
                            int n, int m, int batches,
                            std::int64_t ldy, std::int64_t stride_y,
                            cudaStream_t stream) {
  if (n <= 0 || m <= 0 || batches <= 0) return;
  constexpr int kThreads = 256;
  const unsigned gy = static_cast<unsigned>(std::min<int>((m + 3) >> 2, 65535));
  const unsigned gz = static_cast<unsigned>(batches);
  const bool ptr_a16 = ((reinterpret_cast<std::uintptr_t>(y) & 15) == 0) &&
                       ((reinterpret_cast<std::uintptr_t>(bias) & 15) == 0);
  switch (cd_type) {
    case CUDA_R_32F:
      if (ptr_a16 && (n & 3) == 0 && (ldy & 3) == 0 && (stride_y & 3) == 0) {
        const dim3 grid(static_cast<unsigned>(((n >> 2) + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_f32_vec4_kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<float*>(y), static_cast<const float*>(bias), n, m, batches, ldy, stride_y);
      } else {
        const dim3 grid(static_cast<unsigned>((n + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_2d_kernel<float><<<grid, kThreads, 0, stream>>>(
            static_cast<float*>(y), static_cast<const float*>(bias), n, m, batches, ldy, stride_y);
      }
      break;
    case CUDA_R_16F:
      if (ptr_a16 && (n & 7) == 0 && (ldy & 7) == 0 && (stride_y & 7) == 0) {
        const dim3 grid(static_cast<unsigned>(((n >> 3) + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_f16_vec8_kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<__half*>(y), static_cast<const __half*>(bias), n, m, batches, ldy, stride_y);
      } else {
        const dim3 grid(static_cast<unsigned>((n + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_2d_kernel<__half><<<grid, kThreads, 0, stream>>>(
            static_cast<__half*>(y), static_cast<const __half*>(bias), n, m, batches, ldy, stride_y);
      }
      break;
    case CUDA_R_16BF:
      if (ptr_a16 && (n & 7) == 0 && (ldy & 7) == 0 && (stride_y & 7) == 0) {
        const dim3 grid(static_cast<unsigned>(((n >> 3) + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_bf16_vec8_kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(y), static_cast<const __nv_bfloat16*>(bias), n, m, batches, ldy, stride_y);
      } else {
        const dim3 grid(static_cast<unsigned>((n + kThreads - 1) / kThreads), gy, gz);
        add_bias_colmajor_2d_kernel<__nv_bfloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(y), static_cast<const __nv_bfloat16*>(bias), n, m, batches, ldy, stride_y);
      }
      break;
    default:
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear

#endif
