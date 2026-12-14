#if defined(TELA_ROCM)

#include "kernels/linear/blas.h"
#include "core/check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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
__global__ void add_bias_colmajor_kernel(T* __restrict__ y, const T* __restrict__ bias,
                                         int n, int m, int batches,
                                         std::int64_t ldy, std::int64_t stride_y) {
  const std::int64_t total = std::int64_t(batches) * m * n;
  const std::int64_t idx = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = static_cast<int>(idx % n);
  const std::int64_t tmp = idx / n;
  const int col = static_cast<int>(tmp % m);
  const int b = static_cast<int>(tmp / m);
  T* dst = y + std::int64_t(b) * stride_y + std::int64_t(col) * ldy + row;
  *dst = from_f32<T>(to_f32<T>(*dst) + to_f32<T>(bias[row]));
}

}  // namespace

void rocm_add_bias_epilogue(void* y, const void* bias, cudaDataType cd_type,
                            int n, int m, int batches,
                            std::int64_t ldy, std::int64_t stride_y,
                            cudaStream_t stream) {
  const std::int64_t total = std::int64_t(batches) * m * n;
  if (total <= 0) return;
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  switch (cd_type) {
    case CUDA_R_32F:
      add_bias_colmajor_kernel<float><<<blocks, kThreads, 0, stream>>>(
          static_cast<float*>(y), static_cast<const float*>(bias), n, m, batches, ldy, stride_y);
      break;
    case CUDA_R_16F:
      add_bias_colmajor_kernel<__half><<<blocks, kThreads, 0, stream>>>(
          static_cast<__half*>(y), static_cast<const __half*>(bias), n, m, batches, ldy, stride_y);
      break;
    case CUDA_R_16BF:
      add_bias_colmajor_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
          static_cast<__nv_bfloat16*>(y), static_cast<const __nv_bfloat16*>(bias), n, m, batches, ldy, stride_y);
      break;
    default:
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear

#endif
