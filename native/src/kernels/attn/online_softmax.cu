#include "kernels/attn/online_softmax.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::attn {
namespace {

constexpr int k_threads = 256;

template <bool SingleBlock>
__global__ void __launch_bounds__(k_threads, 4)
    online_softmax_block_reg_kernel(const float* __restrict__ scores, __nv_bfloat16* __restrict__ probs,
                                    float* __restrict__ row_max, float* __restrict__ row_sum,
                                    float* __restrict__ row_alpha, int cols, float scale, bool first_block) {
  constexpr int k_max_vecs = 4;
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const float* src = scores + std::size_t(row) * cols;
  __nv_bfloat16* dst = probs + std::size_t(row) * cols;

  float4 vals[k_max_vecs];
  const int n_vec4 = cols >> 2;
  float local_max = -1e30f;
#pragma unroll
  for (int i = 0; i < k_max_vecs; ++i) {
    const int v = tid + i * k_threads;
    if (v < n_vec4) {
      float4 s = reinterpret_cast<const float4*>(src)[v];
      s.x *= scale;
      s.y *= scale;
      s.z *= scale;
      s.w *= scale;
      vals[i] = s;
      local_max = fmaxf(local_max, fmaxf(fmaxf(s.x, s.y), fmaxf(s.z, s.w)));
    }
  }
  const int tail_start = n_vec4 << 2;
  float tail_v = -1e30f;
  const bool has_tail = (tail_start + tid < cols);
  if (has_tail) {
    tail_v = src[tail_start + tid] * scale;
    local_max = fmaxf(local_max, tail_v);
  }

  __shared__ float s_buf[k_threads / 32];
  const float tile_max = kernels::block_reduce_max<k_threads>(local_max, s_buf);
  const float prev_max = (SingleBlock || first_block) ? -1e30f : row_max[row];
  const float new_max = fmaxf(prev_max, tile_max);
  const float alpha = (SingleBlock || first_block) ? 0.0f : __expf(prev_max - new_max);

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < k_max_vecs; ++i) {
    const int v = tid + i * k_threads;
    if (v < n_vec4) {
      float4 s = vals[i];
      s.x = __expf(s.x - new_max);
      s.y = __expf(s.y - new_max);
      s.z = __expf(s.z - new_max);
      s.w = __expf(s.w - new_max);
      vals[i] = s;
      local_sum += (s.x + s.y) + (s.z + s.w);
    }
  }
  if (has_tail) {
    tail_v = __expf(tail_v - new_max);
    local_sum += tail_v;
  }

  const float tile_sum = kernels::block_reduce_sum<k_threads>(local_sum, s_buf);
  const float inv = SingleBlock ? (1.0f / fmaxf(tile_sum, 1e-30f)) : 1.0f;

  if constexpr (!SingleBlock) {
    if (tid == 0) {
      const float prev_sum = first_block ? 0.0f : row_sum[row];
      row_max[row] = new_max;
      row_sum[row] = prev_sum * alpha + tile_sum;
      row_alpha[row] = alpha;
    }
  }

#pragma unroll
  for (int i = 0; i < k_max_vecs; ++i) {
    const int v = tid + i * k_threads;
    if (v < n_vec4) {
      const float4 s = vals[i];
      uint2 out2;
      const __nv_bfloat162 a = __floats2bfloat162_rn(s.x * inv, s.y * inv);
      const __nv_bfloat162 b = __floats2bfloat162_rn(s.z * inv, s.w * inv);
      out2.x = *reinterpret_cast<const std::uint32_t*>(&a);
      out2.y = *reinterpret_cast<const std::uint32_t*>(&b);
      reinterpret_cast<uint2*>(dst)[v] = out2;
    }
  }
  if (has_tail) {
    dst[tail_start + tid] = from_f32<__nv_bfloat16>(tail_v * inv);
  }
}

__global__ void __launch_bounds__(k_threads)
    online_attn_accum_vec4_kernel(float4* __restrict__ acc, const float4* __restrict__ pv,
                                  const float* __restrict__ row_alpha, int rows, int c_vec4, bool first_block) {
  const std::size_t total = std::size_t(rows) * c_vec4;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float4 p = pv[idx];
  if (first_block) {
    acc[idx] = p;
  } else {
    const int row = int(idx / c_vec4);
    const float a = __ldg(&row_alpha[row]);
    const float4 cur = acc[idx];
    acc[idx] = make_float4(fmaf(cur.x, a, p.x), fmaf(cur.y, a, p.y), fmaf(cur.z, a, p.z), fmaf(cur.w, a, p.w));
  }
}

__global__ void __launch_bounds__(k_threads)
    online_attn_finalize_vec4_kernel(const float4* __restrict__ acc, const float* __restrict__ row_sum,
                                     uint2* __restrict__ out, int rows, int c_vec4) {
  const std::size_t total = std::size_t(rows) * c_vec4;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = int(idx / c_vec4);
  const float inv = 1.0f / fmaxf(__ldg(&row_sum[row]), 1e-30f);
  const float4 cur = acc[idx];
  uint2 res;
  const __nv_bfloat162 a = __floats2bfloat162_rn(cur.x * inv, cur.y * inv);
  const __nv_bfloat162 b = __floats2bfloat162_rn(cur.z * inv, cur.w * inv);
  res.x = *reinterpret_cast<const std::uint32_t*>(&a);
  res.y = *reinterpret_cast<const std::uint32_t*>(&b);
  out[idx] = res;
}

}

void online_softmax_block_f32_to_bf16(const float* scores, __nv_bfloat16* probs, float* row_max, float* row_sum,
                                      float* row_alpha, int rows, int cols, float scale, bool first_block,
                                      bool single_block, cudaStream_t stream) {
  TELA_CHECK(scores && probs && rows > 0 && cols > 0 && cols <= 4096,
             "attn::online_softmax_block_f32_to_bf16: invalid args");
  TELA_CHECK(kernels::is_aligned16(scores) && kernels::is_aligned8(probs),
             "attn::online_softmax_block_f32_to_bf16: alignment required");
  if (single_block) {
    online_softmax_block_reg_kernel<true><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        scores, probs, row_max, row_sum, row_alpha, cols, scale, true);
  } else {
    TELA_CHECK(row_max && row_sum && row_alpha, "attn::online_softmax_block_f32_to_bf16: null stats buffer");
    online_softmax_block_reg_kernel<false><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(
        scores, probs, row_max, row_sum, row_alpha, cols, scale, first_block);
  }
  CUDA_CHECK(cudaGetLastError());
}

void online_attn_accum_f32(float* acc, const float* pv_tile, const float* row_alpha, int rows, int cols,
                           bool first_block, cudaStream_t stream) {
  TELA_CHECK(acc && pv_tile && rows > 0 && cols > 0 && (cols & 3) == 0 && kernels::is_aligned16(acc) &&
                 kernels::is_aligned16(pv_tile),
             "attn::online_attn_accum_f32: invalid args");
  if (!first_block) TELA_CHECK(row_alpha != nullptr, "attn::online_attn_accum_f32: null row_alpha");
  const int c_vec4 = cols >> 2;
  const std::size_t total = std::size_t(rows) * c_vec4;
  online_attn_accum_vec4_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<float4*>(acc), reinterpret_cast<const float4*>(pv_tile), row_alpha, rows, c_vec4, first_block);
  CUDA_CHECK(cudaGetLastError());
}

void online_attn_finalize_bf16(const float* acc, const float* row_sum, __nv_bfloat16* out, int rows, int cols,
                               cudaStream_t stream) {
  TELA_CHECK(acc && row_sum && out && rows > 0 && cols > 0 && (cols & 3) == 0 && kernels::is_aligned16(acc) &&
                 kernels::is_aligned8(out),
             "attn::online_attn_finalize_bf16: invalid args");
  const int c_vec4 = cols >> 2;
  const std::size_t total = std::size_t(rows) * c_vec4;
  online_attn_finalize_vec4_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      reinterpret_cast<const float4*>(acc), row_sum, reinterpret_cast<uint2*>(out), rows, c_vec4);
  CUDA_CHECK(cudaGetLastError());
}

}
