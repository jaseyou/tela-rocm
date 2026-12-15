#include "models/qwen_image21/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/convrot.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::models::qwen_image21::kernels {
namespace {

using ::tela::blocks_for;
using tela::kernels::pack_bf16x8;
using tela::kernels::pack_s8x16;
using tela::kernels::unpack_bf16x8;

constexpr int k_threads = 256;
constexpr int k_convrot_group = 256;
constexpr int k_convrot_stride = tela::linear::k_convrot_group16_smem_stride;
constexpr unsigned k_full_mask = 0xffffffffu;

__global__ void __launch_bounds__(k_threads)
    zero_centered_rms_norm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                  __nv_bfloat16* __restrict__ out, int rows, int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const xr = x + std::size_t(row) * cols;
  __nv_bfloat16* const orow = out + std::size_t(row) * cols;

  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float s_buf[k_threads / 32];
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(cols) + eps);
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]) * inv * (__bfloat162float(w[c]) + 1.0f);
    orow[c] = __float2bfloat16_rn(v);
  }
}

__global__ void __launch_bounds__(k_threads) gelu_tanh_inplace_kernel(__nv_bfloat16* __restrict__ x, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float v = __bfloat162float(x[i]);
  constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;
  const float inner = k_sqrt_2_over_pi * (v + 0.044715f * v * v * v);
  x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
}

__global__ void __launch_bounds__(k_threads)
    silu_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float v = __bfloat162float(x[i]);
  out[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

__global__ void __launch_bounds__(k_threads)
    unpack_modulation_kernel(const __nv_bfloat16* __restrict__ mod_bf16, float* __restrict__ mod_f32, int d) {
  const int idx = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (idx >= 4 * d) return;
  const float v = __bfloat162float(mod_bf16[idx]);
  const int sec = idx / d;
  // sec 0: scale1, sec 1: tanh(gate1), sec 2: scale2, sec 3: tanh(gate2)
  mod_f32[idx] = ((sec & 1) == 0) ? v : tanhf(v);
}

template <bool ScaleIsBf16>
__global__ void __launch_bounds__(k_threads)
    layernorm_scale_kernel(const __nv_bfloat16* __restrict__ x, const void* __restrict__ scale_ptr,
                           __nv_bfloat16* __restrict__ out, int rows, int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const xr = x + std::size_t(row) * cols;
  __nv_bfloat16* const orow = out + std::size_t(row) * cols;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(xr[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  __shared__ float s_buf[k_threads / 32];
  const float mean = tela::kernels::block_reduce_sum<k_threads>(sum, s_buf) / float(cols);
  __syncthreads();
  const float mean_sq = tela::kernels::block_reduce_sum<k_threads>(sum_sq, s_buf) / float(cols);
  const float var = fmaxf(mean_sq - mean * mean, 0.0f);
  const float inv = rsqrtf(var + eps);

  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float s = ScaleIsBf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scale_ptr)[c])
                                : reinterpret_cast<const float*>(scale_ptr)[c];
    const float y = (__bfloat162float(xr[c]) - mean) * inv * (1.0f + s);
    orow[c] = __float2bfloat16_rn(y);
  }
}

__global__ void __launch_bounds__(k_threads)
    gated_residual_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                              const float* __restrict__ gate_f32, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % cols);
  const float hv = __bfloat162float(h[idx]);
  const float yv = __bfloat162float(y[idx]);
  h[idx] = __float2bfloat16_rn(fmaf(yv, gate_f32[c], hv));
}

// 融合：可选 (h += gate * y) + 无仿射 LayerNorm(h) * (1 + scale) + ConvRot-256 INT8 量化。
// 专为 cols % 256 == 0 设计（Qwen2.1 d=4096 对应 Warps=8, Passes=1，全寄存器 1 遍搞定）。
template <int Warps, int Passes, bool HasResidual>
__global__ void __launch_bounds__(Warps * 32, (Warps <= 8 && Passes == 1) ? 4 : 2)
    ln_scale_quant_int8_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                               const float* __restrict__ gate_f32, const float* __restrict__ scale_f32,
                               std::int8_t* __restrict__ codes, float* __restrict__ row_scale, int rows, int cols,
                               float eps) {
  constexpr int k_hw = Warps * 2;
  __shared__ float warp_red[Warps];
  __shared__ float scratch[k_hw * k_convrot_stride];

  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub = lane >> 4;
  const int t = lane & 15;
  const int hw = warp * 2 + sub;
  const unsigned half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  const int n_groups = cols / k_convrot_group;
  float* const sm = scratch + hw * k_convrot_stride;

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  const std::size_t row_base = std::size_t(row) * cols;

  auto block_sum = [&](float val) -> float {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_full_mask, val, off);
    if (lane == 0) warp_red[warp] = val;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) tot += warp_red[w];
    return tot;
  };

  uint4 held_h[Passes][2];
  float sum_h = 0.0f;
  float sum_sq_h = 0.0f;

#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g < n_groups) {
      const int col = g * k_convrot_group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        held_h[p][s] = l2::ld_stream<l2::Evict::first>(h + row_base + c, pf);
        float hv[8];
        unpack_bf16x8(held_h[p][s], hv);
        if constexpr (HasResidual) {
          float yv[8];
          unpack_bf16x8(l2::ld_stream<l2::Evict::first>(y + row_base + c, pf), yv);
          const uint4 g0u = l2::ld_cached<l2::Evict::last>(gate_f32 + c, pl);
          const uint4 g1u = l2::ld_cached<l2::Evict::last>(gate_f32 + c + 4, pl);
          const float4 g0 = *reinterpret_cast<const float4*>(&g0u);
          const float4 g1 = *reinterpret_cast<const float4*>(&g1u);
          const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
          held_h[p][s] = pack_bf16x8(hv);
          l2::st16<l2::Evict::first>(h + row_base + c, held_h[p][s], pf);
          unpack_bf16x8(held_h[p][s], hv);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sum_h += hv[k];
          sum_sq_h = fmaf(hv[k], hv[k], sum_sq_h);
        }
      }
    }
  }

  const float mean = block_sum(sum_h) / float(cols);
  __syncthreads();
  const float mean_sq = block_sum(sum_sq_h) / float(cols);
  __syncthreads();
  const float inv = rsqrtf(fmaxf(mean_sq - mean * mean, 0.0f) + eps);

  float v[Passes][16];
  float peak = 0.0f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g < n_groups) {
      const int col = g * k_convrot_group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        float hv[8];
        unpack_bf16x8(held_h[p][s], hv);
        const uint4 s0u = l2::ld_cached<l2::Evict::last>(scale_f32 + c, pl);
        const uint4 s1u = l2::ld_cached<l2::Evict::last>(scale_f32 + c + 4, pl);
        const float4 s0 = *reinterpret_cast<const float4*>(&s0u);
        const float4 s1 = *reinterpret_cast<const float4*>(&s1u);
        const float sv[8] = {1.0f + s0.x, 1.0f + s0.y, 1.0f + s0.z, 1.0f + s0.w,
                             1.0f + s1.x, 1.0f + s1.y, 1.0f + s1.z, 1.0f + s1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = (hv[k] - mean) * inv * sv[k];
        const uint4 mod_bf16 = pack_bf16x8(hv);
        unpack_bf16x8(mod_bf16, hv);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[p][8 * s + k] = hv[k];
      }
      tela::linear::rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int k = 0; k < 16; ++k) peak = fmaxf(peak, fabsf(v[p][k]));
    }
#if defined(TELA_ROCM)
    if constexpr (Passes > 1) asm volatile("" : "+v"(peak));
#else
    if constexpr (Passes > 1) asm volatile("" : "+f"(peak));
#endif
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_full_mask, peak, off));
  if (lane == 0) warp_red[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < Warps; ++w) peak = fmaxf(peak, warp_red[w]);
  const float top = fmaxf(peak, 1e-30f);
  const float inv_scale = 127.0f / top;
  if (tid == 0) row_scale[row] = top / 127.0f;

#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const uint4 packed = pack_s8x16(v[p], inv_scale);
    l2::store_f32x4_cs(reinterpret_cast<float*>(codes + row_base + g * k_convrot_group + 16 * t),
                       *reinterpret_cast<const float4*>(&packed));
  }
}

// 每个 warp（32 线程）处理 1 个 token 的 1 个 head（128 维 = 64 对复数 = 每线程 2 对 4 元素）！
// 同时完成 Q 拆分+RMSNorm+Flux RoPE，K 拆分+RMSNorm+Flux RoPE，V 直接搬运。
__global__ void __launch_bounds__(128)
    qk_norm_rope_split_d128_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q_out,
                                   __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
                                   const __nv_bfloat16* __restrict__ norm_q, const __nv_bfloat16* __restrict__ norm_k,
                                   const float* __restrict__ cos_table, const float* __restrict__ sin_table, int rows,
                                   int num_heads, float eps) {
  const int warp_in_blk = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int head_global = int(blockIdx.x) * 4 + warp_in_blk;
  const int total_heads = rows * num_heads;
  if (head_global >= total_heads) return;

  const int row = head_global / num_heads;
  const int h = head_global - row * num_heads;
  const int d = num_heads * 128;

  const __nv_bfloat16* const qkv_row = qkv + std::size_t(row) * (3 * d);
  const __nv_bfloat16* const q_src = qkv_row + std::size_t(h) * 128;
  const __nv_bfloat16* const k_src = qkv_row + std::size_t(d) + std::size_t(h) * 128;
  const __nv_bfloat16* const v_src = qkv_row + std::size_t(2 * d) + std::size_t(h) * 128;

  __nv_bfloat16* const q_dst = q_out + (std::size_t(row) * num_heads + h) * 128;
  __nv_bfloat16* const k_dst = k_out + (std::size_t(row) * num_heads + h) * 128;
  __nv_bfloat16* const v_dst = v_out + (std::size_t(row) * num_heads + h) * 128;

  // 每 lane 负责 2 对相邻元素：(2*lane, 2*lane+1) 与 (64+2*lane, 64+2*lane+1)
  const int p0 = lane;
  const int p1 = lane + 32;

  const float q0a = __bfloat162float(q_src[2 * p0 + 0]);
  const float q0b = __bfloat162float(q_src[2 * p0 + 1]);
  const float q1a = __bfloat162float(q_src[2 * p1 + 0]);
  const float q1b = __bfloat162float(q_src[2 * p1 + 1]);

  const float k0a = __bfloat162float(k_src[2 * p0 + 0]);
  const float k0b = __bfloat162float(k_src[2 * p0 + 1]);
  const float k1a = __bfloat162float(k_src[2 * p1 + 0]);
  const float k1b = __bfloat162float(k_src[2 * p1 + 1]);

  float q_ss = q0a * q0a + q0b * q0b + q1a * q1a + q1b * q1b;
  float k_ss = k0a * k0a + k0b * k0b + k1a * k1a + k1b * k1b;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    q_ss += __shfl_xor_sync(k_full_mask, q_ss, off);
    k_ss += __shfl_xor_sync(k_full_mask, k_ss, off);
  }
  const float q_inv = rsqrtf(q_ss * (1.0f / 128.0f) + eps);
  const float k_inv = rsqrtf(k_ss * (1.0f / 128.0f) + eps);

  const float c0 = cos_table[std::size_t(row) * 64 + p0];
  const float s0 = sin_table[std::size_t(row) * 64 + p0];
  const float c1 = cos_table[std::size_t(row) * 64 + p1];
  const float s1 = sin_table[std::size_t(row) * 64 + p1];

  // 标准 RMSNorm 后转回 BF16 再进 Flux RoPE（精确对齐 PyTorch norm_q(q) -> apply_rope1）
  const float nq0a = __bfloat162float(__float2bfloat16_rn(q0a * q_inv * __bfloat162float(norm_q[2 * p0 + 0])));
  const float nq0b = __bfloat162float(__float2bfloat16_rn(q0b * q_inv * __bfloat162float(norm_q[2 * p0 + 1])));
  const float nq1a = __bfloat162float(__float2bfloat16_rn(q1a * q_inv * __bfloat162float(norm_q[2 * p1 + 0])));
  const float nq1b = __bfloat162float(__float2bfloat16_rn(q1b * q_inv * __bfloat162float(norm_q[2 * p1 + 1])));

  q_dst[2 * p0 + 0] = __float2bfloat16_rn(c0 * nq0a - s0 * nq0b);
  q_dst[2 * p0 + 1] = __float2bfloat16_rn(s0 * nq0a + c0 * nq0b);
  q_dst[2 * p1 + 0] = __float2bfloat16_rn(c1 * nq1a - s1 * nq1b);
  q_dst[2 * p1 + 1] = __float2bfloat16_rn(s1 * nq1a + c1 * nq1b);

  const float nk0a = __bfloat162float(__float2bfloat16_rn(k0a * k_inv * __bfloat162float(norm_k[2 * p0 + 0])));
  const float nk0b = __bfloat162float(__float2bfloat16_rn(k0b * k_inv * __bfloat162float(norm_k[2 * p0 + 1])));
  const float nk1a = __bfloat162float(__float2bfloat16_rn(k1a * k_inv * __bfloat162float(norm_k[2 * p1 + 0])));
  const float nk1b = __bfloat162float(__float2bfloat16_rn(k1b * k_inv * __bfloat162float(norm_k[2 * p1 + 1])));

  k_dst[2 * p0 + 0] = __float2bfloat16_rn(c0 * nk0a - s0 * nk0b);
  k_dst[2 * p0 + 1] = __float2bfloat16_rn(s0 * nk0a + c0 * nk0b);
  k_dst[2 * p1 + 0] = __float2bfloat16_rn(c1 * nk1a - s1 * nk1b);
  k_dst[2 * p1 + 1] = __float2bfloat16_rn(s1 * nk1a + c1 * nk1b);

  v_dst[2 * p0 + 0] = v_src[2 * p0 + 0];
  v_dst[2 * p0 + 1] = v_src[2 * p0 + 1];
  v_dst[2 * p1 + 0] = v_src[2 * p1 + 0];
  v_dst[2 * p1 + 1] = v_src[2 * p1 + 1];
}

__global__ void __launch_bounds__(k_threads)
    latent_chw_to_tokens_bf16_kernel(const float* __restrict__ chw, __nv_bfloat16* __restrict__ tokens, int c, int hw) {
  const std::size_t total = std::size_t(hw) * c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  const int pos = int(idx / c);
  tokens[idx] = __float2bfloat16_rn(chw[std::size_t(ch) * hw + pos]);
}

__global__ void __launch_bounds__(k_threads)
    tokens_bf16_to_latent_chw_f32_kernel(const __nv_bfloat16* __restrict__ tokens, float* __restrict__ chw, int c,
                                         int hw) {
  const std::size_t total = std::size_t(c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int pos = int(idx % hw);
  const int ch = int(idx / hw);
  chw[idx] = __bfloat162float(tokens[std::size_t(pos) * c + ch]);
}

__global__ void __launch_bounds__(k_threads)
    cfg_combine_f32_kernel(const float* __restrict__ vc, const float* __restrict__ vu, float cfg,
                           float* __restrict__ out, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float u = vu[i];
  out[i] = fmaf(cfg, vc[i] - u, u);
}

__global__ void __launch_bounds__(k_threads)
    euler_step_f32_kernel(float* __restrict__ z, const float* __restrict__ v, float dt, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  z[i] = fmaf(dt, v[i], z[i]);
}

template <bool HasResidual>
void launch_ln_quant_int8(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate, const float* scale,
                          std::int8_t* codes, float* row_scale, int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK((cols % k_convrot_group) == 0 && cols > 0, "ln_scale_quant_int8: cols must be multiple of 256");
  const int groups = cols / k_convrot_group;
  if (groups <= 16) {
    ln_scale_quant_int8_kernel<8, 1, HasResidual>
        <<<static_cast<unsigned>(rows), 256, 0, stream>>>(h, y, gate, scale, codes, row_scale, rows, cols, eps);
  } else if (groups <= 32) {
    ln_scale_quant_int8_kernel<8, 2, HasResidual>
        <<<static_cast<unsigned>(rows), 256, 0, stream>>>(h, y, gate, scale, codes, row_scale, rows, cols, eps);
  } else {
    TELA_CHECK(groups <= 64, "ln_scale_quant_int8: cols exceeds 16384");
    ln_scale_quant_int8_kernel<8, 4, HasResidual>
        <<<static_cast<unsigned>(rows), 256, 0, stream>>>(h, y, gate, scale, codes, row_scale, rows, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void zero_centered_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int cols,
                            float eps, cudaStream_t stream) {
  TELA_CHECK(x && w && out && rows > 0 && cols > 0, "qwen_image21::zero_centered_rms_norm: invalid args");
  zero_centered_rms_norm_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, w, out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(x && count > 0, "qwen_image21::gelu_tanh_inplace: invalid args");
  gelu_tanh_inplace_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(x && out && count > 0, "qwen_image21::silu_bf16: invalid args");
  silu_bf16_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_modulation(const __nv_bfloat16* mod_bf16, float* mod_f32, int d, cudaStream_t stream) {
  TELA_CHECK(mod_bf16 && mod_f32 && d > 0, "qwen_image21::unpack_modulation: invalid args");
  unpack_modulation_kernel<<<blocks_for(std::size_t(4) * d, k_threads), k_threads, 0, stream>>>(mod_bf16, mod_f32, d);
  CUDA_CHECK(cudaGetLastError());
}

void layernorm_scale_bf16(const __nv_bfloat16* x, const float* scale_f32, __nv_bfloat16* out, int rows, int cols,
                          float eps, cudaStream_t stream) {
  TELA_CHECK(x && scale_f32 && out && rows > 0 && cols > 0, "qwen_image21::layernorm_scale_bf16: invalid args");
  layernorm_scale_kernel<false><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, scale_f32, out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void layernorm_scale_bf16_s(const __nv_bfloat16* x, const __nv_bfloat16* scale_bf16, __nv_bfloat16* out, int rows,
                            int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(x && scale_bf16 && out && rows > 0 && cols > 0, "qwen_image21::layernorm_scale_bf16_s: invalid args");
  layernorm_scale_kernel<true><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, scale_bf16, out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void layernorm_scale_quant_int8(const __nv_bfloat16* x, const float* scale_f32, std::int8_t* codes, float* row_scale,
                                int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(x && scale_f32 && codes && row_scale && rows > 0 && cols > 0,
             "qwen_image21::layernorm_scale_quant_int8: invalid args");
  launch_ln_quant_int8<false>(const_cast<__nv_bfloat16*>(x), nullptr, nullptr, scale_f32, codes, row_scale, rows, cols,
                              eps, stream);
}

void gated_residual_add(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32, int rows, int cols,
                        cudaStream_t stream) {
  TELA_CHECK(h && y && gate_f32 && rows > 0 && cols > 0, "qwen_image21::gated_residual_add: invalid args");
  const std::size_t total = std::size_t(rows) * cols;
  gated_residual_add_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(h, y, gate_f32, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void gated_residual_add_ln_quant_int8(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32,
                                      const float* next_scale_f32, std::int8_t* codes, float* row_scale, int rows,
                                      int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(h && y && gate_f32 && next_scale_f32 && codes && row_scale && rows > 0 && cols > 0,
             "qwen_image21::gated_residual_add_ln_quant_int8: invalid args");
  launch_ln_quant_int8<true>(h, y, gate_f32, next_scale_f32, codes, row_scale, rows, cols, eps, stream);
}

void qk_norm_rope_split_d128(const __nv_bfloat16* qkv, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                             const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k, const float* cos_table,
                             const float* sin_table, int rows, int num_heads, float eps, cudaStream_t stream) {
  TELA_CHECK(qkv && q_out && k_out && v_out && norm_q && norm_k && cos_table && sin_table && rows > 0 && num_heads > 0,
             "qwen_image21::qk_norm_rope_split_d128: invalid args");
  const std::size_t total_heads = std::size_t(rows) * num_heads;
  qk_norm_rope_split_d128_kernel<<<blocks_for(total_heads, 4), 128, 0, stream>>>(
      qkv, q_out, k_out, v_out, norm_q, norm_k, cos_table, sin_table, rows, num_heads, eps);
  CUDA_CHECK(cudaGetLastError());
}

void latent_chw_to_tokens_bf16(const float* chw, __nv_bfloat16* tokens, int c, int h, int w, cudaStream_t stream) {
  TELA_CHECK(chw && tokens && c > 0 && h > 0 && w > 0, "qwen_image21::latent_chw_to_tokens_bf16: invalid args");
  const int hw = h * w;
  latent_chw_to_tokens_bf16_kernel<<<blocks_for(std::size_t(hw) * c, k_threads), k_threads, 0, stream>>>(chw, tokens, c,
                                                                                                         hw);
  CUDA_CHECK(cudaGetLastError());
}

void tokens_bf16_to_latent_chw_f32(const __nv_bfloat16* tokens, float* chw, int c, int h, int w, cudaStream_t stream) {
  TELA_CHECK(tokens && chw && c > 0 && h > 0 && w > 0, "qwen_image21::tokens_bf16_to_latent_chw_f32: invalid args");
  const int hw = h * w;
  tokens_bf16_to_latent_chw_f32_kernel<<<blocks_for(std::size_t(c) * hw, k_threads), k_threads, 0, stream>>>(tokens, chw,
                                                                                                             c, hw);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox(float* dst, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(dst, count, seed, 0, stream);
}

void cfg_combine_f32(const float* v_cond, const float* v_uncond, float cfg_scale, float* v_out, std::size_t count,
                     cudaStream_t stream) {
  TELA_CHECK(v_cond && v_uncond && v_out && count > 0, "qwen_image21::cfg_combine_f32: invalid args");
  cfg_combine_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(v_cond, v_uncond, cfg_scale, v_out,
                                                                                 count);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const float* v, float dt, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(z && v && count > 0, "qwen_image21::euler_step_f32: invalid args");
  euler_step_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(z, v, dt, count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::models::qwen_image21::kernels
