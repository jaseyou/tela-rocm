#include "models/ideogram4/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/convrot.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::ideogram4::kernels {
namespace {

constexpr int k_threads = 256;
constexpr int k_convrot_group = 256;
constexpr int k_convrot_stride = tela::linear::k_convrot_group16_smem_stride;
constexpr unsigned k_full_mask = 0xffffffffu;

using tela::kernels::pack_bf16x8;
using tela::kernels::pack_s8x16;
using tela::kernels::unpack_bf16x8;

__global__ void __launch_bounds__(k_threads)
    prepare_adaln_mod_kernel(const __nv_bfloat16* __restrict__ mod_bf16, float* __restrict__ mod_f32, int d) {
  const int idx = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (idx >= 4 * d) return;
  const float v = __bfloat162float(mod_bf16[idx]);
  const int sec = idx / d;
  mod_f32[idx] = ((sec & 1) == 0) ? v : tanhf(v);
}

template <int VecsPerThread>
__global__ void __launch_bounds__(k_threads, 2)
    rms_norm_gate_add_vec8_kernel(uint4* __restrict__ h, const uint4* __restrict__ y, const uint4* __restrict__ norm_w,
                                  const float* __restrict__ gate, int rows, int vecs, int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  const uint4* const yr = y + std::size_t(row) * vecs;
  uint4* const hr = h + std::size_t(row) * vecs;

  uint4 held[VecsPerThread];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_threads;
    if (v < vecs) {
      held[i] = l2::ld_stream<l2::Evict::first>(yr + v, pf);
      float yv[8];
      unpack_bf16x8(held[i], yv);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss = fmaf(yv[k], yv[k], ss);
    }
  }
  __shared__ float s_buf[k_threads / 32];
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(cols) + eps);

#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_threads;
    if (v < vecs) {
      float yv[8], wv[8], hv[8];
      unpack_bf16x8(held[i], yv);
      unpack_bf16x8(l2::ld_cached<l2::Evict::last>(norm_w + v, pl), wv);
      unpack_bf16x8(l2::ld_kv<l2::Evict::first>(hr + v, pf), hv);
      const uint4 g0u = l2::ld_cached<l2::Evict::last>(gate + v * 8, pl);
      const uint4 g1u = l2::ld_cached<l2::Evict::last>(gate + v * 8 + 4, pl);
      const float4 g0 = *reinterpret_cast<const float4*>(&g0u);
      const float4 g1 = *reinterpret_cast<const float4*>(&g1u);
      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k] * inv * wv[k], gv[k], hv[k]);
      l2::st16<l2::Evict::first>(hr + v, pack_bf16x8(hv), pf);
    }
  }
}

__global__ void __launch_bounds__(k_threads)
    rms_norm_gate_add_scalar_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                    const __nv_bfloat16* __restrict__ norm_w, const float* __restrict__ gate, int rows,
                                    int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const yr = y + std::size_t(row) * cols;
  __nv_bfloat16* const hr = h + std::size_t(row) * cols;
  float ss = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float v = __bfloat162float(yr[c]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float s_buf[k_threads / 32];
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(cols) + eps);
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float normed = __bfloat162float(yr[c]) * inv * __bfloat162float(norm_w[c]);
    hr[c] = __float2bfloat16_rn(fmaf(normed, gate[c], __bfloat162float(hr[c])));
  }
}

template <int VecsPerThread>
__global__ void __launch_bounds__(k_threads, 2)
    rms_norm_gate_add_and_rms_ada_bf16_vec8_kernel(uint4* __restrict__ h, const uint4* __restrict__ y,
                                                   const uint4* __restrict__ norm2_w, const float* __restrict__ tgate,
                                                   const uint4* __restrict__ next_norm1_w,
                                                   const float* __restrict__ next_scale_p1, uint4* __restrict__ out_norm,
                                                   int rows, int vecs, int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  const uint4* const yr = y + std::size_t(row) * vecs;
  uint4* const hr = h + std::size_t(row) * vecs;
  uint4* const outr = out_norm + std::size_t(row) * vecs;

  uint4 held_y[VecsPerThread];
  float ss_y = 0.0f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_threads;
    if (v < vecs) {
      held_y[i] = l2::ld_stream<l2::Evict::first>(yr + v, pf);
      float yv[8];
      unpack_bf16x8(held_y[i], yv);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss_y = fmaf(yv[k], yv[k], ss_y);
    }
  }
  __shared__ float s_buf[k_threads / 32];
  const float inv_y = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss_y, s_buf) / float(cols) + eps);

  uint4 held_h[VecsPerThread];
  float ss_h = 0.0f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_threads;
    if (v < vecs) {
      float yv[8], wv[8], hv[8];
      unpack_bf16x8(held_y[i], yv);
      unpack_bf16x8(l2::ld_cached<l2::Evict::last>(norm2_w + v, pl), wv);
      unpack_bf16x8(l2::ld_kv<l2::Evict::first>(hr + v, pf), hv);
      const uint4 g0u = l2::ld_cached<l2::Evict::last>(tgate + v * 8, pl);
      const uint4 g1u = l2::ld_cached<l2::Evict::last>(tgate + v * 8 + 4, pl);
      const float4 g0 = *reinterpret_cast<const float4*>(&g0u);
      const float4 g1 = *reinterpret_cast<const float4*>(&g1u);
      const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k] * inv_y * wv[k], gv[k], hv[k]);
      held_h[i] = pack_bf16x8(hv);
      l2::st16<l2::Evict::first>(hr + v, held_h[i], pf);
      unpack_bf16x8(held_h[i], hv);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss_h = fmaf(hv[k], hv[k], ss_h);
    }
  }
  const float inv_h = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss_h, s_buf) / float(cols) + eps);

#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int v = tid + i * k_threads;
    if (v < vecs) {
      float hv[8], nw[8];
      unpack_bf16x8(held_h[i], hv);
      unpack_bf16x8(l2::ld_cached<l2::Evict::last>(next_norm1_w + v, pl), nw);
      const uint4 s0u = l2::ld_cached<l2::Evict::last>(next_scale_p1 + v * 8, pl);
      const uint4 s1u = l2::ld_cached<l2::Evict::last>(next_scale_p1 + v * 8 + 4, pl);
      const float4 s0 = *reinterpret_cast<const float4*>(&s0u);
      const float4 s1 = *reinterpret_cast<const float4*>(&s1u);
      const float sv[8] = {1.0f + s0.x, 1.0f + s0.y, 1.0f + s0.z, 1.0f + s0.w,
                           1.0f + s1.x, 1.0f + s1.y, 1.0f + s1.z, 1.0f + s1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = (hv[k] * inv_h * nw[k]) * sv[k];
      l2::st16<l2::Evict::first>(outr + v, pack_bf16x8(hv), pf);
    }
  }
}

template <int Warps, int Passes, bool HasResidual, bool HasQuant = true>
__global__ void __launch_bounds__(Warps * 32, (Warps <= 8 && Passes == 1) ? 4 : 2)
    rms_ada_quant_int8_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                              const __nv_bfloat16* __restrict__ norm2_w, const float* __restrict__ tgate,
                              const __nv_bfloat16* __restrict__ next_norm1_w, const float* __restrict__ next_scale_p1,
                              std::int8_t* __restrict__ codes, float* __restrict__ row_scale, int rows, int cols,
                              float eps) {
  constexpr int k_hw = Warps * 2;
  constexpr int k_scratch_elems = HasQuant ? (k_hw * k_convrot_stride) : 1;
  __shared__ float warp_red[Warps];
  __shared__ float scratch[k_scratch_elems];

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
  float ss_h = 0.0f;

  if constexpr (HasResidual) {
    uint4 held_y[Passes][2];
    float ss_y = 0.0f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * k_hw;
      if (g < n_groups) {
        const int col = g * k_convrot_group + 16 * t;
        held_y[p][0] = l2::ld_stream<l2::Evict::first>(y + row_base + col, pf);
        held_y[p][1] = l2::ld_stream<l2::Evict::first>(y + row_base + col + 8, pf);
        held_h[p][0] = l2::ld_stream<l2::Evict::first>(h + row_base + col, pf);
        held_h[p][1] = l2::ld_stream<l2::Evict::first>(h + row_base + col + 8, pf);
        float y0[8], y1[8];
        unpack_bf16x8(held_y[p][0], y0);
        unpack_bf16x8(held_y[p][1], y1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          ss_y = fmaf(y0[k], y0[k], ss_y);
          ss_y = fmaf(y1[k], y1[k], ss_y);
        }
      }
    }
    const float inv_y = rsqrtf(block_sum(ss_y) / float(cols) + eps);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * k_hw;
      if (g < n_groups) {
        const int col = g * k_convrot_group + 16 * t;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int c = col + 8 * s;
          float yv[8], wv[8], hv[8];
          unpack_bf16x8(held_y[p][s], yv);
          unpack_bf16x8(l2::ld_cached<l2::Evict::last>(norm2_w + c, pl), wv);
          unpack_bf16x8(held_h[p][s], hv);
          const uint4 g0u = l2::ld_cached<l2::Evict::last>(tgate + c, pl);
          const uint4 g1u = l2::ld_cached<l2::Evict::last>(tgate + c + 4, pl);
          const float4 g0 = *reinterpret_cast<const float4*>(&g0u);
          const float4 g1 = *reinterpret_cast<const float4*>(&g1u);
          const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k] * inv_y * wv[k], gv[k], hv[k]);
          held_h[p][s] = pack_bf16x8(hv);
          l2::st16<l2::Evict::first>(h + row_base + c, held_h[p][s], pf);
          if constexpr (HasQuant) {
            unpack_bf16x8(held_h[p][s], hv);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss_h = fmaf(hv[k], hv[k], ss_h);
          }
        }
      }
    }
    if constexpr (!HasQuant) return;
  } else {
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
#pragma unroll
          for (int k = 0; k < 8; ++k) ss_h = fmaf(hv[k], hv[k], ss_h);
        }
      }
    }
  }

  if constexpr (HasQuant) {
    const float inv_h = rsqrtf(block_sum(ss_h) / float(cols) + eps);
    __syncthreads();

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
          float hv[8], nw[8];
          unpack_bf16x8(held_h[p][s], hv);
          unpack_bf16x8(l2::ld_cached<l2::Evict::last>(next_norm1_w + c, pl), nw);
          const uint4 s0u = l2::ld_cached<l2::Evict::last>(next_scale_p1 + c, pl);
          const uint4 s1u = l2::ld_cached<l2::Evict::last>(next_scale_p1 + c + 4, pl);
          const float4 s0 = *reinterpret_cast<const float4*>(&s0u);
          const float4 s1 = *reinterpret_cast<const float4*>(&s1u);
          const float sv[8] = {1.0f + s0.x, 1.0f + s0.y, 1.0f + s0.z, 1.0f + s0.w,
                               1.0f + s1.x, 1.0f + s1.y, 1.0f + s1.z, 1.0f + s1.w};
#pragma unroll
          for (int k = 0; k < 8; ++k) hv[k] = (hv[k] * inv_h * nw[k]) * sv[k];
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
}

template <int SrcDtype>
__global__ void __launch_bounds__(k_threads)
    pack_conv_oihw_to_ohwi_bf16_kernel(const void* __restrict__ src, __nv_bfloat16* __restrict__ dst, int c_out,
                                       int c_in, int kk) {
  const std::size_t total = std::size_t(c_out) * c_in * kk;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int ci = int(idx % c_in);
  std::size_t rem = idx / c_in;
  const int k_idx = int(rem % kk);
  const int co = int(rem / kk);
  const std::size_t src_idx = (std::size_t(co) * c_in + ci) * kk + k_idx;
  float val = 0.0f;
  if constexpr (SrcDtype == 0) {
    val = reinterpret_cast<const float*>(src)[src_idx];
  } else if constexpr (SrcDtype == 1) {
    val = __half2float(reinterpret_cast<const __half*>(src)[src_idx]);
  } else {
    dst[idx] = reinterpret_cast<const __nv_bfloat16*>(src)[src_idx];
    return;
  }
  dst[idx] = __float2bfloat16_rn(val);
}

__global__ void __launch_bounds__(k_threads)
    add_indicator_pair_vec8_kernel(uint4* __restrict__ h, const uint4* __restrict__ ind_a,
                                   const uint4* __restrict__ ind_b, int rows, int vecs) {
  const int vc = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (vc >= vecs) return;
  float av[8], bv[8], addv[8];
  unpack_bf16x8(ind_a[vc], av);
  unpack_bf16x8(ind_b[vc], bv);
#pragma unroll
  for (int k = 0; k < 8; ++k) addv[k] = av[k] + bv[k];
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
    const std::size_t idx = std::size_t(r) * vecs + vc;
    float hv[8];
    unpack_bf16x8(l2::ld_kv<l2::Evict::first>(h + idx, pf), hv);
#pragma unroll
    for (int k = 0; k < 8; ++k) hv[k] += addv[k];
    l2::st16<l2::Evict::first>(h + idx, pack_bf16x8(hv), pf);
  }
}

__global__ void __launch_bounds__(k_threads)
    add_indicator_pair_scalar_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ ind_a,
                                     const __nv_bfloat16* __restrict__ ind_b, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % cols);
  h[idx] = __float2bfloat16_rn(__bfloat162float(h[idx]) + __bfloat162float(ind_a[c]) + __bfloat162float(ind_b[c]));
}

__global__ void __launch_bounds__(k_threads)
    euler_step_f32_kernel(float* __restrict__ z, const __nv_bfloat16* __restrict__ v, float delta, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < count) z[idx] = fmaf(__bfloat162float(v[idx]), delta, z[idx]);
}

__global__ void __launch_bounds__(k_threads)
    ref_latent_norm_patchify_kernel(const float* __restrict__ z_chw, const float* __restrict__ shift_128,
                                    const float* __restrict__ scale_128, __nv_bfloat16* __restrict__ out_tokens,
                                    int latent_h, int latent_w, int ae_ch) {
  const std::size_t total = std::size_t(ae_ch) * latent_h * latent_w;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int x = int(idx % latent_w);
  std::size_t rem = idx / latent_w;
  const int y = int(rem % latent_h);
  const int c = int(rem / latent_h);

  const int norm_idx = (((y & 1) << 1) + (x & 1)) * ae_ch + c;
  const float norm_v = (z_chw[idx] - shift_128[norm_idx]) / scale_128[norm_idx];

  const int gw = latent_w >> 2;
  const int tok = (y >> 2) * gw + (x >> 2);
  const int feat = (((y & 3) << 2) + (x & 3)) * ae_ch + c;
  out_tokens[std::size_t(tok) * (16 * ae_ch) + feat] = __float2bfloat16_rn(norm_v);
}

__global__ void __launch_bounds__(k_threads)
    denorm_unpatchify_2x2_kernel(const float* __restrict__ z_tokens, const float* __restrict__ shift_128,
                                 const float* __restrict__ scale_128, float* __restrict__ out_chw, int grid_h,
                                 int grid_w, int ae_ch) {
  const int token_dim = 4 * ae_ch;
  const std::size_t total = std::size_t(grid_h) * grid_w * token_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int feat = int(idx % token_dim);
  const std::size_t tok = idx / token_dim;
  const int col = int(tok % grid_w);
  const int row = int(tok / grid_w);

  const int c = feat % ae_ch;
  const int sub = feat / ae_ch;
  const int pi = sub >> 1;
  const int pj = sub & 1;
  const int lh = grid_h * 2;
  const int lw = grid_w * 2;
  const int y = row * 2 + pi;
  const int x = col * 2 + pj;

  const float val = fmaf(z_tokens[idx], scale_128[feat], shift_128[feat]);
  out_chw[(std::size_t(c) * lh + y) * lw + x] = val;
}

__global__ void __launch_bounds__(k_threads)
    rgb_u8_to_nhwc_bf16_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_nhwc,
                               std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < total) out_nhwc[idx] = __float2bfloat16_rn(float(rgb_u8[idx]) * (1.0f / 127.5f) - 1.0f);
}

__global__ void __launch_bounds__(k_threads)
    nhwc_bf16_to_rgb_u8_kernel(const __nv_bfloat16* __restrict__ in_nhwc, std::uint8_t* __restrict__ rgb_u8,
                               std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < total) {
    const float v = fminf(fmaxf(__bfloat162float(in_nhwc[idx]), -1.0f), 1.0f);
    rgb_u8[idx] = static_cast<std::uint8_t>(rintf((v + 1.0f) * 127.5f));
  }
}

__global__ void __launch_bounds__(k_threads)
    nhwc_bf16_to_nchw_f32_slice_kernel(const __nv_bfloat16* __restrict__ in_nhwc, float* __restrict__ out_nchw, int hw,
                                       int in_c, int out_c) {
  const std::size_t total = std::size_t(out_c) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int pos = int(idx % hw);
  const int c = int(idx / hw);
  out_nchw[idx] = __bfloat162float(in_nhwc[std::size_t(pos) * in_c + c]);
}

__global__ void __launch_bounds__(k_threads)
    nchw_f32_to_nhwc_bf16_kernel(const float* __restrict__ in_nchw, __nv_bfloat16* __restrict__ out_nhwc, int c_dim,
                                 int hw) {
  const std::size_t total = std::size_t(hw) * c_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % c_dim);
  const int pos = int(idx / c_dim);
  out_nhwc[idx] = __float2bfloat16_rn(in_nchw[std::size_t(c) * hw + pos]);
}

}

void prepare_adaln_mod(const __nv_bfloat16* mod_bf16, float* mod_f32, int d, cudaStream_t stream) {
  if (d <= 0) return;
  TELA_CHECK(mod_bf16 && mod_f32, "ideogram4::prepare_adaln_mod: null pointer");
  prepare_adaln_mod_kernel<<<blocks_for(std::size_t(4) * d, k_threads), k_threads, 0, stream>>>(mod_bf16, mod_f32, d);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_gate_add(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* norm_w, const float* tanh_gate,
                       int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && y && norm_w && tanh_gate, "ideogram4::rms_norm_gate_add: null pointer");
  const std::size_t bytes = std::size_t(rows) * cols * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(h, bytes, y, bytes), "ideogram4::rms_norm_gate_add: h overlaps y");

  const bool aligned = tela::kernels::is_aligned16(h) && tela::kernels::is_aligned16(y) &&
                       tela::kernels::is_aligned16(norm_w) && tela::kernels::is_aligned16(tanh_gate);
  if (aligned && (cols % k_convrot_group) == 0 && cols <= 8192) {
    const int n_groups = cols / k_convrot_group;
    if (n_groups == 18) {
      rms_ada_quant_int8_kernel<9, 1, true, false><<<rows, 9 * 32, 0, stream>>>(
          h, y, norm_w, tanh_gate, nullptr, nullptr, nullptr, nullptr, rows, cols, eps);
    } else if (n_groups <= 16) {
      rms_ada_quant_int8_kernel<8, 1, true, false><<<rows, 8 * 32, 0, stream>>>(
          h, y, norm_w, tanh_gate, nullptr, nullptr, nullptr, nullptr, rows, cols, eps);
    } else {
      rms_ada_quant_int8_kernel<8, 2, true, false><<<rows, 8 * 32, 0, stream>>>(
          h, y, norm_w, tanh_gate, nullptr, nullptr, nullptr, nullptr, rows, cols, eps);
    }
  } else if (aligned && (cols % 8 == 0) && cols <= 8192) {
    const int vecs = cols / 8;
    auto* hv = reinterpret_cast<uint4*>(h);
    const auto* yv = reinterpret_cast<const uint4*>(y);
    const auto* wv = reinterpret_cast<const uint4*>(norm_w);
    if (vecs <= k_threads) {
      rms_norm_gate_add_vec8_kernel<1><<<rows, k_threads, 0, stream>>>(hv, yv, wv, tanh_gate, rows, vecs, cols, eps);
    } else if (vecs <= 2 * k_threads) {
      rms_norm_gate_add_vec8_kernel<2><<<rows, k_threads, 0, stream>>>(hv, yv, wv, tanh_gate, rows, vecs, cols, eps);
    } else if (vecs <= 3 * k_threads) {
      rms_norm_gate_add_vec8_kernel<3><<<rows, k_threads, 0, stream>>>(hv, yv, wv, tanh_gate, rows, vecs, cols, eps);
    } else {
      rms_norm_gate_add_vec8_kernel<4><<<rows, k_threads, 0, stream>>>(hv, yv, wv, tanh_gate, rows, vecs, cols, eps);
    }
  } else {
    rms_norm_gate_add_scalar_kernel<<<rows, k_threads, 0, stream>>>(h, y, norm_w, tanh_gate, rows, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rms_ada_quantize_int8(const __nv_bfloat16* h, const __nv_bfloat16* norm_w, const float* scale_p1,
                           std::int8_t* codes, float* row_scale, int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && norm_w && scale_p1 && codes && row_scale, "ideogram4::rms_ada_quantize_int8: null pointer");
  TELA_CHECK((cols % k_convrot_group) == 0 && cols <= 8192, "ideogram4::rms_ada_quantize_int8: invalid cols");
  TELA_CHECK(tela::kernels::is_aligned16(h) && tela::kernels::is_aligned16(norm_w) &&
                 tela::kernels::is_aligned16(scale_p1) && tela::kernels::is_aligned16(codes),
             "ideogram4::rms_ada_quantize_int8: 16-byte alignment required");
  const int n_groups = cols / k_convrot_group;
  auto* hm = const_cast<__nv_bfloat16*>(h);
  if (n_groups == 18) {
    rms_ada_quant_int8_kernel<9, 1, false><<<rows, 9 * 32, 0, stream>>>(hm, nullptr, nullptr, nullptr, norm_w, scale_p1,
                                                                        codes, row_scale, rows, cols, eps);
  } else if (n_groups <= 16) {
    rms_ada_quant_int8_kernel<8, 1, false><<<rows, 8 * 32, 0, stream>>>(hm, nullptr, nullptr, nullptr, norm_w, scale_p1,
                                                                        codes, row_scale, rows, cols, eps);
  } else {
    rms_ada_quant_int8_kernel<8, 2, false><<<rows, 8 * 32, 0, stream>>>(hm, nullptr, nullptr, nullptr, norm_w, scale_p1,
                                                                        codes, row_scale, rows, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_gate_add_and_rms_ada_quantize_int8(__nv_bfloat16* h, const __nv_bfloat16* y,
                                                 const __nv_bfloat16* norm2_w, const float* tanh_gate,
                                                 const __nv_bfloat16* next_norm1_w, const float* next_scale_p1,
                                                 std::int8_t* codes, float* row_scale, int rows, int cols, float eps,
                                                 cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && y && norm2_w && tanh_gate && next_norm1_w && next_scale_p1 && codes && row_scale,
             "ideogram4::rms_norm_gate_add_and_rms_ada_quantize_int8: null pointer");
  TELA_CHECK((cols % k_convrot_group) == 0 && cols <= 8192,
             "ideogram4::rms_norm_gate_add_and_rms_ada_quantize_int8: invalid cols");
  const std::size_t bytes = std::size_t(rows) * cols * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(h, bytes, y, bytes), "ideogram4::rms_norm_gate_add_and_rms_ada_quantize_int8: h overlaps y");
  TELA_CHECK(tela::kernels::is_aligned16(h) && tela::kernels::is_aligned16(y) && tela::kernels::is_aligned16(norm2_w) &&
                 tela::kernels::is_aligned16(tanh_gate) && tela::kernels::is_aligned16(next_norm1_w) &&
                 tela::kernels::is_aligned16(next_scale_p1) && tela::kernels::is_aligned16(codes),
             "ideogram4::rms_norm_gate_add_and_rms_ada_quantize_int8: 16-byte alignment required");
  const int n_groups = cols / k_convrot_group;
  if (n_groups == 18) {
    rms_ada_quant_int8_kernel<9, 1, true><<<rows, 9 * 32, 0, stream>>>(
        h, y, norm2_w, tanh_gate, next_norm1_w, next_scale_p1, codes, row_scale, rows, cols, eps);
  } else if (n_groups <= 16) {
    rms_ada_quant_int8_kernel<8, 1, true><<<rows, 8 * 32, 0, stream>>>(
        h, y, norm2_w, tanh_gate, next_norm1_w, next_scale_p1, codes, row_scale, rows, cols, eps);
  } else {
    rms_ada_quant_int8_kernel<8, 2, true><<<rows, 8 * 32, 0, stream>>>(
        h, y, norm2_w, tanh_gate, next_norm1_w, next_scale_p1, codes, row_scale, rows, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_gate_add_and_rms_ada_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* norm2_w,
                                        const float* tanh_gate, const __nv_bfloat16* next_norm1_w,
                                        const float* next_scale_p1, __nv_bfloat16* out_norm, int rows, int cols,
                                        float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && y && norm2_w && tanh_gate && next_norm1_w && next_scale_p1 && out_norm,
             "ideogram4::rms_norm_gate_add_and_rms_ada_bf16: null pointer");
  const std::size_t bytes = std::size_t(rows) * cols * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(h, bytes, y, bytes) && !overlaps(h, bytes, out_norm, bytes),
             "ideogram4::rms_norm_gate_add_and_rms_ada_bf16: overlapping buffers");
  TELA_CHECK((cols % 8 == 0) && cols <= 8192 && tela::kernels::is_aligned16(h) && tela::kernels::is_aligned16(y) &&
                 tela::kernels::is_aligned16(norm2_w) && tela::kernels::is_aligned16(tanh_gate) &&
                 tela::kernels::is_aligned16(next_norm1_w) && tela::kernels::is_aligned16(next_scale_p1) &&
                 tela::kernels::is_aligned16(out_norm),
             "ideogram4::rms_norm_gate_add_and_rms_ada_bf16: alignment/shape mismatch");
  const int vecs = cols / 8;
  auto* hv = reinterpret_cast<uint4*>(h);
  const auto* yv = reinterpret_cast<const uint4*>(y);
  const auto* w2v = reinterpret_cast<const uint4*>(norm2_w);
  const auto* w1v = reinterpret_cast<const uint4*>(next_norm1_w);
  auto* ov = reinterpret_cast<uint4*>(out_norm);
  if (vecs <= k_threads) {
    rms_norm_gate_add_and_rms_ada_bf16_vec8_kernel<1><<<rows, k_threads, 0, stream>>>(
        hv, yv, w2v, tanh_gate, w1v, next_scale_p1, ov, rows, vecs, cols, eps);
  } else if (vecs <= 2 * k_threads) {
    rms_norm_gate_add_and_rms_ada_bf16_vec8_kernel<2><<<rows, k_threads, 0, stream>>>(
        hv, yv, w2v, tanh_gate, w1v, next_scale_p1, ov, rows, vecs, cols, eps);
  } else if (vecs <= 3 * k_threads) {
    rms_norm_gate_add_and_rms_ada_bf16_vec8_kernel<3><<<rows, k_threads, 0, stream>>>(
        hv, yv, w2v, tanh_gate, w1v, next_scale_p1, ov, rows, vecs, cols, eps);
  } else {
    rms_norm_gate_add_and_rms_ada_bf16_vec8_kernel<4><<<rows, k_threads, 0, stream>>>(
        hv, yv, w2v, tanh_gate, w1v, next_scale_p1, ov, rows, vecs, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void pack_conv_oihw_to_ohwi_bf16(const void* src, int src_dtype, __nv_bfloat16* dst, int c_out, int c_in, int k,
                                 cudaStream_t stream) {
  TELA_CHECK(src && dst && c_out > 0 && c_in > 0 && k > 0, "ideogram4::pack_conv_oihw_to_ohwi_bf16: invalid args");
  const int kk = k * k;
  const std::size_t total = std::size_t(c_out) * c_in * kk;
  const unsigned grid = blocks_for(total, k_threads);
  if (src_dtype == 0) {
    pack_conv_oihw_to_ohwi_bf16_kernel<0><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  } else if (src_dtype == 1) {
    pack_conv_oihw_to_ohwi_bf16_kernel<1><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  } else {
    pack_conv_oihw_to_ohwi_bf16_kernel<2><<<grid, k_threads, 0, stream>>>(src, dst, c_out, c_in, kk);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_indicator_pair(__nv_bfloat16* h, const __nv_bfloat16* ind_a, const __nv_bfloat16* ind_b, int rows, int cols,
                        cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  TELA_CHECK(h && ind_a && ind_b, "ideogram4::add_indicator_pair: null pointer");
  const bool fast = (cols % 8 == 0) && tela::kernels::is_aligned16(h) && tela::kernels::is_aligned16(ind_a) &&
                    tela::kernels::is_aligned16(ind_b);
  if (fast) {
    const int vecs = cols / 8;
    const dim3 grid(blocks_for(static_cast<std::size_t>(vecs), k_threads),
                    static_cast<unsigned>(rows < 65535 ? rows : 65535));
    add_indicator_pair_vec8_kernel<<<grid, k_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(h), reinterpret_cast<const uint4*>(ind_a), reinterpret_cast<const uint4*>(ind_b), rows,
        vecs);
  } else {
    const std::size_t total = std::size_t(rows) * cols;
    add_indicator_pair_scalar_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(h, ind_a, ind_b, rows,
                                                                                              cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(z && v, "ideogram4::euler_step_f32: null pointer");
  TELA_CHECK(!overlaps(z, count * sizeof(float), v, count * sizeof(__nv_bfloat16)),
             "ideogram4::euler_step_f32: z overlaps v");
  euler_step_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(z, v, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

void ref_latent_norm_patchify(const float* z_chw, const float* shift_128, const float* scale_128,
                              __nv_bfloat16* out_tokens, int latent_h, int latent_w, int ae_ch, cudaStream_t stream) {
  TELA_CHECK(z_chw && shift_128 && scale_128 && out_tokens, "ideogram4::ref_latent_norm_patchify: null pointer");
  TELA_CHECK(latent_h > 0 && latent_w > 0 && ae_ch > 0 && (latent_h % 4 == 0) && (latent_w % 4 == 0),
             "ideogram4::ref_latent_norm_patchify: invalid dims");
  const std::size_t total = std::size_t(ae_ch) * latent_h * latent_w;
  ref_latent_norm_patchify_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      z_chw, shift_128, scale_128, out_tokens, latent_h, latent_w, ae_ch);
  CUDA_CHECK(cudaGetLastError());
}

void denorm_unpatchify_2x2(const float* z_tokens, const float* shift_128, const float* scale_128, float* out_chw,
                           int grid_h, int grid_w, int ae_ch, cudaStream_t stream) {
  TELA_CHECK(z_tokens && shift_128 && scale_128 && out_chw, "ideogram4::denorm_unpatchify_2x2: null pointer");
  TELA_CHECK(grid_h > 0 && grid_w > 0 && ae_ch > 0, "ideogram4::denorm_unpatchify_2x2: invalid dims");
  const std::size_t total = std::size_t(grid_h) * grid_w * (4 * ae_ch);
  denorm_unpatchify_2x2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      z_tokens, shift_128, scale_128, out_chw, grid_h, grid_w, ae_ch);
  CUDA_CHECK(cudaGetLastError());
}

void rgb_u8_to_nhwc_bf16(const std::uint8_t* rgb_u8, __nv_bfloat16* out_nhwc, int h, int w, cudaStream_t stream) {
  TELA_CHECK(rgb_u8 && out_nhwc && h > 0 && w > 0, "ideogram4::rgb_u8_to_nhwc_bf16: invalid args");
  const std::size_t total = std::size_t(h) * w * 3;
  rgb_u8_to_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(rgb_u8, out_nhwc, total);
  CUDA_CHECK(cudaGetLastError());
}

void nhwc_bf16_to_rgb_u8(const __nv_bfloat16* in_nhwc, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream) {
  TELA_CHECK(in_nhwc && rgb_u8 && h > 0 && w > 0, "ideogram4::nhwc_bf16_to_rgb_u8: invalid args");
  const std::size_t total = std::size_t(h) * w * 3;
  nhwc_bf16_to_rgb_u8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(in_nhwc, rgb_u8, total);
  CUDA_CHECK(cudaGetLastError());
}

void nhwc_bf16_to_nchw_f32_slice(const __nv_bfloat16* in_nhwc, float* out_nchw, int h, int w, int in_c, int out_c,
                                 cudaStream_t stream) {
  TELA_CHECK(in_nhwc && out_nchw && h > 0 && w > 0 && out_c > 0 && out_c <= in_c,
             "ideogram4::nhwc_bf16_to_nchw_f32_slice: invalid args");
  const int hw = h * w;
  const std::size_t total = std::size_t(out_c) * hw;
  nhwc_bf16_to_nchw_f32_slice_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      in_nhwc, out_nchw, hw, in_c, out_c);
  CUDA_CHECK(cudaGetLastError());
}

void nchw_f32_to_nhwc_bf16(const float* in_nchw, __nv_bfloat16* out_nhwc, int c, int h, int w, cudaStream_t stream) {
  TELA_CHECK(in_nchw && out_nhwc && c > 0 && h > 0 && w > 0, "ideogram4::nchw_f32_to_nhwc_bf16: invalid args");
  const int hw = h * w;
  const std::size_t total = std::size_t(hw) * c;
  nchw_f32_to_nhwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(in_nchw, out_nhwc, c, hw);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0, stream);
}

}
