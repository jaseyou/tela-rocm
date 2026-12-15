#include "models/krea2/kernels/ops.h"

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

namespace tela::models::krea2::kernels {
namespace {

using ::tela::blocks_for;
using tela::kernels::pack_bf16x8;
using tela::kernels::pack_s8x16;
using tela::kernels::unpack_bf16x8;

constexpr int k_threads = 256;
constexpr int k_convrot_group = 256;
constexpr int k_convrot_stride = tela::linear::k_convrot_group16_smem_stride;
constexpr unsigned k_full_mask = 0xffffffffu;

template <bool HasAda>
__global__ void __launch_bounds__(k_threads)
    zero_rms_norm_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_w,
                         const float* __restrict__ mod_scale, const float* __restrict__ mod_shift,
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
    float v = __bfloat162float(xr[c]) * inv * (scale_w[c] + 1.0f);
    if constexpr (HasAda) {
      // 对齐 PyTorch：先转回 BF16 再乘 (1 + mod_scale) + mod_shift
      v = __bfloat162float(__float2bfloat16_rn(v));
      v = fmaf(v, 1.0f + mod_scale[c], mod_shift[c]);
    }
    orow[c] = __float2bfloat16_rn(v);
  }
}

template <int Warps, int Passes, bool HasResidual>
__global__ void __launch_bounds__(Warps * 32, 2)
    zero_rms_ada_quant_int8_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                   const float* __restrict__ prev_gate, const float* __restrict__ scale_w,
                                   const float* __restrict__ mod_scale, const float* __restrict__ mod_shift,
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
  float ss = 0.0f;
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
          const uint4 g0u = l2::ld_cached<l2::Evict::last>(prev_gate + c, pl);
          const uint4 g1u = l2::ld_cached<l2::Evict::last>(prev_gate + c + 4, pl);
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
        for (int k = 0; k < 8; ++k) ss = fmaf(hv[k], hv[k], ss);
      }
    }
  }

  const float inv = rsqrtf(block_sum(ss) / float(cols) + eps);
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
        float hv[8];
        unpack_bf16x8(held_h[p][s], hv);
        const float4 w0 = *reinterpret_cast<const float4*>(scale_w + c);
        const float4 w1 = *reinterpret_cast<const float4*>(scale_w + c + 4);
        const float4 ms0 = *reinterpret_cast<const float4*>(mod_scale + c);
        const float4 ms1 = *reinterpret_cast<const float4*>(mod_scale + c + 4);
        const float4 sh0 = *reinterpret_cast<const float4*>(mod_shift + c);
        const float4 sh1 = *reinterpret_cast<const float4*>(mod_shift + c + 4);
        const float wv[8] = {w0.x + 1.0f, w0.y + 1.0f, w0.z + 1.0f, w0.w + 1.0f,
                             w1.x + 1.0f, w1.y + 1.0f, w1.z + 1.0f, w1.w + 1.0f};
        const float msv[8] = {1.0f + ms0.x, 1.0f + ms0.y, 1.0f + ms0.z, 1.0f + ms0.w,
                              1.0f + ms1.x, 1.0f + ms1.y, 1.0f + ms1.z, 1.0f + ms1.w};
        const float shv[8] = {sh0.x, sh0.y, sh0.z, sh0.w, sh1.x, sh1.y, sh1.z, sh1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = hv[k] * inv * wv[k];
        unpack_bf16x8(pack_bf16x8(hv), hv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k], msv[k], shv[k]);
        unpack_bf16x8(pack_bf16x8(hv), hv);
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

__global__ void __launch_bounds__(k_threads)
    add_mod_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                               float* __restrict__ out, int elems) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= elems) return;
  out[i] = __bfloat162float(a[i]) + __bfloat162float(b[i]);
}

__global__ void __launch_bounds__(k_threads)
    compute_last_mod_f32_kernel(const __nv_bfloat16* __restrict__ t, const __nv_bfloat16* __restrict__ lin2d,
                                float* __restrict__ scale_out, float* __restrict__ shift_out, int d) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= d) return;
  const float tv = __bfloat162float(t[i]);
  scale_out[i] = tv + __bfloat162float(lin2d[i]);
  shift_out[i] = tv + __bfloat162float(lin2d[d + i]);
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
    residual_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                        const float* __restrict__ gate, int rows, int cols) {
  const std::size_t total = std::size_t(rows) * cols;
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;
  const float hv = __bfloat162float(h[i]);
  const float yv = __bfloat162float(y[i]);
  const float g = (gate != nullptr) ? gate[i % cols] : 1.0f;
  h[i] = __float2bfloat16_rn(fmaf(yv, g, hv));
}

// 每个 warp（32 线程）处理 1 个 token 的 1 个 128-dim head slice：
// 0 .. q_heads-1            -> Q (ZeroCenteredRMSNorm + 可选 Flux RoPE)
// q_heads .. q_heads+kv-1   -> K (ZeroCenteredRMSNorm + 可选 Flux RoPE)
// q_heads+kv .. q+2*kv-1    -> V (直接搬运)
// q_heads+2*kv .. 2*q+2*kv  -> Gate (直接搬运)
__global__ void __launch_bounds__(128)
    split_qkvg_qknorm_rope_d128_kernel(const __nv_bfloat16* __restrict__ qkvg, __nv_bfloat16* __restrict__ q_out,
                                       __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
                                       __nv_bfloat16* __restrict__ gate_out, const float* __restrict__ qnorm_scale,
                                       const float* __restrict__ knorm_scale, const float* __restrict__ cos_table,
                                       const float* __restrict__ sin_table, int rows, int q_heads, int kv_heads,
                                       float eps) {
  const int warp_in_blk = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int total_h_per_row = 2 * q_heads + 2 * kv_heads;
  const int gid = int(blockIdx.x) * 4 + warp_in_blk;
  if (gid >= rows * total_h_per_row) return;

  const int row = gid / total_h_per_row;
  const int h_slot = gid - row * total_h_per_row;
  const std::size_t qkvg_stride = std::size_t(total_h_per_row) * 128u;
  const __nv_bfloat16* const src = qkvg + std::size_t(row) * qkvg_stride + std::size_t(h_slot) * 128u;

  const int p0 = lane;
  const int p1 = lane + 32;

  if (h_slot < q_heads + kv_heads) {
    const bool is_q = (h_slot < q_heads);
    const int local_h = is_q ? h_slot : (h_slot - q_heads);
    const float* const nw = is_q ? qnorm_scale : knorm_scale;
    __nv_bfloat16* const dst =
        is_q ? (q_out + (std::size_t(row) * q_heads + local_h) * 128u)
             : (k_out + (std::size_t(row) * kv_heads + local_h) * 128u);

    const float v0a = __bfloat162float(src[2 * p0 + 0]);
    const float v0b = __bfloat162float(src[2 * p0 + 1]);
    const float v1a = __bfloat162float(src[2 * p1 + 0]);
    const float v1b = __bfloat162float(src[2 * p1 + 1]);

    float ss = v0a * v0a + v0b * v0b + v1a * v1a + v1b * v1b;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_full_mask, ss, off);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float n0a = __bfloat162float(__float2bfloat16_rn(v0a * inv * (nw[2 * p0 + 0] + 1.0f)));
    float n0b = __bfloat162float(__float2bfloat16_rn(v0b * inv * (nw[2 * p0 + 1] + 1.0f)));
    float n1a = __bfloat162float(__float2bfloat16_rn(v1a * inv * (nw[2 * p1 + 0] + 1.0f)));
    float n1b = __bfloat162float(__float2bfloat16_rn(v1b * inv * (nw[2 * p1 + 1] + 1.0f)));

    if (cos_table != nullptr && sin_table != nullptr) {
      const float c0 = cos_table[std::size_t(row) * 64 + p0];
      const float s0 = sin_table[std::size_t(row) * 64 + p0];
      const float c1 = cos_table[std::size_t(row) * 64 + p1];
      const float s1 = sin_table[std::size_t(row) * 64 + p1];
      dst[2 * p0 + 0] = __float2bfloat16_rn(c0 * n0a - s0 * n0b);
      dst[2 * p0 + 1] = __float2bfloat16_rn(s0 * n0a + c0 * n0b);
      dst[2 * p1 + 0] = __float2bfloat16_rn(c1 * n1a - s1 * n1b);
      dst[2 * p1 + 1] = __float2bfloat16_rn(s1 * n1a + c1 * n1b);
    } else {
      dst[2 * p0 + 0] = __float2bfloat16_rn(n0a);
      dst[2 * p0 + 1] = __float2bfloat16_rn(n0b);
      dst[2 * p1 + 0] = __float2bfloat16_rn(n1a);
      dst[2 * p1 + 1] = __float2bfloat16_rn(n1b);
    }
  } else if (h_slot < q_heads + 2 * kv_heads) {
    const int local_h = h_slot - (q_heads + kv_heads);
    __nv_bfloat16* const dst = v_out + (std::size_t(row) * kv_heads + local_h) * 128u;
    dst[2 * p0 + 0] = src[2 * p0 + 0];
    dst[2 * p0 + 1] = src[2 * p0 + 1];
    dst[2 * p1 + 0] = src[2 * p1 + 0];
    dst[2 * p1 + 1] = src[2 * p1 + 1];
  } else {
    const int local_h = h_slot - (q_heads + 2 * kv_heads);
    __nv_bfloat16* const dst = gate_out + (std::size_t(row) * q_heads + local_h) * 128u;
    dst[2 * p0 + 0] = src[2 * p0 + 0];
    dst[2 * p0 + 1] = src[2 * p0 + 1];
    dst[2 * p1 + 0] = src[2 * p1 + 0];
    dst[2 * p1 + 1] = src[2 * p1 + 1];
  }
}

__global__ void __launch_bounds__(k_threads)
    mul_sigmoid_inplace_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ gate,
                               std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float o = __bfloat162float(out[i]);
  const float g = __bfloat162float(gate[i]);
  const float sig = 1.0f / (1.0f + expf(-g));
  out[i] = __float2bfloat16_rn(o * sig);
}

__global__ void __launch_bounds__(k_threads)
    project_12_layers_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w12,
                             __nv_bfloat16* __restrict__ out, int l_txt, int d) {
  const std::size_t total = std::size_t(l_txt) * d;
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;
  const int tok = int(i / d);
  const int col = int(i - std::size_t(tok) * d);
  float acc = 0.0f;
#pragma unroll
  for (int layer = 0; layer < 12; ++layer) {
    const float xv = __bfloat162float(x[(std::size_t(tok) * 12u + layer) * d + col]);
    const float wv = __bfloat162float(w12[layer]);
    acc = fmaf(xv, wv, acc);
  }
  out[i] = __float2bfloat16_rn(acc);
}

// rearrange("b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
__global__ void __launch_bounds__(k_threads)
    patchify_2x2_kernel(const float* __restrict__ chw, __nv_bfloat16* __restrict__ tokens, int c, int h_lat, int w_lat) {
  const int gh = h_lat / 2;
  const int gw = w_lat / 2;
  const int pc = c * 4;
  const std::size_t total = std::size_t(gh) * gw * pc;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const int ch_p = int(idx % pc);
  std::size_t rem = idx / pc;
  const int x = int(rem % gw);
  const int y = int(rem / gw);

  const int ch = ch_p >> 2;
  const int ph = (ch_p >> 1) & 1;
  const int pw = ch_p & 1;
  const std::size_t src_i = (std::size_t(ch) * h_lat + (y * 2 + ph)) * w_lat + (x * 2 + pw);
  tokens[idx] = __float2bfloat16_rn(chw[src_i]);
}

__global__ void __launch_bounds__(k_threads)
    unpatchify_2x2_kernel(const __nv_bfloat16* __restrict__ tokens, float* __restrict__ chw, int c, int h_lat,
                          int w_lat) {
  const int gw = w_lat / 2;
  const int pc = c * 4;
  const std::size_t total = std::size_t(c) * h_lat * w_lat;
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= total) return;

  const int wx = int(idx % w_lat);
  std::size_t rem = idx / w_lat;
  const int hy = int(rem % h_lat);
  const int ch = int(rem / h_lat);

  const int y = hy >> 1;
  const int x = wx >> 1;
  const int ph = hy & 1;
  const int pw = wx & 1;
  const int ch_p = (ch << 2) | (ph << 1) | pw;
  chw[idx] = __bfloat162float(tokens[(std::size_t(y) * gw + x) * pc + ch_p]);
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

}  // namespace

void zero_rms_norm_f32w(const __nv_bfloat16* x, const float* scale_f32, __nv_bfloat16* out, int rows, int cols,
                        float eps, cudaStream_t stream) {
  TELA_CHECK(x && scale_f32 && out && rows > 0 && cols > 0, "krea2::zero_rms_norm_f32w: invalid args");
  zero_rms_norm_kernel<false>
      <<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, scale_f32, nullptr, nullptr, out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void zero_rms_ada_bf16(const __nv_bfloat16* x, const float* scale_w, const float* mod_scale, const float* mod_shift,
                       __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(x && scale_w && mod_scale && mod_shift && out && rows > 0 && cols > 0,
             "krea2::zero_rms_ada_bf16: invalid args");
  zero_rms_norm_kernel<true><<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(x, scale_w, mod_scale, mod_shift,
                                                                                    out, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void zero_rms_ada_quant_int8(__nv_bfloat16* h, const __nv_bfloat16* y, const float* prev_gate, const float* scale_w,
                             const float* mod_scale, const float* mod_shift, std::int8_t* codes, float* row_scale,
                             int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(h && scale_w && mod_scale && mod_shift && codes && row_scale && rows > 0 && cols > 0 && (cols % 256) == 0,
             "krea2::zero_rms_ada_quant_int8: invalid args");
  const bool has_res = (y != nullptr && prev_gate != nullptr);
  const int groups = cols / 256;
  // Krea2 features=6144 -> 24 groups -> Warps=8, Passes=2 (16 hw * 2 = 32 >= 24)
  if (groups <= 16) {
    if (has_res)
      zero_rms_ada_quant_int8_kernel<8, 1, true><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
    else
      zero_rms_ada_quant_int8_kernel<8, 1, false><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
  } else if (groups <= 32) {
    if (has_res)
      zero_rms_ada_quant_int8_kernel<8, 2, true><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
    else
      zero_rms_ada_quant_int8_kernel<8, 2, false><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
  } else {
    TELA_CHECK(groups <= 64, "krea2::zero_rms_ada_quant_int8: cols > 16384");
    if (has_res)
      zero_rms_ada_quant_int8_kernel<8, 4, true><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
    else
      zero_rms_ada_quant_int8_kernel<8, 4, false><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
          h, y, prev_gate, scale_w, mod_scale, mod_shift, codes, row_scale, rows, cols, eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_mod_bf16_to_f32(const __nv_bfloat16* tvec, const __nv_bfloat16* blk_lin, float* out_f32, int elems,
                         cudaStream_t stream) {
  TELA_CHECK(tvec && blk_lin && out_f32 && elems > 0, "krea2::add_mod_bf16_to_f32: invalid args");
  add_mod_bf16_to_f32_kernel<<<blocks_for(std::size_t(elems), k_threads), k_threads, 0, stream>>>(tvec, blk_lin,
                                                                                                  out_f32, elems);
  CUDA_CHECK(cudaGetLastError());
}

void compute_last_mod_f32(const __nv_bfloat16* t, const __nv_bfloat16* last_lin_2d, float* scale_out, float* shift_out,
                          int d, cudaStream_t stream) {
  TELA_CHECK(t && last_lin_2d && scale_out && shift_out && d > 0, "krea2::compute_last_mod_f32: invalid args");
  compute_last_mod_f32_kernel<<<blocks_for(std::size_t(d), k_threads), k_threads, 0, stream>>>(t, last_lin_2d, scale_out,
                                                                                               shift_out, d);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(x && count > 0, "krea2::gelu_tanh_inplace: invalid args");
  gelu_tanh_inplace_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void residual_add(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32, int rows, int cols,
                  cudaStream_t stream) {
  TELA_CHECK(h && y && rows > 0 && cols > 0, "krea2::residual_add: invalid args");
  residual_add_kernel<<<blocks_for(std::size_t(rows) * cols, k_threads), k_threads, 0, stream>>>(h, y, gate_f32, rows,
                                                                                                 cols);
  CUDA_CHECK(cudaGetLastError());
}

void split_qkvg_qknorm_rope_d128(const __nv_bfloat16* qkvg, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                                 __nv_bfloat16* v_out, __nv_bfloat16* gate_out, const float* qnorm_scale,
                                 const float* knorm_scale, const float* cos_table, const float* sin_table, int rows,
                                 int q_heads, int kv_heads, float eps, cudaStream_t stream) {
  TELA_CHECK(qkvg && q_out && k_out && v_out && gate_out && qnorm_scale && knorm_scale && rows > 0 && q_heads > 0 &&
                 kv_heads > 0,
             "krea2::split_qkvg_qknorm_rope_d128: invalid args");
  const std::size_t total_warps = std::size_t(rows) * static_cast<std::size_t>(2 * q_heads + 2 * kv_heads);
  split_qkvg_qknorm_rope_d128_kernel<<<blocks_for(total_warps, 4), 128, 0, stream>>>(
      qkvg, q_out, k_out, v_out, gate_out, qnorm_scale, knorm_scale, cos_table, sin_table, rows, q_heads, kv_heads, eps);
  CUDA_CHECK(cudaGetLastError());
}

void mul_sigmoid_inplace(__nv_bfloat16* out, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(out && gate && count > 0, "krea2::mul_sigmoid_inplace: invalid args");
  mul_sigmoid_inplace_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(out, gate, count);
  CUDA_CHECK(cudaGetLastError());
}

void project_12_layers(const __nv_bfloat16* x, const __nv_bfloat16* w12, __nv_bfloat16* out, int l_txt, int d,
                       cudaStream_t stream) {
  TELA_CHECK(x && w12 && out && l_txt > 0 && d > 0, "krea2::project_12_layers: invalid args");
  project_12_layers_kernel<<<blocks_for(std::size_t(l_txt) * d, k_threads), k_threads, 0, stream>>>(x, w12, out, l_txt,
                                                                                                    d);
  CUDA_CHECK(cudaGetLastError());
}

void patchify_2x2_chw_to_tokens(const float* chw, __nv_bfloat16* tokens, int c, int h_lat, int w_lat,
                                cudaStream_t stream) {
  TELA_CHECK(chw && tokens && c > 0 && (h_lat % 2) == 0 && (w_lat % 2) == 0,
             "krea2::patchify_2x2_chw_to_tokens: invalid args");
  const std::size_t total = std::size_t(c) * h_lat * w_lat;
  patchify_2x2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(chw, tokens, c, h_lat, w_lat);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_2x2_tokens_to_chw(const __nv_bfloat16* tokens, float* chw, int c, int h_lat, int w_lat,
                                  cudaStream_t stream) {
  TELA_CHECK(tokens && chw && c > 0 && (h_lat % 2) == 0 && (w_lat % 2) == 0,
             "krea2::unpatchify_2x2_tokens_to_chw: invalid args");
  const std::size_t total = std::size_t(c) * h_lat * w_lat;
  unpatchify_2x2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(tokens, chw, c, h_lat, w_lat);
  CUDA_CHECK(cudaGetLastError());
}

void fill_normal_philox(float* dst, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(dst, count, seed, 0, stream);
}

void cfg_combine_f32(const float* v_cond, const float* v_uncond, float cfg_scale, float* v_out, std::size_t count,
                     cudaStream_t stream) {
  TELA_CHECK(v_cond && v_uncond && v_out && count > 0, "krea2::cfg_combine_f32: invalid args");
  cfg_combine_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(v_cond, v_uncond, cfg_scale, v_out,
                                                                                 count);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const float* v, float dt, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(z && v && count > 0, "krea2::euler_step_f32: invalid args");
  euler_step_f32_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(z, v, dt, count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::models::krea2::kernels
