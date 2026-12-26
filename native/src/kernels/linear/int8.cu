#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"
#if defined(TELA_ROCM)
#include "kernels/linear/int8_rocm_wmma.cuh"
#else
#include "kernels/linear/int8_sm75.h"
#endif
#include "kernels/linear/linear.h"
#include "kernels/norm/find_mod.cuh"

#if !defined(TELA_ROCM)
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#endif

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tela::linear {

namespace {

constexpr int group = 256;
constexpr int warps = 7;
constexpr int half_warps = warps * 2;
constexpr int max_passes = 8;
constexpr int norm_warps = 7;
constexpr int norm_half_warps = norm_warps * 2;
constexpr int max_norm_passes = 4;
constexpr int smem_group_stride = k_convrot_group16_smem_stride;
constexpr unsigned all_lanes = 0xffffffffu;

__device__ __forceinline__ void unpack_bf16_ptr(uint4 raw, float* dst) {
  const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(p[i]);
    dst[2 * i] = pair.x;
    dst[2 * i + 1] = pair.y;
  }
}

template <Input In>
struct Activations {
  const __nv_bfloat16* x;
  template <bool Hint = true>
  __device__ void load_impl(int row, int col, int cols, float (&v)[16]) const {
    if constexpr (Hint) {
      const std::uint64_t pol = l2::policy<l2::Evict::first>();
      if constexpr (In == Input::plain) {
        const __nv_bfloat16* base = x + std::size_t(row) * cols + col;
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
      } else if constexpr (In == Input::gelu_tanh) {
        const __nv_bfloat16* base = x + std::size_t(row) * cols + col;
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
#pragma unroll
        for (int k = 0; k < 16; ++k) v[k] = gelu_tanh_f32(v[k]);
      } else {
        const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
        float up[8];
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + col, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + cols + col, pol), up);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = swiglu(v[k], up[k]);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + col + 8, pol), v + 8);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + cols + col + 8, pol), up);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k + 8] = swiglu(v[k + 8], up[k]);
      }
    } else {
      float a[8], b[8];
      read_input8(In, x, row, col, cols, a);
      read_input8(In, x, row, col + 8, cols, b);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = a[i], v[i + 8] = b[i];
    }
  }
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const { load_impl<true>(row, col, cols, v); }
};
template <class T>
inline constexpr bool k_is_activations = false;
template <Input In>
inline constexpr bool k_is_activations<Activations<In>> = true;

struct Weights {
  const float* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const float4* p = reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  }
};
struct WeightsF16 {
  const __half* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const __half* base = w + std::size_t(row) * cols + col;
    auto unpack8 = [](uint4 raw, float* dst) {
      const auto* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 pair = __half22float2(p[i]);
        dst[2 * i] = pair.x;
        dst[2 * i + 1] = pair.y;
      }
    };
    unpack8(l2::ld_stream<l2::Evict::first>(base, pol), v);
    unpack8(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
  }
};
struct WeightsBf16 {
  const __nv_bfloat16* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* base = w + std::size_t(row) * cols + col;
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
  }
};

__device__ float noise(std::uint64_t i, std::uint64_t seed) {
  const std::uint64_t key = i + seed;
  const std::uint32_t state = (std::uint32_t(key) ^ std::uint32_t(key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8) * 0x1.0p-24f;
}

using tela::kernels::pack_s8x4;

__device__ __forceinline__ void store_q16_cs(const float (&v)[16], float inv_scale, std::int8_t* dst) {
  const uint4 packed = tela::kernels::pack_s8x16(v, inv_scale);
  l2::store_f32x4_cs(reinterpret_cast<float*>(dst), *reinterpret_cast<const float4*>(&packed));
}

template <int Passes, int Warps = warps, bool Stochastic = false, class Load>
__global__ void __launch_bounds__(Warps * 32, (Passes <= 2 && Warps <= 8) ? 4 : (Passes <= 6 ? 2 : 1))
    quantize_rows(Load load, std::int8_t* codes, float* scale, int cols, std::uint64_t seed) {
  constexpr int k_hw = Warps * 2;
  __shared__ float warp_peak[Warps];
  __shared__ float scratch[k_hw * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    if constexpr (k_is_activations<Load> && Passes > 4) load.template load_impl<false>(row, g * group + 16 * t, cols, v[p]);
    else load(row, g * group + 16 * t, cols, v[p]);
    rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    // Prevents ptxas hoisting pass p+1 loads across rotate_group16 (0 spills on sm_120).
#if !defined(TELA_ROCM)
    if constexpr (Passes > 1) asm volatile("" : "+f"(peak));
#endif
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < Warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    if constexpr (!Stochastic) {
      store_q16_cs(v[p], inverse, codes + at);
    } else {
      auto q1 = [&](int j) -> std::uint32_t {
        const float r = floorf(v[p][j] * inverse + noise(at + j, seed));
        return static_cast<std::uint32_t>(static_cast<int>(fminf(127.f, fmaxf(-127.f, r))));
      };
      auto pack4 = [&](int o) -> std::uint32_t {
        const std::uint32_t lo = __byte_perm(q1(o), q1(o + 1), 0x0040);
        const std::uint32_t hi = __byte_perm(q1(o + 2), q1(o + 3), 0x0040);
        return __byte_perm(lo, hi, 0x5410);
      };
      const uint4 packed = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
      l2::store_f32x4_cs(reinterpret_cast<float*>(codes + at), *reinterpret_cast<const float4*>(&packed));
    }
  }
}

__global__ void __launch_bounds__(warps * 32, 4)
    quantize_rows_pair_g21(const __nv_bfloat16* __restrict__ x, int rows, std::int8_t* __restrict__ codes,
                           float* __restrict__ scale, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  __shared__ float warp_peak[2][warps];
  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  auto load_vec16 = [&](int r, int g, float (&dst)[16]) {
    const __nv_bfloat16* p = x + std::size_t(r) * cols + g * group + 16 * t;
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(p, pol), dst);
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(p + 8, pol), dst + 8);
  };

  float va[16], vb[16];
  load_vec16(idx0, hw, va);
  const bool b_is_row0 = (hw < 7);
  const bool b_valid = b_is_row0 || has1;
  if (b_valid) load_vec16(b_is_row0 ? idx0 : idx1, b_is_row0 ? (14 + hw) : (hw - 7), vb);
  rotate_group16(va, sm, t, half_mask);
  if (b_valid) rotate_group16(vb, sm, t, half_mask);

  float peak0 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(va[j]));
  if (b_is_row0) {
#pragma unroll
    for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(vb[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak0 = fmaxf(peak0, __shfl_xor_sync(all_lanes, peak0, offset));
  if (lane == 0) warp_peak[0][warp] = peak0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < warps; ++w) peak0 = fmaxf(peak0, warp_peak[0][w]);
  const float top0 = fmaxf(peak0, 1e-30f), inv0 = 127.f / top0;
  if (tid == 0) scale[idx0] = top0 / 127.f;
  store_q16_cs(va, inv0, codes + std::size_t(idx0) * cols + hw * group + 16 * t);
  if (b_is_row0) store_q16_cs(vb, inv0, codes + std::size_t(idx0) * cols + (14 + hw) * group + 16 * t);

  if (has1) {
    load_vec16(idx1, 7 + hw, va);
    rotate_group16(va, sm, t, half_mask);
    float peak1 = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(va[j]));
    if (!b_is_row0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(vb[j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak1 = fmaxf(peak1, __shfl_xor_sync(all_lanes, peak1, offset));
    if (lane == 0) warp_peak[1][warp] = peak1;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < warps; ++w) peak1 = fmaxf(peak1, warp_peak[1][w]);
    const float top1 = fmaxf(peak1, 1e-30f), inv1 = 127.f / top1;
    if (tid == 0) scale[idx1] = top1 / 127.f;
    store_q16_cs(va, inv1, codes + std::size_t(idx1) * cols + (7 + hw) * group + 16 * t);
    if (!b_is_row0) store_q16_cs(vb, inv1, codes + std::size_t(idx1) * cols + (hw - 7) * group + 16 * t);
  }
}

template <bool Stochastic = false, class Load>
__global__ void __launch_bounds__(warps * 32, 2)
    quantize_rows_wide(Load load, std::int8_t* codes, float* scale, int cols, std::uint64_t seed) {
  __shared__ float warp_peak[warps];
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = int(blockIdx.x), warp = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32;
  const int n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  float peak = 0.f;
  for (int g = hw; g < n_groups; g += half_warps) {
    float v[16];
    load(row, g * group + 16 * t, cols, v);
    rotate_group16(v, sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
  for (int g = hw; g < n_groups; g += half_warps) {
    float v[16];
    load(row, g * group + 16 * t, cols, v);
    rotate_group16(v, sm, t, half_mask);
    const std::size_t at = std::size_t(row) * cols + std::size_t(g) * group + 16 * t;
    if constexpr (!Stochastic) {
      store_q16_cs(v, inverse, codes + at);
    } else {
      auto q1 = [&](int j) -> std::uint32_t {
        const float r = floorf(v[j] * inverse + noise(at + j, seed));
        return static_cast<std::uint32_t>(static_cast<int>(fminf(127.f, fmaxf(-127.f, r))));
      };
      auto pack4 = [&](int o) -> std::uint32_t {
        const std::uint32_t lo = __byte_perm(q1(o), q1(o + 1), 0x0040);
        const std::uint32_t hi = __byte_perm(q1(o + 2), q1(o + 3), 0x0040);
        return __byte_perm(lo, hi, 0x5410);
      };
      const uint4 packed = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
      l2::store_f32x4_cs(reinterpret_cast<float*>(codes + at), *reinterpret_cast<const float4*>(&packed));
    }
  }
}

template <int Passes = 1, bool AllowStochastic = true, class Load>
void launch_quantize_rows(int passes, Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic,
                          std::uint64_t seed, cudaStream_t stream) {
  if (passes <= Passes) {
    if constexpr (AllowStochastic) {
      if (is_stochastic) {
        quantize_rows<Passes, warps, true><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    quantize_rows<Passes, warps, false><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < max_passes) {
    launch_quantize_rows<Passes + 1, AllowStochastic>(passes, load, codes, scale, rows, cols, is_stochastic, seed, stream);
  } else {
    if constexpr (AllowStochastic) {
      if (is_stochastic) {
        quantize_rows_wide<true><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    quantize_rows_wide<false><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <bool AllowStochastic = true, class Load>
void quantize_to(Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic, std::uint64_t seed, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  if (rows == 0) return;
  const int n_groups = cols / group;
  if constexpr (std::is_same_v<Load, Activations<Input::plain>>) {
    if (n_groups == 21 && !is_stochastic) {
      quantize_rows_pair_g21<<<div_up(rows, 2), warps * 32, 0, stream>>>(load.x, rows, codes, scale, cols);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  auto run_fixed = [&]<int P, int W>() {
    if constexpr (AllowStochastic) {
      if (is_stochastic) {
        quantize_rows<P, W, true><<<rows, W * 32, 0, stream>>>(load, codes, scale, cols, seed);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    quantize_rows<P, W, false><<<rows, W * 32, 0, stream>>>(load, codes, scale, cols, seed);
    CUDA_CHECK(cudaGetLastError());
  };
  if (n_groups == 6) { run_fixed.template operator()<1, 3>(); return; }
  if (n_groups == 8) { run_fixed.template operator()<1, 4>(); return; }
  if (n_groups == 10) { run_fixed.template operator()<1, 5>(); return; }
  if (n_groups == 12) { run_fixed.template operator()<1, 6>(); return; }
  if (n_groups == 16) { run_fixed.template operator()<1, 8>(); return; }
  if (n_groups == 18) { run_fixed.template operator()<1, 9>(); return; }
  if (n_groups == 30 || n_groups == 32) { run_fixed.template operator()<2, 8>(); return; }
  if (n_groups == 48) { run_fixed.template operator()<3, 8>(); return; }
  launch_quantize_rows<1, AllowStochastic>(div_up(n_groups, half_warps), load, codes, scale, rows, cols, is_stochastic, seed, stream);
}

__global__ void __launch_bounds__(warps * 32) dequantize_rows(const std::int8_t* codes, const float* scale, float* out, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const float row_scale = scale[row];
  for (int g = hw; g < n_groups; g += half_warps) {
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    const uint4 raw = *reinterpret_cast<const uint4*>(codes + at);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = float(c[j]) * row_scale;
    rotate_group16(v, sm, t, half_mask);
    float4* o = reinterpret_cast<float4*>(out + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]};
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

__device__ __forceinline__ void norm_pair4(const __nv_bfloat162* hp, const __nv_bfloat162* wp, float4 sh,
                                           float4 sc, float inverse, float* dst) {
  const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, 1.f + sc.x, sh.x),
                                                  fmaf(h0.y * inverse * w0.y, 1.f + sc.y, sh.y));
  const float2 f0 = __bfloat1622float2(r0);
  dst[0] = f0.x; dst[1] = f0.y;
  const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, 1.f + sc.z, sh.z),
                                                  fmaf(h1.y * inverse * w1.y, 1.f + sc.w, sh.w));
  const float2 f1 = __bfloat1622float2(r1);
  dst[2] = f1.x; dst[3] = f1.y;
}

__device__ __forceinline__ float4 ld_f4_last(const float* p, std::uint64_t pol) {
  const uint4 raw = l2::ld_cached<l2::Evict::last>(p, pol);
  return *reinterpret_cast<const float4*>(&raw);
}

// XOR bit 3 into bit 0 so both lane-indexed STS.128 and 2*t-indexed LDS.128 hit all 8 bank groups (0 bank conflicts).
__device__ __forceinline__ int swz_staged_u4(int slot) { return slot ^ ((slot >> 3) & 1); }

__device__ __forceinline__ uint4 mod_bf16x8_loaded(uint4 hraw, uint4 wraw, float4 sh0, float4 sc0p1, float4 sh1,
                                                   float4 sc1p1, float inverse) {
  const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hraw);
  const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  uint4 out;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
  {
    const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
    op[0] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc0p1.x, sh0.x),
                                  fmaf(h0.y * inverse * w0.y, sc0p1.y, sh0.y));
    const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
    op[1] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc0p1.z, sh0.z),
                                  fmaf(h1.y * inverse * w1.y, sc0p1.w, sh0.w));
  }
  {
    const float2 h0 = __bfloat1622float2(hp[2]), w0 = __bfloat1622float2(wp[2]);
    op[2] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc1p1.x, sh1.x),
                                  fmaf(h0.y * inverse * w0.y, sc1p1.y, sh1.y));
    const float2 h1 = __bfloat1622float2(hp[3]), w1 = __bfloat1622float2(wp[3]);
    op[3] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc1p1.z, sh1.z),
                                  fmaf(h1.y * inverse * w1.y, sc1p1.w, sh1.w));
  }
  return out;
}

__device__ __forceinline__ float4 add1_f4(float4 v) {
  return make_float4(1.f + v.x, 1.f + v.y, 1.f + v.z, 1.f + v.w);
}

__device__ __forceinline__ void unpack_u4_to_f16(uint4 r0, uint4 r1, float (&dst)[16]) {
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(p0[k]);
    const float2 f1 = __bfloat1622float2(p1[k]);
    dst[2 * k] = f0.x; dst[2 * k + 1] = f0.y;
    dst[8 + 2 * k] = f1.x; dst[8 + 2 * k + 1] = f1.y;
  }
}

template <bool EmitNorm>
__global__ void __launch_bounds__(norm_warps * 32, 4)
    quantize_norm_rows_pair_g21(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes,
                                float* scale, int cols, __nv_bfloat16* norm_out) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[28 * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];
  __shared__ int s_mod[2];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  uint4 held0[3], held1[3];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pf);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pf);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  if (tid == 0) {
    s_mod[0] = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
    s_mod[1] = has1 ? norm::find_mod(a.ranges, a.count, a.row_mod, row1) : s_mod[0];
  }
  __syncthreads();
  const int mod0 = s_mod[0], mod1 = s_mod[1];
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const int st_lane = swz_staged_u4(lane);
  const int st_t0 = swz_staged_u4(2 * t);
  const int st_t1 = swz_staged_u4(2 * t + 1);
  uint4 rem1[2];
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pl);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pl);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pl);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pl));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pl));
    const uint4 m0 = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    smem.staged[g * 32 + st_lane] = m0;
    if constexpr (EmitNorm) {
      l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(idx0) * cols + c),
                         *reinterpret_cast<const float4*>(&m0));
    }
    if (has1) {
      const uint4 m1 = same_mod
                           ? mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1)
                           : mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pl),
                                               add1_f4(ld_f4_last(sc_ptr1 + c, pl)),
                                               ld_f4_last(sh_ptr1 + c + 4, pl),
                                               add1_f4(ld_f4_last(sc_ptr1 + c + 4, pl)), inv1);
      if constexpr (EmitNorm) {
        l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(idx1) * cols + c),
                           *reinterpret_cast<const float4*>(&m1));
      }
      if (g0 == 0) smem.staged[(21 + warp) * 32 + st_lane] = m1;
      else rem1[g0 - 1] = m1;
    }
  }
  __syncthreads();

  float va[16], vb[16];
  unpack_u4_to_f16(smem.staged[hw * 32 + st_t0], smem.staged[hw * 32 + st_t1], va);
  const bool b_is_row0 = (hw < 7);
  const bool b_valid = b_is_row0 ? (14 + hw < n_groups) : has1;
  if (b_valid) {
    const int sslot = 14 + hw;
    unpack_u4_to_f16(smem.staged[sslot * 32 + st_t0], smem.staged[sslot * 32 + st_t1], vb);
  }
  __syncthreads();

  rotate_group16(va, sm, t, half_mask);
  if (b_valid) rotate_group16(vb, sm, t, half_mask);

  float peak0 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(va[j]));
  if (b_is_row0 && b_valid) {
#pragma unroll
    for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(vb[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak0 = fmaxf(peak0, __shfl_xor_sync(all_lanes, peak0, offset));
  if (lane == 0) warp_peak[warp] = peak0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak0 = fmaxf(peak0, warp_peak[w]);
  const float top0 = fmaxf(peak0, 1e-30f), inv_s0 = 127.f / top0;
  if (tid == 0) scale[idx0] = top0 / 127.f;
  if (has1) {
    smem.staged[warp * 32 + st_lane] = rem1[0];
    if (14 + warp < n_groups) smem.staged[(7 + warp) * 32 + st_lane] = rem1[1];
  }
  store_q16_cs(va, inv_s0, codes + std::size_t(idx0) * cols + hw * group + 16 * t);
  if (b_is_row0 && b_valid) {
    store_q16_cs(vb, inv_s0, codes + std::size_t(idx0) * cols + (14 + hw) * group + 16 * t);
  }

  if (has1) {
    __syncthreads();
    const int g1 = 7 + hw;
    const bool c_valid = (g1 < n_groups);
    if (c_valid) unpack_u4_to_f16(smem.staged[hw * 32 + st_t0], smem.staged[hw * 32 + st_t1], va);
    __syncthreads();
    if (c_valid) rotate_group16(va, sm, t, half_mask);

    float peak1 = 0.f;
    if (c_valid) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(va[j]));
    }
    if (!b_is_row0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(vb[j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak1 = fmaxf(peak1, __shfl_xor_sync(all_lanes, peak1, offset));
    if (lane == 0) warp_peak[warp] = peak1;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak1 = fmaxf(peak1, warp_peak[w]);
    const float top1 = fmaxf(peak1, 1e-30f), inv_s1 = 127.f / top1;
    if (tid == 0) scale[idx1] = top1 / 127.f;
    if (c_valid) store_q16_cs(va, inv_s1, codes + std::size_t(idx1) * cols + g1 * group + 16 * t);
    if (!b_is_row0) store_q16_cs(vb, inv_s1, codes + std::size_t(idx1) * cols + (hw - 7) * group + 16 * t);
  }
}

template <int Passes, int StridedPasses, bool EmitNorm>
__global__ void __launch_bounds__(norm_warps * 32, StridedPasses <= 3 ? 4 : 3)
    quantize_norm_rows_pair(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale,
                            int cols, __nv_bfloat16* norm_out) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[norm_warps * StridedPasses * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const int mod0 = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
  const int mod1 = norm::find_mod(a.ranges, a.count, a.row_mod, row1);
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  uint4 held0[StridedPasses], held1[StridedPasses];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pol);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pol);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  __syncthreads();
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const std::uint64_t pol_last = l2::policy<l2::Evict::last>();

  const int st_lane = swz_staged_u4(lane);
  const int st_t0 = swz_staged_u4(2 * t);
  const int st_t1 = swz_staged_u4(2 * t + 1);
#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pol_last);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pol_last);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pol_last);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pol_last));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pol_last));
    const uint4 m0 = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    smem.staged[g * 32 + st_lane] = m0;
    if constexpr (EmitNorm) {
      l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(idx0) * cols + c),
                         *reinterpret_cast<const float4*>(&m0));
    }
    if (has1) {
      if (same_mod) {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1);
      } else {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c, pol_last)), ld_f4_last(sh_ptr1 + c + 4, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c + 4, pol_last)), inv1);
      }
      if constexpr (EmitNorm) {
        l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(idx1) * cols + c),
                           *reinterpret_cast<const float4*>(&held1[g0]));
      }
    }
  }
  __syncthreads();

  auto finish_staged_row = [&](int out_idx) {
    float v[Passes][16];
    float peak = 0.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) unpack_u4_to_f16(smem.staged[g * 32 + st_t0], smem.staged[g * 32 + st_t1], v[p]);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
    if (lane == 0) warp_peak[warp] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
    const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
    if (tid == 0) scale[out_idx] = top / 127.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      store_q16_cs(v[p], inv_scale, codes + std::size_t(out_idx) * cols + g * group + 16 * t);
    }
  };

  finish_staged_row(idx0);
  if (has1) {
    __syncthreads();
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g < n_groups) smem.staged[g * 32 + st_lane] = held1[g0];
    }
    __syncthreads();
    finish_staged_row(idx1);
  }
}

template <int Passes, int StridedPasses, bool HasResidual, bool EmitNorm>
__global__ void __launch_bounds__(norm_warps * 32, (Passes <= 2 && !HasResidual) ? 4 : (Passes <= 2 ? 3 : 2))
    quantize_norm_rows(NormArgs a, __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale, int cols,
                       __nv_bfloat16* norm_out) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[Passes <= 2 ? (norm_warps * StridedPasses * 32) : 1];
  } smem;
  __shared__ float warp_sum[norm_warps], warp_peak[norm_warps];
  const int index = int(blockIdx.x), row = begin + index;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  int mod = 0;
  if (lane == 0) mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  mod = __shfl_sync(all_lanes, mod, 0);
  const std::size_t base = std::size_t(row) * cols;
  const float *row_shift = a.shift + std::size_t(mod) * a.stride, *row_scale = a.scale + std::size_t(mod) * a.stride;

  uint4 held[Passes][2];
  float sum = 0.f;
  if constexpr (Passes <= 2) {
    const int st_lane = swz_staged_u4(lane);
    const int st_t0 = swz_staged_u4(2 * t);
    const int st_t1 = swz_staged_u4(2 * t + 1);
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g >= n_groups) continue;
      const int c = g * group + 8 * lane;
      uint4 raw = *reinterpret_cast<const uint4*>(x + base + c);
      if constexpr (HasResidual) {
        const uint4 yraw = *reinterpret_cast<const uint4*>(a.y + base + c);
        const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
        auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
        const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float4 gv = __ldg(gp + q);
          const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
          const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
          hp[2 * q] = n0;
          const float2 f0 = __bfloat1622float2(n0);
          sum = fmaf(f0.x, f0.x, sum);
          sum = fmaf(f0.y, f0.y, sum);
          const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
          const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
          hp[2 * q + 1] = n1;
          const float2 f1 = __bfloat1622float2(n1);
          sum = fmaf(f1.x, f1.x, sum);
          sum = fmaf(f1.y, f1.y, sum);
        }
        *reinterpret_cast<uint4*>(x + base + c) = raw;
      } else {
        const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 hv = __bfloat1622float2(hp[k]);
          sum = fmaf(hv.x, hv.x, sum);
          sum = fmaf(hv.y, hv.y, sum);
        }
      }
      smem.staged[g * 32 + st_lane] = raw;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) {
        held[p][0] = smem.staged[g * 32 + st_t0];
        held[p][1] = smem.staged[g * 32 + st_t1];
      }
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        uint4 raw = *reinterpret_cast<const uint4*>(x + base + c);
        if constexpr (HasResidual) {
          const uint4 yraw = *reinterpret_cast<const uint4*>(a.y + base + c);
          const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
          auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
          const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float4 gv = __ldg(gp + q);
            const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
            const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
            hp[2 * q] = n0;
            const float2 f0 = __bfloat1622float2(n0);
            sum = fmaf(f0.x, f0.x, sum);
            sum = fmaf(f0.y, f0.y, sum);
            const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
            const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
            hp[2 * q + 1] = n1;
            const float2 f1 = __bfloat1622float2(n1);
            sum = fmaf(f1.x, f1.x, sum);
            sum = fmaf(f1.y, f1.y, sum);
          }
          *reinterpret_cast<uint4*>(x + base + c) = raw;
        } else {
          const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 hv = __bfloat1622float2(hp[k]);
            sum = fmaf(hv.x, hv.x, sum);
            sum = fmaf(hv.y, hv.y, sum);
          }
        }
        held[p][s] = raw;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
  }
  float total_ss = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) total_ss += warp_sum[w];
  const float inverse = rsqrtf(total_ss / float(cols) + a.eps);

  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g < n_groups) {
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(a.weight + c));
        const float4* shp = reinterpret_cast<const float4*>(row_shift + c);
        const float4* scp = reinterpret_cast<const float4*>(row_scale + c);
        if constexpr (EmitNorm) {
          const uint4 mv = mod_bf16x8_loaded(held[p][s], wraw, __ldg(shp), add1_f4(__ldg(scp)),
                                             __ldg(shp + 1), add1_f4(__ldg(scp + 1)), inverse);
          l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(index) * cols + c),
                             *reinterpret_cast<const float4*>(&mv));
          unpack_bf16_ptr(mv, &v[p][8 * s]);
        } else {
          const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&held[p][s]);
          const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
          norm_pair4(hp, wp, __ldg(shp), __ldg(scp), inverse, &v[p][8 * s]);
          norm_pair4(hp + 2, wp + 2, __ldg(shp + 1), __ldg(scp + 1), inverse, &v[p][8 * s + 4]);
        }
      }
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
    // Stops ptxas hoisting pass p+1 parameter loads ahead of pass p rotate_group16 (0 spills).
#if !defined(TELA_ROCM)
    asm volatile("" : "+f"(peak));
#endif
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
  if (tid == 0) scale[index] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g >= n_groups) continue;
    *reinterpret_cast<uint4*>(codes + std::size_t(index) * cols + g * group + 16 * t) =
        tela::kernels::pack_s8x16(v[p], inv_scale);
  }
}

template <int Passes, int StridedPasses, bool EmitNorm>
void launch_quantize_norm_exact(const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                                std::int8_t* codes, float* scale, int cols, __nv_bfloat16* norm_out,
                                cudaStream_t stream) {
  if (has_residual) {
    quantize_norm_rows<Passes, StridedPasses, true, EmitNorm><<<rows, norm_warps * 32, 0, stream>>>(
        a, x, begin, rows, codes, scale, cols, norm_out);
  } else if constexpr (Passes <= 2) {
    quantize_norm_rows_pair<Passes, StridedPasses, EmitNorm><<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(
        a, x, begin, rows, codes, scale, cols, norm_out);
  } else {
    quantize_norm_rows<Passes, StridedPasses, false, EmitNorm><<<rows, norm_warps * 32, 0, stream>>>(
        a, x, begin, rows, codes, scale, cols, norm_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_norm(int n_groups, const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                          std::int8_t* codes, float* scale, int cols, __nv_bfloat16* norm_out, cudaStream_t stream) {
  auto run = [&]<bool EmitNorm>() {
    if (n_groups <= norm_warps) {
      launch_quantize_norm_exact<1, 1, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
    } else if (n_groups <= norm_half_warps) {
      launch_quantize_norm_exact<1, 2, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
    } else if (n_groups <= norm_warps * 3) {
      if (!has_residual) {
        quantize_norm_rows_pair_g21<EmitNorm><<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(
            a, x, begin, rows, codes, scale, cols, norm_out);
        CUDA_CHECK(cudaGetLastError());
      } else {
        launch_quantize_norm_exact<2, 3, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
      }
    } else if (n_groups <= norm_half_warps * 2) {
      launch_quantize_norm_exact<2, 4, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
    } else if (n_groups <= norm_half_warps * 3) {
      launch_quantize_norm_exact<3, 1, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
    } else if (n_groups <= norm_half_warps * 4) {
      launch_quantize_norm_exact<4, 1, EmitNorm>(a, has_residual, x, begin, rows, codes, scale, cols, norm_out, stream);
    } else {
      throw std::runtime_error("int8 quantize_norm: " + std::to_string(cols) + " columns exceed its " +
                               std::to_string(group * norm_half_warps * max_norm_passes));
    }
  };
  if (norm_out != nullptr) run.template operator()<true>();
  else run.template operator()<false>();
}

#if defined(TELA_ROCM)

struct Int32Scratch {
  std::mutex mu;
  std::int32_t* ptr = nullptr;
  std::size_t cap = 0;
  int dev = -1;
  ~Int32Scratch() { release(); }
  void release_locked() noexcept {
    if (ptr) {
      int cur = -1;
      (void)cudaGetDevice(&cur);
      if (dev >= 0 && cur != dev) (void)cudaSetDevice(dev);
      (void)cudaFree(ptr);
      if (dev >= 0 && cur >= 0 && cur != dev) (void)cudaSetDevice(cur);
      ptr = nullptr;
      cap = 0;
      dev = -1;
    }
  }
  void release() noexcept {
    std::lock_guard<std::mutex> lk(mu);
    release_locked();
  }
  std::int32_t* ensure(std::size_t elems, int target_dev) {
    std::lock_guard<std::mutex> lk(mu);
    if (ptr && dev != target_dev) release_locked();
    if (elems > cap) {
      release_locked();
      cap = round_up(elems, std::size_t(1 << 20));
      dev = target_dev;
      CUDA_CHECK(cudaMalloc(&ptr, cap * sizeof(std::int32_t)));
    }
    return ptr;
  }
};

constexpr int kMaxScratchDevices = 64;

std::array<Int32Scratch, kMaxScratchDevices>& rocm_int32_scratch_table() noexcept {
  static std::array<Int32Scratch, kMaxScratchDevices> table;
  return table;
}

std::int32_t* rocm_int32_scratch(std::size_t elems) {
  int cur = 0;
  (void)cudaGetDevice(&cur);
  if (cur < 0 || cur >= kMaxScratchDevices) cur = 0;
  return rocm_int32_scratch_table()[cur].ensure(elems, cur);
}

// 轻量级 L3 常驻 BF16 分块暂存（<= 24 MiB），供原生 Dual-SwiGLU WMMA + 零 LDS ConvRot 串联使用
std::array<Int32Scratch, kMaxScratchDevices>& rocm_bf16_scratch_table() noexcept {
  static std::array<Int32Scratch, kMaxScratchDevices> table;
  return table;
}

__nv_bfloat16* rocm_bf16_scratch(std::size_t elems) {
  int cur = 0;
  (void)cudaGetDevice(&cur);
  if (cur < 0 || cur >= kMaxScratchDevices) cur = 0;
  const std::size_t words = (elems + 1) >> 1;
  return reinterpret_cast<__nv_bfloat16*>(rocm_bf16_scratch_table()[cur].ensure(words, cur));
}

inline int rocm_swiglu_bf16_chunk_m(int m, int h, int k) {
  const std::size_t w_bytes = std::size_t(2 * h) * std::size_t(k);
  const std::size_t row_bytes = std::size_t(h) * sizeof(__nv_bfloat16);
  // 小权重层（如 Video VAE <= 36 MiB）压在 24 MiB 内让权重与 BF16 同时驻留 L3；
  // 大权重层（如 H3 DiT FC1 147 MiB）按空闲显存放宽至 224~448 MiB（8192~16384 行），避免重复读取 HBM 权重，同时比旧 INT32 省 4x 显存。
  if (w_bytes <= (36ull << 20)) {
    const int by_l3 = static_cast<int>((24ull << 20) / std::max<std::size_t>(row_bytes, 1));
    const int cm = std::clamp((by_l3 / 128) * 128, 256, 2048);
    return std::min(m, cm);
  }
  std::size_t free_b = 0, total_b = 0;
  std::size_t max_bytes = 128ull << 20;
  int max_rows = 4096;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    if (free_b >= (1536ull << 20)) {
      max_bytes = 448ull << 20;
      max_rows = 16384;
    } else if (free_b >= (768ull << 20)) {
      max_bytes = 224ull << 20;
      max_rows = 8192;
    }
  }
  const int by_mem = static_cast<int>(max_bytes / std::max<std::size_t>(row_bytes, 1));
  const int aligned = std::max(256, (by_mem / 128) * 128);
  return std::min(m, std::min(max_rows, aligned));
}

inline int rocm_int8_chunk_m(int m, int n, int k) {
  // 当权重矩阵可常驻 AMD Infinity Cache（<= 36 MiB）且行数较大时，将 INT32 累加缓冲压在 24 MiB 内（128 行对齐、上限 1024 行），
  // 让权重与 INT32 输出同时命中末级缓存，避免大块 INT32 写穿 HBM 再回读；大权重层（如 DiT > 36 MiB）保持大块减少权重重复读取。
  const std::size_t w_bytes = std::size_t(n) * std::size_t(k);
  const std::size_t row_bytes = std::size_t(n) * sizeof(std::int32_t);
  if (w_bytes <= (36ull << 20) && m > 1024) {
    const int by_l3 = static_cast<int>((24ull << 20) / std::max<std::size_t>(row_bytes, 1));
    const int cm = std::clamp((by_l3 / 128) * 128, 384, 1024);
    return std::min(m, cm);
  }
  // 按设备剩余显存自适应放宽分块：空闲 >= 2 GiB 时放宽至 896 MiB / 16384 行，减少碎片调用与权重重复读取；
  // 低显存场景（如 24 GiB 卡长片）自动回落 224 MiB 防止 OOM。
  std::size_t free_b = 0, total_b = 0;
  std::size_t max_bytes = 224ull << 20;
  int max_rows = 4096;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    if (free_b >= (2048ull << 20)) {
      max_bytes = 896ull << 20;
      max_rows = 16384;
    } else if (free_b >= (1024ull << 20)) {
      max_bytes = 448ull << 20;
      max_rows = 8192;
    }
  }
  const int by_mem = static_cast<int>(max_bytes / std::max<std::size_t>(row_bytes, 1));
  const int aligned = std::max(512, (by_mem / 256) * 256);
  return std::min(m, std::min(max_rows, aligned));
}

struct SwiGluAccLoader {
  const std::int32_t* acc;
  const float* x_scale;
  const float* w_scale;
  const __nv_bfloat16* bias;
  __nv_bfloat16* act_out;
  const float* branch_f32 = nullptr;

  __device__ void operator()(int row, int col, int h, float (&v)[16]) const {
    const std::size_t row_off = std::size_t(row) * (2 * h);
    const float xs = x_scale[row];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = col + i * 4;
      const ::int4 a4 = *reinterpret_cast<const ::int4*>(acc + row_off + c);
      const ::int4 b4 = *reinterpret_cast<const ::int4*>(acc + row_off + h + c);
      const float4 wsa = *reinterpret_cast<const float4*>(w_scale + c);
      const float4 wsb = *reinterpret_cast<const float4*>(w_scale + h + c);
      float a0 = static_cast<float>(a4.x) * (xs * wsa.x), b0 = static_cast<float>(b4.x) * (xs * wsb.x);
      float a1 = static_cast<float>(a4.y) * (xs * wsa.y), b1 = static_cast<float>(b4.y) * (xs * wsb.y);
      float a2 = static_cast<float>(a4.z) * (xs * wsa.z), b2 = static_cast<float>(b4.z) * (xs * wsb.z);
      float a3 = static_cast<float>(a4.w) * (xs * wsa.w), b3 = static_cast<float>(b4.w) * (xs * wsb.w);
      if (bias) {
        const uint2 ba = *reinterpret_cast<const uint2*>(bias + c);
        const uint2 bb = *reinterpret_cast<const uint2*>(bias + h + c);
        const float2 ba01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ba.x));
        const float2 ba23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ba.y));
        const float2 bb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bb.x));
        const float2 bb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bb.y));
        a0 += ba01.x; a1 += ba01.y; a2 += ba23.x; a3 += ba23.y;
        b0 += bb01.x; b1 += bb01.y; b2 += bb23.x; b3 += bb23.y;
      }
      if (branch_f32) {
        const float4 fa = *reinterpret_cast<const float4*>(branch_f32 + row_off + c);
        const float4 fb = *reinterpret_cast<const float4*>(branch_f32 + row_off + h + c);
        a0 += fa.x; a1 += fa.y; a2 += fa.z; a3 += fa.w;
        b0 += fb.x; b1 += fb.y; b2 += fb.z; b3 += fb.w;
      }
      const float s0 = swiglu(a0, b0), s1 = swiglu(a1, b1), s2 = swiglu(a2, b2), s3 = swiglu(a3, b3);
      v[i * 4 + 0] = s0;
      v[i * 4 + 1] = s1;
      v[i * 4 + 2] = s2;
      v[i * 4 + 3] = s3;
      if (act_out) {
        uint2 out2;
        *reinterpret_cast<__nv_bfloat162*>(&out2.x) = __floats2bfloat162_rn(s0, s1);
        *reinterpret_cast<__nv_bfloat162*>(&out2.y) = __floats2bfloat162_rn(s2, s3);
        *reinterpret_cast<uint2*>(act_out + std::size_t(row) * h + c) = out2;
      }
    }
  }
};

__global__ void int8_dequant_epilogue_vec4_kernel(const std::int32_t* __restrict__ acc,
                                                  const float* __restrict__ x_scale,
                                                  const float* __restrict__ w_scale,
                                                  const __nv_bfloat16* __restrict__ bias,
                                                  __nv_bfloat16* __restrict__ y,
                                                  int m, int n) {
  const int row = static_cast<int>(blockIdx.y);
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col4 << 2;
  if (row >= m || col >= n) return;
  const std::size_t off = std::size_t(row) * n + col;
  const ::int4 a = *reinterpret_cast<const ::int4*>(acc + off);
  const float4 ws = *reinterpret_cast<const float4*>(w_scale + col);
  const float xs = x_scale[row];
  float v0 = static_cast<float>(a.x) * (xs * ws.x);
  float v1 = static_cast<float>(a.y) * (xs * ws.y);
  float v2 = static_cast<float>(a.z) * (xs * ws.z);
  float v3 = static_cast<float>(a.w) * (xs * ws.w);
  if (bias) {
    const uint2 b4 = *reinterpret_cast<const uint2*>(bias + col);
    const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.x));
    const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.y));
    v0 += b01.x;
    v1 += b01.y;
    v2 += b23.x;
    v3 += b23.y;
  }
  uint2 out;
  *reinterpret_cast<__nv_bfloat162*>(&out.x) = __floats2bfloat162_rn(v0, v1);
  *reinterpret_cast<__nv_bfloat162*>(&out.y) = __floats2bfloat162_rn(v2, v3);
  *reinterpret_cast<uint2*>(y + off) = out;
}

__global__ void int8_dequant_epilogue_kernel(const std::int32_t* __restrict__ acc,
                                             const float* __restrict__ x_scale,
                                             const float* __restrict__ w_scale,
                                             const __nv_bfloat16* __restrict__ bias,
                                             __nv_bfloat16* __restrict__ y,
                                             int m, int n) {
  const int row = static_cast<int>(blockIdx.y);
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;
  const std::size_t idx = std::size_t(row) * n + col;
  float val = static_cast<float>(acc[idx]) * (x_scale[row] * w_scale[col]);
  if (bias) val += __bfloat162float(bias[col]);
  y[idx] = __float2bfloat16_rn(val);
}

__global__ void int8_gate_epilogue_vec4_kernel(const std::int32_t* __restrict__ acc,
                                               const float* __restrict__ x_scale,
                                               const float* __restrict__ w_scale,
                                               const __nv_bfloat16* __restrict__ bias,
                                               const float* __restrict__ gate_table,
                                               int gate_stride,
                                               const norm::Range* ranges,
                                               int range_count,
                                               const std::int32_t* row_mod,
                                               int begin,
                                               __nv_bfloat16* __restrict__ h,
                                               int m, int n) {
  const int row = static_cast<int>(blockIdx.y);
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col4 << 2;
  if (row >= m || col >= n) return;
  const int mod = norm::find_mod(ranges, range_count, row_mod, begin + row);
  const float4 g = *reinterpret_cast<const float4*>(gate_table + std::size_t(mod) * gate_stride + col);
  const std::size_t off = std::size_t(row) * n + col;
  const ::int4 a = *reinterpret_cast<const ::int4*>(acc + off);
  const float4 ws = *reinterpret_cast<const float4*>(w_scale + col);
  const float xs = x_scale[row];
  float v0 = static_cast<float>(a.x) * (xs * ws.x);
  float v1 = static_cast<float>(a.y) * (xs * ws.y);
  float v2 = static_cast<float>(a.z) * (xs * ws.z);
  float v3 = static_cast<float>(a.w) * (xs * ws.w);
  if (bias) {
    const uint2 b4 = *reinterpret_cast<const uint2*>(bias + col);
    const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.x));
    const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b4.y));
    v0 += b01.x;
    v1 += b01.y;
    v2 += b23.x;
    v3 += b23.y;
  }
  __nv_bfloat16* dst = h + std::size_t(begin + row) * n + col;
  const uint2 cur = *reinterpret_cast<const uint2*>(dst);
  const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
  const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
  uint2 out;
  *reinterpret_cast<__nv_bfloat162*>(&out.x) = __floats2bfloat162_rn(fmaf(g.x, v0, c01.x), fmaf(g.y, v1, c01.y));
  *reinterpret_cast<__nv_bfloat162*>(&out.y) = __floats2bfloat162_rn(fmaf(g.z, v2, c23.x), fmaf(g.w, v3, c23.y));
  *reinterpret_cast<uint2*>(dst) = out;
}

__global__ void int8_swiglu_epilogue_vec4_kernel(const std::int32_t* __restrict__ acc,
                                                 const float* __restrict__ x_scale,
                                                 const float* __restrict__ w_scale,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 __nv_bfloat16* __restrict__ y,
                                                 int m, int h) {
  const int row = static_cast<int>(blockIdx.y);
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col4 << 2;
  if (row >= m || col >= h) return;
  const std::size_t row_off = std::size_t(row) * (2 * h);
  const ::int4 a4 = *reinterpret_cast<const ::int4*>(acc + row_off + col);
  const ::int4 b4 = *reinterpret_cast<const ::int4*>(acc + row_off + h + col);
  const float4 wsa = *reinterpret_cast<const float4*>(w_scale + col);
  const float4 wsb = *reinterpret_cast<const float4*>(w_scale + h + col);
  const float xs = x_scale[row];
  float a0 = static_cast<float>(a4.x) * (xs * wsa.x), b0 = static_cast<float>(b4.x) * (xs * wsb.x);
  float a1 = static_cast<float>(a4.y) * (xs * wsa.y), b1 = static_cast<float>(b4.y) * (xs * wsb.y);
  float a2 = static_cast<float>(a4.z) * (xs * wsa.z), b2 = static_cast<float>(b4.z) * (xs * wsb.z);
  float a3 = static_cast<float>(a4.w) * (xs * wsa.w), b3 = static_cast<float>(b4.w) * (xs * wsb.w);
  if (bias) {
    const uint2 ba = *reinterpret_cast<const uint2*>(bias + col);
    const uint2 bb = *reinterpret_cast<const uint2*>(bias + h + col);
    const float2 ba01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ba.x));
    const float2 ba23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ba.y));
    const float2 bb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bb.x));
    const float2 bb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bb.y));
    a0 += ba01.x; a1 += ba01.y; a2 += ba23.x; a3 += ba23.y;
    b0 += bb01.x; b1 += bb01.y; b2 += bb23.x; b3 += bb23.y;
  }
  uint2 out;
  *reinterpret_cast<__nv_bfloat162*>(&out.x) = __floats2bfloat162_rn(swiglu(a0, b0), swiglu(a1, b1));
  *reinterpret_cast<__nv_bfloat162*>(&out.y) = __floats2bfloat162_rn(swiglu(a2, b2), swiglu(a3, b3));
  *reinterpret_cast<uint2*>(y + std::size_t(row) * h + col) = out;
}

void rocm_int8_gemm_i32(const void* w_codes, const void* x_codes, std::int32_t* acc,
                        int m, int n, int k, cudaStream_t stream) {
  dense_gemm(DenseGemm{.w = w_codes,
                       .x = x_codes,
                       .y = acc,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = CUDA_R_8I,
                       .cd_type = CUDA_R_32I,
                       .compute = CUBLAS_COMPUTE_32I,
                       .alpha = 1.f,
                       .beta = 0.f,
                       .trans_w = true,
                       .trans_x = false},
             stream);
}

#else
struct GemmBase {
  using Output = cutlass::bfloat16_t;
  using Layout = cutlass::layout::RowMajor;
  static constexpr int align = 16;
  static constexpr int align_out = 128 / cutlass::sizeof_bits<Output>::value;
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, WarpTile, Output, align_out, 1>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, cute::Stride<cute::_1, cute::_0, int32_t>>;
  using ColumnScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Output, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Times = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Plus = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
                                                                cute::Stride<int64_t, cute::_1, int64_t>>;
  using ByRow = cutlass::epilogue::threadblock::Sm80EVT<Times, Accumulator, RowScale>;
  using ByColumn = cutlass::epilogue::threadblock::Sm80EVT<Times, ByRow, ColumnScale>;
  using WithBias = cutlass::epilogue::threadblock::Sm80EVT<Plus, ByColumn, Bias>;

  template <class Epilogue, int SwizzleN = 8>
  using AdapterFor = cutlass::gemm::device::GemmUniversalAdapter<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      std::int8_t, Layout, cutlass::ComplexTransform::kNone, align,
      std::int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, align,
      Output, Layout, align_out, std::int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, WarpTile,
      Instruction, Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, 3,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel>;
};

template <int SwizzleN>
struct Gemm : GemmBase {
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, WithBias>;
  using Adapter = AdapterFor<Epilogue, SwizzleN>;
};

struct DualSwiGLU {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

  static_assert(IteratorB::ThreadMap::Iterations::kContiguous == 1, "expected contiguous-1 B thread map");
  static_assert(IteratorB::ThreadMap::Delta::kStrided * IteratorB::ThreadMap::Iterations::kStrided == 32,
                "expected 32-col warp-raked B map so no thread straddles the 128-col gate/up split");

  static constexpr int epi_stride = 132;  // 128 + 4 float padding eliminates shared-memory bank conflicts
  struct EpiStorage {
    float gate[32][epi_stride];
    float up[32][epi_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage), "epilogue must reuse mainloop smem");
};

__global__ void __launch_bounds__(256, 1)
dual_swiglu_kernel(int m, int h, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLU::SharedStorage*>(smem_raw);

  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 128 >= h) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DualSwiGLU::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLU::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DualSwiGLU::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  const int c0_b = DualSwiGLU::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (w + std::int64_t(h - 128) * k) : w;
  DualSwiGLU::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                               cutlass::MatrixCoord(0, bn * 128));

  DualSwiGLU::Mma mma(smem.main_loop, tid, warp, lane);
  DualSwiGLU::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
  float (*dst_tile)[DualSwiGLU::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
    ws0[ni] = ws.x, ws1[ni] = ws.y;
    if (bias) {
      const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
      b0[ni] = bp.x, b1[ni] = bp.y;
    } else {
      b0[ni] = 0.f, b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<float2*>(&dst_tile[r0_loc][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                              float(d[1]) * xs0 * ws1[ni] + b1[ni]};
      *reinterpret_cast<float2*>(&dst_tile[r1_loc][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                              float(d[3]) * xs1 * ws1[ni] + b1[ni]};
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const int r_loc = w * 16 + row_in_step;
      const int r_glob = bm * 128 + w * 64 + mi * 16 + row_in_step;
      if (r_glob < m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec]);
        const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec + 4]);
        const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec]);
        const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec + 4]);
        uint4 vo;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                      __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
        po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                      __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
        po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                      __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
        po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                      __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
        l2::st16<l2::Evict::first>(y + std::size_t(r_glob) * h + bn * 128 + col_vec, vo, l2::policy<l2::Evict::first>());
      }
    }
    if (mi < 3) __syncthreads();
  }
}

struct DirectGemm {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;

  static constexpr int epi_stride = 264;
  static constexpr int epi_f32_stride = 260;
  struct EpiStorage {
    __nv_bfloat16 bf16[32][epi_stride];
  };
  struct EpiF32Storage {
    float f32[32][epi_f32_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
    EpiF32Storage epi_f32;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage));
  static_assert(sizeof(EpiF32Storage) <= sizeof(typename Mma::SharedStorage));
};

__device__ __forceinline__ uint2 pack_f16x4(float a, float b, float c, float d) {
  const __half2 h0 = __floats2half2_rn(a, b);
  const __half2 h1 = __floats2half2_rn(c, d);
  return make_uint2(*reinterpret_cast<const std::uint32_t*>(&h0), *reinterpret_cast<const std::uint32_t*>(&h1));
}

template <int SwizzleN>
__global__ void __launch_bounds__(256, 1)
direct_gemm_qkv_rope_f16_kernel(int m, int n, int k,
                                const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                                const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                                const __nv_bfloat16* __restrict__ bias, int8::QkvRopeD256 rope,
                                __half* __restrict__ y_f16, int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DirectGemm::SharedStorage*>(smem_raw);

  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN> swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 256 >= n) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DirectGemm::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DirectGemm::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DirectGemm::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  DirectGemm::IteratorB iter_b(params_b, const_cast<std::int8_t*>(w), cutlass::MatrixCoord(k, n), tid,
                               cutlass::MatrixCoord(0, bn * 256));

  DirectGemm::Mma mma(smem.main_loop, tid, warp, lane);
  DirectGemm::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = bn * 256 + wn * 64;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    const float2 ws = __ldg(reinterpret_cast<const float2*>(w_scale + col));
    ws0[ni] = ws.x, ws1[ni] = ws.y;
    if (bias) {
      const float2 bp = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bias + col)));
      b0[ni] = bp.x, b1[ni] = bp.y;
    } else {
      b0[ni] = 0.f, b1[ni] = 0.f;
    }
  }

  const bool is_q = (bn < rope.heads);
  const bool is_qk = (bn < 2 * rope.heads);
  const int j = lane * 4;
  float2 nw0{}, nw1{}, nw2{}, nw3{};
  if (is_qk) {
    const __nv_bfloat16* const nw = is_q ? rope.norm_q_w : rope.norm_k_w;
    const uint2 wn0 = __ldg(reinterpret_cast<const uint2*>(nw + j));
    const uint2 wn1 = __ldg(reinterpret_cast<const uint2*>(nw + 128 + j));
    const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wn0);
    const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wn1);
    nw0 = __bfloat1622float2(wp0[0]);
    nw1 = __bfloat1622float2(wp0[1]);
    nw2 = __bfloat1622float2(wp1[0]);
    nw3 = __bfloat1622float2(wp1[1]);
  }
  const float q_mul = is_q ? rope.q_scale : 1.0f;

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = wn * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<float2*>(&smem.epi_f32.f32[r0_loc][c_loc]) = {
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[0]), xs0), ws0[ni]), b0[ni]),
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[1]), xs0), ws1[ni]), b1[ni])};
      *reinterpret_cast<float2*>(&smem.epi_f32.f32[r1_loc][c_loc]) = {
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[2]), xs1), ws0[ni]), b0[ni]),
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[3]), xs1), ws1[ni]), b1[ni])};
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r_loc = warp + step * 8;
      const int w_m = r_loc >> 4, r_in_16 = r_loc & 15;
      const int r_glob = bm * 128 + w_m * 64 + mi * 16 + r_in_16;
      if (r_glob < m) {
        const float4 a4 = *reinterpret_cast<const float4*>(&smem.epi_f32.f32[r_loc][j]);
        const float4 b4 = *reinterpret_cast<const float4*>(&smem.epi_f32.f32[r_loc][128 + j]);
        __half* const dst = y_f16 + std::size_t(r_glob) * n + bn * 256;
        if (!is_qk) {
          *reinterpret_cast<uint2*>(dst + j) = pack_f16x4(a4.x, a4.y, a4.z, a4.w);
          *reinterpret_cast<uint2*>(dst + 128 + j) = pack_f16x4(b4.x, b4.y, b4.z, b4.w);
        } else {
          float ss = fmaf(a4.x, a4.x, fmaf(a4.y, a4.y, fmaf(a4.z, a4.z, fmaf(a4.w, a4.w,
                     fmaf(b4.x, b4.x, fmaf(b4.y, b4.y, fmaf(b4.z, b4.z, b4.w * b4.w)))))));
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(all_lanes, ss, off);
          const float inv = rsqrtf(ss * (1.0f / 256.0f) + rope.eps) * q_mul;
          const float x0 = a4.x * inv * nw0.x, x1 = a4.y * inv * nw0.y;
          const float x2 = a4.z * inv * nw1.x, x3 = a4.w * inv * nw1.y;
          const float y0 = b4.x * inv * nw2.x, y1 = b4.y * inv * nw2.y;
          const float y2 = b4.z * inv * nw3.x, y3 = b4.w * inv * nw3.y;
          const std::size_t roff = std::size_t(r_glob) * 128 + j;
          const float4 cs = __ldg(reinterpret_cast<const float4*>(rope.cos_tbl + roff));
          const float4 sn = __ldg(reinterpret_cast<const float4*>(rope.sin_tbl + roff));
          *reinterpret_cast<uint2*>(dst + j) =
              pack_f16x4(fmaf(x0, cs.x, -y0 * sn.x), fmaf(x1, cs.y, -y1 * sn.y),
                         fmaf(x2, cs.z, -y2 * sn.z), fmaf(x3, cs.w, -y3 * sn.w));
          *reinterpret_cast<uint2*>(dst + 128 + j) =
              pack_f16x4(fmaf(y0, cs.x, x0 * sn.x), fmaf(y1, cs.y, x1 * sn.y),
                         fmaf(y2, cs.z, x2 * sn.z), fmaf(y3, cs.w, x3 * sn.w));
        }
      }
    }
    if (mi < 3) __syncthreads();
  }
}

template <bool IsGate, int SwizzleN>
__global__ void __launch_bounds__(256, 1)
direct_gemm_kernel(int m, int n, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   Gate gate, int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DirectGemm::SharedStorage*>(smem_raw);

  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN> swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 256 >= n) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DirectGemm::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DirectGemm::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DirectGemm::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  DirectGemm::IteratorB iter_b(params_b, const_cast<std::int8_t*>(w), cutlass::MatrixCoord(k, n), tid,
                               cutlass::MatrixCoord(0, bn * 256));

  DirectGemm::Mma mma(smem.main_loop, tid, warp, lane);
  DirectGemm::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = bn * 256 + wn * 64;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    if (col < n) {
      const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
      ws0[ni] = ws.x, ws1[ni] = ws.y;
      if (bias) {
        const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
        b0[ni] = bp.x, b1[ni] = bp.y;
      } else {
        b0[ni] = 0.f, b1[ni] = 0.f;
      }
    } else {
      ws0[ni] = ws1[ni] = b0[ni] = b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const int c_glob = bn * 256 + lane * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = wn * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<__nv_bfloat162*>(&smem.epi.bf16[r0_loc][c_loc]) = __floats2bfloat162_rn(
          fmaf(__fmul_rn(float(d[0]), xs0), ws0[ni], b0[ni]),
          fmaf(__fmul_rn(float(d[1]), xs0), ws1[ni], b1[ni]));
      *reinterpret_cast<__nv_bfloat162*>(&smem.epi.bf16[r1_loc][c_loc]) = __floats2bfloat162_rn(
          fmaf(__fmul_rn(float(d[2]), xs1), ws0[ni], b0[ni]),
          fmaf(__fmul_rn(float(d[3]), xs1), ws1[ni], b1[ni]));
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r_loc = warp + step * 8;
      const int w_m = r_loc >> 4, r_in_16 = r_loc & 15;
      const int r_glob = bm * 128 + w_m * 64 + mi * 16 + r_in_16;
      if (r_glob < m) {
        int mod = 0;
        if constexpr (IsGate) {
          if (lane == 0) mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + r_glob);
          mod = __shfl_sync(all_lanes, mod, 0);
        }
        if (c_glob < n) {
          const uint4 vo = *reinterpret_cast<const uint4*>(&smem.epi.bf16[r_loc][lane * 8]);
          if constexpr (!IsGate) {
            l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(r_glob) * n + c_glob),
                               *reinterpret_cast<const float4*>(&vo));
          } else {
            const int h_row = gate.begin + r_glob;
            __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * n + c_glob;
            const uint4 h_raw = l2::ld_kv<l2::Evict::first>(h_ptr, pol);
            const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + c_glob;
            const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
            const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
            const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&vo);
            const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&h_raw);
            uint4 out_u;
            auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            {
              const float2 y0 = __bfloat1622float2(yp[0]), h0 = __bfloat1622float2(hp[0]);
              op[0] = __floats2bfloat162_rn(fmaf(y0.x, g0.x, h0.x), fmaf(y0.y, g0.y, h0.y));
              const float2 y1 = __bfloat1622float2(yp[1]), h1 = __bfloat1622float2(hp[1]);
              op[1] = __floats2bfloat162_rn(fmaf(y1.x, g0.z, h1.x), fmaf(y1.y, g0.w, h1.y));
            }
            {
              const float2 y2 = __bfloat1622float2(yp[2]), h2 = __bfloat1622float2(hp[2]);
              op[2] = __floats2bfloat162_rn(fmaf(y2.x, g1.x, h2.x), fmaf(y2.y, g1.y, h2.y));
              const float2 y3 = __bfloat1622float2(yp[3]), h3 = __bfloat1622float2(hp[3]);
              op[3] = __floats2bfloat162_rn(fmaf(y3.x, g1.z, h3.x), fmaf(y3.y, g1.w, h3.y));
            }
            l2::store_f32x4_cs(reinterpret_cast<float*>(h_ptr), *reinterpret_cast<const float4*>(&out_u));
          }
        }
      }
    }
    if (mi < 3) __syncthreads();
  }
}

struct DualSwiGLUQuant {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;

  static constexpr int epi_stride = 132;
  static constexpr int max_persistent_ctas = 256;
  struct EpiPair {
    __nv_bfloat16 sX1[128 * 128];
    float gate[16][epi_stride];
    float up[16][epi_stride];
  };
  struct RotStage {
    __nv_bfloat16 sX1[128 * 128];
    float rot[16 * smem_group_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiPair epi;
    RotStage rot;
  };
  static_assert(sizeof(SharedStorage) <= 73728);
  static_assert(sizeof(SharedStorage) >= 49152);
};

struct SwiGLUQuantArgs {
  int m, h, k;
  const std::int8_t* a;
  const float* x_scale;
  const std::int8_t* w;
  const float* w_scale;
  const __nv_bfloat16* bias;
  std::int8_t* fc2_codes;
  unsigned* row_peak_u32;
  float* group_peak;
  __nv_bfloat16* sx0_slots;
  __nv_bfloat16* act_out;
  SwiGLUBranch branches[k_max_swiglu_branches];
  int branch_count;
  bool small_l2;
};

__device__ __forceinline__ int swz64_off(int row, int chunk) {
  return (row * 4 + (chunk ^ ((row >> 1) & 3))) * 16;
}

__device__ __forceinline__ void issue_dual_bf16_stage(std::byte* stage_base, const __nv_bfloat16* mid,
                                                      const __nv_bfloat16* up, int m, int h, int r, int rk,
                                                      int bm_row, int bn_col, int tid) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * 256, row = idx >> 2, chunk = idx & 3;
    const int g_row = bm_row + row, col = rk + chunk * 8;
    const bool pred = (g_row < m) && (col < r);
    kernels::cp_async16(stage_base + swz64_off(row, chunk),
                        mid + std::size_t(min(g_row, m - 1)) * r + (pred ? col : 0), pred ? 16 : 0);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256, row = idx >> 2, chunk = idx & 3;
    const int g_row = (row < 128) ? (bn_col + row) : (h + bn_col + (row - 128));
    const int col = rk + chunk * 8;
    const bool pred = (col < r);
    kernels::cp_async16(stage_base + 8192 + swz64_off(row, chunk),
                        up + std::size_t(g_row) * r + (pred ? col : 0), pred ? 16 : 0);
  }
  kernels::cp_async_commit();
}

__device__ __forceinline__ void mma_dual_bf16_stage(const std::byte* stage_base, int wm, int wn, int lane,
                                                    float (&f_acc)[4][8][4]) {
  const int a_row0 = wm * 64 + (lane & 15);
  const int a_c0 = lane >> 4;
  const int b_c0 = (lane >> 3) & 1;
#pragma unroll 1
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int br = wn * 64 + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
      std::uint32_t lb[4];
      kernels::ldmatrix_x4(lb, stage_base + 8192 + swz64_off(br, ks * 2 + b_c0));
      const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        std::uint32_t fa[4];
        kernels::ldmatrix_x4(fa, stage_base + swz64_off(a_row0 + mi * 16, ks * 2 + a_c0));
        kernels::mma_m16n8k16_bf16(f_acc[mi][n0], fa, lb[0], lb[1]);
        kernels::mma_m16n8k16_bf16(f_acc[mi][n1], fa, lb[2], lb[3]);
      }
    }
  }
}

__device__ __forceinline__ void add_dual_swiglu_branches(std::byte* smem_raw,
                                                         const SwiGLUBranch (&branches)[k_max_swiglu_branches],
                                                         int branch_count, int m, int h, int bm_row, int bn_col,
                                                         int tid, int wm, int wn, int lane, float (&f_acc)[4][8][4]) {
  constexpr int k_stage_bytes = 24576;
  int st = -1;
#pragma unroll 1
  for (int bi = 0; bi < branch_count; ++bi) {
    const __nv_bfloat16* mid = (bi == 0) ? branches[0].mid
                             : (bi == 1) ? branches[1].mid
                             : (bi == 2) ? branches[2].mid
                                         : branches[3].mid;
    const __nv_bfloat16* up = (bi == 0) ? branches[0].up
                            : (bi == 1) ? branches[1].up
                            : (bi == 2) ? branches[2].up
                                        : branches[3].up;
    const int r = (bi == 0) ? branches[0].rank
                : (bi == 1) ? branches[1].rank
                : (bi == 2) ? branches[2].rank
                            : branches[3].rank;
#pragma unroll 1
    for (int rk = 0; rk < r; rk += 32) {
      if (st < 0) {
        issue_dual_bf16_stage(smem_raw, mid, up, m, h, r, rk, bm_row, bn_col, tid);
        st = 0;
      } else {
        issue_dual_bf16_stage(smem_raw + (st ^ 1) * k_stage_bytes, mid, up, m, h, r, rk, bm_row, bn_col, tid);
        kernels::cp_async_wait<1>();
        __syncthreads();
        mma_dual_bf16_stage(smem_raw + st * k_stage_bytes, wm, wn, lane, f_acc);
        __syncthreads();
        st ^= 1;
      }
    }
  }
  if (st >= 0) {
    kernels::cp_async_wait<0>();
    __syncthreads();
    mma_dual_bf16_stage(smem_raw + st * k_stage_bytes, wm, wn, lane, f_acc);
    __syncthreads();
  }
}

template <bool HasBranch, bool EmitAct, bool StreamStore>
__global__ void __launch_bounds__(256, 1)
dual_swiglu_quant_kernel(SwiGLUQuantArgs args) {
  const int m = args.m, h = args.h, k = args.k;
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLUQuant::SharedStorage*>(smem_raw);

  const int m_tiles = (m + 127) >> 7;
  const int n_groups = h >> 8;
  const int total_tiles = m_tiles * n_groups;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t4 = lane & 3;

  DualSwiGLUQuant::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLUQuant::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  const int c0_b = DualSwiGLUQuant::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (args.w + std::int64_t(h - 128) * k) : args.w;
  float (*dst_tile)[DualSwiGLUQuant::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;
  __nv_bfloat16* sx0_cta = args.sx0_slots + std::size_t(blockIdx.x) * (128 * 128);

#pragma unroll 1
  for (int tile_id = int(blockIdx.x); tile_id < total_tiles; tile_id += int(gridDim.x)) {
    const int grp_n = args.small_l2 ? 4 : 8;
    const int grp_tiles = grp_n * m_tiles;
    const int gid = tile_id / grp_tiles;
    const int first_n = gid * grp_n;
    const int gn = min(grp_n, n_groups - first_n);
    const int rem = tile_id - gid * grp_tiles;
    const std::uint32_t bm_tg =
        (static_cast<std::uint32_t>((gid & 1) ? (m_tiles - 1 - (rem / gn)) : (rem / gn)) << 16) |
        static_cast<std::uint32_t>(first_n + (rem % gn));

#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const int bm = static_cast<int>(bm_tg >> 16);
      const int tg = static_cast<int>(bm_tg & 0xffffu);
      const int bn = tg * 2 + sub;
      auto emit_swiglu_row = [&](int w_m, int mi) {
        const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
        const int r_tile = w_m * 64 + mi * 16 + row_in_step;
        const int r_glob = bm * 128 + r_tile;
        if (r_glob < m) {
          const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[row_in_step][col_vec]);
          const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[row_in_step][col_vec + 4]);
          const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[row_in_step][col_vec]);
          const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[row_in_step][col_vec + 4]);
          uint4 vo;
          auto* po = reinterpret_cast<__nv_bfloat162*>(&vo);
          po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                        __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
          po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                        __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
          po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                        __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
          po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                        __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
          if (sub == 0) {
            l2::st16<l2::Evict::last>(sx0_cta + r_tile * 128 + col_vec, vo, l2::policy<l2::Evict::last>());
          } else {
            *reinterpret_cast<uint4*>(&smem.epi.sX1[r_tile * 128 + col_vec]) = vo;
          }
          if constexpr (EmitAct) {
            l2::store_f32x4_cs(
                reinterpret_cast<float*>(args.act_out + std::size_t(r_glob) * h + tg * 256 + sub * 128 + col_vec),
                *reinterpret_cast<const float4*>(&vo));
          }
        }
      };

      if constexpr (HasBranch) {
        float f_acc[4][8][4];
        {
          DualSwiGLUQuant::IteratorA iter_a(params_a, const_cast<std::int8_t*>(args.a), cutlass::MatrixCoord(m, k), tid,
                                            cutlass::MatrixCoord(bm * 128, 0));
          DualSwiGLUQuant::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                                            cutlass::MatrixCoord(0, bn * 128));
          DualSwiGLUQuant::Mma mma(smem.main_loop, tid, warp, lane);
          DualSwiGLUQuant::Mma::FragmentC accum;
          accum.clear();
          mma((k + 63) / 64, accum, iter_a, iter_b, accum);
          __syncthreads();

          const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
          float xs0[4], xs1[4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const int r0 = bm * 128 + wm * 64 + mi * 16 + g, r1 = r0 + 8;
            xs0[mi] = r0 < m ? args.x_scale[r0] : 0.f;
            xs1[mi] = r1 < m ? args.x_scale[r1] : 0.f;
          }
          const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
#pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int col = n_base + ni * 8 + 2 * t4;
            const float2 ws = __ldg(reinterpret_cast<const float2*>(args.w_scale + col));
            const float2 bp =
                args.bias ? __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(args.bias + col)))
                          : make_float2(0.f, 0.f);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
              const std::int32_t* d = acc + (mi + ni * 4) * 4;
              f_acc[mi][ni][0] = float(d[0]) * xs0[mi] * ws.x + bp.x;
              f_acc[mi][ni][1] = float(d[1]) * xs0[mi] * ws.y + bp.y;
              f_acc[mi][ni][2] = float(d[2]) * xs1[mi] * ws.x + bp.x;
              f_acc[mi][ni][3] = float(d[3]) * xs1[mi] * ws.y + bp.y;
            }
          }
        }
        add_dual_swiglu_branches(smem_raw, args.branches, args.branch_count, m, h, bm * 128, bn * 128, tid, wm, wn, lane,
                                 f_acc);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int w_m = 0; w_m < 2; ++w_m) {
            if (wm == w_m) {
#pragma unroll
              for (int ni = 0; ni < 8; ++ni) {
                const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t4;
                *reinterpret_cast<float2*>(&dst_tile[g][c_loc]) = {f_acc[mi][ni][0], f_acc[mi][ni][1]};
                *reinterpret_cast<float2*>(&dst_tile[g + 8][c_loc]) = {f_acc[mi][ni][2], f_acc[mi][ni][3]};
              }
            }
            __syncthreads();
            emit_swiglu_row(w_m, mi);
            __syncthreads();
          }
        }
      } else {
        DualSwiGLUQuant::IteratorA iter_a(params_a, const_cast<std::int8_t*>(args.a), cutlass::MatrixCoord(m, k), tid,
                                          cutlass::MatrixCoord(bm * 128, 0));
        DualSwiGLUQuant::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                                          cutlass::MatrixCoord(0, bn * 128));
        DualSwiGLUQuant::Mma mma(smem.main_loop, tid, warp, lane);
        DualSwiGLUQuant::Mma::FragmentC accum;
        accum.clear();
        mma((k + 63) / 64, accum, iter_a, iter_b, accum);
        __syncthreads();

        const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
        float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int col = n_base + ni * 8 + 2 * t4;
          const float2 ws = __ldg(reinterpret_cast<const float2*>(args.w_scale + col));
          ws0[ni] = ws.x, ws1[ni] = ws.y;
          if (args.bias) {
            const float2 bp = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(args.bias + col)));
            b0[ni] = bp.x, b1[ni] = bp.y;
          } else {
            b0[ni] = 0.f, b1[ni] = 0.f;
          }
        }

        const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int w_m = 0; w_m < 2; ++w_m) {
            if (wm == w_m) {
              const int r0 = bm * 128 + w_m * 64 + mi * 16 + g, r1 = r0 + 8;
              const float xs0 = r0 < m ? args.x_scale[r0] : 0.f;
              const float xs1 = r1 < m ? args.x_scale[r1] : 0.f;
#pragma unroll
              for (int ni = 0; ni < 8; ++ni) {
                const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t4;
                const std::int32_t* d = acc + (mi + ni * 4) * 4;
                *reinterpret_cast<float2*>(&dst_tile[g][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                                   float(d[1]) * xs0 * ws1[ni] + b1[ni]};
                *reinterpret_cast<float2*>(&dst_tile[g + 8][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                                       float(d[3]) * xs1 * ws1[ni] + b1[ni]};
              }
            }
            __syncthreads();
            emit_swiglu_row(w_m, mi);
            __syncthreads();
          }
        }
      }
    }

    const int bm = static_cast<int>(bm_tg >> 16);
    const int tg = static_cast<int>(bm_tg & 0xffffu);
    const int sub_hw = lane >> 4, t16 = lane & 15, hw = warp * 2 + sub_hw;
    const unsigned half_mask = sub_hw == 0 ? 0x0000ffffu : 0xffff0000u;
    float* sm_rot = smem.rot.rot + hw * smem_group_stride;
    const int c_off = (t16 & 7) * 16;
    const std::uint64_t pf = l2::policy<l2::Evict::first>();
#pragma unroll 1
    for (int ri = 0; ri < 8; ++ri) {
      const int r_tile = ri * 16 + hw;
      const int r_glob = bm * 128 + r_tile;
      if (r_glob < m) {
        float v[16];
        if (t16 < 8) {
          const __nv_bfloat16* sp = sx0_cta + r_tile * 128 + c_off;
          unpack_u4_to_f16(l2::ld_kv<l2::Evict::first>(sp, pf), l2::ld_kv<l2::Evict::first>(sp + 8, pf), v);
        } else {
          const __nv_bfloat16* sp = &smem.rot.sX1[r_tile * 128 + c_off];
          unpack_u4_to_f16(*reinterpret_cast<const uint4*>(sp), *reinterpret_cast<const uint4*>(sp + 8), v);
        }
        rotate_group16(v, sm_rot, t16, half_mask);
        float g_peak = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) g_peak = fmaxf(g_peak, fabsf(v[j]));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) g_peak = fmaxf(g_peak, __shfl_xor_sync(half_mask, g_peak, off));
        if (t16 == 0) {
          atomicMax(args.row_peak_u32 + r_glob, __float_as_uint(g_peak));
          args.group_peak[std::size_t(r_glob) * n_groups + tg] = g_peak;
        }
        const float inv_g = 127.f / fmaxf(g_peak, 1e-30f);
        std::int8_t* dst = args.fc2_codes + std::size_t(r_glob) * h + tg * 256 + t16 * 16;
        const uint4 packed = tela::kernels::pack_s8x16(v, inv_g);
        if constexpr (StreamStore) {
          l2::store_f32x4_cs(reinterpret_cast<float*>(dst), *reinterpret_cast<const float4*>(&packed));
        } else {
          *reinterpret_cast<uint4*>(dst) = packed;
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256, 4)
finalize_swiglu_quant_kernel(int rows, int h, std::int8_t* __restrict__ codes, float* __restrict__ scale,
                             const unsigned* __restrict__ row_peak_u32, const float* __restrict__ group_peak) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const float r_peak = __uint_as_float(row_peak_u32[row]);
  const float top = fmaxf(r_peak, 1e-30f);
  if (tid == 0) scale[row] = top / 127.f;
  if (!(r_peak > 0.f)) return;
  const float inv_r = 1.f / r_peak;
  const int n_groups = h >> 8;
  const int chunks = h >> 4;
  auto* row_u4 = reinterpret_cast<uint4*>(codes + std::size_t(row) * h);
  const float* gp = group_peak + std::size_t(row) * n_groups;
  for (int ch = tid; ch < chunks; ch += 256) {
    const float g_peak = gp[ch >> 4];
    if (g_peak <= 0.f || g_peak == r_peak) continue;
    const float ratio = g_peak * inv_r;
    const uint4 raw = row_u4[ch];
    const auto* b = reinterpret_cast<const std::int8_t*>(&raw);
    const uint4 out = make_uint4(
        pack_s8x4(float(b[0]) * ratio, float(b[1]) * ratio, float(b[2]) * ratio, float(b[3]) * ratio),
        pack_s8x4(float(b[4]) * ratio, float(b[5]) * ratio, float(b[6]) * ratio, float(b[7]) * ratio),
        pack_s8x4(float(b[8]) * ratio, float(b[9]) * ratio, float(b[10]) * ratio, float(b[11]) * ratio),
        pack_s8x4(float(b[12]) * ratio, float(b[13]) * ratio, float(b[14]) * ratio, float(b[15]) * ratio));
    row_u4[ch] = out;
  }
}

template <class Adapter>
void run_gemm(const typename Adapter::Arguments& args, cudaStream_t stream, const char* what) {
  Adapter gemm;
  if (const cutlass::Status status = gemm.can_implement(args); status != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(status));
  if (const cutlass::Status run = gemm(args, nullptr, stream); run != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(run));
  CUDA_CHECK(cudaGetLastError());
}


#endif
}

namespace int8 {

std::size_t coded_bytes(Input, int rows, int cols) {
  return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
}

CodedBuf coded_at(void* memory, int rows, int cols) {
  auto* codes = static_cast<std::int8_t*>(memory);
  auto* scale = reinterpret_cast<float*>(codes + round_up(std::size_t(rows) * cols, 256));
  return {.codes = codes, .scale = scale, .rows = rows, .cols = cols};
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  const CodedBuf out = coded_at(memory, rows, cols);
  if (input == Input::plain) {
    quantize_to<false>(Activations<Input::plain>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  } else if (input == Input::gelu_tanh) {
    quantize_to<false>(Activations<Input::gelu_tanh>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  } else {
    quantize_to<false>(Activations<Input::swiglu>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  }
  return out.view();
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream,
                    __nv_bfloat16* norm_out) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                        static_cast<const void*>(norm.scale)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: rows and tables must be 16-byte aligned");
  if (norm_out && !kernels::is_aligned16(norm_out))
    throw std::invalid_argument("int8 quantize_norm: norm_out must be 16-byte aligned");
  if (norm.residual) {
    for (const void* p : {static_cast<const void*>(norm.residual->y), static_cast<const void*>(norm.residual->gate)})
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: residual rows and gate must be 16-byte aligned");
  }
  if (norm.stride % 8 != 0) throw std::invalid_argument("int8 quantize_norm: the table stride must be a multiple of 8");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows > 0) {
    const NormArgs args{.weight = norm.weight, .eps = norm.eps, .shift = norm.shift, .scale = norm.scale,
                        .gate = norm.residual ? norm.residual->gate : nullptr, .y = norm.residual ? norm.residual->y : nullptr,
                        .stride = norm.stride, .count = norm.count, .ranges = norm.ranges, .row_mod = norm.row_mod};
    const int n_groups = cols / group;
    launch_quantize_norm(n_groups, args, norm.residual.has_value(), x, begin, rows, out.codes, out.scale, cols, norm_out, stream);
  }
  return out.view();
}

#if defined(TELA_ROCM)

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Swizzle swizzle) {
  (void)swizzle;
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  if (rocm_int8::enabled_for_current_device()) {
    rocm_int8::multiply(x, w, y, stream);
    return;
  }
  const int m = x.rows, n = w.rows, k = w.cols;
  const int chunk_m = rocm_int8_chunk_m(m, n, k);
  std::int32_t* acc = rocm_int32_scratch(std::size_t(chunk_m) * n);
  const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
  for (int r0 = 0; r0 < m; r0 += chunk_m) {
    const int cm = std::min(chunk_m, m - r0);
    rocm_int8_gemm_i32(w.codes, x_bytes + std::size_t(r0) * k, acc, cm, n, k, stream);
    if ((n & 3) == 0 && (reinterpret_cast<std::uintptr_t>(y + std::size_t(r0) * n) & 7) == 0) {
      const dim3 grid(((n >> 2) + 255) / 256, cm);
      int8_dequant_epilogue_vec4_kernel<<<grid, 256, 0, stream>>>(
          acc, x.scale + r0, w.scale, w.bias, y + std::size_t(r0) * n, cm, n);
    } else {
      const dim3 grid((n + 255) / 256, cm);
      int8_dequant_epilogue_kernel<<<grid, 256, 0, stream>>>(
          acc, x.scale + r0, w.scale, w.bias, y + std::size_t(r0) * n, cm, n);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(128, 4)
int8_qkv_rope_d256_epilogue_kernel(const std::int32_t* __restrict__ acc, const float* __restrict__ x_scale,
                                   const float* __restrict__ w_scale, const __nv_bfloat16* __restrict__ bias,
                                   QkvRopeD256 rope, __half* __restrict__ y_f16, int cm, int row_offset) {
  const int warp_global = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int total_heads3 = 3 * rope.heads;
  const int total_warps = cm * total_heads3;
  if (warp_global >= total_warps) return;

  const int lane = int(threadIdx.x) & 31;
  const int row = warp_global / total_heads3;
  const int bn = warp_global - row * total_heads3;
  const int n = total_heads3 * 256;
  const int col0 = bn * 256 + lane * 4;
  const int col1 = col0 + 128;

  const float xs = x_scale[row];
  const std::size_t acc_base = std::size_t(row) * n;
  const ::int4 i0 = *reinterpret_cast<const ::int4*>(acc + acc_base + col0);
  const ::int4 i1 = *reinterpret_cast<const ::int4*>(acc + acc_base + col1);
  const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + col0);
  const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + col1);

  float4 a4 = make_float4(float(i0.x) * xs * ws0.x, float(i0.y) * xs * ws0.y,
                          float(i0.z) * xs * ws0.z, float(i0.w) * xs * ws0.w);
  float4 b4 = make_float4(float(i1.x) * xs * ws1.x, float(i1.y) * xs * ws1.y,
                          float(i1.z) * xs * ws1.z, float(i1.w) * xs * ws1.w);
  if (bias) {
    const uint2 br0 = *reinterpret_cast<const uint2*>(bias + col0);
    const uint2 br1 = *reinterpret_cast<const uint2*>(bias + col1);
    const auto* bp0 = reinterpret_cast<const __nv_bfloat162*>(&br0);
    const auto* bp1 = reinterpret_cast<const __nv_bfloat162*>(&br1);
    const float2 bf0 = __bfloat1622float2(bp0[0]), bf1 = __bfloat1622float2(bp0[1]);
    const float2 bf2 = __bfloat1622float2(bp1[0]), bf3 = __bfloat1622float2(bp1[1]);
    a4.x += bf0.x; a4.y += bf0.y; a4.z += bf1.x; a4.w += bf1.y;
    b4.x += bf2.x; b4.y += bf2.y; b4.z += bf3.x; b4.w += bf3.y;
  }

  auto pack4 = [](float v0, float v1, float v2, float v3) -> uint2 {
    const __half2 h0 = __floats2half2_rn(v0, v1);
    const __half2 h1 = __floats2half2_rn(v2, v3);
    return make_uint2(*reinterpret_cast<const std::uint32_t*>(&h0),
                      *reinterpret_cast<const std::uint32_t*>(&h1));
  };

  __half* const dst = y_f16 + std::size_t(row) * n + bn * 256;
  const int j = lane * 4;
  if (bn >= 2 * rope.heads) {
    *reinterpret_cast<uint2*>(dst + j) = pack4(a4.x, a4.y, a4.z, a4.w);
    *reinterpret_cast<uint2*>(dst + 128 + j) = pack4(b4.x, b4.y, b4.z, b4.w);
    return;
  }

  float ss = fmaf(a4.x, a4.x, fmaf(a4.y, a4.y, fmaf(a4.z, a4.z, fmaf(a4.w, a4.w,
             fmaf(b4.x, b4.x, fmaf(b4.y, b4.y, fmaf(b4.z, b4.z, b4.w * b4.w)))))));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const bool is_q = (bn < rope.heads);
  const float inv = rsqrtf(ss * (1.0f / 256.0f) + rope.eps) * (is_q ? rope.q_scale : 1.0f);

  const __nv_bfloat16* const nw = is_q ? rope.norm_q_w : rope.norm_k_w;
  const uint2 wn0 = *reinterpret_cast<const uint2*>(nw + j);
  const uint2 wn1 = *reinterpret_cast<const uint2*>(nw + 128 + j);
  const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wn0);
  const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wn1);
  const float2 nw0 = __bfloat1622float2(wp0[0]), nw1 = __bfloat1622float2(wp0[1]);
  const float2 nw2 = __bfloat1622float2(wp1[0]), nw3 = __bfloat1622float2(wp1[1]);

  const float x0 = a4.x * inv * nw0.x, x1 = a4.y * inv * nw0.y;
  const float x2 = a4.z * inv * nw1.x, x3 = a4.w * inv * nw1.y;
  const float y0 = b4.x * inv * nw2.x, y1 = b4.y * inv * nw2.y;
  const float y2 = b4.z * inv * nw3.x, y3 = b4.w * inv * nw3.y;

  const std::size_t roff = std::size_t(row_offset + row) * 128 + j;
  const float4 cs = *reinterpret_cast<const float4*>(rope.cos_tbl + roff);
  const float4 sn = *reinterpret_cast<const float4*>(rope.sin_tbl + roff);
  *reinterpret_cast<uint2*>(dst + j) =
      pack4(fmaf(x0, cs.x, -y0 * sn.x), fmaf(x1, cs.y, -y1 * sn.y),
            fmaf(x2, cs.z, -y2 * sn.z), fmaf(x3, cs.w, -y3 * sn.w));
  *reinterpret_cast<uint2*>(dst + 128 + j) =
      pack4(fmaf(y0, cs.x, x0 * sn.x), fmaf(y1, cs.y, x1 * sn.y),
            fmaf(y2, cs.z, x2 * sn.z), fmaf(y3, cs.w, x3 * sn.w));
}

void multiply_qkv_rope_d256_f16(const Coded& x, const Weight& w, const QkvRopeD256& rope, __half* y_f16,
                                cudaStream_t stream) {
  TELA_CHECK(x.codes && x.scale && w.codes && w.scale, "int8 multiply_qkv_rope_d256_f16: null matrix/scale pointer");
  TELA_CHECK(x.cols == w.cols, "int8 multiply_qkv_rope_d256_f16: cols mismatch");
  TELA_CHECK(rope.heads > 0 && w.rows == 3 * rope.heads * 256 && (w.cols % 16 == 0),
             "int8 multiply_qkv_rope_d256_f16: invalid qkv shape");
  TELA_CHECK(rope.norm_q_w && rope.norm_k_w && rope.cos_tbl && rope.sin_tbl && y_f16,
             "int8 multiply_qkv_rope_d256_f16: null pointer");
  TELA_CHECK(kernels::is_aligned16(y_f16) && kernels::is_aligned16(rope.norm_q_w) &&
                 kernels::is_aligned16(rope.norm_k_w) && kernels::is_aligned16(rope.cos_tbl) &&
                 kernels::is_aligned16(rope.sin_tbl),
             "int8 multiply_qkv_rope_d256_f16: 16-byte alignment required");
  if (x.rows == 0) return;
  const int m = x.rows, n = w.rows, k = w.cols;
  const int chunk_m = rocm_int8_chunk_m(m, n, k);
  std::int32_t* acc = rocm_int32_scratch(std::size_t(chunk_m) * n);
  const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
  for (int r0 = 0; r0 < m; r0 += chunk_m) {
    const int cm = std::min(chunk_m, m - r0);
    rocm_int8_gemm_i32(w.codes, x_bytes + std::size_t(r0) * k, acc, cm, n, k, stream);
    const int total_warps = cm * 3 * rope.heads;
    const unsigned grid = static_cast<unsigned>((total_warps + 3) / 4);
    int8_qkv_rope_d256_epilogue_kernel<<<grid, 128, 0, stream>>>(
        acc, x.scale + r0, w.scale, w.bias, rope, y_f16 + std::size_t(r0) * n, cm, r0);
  }
  CUDA_CHECK(cudaGetLastError());
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0) throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0) return;
  if (rocm_int8::enabled_for_current_device()) {
    rocm_int8::multiply_gate(x, w, gate, stream);
    return;
  }
  const int m = x.rows, n = w.rows, k = w.cols;
  const int chunk_m = rocm_int8_chunk_m(m, n, k);
  std::int32_t* acc = rocm_int32_scratch(std::size_t(chunk_m) * n);
  const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
  for (int r0 = 0; r0 < m; r0 += chunk_m) {
    const int cm = std::min(chunk_m, m - r0);
    rocm_int8_gemm_i32(w.codes, x_bytes + std::size_t(r0) * k, acc, cm, n, k, stream);
    const dim3 grid(((n >> 2) + 255) / 256, cm);
    int8_gate_epilogue_vec4_kernel<<<grid, 256, 0, stream>>>(
        acc, x.scale + r0, w.scale, w.bias, gate.table, gate.stride, gate.ranges, gate.count, gate.row_mod,
        gate.begin + r0, gate.h, cm, n);
  }
  CUDA_CHECK(cudaGetLastError());
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  if (rocm_int8::enabled_for_current_device()) {
    rocm_int8::multiply_swiglu(x, w, y, stream);
    return;
  }
  const int m = x.rows, n = w.rows, h = w.rows / 2, k = w.cols;
  const int chunk_m = rocm_int8_chunk_m(m, n, k);
  std::int32_t* acc = rocm_int32_scratch(std::size_t(chunk_m) * n);
  const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
  for (int r0 = 0; r0 < m; r0 += chunk_m) {
    const int cm = std::min(chunk_m, m - r0);
    rocm_int8_gemm_i32(w.codes, x_bytes + std::size_t(r0) * k, acc, cm, n, k, stream);
    const dim3 grid(((h >> 2) + 255) / 256, cm);
    int8_swiglu_epilogue_vec4_kernel<<<grid, 256, 0, stream>>>(
        acc, x.scale + r0, w.scale, w.bias, y + std::size_t(r0) * h, cm, h);
  }
  CUDA_CHECK(cudaGetLastError());
}
#else
template <int SwizzleN>
void launch_multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  using G = Gemm<SwizzleN>;
  using Epilogue = typename G::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  typename Epilogue::Arguments epilogue{
      {{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
       {const_cast<typename G::Output*>(reinterpret_cast<const typename G::Output*>(w.bias)), typename G::Output(0), {cute::_0{}, cute::_1{}, n}},
       {}},
      {reinterpret_cast<typename G::Output*>(y), {int64_t(n), cute::_1{}, int64_t(m) * n}}};
  const typename G::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                            nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<typename G::Adapter>(args, stream, "int8 multiply");
}

template <bool IsGate>
void launch_direct_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, const Gate& gate, bool use_swz4,
                        cudaStream_t stream) {
  const int m = x.rows, n = w.rows, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DirectGemm::SharedStorage);
  auto run = [&]<int Swz>() {
    kernels::configure_smem<direct_gemm_kernel<IsGate, Swz>>(int(smem_bytes));
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swz> swizzle;
    const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, n, k}, {128, 256, 64}, 1);
    direct_gemm_kernel<IsGate, Swz><<<swizzle.get_grid_shape(grid_shape), 256, smem_bytes, stream>>>(
        m, n, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes), w.scale,
        w.bias, y, gate, swizzle.get_log_tile(grid_shape));
    CUDA_CHECK(cudaGetLastError());
  };
  if (use_swz4) run.template operator()<4>();
  else run.template operator()<8>();
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Swizzle swizzle) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    int8_sm75::multiply(x, w, y, stream);
    return;
  }
  const bool use_swz4 = (swizzle == Swizzle::s4) ||
                        (swizzle == Swizzle::auto_select && device_l2_bytes() < (32ull << 20) && x.rows >= 8192);
  if (w.rows >= 1024 && (w.rows % 256 == 0) && (w.cols % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(y) % 16 == 0)) {
    launch_direct_gemm<false>(x, w, y, Gate{}, use_swz4, stream);
    return;
  }
  // GPUs with < 32 MiB L2 use Swizzle<4> for tall M >= 8192 to avoid L2 thrash; bit-identical to Swizzle<8>.
  if (use_swz4) launch_multiply<4>(x, w, y, stream);
  else launch_multiply<8>(x, w, y, stream);
}

void multiply_qkv_rope_d256_f16(const Coded& x, const Weight& w, const QkvRopeD256& rope, __half* y_f16,
                                cudaStream_t stream) {
  TELA_CHECK(kernels::device_cc() >= 80, "int8 multiply_qkv_rope_d256_f16: requires SM80+");
  TELA_CHECK(x.codes && x.scale && w.codes && w.scale, "int8 multiply_qkv_rope_d256_f16: null matrix/scale pointer");
  TELA_CHECK(x.cols == w.cols, "int8 multiply_qkv_rope_d256_f16: cols mismatch");
  TELA_CHECK(rope.heads > 0 && w.rows == 3 * rope.heads * 256 && (w.cols % 16 == 0),
             "int8 multiply_qkv_rope_d256_f16: invalid qkv shape");
  TELA_CHECK(rope.norm_q_w && rope.norm_k_w && rope.cos_tbl && rope.sin_tbl && y_f16,
             "int8 multiply_qkv_rope_d256_f16: null pointer");
  TELA_CHECK(kernels::is_aligned16(y_f16) && kernels::is_aligned16(rope.norm_q_w) &&
                 kernels::is_aligned16(rope.norm_k_w) && kernels::is_aligned16(rope.cos_tbl) &&
                 kernels::is_aligned16(rope.sin_tbl),
             "int8 multiply_qkv_rope_d256_f16: 16-byte alignment required");
  if (x.rows == 0) return;
  const int m = x.rows, n = w.rows, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DirectGemm::SharedStorage);
  auto run = [&]<int Swz>() {
    kernels::configure_smem<direct_gemm_qkv_rope_f16_kernel<Swz>>(int(smem_bytes));
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swz> swizzle;
    const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, n, k}, {128, 256, 64}, 1);
    direct_gemm_qkv_rope_f16_kernel<Swz><<<swizzle.get_grid_shape(grid_shape), 256, smem_bytes, stream>>>(
        m, n, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes), w.scale,
        w.bias, rope, y_f16, swizzle.get_log_tile(grid_shape));
    CUDA_CHECK(cudaGetLastError());
  };
  const bool small_l2 = device_l2_bytes() < (32ull << 20);
  if (small_l2 && m >= 8192) run.template operator()<4>();
  else run.template operator()<8>();
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0) throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    int8_sm75::multiply_gate(x, w, gate, stream);
    return;
  }
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_gate: weight cols must be a multiple of 16");
  launch_direct_gemm<true>(x, w, nullptr, gate, device_l2_bytes() < (32ull << 20) && x.rows >= 8192, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    int8_sm75::multiply_swiglu(x, w, y, stream);
    return;
  }
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DualSwiGLU::SharedStorage);
  kernels::configure_smem<dual_swiglu_kernel>(int(smem_bytes));
  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, h, k}, {128, 128, 64}, 1);
  const dim3 grid = swizzle.get_grid_shape(grid_shape);
  const int log_tile = swizzle.get_log_tile(grid_shape);
  dual_swiglu_kernel<<<grid, 256, smem_bytes, stream>>>(m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale,
                                                        static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, log_tile);
  CUDA_CHECK(cudaGetLastError());
}

#endif

std::size_t swiglu_quant_scratch_bytes(int rows, int h) {
  if (rows <= 0 || h <= 0) return 0;
#if defined(TELA_ROCM)
  // 单核融合 SwiGluAccLoader 直出 INT8，零 BF16 临时激活显存（1080P 15s 狂省 4.56 GiB！）
  (void)rows;
  (void)h;
  return std::size_t(256);
#else
  return round_up(std::size_t(rows) * sizeof(unsigned), std::size_t(256)) +
         round_up(std::size_t(rows) * std::size_t(h / 256) * sizeof(float), std::size_t(256)) +
         std::size_t(DualSwiGLUQuant::max_persistent_ctas) * 128 * 128 * sizeof(__nv_bfloat16);
#endif
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_codes_mem, void* scratch_f32,
                               cudaStream_t stream, const SwiGLUBranch* branches, int branch_count,
                               __nv_bfloat16* act_out) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu_quantize: x.cols != w.cols");
  if (w.rows % 512 != 0) throw std::invalid_argument("int8 multiply_swiglu_quantize: weight rows must be a multiple of 512");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu_quantize: weight cols must be a multiple of 16");
  if (branch_count < 0 || branch_count > k_max_swiglu_branches)
    throw std::invalid_argument("int8 multiply_swiglu_quantize: branch_count out of range");
  if (act_out && !kernels::is_aligned16(act_out))
    throw std::invalid_argument("int8 multiply_swiglu_quantize: act_out must be 16-byte aligned");
  if (branch_count > 0) {
    if (!branches) throw std::invalid_argument("int8 multiply_swiglu_quantize: branches pointer is null");
    for (int i = 0; i < branch_count; ++i) {
      if (!branches[i].mid || !branches[i].up || branches[i].rank <= 0 || (branches[i].rank % 8 != 0) ||
          !kernels::is_aligned16(branches[i].mid) || !kernels::is_aligned16(branches[i].up))
        throw std::invalid_argument("int8 multiply_swiglu_quantize: invalid branch descriptor");
    }
  }
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  const CodedBuf out = coded_at(fc2_codes_mem, m, h);
  if (m == 0) return out.view();
#if defined(TELA_ROCM)
  if (!x.codes || !x.scale || !w.codes || !w.scale || !fc2_codes_mem)
    throw std::invalid_argument("int8 multiply_swiglu_quantize: null pointer");
  (void)scratch_f32;
  if (branch_count == 0 && rocm_int8::enabled_for_current_device()) {
    if (act_out) {
      rocm_int8::multiply_swiglu(x, w, act_out, stream);
      quantize_to<false>(Activations<Input::plain>{act_out}, out.codes, out.scale, m, h, false, 0, stream);
      return out.view();
    }
    const int chunk_m = rocm_swiglu_bf16_chunk_m(m, h, k);
    __nv_bfloat16* bf16_buf = rocm_bf16_scratch(std::size_t(chunk_m) * h);
    const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
    for (int r0 = 0; r0 < m; r0 += chunk_m) {
      const int cm = std::min(chunk_m, m - r0);
      const Coded sub_x{.codes = x_bytes + std::size_t(r0) * k, .scale = x.scale + r0, .rows = cm, .cols = k};
      rocm_int8::multiply_swiglu(sub_x, w, bf16_buf, stream);
      quantize_to<false>(Activations<Input::plain>{bf16_buf}, out.codes + std::size_t(r0) * h, out.scale + r0,
                         cm, h, false, 0, stream);
    }
    return out.view();
  }
  const int n = w.rows;
  const int chunk_m = rocm_int8_chunk_m(m, n, k);
  std::int32_t* acc = rocm_int32_scratch(std::size_t(chunk_m) * n);
  float* branch_f32 = branch_count > 0
                          ? reinterpret_cast<float*>(rocm_bf16_scratch(std::size_t(chunk_m) * n * 2))
                          : nullptr;
  const auto* x_bytes = static_cast<const std::int8_t*>(x.codes);
  for (int r0 = 0; r0 < m; r0 += chunk_m) {
    const int cm = std::min(chunk_m, m - r0);
    rocm_int8_gemm_i32(w.codes, x_bytes + std::size_t(r0) * k, acc, cm, n, k, stream);
    for (int bi = 0; bi < branch_count; ++bi) {
      dense_gemm(DenseGemm{.w = branches[bi].up,
                           .x = branches[bi].mid + std::size_t(r0) * branches[bi].rank,
                           .y = branch_f32,
                           .m = cm,
                           .n = n,
                           .k = branches[bi].rank,
                           .ab_type = CUDA_R_16BF,
                           .cd_type = CUDA_R_32F,
                           .compute = CUBLAS_COMPUTE_32F,
                           .alpha = 1.0f,
                           .beta = (bi == 0) ? 0.0f : 1.0f},
                 stream);
    }
    quantize_to(SwiGluAccLoader{acc, x.scale + r0, w.scale, w.bias,
                                act_out ? (act_out + std::size_t(r0) * h) : nullptr, branch_f32},
                out.codes + std::size_t(r0) * h, out.scale + r0, cm, h, false, 0, stream);
  }
  return out.view();
#else
  if (!x.codes || !x.scale || !w.codes || !w.scale || !fc2_codes_mem || !scratch_f32)
    throw std::invalid_argument("int8 multiply_swiglu_quantize: null pointer");
  auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_f32);
  const std::size_t peak_bytes = round_up(std::size_t(m) * sizeof(unsigned), std::size_t(256));
  const std::size_t gpeak_bytes = round_up(std::size_t(m) * std::size_t(h / 256) * sizeof(float), std::size_t(256));
  auto* row_peak_u32 = reinterpret_cast<unsigned*>(scratch_bytes);
  auto* group_peak = reinterpret_cast<float*>(scratch_bytes + peak_bytes);
  auto* sx0_slots = reinterpret_cast<__nv_bfloat16*>(scratch_bytes + peak_bytes + gpeak_bytes);
  CUDA_CHECK(cudaMemsetAsync(row_peak_u32, 0, std::size_t(m) * sizeof(unsigned), stream));

  SwiGLUQuantArgs args{
      .m = m, .h = h, .k = k,
      .a = static_cast<const std::int8_t*>(x.codes), .x_scale = x.scale,
      .w = static_cast<const std::int8_t*>(w.codes), .w_scale = w.scale, .bias = w.bias,
      .fc2_codes = out.codes, .row_peak_u32 = row_peak_u32, .group_peak = group_peak,
      .sx0_slots = sx0_slots, .act_out = act_out, .branches = {}, .branch_count = branch_count,
      .small_l2 = device_l2_bytes() < (32ull << 20),
  };
  for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];

  constexpr std::size_t smem_bytes = sizeof(DualSwiGLUQuant::SharedStorage);
  const int total_tiles = ((m + 127) >> 7) * (h >> 8);
  const int grid = std::min(total_tiles, std::min(kernels::device_sm_count(), DualSwiGLUQuant::max_persistent_ctas));
  const bool stream_store = (std::size_t(m) * h * 2ull) > device_l2_bytes();
  auto launch = [&]<bool HasBr, bool EmitA, bool StreamS>() {
    kernels::configure_smem<dual_swiglu_quant_kernel<HasBr, EmitA, StreamS>>(int(smem_bytes));
    dual_swiglu_quant_kernel<HasBr, EmitA, StreamS><<<grid, 256, smem_bytes, stream>>>(args);
  };
  auto run_s = [&]<bool HasBr, bool EmitA>() {
    if (stream_store) launch.template operator()<HasBr, EmitA, true>();
    else launch.template operator()<HasBr, EmitA, false>();
  };
  auto run_e = [&]<bool HasBr>() {
    if (act_out) run_s.template operator()<HasBr, true>();
    else run_s.template operator()<HasBr, false>();
  };
  if (branch_count > 0) run_e.template operator()<true>();
  else run_e.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
  finalize_swiglu_quant_kernel<<<m, 256, 0, stream>>>(m, h, out.codes, out.scale, row_peak_u32, group_peak);
  CUDA_CHECK(cudaGetLastError());
  return out.view();
#endif
}

void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(Weights{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void quantize_weight_f16(const __half* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(WeightsF16{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void quantize_weight_bf16(const __nv_bfloat16* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(WeightsBf16{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (w.cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(w.cols) + " columns are not a multiple of " + std::to_string(group));
  if (w.rows == 0) return;
  dequantize_rows<<<w.rows, warps * 32, 0, stream>>>(static_cast<const std::int8_t*>(w.codes), w.scale, out, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

void release_rocm_scratch() noexcept {
#if defined(TELA_ROCM)
  for (auto& slot : rocm_int32_scratch_table()) slot.release();
  for (auto& slot : rocm_bf16_scratch_table()) slot.release();
#endif
}

}

}
