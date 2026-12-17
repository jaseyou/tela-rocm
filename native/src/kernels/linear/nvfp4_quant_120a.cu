#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM120_ALL) && \
    !(defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200)
#error "nvfp4_quant_120a.cu must be compiled with sm_120a or sm_120f"
#endif

#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/linear/nvfp4_quant_common.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::linear::nvfp4::detail {
namespace {

using int4::detail::rcp_approx;

template <bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteSwiglu>
__global__ void __launch_bounds__(kThreads,
                                  kBlocksPerThread == 1 ? (kThreads <= 256 ? 4 : (kThreads <= 352 ? 3 : 2))
                                                        : (kThreads <= 448 ? 2 : 1))
    quantize_activations_fast_120a_kernel(Input input, const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ smooth_scale,
                                          __nv_bfloat16* __restrict__ swiglu_out, std::uint8_t* __restrict__ codes,
                                          std::uint32_t* __restrict__ packed_sfs, float* __restrict__ row_scale_2,
                                          int rows, int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  std::uint8_t* row_codes = codes + std::size_t(row) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  kernels::pdl_wait();

  if constexpr (kBlocksPerThread == 1) {
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      load_block16<kHadamard16, kWriteSwiglu>(input, x, smooth_scale, swiglu_out, row, tid * 16, cols, pf, v);
      row_max = block16_amax(v, row_max);
    }
    const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[row] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16_4over6(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, row, rows, s_stride, packed_sfs);
    }
    return;
  }

  uint4 cached[kBlocksPerThread][2];
  float row_max = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      const int col = b * 16;
      float v[16], a[8], c[8];
      if (input == Input::plain) {
        const uint4 r0 = l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col, pf);
        const uint4 r1 = l2::ld_stream_256b<l2::Evict::first>(x + std::size_t(row) * cols + col + 8, pf);
        cached[p][0] = r0;
        cached[p][1] = r1;
        unpack_bf16(r0, a);
        unpack_bf16(r1, c);
      } else {
        read_input8(input, x, row, col, cols, a);
        read_input8(input, x, row, col + 8, cols, c);
        uint4 r0, r1;
        pack_bf16_8(a, r0);
        pack_bf16_8(c, r1);
        cached[p][0] = r0;
        cached[p][1] = r1;
        if constexpr (kWriteSwiglu) {
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col),
                             *reinterpret_cast<const float4*>(&r0));
          l2::store_f32x4_cs(reinterpret_cast<float*>(swiglu_out + std::size_t(row) * cols + col + 8),
                             *reinterpret_cast<const float4*>(&r1));
        }
      }
      apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
      row_max = block16_amax(v, row_max);
    }
  }
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem));
  kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[row] = s2;

#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < b_loop) {
      std::uint8_t sf = 0u;
      if (b < blocks_per_row) {
        const int col = b * 16;
        float v[16], a[8], c[8];
        unpack_bf16(cached[p][0], a);
        unpack_bf16(cached[p][1], c);
        apply_smooth_hadamard16<kHadamard16>(a, c, smooth_scale, col, v);
        sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, row, rows, s_stride, packed_sfs);
    }
  }
}

template <bool HasResidual, bool kHadamard16, int kThreads, int kBlocksPerThread, bool kWriteNormOut>
__global__ void __launch_bounds__(kThreads,
                                  kBlocksPerThread == 1 ? (kThreads <= 352 ? 3 : 1) : (kThreads <= 448 ? 2 : 1))
    quantize_norm_fast_120a_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ smooth_scale,
                                   __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                                   std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                                   float* __restrict__ row_scale_2, int cols, int s_stride) {
  __shared__ float smem0[kThreads / 32], smem1[kThreads / 32];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k64_blocks = scale_k64_count(cols) * 4;
  const int b_loop = (k64_blocks + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * (cols >> 1);
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  kernels::pdl_wait();

  if constexpr (kBlocksPerThread == 1) {
    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    const float sum_sq = (tid < blocks_per_row) ? load_x_residual_raw16<HasResidual>(nr, tid * 16, pf, r0, r1) : 0.0f;
    const float inv_rms =
        rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem0) / static_cast<float>(cols) + a.eps);
    float v[16];
    float row_max = 0.0f;
    if (tid < blocks_per_row) {
      norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 16, inv_rms, r0, r1, v);
      row_max = block16_amax(v);
    }
    const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem1));
    kernels::pdl_launch_dependents();
    if (tid == 0) row_scale_2[index] = s2;
    if (tid < b_loop) {
      const std::uint8_t sf =
          (tid < blocks_per_row) ? quantize_block16_4over6(v, s2, row_codes + tid * 8) : std::uint8_t(0u);
      store_packed_sf4(sf, tid, k64_blocks, index, rows, s_stride, packed_sfs);
    }
    return;
  }

  uint4 cached[kBlocksPerThread][2];
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      sum_sq += load_x_residual_raw16<HasResidual>(nr, b * 16, pf, cached[p][0], cached[p][1]);
    }
  }
  const float inv_rms =
      rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem0) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < blocks_per_row) {
      float v[16];
      norm_raw16<kHadamard16, kWriteNormOut, true>(a, nr, smooth_scale, norm_row, b * 16, inv_rms, cached[p][0],
                                                   cached[p][1], v);
      row_max = block16_amax(v, row_max);
    }
  }
  const float s2 = global_scale_from_amax(kernels::block_reduce_max<kThreads, false>(row_max, smem1));
  kernels::pdl_launch_dependents();
  if (tid == 0) row_scale_2[index] = s2;

#pragma unroll
  for (int p = 0; p < kBlocksPerThread; ++p) {
    const int b = p * kThreads + tid;
    if (b < b_loop) {
      std::uint8_t sf = 0u;
      if (b < blocks_per_row) {
        float v[16], a0[8], c0[8];
        unpack_bf16(cached[p][0], a0);
        unpack_bf16(cached[p][1], c0);
        apply_smooth_hadamard16<kHadamard16>(a0, c0, smooth_scale, b * 16, v);
        sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
      }
      store_packed_sf4(sf, b, k64_blocks, index, rows, s_stride, packed_sfs);
    }
  }
}

template <bool HasResidual, bool kHadamard16, int kThreads, bool kWriteNormOut>
__global__ void __launch_bounds__(kThreads, kThreads <= 256 ? 3 : 2)
    quantize_norm_mxfp8_fast_120a_kernel(NormArgs a, __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ smooth_scale,
                                         __nv_bfloat16* __restrict__ norm_out, int begin, int rows,
                                         std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ packed_sfs,
                                         int cols, int s_stride) {
  __shared__ float smem[kThreads / 32];
  const int index = blockIdx.x, tid = threadIdx.x;
  const int blocks16 = cols / k_block_elems;
  const int k64_blocks2 = scale_k64_count(cols) * 2;
  const int b16_loop = (k64_blocks2 * 2 + 31) & ~31;
  const NormRow nr = make_norm_row<HasResidual>(a, x, begin + index, cols);
  __nv_bfloat16* norm_row = kWriteNormOut ? (norm_out + std::size_t(index) * cols) : nullptr;
  std::uint8_t* row_codes = codes + std::size_t(index) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  kernels::pdl_wait();

  uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
  const float sum_sq = (tid < blocks16) ? load_x_residual_raw16<HasResidual>(nr, tid * 16, pf, r0, r1) : 0.0f;
  const float inv_rms =
      rsqrtf(kernels::block_reduce_sum<kThreads, false>(sum_sq, smem) / static_cast<float>(cols) + a.eps);
  kernels::pdl_launch_dependents();

  if (tid < b16_loop) {
    float v[16];
    float b16_max = 0.0f;
    if (tid < blocks16) {
      norm_raw16<kHadamard16, kWriteNormOut>(a, nr, smooth_scale, norm_row, tid * 16, inv_rms, r0, r1, v);
      b16_max = block16_amax(v);
    }
    const float b32_max = fmaxf(b16_max, __shfl_xor_sync(k_all_lanes, b16_max, 1));
    std::uint8_t sf = 127u;
    if (tid < blocks16) {
      if (b32_max > 0.0f) {
        sf = encode_ue8m0_ceil(fmaxf(b32_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
        const float inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
        const uint4 p = pack_e4m3_16(v, inv);
        l2::store_f32x4_cs(reinterpret_cast<float*>(row_codes + tid * 16), *reinterpret_cast<const float4*>(&p));
      } else {
        l2::store_f32x4_cs(reinterpret_cast<float*>(row_codes + tid * 16), make_float4(0.f, 0.f, 0.f, 0.f));
      }
    }
    store_packed_sf2_from16(sf, tid, k64_blocks2, index, rows, s_stride, packed_sfs);
  }
}

template <bool kHadamard16, bool HasNorm, bool HasResidual, bool EmitNorm>
__global__ void __launch_bounds__(256, 1)
    fused_nvfp4_lora_down_r32_120a_kernel(__nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ smooth_scale,
                                          const __nv_bfloat16* __restrict__ l_down,
                                          std::uint8_t* __restrict__ codes, std::uint32_t* __restrict__ packed_sfs,
                                          float* __restrict__ row_scale_2, __nv_bfloat16* __restrict__ t_out,
                                          NormArgs norm_a, int begin, int rows, int cols, int s_stride,
                                          __nv_bfloat16* __restrict__ norm_out) {
  using namespace int4::detail;
  constexpr int kRows = 8, kR = 32, kBKQ = 256;
  const int bm = int(blockIdx.x) * kRows;
  if (bm >= rows) return;

  const int tid = int(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int wk = wid >> 2, wn = wid & 3;
  const int num_g = cols / kBKQ;

  extern __shared__ std::uint8_t smem_raw[];
  auto* sRow = reinterpret_cast<uint4*>(smem_raw);
  auto* sX = reinterpret_cast<__nv_bfloat16*>(sRow + kRows * num_g * 32);
  auto* sL = sX + 4 * kRows * 64;

  const int lrow = bm + wid;
  const bool valid = lrow < rows;
  const int grow = HasNorm ? (begin + (valid ? lrow : 0)) : (valid ? lrow : 0);
  const std::size_t roff = std::size_t(grow) * cols;
  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  kernels::pdl_wait();

  std::size_t mod_off = 0;
  float inv_rms = 0.f;
  if constexpr (HasNorm) {
    int mod = 0;
    if (valid && lane == 0) mod = norm::find_mod(norm_a.ranges, norm_a.count, norm_a.row_mod, grow);
    mod = __shfl_sync(k_all_lanes, mod, 0);
    mod_off = std::size_t(mod) * norm_a.stride;
    float sum = 0.f;
    for (int g = 0; g < num_g; ++g) {
      const int col = g * kBKQ + lane * 8;
      uint4 raw = valid ? l2::ld_stream_256b<l2::Evict::first>(x + roff + col, pf) : make_uint4(0, 0, 0, 0);
      if (valid) {
        float vf[8];
        unpack_bf16(raw, vf);
        if constexpr (HasResidual) {
          float yv[8];
          unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(norm_a.y + roff + col, pf), yv);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + mod_off + col));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(norm_a.gate + mod_off + col + 4));
          vf[0] = fmaf(yv[0], g0.x, vf[0]); vf[1] = fmaf(yv[1], g0.y, vf[1]);
          vf[2] = fmaf(yv[2], g0.z, vf[2]); vf[3] = fmaf(yv[3], g0.w, vf[3]);
          vf[4] = fmaf(yv[4], g1.x, vf[4]); vf[5] = fmaf(yv[5], g1.y, vf[5]);
          vf[6] = fmaf(yv[6], g1.z, vf[6]); vf[7] = fmaf(yv[7], g1.w, vf[7]);
          pack_bf16_8(vf, raw);
          l2::store_f32x4_cs(reinterpret_cast<float*>(x + roff + col), *reinterpret_cast<const float4*>(&raw));
          unpack_bf16(raw, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(vf[j], vf[j], sum);
      }
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(k_all_lanes, sum, mask);
    inv_rms = valid ? rsqrtf(sum / float(cols) + norm_a.eps) : 0.f;
  }

  float row_max = 0.f;
  for (int g = 0; g < num_g; ++g) {
    const int col = g * kBKQ + lane * 8;
    uint4 raw = make_uint4(0, 0, 0, 0);
    if constexpr (HasNorm) {
      raw = sRow[(wid * num_g + g) * 32 + lane];
      if (valid) {
        float vf[8], wv[8];
        unpack_bf16(raw, vf);
        unpack_bf16(__ldg(reinterpret_cast<const uint4*>(norm_a.weight + col)), wv);
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + mod_off + col));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(norm_a.scale + mod_off + col + 4));
        const float4 sh0 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + mod_off + col));
        const float4 sh1 = __ldg(reinterpret_cast<const float4*>(norm_a.shift + mod_off + col + 4));
        vf[0] = fmaf(vf[0] * inv_rms * wv[0], 1.f + sc0.x, sh0.x);
        vf[1] = fmaf(vf[1] * inv_rms * wv[1], 1.f + sc0.y, sh0.y);
        vf[2] = fmaf(vf[2] * inv_rms * wv[2], 1.f + sc0.z, sh0.z);
        vf[3] = fmaf(vf[3] * inv_rms * wv[3], 1.f + sc0.w, sh0.w);
        vf[4] = fmaf(vf[4] * inv_rms * wv[4], 1.f + sc1.x, sh1.x);
        vf[5] = fmaf(vf[5] * inv_rms * wv[5], 1.f + sc1.y, sh1.y);
        vf[6] = fmaf(vf[6] * inv_rms * wv[6], 1.f + sc1.z, sh1.z);
        vf[7] = fmaf(vf[7] * inv_rms * wv[7], 1.f + sc1.w, sh1.w);
        pack_bf16_8(vf, raw);
        if constexpr (EmitNorm)
          l2::store_f32x4_cs(reinterpret_cast<float*>(norm_out + std::size_t(lrow) * cols + col),
                             *reinterpret_cast<const float4*>(&raw));
      }
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    } else {
      raw = valid ? l2::ld_stream_256b<l2::Evict::first>(x + roff + col, pf) : make_uint4(0, 0, 0, 0);
      sRow[(wid * num_g + g) * 32 + lane] = raw;
    }
    if constexpr (!kHadamard16) {
      if (valid) {
        float vf[8];
        unpack_bf16(raw, vf);
        if (smooth_scale) {
          float sm[8];
          unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth_scale + col)), sm);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] *= rcp_approx(sm[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) row_max = fmaxf(row_max, fabsf(vf[j]));
      }
    } else {
      // RAW: lanes 0..15 read cross-lane sRow entries written by lanes 0..31 above.
      __syncwarp();
      if (valid && lane < 16) {
        const int bc = g * kBKQ + lane * 16;
        float a0[8], a1[8], v[16];
        unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2], a0);
        unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2 + 1], a1);
        apply_smooth_hadamard16<true>(a0, a1, smooth_scale, bc, v);
        row_max = block16_amax(v, row_max);
      }
    }
  }
  if constexpr (!kHadamard16) __syncwarp();
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(k_all_lanes, row_max, mask));
  const float s2 = global_scale_from_amax(row_max);
  if (valid && lane == 0) row_scale_2[lrow] = s2;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  const int a_r = lane & 7, a_c = (lane >> 4) << 3;
  const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
  const int h_x = lane >> 3, c_x = (lane & 7) << 3;
  const int l_r = tid >> 3, l_c = (tid & 7) << 3;
  std::uint8_t* row_codes = valid ? (codes + std::size_t(lrow) * (cols >> 1)) : nullptr;

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      l2::cp_async16<l2::Evict::last>(&sL[q * kR * 64 + swz_bf16_64(l_r, l_c)],
                                      l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, pl);
    cp_async_commit();

    const uint4 raw_x = sRow[(wid * num_g + g) * 32 + lane];
    *reinterpret_cast<uint4*>(&sX[h_x * kRows * 64 + swz_bf16_64(wid, c_x)]) = raw_x;

    std::uint8_t sf = 0u;
    if (valid && lane < 16) {
      const int b = g * 16 + lane;
      float a0[8], a1[8], v[16];
      unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2], a0);
      unpack_bf16(sRow[(wid * num_g + g) * 32 + lane * 2 + 1], a1);
      apply_smooth_hadamard16<kHadamard16>(a0, a1, smooth_scale, b * 16, v);
      sf = quantize_block16_4over6(v, s2, row_codes + b * 8);
    }
    const int base4 = lane & ~3;
    const auto s0 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 0));
    const auto s1 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 1));
    const auto s2b = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 2));
    const auto s3 = static_cast<std::uint8_t>(__shfl_sync(k_all_lanes, unsigned(sf), base4 + 3));
    if (valid && lane < 16 && (lane & 3) == 0) {
      const int k64 = g * 4 + (lane >> 2);
      packed_sfs[std::size_t(k64) * s_stride + lrow] = pack_sf4(s0, s1, s2b, s3);
      if (lrow == rows - 1) {
        for (int p = rows; p < s_stride; ++p) packed_sfs[std::size_t(k64) * s_stride + p] = 0u;
      }
    }

    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x2(b0, b1, &sL[wk * kR * 64 + swz_bf16_64(b_r, ks * 16 + b_c)]);
      ldmatrix_x4(a0, a1, a2, a3, &sX[wk * kRows * 64 + swz_bf16_64(a_r, ks * 16 + a_c)]);
      mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q)
      l2::cp_async16<l2::Evict::last>(&sL[q * kR * 64 + swz_bf16_64(l_r, l_c)],
                                      l_down + std::size_t(l_r) * cols + k0 + (2 + q) * 64 + l_c, pl);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3, b0, b1;
      ldmatrix_x2(b0, b1, &sL[wk * kR * 64 + swz_bf16_64(b_r, ks * 16 + b_c)]);
      ldmatrix_x4(a0, a1, a2, a3, &sX[(2 + wk) * kRows * 64 + swz_bf16_64(a_r, ks * 16 + a_c)]);
      mma_bf16_m16n8k16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1);
    }
    __syncthreads();
  }

  kernels::pdl_launch_dependents();

  float* sRed = reinterpret_cast<float*>(sX);
  const int gid = lane >> 2, t4 = lane & 3;
  const int c0 = wn * 8 + t4 * 2;
  if (wk == 1) {
    sRed[gid * kR + c0] = acc0;
    sRed[gid * kR + c0 + 1] = acc1;
  }
  __syncthreads();
  if (wk == 0) {
    const int r0 = bm + gid;
    if (r0 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
          __floats2bfloat162_rn(acc0 + sRed[gid * kR + c0], acc1 + sRed[gid * kR + c0 + 1]);
  }
}

template <class FastFn, class SlowFn>
void dispatch_bpr_fast_120a(int bpr, FastFn&& fast_fn, SlowFn&& slow_fn) {
  if (bpr <= 256) fast_fn.template operator()<256, 1>();
  else if (bpr <= 352) fast_fn.template operator()<352, 1>();
  else if (bpr <= k_fast_threads) fast_fn.template operator()<k_fast_threads, 1>();
  else if (bpr <= 896) fast_fn.template operator()<448, 2>();
  else if (bpr <= 2 * k_fast_threads) fast_fn.template operator()<k_fast_threads, 2>();
  else slow_fn();
}

}

void launch_quantize_120a(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, const Coded& out,
                          __nv_bfloat16* swiglu_buf, cudaStream_t stream, Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  const bool h16 = (w.hadamard == k_block_elems);
  const bool write_act = (input != Input::plain && has_lora);
  auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
  auto* bs = const_cast<std::uint8_t*>(out.block_scale);
  const bool fused_r32 =
      !is_a8 && input == Input::plain && has_lora && w.rank == k_default_rank && (cols % 256) == 0 && cols <= 5376;

  if (fused_r32) {
    const int num_g = cols / 256;
    const std::size_t smem_bytes =
        std::size_t(8) * num_g * 32 * sizeof(uint4) + (4 * 8 * 64 + 2 * 32 * 64) * sizeof(__nv_bfloat16);
    NormArgs dummy{};
    dispatch_bool(h16, [&]<bool H16>() {
      kernels::configure_smem<fused_nvfp4_lora_down_r32_120a_kernel<H16, false, false, false>>(int(smem_bytes));
      CUDA_CHECK(kernels::pdl_launch(
          fused_nvfp4_lora_down_r32_120a_kernel<H16, false, false, false>, dim3((rows + 7) / 8), dim3(256), smem_bytes,
          stream, true, const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes,
          reinterpret_cast<std::uint32_t*>(bs), const_cast<float*>(out.scale), const_cast<__nv_bfloat16*>(out.lora_t),
          dummy, 0, rows, cols, out.scale_stride, static_cast<__nv_bfloat16*>(nullptr)));
    });
    return;
  }

  if (is_a8) {
    dispatch_bool(h16, write_act, [&]<bool H16, bool WA>() {
      CUDA_CHECK(kernels::pdl_launch(quantize_mxfp8_kernel<H16, WA, true>, dim3(rows), dim3(k_fast_threads), 0, stream,
                                     false, input, x, w.smooth_scale, swiglu_buf, codes,
                                     reinterpret_cast<std::uint16_t*>(bs), rows, cols, out.scale_stride));
    });
    if (has_lora)
      project_lora_down(input != Input::plain ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    return;
  }

  const int blocks_per_row = cols / k_block_elems;
  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
  auto* row_s2 = const_cast<float*>(out.scale);
  dispatch_bool(h16, write_act, [&]<bool H16, bool WA>() {
    dispatch_bpr_fast_120a(
        blocks_per_row,
        [&]<int T, int B>() {
          CUDA_CHECK(kernels::pdl_launch(quantize_activations_fast_120a_kernel<H16, T, B, WA>, dim3(rows), dim3(T), 0,
                                         stream, true, input, x, w.smooth_scale, swiglu_buf, codes, bs_u32, row_s2,
                                         rows, cols, out.scale_stride));
        },
        [&]() {
          CUDA_CHECK(kernels::pdl_launch(quantize_activations_slow_kernel<H16, WA, true>, dim3(rows),
                                         dim3(k_quant_threads), 0, stream, false, input, x, w.smooth_scale, swiglu_buf,
                                         codes, bs_u32, row_s2, rows, cols, out.scale_stride));
        });
  });
  if (has_lora)
    project_lora_down(input != Input::plain ? swiglu_buf : x, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
}

void launch_quantize_norm_120a(const NormArgs& args, bool has_res, __nv_bfloat16* x, int begin, int rows, int cols,
                               const Weight& w, const Coded& out, __nv_bfloat16* norm_out, cudaStream_t stream,
                               Path path) {
  const bool is_a8 = (path == Path::w4a8);
  const bool has_lora = (w.rank > 0 && w.lora_down != nullptr);
  const bool h16 = (w.hadamard == k_block_elems);
  const bool write_norm = (norm_out != nullptr);
  auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
  auto* bs = const_cast<std::uint8_t*>(out.block_scale);
  const bool fused_r32 = !is_a8 && has_lora && w.rank == k_default_rank && (cols % 256) == 0 && cols <= 5376;

  if (fused_r32) {
    const int num_g = cols / 256;
    const std::size_t smem_bytes =
        std::size_t(8) * num_g * 32 * sizeof(uint4) + (4 * 8 * 64 + 2 * 32 * 64) * sizeof(__nv_bfloat16);
    dispatch_bool(h16, has_res, write_norm, [&]<bool H16, bool Res, bool WN>() {
      kernels::configure_smem<fused_nvfp4_lora_down_r32_120a_kernel<H16, true, Res, WN>>(int(smem_bytes));
      CUDA_CHECK(kernels::pdl_launch(
          fused_nvfp4_lora_down_r32_120a_kernel<H16, true, Res, WN>, dim3((rows + 7) / 8), dim3(256), smem_bytes,
          stream, true, x, w.smooth_scale, w.lora_down, codes, reinterpret_cast<std::uint32_t*>(bs),
          const_cast<float*>(out.scale), const_cast<__nv_bfloat16*>(out.lora_t), args, begin, rows, cols,
          out.scale_stride, WN ? norm_out : static_cast<__nv_bfloat16*>(nullptr)));
    });
    return;
  }

  const int blocks_per_row = cols / k_block_elems;
  if (is_a8) {
    auto* bs_u16 = reinterpret_cast<std::uint16_t*>(bs);
    dispatch_bool(has_res, h16, write_norm, [&]<bool Res, bool H16, bool WN>() {
      auto launch_fast = [&]<int T>() {
        CUDA_CHECK(kernels::pdl_launch(quantize_norm_mxfp8_fast_120a_kernel<Res, H16, T, WN>, dim3(rows), dim3(T), 0,
                                       stream, true, args, x, w.smooth_scale, norm_out, begin, rows, codes, bs_u16,
                                       cols, out.scale_stride));
      };
      if (blocks_per_row <= 256) launch_fast.template operator()<256>();
      else if (blocks_per_row <= 352) launch_fast.template operator()<352>();
      else if (blocks_per_row <= k_fast_threads) launch_fast.template operator()<k_fast_threads>();
      else
        CUDA_CHECK(kernels::pdl_launch(quantize_norm_mxfp8_slow_kernel<Res, H16, WN, true>, dim3(rows),
                                       dim3(k_fast_threads), 0, stream, false, args, x, w.smooth_scale, norm_out, begin,
                                       rows, codes, bs_u16, cols, out.scale_stride));
    });
    if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
    return;
  }

  auto* bs_u32 = reinterpret_cast<std::uint32_t*>(bs);
  auto* row_s2 = const_cast<float*>(out.scale);
  dispatch_bool(has_res, h16, write_norm, [&]<bool Res, bool H16, bool WN>() {
    dispatch_bpr_fast_120a(
        blocks_per_row,
        [&]<int T, int B>() {
          CUDA_CHECK(kernels::pdl_launch(quantize_norm_fast_120a_kernel<Res, H16, T, B, WN>, dim3(rows), dim3(T), 0,
                                         stream, true, args, x, w.smooth_scale, norm_out, begin, rows, codes, bs_u32,
                                         row_s2, cols, out.scale_stride));
        },
        [&]() {
          CUDA_CHECK(kernels::pdl_launch(quantize_norm_slow_kernel<Res, H16, WN, true>, dim3(rows), dim3(k_fast_threads),
                                         0, stream, false, args, x, w.smooth_scale, norm_out, begin, rows, codes, bs_u32,
                                         row_s2, cols, out.scale_stride));
        });
  });
  if (has_lora) project_lora_down(norm_out, w, rows, const_cast<__nv_bfloat16*>(out.lora_t), stream);
}

}
