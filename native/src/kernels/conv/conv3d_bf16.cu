#include "kernels/conv/conv3d_bf16.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#if defined(TELA_ROCM)
#include "kernels/linear/blas.h"
#include <cstdlib>
#endif

#include <algorithm>
#include <cstdint>

namespace tela::conv {
namespace {

constexpr int k_patch_channels = 12;
constexpr int k_im2col_threads = 256;

using kernels::is_aligned16;
using kernels::is_aligned8;

template <int BK>
__device__ __forceinline__ int smem_off(int row, int chunk) {
  if constexpr (BK == 32) return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3);
  else return row * 24 + (chunk << 3);
}

struct ConvKIter {
  int dt = 0;
  int kh = 0;
  int kw = 0;
  int c0 = 0;
  std::size_t w_off = 0;

  template <int BK, bool CIn12>
  __device__ __forceinline__ void advance(int c_in, std::size_t dt_stride) {
    if constexpr (CIn12) {
      if (++kw == 3) {
        kw = 0;
        if (++kh == 3) {
          kh = 0;
          ++dt;
          w_off = std::size_t(dt) * dt_stride;
          return;
        }
      }
      w_off += std::size_t(c_in);
    } else {
      c0 += BK;
      w_off += BK;
      if (c0 == c_in) {
        c0 = 0;
        if (++kw == 3) {
          kw = 0;
          if (++kh == 3) {
            kh = 0;
            ++dt;
            w_off = std::size_t(dt) * dt_stride;
          }
        }
      }
    }
  }
};

// Per-frame CTA tiling keeps frame pointers uniform and pins temporal input frames in L2.
template <int BM, int BN, int BK, int WarpsM, int WarpsN, int Stages, int MinBlocks, bool NearUp2x, bool CIn12 = false>
__global__ void __launch_bounds__(WarpsM* WarpsN * 32, MinBlocks)
    implicit_gemm_kernel(Conv3dParams p, int hw_out, int grid_hw, int grid_n, std::size_t in_frame,
                         std::size_t dt_stride, bool aligned_out16, int eff_pad_t, int eff_frames_in) {
  constexpr int k_warps = WarpsM * WarpsN;
  constexpr int k_threads = k_warps * 32;
  constexpr int k_wm = BM / WarpsM;
  constexpr int k_wn = BN / WarpsN;
  constexpr int k_mt = k_wm / 16;
  constexpr int k_nt = k_wn / 8;
  constexpr int k_chunks = CIn12 ? (BK / 4) : (BK / 8);
  constexpr int k_smem_stride = (BK == 32) ? 32 : 24;
  constexpr int k_stage_a = BM * k_smem_stride;
  constexpr int k_stage_b = BN * k_smem_stride;
  constexpr int k_stage_elems = k_stage_a + k_stage_b;
  constexpr int k_load_a = (BM * k_chunks) / k_threads;
  constexpr int k_load_b = (BN * k_chunks + k_threads - 1) / k_threads;
  constexpr int k_row_step = k_threads / k_chunks;
  constexpr int k_epi_stride = k_wn + 4;
  constexpr int k_vecs_per_row = k_wn / 8;

  static_assert((BM * k_chunks) % k_threads == 0);
  static_assert(Stages >= 3);
  static_assert(Stages * k_stage_elems * int(sizeof(__nv_bfloat16)) >=
                k_warps * 16 * k_epi_stride * int(sizeof(float)));

  extern __shared__ __align__(128) __nv_bfloat16 smem[];

  const int grid_m = grid_hw * p.frames;
  const int linear = int(blockIdx.x);
  constexpr int k_group_m = 8;
  const int blocks_per_group = k_group_m * grid_n;
  const int group_id = linear / blocks_per_group;
  const int first_m = group_id * k_group_m;
  const int rem = linear - group_id * blocks_per_group;
  const int cur_gm = min(k_group_m, grid_m - first_m);
  const int tile_m = first_m + (rem % cur_gm);
  const int tile_n = rem / cur_gm;

  const int tile_hw = tile_m / p.frames;
  const int to = tile_m - tile_hw * p.frames;
  const int hw0 = tile_hw * BM;
  const int n0 = tile_n * BN;
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / WarpsN;
  const int warp_n = warp - warp_m * WarpsN;
  const int warp_m0 = warp_m * k_wm;
  const int warp_n0 = warp_n * k_wn;

  const int chk = tid & (k_chunks - 1);
  const int row0 = tid / k_chunks;
  const int c_sub = CIn12 ? (chk * 4) : (chk * 8);

  int a_bh[k_load_a];
  int a_bw[k_load_a];
  std::uint32_t a_soff[k_load_a];
#pragma unroll
  for (int i = 0; i < k_load_a; ++i) {
    const int r = row0 + i * k_row_step;
    const int ghw = hw0 + r;
    if (ghw < hw_out) {
      const int oh = ghw / p.w_out;
      const int ow = ghw - oh * p.w_out;
      a_bh[i] = NearUp2x ? (oh - 1) : (oh * p.stride - p.pad_top);
      a_bw[i] = NearUp2x ? (ow - 1) : (ow * p.stride - p.pad_left);
    } else {
      a_bh[i] = -1000;
      a_bw[i] = -1000;
    }
    if constexpr (CIn12) {
      a_soff[i] = static_cast<std::uint32_t>((r * k_smem_stride + chk * 4) * int(sizeof(__nv_bfloat16)));
    } else {
      a_soff[i] = static_cast<std::uint32_t>(smem_off<BK>(r, chk) * int(sizeof(__nv_bfloat16)));
    }
  }

  std::size_t b_goff[k_load_b];
  std::uint32_t b_soff[k_load_b];
  bool b_valid[k_load_b];
  const std::size_t w_co_stride = std::size_t(9) * p.c_in;
#pragma unroll
  for (int i = 0; i < k_load_b; ++i) {
    const int r = row0 + i * k_row_step;
    const int gn = n0 + r;
    b_valid[i] = (r < BN) && (gn < p.c_out) && (!CIn12 || c_sub < k_patch_channels);
    b_goff[i] = b_valid[i] ? (std::size_t(gn) * w_co_stride + c_sub) : 0;
    if constexpr (CIn12) {
      b_soff[i] = (r < BN) ? static_cast<std::uint32_t>((k_stage_a + r * k_smem_stride + chk * 4) *
                                                        int(sizeof(__nv_bfloat16)))
                           : 0u;
    } else {
      b_soff[i] = (r < BN) ? static_cast<std::uint32_t>((k_stage_a + smem_off<BK>(r, chk)) *
                                                        int(sizeof(__nv_bfloat16)))
                           : 0u;
    }
  }

  auto resolve_frame = [&](int dt) -> const __nv_bfloat16* {
    if (dt >= p.kt) return nullptr;
    const int src_t = to * p.stride_t - eff_pad_t + dt;
    if (src_t >= 0 && src_t < eff_frames_in) return p.x + std::size_t(src_t) * in_frame;
    if (src_t >= eff_frames_in) return nullptr;
    if (src_t + p.c_len >= 0) return p.cache + std::size_t(src_t + p.c_len) * in_frame;
    if (p.replicate_first_frame) return p.x;
    return nullptr;
  };
  const __nv_bfloat16* const fp0 = resolve_frame(0);
  const __nv_bfloat16* const fp1 = resolve_frame(1);
  const __nv_bfloat16* const fp2 = resolve_frame(2);

  const std::uint32_t smem_base = kernels::smem_addr(smem);
  constexpr std::uint32_t k_stage_bytes = std::uint32_t(k_stage_elems * sizeof(__nv_bfloat16));
  const int h_lim = NearUp2x ? (p.h_in * 2) : p.h_in;
  const int w_lim = NearUp2x ? (p.w_in * 2) : p.w_in;

  auto issue_stage = [&](int stage_idx, const ConvKIter& ki) {
    const std::uint32_t st_addr = smem_base + std::uint32_t(stage_idx) * k_stage_bytes;
    const __nv_bfloat16* fptr = (ki.dt == 0) ? fp0 : ((ki.dt == 1) ? fp1 : fp2);
    const int c_off = ki.c0 + c_sub;
    const bool c_in_ok = !CIn12 || (c_sub < k_patch_channels);
#pragma unroll
    for (int i = 0; i < k_load_a; ++i) {
      const int ih = a_bh[i] + ki.kh;
      const int iw = a_bw[i] + ki.kw;
      const bool ok = (fptr != nullptr) && c_in_ok && (ih >= 0) && (ih < h_lim) && (iw >= 0) && (iw < w_lim);
      const int ih_src = NearUp2x ? (ih >> 1) : ih;
      const int iw_src = NearUp2x ? (iw >> 1) : iw;
      const __nv_bfloat16* gptr =
          ok ? (fptr + (std::size_t(ih_src) * p.w_in + iw_src) * p.c_in + c_off) : p.x;
      if constexpr (CIn12) kernels::cp_async8(st_addr + a_soff[i], gptr, ok ? 8 : 0);
      else kernels::cp_async16(st_addr + a_soff[i], gptr, ok ? 16 : 0);
    }
    const __nv_bfloat16* w_step = p.weight + ki.w_off;
#pragma unroll
    for (int i = 0; i < k_load_b; ++i) {
      if (row0 + i * k_row_step < BN) {
        const __nv_bfloat16* gptr = b_valid[i] ? (w_step + b_goff[i]) : p.weight;
        if constexpr (CIn12) kernels::cp_async8(st_addr + b_soff[i], gptr, b_valid[i] ? 8 : 0);
        else kernels::cp_async16(st_addr + b_soff[i], gptr, b_valid[i] ? 16 : 0);
      }
    }
  };

  const int k_c_steps = CIn12 ? 1 : (p.c_in / BK);
  const int total_k = p.kt * 9 * k_c_steps;
  ConvKIter ki{};
  auto issue_and_advance = [&](int stage_idx) {
    issue_stage(stage_idx, ki);
    ki.advance<BK, CIn12>(p.c_in, dt_stride);
  };
#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    if (s < total_k) issue_and_advance(s);
    kernels::cp_async_commit();
  }

  float acc[k_mt][k_nt][4];
#pragma unroll
  for (int mi = 0; mi < k_mt; ++mi) {
#pragma unroll
    for (int ni = 0; ni < k_nt; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
  }

  const int a_lane_row = warp_m0 + (lane & 15);
  const int a_lane_chk_bit = lane >> 4;
  const int b_lane_row2 = warp_n0 + ((lane >> 4) << 3) + (lane & 7);
  const int b_lane_row1 = warp_n0 + (lane & 7);
  const int b_lane_chk_bit = (lane >> 3) & 1;

  int r_stage = 0;
  int w_stage = Stages - 1;

  auto load_a_frag = [&](std::uint32_t (&fa)[k_mt][4], std::uint32_t rd_base, int k_chk) {
#pragma unroll
    for (int mi = 0; mi < k_mt; ++mi) {
      const int r = a_lane_row + mi * 16;
      const std::uint32_t a_addr =
          rd_base + std::uint32_t(smem_off<BK>(r, k_chk + a_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
      kernels::ldmatrix_x4(fa[mi], a_addr);
    }
  };

  auto load_b_pair = [&](std::uint32_t (&fb)[4], std::uint32_t rd_b_base, int k_chk, int ni) {
    const int br = b_lane_row2 + ni * 8;
    const std::uint32_t b_addr =
        rd_b_base + std::uint32_t(smem_off<BK>(br, k_chk + b_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
    kernels::ldmatrix_x4(fb, b_addr);
  };

  auto load_b_odd = [&](std::uint32_t (&fb)[2], std::uint32_t rd_b_base, int k_chk) {
    constexpr int ni = k_nt - 1;
    const int br = b_lane_row1 + ni * 8;
    const std::uint32_t b_addr =
        rd_b_base + std::uint32_t(smem_off<BK>(br, k_chk + b_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
    kernels::ldmatrix_x2(fb, b_addr);
  };

  auto mma_b_pair = [&](const std::uint32_t (&fa)[k_mt][4], const std::uint32_t (&fb)[4], int ni) {
#pragma unroll
    for (int mi = 0; mi < k_mt; ++mi) {
      kernels::mma_m16n8k16_bf16_x2(acc[mi][ni], acc[mi][ni + 1], fa[mi], fb[0], fb[1], fb[2], fb[3]);
    }
  };

  constexpr int k_sub_iters = BK / 16;
  constexpr int k_pairs = k_nt / 2;
  if (total_k > 0) {
    kernels::cp_async_wait<Stages - 2>();
    __syncthreads();
  }

  std::uint32_t fa[2][k_mt][4];
  std::uint32_t fb[2][4];
  std::uint32_t fb_odd[2];
  if (total_k > 0) {
    const std::uint32_t rd_base0 = smem_base;
    const std::uint32_t rd_b0 = rd_base0 + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));
    load_a_frag(fa[0], rd_base0, 0);
    if constexpr (k_pairs > 0) load_b_pair(fb[0], rd_b0, 0, 0);
  }

  for (int step = 0; step < total_k; ++step) {
    const std::uint32_t rd_base = smem_base + std::uint32_t(r_stage) * k_stage_bytes;
    const std::uint32_t rd_b_base = rd_base + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));

    auto run_ks = [&](int cur_buf, int cur_chk, bool load_next, int next_buf, int next_chk) {
#pragma unroll
      for (int p_idx = 0; p_idx < k_pairs; ++p_idx) {
        const int ni = p_idx * 2;
        if (p_idx + 1 < k_pairs) {
          load_b_pair(fb[(p_idx + 1) & 1], rd_b_base, cur_chk, ni + 2);
        } else if constexpr ((k_nt & 1) != 0) {
          load_b_odd(fb_odd, rd_b_base, cur_chk);
        }
        mma_b_pair(fa[cur_buf], fb[p_idx & 1], ni);
      }
      if (load_next) {
        load_a_frag(fa[next_buf], rd_base, next_chk);
        if constexpr (k_pairs > 0) load_b_pair(fb[0], rd_b_base, next_chk, 0);
      }
      if constexpr ((k_nt & 1) != 0) {
        constexpr int ni = k_nt - 1;
#pragma unroll
        for (int mi = 0; mi < k_mt; ++mi) {
          kernels::mma_m16n8k16_bf16(acc[mi][ni], fa[cur_buf][mi], fb_odd[0], fb_odd[1]);
        }
      }
    };

#pragma unroll
    for (int ks = 0; ks < k_sub_iters; ++ks) {
      if constexpr (k_sub_iters == 1) {
        if (step + (Stages - 1) < total_k) issue_and_advance(w_stage);
        kernels::cp_async_commit();
      }
      const bool has_next = (ks + 1 < k_sub_iters);
      run_ks(ks & 1, ks * 2, has_next, (ks + 1) & 1, (ks + 1) * 2);
      if constexpr (k_sub_iters >= 2) {
        if (ks == 0) {
          if (step + (Stages - 1) < total_k) issue_and_advance(w_stage);
          kernels::cp_async_commit();
        }
      }
    }

    if (++r_stage == Stages) r_stage = 0;
    if (++w_stage == Stages) w_stage = 0;

    if (step + 1 < total_k) {
      // Prevents ptxas from hoisting cp_async_wait above the trailing MMA instructions.
  #if !defined(TELA_ROCM)
    asm volatile("" :: "f"(acc[k_mt - 1][0][0]) : "memory");
#endif
      kernels::cp_async_wait<Stages - 2>();
      __syncthreads();
      const std::uint32_t nxt_base = smem_base + std::uint32_t(r_stage) * k_stage_bytes;
      const std::uint32_t nxt_b = nxt_base + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));
      load_a_frag(fa[0], nxt_base, 0);
      if constexpr (k_pairs > 0) load_b_pair(fb[0], nxt_b, 0, 0);
    }
  }

  kernels::cp_async_wait<0>();
  __syncthreads();

  float* warp_smem = reinterpret_cast<float*>(smem) + warp * (16 * k_epi_stride);
  float bias_val[k_nt][2];
#pragma unroll
  for (int ni = 0; ni < k_nt; ++ni) {
    const int col = n0 + warp_n0 + ni * 8 + (lane & 3) * 2;
    bias_val[ni][0] = (p.bias != nullptr && col < p.c_out) ? p.bias[col] : 0.0f;
    bias_val[ni][1] = (p.bias != nullptr && col + 1 < p.c_out) ? p.bias[col + 1] : 0.0f;
  }

  const std::size_t out_frame_base = std::size_t(to) * hw_out * p.c_out;
  const int g_warp_hw0 = hw0 + warp_m0;
  const int g_warp_n0 = n0 + warp_n0;
  const int lane_r0 = lane >> 2;
  const int lane_c0 = (lane & 3) * 2;

#pragma unroll
  for (int mi = 0; mi < k_mt; ++mi) {
    const int m_hw0 = g_warp_hw0 + mi * 16;
#pragma unroll
    for (int ni = 0; ni < k_nt; ++ni) {
      const float2 top{acc[mi][ni][0] + bias_val[ni][0], acc[mi][ni][1] + bias_val[ni][1]};
      const float2 bot{acc[mi][ni][2] + bias_val[ni][0], acc[mi][ni][3] + bias_val[ni][1]};
      *reinterpret_cast<float2*>(&warp_smem[lane_r0 * k_epi_stride + ni * 8 + lane_c0]) = top;
      *reinterpret_cast<float2*>(&warp_smem[(lane_r0 + 8) * k_epi_stride + ni * 8 + lane_c0]) = bot;
    }
    __syncwarp();

#pragma unroll
    for (int idx = lane; idx < 16 * k_vecs_per_row; idx += 32) {
      const int local_r = idx / k_vecs_per_row;
      const int vec_c = idx - local_r * k_vecs_per_row;
      const int local_c = vec_c * 8;
      const int ghw = m_hw0 + local_r;
      const int gcol = g_warp_n0 + local_c;
      if (ghw < hw_out && gcol < p.c_out) {
        const float* src = &warp_smem[local_r * k_epi_stride + local_c];
        const std::size_t at = out_frame_base + std::size_t(ghw) * p.c_out + gcol;
        if (aligned_out16 && gcol + 8 <= p.c_out) {
          float v[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) v[k] = src[k];
          if (p.residual != nullptr) {
            float r[8];
            kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.residual + at), r);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += r[k];
          }
          *reinterpret_cast<uint4*>(p.out + at) = kernels::pack_bf16x8(v);
        } else {
          for (int k = 0; k < 8 && gcol + k < p.c_out; ++k) {
            float val = src[k];
            if (p.residual != nullptr) val += to_f32(p.residual[at + k]);
            p.out[at + k] = from_f32<__nv_bfloat16>(val);
          }
        }
      }
    }
    __syncwarp();
  }
}

template <int BM, int BN, int BK, int WarpsM, int WarpsN, int Stages, int MinBlocks, bool NearUp2x, bool CIn12 = false>
void launch_implicit_gemm(const Conv3dParams& p, cudaStream_t stream) {
  constexpr int k_threads = WarpsM * WarpsN * 32;
  constexpr int k_smem_stride = (BK == 32) ? 32 : 24;
  constexpr int k_smem_bytes = Stages * (BM + BN) * k_smem_stride * int(sizeof(__nv_bfloat16));

  const int hw_out = p.h_out * p.w_out;
  const int grid_hw = (hw_out + BM - 1) / BM;
  const int grid_n = (p.c_out + BN - 1) / BN;
  const std::size_t in_frame = std::size_t(p.h_in) * p.w_in * p.c_in;
  const std::size_t dt_stride = std::size_t(p.c_out) * 9 * p.c_in;
  const bool aligned_out16 = (p.c_out % 8 == 0) && is_aligned16(p.out) &&
                             (p.residual == nullptr || is_aligned16(p.residual));

  const std::size_t blocks = std::size_t(grid_hw) * std::size_t(p.frames) * std::size_t(grid_n);
  TELA_CHECK(blocks > 0 && blocks <= 0xffffffffu, "conv3d_bf16: grid exceeds UINT_MAX");
  if constexpr (k_smem_bytes > 49152) {
    kernels::configure_smem<implicit_gemm_kernel<BM, BN, BK, WarpsM, WarpsN, Stages, MinBlocks, NearUp2x, CIn12>>(
        k_smem_bytes);
  }
  const int eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  const int eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  implicit_gemm_kernel<BM, BN, BK, WarpsM, WarpsN, Stages, MinBlocks, NearUp2x, CIn12>
      <<<static_cast<unsigned>(blocks), k_threads, k_smem_bytes, stream>>>(p, hw_out, grid_hw, grid_n, in_frame,
                                                                           dt_stride, aligned_out16, eff_pad_t,
                                                                           eff_frames_in);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void im2col_2d_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ col, int h_in,
                                 int w_in, int channels, int stride, int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t row_width = std::size_t(9) * channels;
  const std::size_t total = std::size_t(h_out) * w_out * row_width;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int tap = int(rem % 9);
  rem /= 9;
  const int ow = int(rem % w_out);
  const int oh = int(rem / w_out);

  const int kh = tap / 3;
  const int kw = tap - kh * 3;
  const int ih = oh * stride + kh - pad_top;
  const int iw = ow * stride + kw - pad_left;

  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    col[idx] = src[(std::size_t(ih) * w_in + iw) * channels + c];
  } else {
    col[idx] = from_f32<__nv_bfloat16>(0.0f);
  }
}

__global__ void im2col_3d_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ cache,
                                 __nv_bfloat16* __restrict__ col, int frames_out, int c_len, int h_in, int w_in,
                                 int channels, int kt, int stride_t, int eff_pad_t, bool replicate_first_frame,
                                 int stride, int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t taps = std::size_t(kt) * 9;
  const std::size_t row_width = taps * channels;
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t total = std::size_t(frames_out) * hw_out * row_width;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int spatial_tap = int(rem % 9);
  rem /= 9;
  const int dt = int(rem % kt);
  rem /= kt;
  const int ow = int(rem % w_out);
  rem /= w_out;
  const int oh = int(rem % h_out);
  const int to = int(rem / h_out);

  const int kh = spatial_tap / 3;
  const int kw = spatial_tap - kh * 3;
  const int ih = oh * stride + kh - pad_top;
  const int iw = ow * stride + kw - pad_left;
  if (ih < 0 || ih >= h_in || iw < 0 || iw >= w_in) {
    col[idx] = from_f32<__nv_bfloat16>(0.0f);
    return;
  }

  const int src_t = to * stride_t - eff_pad_t + dt;
  const std::size_t in_frame = std::size_t(h_in) * w_in * channels;
  const __nv_bfloat16* fptr = nullptr;
  if (src_t >= 0) fptr = x + std::size_t(src_t) * in_frame;
  else if (src_t + c_len >= 0) fptr = cache + std::size_t(src_t + c_len) * in_frame;
  else if (replicate_first_frame) fptr = x;

  col[idx] = fptr ? fptr[(std::size_t(ih) * w_in + iw) * channels + c] : from_f32<__nv_bfloat16>(0.0f);
}

#if defined(TELA_ROCM)

constexpr int k_rocm_conv3d_threads = 256;
constexpr int k_rocm_max_batch_frames = 32;

struct RocmFramePtrBatch {
  const __nv_bfloat16* ptrs[k_rocm_max_batch_frames];
};

// 单帧空间分块向量化 im2col（128-bit 搬 8 个 BF16，或 c_in==12 时 64-bit 搬 4 个 BF16）
template <typename VecT, bool NearUp2x>
__global__ void rocm_im2col_2d_slice_kernel(const __nv_bfloat16* __restrict__ fptr, __nv_bfloat16* __restrict__ col,
                                            int hw_begin, int m_cur, int h_in, int w_in, int w_out, int c_in,
                                            int vec_c, int stride, int pad_top, int pad_left) {
  const std::size_t row_vecs = std::size_t(9) * vec_c;
  const std::size_t total = std::size_t(m_cur) * row_vecs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int vc = static_cast<int>(idx % vec_c);
  std::size_t rem = idx / vec_c;
  const int tap = static_cast<int>(rem % 9);
  const int local_r = static_cast<int>(rem / 9);

  const int ghw = hw_begin + local_r;
  const int oh = ghw / w_out;
  const int ow = ghw - oh * w_out;
  const int kh = tap / 3;
  const int kw = tap - kh * 3;

  int ih_src = 0, iw_src = 0;
  bool ok = false;
  if constexpr (NearUp2x) {
    const int ih = oh - 1 + kh;
    const int iw = ow - 1 + kw;
    ok = (ih >= 0 && ih < h_in * 2 && iw >= 0 && iw < w_in * 2);
    ih_src = ih >> 1;
    iw_src = iw >> 1;
  } else {
    ih_src = oh * stride - pad_top + kh;
    iw_src = ow * stride - pad_left + kw;
    ok = (ih_src >= 0 && ih_src < h_in && iw_src >= 0 && iw_src < w_in);
  }

  auto* col_vec = reinterpret_cast<VecT*>(col);
  if (ok) {
    const auto* src_vec = reinterpret_cast<const VecT*>(fptr + (std::size_t(ih_src) * w_in + iw_src) * c_in);
    col_vec[idx] = src_vec[vc];
  } else {
    col_vec[idx] = VecT{};
  }
}

// 多帧合批向量化 im2col（面向小分辨率高帧数层，降低发射开销并喂饱 rocBLAS）
template <typename VecT, bool NearUp2x>
__global__ void rocm_im2col_multiframe_dt_kernel(RocmFramePtrBatch fb, __nv_bfloat16* __restrict__ col, int f_cur,
                                                 int hw_out, int h_in, int w_in, int w_out, int c_in, int vec_c,
                                                 int stride, int pad_top, int pad_left) {
  const std::size_t row_vecs = std::size_t(9) * vec_c;
  const std::size_t total = std::size_t(f_cur) * hw_out * row_vecs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int vc = static_cast<int>(idx % vec_c);
  std::size_t rem = idx / vec_c;
  const int tap = static_cast<int>(rem % 9);
  const int local_r = static_cast<int>(rem / 9);

  const int lf = local_r / hw_out;
  const __nv_bfloat16* fptr = fb.ptrs[lf];
  auto* col_vec = reinterpret_cast<VecT*>(col);
  if (fptr == nullptr) {
    col_vec[idx] = VecT{};
    return;
  }

  const int ghw = local_r - lf * hw_out;
  const int oh = ghw / w_out;
  const int ow = ghw - oh * w_out;
  const int kh = tap / 3;
  const int kw = tap - kh * 3;

  int ih_src = 0, iw_src = 0;
  bool ok = false;
  if constexpr (NearUp2x) {
    const int ih = oh - 1 + kh;
    const int iw = ow - 1 + kw;
    ok = (ih >= 0 && ih < h_in * 2 && iw >= 0 && iw < w_in * 2);
    ih_src = ih >> 1;
    iw_src = iw >> 1;
  } else {
    ih_src = oh * stride - pad_top + kh;
    iw_src = ow * stride - pad_left + kw;
    ok = (ih_src >= 0 && ih_src < h_in && iw_src >= 0 && iw_src < w_in);
  }

  if (ok) {
    const auto* src_vec = reinterpret_cast<const VecT*>(fptr + (std::size_t(ih_src) * w_in + iw_src) * c_in);
    col_vec[idx] = src_vec[vc];
  } else {
    col_vec[idx] = VecT{};
  }
}

// 128-bit 向量化尾处理：FP32 累加结果 + FP32 偏置 + BF16 残差（允许 residual == out）写回 BF16
__global__ void rocm_conv3d_epilogue_vec8_kernel(const float* __restrict__ acc, const float* __restrict__ bias,
                                                 const __nv_bfloat16* __restrict__ residual,
                                                 __nv_bfloat16* __restrict__ out, int m_rows, int c_out) {
  const int vec_n = c_out >> 3;
  const std::size_t total = std::size_t(m_rows) * vec_n;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int vn = static_cast<int>(idx % vec_n);
  const int col = vn << 3;
  const std::size_t base = idx << 3;

  float v[8];
  if (acc != nullptr) {
    const float4 a0 = *reinterpret_cast<const float4*>(acc + base);
    const float4 a1 = *reinterpret_cast<const float4*>(acc + base + 4);
    v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
    v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = 0.0f;
  }
  if (bias != nullptr) {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] += bias[col + k];
  }
  if (residual != nullptr) {
    float r[8];
    kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>(residual + base), r);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] += r[k];
  }
  *reinterpret_cast<uint4*>(out + base) = kernels::pack_bf16x8(v);
}

__global__ void rocm_conv3d_epilogue_scalar_kernel(const float* __restrict__ acc, const float* __restrict__ bias,
                                                   const __nv_bfloat16* __restrict__ residual,
                                                   __nv_bfloat16* __restrict__ out, int m_rows, int c_out) {
  const std::size_t total = std::size_t(m_rows) * c_out;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int col = static_cast<int>(idx % c_out);
  float val = (acc != nullptr) ? acc[idx] : 0.0f;
  if (bias != nullptr) val += bias[col];
  if (residual != nullptr) val += to_f32(residual[idx]);
  out[idx] = from_f32<__nv_bfloat16>(val);
}

struct RocmConv3dScratch {
  void* col = nullptr;
  std::size_t col_bytes = 0;
  void* acc = nullptr;
  std::size_t acc_bytes = 0;
  int dev = -1;

  void release() noexcept {
    if (col) {
      (void)cudaFree(col);
      col = nullptr;
      col_bytes = 0;
    }
    if (acc) {
      (void)cudaFree(acc);
      acc = nullptr;
      acc_bytes = 0;
    }
    dev = -1;
  }

  ~RocmConv3dScratch() { release(); }

  bool ensure(int cur_dev, std::size_t need_col, std::size_t need_acc, bool capturing, cudaStream_t stream) {
    if (dev != -1 && dev != cur_dev) {
      if (capturing) return false;
      release();
    }
    if (need_col <= col_bytes && need_acc <= acc_bytes && (dev == cur_dev || (col == nullptr && acc == nullptr))) {
      return true;
    }
    if (capturing) return false;

    if (need_col > col_bytes) {
      if (col) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        (void)cudaFree(col);
        col = nullptr;
        col_bytes = 0;
      }
      const std::size_t alloc_b = round_up(need_col, std::size_t(1 << 20));
      CUDA_CHECK(cudaMalloc(&col, alloc_b));
      col_bytes = alloc_b;
      dev = cur_dev;
    }
    if (need_acc > acc_bytes) {
      if (acc) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        (void)cudaFree(acc);
        acc = nullptr;
        acc_bytes = 0;
      }
      const std::size_t alloc_b = round_up(need_acc, std::size_t(1 << 20));
      CUDA_CHECK(cudaMalloc(&acc, alloc_b));
      acc_bytes = alloc_b;
      dev = cur_dev;
    }
    return true;
  }
};

RocmConv3dScratch& rocm_conv3d_scratch() {
  thread_local RocmConv3dScratch s;
  return s;
}

bool rocm_conv3d_force_implicit() noexcept {
  static const bool force = [] {
    const char* v = std::getenv("TELA_ROCM_CONV3D_IMPLICIT");
    return v != nullptr && v[0] == '1';
  }();
  return force;
}

// 尝试使用 ROCm L3 驻留分块 im2col + rocBLAS BF16->FP32 WMMA GEMM；图捕获且未预分配时返回 false 回退旧核
bool try_rocm_conv3d_bf16(const Conv3dParams& p, int eff_frames_in, int eff_pad_t, cudaStream_t stream) {
  if (rocm_conv3d_force_implicit()) return false;

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);

  int cur_dev = 0;
  if (cudaGetDevice(&cur_dev) != cudaSuccess) cur_dev = 0;

  const int hw_out = p.h_out * p.w_out;
  const int k_dt = 9 * p.c_in;
  const std::size_t col_row_bytes = std::size_t(k_dt) * sizeof(__nv_bfloat16);
  const std::size_t acc_row_bytes = std::size_t(p.c_out) * sizeof(float);

  // 目标将 col(<=36 MiB) + acc(<=16 MiB) 控制在 52 MiB 以内，热驻留 RDNA4 64 MiB Infinity Cache 避免击穿
  std::size_t col_budget = std::size_t(36) << 20;
  std::size_t acc_budget = std::size_t(16) << 20;

  RocmConv3dScratch& sc = rocm_conv3d_scratch();
  const std::size_t total_rows = std::size_t(p.frames) * hw_out;
  const std::size_t max_possible_col = total_rows * col_row_bytes;
  const std::size_t max_possible_acc = total_rows * acc_row_bytes;
  if (!capturing && (sc.dev != cur_dev || std::min(col_budget, max_possible_col) > sc.col_bytes ||
                     std::min(acc_budget, max_possible_acc) > sc.acc_bytes)) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 0) {
      const std::size_t safe_total = std::max<std::size_t>(std::size_t(4) << 20, free_b / 4);
      if (safe_total < col_budget + acc_budget) {
        col_budget = std::max<std::size_t>(std::size_t(2) << 20, (safe_total * 2) / 3);
        acc_budget = std::max<std::size_t>(std::size_t(2) << 20, safe_total - col_budget);
      }
    }
  }

  int m_chunk = static_cast<int>(std::min(col_budget / col_row_bytes, acc_budget / acc_row_bytes));
  if (m_chunk >= 64) {
    m_chunk &= ~63;
  } else {
    m_chunk = std::max(1, m_chunk);
  }
  const int m_need = static_cast<int>(std::min<std::size_t>(total_rows, std::size_t(m_chunk)));
  if (!sc.ensure(cur_dev, std::size_t(m_need) * col_row_bytes, std::size_t(m_need) * acc_row_bytes, capturing, stream)) {
    return false;
  }

  auto* col_buf = reinterpret_cast<__nv_bfloat16*>(sc.col);
  auto* acc_buf = reinterpret_cast<float*>(sc.acc);

  const std::size_t in_frame = std::size_t(p.h_in) * p.w_in * p.c_in;
  const std::size_t out_frame = std::size_t(hw_out) * p.c_out;
  const std::size_t dt_stride = std::size_t(p.c_out) * k_dt;
  const bool is_c12 = (p.c_in == k_patch_channels);

  auto resolve_frame = [&](int to, int dt) -> const __nv_bfloat16* {
    const int src_t = to * p.stride_t - eff_pad_t + dt;
    if (src_t >= 0 && src_t < eff_frames_in) return p.x + std::size_t(src_t) * in_frame;
    if (src_t >= eff_frames_in) return nullptr;
    if (src_t + p.c_len >= 0) return p.cache + std::size_t(src_t + p.c_len) * in_frame;
    if (p.replicate_first_frame) return p.x;
    return nullptr;
  };

  auto launch_epilogue = [&](const float* acc_ptr, const __nv_bfloat16* res_ptr, __nv_bfloat16* out_ptr, int m_cur) {
    const bool use_vec8 = (p.c_out % 8 == 0) && is_aligned16(out_ptr) && (res_ptr == nullptr || is_aligned16(res_ptr));
    if (use_vec8) {
      const std::size_t total_v = std::size_t(m_cur) * (p.c_out >> 3);
      rocm_conv3d_epilogue_vec8_kernel<<<blocks_for(total_v, k_rocm_conv3d_threads), k_rocm_conv3d_threads, 0, stream>>>(
          acc_ptr, p.bias, res_ptr, out_ptr, m_cur, p.c_out);
    } else {
      const std::size_t total_s = std::size_t(m_cur) * p.c_out;
      rocm_conv3d_epilogue_scalar_kernel<<<blocks_for(total_s, k_rocm_conv3d_threads), k_rocm_conv3d_threads, 0,
                                           stream>>>(acc_ptr, p.bias, res_ptr, out_ptr, m_cur, p.c_out);
    }
    CUDA_CHECK(cudaGetLastError());
  };

  auto launch_gemm = [&](int dt, int m_cur, bool accumulate) {
    linear::DenseGemm g{};
    g.w = p.weight + std::size_t(dt) * dt_stride;
    g.x = col_buf;
    g.y = acc_buf;
    g.m = m_cur;
    g.n = p.c_out;
    g.k = k_dt;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.alpha = 1.0f;
    g.beta = accumulate ? 1.0f : 0.0f;
    g.trans_w = true;
    g.trans_x = false;
    linear::dense_gemm(g, stream);
  };

  auto run_im2col_slice = [&](const __nv_bfloat16* fptr, int hw0, int m_cur) {
    if (is_c12) {
      const int vec_c = p.c_in / 4;
      const std::size_t total = std::size_t(m_cur) * 9 * vec_c;
      rocm_im2col_2d_slice_kernel<uint2, false><<<blocks_for(total, k_rocm_conv3d_threads), k_rocm_conv3d_threads, 0,
                                                  stream>>>(fptr, col_buf, hw0, m_cur, p.h_in, p.w_in, p.w_out, p.c_in,
                                                            vec_c, p.stride, p.pad_top, p.pad_left);
    } else {
      const int vec_c = p.c_in / 8;
      const std::size_t total = std::size_t(m_cur) * 9 * vec_c;
      if (p.nearest_up_2x) {
        rocm_im2col_2d_slice_kernel<uint4, true><<<blocks_for(total, k_rocm_conv3d_threads), k_rocm_conv3d_threads, 0,
                                                   stream>>>(fptr, col_buf, hw0, m_cur, p.h_in, p.w_in, p.w_out, p.c_in,
                                                             vec_c, p.stride, p.pad_top, p.pad_left);
      } else {
        rocm_im2col_2d_slice_kernel<uint4, false><<<blocks_for(total, k_rocm_conv3d_threads), k_rocm_conv3d_threads, 0,
                                                    stream>>>(fptr, col_buf, hw0, m_cur, p.h_in, p.w_in, p.w_out,
                                                              p.c_in, vec_c, p.stride, p.pad_top, p.pad_left);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  };

  auto run_im2col_batch = [&](const RocmFramePtrBatch& fb, int f_cur) {
    const int m_cur = f_cur * hw_out;
    if (is_c12) {
      const int vec_c = p.c_in / 4;
      const std::size_t total = std::size_t(m_cur) * 9 * vec_c;
      rocm_im2col_multiframe_dt_kernel<uint2, false><<<blocks_for(total, k_rocm_conv3d_threads), k_rocm_conv3d_threads,
                                                       0, stream>>>(fb, col_buf, f_cur, hw_out, p.h_in, p.w_in, p.w_out,
                                                                    p.c_in, vec_c, p.stride, p.pad_top, p.pad_left);
    } else {
      const int vec_c = p.c_in / 8;
      const std::size_t total = std::size_t(m_cur) * 9 * vec_c;
      if (p.nearest_up_2x) {
        rocm_im2col_multiframe_dt_kernel<uint4, true><<<blocks_for(total, k_rocm_conv3d_threads), k_rocm_conv3d_threads,
                                                        0, stream>>>(fb, col_buf, f_cur, hw_out, p.h_in, p.w_in,
                                                                     p.w_out, p.c_in, vec_c, p.stride, p.pad_top,
                                                                     p.pad_left);
      } else {
        rocm_im2col_multiframe_dt_kernel<uint4, false><<<blocks_for(total, k_rocm_conv3d_threads),
                                                         k_rocm_conv3d_threads, 0, stream>>>(
            fb, col_buf, f_cur, hw_out, p.h_in, p.w_in, p.w_out, p.c_in, vec_c, p.stride, p.pad_top, p.pad_left);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  };

  if (p.frames > 1 && hw_out <= m_chunk / 2) {
    const int f_batch = std::min(p.frames, std::min(k_rocm_max_batch_frames, m_chunk / hw_out));
    for (int to0 = 0; to0 < p.frames; to0 += f_batch) {
      const int f_cur = std::min(f_batch, p.frames - to0);
      const int m_cur = f_cur * hw_out;
      bool has_acc = false;
      bool has_prev_fb = false;
      RocmFramePtrBatch prev_fb{};

      for (int dt = 0; dt < p.kt; ++dt) {
        RocmFramePtrBatch fb{};
        bool any_valid = false;
        bool same_as_prev = has_prev_fb;
        for (int lf = 0; lf < f_cur; ++lf) {
          const __nv_bfloat16* fp = resolve_frame(to0 + lf, dt);
          fb.ptrs[lf] = fp;
          if (fp != nullptr) any_valid = true;
          if (same_as_prev && fp != prev_fb.ptrs[lf]) same_as_prev = false;
        }
        if (!any_valid) continue;
        if (!same_as_prev) {
          run_im2col_batch(fb, f_cur);
          prev_fb = fb;
          has_prev_fb = true;
        }
        launch_gemm(dt, m_cur, has_acc);
        has_acc = true;
      }

      const std::size_t off = std::size_t(to0) * out_frame;
      launch_epilogue(has_acc ? acc_buf : nullptr, p.residual ? (p.residual + off) : nullptr, p.out + off, m_cur);
    }
  } else {
    for (int to = 0; to < p.frames; ++to) {
      const __nv_bfloat16* fptrs[3] = {nullptr, nullptr, nullptr};
      for (int dt = 0; dt < p.kt; ++dt) fptrs[dt] = resolve_frame(to, dt);
      const std::size_t frame_off = std::size_t(to) * out_frame;

      for (int hw0 = 0; hw0 < hw_out; hw0 += m_chunk) {
        const int m_cur = std::min(m_chunk, hw_out - hw0);
        bool has_acc = false;
        const __nv_bfloat16* last_fptr = nullptr;

        for (int dt = 0; dt < p.kt; ++dt) {
          const __nv_bfloat16* fp = fptrs[dt];
          if (fp == nullptr) continue;
          if (fp != last_fptr) {
            run_im2col_slice(fp, hw0, m_cur);
            last_fptr = fp;
          }
          launch_gemm(dt, m_cur, has_acc);
          has_acc = true;
        }

        const std::size_t off = frame_off + std::size_t(hw0) * p.c_out;
        launch_epilogue(has_acc ? acc_buf : nullptr, p.residual ? (p.residual + off) : nullptr, p.out + off, m_cur);
      }
    }
  }
  return true;
}

#endif  // defined(TELA_ROCM)

}

bool supports_bf16_3d(int c_in, int c_out) noexcept {
  return c_in > 0 && c_out > 0 && ((c_in % 16 == 0) || c_in == k_patch_channels);
}

void conv3d_bf16(const Conv3dParams& p, cudaStream_t stream) {
  TELA_CHECK(p.x != nullptr && p.weight != nullptr && p.out != nullptr && p.x != p.out, "conv3d_bf16: invalid pointer");
  TELA_CHECK(p.frames > 0 && p.h_in > 0 && p.w_in > 0 && p.h_out > 0 && p.w_out > 0 && p.c_in > 0 && p.c_out > 0 &&
               p.stride > 0 && p.c_len >= 0,
           "conv3d_bf16: invalid dimensions");
  TELA_CHECK(p.kt == 1 || p.kt == 3, "conv3d_bf16: kt must be 1 or 3");
  TELA_CHECK(p.stride_t == 1 || p.stride_t == 2, "conv3d_bf16: stride_t must be 1 or 2");
  const int eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  const int eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  TELA_CHECK(eff_pad_t >= 0 && p.c_len <= eff_pad_t, "conv3d_bf16: invalid pad_t or c_len > pad_t");
  TELA_CHECK(p.pad_t_back >= 0, "conv3d_bf16: pad_t_back must be non-negative");
  TELA_CHECK((p.frames - 1) * p.stride_t - eff_pad_t + (p.kt - 1) < eff_frames_in + p.pad_t_back,
           "conv3d_bf16: temporal receptive field exceeds frames_in + pad_t_back");
  TELA_CHECK((p.c_in % 16 == 0) || p.c_in == k_patch_channels, "conv3d_bf16: c_in must be 12 or a multiple of 16");
  if (p.c_len > 0) TELA_CHECK(p.cache != nullptr, "conv3d_bf16: c_len > 0 requires non-null cache");
  if (p.nearest_up_2x) {
    TELA_CHECK(p.stride == 1 && p.pad_top == 1 && p.pad_left == 1 && p.h_out == p.h_in * 2 && p.w_out == p.w_in * 2,
             "conv3d_bf16: nearest_up_2x requires stride=1, pad=1, and 2x spatial output");
  }
  const std::size_t in_bytes = std::size_t(eff_frames_in) * p.h_in * p.w_in * p.c_in * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(p.frames) * p.h_out * p.w_out * p.c_out * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(p.out, out_bytes, p.x, in_bytes), "conv3d_bf16: out overlaps x");
  if (p.c_len > 0) {
    const std::size_t cache_bytes = std::size_t(p.c_len) * p.h_in * p.w_in * p.c_in * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(p.out, out_bytes, p.cache, cache_bytes), "conv3d_bf16: out overlaps cache");
  }

  if (p.c_in == k_patch_channels) {
    TELA_CHECK(!p.nearest_up_2x, "conv3d_bf16: c_in==12 does not support nearest_up_2x");
    TELA_CHECK(is_aligned8(p.x) && is_aligned8(p.weight) && (p.cache == nullptr || is_aligned8(p.cache)),
             "conv3d_bf16: c_in==12 requires 8-byte alignment");
#if defined(TELA_ROCM)
    if (try_rocm_conv3d_bf16(p, eff_frames_in, eff_pad_t, stream)) return;
#endif
    if (p.c_out % 160 == 0) {
      launch_implicit_gemm<128, 160, 16, 2, 4, 4, 1, false, true>(p, stream);
    } else {
      launch_implicit_gemm<64, 64, 16, 2, 2, 4, 2, false, true>(p, stream);
    }
    return;
  }

  TELA_CHECK(is_aligned16(p.x) && is_aligned16(p.weight) && (p.cache == nullptr || is_aligned16(p.cache)),
           "conv3d_bf16: x, cache, and weight must be 16-byte aligned");

#if defined(TELA_ROCM)
  if (try_rocm_conv3d_bf16(p, eff_frames_in, eff_pad_t, stream)) return;
#endif

  const std::size_t total_m = std::size_t(p.frames) * std::size_t(p.h_out) * std::size_t(p.w_out);
  kernels::dispatch_bool(p.nearest_up_2x, [&](auto up_tag) {
    constexpr bool k_up = decltype(up_tag)::value;
    if (p.c_in % 32 == 0) {
      const int smem_optin = kernels::device_smem_per_block_optin();
      if (p.c_out % 160 == 0 && total_m >= 16384 && smem_optin >= 4 * (128 + 160) * 32 * int(sizeof(__nv_bfloat16))) {
        launch_implicit_gemm<128, 160, 32, 2, 4, 4, 1, k_up>(p, stream);
      } else if (p.c_out % 128 == 0 && total_m >= 16384 && smem_optin >= 4 * (128 + 128) * 32 * int(sizeof(__nv_bfloat16))) {
        launch_implicit_gemm<128, 128, 32, 2, 4, 4, 1, k_up>(p, stream);
      } else if ((p.c_out % 128 == 0 || p.c_out % 160 == 0) && total_m >= 4096) {
        bool pick_160 = (p.c_out % 160 == 0) && (p.c_out % 128 != 0);
        if (p.c_out % 160 == 0 && p.c_out % 128 == 0) {
          const int wave = std::max(1, kernels::device_sm_count() * 2);
          const int grid_m = ((p.h_out * p.w_out + 63) / 64) * p.frames;
          const int c160 = grid_m * (p.c_out / 160);
          const int c128 = grid_m * (p.c_out / 128);
          const int w160 = ((c160 + wave - 1) / wave) * wave;
          const int w128 = ((c128 + wave - 1) / wave) * wave;
          pick_160 = (std::int64_t(c160) * w128 >= std::int64_t(c128) * w160);
        }
        if (pick_160) {
          launch_implicit_gemm<64, 160, 32, 1, 4, 3, 2, k_up>(p, stream);
        } else {
          launch_implicit_gemm<64, 128, 32, 1, 4, 3, 2, k_up>(p, stream);
        }
      } else if (p.c_out <= 64 && total_m >= 4096) {
        launch_implicit_gemm<128, 64, 32, 2, 2, 3, 2, k_up>(p, stream);
      } else {
        launch_implicit_gemm<64, 64, 32, 2, 2, 4, 2, k_up>(p, stream);
      }
    } else {
      launch_implicit_gemm<64, 64, 16, 2, 2, 4, 2, k_up>(p, stream);
    }
  });
}

void im2col_2d(const __nv_bfloat16* src, __nv_bfloat16* col, int h_in, int w_in, int channels, int stride, int pad_top,
               int pad_left, int h_out, int w_out, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && col != nullptr, "im2col_2d: null pointer");
  TELA_CHECK(h_in > 0 && w_in > 0 && channels > 0 && stride > 0 && h_out > 0 && w_out > 0,
           "im2col_2d: invalid dimensions");
  const std::size_t in_bytes = std::size_t(h_in) * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t total = std::size_t(h_out) * w_out * 9 * channels;
  TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), src, in_bytes), "im2col_2d: col overlaps src");
  im2col_2d_kernel<<<blocks_for(total, k_im2col_threads), k_im2col_threads, 0, stream>>>(
      src, col, h_in, w_in, channels, stride, pad_top, pad_left, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_3d(const __nv_bfloat16* x, const __nv_bfloat16* cache, __nv_bfloat16* col, int frames_out, int frames_in,
               int c_len, int h_in, int w_in, int channels, int kt, int stride_t, int pad_t,
               bool replicate_first_frame, int stride, int pad_top, int pad_left, int h_out, int w_out,
               cudaStream_t stream) {
  TELA_CHECK(x != nullptr && col != nullptr, "im2col_3d: null pointer");
  TELA_CHECK(frames_out > 0 && frames_in > 0 && c_len >= 0 && h_in > 0 && w_in > 0 && channels > 0 &&
               (kt == 1 || kt == 3) && (stride_t == 1 || stride_t == 2) && stride > 0 && h_out > 0 && w_out > 0,
           "im2col_3d: invalid dimensions");
  const int eff_pad_t = (pad_t >= 0) ? pad_t : (kt - 1);
  TELA_CHECK(eff_pad_t >= 0 && c_len <= eff_pad_t, "im2col_3d: invalid pad_t or c_len > pad_t");
  TELA_CHECK((frames_out - 1) * stride_t - eff_pad_t + (kt - 1) < frames_in, "im2col_3d: exceeds frames_in");
  if (c_len > 0) TELA_CHECK(cache != nullptr, "im2col_3d: c_len > 0 requires cache");
  const std::size_t in_bytes = std::size_t(frames_in) * h_in * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t total = std::size_t(frames_out) * h_out * w_out * kt * 9 * channels;
  TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), x, in_bytes), "im2col_3d: col overlaps x");
  if (c_len > 0) {
    const std::size_t cache_bytes = std::size_t(c_len) * h_in * w_in * channels * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), cache, cache_bytes), "im2col_3d: col overlaps cache");
  }
  im2col_3d_kernel<<<blocks_for(total, k_im2col_threads), k_im2col_threads, 0, stream>>>(
      x, cache, col, frames_out, c_len, h_in, w_in, channels, kt, stride_t, eff_pad_t, replicate_first_frame, stride,
      pad_top, pad_left, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

}
