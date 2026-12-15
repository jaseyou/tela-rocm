#include "kernels/linear/w4a8_signmag.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/linear/w4a8_signmag_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::linear::w4a8_signmag {
namespace {

using namespace tela::kernels;

constexpr int k_tn = 128;
constexpr int k_bk = 128;
constexpr int k_nt = 256;
constexpr int k_wstride_bytes = 80;

template <bool k_vec4>
__global__ void __launch_bounds__(256)
quantize_rows_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ inv_smooth,
                     std::int8_t* __restrict__ q_out, float* __restrict__ row_scale, int m, int cols,
                     int padded_cols, int x_row_stride, bool row_sharded) {
  const int row = static_cast<int>(blockIdx.x);
  const int r_idx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (row >= m) return;

  const __nv_bfloat16* x_row =
      x + static_cast<std::size_t>(row) * x_row_stride + (row_sharded ? static_cast<std::size_t>(r_idx) * cols : 0u);
  const float* inv_row =
      inv_smooth + (row_sharded ? static_cast<std::size_t>(r_idx) * padded_cols : 0u);
  std::int8_t* q_row = q_out + (static_cast<std::size_t>(r_idx) * m + row) * padded_cols;

  __shared__ float sm8[8];
  float local_max = 0.0f;
  if constexpr (k_vec4) {
    const auto* x4 = reinterpret_cast<const uint2*>(x_row);
    const auto* inv4 = reinterpret_cast<const float4*>(inv_row);
    const int cols4 = cols >> 2;
    for (int i = tid; i < cols4; i += 256) {
      const uint2 xb = x4[i];
      const float4 iv = __ldg(inv4 + i);
      local_max = fmaxf(local_max, fabsf(bf16_lo_to_f32(xb.x) * iv.x));
      local_max = fmaxf(local_max, fabsf(bf16_hi_to_f32(xb.x) * iv.y));
      local_max = fmaxf(local_max, fabsf(bf16_lo_to_f32(xb.y) * iv.z));
      local_max = fmaxf(local_max, fabsf(bf16_hi_to_f32(xb.y) * iv.w));
    }
  } else {
    for (int c = tid; c < cols; c += 256) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(x_row[c]) * __ldg(inv_row + c)));
    }
  }
  const float amax = block_reduce_max<256>(local_max, sm8);
  const float scale = fmaxf(amax, 1.0e-8f) * (1.0f / 127.0f);
  if (tid == 0) row_scale[static_cast<std::size_t>(r_idx) * m + row] = scale;

  if constexpr (k_vec4) {
    const auto* x4 = reinterpret_cast<const uint2*>(x_row);
    const auto* inv4 = reinterpret_cast<const float4*>(inv_row);
    auto* q4 = reinterpret_cast<std::uint32_t*>(q_row);
    const int cols4 = cols >> 2;
    const int padded4 = padded_cols >> 2;
    for (int i = tid; i < padded4; i += 256) {
      if (i < cols4) {
        const uint2 xb = x4[i];
        const float4 iv = __ldg(inv4 + i);
        q4[i] = quant_pack_i8x4(bf16_lo_to_f32(xb.x) * iv.x, bf16_hi_to_f32(xb.x) * iv.y,
                                bf16_lo_to_f32(xb.y) * iv.z, bf16_hi_to_f32(xb.y) * iv.w, scale);
      } else {
        q4[i] = 0u;
      }
    }
  } else {
    for (int c = tid; c < padded_cols; c += 256) {
      q_row[c] = (c < cols) ? quant_f32_to_i8(__bfloat162float(x_row[c]) * __ldg(inv_row + c), scale) : 0;
    }
  }
}

struct GemmParams {
  const std::int8_t* q_a;
  const float* row_scale;
  const std::uint8_t* packed;
  const std::uint8_t* group_scale;
  const float* channel_scale;
  __nv_bfloat16* y;
  int m;
  int total_n;
  int padded_k;
  int r_count;
};

template <int k_tm, bool k_row_sharded>
__global__ void __launch_bounds__(k_nt, 2) signmag_gemm_kernel(const GemmParams g) {
  constexpr int k_mt = k_tm / 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int m0 = static_cast<int>(blockIdx.y) * k_tm;
  const int n0 = static_cast<int>(blockIdx.x) * k_tn;
  if (m0 >= g.m || n0 >= g.total_n) return;

  __shared__ __align__(128) std::uint8_t a_smem[2][k_tm * k_bk];
  __shared__ __align__(128) std::uint8_t w_smem[2][k_tn * k_wstride_bytes];

  const int n_ks = g.padded_k / k_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;

  // (kk*2 + (lane>>4)) ^ (row&7) == ((lane>>4) ^ (row&7)) ^ (kk*2): disjoint bit 0 and bits 2:1.
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;

  float out_acc[k_row_sharded ? k_mt : 1][2][4];
  if constexpr (k_row_sharded) {
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        out_acc[mt][nt][0] = out_acc[mt][nt][1] = out_acc[mt][nt][2] = out_acc[mt][nt][3] = 0.0f;
      }
    }
  }

  const std::int8_t* q_rank = g.q_a;
  const std::uint8_t* w_rank = g.packed;
  const std::uint8_t* gs_rank = g.group_scale;
  const std::size_t q_rank_stride = static_cast<std::size_t>(g.m) * g.padded_k;
  const std::size_t w_rank_stride = static_cast<std::size_t>(g.total_n) * code_row_bytes;
  const std::size_t gs_rank_stride = static_cast<std::size_t>(g.total_n) * gs_row_bytes;
  const int ranks_n = k_row_sharded ? g.r_count : 1;
  for (int r_idx = 0; r_idx < ranks_n; ++r_idx) {
    if constexpr (k_row_sharded) {
      if (r_idx > 0) __syncthreads();
    }

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_addr(a_smem[stage]);
      std::uint8_t* w_slot = w_smem[stage];
#pragma unroll
      for (int i = 0; i < k_tm / 32; ++i) {
        const int r = a_r0 + 32 * i;
        const int gr = m0 + r;
        const int safe_r = gr < g.m ? gr : (g.m - 1);
        const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, a_ch));
        cp_async16(dst, q_rank + static_cast<std::size_t>(safe_r) * g.padded_k + ks * k_bk + a_ch * 16,
                   gr < g.m ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = w_r0 + 64 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.total_n ? gn : (g.total_n - 1);
        cp_async16(w_slot + r * k_wstride_bytes + w_ch * 16,
                   w_rank + static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16,
                   gn < g.total_n ? 16 : 0);
      }
      if (tid < k_tn) {
        std::uint8_t* gs_dst = w_slot + tid * k_wstride_bytes + 64;
        if (n0 + tid < g.total_n) {
          cp_async8(gs_dst, gs_rank + static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8);
        } else {
          *reinterpret_cast<uint2*>(gs_dst) = make_uint2(0u, 0u);
        }
      }
    };

    std::int32_t iacc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_addr(a_smem[cur]);
      const std::uint8_t* w_stage = w_smem[cur];
      const std::uint8_t* wr0_s = w_stage + (warp * 16 + grp) * k_wstride_bytes;
      const std::uint8_t* wr1_s = w_stage + (warp * 16 + 8 + grp) * k_wstride_bytes;
      const uint2 gs0 = *reinterpret_cast<const uint2*>(wr0_s + 64);
      const uint2 gs1 = *reinterpret_cast<const uint2*>(wr1_s + 64);

#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int p_off = (kk & 1) * 32 + c * 4;
        const bool hi = kk >= 2;
        const std::uint32_t gw0 = hi ? gs0.y : gs0.x;
        const std::uint32_t gw1 = hi ? gs1.y : gs1.x;
        const int gshift = (kk & 1) * 16;
        const std::uint32_t b00 =
            unpack_signmag_4(*reinterpret_cast<const std::uint32_t*>(wr0_s + p_off), (gw0 >> gshift) & 0xFFu, hi);
        const std::uint32_t b01 = unpack_signmag_4(*reinterpret_cast<const std::uint32_t*>(wr0_s + p_off + 16),
                                                   (gw0 >> (gshift + 8)) & 0xFFu, hi);
        const std::uint32_t b10 =
            unpack_signmag_4(*reinterpret_cast<const std::uint32_t*>(wr1_s + p_off), (gw1 >> gshift) & 0xFFu, hi);
        const std::uint32_t b11 = unpack_signmag_4(*reinterpret_cast<const std::uint32_t*>(wr1_s + p_off + 16),
                                                   (gw1 >> (gshift + 8)) & 0xFFu, hi);
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bk));
          mma_m16n8k32_s8(iacc[mt][0], a_frag, b00, b01);
          mma_m16n8k32_s8(iacc[mt][1], a_frag, b10, b11);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

    const float* cs_rank = g.channel_scale + static_cast<std::size_t>(r_idx) * g.total_n;
    const float* rs_rank = g.row_scale + static_cast<std::size_t>(r_idx) * g.m;
    float cs[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
      cs[nt][0] = col0 < g.total_n ? __ldg(cs_rank + col0) : 0.0f;
      cs[nt][1] = col0 + 1 < g.total_n ? __ldg(cs_rank + col0 + 1) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = m0 + mt * 16 + grp + half * 8;
        if (row >= g.m) continue;
        const float rs = __ldg(rs_rank + row);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.total_n) continue;
          const int acc_mt = k_row_sharded ? mt : 0;
          const float2 v = dequant_pair<k_row_sharded>(iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs,
                                                       cs[nt][0], cs[nt][1], out_acc[acc_mt][nt][2 * half],
                                                       out_acc[acc_mt][nt][2 * half + 1]);
          if (!k_row_sharded || r_idx + 1 == ranks_n) {
            store_bf16_pair(g.y + static_cast<std::size_t>(row) * g.total_n + col0, col0, g.total_n, v.x, v.y,
                            ((g.total_n & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.y) & 3u) == 0u));
          }
        }
      }
    }
    q_rank += q_rank_stride;
    w_rank += w_rank_stride;
    gs_rank += gs_rank_stride;
  }
}

template <bool k_row_sharded>
void launch_gemm_tile(const GemmParams& g, cudaStream_t stream) {
  const unsigned grid_x = static_cast<unsigned>(tela::div_up(g.total_n, k_tn));
  const int tm = g.m <= 32 ? 32 : 64;
  const unsigned grid_y = static_cast<unsigned>(tela::div_up(g.m, tm));
  TELA_CHECK(grid_y <= 65535u, "w4a8_signmag::multiply: GEMM grid.y exceeds 65535");
  const dim3 grid(grid_x, grid_y);
  if (tm == 32) {
    signmag_gemm_kernel<32, k_row_sharded><<<grid, k_nt, 0, stream>>>(g);
  } else {
    signmag_gemm_kernel<64, k_row_sharded><<<grid, k_nt, 0, stream>>>(g);
  }
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t workspace_bytes(std::size_t rows, int cols, int padded_cols, int num_ranks, bool row_sharded) noexcept {
  return signmag_workspace_bytes(rows, cols, padded_cols, num_ranks, row_sharded);
}

std::size_t workspace_bytes(int m, const Weight& w) noexcept {
  if (m <= 0 || w.rows <= 0 || w.cols <= 0) return 0;
  return signmag_workspace_bytes(static_cast<std::size_t>(m), w.cols, w.padded_cols, w.num_ranks, w.row_sharded);
}

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace, cudaStream_t stream) {
  TELA_CHECK(m >= 0, "w4a8_signmag::multiply: negative m");
  TELA_CHECK(w.rows > 0 && w.cols > 0 && w.num_ranks > 0, "w4a8_signmag::multiply: invalid weight dims");
  const int padded_cols = w.padded_cols > 0 ? w.padded_cols : tela::round_up(w.cols, 128);
  TELA_CHECK(padded_cols >= w.cols && (padded_cols % 128) == 0, "w4a8_signmag::multiply: invalid padded_cols");
  if (m == 0) return;

  TELA_CHECK(x != nullptr && y != nullptr && workspace != nullptr && w.packed != nullptr && w.group_scale != nullptr &&
               w.channel_scale != nullptr && w.inv_smooth != nullptr,
           "w4a8_signmag::multiply: null pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(w.packed) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(w.group_scale) & 7u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
           "w4a8_signmag::multiply: unaligned weight or workspace pointer");

  const int r_count = w.num_ranks;
  const int q_ranks = w.row_sharded ? r_count : 1;
  TELA_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, "w4a8_signmag::multiply: quantize grid.y exceeds 65535");

  const int x_row_stride = w.row_sharded ? (r_count * w.cols) : w.cols;
  const int total_n = w.row_sharded ? w.rows : (r_count * w.rows);
  const std::size_t code_row_bytes = static_cast<std::size_t>(padded_cols / 2);
  const std::size_t gs_row_bytes = static_cast<std::size_t>(padded_cols / 16);

  const std::size_t y_bytes = static_cast<std::size_t>(m) * total_n * sizeof(__nv_bfloat16);
  const std::size_t x_bytes = static_cast<std::size_t>(m) * x_row_stride * sizeof(__nv_bfloat16);
  const std::size_t ws_bytes =
      signmag_workspace_bytes(static_cast<std::size_t>(m), w.cols, padded_cols, r_count, w.row_sharded);
  const std::size_t packed_bytes = static_cast<std::size_t>(r_count) * w.rows * code_row_bytes;
  const std::size_t gs_bytes = static_cast<std::size_t>(r_count) * w.rows * gs_row_bytes;
  const std::size_t cs_bytes = static_cast<std::size_t>(r_count) * w.rows * sizeof(float);
  const std::size_t inv_bytes = static_cast<std::size_t>(q_ranks) * padded_cols * sizeof(float);
  TELA_CHECK(!tela::overlaps(y, y_bytes, x, x_bytes) && !tela::overlaps(y, y_bytes, workspace, ws_bytes) &&
               !tela::overlaps(y, y_bytes, w.packed, packed_bytes) && !tela::overlaps(y, y_bytes, w.group_scale, gs_bytes) &&
               !tela::overlaps(y, y_bytes, w.channel_scale, cs_bytes) && !tela::overlaps(y, y_bytes, w.inv_smooth, inv_bytes) &&
               !tela::overlaps(workspace, ws_bytes, x, x_bytes) &&
               !tela::overlaps(workspace, ws_bytes, w.inv_smooth, inv_bytes),
           "w4a8_signmag::multiply: output or workspace overlaps input or weight");

  const std::size_t q_bytes = signmag_q_bytes(static_cast<std::size_t>(m), padded_cols, q_ranks);
  auto* q_a = static_cast<std::int8_t*>(workspace);
  auto* row_scale = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);

  const bool vec4_ok = ((w.cols & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                       ((reinterpret_cast<std::uintptr_t>(w.inv_smooth) & 15u) == 0u);
  const dim3 q_grid(static_cast<unsigned>(m), static_cast<unsigned>(q_ranks));
  dispatch_bool(vec4_ok, [&](auto v4_c) {
    quantize_rows_kernel<decltype(v4_c)::value><<<q_grid, 256, 0, stream>>>(
        x, w.inv_smooth, q_a, row_scale, m, w.cols, padded_cols, x_row_stride, w.row_sharded);
  });
  CUDA_CHECK(cudaGetLastError());

  const GemmParams g{q_a, row_scale, w.packed, w.group_scale, w.channel_scale, y, m, total_n, padded_cols, r_count};
  dispatch_bool(w.row_sharded && r_count > 1,
                [&](auto rsh_c) { launch_gemm_tile<decltype(rsh_c)::value>(g, stream); });
}

}
