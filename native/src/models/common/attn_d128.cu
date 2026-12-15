#include "models/common/attn_d128.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::models::common_attn {
namespace {

using ::tela::blocks_for;
using tela::kernels::configure_smem;
using tela::kernels::cp_async16;
using tela::kernels::cp_async_commit;
using tela::kernels::cp_async_wait;
using tela::kernels::ex2_approx_ftz;
using tela::kernels::ldmatrix_x4;
using tela::kernels::ldmatrix_x4_trans;
using tela::kernels::mma_m16n8k16_bf16_x2;
using tela::kernels::pack_bf16x2;
using tela::kernels::store_bf16x4;
using tela::kernels::swizzle_chunk;

constexpr int k_d = 128;
constexpr int k_dch = k_d / 8;  // 16 chunks of 8 bf16
constexpr int k_nw = 4;
constexpr int k_nt = k_nw * 32;  // 128 threads
constexpr int k_br = k_nw * 16;  // 64 rows per block
constexpr int k_bc = 32;         // 32 KV cols per tile
constexpr float k_log2e = 1.4426950408889634074f;

struct SmemLayout {
  static constexpr int k_q_off = 0;
  static constexpr int k_q_bytes = k_br * k_d * 2;     // 16384 B == 4 * 8 * 128 * 4
  static constexpr int k_kv_off = k_q_off + k_q_bytes;
  static constexpr int k_kv_bytes = k_bc * k_d * 2;    // 8192 B
  static constexpr int k_bytes = k_kv_off + k_kv_bytes;  // 24576 B
};

static_assert(SmemLayout::k_q_bytes == k_nw * 8 * k_d * 4);
static_assert(SmemLayout::k_bytes == 24576);

__device__ __forceinline__ void stage_kv_tile(uint16_t* dst, const uint16_t* __restrict__ pref_ptr,
                                              const uint16_t* __restrict__ cur_ptr, int l_pref, int kv_end,
                                              std::size_t pref_stride, std::size_t cur_stride, int g, int j0, int tid) {
  // 32 rows * 16 chunks = 512 chunks / 128 threads = 4 iterations
#pragma unroll
  for (int u = 0; u < (k_bc * k_dch) / k_nt; ++u) {
    const int id = tid + u * k_nt;
    const int row = id >> 4;   // 0..31
    const int c = id & 15;     // 0..15
    const int j = j0 + row;
    const int bytes = (j < kv_end) ? 16 : 0;
    const int jc = (j < kv_end) ? j : (kv_end - 1);
    const uint16_t* src = nullptr;
    if (jc < l_pref) {
      src = pref_ptr + static_cast<std::size_t>(jc) * pref_stride + static_cast<std::size_t>(g) * k_d + c * 8;
    } else {
      src = cur_ptr + static_cast<std::size_t>(jc - l_pref) * cur_stride + static_cast<std::size_t>(g) * k_d + c * 8;
    }
    cp_async16(dst + swizzle_chunk<k_dch>(row, c), src, bytes);
  }
  cp_async_commit();
}

template <bool Causal>
__global__ void __launch_bounds__(k_nt, 2)
attn_d128_kernel(const uint16_t* __restrict__ q_all, const uint16_t* __restrict__ k_pref_all,
                 const uint16_t* __restrict__ v_pref_all, const uint16_t* __restrict__ k_cur_all,
                 const uint16_t* __restrict__ v_cur_all, uint16_t* __restrict__ out_all, int l_q, int l_pref,
                 int l_cur, int q_heads, int kv_heads, std::size_t q_stride, std::size_t kv_pref_stride,
                 std::size_t kv_cur_stride, std::size_t out_stride, float scale_log2e, int causal_offset) {
  using S = SmemLayout;
  extern __shared__ __align__(128) char smc[];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int batch_idx = static_cast<int>(blockIdx.z);
  const int g = static_cast<int>(blockIdx.y);
  const int gqa = q_heads / kv_heads;
  const int rows = l_q * gqa;
  const int bx = Causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                        : static_cast<int>(blockIdx.x);
  const int r0 = bx * k_br;
  if (r0 >= rows) return;

  const uint16_t* const q = q_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_q) * q_stride;
  const uint16_t* const k_pref =
      (l_pref > 0) ? (k_pref_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_pref) * kv_pref_stride)
                   : nullptr;
  const uint16_t* const v_pref =
      (l_pref > 0) ? (v_pref_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_pref) * kv_pref_stride)
                   : nullptr;
  const uint16_t* const k_cur =
      (l_cur > 0) ? (k_cur_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_cur) * kv_cur_stride)
                  : nullptr;
  const uint16_t* const v_cur =
      (l_cur > 0) ? (v_cur_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_cur) * kv_cur_stride)
                  : nullptr;
  uint16_t* const out = out_all + static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(l_q) * out_stride;

  auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
  auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);

  // Stage Q tile: 64 rows * 16 chunks = 1024 chunks / 128 threads = 8 iterations.
#pragma unroll
  for (int u = 0; u < (k_br * k_dch) / k_nt; ++u) {
    const int id = tid + u * k_nt;
    const int r = id >> 4;
    const int c = id & 15;
    const int row_idx = (r0 + r < rows) ? (r0 + r) : (rows - 1);
    const int t = row_idx / gqa;
    const int h = g * gqa + (row_idx - t * gqa);
    cp_async16(s_q + swizzle_chunk<k_dch>(r, c),
               q + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * k_d + c * 8);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  const int kv_len = l_pref + l_cur;
  const int row_hi = (r0 + k_br - 1 < rows) ? (r0 + k_br - 1) : (rows - 1);
  const int qpos_cta_min = causal_offset + r0 / gqa;
  const int qpos_cta_max = causal_offset + row_hi / gqa;
  const int kv_cta_end = Causal ? min(max(qpos_cta_max + 1, 0), kv_len) : kv_len;

  int qpos[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
    qpos[r] = causal_offset + row_idx / gqa;
  }

  float o[k_d / 8][4];
#pragma unroll
  for (int dt = 0; dt < k_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};

#pragma unroll 1
  for (int j0 = 0; j0 < kv_cta_end; j0 += k_bc) {
    stage_kv_tile(s_kv, k_pref, k_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g, j0, tid);
    cp_async_wait<0>();
    __syncthreads();

    float sc[k_bc / 8][4];
#pragma unroll
    for (int nt = 0; nt < k_bc / 8; ++nt) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
    }

#pragma unroll 2
    for (int kk = 0; kk < k_dch / 2; ++kk) {
      uint32_t qa[4];
      ldmatrix_x4(qa, s_q + swizzle_chunk<k_dch>(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
      uint32_t kb[2][4];
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_dch>(np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                        kk * 2 + ((lane >> 3) & 1)));
      }
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        mma_m16n8k16_bf16_x2(sc[2 * np], sc[2 * np + 1], qa, kb[np][0], kb[np][1], kb[np][2], kb[np][3]);
      }
    }
    __syncthreads();

    stage_kv_tile(s_kv, v_pref, v_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g, j0, tid);

    float rmax[2] = {m[0], m[1]};
    const bool need_mask = (j0 + k_bc > kv_len) || (Causal && (j0 + k_bc - 1 > qpos_cta_min));
    if (!need_mask) {
#pragma unroll
      for (int nt = 0; nt < k_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = sc[nt][e] * scale_log2e;
          sc[nt][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < k_bc / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = e >> 1;
          const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
          const bool ok = (k_tok < kv_len) && (!Causal || k_tok <= qpos[r]);
          const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
          sc[nt][e] = x;
          rmax[r] = fmaxf(rmax[r], x);
        }
      }
    }

    float mref[2];
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
      mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
      alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
      m[r] = rmax[r];
      l[r] *= alpha[r];
    }
    if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
      for (int dt = 0; dt < k_d / 8; ++dt) {
        o[dt][0] *= alpha[0];
        o[dt][1] *= alpha[0];
        o[dt][2] *= alpha[1];
        o[dt][3] *= alpha[1];
      }
    }

    uint32_t pa[k_bc / 16][4];
#pragma unroll
    for (int kk = 0; kk < k_bc / 16; ++kk) {
      const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
      const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
      const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
      const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
      const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
      const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
      const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
      const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
      l[0] += p00 + p01 + p10 + p11;
      l[1] += p02 + p03 + p12 + p13;
      pa[kk][0] = pack_bf16x2(p00, p01);
      pa[kk][1] = pack_bf16x2(p02, p03);
      pa[kk][2] = pack_bf16x2(p10, p11);
      pa[kk][3] = pack_bf16x2(p12, p13);
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < k_bc / 16; ++kk) {
#pragma unroll
      for (int dp = 0; dp < k_d / 16; ++dp) {
        uint32_t vb[4];
        ldmatrix_x4_trans(vb, s_kv + swizzle_chunk<k_dch>(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                          dp * 2 + (lane >> 4)));
        mma_m16n8k16_bf16_x2(o[2 * dp], o[2 * dp + 1], pa[kk], vb[0], vb[1], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
    l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
    inv_l[r] = (l[r] > 0.0f) ? __fdividef(1.0f, l[r]) : 0.0f;
  }

  // 所有 warp 完成对 s_q 的读取后再复用 s_q 作为输出暂存。
  __syncthreads();
  auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_d / 8; ++dt) {
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= rows) break;
      const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 4 * lane);
      const int t = row_idx / gqa;
      const int h = g * gqa + (row_idx - t * gqa);
      uint16_t* const out_ptr = out + static_cast<std::size_t>(t) * out_stride + static_cast<std::size_t>(h) * k_d;
      store_bf16x4(out_ptr + 4 * lane, f0.x * inv_l_row, f0.y * inv_l_row, f0.z * inv_l_row, f0.w * inv_l_row);
    }
    __syncwarp();
  }
}

template <bool Causal>
void launch_attn_d128(const AttnD128Args& a, std::size_t q_stride, std::size_t kv_pref_stride,
                      std::size_t kv_cur_stride, std::size_t out_stride, float scale_log2e, cudaStream_t stream) {
  configure_smem<attn_d128_kernel<Causal>, true>(SmemLayout::k_bytes);
  const int gqa = a.q_heads / a.kv_heads;
  const int rows = a.l_q * gqa;
  const dim3 grid(blocks_for(static_cast<std::size_t>(rows), k_br), static_cast<unsigned>(a.kv_heads),
                  static_cast<unsigned>(a.batch));
  attn_d128_kernel<Causal><<<grid, k_nt, SmemLayout::k_bytes, stream>>>(
      reinterpret_cast<const uint16_t*>(a.q), reinterpret_cast<const uint16_t*>(a.k_pref),
      reinterpret_cast<const uint16_t*>(a.v_pref), reinterpret_cast<const uint16_t*>(a.k_cur),
      reinterpret_cast<const uint16_t*>(a.v_cur), reinterpret_cast<uint16_t*>(a.out), a.l_q, a.l_pref, a.l_cur,
      a.q_heads, a.kv_heads, q_stride, kv_pref_stride, kv_cur_stride, out_stride, scale_log2e, a.causal_offset);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void attn_d128(const AttnD128Args& a, cudaStream_t stream) {
  TELA_CHECK(a.batch > 0 && a.l_q > 0, "attn_d128: batch and l_q must be positive");
  TELA_CHECK(a.l_pref >= 0 && a.l_cur >= 0 && (a.l_pref + a.l_cur) > 0, "attn_d128: empty KV");
  TELA_CHECK(a.q_heads > 0 && a.kv_heads > 0 && (a.q_heads % a.kv_heads) == 0, "attn_d128: invalid q_heads/kv_heads");
  TELA_CHECK(a.q != nullptr && a.out != nullptr, "attn_d128: null q or out");
  if (a.l_pref > 0) TELA_CHECK(a.k_pref != nullptr && a.v_pref != nullptr, "attn_d128: null prefix KV");
  if (a.l_cur > 0) TELA_CHECK(a.k_cur != nullptr && a.v_cur != nullptr, "attn_d128: null cur KV");

  const std::size_t q_stride = a.q_row_stride ? a.q_row_stride : static_cast<std::size_t>(a.q_heads) * k_d;
  const std::size_t kv_pref_stride =
      a.kv_pref_row_stride ? a.kv_pref_row_stride : static_cast<std::size_t>(a.kv_heads) * k_d;
  const std::size_t kv_cur_stride =
      a.kv_cur_row_stride ? a.kv_cur_row_stride : static_cast<std::size_t>(a.kv_heads) * k_d;
  const std::size_t out_stride = a.out_row_stride ? a.out_row_stride : static_cast<std::size_t>(a.q_heads) * k_d;
  const float scale = (a.scale > 0.0f) ? a.scale : (1.0f / std::sqrt(static_cast<float>(k_d)));
  const float scale_log2e = scale * k_log2e;

  if (a.causal) {
    launch_attn_d128<true>(a, q_stride, kv_pref_stride, kv_cur_stride, out_stride, scale_log2e, stream);
  } else {
    launch_attn_d128<false>(a, q_stride, kv_pref_stride, kv_cur_stride, out_stride, scale_log2e, stream);
  }
}

}  // namespace tela::models::common_attn
