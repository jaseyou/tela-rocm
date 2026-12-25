#include "models/common/attn_d128.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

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

#if defined(TELA_ROCM)

#if defined(__gfx1201__) || defined(__gfx1200__)
#define TELA_ATTN128_ROCM_GFX12 1
#else
#define TELA_ATTN128_ROCM_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TELA_ATTN128_ROCM_GFX11 1
#else
#define TELA_ATTN128_ROCM_GFX11 0
#endif

constexpr int k_rocm_br = 128;  // 8 warps * 16 Q rows
constexpr int k_rocm_bc = 64;   // 64 KV tokens per tile
constexpr int k_rocm_nt = 256;  // 8 warps * 32 lanes

using rocm_bf16_8 = short __attribute__((ext_vector_type(8)));
using rocm_bf16_16 = short __attribute__((ext_vector_type(16)));
using rocm_float8 = float __attribute__((ext_vector_type(8)));

struct RocmAttn128Gfx12Smem {
  union {
    alignas(128) short q[4][16][128];  // 16 KiB: warps 0..3 then warps 4..7
    alignas(128) uint4 kv[1024];       // 16 KiB: K[64][16] or V_t[128][8]
  };
};

struct RocmAttn128Gfx11Smem {
  alignas(128) uint4 q[128][16];  // 32 KiB: 8-way XOR swizzled Q (frees 64 VGPRs -> 0 spill on gfx11)
  alignas(128) uint4 kv[1024];    // 16 KiB: K[64][16] or V_t[128][8]
};

__device__ __forceinline__ short rocm_f32_to_bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const short*>(&b);
}

#if TELA_ATTN128_ROCM_GFX11
__device__ __forceinline__ rocm_bf16_16 rocm_join_bf16_16(uint4 lo, uint4 hi) {
  uint4 pair[2] = {lo, hi};
  return *reinterpret_cast<const rocm_bf16_16*>(pair);
}
#endif

__device__ __forceinline__ uint4 rocm_load_kv_u4(const uint16_t* __restrict__ pref_ptr,
                                                 const uint16_t* __restrict__ cur_ptr, int l_pref, int kv_end,
                                                 std::size_t pref_stride, std::size_t cur_stride, int g, int j,
                                                 int c_u4) {
  if (j >= kv_end) return make_uint4(0u, 0u, 0u, 0u);
  const uint16_t* src = (j < l_pref)
                            ? (pref_ptr + static_cast<std::size_t>(j) * pref_stride + static_cast<std::size_t>(g) * k_d + c_u4 * 8)
                            : (cur_ptr + static_cast<std::size_t>(j - l_pref) * cur_stride + static_cast<std::size_t>(g) * k_d + c_u4 * 8);
  return *reinterpret_cast<const uint4*>(src);
}

__device__ __forceinline__ void rocm_decode_row(int row_idx, int gqa, int g, int& t, int& h) {
  if (gqa == 1) {
    t = row_idx;
    h = g;
  } else if (gqa == 4) {
    t = row_idx >> 2;
    h = (g << 2) + (row_idx & 3);
  } else {
    t = row_idx / gqa;
    h = g * gqa + (row_idx - t * gqa);
  }
}

template <bool Causal>
__global__ void
#if TELA_ATTN128_ROCM_GFX12
    __launch_bounds__(k_rocm_nt, 2)
#else
    __launch_bounds__(k_rocm_nt, 1)
#endif
attn_d128_rocm_kernel(const uint16_t* __restrict__ q_all, const uint16_t* __restrict__ k_pref_all,
                      const uint16_t* __restrict__ v_pref_all, const uint16_t* __restrict__ k_cur_all,
                      const uint16_t* __restrict__ v_cur_all, uint16_t* __restrict__ out_all, int l_q, int l_pref,
                      int l_cur, int q_heads, int kv_heads, std::size_t q_stride, std::size_t kv_pref_stride,
                      std::size_t kv_cur_stride, std::size_t out_stride, float scale_log2e, int causal_offset) {
#if TELA_ATTN128_ROCM_GFX12 || TELA_ATTN128_ROCM_GFX11
  constexpr bool kGfx12 = (TELA_ATTN128_ROCM_GFX12 != 0);
#if TELA_ATTN128_ROCM_GFX12
  __shared__ RocmAttn128Gfx12Smem sm;
#else
  __shared__ RocmAttn128Gfx11Smem sm;
#endif

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;

  const int batch_idx = static_cast<int>(blockIdx.z);
  const int g = static_cast<int>(blockIdx.y);
  const int gqa = q_heads / kv_heads;
  const int rows = l_q * gqa;
  const int bx = Causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))
                        : static_cast<int>(blockIdx.x);
  const int r0 = bx * k_rocm_br;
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

  // 1. 装载 Q：gfx12 借 16 KiB LDS 零重排驻留寄存器 q_reg[8]（0 spill）；gfx11 放 32 KiB 8 路交错 LDS（释放 64 VGPR 实现 0 spill）
#if TELA_ATTN128_ROCM_GFX12
  rocm_bf16_8 q_reg[8];
  for (int half = 0; half < 2; ++half) {
    if ((warp >> 2) == half) {
      const int w = warp & 3;
      for (int i = 0; i < 16; ++i) {
        const int row_idx = r0 + warp * 16 + i;
        uint2 q4 = make_uint2(0u, 0u);
        if (row_idx < rows) {
          int t = 0, h = 0;
          rocm_decode_row(row_idx, gqa, g, t, h);
          q4 = *reinterpret_cast<const uint2*>(
              q + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * k_d + 4 * lane);
        }
        *reinterpret_cast<uint2*>(&sm.q[w][i][4 * lane]) = q4;
      }
      __syncwarp();
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        q_reg[kk] = *reinterpret_cast<const rocm_bf16_8*>(&sm.q[w][m_idx][kk * 16 + k_hi * 8]);
    }
    __syncthreads();
  }
#else
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    const int id = tid + u * k_rocm_nt;
    const int row = id >> 4;
    const int c = id & 15;
    const int row_idx = r0 + row;
    uint4 q8 = make_uint4(0u, 0u, 0u, 0u);
    if (row_idx < rows) {
      int t = 0, h = 0;
      rocm_decode_row(row_idx, gqa, g, t, h);
      q8 = *reinterpret_cast<const uint4*>(
          q + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(h) * k_d + c * 8);
    }
    sm.q[row][c ^ (row & 7)] = q8;
  }
  __syncthreads();
#endif

  const int q_row = r0 + warp * 16 + m_idx;
  const bool live_q = (q_row < rows);
  const int q_tok = live_q ? ((gqa == 1) ? q_row : ((gqa == 4) ? (q_row >> 2) : (q_row / gqa))) : (l_q - 1);
  const int qpos = causal_offset + q_tok;

  const int kv_len = l_pref + l_cur;
  const int row_hi = (r0 + k_rocm_br - 1 < rows) ? (r0 + k_rocm_br - 1) : (rows - 1);
  const int qpos_cta_min = causal_offset + r0 / gqa;
  const int qpos_cta_max = causal_offset + row_hi / gqa;
  const int kv_cta_end = Causal ? min(max(qpos_cta_max + 1, 0), kv_len) : kv_len;
  const int n_tiles = (kv_cta_end + k_rocm_bc - 1) / k_rocm_bc;

  rocm_float8 o_acc[8];
#pragma unroll
  for (int dp = 0; dp < 8; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e38f;
  float l_sum = 0.f;
  const int swz_m = m_idx & 7;

  // 软件流水预取 K[0]
  uint4 k_reg[4];
  if (n_tiles > 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * k_rocm_nt;
      k_reg[i] = rocm_load_kv_u4(k_pref, k_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g, idx >> 4, idx & 15);
    }
  }

#pragma unroll 1
  for (int t_idx = 0; t_idx < n_tiles; ++t_idx) {
    const int j0 = t_idx * k_rocm_bc;
    const bool is_last = (t_idx + 1 == n_tiles);

    // 将 K[t] 以 8 路 XOR 交错写入 16 KiB LDS（零 bank 冲突）
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * k_rocm_nt;
      const int kr = idx >> 4;
      const int c = (idx & 15) ^ (kr & 7);
      sm.kv[kr * 16 + c] = k_reg[i];
    }

    // 立即发射 V[t] 合并全局预取（每线程 2 对相邻行 -> 4 个 uint4），与 QK^T 硬件 WMMA 重叠隐藏显存延迟
    uint4 v_lo[2], v_hi[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int pair_id = tid + p * k_rocm_nt;
      const int rr = pair_id >> 4;
      const int c_u4 = pair_id & 15;
      v_lo[p] = rocm_load_kv_u4(v_pref, v_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g, j0 + 2 * rr, c_u4);
      v_hi[p] = rocm_load_kv_u4(v_pref, v_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g, j0 + 2 * rr + 1, c_u4);
    }
    __syncthreads();

    // 2. Q·K^T：全原生零重排 v_wmma_f32_16x16x16_bf16 + 双缓冲 LDS 预取
    rocm_float8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if TELA_ATTN128_ROCM_GFX12
    uint4 kb_cur[4], kb_nxt[4];
    {
      const int c0 = (0 * 2 + k_hi) ^ swz_m;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) kb_cur[nt] = sm.kv[(nt * 16 + m_idx) * 16 + c0];
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      if (kk + 1 < 8) {
        const int c_nxt = ((kk + 1) * 2 + k_hi) ^ swz_m;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) kb_nxt[nt] = sm.kv[(nt * 16 + m_idx) * 16 + c_nxt];
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const rocm_bf16_8 kb = *reinterpret_cast<const rocm_bf16_8*>(&kb_cur[nt]);
        acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kb, q_reg[kk], acc[nt]);
      }
      __builtin_amdgcn_sched_barrier(0);
      if (kk + 1 < 8) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) kb_cur[nt] = kb_nxt[nt];
      }
    }
#else
    const int q_sm_row = warp * 16 + m_idx;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int c0 = (kk * 2) ^ swz_m;
      const int c1 = (kk * 2 + 1) ^ swz_m;
      const rocm_bf16_16 qa = rocm_join_bf16_16(sm.q[q_sm_row][c0], sm.q[q_sm_row][c1]);
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int k_row_off = ((grp * 2 + j) * 16 + m_idx) * 16;
          lo[j] = sm.kv[k_row_off + c0];
          hi[j] = sm.kv[k_row_off + c1];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[grp * 2 + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              rocm_join_bf16_16(lo[j], hi[j]), qa, acc[grp * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif

    // 3. 在线 Softmax（支持 Causal 与尾块掩码，全行掩码安全）
    float tile_max = -1e38f;
    const bool need_mask = (j0 + k_rocm_bc > kv_len) || (Causal && (j0 + k_rocm_bc - 1 > qpos_cta_min));
    if (!need_mask) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = acc[nt][i] * scale_log2e;
          acc[nt][i] = s;
          tile_max = fmaxf(tile_max, s);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int k_col = kGfx12 ? (nt * 16 + k_hi * 8 + i) : (nt * 16 + 2 * i + k_hi);
          const int k_tok = j0 + k_col;
          const bool ok = (k_tok < kv_len) && (!Causal || k_tok <= qpos);
          const float s = ok ? (acc[nt][i] * scale_log2e) : -1e38f;
          acc[nt][i] = s;
          tile_max = fmaxf(tile_max, s);
        }
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));

    if (tile_max > -1e30f && tile_max > m_max) {
      const float alpha = (m_max > -1e30f) ? exp2f(m_max - tile_max) : 0.f;
      m_max = tile_max;
      l_sum *= alpha;
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }

#if TELA_ATTN128_ROCM_GFX12
    rocm_bf16_8 p_bf16[4];
    float tile_sum = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        p_bf16[nt][i] = rocm_f32_to_bf16_bits(w);
        tile_sum += w;
      }
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += tile_sum;
#else
    rocm_bf16_16 p_bf16[4];
    float tile_sum = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      short w_loc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        w_loc[i] = rocm_f32_to_bf16_bits(w);
        tile_sum += w;
      }
      std::uint32_t loc_u32[4], peer_u32[4];
      *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(w_loc);
#pragma unroll
      for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
      short w_peer[8];
      *reinterpret_cast<uint4*>(w_peer) = *reinterpret_cast<const uint4*>(peer_u32);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        p_bf16[nt][2 * i] = k_hi ? w_peer[i] : w_loc[i];
        p_bf16[nt][2 * i + 1] = k_hi ? w_loc[i] : w_peer[i];
      }
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += tile_sum;
#endif
    __syncthreads();

    // 4. 在线将 V[t] 打包 32-bit 原地转置写入 16 KiB LDS（V_t[128][8] uint4，swz = col_u4 ^ (d&7) ^ ((d>>3)&7)）
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int pair_id = tid + p * k_rocm_nt;
      const int rr = pair_id >> 4;
      const int c_u4 = pair_id & 15;
      const int col_u4 = rr >> 2;
      const int w_in_u4 = rr & 3;
      const std::uint16_t* s0 = reinterpret_cast<const std::uint16_t*>(&v_lo[p]);
      const std::uint16_t* s1 = reinterpret_cast<const std::uint16_t*>(&v_hi[p]);
      const int d_base = c_u4 * 8;
      const int d_hi = c_u4 & 7;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = d_base + k;
        const int swz_c = col_u4 ^ k ^ d_hi;
        const std::uint32_t packed = static_cast<std::uint32_t>(s0[k]) | (static_cast<std::uint32_t>(s1[k]) << 16);
        reinterpret_cast<std::uint32_t*>(&sm.kv[d * 8 + swz_c])[w_in_u4] = packed;
      }
    }

    // 立即预取 K[t+1] 与 PV 硬件 WMMA 重叠
    if (!is_last) {
      const int j_nxt = j0 + k_rocm_bc;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * k_rocm_nt;
        k_reg[i] = rocm_load_kv_u4(k_pref, k_cur, l_pref, kv_cta_end, kv_pref_stride, kv_cur_stride, g,
                                   j_nxt + (idx >> 4), idx & 15);
      }
    }
    __syncthreads();

    // 5. P·V：全原生零重排 v_wmma_f32_16x16x16_bf16 + 0-bank-conflict ds_read_b128
#if TELA_ATTN128_ROCM_GFX12
    const int m_hi = m_idx >> 3;
    uint4 vb_cur[4], vb_nxt[4];
    {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int d = j * 16 + m_idx;
        const int swz_c = (0 * 2 + k_hi) ^ swz_m ^ ((j * 2 + m_hi) & 7);
        vb_cur[j] = sm.kv[d * 8 + swz_c];
      }
    }
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int nt = step >> 1;
      const int dp0 = (step & 1) * 4;
      if (step + 1 < 8) {
        const int n_nt = (step + 1) >> 1;
        const int n_dp0 = ((step + 1) & 1) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int dp = n_dp0 + j;
          const int d = dp * 16 + m_idx;
          const int swz_c = (n_nt * 2 + k_hi) ^ swz_m ^ ((dp * 2 + m_hi) & 7);
          vb_nxt[j] = sm.kv[d * 8 + swz_c];
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const rocm_bf16_8 vb = *reinterpret_cast<const rocm_bf16_8*>(&vb_cur[j]);
        o_acc[dp0 + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vb, p_bf16[nt], o_acc[dp0 + j]);
      }
      __builtin_amdgcn_sched_barrier(0);
      if (step + 1 < 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) vb_cur[j] = vb_nxt[j];
      }
    }
#else
    const int m_hi = m_idx >> 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int dp = grp * 2 + j;
          const int d = dp * 16 + m_idx;
          const int mask_d = swz_m ^ ((dp * 2 + m_hi) & 7);
          lo[j] = sm.kv[d * 8 + ((nt * 2) ^ mask_d)];
          hi[j] = sm.kv[d * 8 + ((nt * 2 + 1) ^ mask_d)];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          o_acc[grp * 2 + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              rocm_join_bf16_16(lo[j], hi[j]), p_bf16[nt], o_acc[grp * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
    __syncthreads();
  }

  // 6. 直接由寄存器合并写回输出（省去 LDS 写回中转）
  if (live_q) {
    int t = 0, h = 0;
    rocm_decode_row(q_row, gqa, g, t, h);
    const float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
    __nv_bfloat16* dst =
        reinterpret_cast<__nv_bfloat16*>(out + static_cast<std::size_t>(t) * out_stride + static_cast<std::size_t>(h) * k_d);
#if TELA_ATTN128_ROCM_GFX12
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      __nv_bfloat162 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out4[i] = __floats2bfloat162_rn(o_acc[dp][2 * i] * inv_l, o_acc[dp][2 * i + 1] * inv_l);
      }
      *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out4);
    }
#else
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      __nv_bfloat16 loc_bf[8], peer_bf[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) loc_bf[i] = __float2bfloat16_rn(o_acc[dp][i] * inv_l);
      std::uint32_t loc_u32[4], peer_u32[4];
      *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(loc_bf);
#pragma unroll
      for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
      *reinterpret_cast<uint4*>(peer_bf) = *reinterpret_cast<const uint4*>(peer_u32);
      __nv_bfloat16 out8[8];
      const int base = k_hi * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out8[2 * i] = k_hi ? peer_bf[base + i] : loc_bf[base + i];
        out8[2 * i + 1] = k_hi ? loc_bf[base + i] : peer_bf[base + i];
      }
      *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out8);
    }
#endif
  }
#else
  (void)q_all; (void)k_pref_all; (void)v_pref_all; (void)k_cur_all; (void)v_cur_all; (void)out_all;
  (void)l_q; (void)l_pref; (void)l_cur; (void)q_heads; (void)kv_heads; (void)q_stride;
  (void)kv_pref_stride; (void)kv_cur_stride; (void)out_stride; (void)scale_log2e; (void)causal_offset;
#endif
}

bool rocm_use_native_d128() noexcept {
  static const bool legacy_off = []() {
    const char* legacy = std::getenv("TELA_ROCM_ATTN128_LEGACY");
    return legacy && legacy[0] != '\0' && legacy[0] != '0';
  }();
  if (legacy_off) return false;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> cached[64]{};
  int st = cached[dev].load(std::memory_order_relaxed);
  if (st == 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        (prop.major == 12 || prop.major == 11 ||
         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx11", 5) == 0)) {
      st = 1;
    } else {
      st = -1;
    }
    cached[dev].store(st, std::memory_order_relaxed);
  }
  return st == 1;
}

#endif  // defined(TELA_ROCM)

template <bool Causal>
void launch_attn_d128(const AttnD128Args& a, std::size_t q_stride, std::size_t kv_pref_stride,
                      std::size_t kv_cur_stride, std::size_t out_stride, float scale_log2e, cudaStream_t stream) {
  const int gqa = a.q_heads / a.kv_heads;
  const int rows = a.l_q * gqa;
#if defined(TELA_ROCM)
  auto aligned16 = [](const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
  };
  if (rocm_use_native_d128() && (q_stride % 8 == 0) && (kv_pref_stride % 8 == 0) && (kv_cur_stride % 8 == 0) &&
      (out_stride % 8 == 0) && aligned16(a.q) && aligned16(a.out) && aligned16(a.k_pref) && aligned16(a.v_pref) &&
      aligned16(a.k_cur) && aligned16(a.v_cur)) {
    const dim3 grid(blocks_for(static_cast<std::size_t>(rows), k_rocm_br), static_cast<unsigned>(a.kv_heads),
                    static_cast<unsigned>(a.batch));
    attn_d128_rocm_kernel<Causal><<<grid, k_rocm_nt, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(a.q), reinterpret_cast<const uint16_t*>(a.k_pref),
        reinterpret_cast<const uint16_t*>(a.v_pref), reinterpret_cast<const uint16_t*>(a.k_cur),
        reinterpret_cast<const uint16_t*>(a.v_cur), reinterpret_cast<uint16_t*>(a.out), a.l_q, a.l_pref, a.l_cur,
        a.q_heads, a.kv_heads, q_stride, kv_pref_stride, kv_cur_stride, out_stride, scale_log2e, a.causal_offset);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  configure_smem<attn_d128_kernel<Causal>, true>(SmemLayout::k_bytes);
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
