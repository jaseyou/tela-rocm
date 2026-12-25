#include "models/ideogram4/kernels/attn_d256.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace tela::models::ideogram4::kernels {
namespace {

using namespace tela::attn::ptx;

constexpr int k_d = 256;
constexpr int k_half_d = 128;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;
constexpr int k_br = k_warps * 16;
constexpr int k_bc = 32;
constexpr int k_d_chunks = k_d / 8;
constexpr int k_row_bytes = k_d * 2;
constexpr int k_kv_bytes = k_bc * k_row_bytes;
constexpr int k_f16_smem_bytes = 3 * k_kv_bytes;
constexpr float k_scale_log2 = k_attn_d256_scale_log2;
constexpr float k_mask_neg_f16 = -65000.0f;

static_assert(k_kv_bytes == 16384);
static_assert(k_f16_smem_bytes == 49152);

constexpr int k_fp8_bc = 64;
[[maybe_unused]] constexpr int k_fp8_k_row_bytes = k_d;
constexpr int k_fp8_kv_bytes = k_fp8_bc * k_d;
constexpr int k_fp8_ks_bytes = k_fp8_bc * int(sizeof(float));
constexpr int k_fp8_smem_bytes = 3 * k_fp8_kv_bytes + 2 * k_fp8_ks_bytes;
[[maybe_unused]] constexpr float k_qk_i8_max = 127.0f;
[[maybe_unused]] constexpr float k_fp8_v_max = 4.0f;
[[maybe_unused]] constexpr float k_fp8_p_shift = 6.0f;
[[maybe_unused]] constexpr float k_fp8_l_overflow = 1024.0f;
[[maybe_unused]] constexpr int k_vt8_stride = k_fp8_bc / 4 + 1;
constexpr int k_stats_max_groups = 64;

static_assert(k_fp8_kv_bytes == 16384);
static_assert(k_fp8_ks_bytes == 256);
static_assert(k_fp8_smem_bytes == 49664);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ std::uint32_t pack_s8x4_rn(float a, float b, float c, float d) {
  const std::uint32_t lo = __byte_perm(__float2int_rn(a), __float2int_rn(b), 0x0040);
  const std::uint32_t hi = __byte_perm(__float2int_rn(c), __float2int_rn(d), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void wht256_inplace(float (&x)[8], int lane) {
  constexpr std::uint32_t k_s0 = 0x9e3779b9u, k_s1 = 0x85ebca6bu;
  const std::uint32_t mask = (lane < 16) ? k_s0 : k_s1;
  const int bit = (lane & 15) * 2;
  if ((mask >> bit) & 1u) { x[0] = -x[0]; x[2] = -x[2]; x[5] = -x[5]; x[7] = -x[7]; }
  if ((mask >> (bit + 1)) & 1u) { x[1] = -x[1]; x[3] = -x[3]; x[4] = -x[4]; x[6] = -x[6]; }

  {
    float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    float b0 = x[4] + x[5], b1 = x[4] - x[5], b2 = x[6] + x[7], b3 = x[6] - x[7];
    float c0 = a0 + a2, c1 = a1 + a3, c2 = a0 - a2, c3 = a1 - a3;
    float d0 = b0 + b2, d1 = b1 + b3, d2 = b0 - b2, d3 = b1 - b3;
    x[0] = c0 + d0; x[1] = c1 + d1; x[2] = c2 + d2; x[3] = c3 + d3;
    x[4] = c0 - d0; x[5] = c1 - d1; x[6] = c2 - d2; x[7] = c3 - d3;
  }
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], off);
      x[i] = (lane & off) ? (y - x[i]) : (x[i] + y);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= 0.0625f;
}

__device__ __forceinline__ int fp8_slot_of(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}
#endif

struct Fp8Workspace {
  std::uint8_t* q_fp8 = nullptr;
  std::uint8_t* k_fp8 = nullptr;
  std::uint8_t* v_fp8_t = nullptr;
  float* q_scale = nullptr;
  float* k_scale = nullptr;
  float* v_scale = nullptr;
  float* k_mean = nullptr;
  float* v_mean = nullptr;
  float* k_part = nullptr;
  float* v_part = nullptr;
  float* v_min_part = nullptr;
  float* v_max_part = nullptr;
  int n_tiles = 0;
  int stats_groups = 0;
  std::size_t total_bytes = 0;
};

Fp8Workspace plan_fp8_workspace(void* base, std::size_t cap, int tokens, int heads) noexcept {
  const int n_tiles = (tokens + k_fp8_bc - 1) / k_fp8_bc;
  const int stats_groups = (n_tiles < k_stats_max_groups) ? n_tiles : k_stats_max_groups;
  const std::size_t h_tok = std::size_t(heads) * std::size_t(tokens);
  const std::size_t h_pad = std::size_t(heads) * std::size_t(n_tiles) * std::size_t(k_fp8_bc);
  const std::size_t h_grp = std::size_t(heads) * std::size_t(stats_groups) * k_d;
  Bump b = base ? Bump::over(base, cap) : Bump{};
  Fp8Workspace ws{};
  ws.n_tiles = n_tiles;
  ws.stats_groups = stats_groups;
  ws.q_fp8 = b.alloc<std::uint8_t>(h_tok * k_d);
  ws.k_fp8 = b.alloc<std::uint8_t>(h_pad * k_d);
  ws.v_fp8_t = b.alloc<std::uint8_t>(h_pad * k_d);
  ws.q_scale = b.alloc<float>(h_tok);
  ws.k_scale = b.alloc<float>(h_pad);
  ws.v_scale = b.alloc<float>(std::size_t(heads) * k_d);
  ws.k_mean = b.alloc<float>(std::size_t(heads) * k_d);
  ws.v_mean = b.alloc<float>(std::size_t(heads) * k_d);
  ws.k_part = b.alloc<float>(h_grp);
  ws.v_part = b.alloc<float>(h_grp);
  ws.v_min_part = b.alloc<float>(h_grp);
  ws.v_max_part = b.alloc<float>(h_grp);
  ws.total_bytes = b.bytes();
  return ws;
}

__device__ __forceinline__ void store_f16x4(std::uint16_t* dst, float a, float b, float c, float d) {
  *reinterpret_cast<uint2*>(dst) = make_uint2(pack_f16(a, b), pack_f16(c, d));
}

__global__ void __launch_bounds__(128, 4)
    qk_norm_rope_d256_to_f16_kernel(const __nv_bfloat16* qkv_in, __half* qkv_out,
                                    const __nv_bfloat16* __restrict__ norm_q_w,
                                    const __nv_bfloat16* __restrict__ norm_k_w, const float* __restrict__ cos_tbl,
                                    const float* __restrict__ sin_tbl, int tokens, int heads, float eps) {
  const int warp_global = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int total_warps = tokens * heads * 3;
  if (warp_global >= total_warps) return;

  const int lane = int(threadIdx.x) & 31;
  const int th = warp_global / 3;
  const int qkv_id = warp_global - th * 3;
  const int tok = th / heads;
  const int head = th - tok * heads;

  const std::size_t row_off = (std::size_t(tok) * 3 * heads + std::size_t(qkv_id) * heads + head) * k_d;
  const __nv_bfloat16* const src = qkv_in + row_off;
  __half* const dst = qkv_out + row_off;

  const int j = lane * 4;
  const uint2 raw0 = *reinterpret_cast<const uint2*>(src + j);
  const uint2 raw1 = *reinterpret_cast<const uint2*>(src + k_half_d + j);
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
  const float2 a0 = __bfloat1622float2(p0[0]);
  const float2 a1 = __bfloat1622float2(p0[1]);
  const float2 b0 = __bfloat1622float2(p1[0]);
  const float2 b1 = __bfloat1622float2(p1[1]);

  if (qkv_id == 2) {
    store_f16x4(reinterpret_cast<std::uint16_t*>(dst + j), a0.x, a0.y, a1.x, a1.y);
    store_f16x4(reinterpret_cast<std::uint16_t*>(dst + k_half_d + j), b0.x, b0.y, b1.x, b1.y);
    return;
  }

  float ss = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, fmaf(a1.y, a1.y,
             fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)))))));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss * (1.0f / float(k_d)) + eps) * (qkv_id == 0 ? k_scale_log2 : 1.0f);

  const __nv_bfloat16* const nw = qkv_id == 0 ? norm_q_w : norm_k_w;
  const uint2 wn0 = *reinterpret_cast<const uint2*>(nw + j);
  const uint2 wn1 = *reinterpret_cast<const uint2*>(nw + k_half_d + j);
  const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wn0);
  const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wn1);
  const float2 w0 = __bfloat1622float2(wp0[0]);
  const float2 w1 = __bfloat1622float2(wp0[1]);
  const float2 w2 = __bfloat1622float2(wp1[0]);
  const float2 w3 = __bfloat1622float2(wp1[1]);

  const float x0 = a0.x * inv * w0.x, x1 = a0.y * inv * w0.y;
  const float x2 = a1.x * inv * w1.x, x3 = a1.y * inv * w1.y;
  const float y0 = b0.x * inv * w2.x, y1 = b0.y * inv * w2.y;
  const float y2 = b1.x * inv * w3.x, y3 = b1.y * inv * w3.y;

  const std::size_t rope_off = std::size_t(tok) * k_half_d + j;
  const float4 cs = *reinterpret_cast<const float4*>(cos_tbl + rope_off);
  const float4 sn = *reinterpret_cast<const float4*>(sin_tbl + rope_off);

  store_f16x4(reinterpret_cast<std::uint16_t*>(dst + j), fmaf(x0, cs.x, -y0 * sn.x), fmaf(x1, cs.y, -y1 * sn.y),
              fmaf(x2, cs.z, -y2 * sn.z), fmaf(x3, cs.w, -y3 * sn.w));
  store_f16x4(reinterpret_cast<std::uint16_t*>(dst + k_half_d + j), fmaf(y0, cs.x, x0 * sn.x),
              fmaf(y1, cs.y, x1 * sn.y), fmaf(y2, cs.z, x2 * sn.z), fmaf(y3, cs.w, x3 * sn.w));
}

// Q stays in registers qa[16][4] (64 regs) and O in o16[32][2] (64 regs) so SMEM only holds the 3-slot 48KB K/V ring
// (2 CTAs/SM = 8 warps/SM with independent barriers on sm_86/sm_89, 0 spills across sm_86/89/120).
__global__ void __launch_bounds__(k_threads, 2)
    attn_d256_f16_kernel(const __half* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int tokens, int heads) {
  extern __shared__ __align__(128) std::byte smem[];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = int(blockIdx.x) * k_br;
  const int h = int(blockIdx.y);
  const int stride_th = 3 * heads;

  const std::uint32_t s_base = to_smem(smem);
  auto kv_slot = [&](int idx) -> std::uint32_t { return s_base + std::uint32_t(idx) * k_kv_bytes; };

#pragma unroll
  for (int u = 0; u < (k_br * k_d_chunks) / k_threads; ++u) {
    const int id = tid + u * k_threads;
    const int row = id >> 5;
    const int c = id & 31;
    const int q_tok = (r0 + row) < tokens ? (r0 + row) : (tokens - 1);
    const __half* src = qkv + (std::size_t(q_tok) * stride_th + h) * k_d + c * 8;
    cp_async16_z(s_base + swizzle_xor8(row, c, k_row_bytes), src, 16);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int q_lane_row = warp * 16 + (lane & 15);
  const int q_lane_c = lane >> 4;
  std::uint32_t qa[16][4];
#pragma unroll
  for (int kk = 0; kk < 16; ++kk) {
    ldsm4(qa[kk], s_base + swizzle_xor8(q_lane_row, kk * 2 + q_lane_c, k_row_bytes));
  }
  __syncthreads();

  auto stage_kv_f16 = [&](int slot_idx, int head_off, int j0) {
    const std::uint32_t dst_base = kv_slot(slot_idx);
#pragma unroll
    for (int u = 0; u < (k_bc * k_d_chunks) / k_threads; ++u) {
      const int id = tid + u * k_threads;
      const int row = id >> 5;
      const int c = id & 31;
      const int j = j0 + row;
      const int bytes = (j < tokens) ? 16 : 0;
      const int jc = (j < tokens) ? j : (tokens - 1);
      const __half* src = qkv + (std::size_t(jc) * stride_th + head_off) * k_d + c * 8;
      cp_async16_z(dst_base + swizzle_xor8(row, c, k_row_bytes), src, bytes);
    }
    cp_commit();
  };

  const int n_tiles = (tokens + k_bc - 1) / k_bc;
  stage_kv_f16(0, heads + h, 0);
  stage_kv_f16(1, 2 * heads + h, 0);

  std::uint32_t o16[k_d / 8][2];
#pragma unroll
  for (int dt = 0; dt < k_d / 8; ++dt) o16[dt][0] = o16[dt][1] = 0u;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.0f, 0.0f};

  const int k_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int k_lane_c = (lane >> 3) & 1;
  const int v_lane_row = (((lane >> 3) & 1) << 3) + (lane & 7);
  const int v_lane_c = lane >> 4;

  int k_idx = 0, v_idx = 1, next_idx = 2;
#pragma unroll 1
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int j0 = tile * k_bc;
    const bool has_next = (tile + 1 < n_tiles);
    cp_wait<1>();
    __syncthreads();

    const std::uint32_t k_base = kv_slot(k_idx);
    std::uint32_t s16[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s16[nt][0] = s16[nt][1] = 0u;

    std::uint32_t kb[2][4];
    ldsm4(kb[0], k_base + swizzle_xor8(k_lane_row, k_lane_c, k_row_bytes));
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      ldsm4(kb[1], k_base + swizzle_xor8(16 + k_lane_row, kk * 2 + k_lane_c, k_row_bytes));
#if defined(TELA_ROCM)
      mma_f16_f16_x2(s16[0], s16[1], qa[kk], kb[0][0], kb[0][1], kb[0][2], kb[0][3]);
#else
      mma_f16_f16(s16[0], qa[kk], kb[0][0], kb[0][1]);
      mma_f16_f16(s16[1], qa[kk], kb[0][2], kb[0][3]);
#endif
      if (kk + 1 < 16) {
        ldsm4(kb[0], k_base + swizzle_xor8(k_lane_row, (kk + 1) * 2 + k_lane_c, k_row_bytes));
      }
#if defined(TELA_ROCM)
      mma_f16_f16_x2(s16[2], s16[3], qa[kk], kb[1][0], kb[1][1], kb[1][2], kb[1][3]);
#else
      mma_f16_f16(s16[2], qa[kk], kb[1][0], kb[1][1]);
      mma_f16_f16(s16[3], qa[kk], kb[1][2], kb[1][3]);
#endif
    }

    if (has_next) stage_kv_f16(next_idx, heads + h, j0 + k_bc);

    if (j0 + k_bc > tokens) {
      const __half hneg = __float2half_rn(k_mask_neg_f16);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int k0 = j0 + nt * 8 + t4 * 2;
        if (k0 >= tokens) {
          const __half2 h2 = __halves2half2(hneg, hneg);
          s16[nt][0] = s16[nt][1] = *reinterpret_cast<const std::uint32_t*>(&h2);
        } else if (k0 + 1 >= tokens) {
          __half2 r0h = *reinterpret_cast<const __half2*>(&s16[nt][0]);
          __half2 r1h = *reinterpret_cast<const __half2*>(&s16[nt][1]);
          r0h = __halves2half2(__low2half(r0h), hneg);
          r1h = __halves2half2(__low2half(r1h), hneg);
          s16[nt][0] = *reinterpret_cast<const std::uint32_t*>(&r0h);
          s16[nt][1] = *reinterpret_cast<const std::uint32_t*>(&r1h);
        }
      }
    }

    const __half2 hm0 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&s16[0][0]),
                                        *reinterpret_cast<const __half2*>(&s16[1][0])),
                                __hmax2(*reinterpret_cast<const __half2*>(&s16[2][0]),
                                        *reinterpret_cast<const __half2*>(&s16[3][0])));
    const __half2 hm1 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&s16[0][1]),
                                        *reinterpret_cast<const __half2*>(&s16[1][1])),
                                __hmax2(*reinterpret_cast<const __half2*>(&s16[2][1]),
                                        *reinterpret_cast<const __half2*>(&s16[3][1])));
    const float2 fm0 = __half22float2(hm0);
    const float2 fm1 = __half22float2(hm1);
    float top[2] = {fmaxf(fm0.x, fm0.y), fmaxf(fm1.x, fm1.y)};
    bool up[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
      up[r] = top[r] > m[r];
    }
    unsigned over = (l[0] > 64.0f ? 1u : 0u) | (l[1] > 64.0f ? 2u : 0u);
    over |= __shfl_xor_sync(0xffffffffu, over, 1);
    over |= __shfl_xor_sync(0xffffffffu, over, 2);
    const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
    if (__any_sync(0xffffffffu, up[0] || up[1] || over0 || over1)) {
      const float target0 = fmaxf(top[0], over0 ? m[0] + 2.0f : m[0]);
      const float target1 = fmaxf(top[1], over1 ? m[1] + 2.0f : m[1]);
      const float a0 = (target0 > m[0]) ? ex2(m[0] - target0) : 1.0f;
      const float a1 = (target1 > m[1]) ? ex2(m[1] - target1) : 1.0f;
      m[0] = target0;
      m[1] = target1;
      l[0] *= a0;
      l[1] *= a1;
      const __half2 h0 = __float2half2_rn(a0), h1 = __float2half2_rn(a1);
#pragma unroll
      for (int dt = 0; dt < k_d / 8; ++dt) {
        *reinterpret_cast<__half2*>(&o16[dt][0]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][0]), h0);
        *reinterpret_cast<__half2*>(&o16[dt][1]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][1]), h1);
      }
    }

    const float ref0 = -m[0], ref1 = -m[1];
    std::uint32_t pa[2][4];
    {
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&s16[0][0]));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&s16[0][1]));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&s16[1][0]));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&s16[1][1]));
      const float p00 = ex2(f00.x + ref0), p01 = ex2(f00.y + ref0);
      const float p02 = ex2(f01.x + ref1), p03 = ex2(f01.y + ref1);
      const float p10 = ex2(f10.x + ref0), p11 = ex2(f10.y + ref0);
      const float p12 = ex2(f11.x + ref1), p13 = ex2(f11.y + ref1);
      l[0] += (p00 + p01) + (p10 + p11);
      l[1] += (p02 + p03) + (p12 + p13);
      pa[0][0] = pack_f16(p00, p01);
      pa[0][1] = pack_f16(p02, p03);
      pa[0][2] = pack_f16(p10, p11);
      pa[0][3] = pack_f16(p12, p13);
    }

    if (has_next) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();
    if (has_next) stage_kv_f16(k_idx, 2 * heads + h, j0 + k_bc);

    const std::uint32_t v_base = kv_slot(v_idx);
    std::uint32_t vb[2][4];
    ldsm4_t(vb[0], v_base + swizzle_xor8(v_lane_row, v_lane_c, k_row_bytes));
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      const int nxt = cur ^ 1;
      if (dp + 1 < 16) {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(v_lane_row, (dp + 1) * 2 + v_lane_c, k_row_bytes));
      } else {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(16 + v_lane_row, v_lane_c, k_row_bytes));
      }
#if defined(TELA_ROCM)
      mma_f16_f16_x2(o16[2 * dp], o16[2 * dp + 1], pa[0], vb[cur][0], vb[cur][1], vb[cur][2], vb[cur][3]);
#else
      mma_f16_f16(o16[2 * dp], pa[0], vb[cur][0], vb[cur][1]);
      mma_f16_f16(o16[2 * dp + 1], pa[0], vb[cur][2], vb[cur][3]);
#endif
      if (dp == 2) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[2][0]));
        const float p0 = ex2(f.x + ref0), p1 = ex2(f.y + ref0);
        l[0] += p0 + p1;
        pa[1][0] = pack_f16(p0, p1);
      } else if (dp == 5) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[2][1]));
        const float p0 = ex2(f.x + ref1), p1 = ex2(f.y + ref1);
        l[1] += p0 + p1;
        pa[1][1] = pack_f16(p0, p1);
      } else if (dp == 8) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[3][0]));
        const float p0 = ex2(f.x + ref0), p1 = ex2(f.y + ref0);
        l[0] += p0 + p1;
        pa[1][2] = pack_f16(p0, p1);
      } else if (dp == 11) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[3][1]));
        const float p0 = ex2(f.x + ref1), p1 = ex2(f.y + ref1);
        l[1] += p0 + p1;
        pa[1][3] = pack_f16(p0, p1);
      }
    }
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      const int nxt = cur ^ 1;
      if (dp + 1 < 16) {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(16 + v_lane_row, (dp + 1) * 2 + v_lane_c, k_row_bytes));
      }
#if defined(TELA_ROCM)
      mma_f16_f16_x2(o16[2 * dp], o16[2 * dp + 1], pa[1], vb[cur][0], vb[cur][1], vb[cur][2], vb[cur][3]);
#else
      mma_f16_f16(o16[2 * dp], pa[1], vb[cur][0], vb[cur][1]);
      mma_f16_f16(o16[2 * dp + 1], pa[1], vb[cur][2], vb[cur][3]);
#endif
    }
    __syncthreads();

    const int old_k = k_idx;
    k_idx = next_idx;
    next_idx = v_idx;
    v_idx = old_k;
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    inv_l[r] = 1.0f / fmaxf(l[r], 1e-30f);
  }

  auto* const s_out_w = reinterpret_cast<float*>(smem) + warp * 8 * k_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_d / 8; ++dt) {
      const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&o16[dt][r]));
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 0] = p.x;
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 1] = p.y;
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= tokens) break;
      const float inv = __shfl_sync(0xffffffffu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 4 * lane);
      const float4 f1 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 128 + 4 * lane);
      auto* const dst = reinterpret_cast<std::uint16_t*>(out + (std::size_t(row_idx) * heads + h) * k_d);
      tela::kernels::store_bf16x4(dst + 4 * lane, f0.x * inv, f0.y * inv, f0.z * inv, f0.w * inv);
      tela::kernels::store_bf16x4(dst + 128 + 4 * lane, f1.x * inv, f1.y * inv, f1.z * inv, f1.w * inv);
    }
    __syncwarp();
  }
}

__global__ void __launch_bounds__(128, 4)
    kv_stats_part_d256_kernel(const __half* __restrict__ qkv, float* __restrict__ k_part, float* __restrict__ v_part,
                              float* __restrict__ v_min_part, float* __restrict__ v_max_part, int tokens, int heads,
                              int n_tiles, int stats_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __shared__ float s_buf[4][k_d];
  const int grp = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = lane * 4;
  const int j1 = k_half_d + j0;
  const int stride_th = 3 * heads;

  const int tiles_per_grp = (n_tiles + stats_groups - 1) / stats_groups;
  const int t_begin = grp * tiles_per_grp;
  const int t_end = min(n_tiles, t_begin + tiles_per_grp);

  float ks0[4] = {0.f, 0.f, 0.f, 0.f}, ks1[4] = {0.f, 0.f, 0.f, 0.f};
  float vs0[4] = {0.f, 0.f, 0.f, 0.f}, vs1[4] = {0.f, 0.f, 0.f, 0.f};
  float vn0[4] = {3e38f, 3e38f, 3e38f, 3e38f}, vn1[4] = {3e38f, 3e38f, 3e38f, 3e38f};
  float vx0[4] = {-3e38f, -3e38f, -3e38f, -3e38f}, vx1[4] = {-3e38f, -3e38f, -3e38f, -3e38f};

  for (int tile = t_begin; tile < t_end; ++tile) {
    for (int i = 0; i < 16; ++i) {
      const int tok = tile * k_fp8_bc + warp * 16 + i;
      if (tok >= tokens) break;
      const std::size_t tok_base = std::size_t(tok) * stride_th;
      {
        const __half* const k_src = qkv + (tok_base + heads + h) * k_d;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(k_src + j0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(k_src + j1);
        const auto* p0 = reinterpret_cast<const __half2*>(&raw0);
        const auto* p1 = reinterpret_cast<const __half2*>(&raw1);
        const float2 a0 = __half22float2(p0[0]), a1 = __half22float2(p0[1]);
        const float2 b0 = __half22float2(p1[0]), b1 = __half22float2(p1[1]);
        ks0[0] += a0.x; ks0[1] += a0.y; ks0[2] += a1.x; ks0[3] += a1.y;
        ks1[0] += b0.x; ks1[1] += b0.y; ks1[2] += b1.x; ks1[3] += b1.y;
      }
      {
        const __half* const v_src = qkv + (tok_base + 2 * heads + h) * k_d;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(v_src + j0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(v_src + j1);
        const auto* p0 = reinterpret_cast<const __half2*>(&raw0);
        const auto* p1 = reinterpret_cast<const __half2*>(&raw1);
        const float2 a0 = __half22float2(p0[0]), a1 = __half22float2(p0[1]);
        const float2 b0 = __half22float2(p1[0]), b1 = __half22float2(p1[1]);
        vs0[0] += a0.x; vs0[1] += a0.y; vs0[2] += a1.x; vs0[3] += a1.y;
        vs1[0] += b0.x; vs1[1] += b0.y; vs1[2] += b1.x; vs1[3] += b1.y;
        vn0[0] = fminf(vn0[0], a0.x); vn0[1] = fminf(vn0[1], a0.y);
        vn0[2] = fminf(vn0[2], a1.x); vn0[3] = fminf(vn0[3], a1.y);
        vn1[0] = fminf(vn1[0], b0.x); vn1[1] = fminf(vn1[1], b0.y);
        vn1[2] = fminf(vn1[2], b1.x); vn1[3] = fminf(vn1[3], b1.y);
        vx0[0] = fmaxf(vx0[0], a0.x); vx0[1] = fmaxf(vx0[1], a0.y);
        vx0[2] = fmaxf(vx0[2], a1.x); vx0[3] = fmaxf(vx0[3], a1.y);
        vx1[0] = fmaxf(vx1[0], b0.x); vx1[1] = fmaxf(vx1[1], b0.y);
        vx1[2] = fmaxf(vx1[2], b1.x); vx1[3] = fmaxf(vx1[3], b1.y);
      }
    }
  }

  const std::size_t off = (std::size_t(h) * stats_groups + grp) * k_d;
  *reinterpret_cast<float4*>(&s_buf[warp][j0]) = make_float4(ks0[0], ks0[1], ks0[2], ks0[3]);
  *reinterpret_cast<float4*>(&s_buf[warp][j1]) = make_float4(ks1[0], ks1[1], ks1[2], ks1[3]);
  __syncthreads();
  k_part[off + tid] = (s_buf[0][tid] + s_buf[1][tid]) + (s_buf[2][tid] + s_buf[3][tid]);
  k_part[off + tid + 128] = (s_buf[0][tid + 128] + s_buf[1][tid + 128]) + (s_buf[2][tid + 128] + s_buf[3][tid + 128]);
  __syncthreads();

  *reinterpret_cast<float4*>(&s_buf[warp][j0]) = make_float4(vs0[0], vs0[1], vs0[2], vs0[3]);
  *reinterpret_cast<float4*>(&s_buf[warp][j1]) = make_float4(vs1[0], vs1[1], vs1[2], vs1[3]);
  __syncthreads();
  v_part[off + tid] = (s_buf[0][tid] + s_buf[1][tid]) + (s_buf[2][tid] + s_buf[3][tid]);
  v_part[off + tid + 128] = (s_buf[0][tid + 128] + s_buf[1][tid + 128]) + (s_buf[2][tid + 128] + s_buf[3][tid + 128]);
  __syncthreads();

  *reinterpret_cast<float4*>(&s_buf[warp][j0]) = make_float4(vn0[0], vn0[1], vn0[2], vn0[3]);
  *reinterpret_cast<float4*>(&s_buf[warp][j1]) = make_float4(vn1[0], vn1[1], vn1[2], vn1[3]);
  __syncthreads();
  v_min_part[off + tid] = fminf(fminf(s_buf[0][tid], s_buf[1][tid]), fminf(s_buf[2][tid], s_buf[3][tid]));
  v_min_part[off + tid + 128] =
      fminf(fminf(s_buf[0][tid + 128], s_buf[1][tid + 128]), fminf(s_buf[2][tid + 128], s_buf[3][tid + 128]));
  __syncthreads();

  *reinterpret_cast<float4*>(&s_buf[warp][j0]) = make_float4(vx0[0], vx0[1], vx0[2], vx0[3]);
  *reinterpret_cast<float4*>(&s_buf[warp][j1]) = make_float4(vx1[0], vx1[1], vx1[2], vx1[3]);
  __syncthreads();
  v_max_part[off + tid] = fmaxf(fmaxf(s_buf[0][tid], s_buf[1][tid]), fmaxf(s_buf[2][tid], s_buf[3][tid]));
  v_max_part[off + tid + 128] =
      fmaxf(fmaxf(s_buf[0][tid + 128], s_buf[1][tid + 128]), fmaxf(s_buf[2][tid + 128], s_buf[3][tid + 128]));
#else
  (void)qkv; (void)k_part; (void)v_part; (void)v_min_part; (void)v_max_part;
  (void)tokens; (void)heads; (void)n_tiles; (void)stats_groups;
  __trap();
#endif
}

__global__ void __launch_bounds__(256, 2)
    kv_reduce_mean_d256_kernel(const float* __restrict__ k_part, const float* __restrict__ v_part,
                               const float* __restrict__ v_min_part, const float* __restrict__ v_max_part,
                               float* __restrict__ k_mean, float* __restrict__ v_mean, float* __restrict__ v_amax,
                               int tokens, int stats_groups) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int h = int(blockIdx.x);
  const int d = int(threadIdx.x);
  const std::size_t base = std::size_t(h) * stats_groups * k_d + d;
  float ksum = 0.f, vsum = 0.f;
  float vmin = 3e38f, vmax = -3e38f;
  for (int g = 0; g < stats_groups; ++g) {
    const std::size_t idx = base + std::size_t(g) * k_d;
    ksum += k_part[idx];
    vsum += v_part[idx];
    vmin = fminf(vmin, v_min_part[idx]);
    vmax = fmaxf(vmax, v_max_part[idx]);
  }
  const float inv_t = 1.0f / float(tokens);
  const float vm = vsum * inv_t;
  const std::size_t out_idx = std::size_t(h) * k_d + d;
  k_mean[out_idx] = ksum * inv_t;
  v_mean[out_idx] = vm;
  v_amax[out_idx] = fmaxf(fabsf(vmax - vm), fabsf(vm - vmin));
#else
  (void)k_part; (void)v_part; (void)v_min_part; (void)v_max_part;
  (void)k_mean; (void)v_mean; (void)v_amax; (void)tokens; (void)stats_groups;
  __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
    qkv_f16_quant_qk_vpeak_kernel(const __half* __restrict__ qkv, const float* __restrict__ k_mean,
                                  std::uint8_t* __restrict__ q_fp8, std::uint8_t* __restrict__ k_fp8,
                                  float* __restrict__ q_scale, float* __restrict__ k_scale, int tokens, int heads,
                                  int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const int tile = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = lane * 4;
  const int j1 = k_half_d + j0;
  const int stride_th = 3 * heads;

  const float4 km0 = *reinterpret_cast<const float4*>(k_mean + std::size_t(h) * k_d + j0);
  const float4 km1 = *reinterpret_cast<const float4*>(k_mean + std::size_t(h) * k_d + j1);

  const std::size_t k_tile_base = (std::size_t(h) * n_tiles + tile) * k_fp8_bc;
  for (int i = 0; i < 16; ++i) {
    const int key = warp * 16 + i;
    const int tok = tile * k_fp8_bc + key;
    const int slot = fp8_slot_of(key);
    const std::size_t k_dst_row = (k_tile_base + slot) * k_d;

    if (tok < tokens) {
      const std::size_t tok_base = std::size_t(tok) * stride_th;
      {
        const __half* const q_src = qkv + (tok_base + h) * k_d;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(q_src + j0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(q_src + j1);
        const auto* p0 = reinterpret_cast<const __half2*>(&raw0);
        const auto* p1 = reinterpret_cast<const __half2*>(&raw1);
        const float2 a0 = __half22float2(p0[0]), a1 = __half22float2(p0[1]);
        const float2 b0 = __half22float2(p1[0]), b1 = __half22float2(p1[1]);
        float x[8] = {a0.x, a0.y, a1.x, a1.y, b0.x, b0.y, b1.x, b1.y};
        wht256_inplace(x, lane);
        float am = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                         fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / k_qk_i8_max)) : 1.0f;
        const float inv = (am > 0.f) ? (k_qk_i8_max / am) : 0.0f;
        std::uint8_t* const q_dst = q_fp8 + (std::size_t(h) * tokens + tok) * k_d;
        *reinterpret_cast<std::uint32_t*>(q_dst + j0) = pack_s8x4_rn(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        *reinterpret_cast<std::uint32_t*>(q_dst + j1) = pack_s8x4_rn(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
        if (lane == 0) q_scale[std::size_t(h) * tokens + tok] = sc;
      }
      {
        const __half* const k_src = qkv + (tok_base + heads + h) * k_d;
        const uint2 raw0 = *reinterpret_cast<const uint2*>(k_src + j0);
        const uint2 raw1 = *reinterpret_cast<const uint2*>(k_src + j1);
        const auto* p0 = reinterpret_cast<const __half2*>(&raw0);
        const auto* p1 = reinterpret_cast<const __half2*>(&raw1);
        const float2 a0 = __half22float2(p0[0]), a1 = __half22float2(p0[1]);
        const float2 b0 = __half22float2(p1[0]), b1 = __half22float2(p1[1]);
        float x[8] = {a0.x - km0.x, a0.y - km0.y, a1.x - km0.z, a1.y - km0.w,
                      b0.x - km1.x, b0.y - km1.y, b1.x - km1.z, b1.y - km1.w};
        wht256_inplace(x, lane);
        float am = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                         fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sc = (am > 0.f) ? (am * (1.0f / k_qk_i8_max)) : 1.0f;
        const float inv = (am > 0.f) ? (k_qk_i8_max / am) : 0.0f;
        *reinterpret_cast<std::uint32_t*>(k_fp8 + k_dst_row + j0) =
            pack_s8x4_rn(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        *reinterpret_cast<std::uint32_t*>(k_fp8 + k_dst_row + j1) =
            pack_s8x4_rn(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
        if (lane == 0) k_scale[k_tile_base + slot] = sc;
      }
    } else {
      *reinterpret_cast<std::uint32_t*>(k_fp8 + k_dst_row + j0) = 0u;
      *reinterpret_cast<std::uint32_t*>(k_fp8 + k_dst_row + j1) = 0u;
      if (lane == 0) k_scale[k_tile_base + slot] = -1.0f;
    }
  }
#else
  (void)qkv;
  (void)k_mean;
  (void)q_fp8;
  (void)k_fp8;
  (void)q_scale;
  (void)k_scale;
  (void)tokens;
  (void)heads;
  (void)n_tiles;
  __trap();
#endif
}

__global__ void __launch_bounds__(256, 4)
    v_f16_to_fp8_transpose_d256_kernel(const __half* __restrict__ qkv, const float* __restrict__ v_mean,
                                       const float* __restrict__ v_amax, std::uint8_t* __restrict__ v_fp8_t, int tokens,
                                       int heads, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __shared__ __align__(16) union {
    std::uint8_t v8[k_fp8_bc][k_d];
    std::uint32_t vt[k_d * k_vt8_stride];
  } smem;

  const int tile = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j0 = lane * 4;
  const int j1 = k_half_d + j0;
  const int stride_th = 3 * heads;

  const float4 vm0 = *reinterpret_cast<const float4*>(v_mean + std::size_t(h) * k_d + j0);
  const float4 vm1 = *reinterpret_cast<const float4*>(v_mean + std::size_t(h) * k_d + j1);
  const float4 am0 = *reinterpret_cast<const float4*>(v_amax + std::size_t(h) * k_d + j0);
  const float4 am1 = *reinterpret_cast<const float4*>(v_amax + std::size_t(h) * k_d + j1);
  const float inv0x = k_fp8_v_max / fmaxf(am0.x, 1e-6f);
  const float inv0y = k_fp8_v_max / fmaxf(am0.y, 1e-6f);
  const float inv0z = k_fp8_v_max / fmaxf(am0.z, 1e-6f);
  const float inv0w = k_fp8_v_max / fmaxf(am0.w, 1e-6f);
  const float inv1x = k_fp8_v_max / fmaxf(am1.x, 1e-6f);
  const float inv1y = k_fp8_v_max / fmaxf(am1.y, 1e-6f);
  const float inv1z = k_fp8_v_max / fmaxf(am1.z, 1e-6f);
  const float inv1w = k_fp8_v_max / fmaxf(am1.w, 1e-6f);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int key = warp * 8 + i;
    const int tok = tile * k_fp8_bc + key;
    if (tok < tokens) {
      const __half* const v_src = qkv + (std::size_t(tok) * stride_th + 2 * heads + h) * k_d;
      const uint2 raw0 = *reinterpret_cast<const uint2*>(v_src + j0);
      const uint2 raw1 = *reinterpret_cast<const uint2*>(v_src + j1);
      const auto* p0 = reinterpret_cast<const __half2*>(&raw0);
      const auto* p1 = reinterpret_cast<const __half2*>(&raw1);
      const float2 a0 = __half22float2(p0[0]), a1 = __half22float2(p0[1]);
      const float2 b0 = __half22float2(p1[0]), b1 = __half22float2(p1[1]);
      *reinterpret_cast<std::uint32_t*>(&smem.v8[key][j0]) =
          pack_e4m3((a0.x - vm0.x) * inv0x, (a0.y - vm0.y) * inv0y, (a1.x - vm0.z) * inv0z, (a1.y - vm0.w) * inv0w);
      *reinterpret_cast<std::uint32_t*>(&smem.v8[key][j1]) =
          pack_e4m3((b0.x - vm1.x) * inv1x, (b0.y - vm1.y) * inv1y, (b1.x - vm1.z) * inv1z, (b1.y - vm1.w) * inv1w);
    } else {
      *reinterpret_cast<std::uint32_t*>(&smem.v8[key][j0]) = 0u;
      *reinterpret_cast<std::uint32_t*>(&smem.v8[key][j1]) = 0u;
    }
  }
  __syncthreads();

  std::uint32_t vq[k_fp8_bc / 4];
#pragma unroll
  for (int g = 0; g < k_fp8_bc / 4; ++g) {
    const int r = g * 4;
    const std::uint32_t b0 = smem.v8[r + 0][tid];
    const std::uint32_t b1 = smem.v8[r + 1][tid];
    const std::uint32_t b2 = smem.v8[r + 2][tid];
    const std::uint32_t b3 = smem.v8[r + 3][tid];
    vq[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  __syncthreads();

#pragma unroll
  for (int g = 0; g < k_fp8_bc / 4; ++g) smem.vt[tid * k_vt8_stride + g] = vq[g];
  __syncthreads();

  std::uint8_t* const dst = v_fp8_t + (std::size_t(h) * n_tiles + tile) * k_fp8_kv_bytes;
  const int c_sub = tid >> 2;
  const int q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    const int ch = rep * 64 + c_sub;
    const std::uint32_t* const p = smem.vt + ch * k_vt8_stride + q4 * 4;
    *reinterpret_cast<uint4*>(dst + ch * k_fp8_bc + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
#else
  (void)qkv;
  (void)v_mean;
  (void)v_amax;
  (void)v_fp8_t;
  (void)tokens;
  (void)heads;
  (void)n_tiles;
  __trap();
#endif
}

// Q stays in registers qa[8][4] (32 regs) and O in o16[32][2] (64 regs); SMEM holds 3-slot 16KB K/V_T ring + 2-slot
// k_scale (48.5 KB -> 2 CTAs/SM = 8 warps/SM on sm_89/sm_120, 0 spills, 660 TF/TOPS INT8-QK + FP8-PV TC path).
__global__ void __launch_bounds__(k_threads, 2)
    attn_d256_fp8_kernel(const std::uint8_t* __restrict__ q_fp8, const std::uint8_t* __restrict__ k_fp8,
                         const std::uint8_t* __restrict__ v_fp8_t, const float* __restrict__ q_scale,
                         const float* __restrict__ k_scale, const float* __restrict__ v_mean,
                         const float* __restrict__ v_amax, __nv_bfloat16* __restrict__ out, int tokens, int heads,
                         int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  extern __shared__ __align__(128) std::byte smem[];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = int(blockIdx.x) * k_br;
  const int h = int(blockIdx.y);

  const std::uint32_t s_base = to_smem(smem);
  auto kv_slot = [&](int idx) -> std::uint32_t { return s_base + std::uint32_t(idx) * k_fp8_kv_bytes; };
  auto ks_slot = [&](int idx) -> std::uint32_t {
    return s_base + std::uint32_t(3 * k_fp8_kv_bytes) + std::uint32_t(idx) * k_fp8_ks_bytes;
  };

  const std::uint8_t* const q_head = q_fp8 + std::size_t(h) * tokens * k_d;
#pragma unroll
  for (int u = 0; u < (k_br * (k_d / 16)) / k_threads; ++u) {
    const int id = tid + u * k_threads;
    const int row = id >> 4;
    const int c = id & 15;
    const int q_tok = (r0 + row) < tokens ? (r0 + row) : (tokens - 1);
    cp_async16_z(s_base + swizzle_xor8(row, c, k_fp8_k_row_bytes), q_head + std::size_t(q_tok) * k_d + c * 16, 16);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int q_lane_row = warp * 16 + (lane & 15);
  const int q_lane_c = lane >> 4;
  std::uint32_t qa[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    ldsm4(qa[kk], s_base + swizzle_xor8(q_lane_row, kk * 2 + q_lane_c, k_fp8_k_row_bytes));
  }
  __syncthreads();

  const float* const qs_head = q_scale + std::size_t(h) * tokens;
  const int qr0 = min(r0 + warp * 16 + gid, tokens - 1);
  const int qr1 = min(r0 + warp * 16 + gid + 8, tokens - 1);
  const float qs[2] = {qs_head[qr0], qs_head[qr1]};

  const std::uint8_t* const k_head = k_fp8 + std::size_t(h) * n_tiles * k_fp8_kv_bytes;
  const std::uint8_t* const v_head = v_fp8_t + std::size_t(h) * n_tiles * k_fp8_kv_bytes;
  const float* const ks_head = k_scale + std::size_t(h) * n_tiles * k_fp8_bc;

  auto stage_k_fp8 = [&](int slot_idx, int tile_idx) {
    const std::uint32_t dst_base = kv_slot(slot_idx);
    const std::uint8_t* const src_base = k_head + std::size_t(tile_idx) * k_fp8_kv_bytes;
#pragma unroll
    for (int u = 0; u < (k_fp8_bc * (k_d / 16)) / k_threads; ++u) {
      const int id = tid + u * k_threads;
      const int row = id >> 4;
      const int c = id & 15;
      cp_async16_z(dst_base + swizzle_xor8(row, c, k_fp8_k_row_bytes), src_base + std::size_t(row) * k_d + c * 16, 16);
    }
    if (tid < k_fp8_bc / 4) {
      cp_async16_z(ks_slot(tile_idx & 1) + std::uint32_t(tid * 16),
                   ks_head + std::size_t(tile_idx) * k_fp8_bc + tid * 4, 16);
    }
    cp_commit();
  };

  auto stage_v_fp8 = [&](int slot_idx, int tile_idx) {
    const std::uint32_t dst_base = kv_slot(slot_idx);
    const std::uint8_t* const src_base = v_head + std::size_t(tile_idx) * k_fp8_kv_bytes;
#pragma unroll
    for (int u = 0; u < (k_d * (k_fp8_bc / 16)) / k_threads; ++u) {
      const int id = tid + u * k_threads;
      const int ch = id >> 2;
      const int c = id & 3;
      cp_async16_z(dst_base + swizzle64(ch, c), src_base + std::size_t(ch) * k_fp8_bc + c * 16, 16);
    }
    cp_commit();
  };

  stage_k_fp8(0, 0);
  stage_v_fp8(1, 0);

  std::uint32_t o16[k_d / 8][2];
#pragma unroll
  for (int dt = 0; dt < k_d / 8; ++dt) o16[dt][0] = o16[dt][1] = 0u;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.0f, 0.0f};

  const int k_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int k_lane_c = (lane >> 3) & 1;

  int k_idx = 0, v_idx = 1, next_idx = 2;
#pragma unroll 1
  for (int tile = 0; tile < n_tiles; ++tile) {
    const bool has_next = (tile + 1 < n_tiles);
    cp_wait<1>();
    __syncthreads();

    const std::uint32_t k_base = kv_slot(k_idx);
    const std::uint32_t ks_base = ks_slot(tile & 1);
    const std::uint32_t ks_lane = ks_base + std::uint32_t(t4 * 8);

    float sf[8][4];
    float top[2] = {-3e38f, -3e38f};
    std::uint32_t kb[2][4];
    ldsm4(kb[0], k_base + swizzle_xor8(k_lane_row, k_lane_c, k_fp8_k_row_bytes));
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int base_n = grp * 4;
      const int row_a = grp * 32;
      const int row_b = row_a + 16;
      int s[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        ldsm4(kb[1], k_base + swizzle_xor8(row_b + k_lane_row, kk * 2 + k_lane_c, k_fp8_k_row_bytes));
        mma_s8(s[0], qa[kk], kb[0][0], kb[0][1]);
        mma_s8(s[1], qa[kk], kb[0][2], kb[0][3]);
        if (kk + 1 < 8) {
          ldsm4(kb[0], k_base + swizzle_xor8(row_a + k_lane_row, (kk + 1) * 2 + k_lane_c, k_fp8_k_row_bytes));
        } else if (grp == 0) {
          ldsm4(kb[0], k_base + swizzle_xor8(32 + k_lane_row, k_lane_c, k_fp8_k_row_bytes));
        }
        mma_s8(s[2], qa[kk], kb[1][0], kb[1][1]);
        mma_s8(s[3], qa[kk], kb[1][2], kb[1][3]);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        float2 ks;
        asm("ld.shared.v2.f32 {%0,%1}, [%2];"
            : "=f"(ks.x), "=f"(ks.y)
            : "r"(ks_lane + std::uint32_t((base_n + n) * 32)));
        const float q0x = qs[0] * ks.x, q0y = qs[0] * ks.y;
        const float q1x = qs[1] * ks.x, q1y = qs[1] * ks.y;
        sf[base_n + n][0] = (ks.x >= 0.f) ? (float(s[n][0]) * q0x) : -3e38f;
        sf[base_n + n][1] = (ks.y >= 0.f) ? (float(s[n][1]) * q0y) : -3e38f;
        sf[base_n + n][2] = (ks.x >= 0.f) ? (float(s[n][2]) * q1x) : -3e38f;
        sf[base_n + n][3] = (ks.y >= 0.f) ? (float(s[n][3]) * q1y) : -3e38f;
        top[0] = fmaxf(top[0], fmaxf(sf[base_n + n][0], sf[base_n + n][1]));
        top[1] = fmaxf(top[1], fmaxf(sf[base_n + n][2], sf[base_n + n][3]));
      }
    }

    if (has_next) stage_k_fp8(next_idx, tile + 1);

    bool up[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
      up[r] = top[r] > m[r];
    }
    unsigned over = (l[0] > k_fp8_l_overflow ? 1u : 0u) | (l[1] > k_fp8_l_overflow ? 2u : 0u);
    over |= __shfl_xor_sync(0xffffffffu, over, 1);
    over |= __shfl_xor_sync(0xffffffffu, over, 2);
    const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
    if (__any_sync(0xffffffffu, up[0] || up[1] || over0 || over1)) {
      const float target0 = fmaxf(top[0], over0 ? m[0] + 2.0f : m[0]);
      const float target1 = fmaxf(top[1], over1 ? m[1] + 2.0f : m[1]);
      const float a0 = (target0 > m[0]) ? ex2(m[0] - target0) : 1.0f;
      const float a1 = (target1 > m[1]) ? ex2(m[1] - target1) : 1.0f;
      m[0] = target0;
      m[1] = target1;
      l[0] *= a0;
      l[1] *= a1;
      const __half2 h0 = __float2half2_rn(a0), h1 = __float2half2_rn(a1);
#pragma unroll
      for (int dt = 0; dt < k_d / 8; ++dt) {
        *reinterpret_cast<__half2*>(&o16[dt][0]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][0]), h0);
        *reinterpret_cast<__half2*>(&o16[dt][1]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][1]), h1);
      }
    }

    const float ref0 = k_fp8_p_shift - m[0], ref1 = k_fp8_p_shift - m[1];
    std::uint32_t pa0[4], pa1[4];
    {
      const float p00 = ex2(sf[0][0] + ref0), p01 = ex2(sf[0][1] + ref0);
      const float p10 = ex2(sf[1][0] + ref0), p11 = ex2(sf[1][1] + ref0);
      pa0[0] = pack_e4m3(p00, p01, p10, p11);
      float s0 = (p00 + p01) + (p10 + p11);
      const float p20 = ex2(sf[2][0] + ref0), p21 = ex2(sf[2][1] + ref0);
      const float p30 = ex2(sf[3][0] + ref0), p31 = ex2(sf[3][1] + ref0);
      pa0[2] = pack_e4m3(p20, p21, p30, p31);
      s0 += (p20 + p21) + (p30 + p31);
      l[0] += s0;

      const float q02 = ex2(sf[0][2] + ref1), q03 = ex2(sf[0][3] + ref1);
      const float q12 = ex2(sf[1][2] + ref1), q13 = ex2(sf[1][3] + ref1);
      pa0[1] = pack_e4m3(q02, q03, q12, q13);
      float s1 = (q02 + q03) + (q12 + q13);
      const float q22 = ex2(sf[2][2] + ref1), q23 = ex2(sf[2][3] + ref1);
      const float q32 = ex2(sf[3][2] + ref1), q33 = ex2(sf[3][3] + ref1);
      pa0[3] = pack_e4m3(q22, q23, q32, q33);
      s1 += (q22 + q23) + (q32 + q33);
      l[1] += s1;
    }

    if (has_next) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();
    if (has_next) stage_v_fp8(k_idx, tile + 1);

    const std::uint32_t v_base = kv_slot(v_idx);
    const std::uint32_t v_lo = v_base + swizzle64(lane & 7, (lane >> 3) & 1) + std::uint32_t((lane >> 4) * 8 * k_fp8_bc);
    const std::uint32_t v_hi = v_lo ^ 32u;
    std::uint32_t vb[2][4];
    ldsm4(vb[0], v_lo);
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 16) ldsm4(vb[cur ^ 1], v_lo + std::uint32_t((dp + 1) * 16 * k_fp8_bc));
      else ldsm4(vb[cur ^ 1], v_hi);
      mma_e4m3_f16(o16[2 * dp], pa0, vb[cur][0], vb[cur][1]);
      if (dp == 2) {
        const float p0 = ex2(sf[4][0] + ref0), p1 = ex2(sf[4][1] + ref0);
        const float p2 = ex2(sf[5][0] + ref0), p3 = ex2(sf[5][1] + ref0);
        l[0] += (p0 + p1) + (p2 + p3);
        pa1[0] = pack_e4m3(p0, p1, p2, p3);
      } else if (dp == 5) {
        const float p0 = ex2(sf[4][2] + ref1), p1 = ex2(sf[4][3] + ref1);
        const float p2 = ex2(sf[5][2] + ref1), p3 = ex2(sf[5][3] + ref1);
        l[1] += (p0 + p1) + (p2 + p3);
        pa1[1] = pack_e4m3(p0, p1, p2, p3);
      } else if (dp == 8) {
        const float p0 = ex2(sf[6][0] + ref0), p1 = ex2(sf[6][1] + ref0);
        const float p2 = ex2(sf[7][0] + ref0), p3 = ex2(sf[7][1] + ref0);
        l[0] += (p0 + p1) + (p2 + p3);
        pa1[2] = pack_e4m3(p0, p1, p2, p3);
      } else if (dp == 11) {
        const float p0 = ex2(sf[6][2] + ref1), p1 = ex2(sf[6][3] + ref1);
        const float p2 = ex2(sf[7][2] + ref1), p3 = ex2(sf[7][3] + ref1);
        l[1] += (p0 + p1) + (p2 + p3);
        pa1[3] = pack_e4m3(p0, p1, p2, p3);
      }
      mma_e4m3_f16(o16[2 * dp + 1], pa0, vb[cur][2], vb[cur][3]);
    }
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 16) ldsm4(vb[cur ^ 1], v_hi + std::uint32_t((dp + 1) * 16 * k_fp8_bc));
      mma_e4m3_f16(o16[2 * dp], pa1, vb[cur][0], vb[cur][1]);
      mma_e4m3_f16(o16[2 * dp + 1], pa1, vb[cur][2], vb[cur][3]);
    }
    __syncthreads();

    const int old_k = k_idx;
    k_idx = next_idx;
    next_idx = v_idx;
    v_idx = old_k;
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    inv_l[r] = 1.0f / fmaxf(l[r], 1e-30f);
  }

  const float4 vm0 = *reinterpret_cast<const float4*>(v_mean + std::size_t(h) * k_d + 4 * lane);
  const float4 vm1 = *reinterpret_cast<const float4*>(v_mean + std::size_t(h) * k_d + 128 + 4 * lane);
  const float4 am0 = *reinterpret_cast<const float4*>(v_amax + std::size_t(h) * k_d + 4 * lane);
  const float4 am1 = *reinterpret_cast<const float4*>(v_amax + std::size_t(h) * k_d + 128 + 4 * lane);
  constexpr float k_inv_vmax = 1.0f / k_fp8_v_max;
  const float4 vs0 = make_float4(fmaxf(am0.x, 1e-6f) * k_inv_vmax, fmaxf(am0.y, 1e-6f) * k_inv_vmax,
                                 fmaxf(am0.z, 1e-6f) * k_inv_vmax, fmaxf(am0.w, 1e-6f) * k_inv_vmax);
  const float4 vs1 = make_float4(fmaxf(am1.x, 1e-6f) * k_inv_vmax, fmaxf(am1.y, 1e-6f) * k_inv_vmax,
                                 fmaxf(am1.z, 1e-6f) * k_inv_vmax, fmaxf(am1.w, 1e-6f) * k_inv_vmax);

  auto* const s_out_w = reinterpret_cast<float*>(smem) + warp * 8 * k_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_d / 8; ++dt) {
      const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&o16[dt][r]));
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 0] = p.x;
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 1] = p.y;
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= tokens) break;
      const float inv = __shfl_sync(0xffffffffu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 4 * lane);
      const float4 f1 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 128 + 4 * lane);
      auto* const dst = reinterpret_cast<std::uint16_t*>(out + (std::size_t(row_idx) * heads + h) * k_d);
      tela::kernels::store_bf16x4(dst + 4 * lane, fmaf(f0.x * inv, vs0.x, vm0.x), fmaf(f0.y * inv, vs0.y, vm0.y),
                                  fmaf(f0.z * inv, vs0.z, vm0.z), fmaf(f0.w * inv, vs0.w, vm0.w));
      tela::kernels::store_bf16x4(dst + 128 + 4 * lane, fmaf(f1.x * inv, vs1.x, vm1.x), fmaf(f1.y * inv, vs1.y, vm1.y),
                                  fmaf(f1.z * inv, vs1.z, vm1.z), fmaf(f1.w * inv, vs1.w, vm1.w));
    }
    __syncwarp();
  }
#else
  (void)q_fp8;
  (void)k_fp8;
  (void)v_fp8_t;
  (void)q_scale;
  (void)k_scale;
  (void)v_mean;
  (void)v_amax;
  (void)out;
  (void)tokens;
  (void)heads;
  (void)n_tiles;
  __trap();
#endif
}

}

void qk_norm_rope_d256_to_f16(const __nv_bfloat16* qkv_bf16, __half* qkv_f16, const __nv_bfloat16* norm_q_w,
                              const __nv_bfloat16* norm_k_w, const float* cos_tbl, const float* sin_tbl, int tokens,
                              int heads, float eps, cudaStream_t stream) {
  TELA_CHECK(qkv_bf16 && qkv_f16 && norm_q_w && norm_k_w && cos_tbl && sin_tbl,
             "ideogram4::qk_norm_rope_d256_to_f16: null pointer");
  TELA_CHECK(tokens > 0 && heads > 0, "ideogram4::qk_norm_rope_d256_to_f16: non-positive dims");
  TELA_CHECK(tela::kernels::is_aligned16(qkv_bf16) && tela::kernels::is_aligned16(qkv_f16) &&
                 tela::kernels::is_aligned16(norm_q_w) && tela::kernels::is_aligned16(norm_k_w) &&
                 tela::kernels::is_aligned16(cos_tbl) && tela::kernels::is_aligned16(sin_tbl),
             "ideogram4::qk_norm_rope_d256_to_f16: 16-byte alignment required");
  const std::size_t qkv_bytes = std::size_t(tokens) * 3 * heads * k_d * sizeof(__nv_bfloat16);
  const bool same_buf = (static_cast<const void*>(qkv_bf16) == static_cast<const void*>(qkv_f16));
  TELA_CHECK(same_buf || !overlaps(qkv_f16, qkv_bytes, qkv_bf16, qkv_bytes),
             "ideogram4::qk_norm_rope_d256_to_f16: partial buffer overlap");
  const int total_warps = tokens * heads * 3;
  const unsigned grid = blocks_for(static_cast<std::size_t>(total_warps), 4);
  qk_norm_rope_d256_to_f16_kernel<<<grid, 128, 0, stream>>>(qkv_bf16, qkv_f16, norm_q_w, norm_k_w, cos_tbl, sin_tbl,
                                                            tokens, heads, eps);
  CUDA_CHECK(cudaGetLastError());
}

#if defined(TELA_ROCM)

#if defined(__gfx1201__) || defined(__gfx1200__)
#define TELA_ATTN256_ROCM_GFX12 1
#else
#define TELA_ATTN256_ROCM_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TELA_ATTN256_ROCM_GFX11 1
#else
#define TELA_ATTN256_ROCM_GFX11 0
#endif

using rocm256_f16_8 = _Float16 __attribute__((ext_vector_type(8)));
using rocm256_f16_16 = _Float16 __attribute__((ext_vector_type(16)));
using rocm256_float8 = float __attribute__((ext_vector_type(8)));

#if TELA_ATTN256_ROCM_GFX11
__device__ __forceinline__ rocm256_f16_16 rocm256_join_f16_16(uint4 lo, uint4 hi) {
  uint4 pair[2] = {lo, hi};
  return *reinterpret_cast<const rocm256_f16_16*>(pair);
}
#endif

struct RocmAttn256Smem {
  alignas(128) uint4 q[64][32];  // 32 KiB: 8-way XOR swizzled Q (frees 64 VGPRs -> 0 spill on both gfx12 & gfx11)
  alignas(128) uint4 kv[1024];   // 16 KiB: K[32][32] uint4 or V_t[256][4] uint4
};

__global__ void __launch_bounds__(k_threads, 1)
    attn_d256_rocm_f16_kernel(const __half* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int tokens, int heads) {
#if TELA_ATTN256_ROCM_GFX12 || TELA_ATTN256_ROCM_GFX11
  constexpr bool kGfx12 = (TELA_ATTN256_ROCM_GFX12 != 0);
  __shared__ RocmAttn256Smem sm;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int r0 = int(blockIdx.x) * k_br;
  const int h = int(blockIdx.y);
  const int stride_th = 3 * heads;
  const int swz_m = m_idx & 7;

  // 1. 装载 Q 到 32 KiB 8 路交错 LDS（已预先乘过 k_scale_log2）
#pragma unroll
  for (int u = 0; u < (k_br * k_d_chunks) / k_threads; ++u) {
    const int id = tid + u * k_threads;
    const int row = id >> 5;
    const int c = id & 31;
    const int tok = r0 + row;
    uint4 q8 = make_uint4(0u, 0u, 0u, 0u);
    if (tok < tokens) {
      q8 = *reinterpret_cast<const uint4*>(qkv + (std::size_t(tok) * stride_th + h) * k_d + c * 8);
    }
    sm.q[row][c ^ (row & 7)] = q8;
  }
  __syncthreads();

  rocm256_float8 o_acc[16];
#pragma unroll
  for (int dp = 0; dp < 16; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e38f;
  float l_sum = 0.f;

  const int n_tiles = (tokens + k_bc - 1) / k_bc;
  const int k_head = heads + h;
  const int v_head = 2 * heads + h;

#pragma unroll 1
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int j0 = tile * k_bc;

    // 2. 装载 K[t]（32x256 FP16 = 16 KiB，8 路 XOR 交错写入零 bank 冲突）
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * k_threads;
      const int kr = idx >> 5;
      const int c = idx & 31;
      const int tok = j0 + kr;
      uint4 k8 = make_uint4(0u, 0u, 0u, 0u);
      if (tok < tokens) {
        k8 = *reinterpret_cast<const uint4*>(qkv + (std::size_t(tok) * stride_th + k_head) * k_d + c * 8);
      }
      sm.kv[kr * 32 + (c ^ (kr & 7))] = k8;
    }
    __syncthreads();

    // 3. Q·K^T：全原生零重排 v_wmma_f32_16x16x16_f16（FP32 累加）
    rocm256_float8 acc[2];
    acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int q_sm_row = warp * 16 + m_idx;
#if TELA_ATTN256_ROCM_GFX12
    uint4 qa_cur, qa_nxt;
    uint4 kb_cur[2], kb_nxt[2];
    {
      const int c0 = (0 * 2 + k_hi) ^ swz_m;
      qa_cur = sm.q[q_sm_row][c0];
      kb_cur[0] = sm.kv[(0 * 16 + m_idx) * 32 + c0];
      kb_cur[1] = sm.kv[(1 * 16 + m_idx) * 32 + c0];
    }
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      if (kk + 1 < 16) {
        const int c_nxt = ((kk + 1) * 2 + k_hi) ^ swz_m;
        qa_nxt = sm.q[q_sm_row][c_nxt];
        kb_nxt[0] = sm.kv[(0 * 16 + m_idx) * 32 + c_nxt];
        kb_nxt[1] = sm.kv[(1 * 16 + m_idx) * 32 + c_nxt];
      }
      __builtin_amdgcn_sched_barrier(0);
      const rocm256_f16_8 qa = *reinterpret_cast<const rocm256_f16_8*>(&qa_cur);
      acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
          *reinterpret_cast<const rocm256_f16_8*>(&kb_cur[0]), qa, acc[0]);
      acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
          *reinterpret_cast<const rocm256_f16_8*>(&kb_cur[1]), qa, acc[1]);
      __builtin_amdgcn_sched_barrier(0);
      if (kk + 1 < 16) {
        qa_cur = qa_nxt;
        kb_cur[0] = kb_nxt[0];
        kb_cur[1] = kb_nxt[1];
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      const int c0 = (kk * 2) ^ swz_m;
      const int c1 = (kk * 2 + 1) ^ swz_m;
      const rocm256_f16_16 qa = rocm256_join_f16_16(sm.q[q_sm_row][c0], sm.q[q_sm_row][c1]);
      const uint4 k0_lo = sm.kv[(0 * 16 + m_idx) * 32 + c0];
      const uint4 k0_hi = sm.kv[(0 * 16 + m_idx) * 32 + c1];
      const uint4 k1_lo = sm.kv[(1 * 16 + m_idx) * 32 + c0];
      const uint4 k1_hi = sm.kv[(1 * 16 + m_idx) * 32 + c1];
      __builtin_amdgcn_sched_barrier(0);
      acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rocm256_join_f16_16(k0_lo, k0_hi), qa, acc[0]);
      acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(rocm256_join_f16_16(k1_lo, k1_hi), qa, acc[1]);
      __builtin_amdgcn_sched_barrier(0);
    }
#endif

    // 4. 在线 Softmax（Q 已预乘 k_scale_log2，直接处于 log2 域）
    float tile_max = -1e38f;
    if (j0 + k_bc <= tokens) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) tile_max = fmaxf(tile_max, acc[nt][i]);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int k_col = kGfx12 ? (nt * 16 + k_hi * 8 + i) : (nt * 16 + 2 * i + k_hi);
          if (j0 + k_col >= tokens) acc[nt][i] = -1e38f;
          tile_max = fmaxf(tile_max, acc[nt][i]);
        }
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));

    if (tile_max > -1e30f && tile_max > m_max) {
      const float alpha = (m_max > -1e30f) ? exp2f(m_max - tile_max) : 0.f;
      m_max = tile_max;
      l_sum *= alpha;
#pragma unroll
      for (int dp = 0; dp < 16; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }

#if TELA_ATTN256_ROCM_GFX12
    rocm256_f16_8 p_f16[2];
    float tile_sum = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        p_f16[nt][i] = static_cast<_Float16>(w);
        tile_sum += w;
      }
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += tile_sum;
#else
    rocm256_f16_16 p_f16[2];
    float tile_sum = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      _Float16 w_loc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        w_loc[i] = static_cast<_Float16>(w);
        tile_sum += w;
      }
      std::uint32_t loc_u32[4], peer_u32[4];
      *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(w_loc);
#pragma unroll
      for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
      _Float16 w_peer[8];
      *reinterpret_cast<uint4*>(w_peer) = *reinterpret_cast<const uint4*>(peer_u32);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        p_f16[nt][2 * i] = k_hi ? w_peer[i] : w_loc[i];
        p_f16[nt][2 * i + 1] = k_hi ? w_loc[i] : w_peer[i];
      }
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += tile_sum;
#endif
    __syncthreads();

    // 5. 在线装载 V[t] 并原地转置为 V_t[256][4] uint4（swz = col_u4 ^ ((d >> 1) & 3)，读取绝对零 bank 冲突）
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int pair_id = tid + p * k_threads;
      const int rr = pair_id >> 5;       // 0..15 -> rows 2*rr, 2*rr+1
      const int c_u4 = pair_id & 31;     // 0..31 -> d = c_u4*8 .. +7
      const int col_u4 = rr >> 2;        // 0..3
      const int w_in_u4 = rr & 3;        // 0..3
      const int tok0 = j0 + 2 * rr;
      const int tok1 = tok0 + 1;
      uint4 v0 = (tok0 < tokens)
                     ? *reinterpret_cast<const uint4*>(qkv + (std::size_t(tok0) * stride_th + v_head) * k_d + c_u4 * 8)
                     : make_uint4(0u, 0u, 0u, 0u);
      uint4 v1 = (tok1 < tokens)
                     ? *reinterpret_cast<const uint4*>(qkv + (std::size_t(tok1) * stride_th + v_head) * k_d + c_u4 * 8)
                     : make_uint4(0u, 0u, 0u, 0u);
      const std::uint16_t* s0 = reinterpret_cast<const std::uint16_t*>(&v0);
      const std::uint16_t* s1 = reinterpret_cast<const std::uint16_t*>(&v1);
      const int d_base = c_u4 * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = d_base + k;
        const int swz_c = col_u4 ^ ((d >> 1) & 3);
        const std::uint32_t packed = static_cast<std::uint32_t>(s0[k]) | (static_cast<std::uint32_t>(s1[k]) << 16);
        reinterpret_cast<std::uint32_t*>(&sm.kv[d * 4 + swz_c])[w_in_u4] = packed;
      }
    }
    __syncthreads();

    // 6. P·V：全原生零重排 v_wmma_f32_16x16x16_f16（FP32 累加）
    const int m_half_swz = (m_idx >> 1) & 3;
#if TELA_ATTN256_ROCM_GFX12
    uint4 vb_cur[2], vb_nxt[2];
    {
      vb_cur[0] = sm.kv[(0 * 16 + m_idx) * 4 + ((0 * 2 + k_hi) ^ m_half_swz)];
      vb_cur[1] = sm.kv[(1 * 16 + m_idx) * 4 + ((0 * 2 + k_hi) ^ m_half_swz)];
    }
#pragma unroll
    for (int step = 0; step < 16; ++step) {
      const int nt = step >> 3;
      const int dp0 = (step & 7) * 2;
      if (step + 1 < 16) {
        const int n_nt = (step + 1) >> 3;
        const int n_dp0 = ((step + 1) & 7) * 2;
        const int c_nxt = (n_nt * 2 + k_hi) ^ m_half_swz;
        vb_nxt[0] = sm.kv[((n_dp0 + 0) * 16 + m_idx) * 4 + c_nxt];
        vb_nxt[1] = sm.kv[((n_dp0 + 1) * 16 + m_idx) * 4 + c_nxt];
      }
      __builtin_amdgcn_sched_barrier(0);
      o_acc[dp0 + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
          *reinterpret_cast<const rocm256_f16_8*>(&vb_cur[0]), p_f16[nt], o_acc[dp0 + 0]);
      o_acc[dp0 + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
          *reinterpret_cast<const rocm256_f16_8*>(&vb_cur[1]), p_f16[nt], o_acc[dp0 + 1]);
      __builtin_amdgcn_sched_barrier(0);
      if (step + 1 < 16) {
        vb_cur[0] = vb_nxt[0];
        vb_cur[1] = vb_nxt[1];
      }
    }
#else
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c0 = (nt * 2) ^ m_half_swz;
      const int c1 = (nt * 2 + 1) ^ m_half_swz;
#pragma unroll
      for (int grp = 0; grp < 8; ++grp) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int d = (grp * 2 + j) * 16 + m_idx;
          lo[j] = sm.kv[d * 4 + c0];
          hi[j] = sm.kv[d * 4 + c1];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          o_acc[grp * 2 + j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              rocm256_join_f16_16(lo[j], hi[j]), p_f16[nt], o_acc[grp * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
    __syncthreads();
  }

  // 7. 寄存器直接合并写回 BF16 输出
  const int row_idx = r0 + warp * 16 + m_idx;
  if (row_idx < tokens) {
    const float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
    __nv_bfloat16* dst = out + (std::size_t(row_idx) * heads + h) * k_d;
#if TELA_ATTN256_ROCM_GFX12
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      __nv_bfloat162 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out4[i] = __floats2bfloat162_rn(o_acc[dp][2 * i] * inv_l, o_acc[dp][2 * i + 1] * inv_l);
      }
      *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out4);
    }
#else
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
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
  (void)qkv; (void)out; (void)tokens; (void)heads;
#endif
}

bool rocm_use_native_d256() noexcept {
  static const bool legacy_off = []() {
    const char* legacy = std::getenv("TELA_ROCM_ATTN256_LEGACY");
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

void attn_d256(const __half* qkv_f16, __nv_bfloat16* out, int tokens, int heads, cudaStream_t stream) {
  TELA_CHECK(qkv_f16 && out, "ideogram4::attn_d256(f16): null pointer");
  TELA_CHECK(tokens > 0 && heads > 0, "ideogram4::attn_d256(f16): non-positive dims");
  TELA_CHECK(tela::kernels::is_aligned16(qkv_f16) && tela::kernels::is_aligned16(out),
             "ideogram4::attn_d256(f16): 16-byte alignment required");
  const std::size_t qkv_bytes = std::size_t(tokens) * 3 * heads * k_d * sizeof(__half);
  const std::size_t out_bytes = std::size_t(tokens) * heads * k_d * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(out, out_bytes, qkv_f16, qkv_bytes), "ideogram4::attn_d256(f16): out overlaps qkv");

  const dim3 grid(blocks_for(static_cast<std::size_t>(tokens), k_br), static_cast<unsigned>(heads));
#if defined(TELA_ROCM)
  if (rocm_use_native_d256()) {
    attn_d256_rocm_f16_kernel<<<grid, k_threads, 0, stream>>>(qkv_f16, out, tokens, heads);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  configure_smem<attn_d256_f16_kernel, true>(k_f16_smem_bytes);
  attn_d256_f16_kernel<<<grid, k_threads, k_f16_smem_bytes, stream>>>(qkv_f16, out, tokens, heads);
  CUDA_CHECK(cudaGetLastError());
}

bool fp8_attn_supported() noexcept {
#if defined(TELA_ROCM)
  return false;
#else
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return gpu::read(dev).has_fp8;
#endif
}

std::size_t fp8_attn_workspace_bytes(int tokens, int heads) noexcept {
  if (tokens <= 0 || heads <= 0) return 0;
  return plan_fp8_workspace(nullptr, 0, tokens, heads).total_bytes;
}

void attn_d256_fp8(const __half* qkv_f16, __nv_bfloat16* out, void* workspace, std::size_t workspace_bytes,
                   int tokens, int heads, cudaStream_t stream) {
  TELA_CHECK(fp8_attn_supported(), "ideogram4::attn_d256_fp8: requires SM89+ FP8 support");
  TELA_CHECK(qkv_f16 && out && workspace, "ideogram4::attn_d256_fp8: null pointer");
  TELA_CHECK(tokens > 0 && heads > 0, "ideogram4::attn_d256_fp8: non-positive dims");
  TELA_CHECK(tela::kernels::is_aligned16(qkv_f16) && tela::kernels::is_aligned16(out) &&
                 tela::kernels::is_aligned16(workspace),
             "ideogram4::attn_d256_fp8: 16-byte alignment required");
  const std::size_t need = fp8_attn_workspace_bytes(tokens, heads);
  TELA_CHECK(workspace_bytes >= need, "ideogram4::attn_d256_fp8: workspace too small");
  const std::size_t qkv_bytes = std::size_t(tokens) * 3 * heads * k_d * sizeof(__half);
  const std::size_t out_bytes = std::size_t(tokens) * heads * k_d * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(out, out_bytes, qkv_f16, qkv_bytes), "ideogram4::attn_d256_fp8: out overlaps qkv");
  TELA_CHECK(!overlaps(workspace, need, qkv_f16, qkv_bytes) && !overlaps(workspace, need, out, out_bytes),
             "ideogram4::attn_d256_fp8: workspace overlaps input/output");

  const Fp8Workspace ws = plan_fp8_workspace(workspace, workspace_bytes, tokens, heads);

  const dim3 stats_grid(static_cast<unsigned>(ws.stats_groups), static_cast<unsigned>(heads));
  kv_stats_part_d256_kernel<<<stats_grid, 128, 0, stream>>>(qkv_f16, ws.k_part, ws.v_part, ws.v_min_part, ws.v_max_part,
                                                            tokens, heads, ws.n_tiles, ws.stats_groups);
  CUDA_CHECK(cudaGetLastError());

  kv_reduce_mean_d256_kernel<<<static_cast<unsigned>(heads), 256, 0, stream>>>(
      ws.k_part, ws.v_part, ws.v_min_part, ws.v_max_part, ws.k_mean, ws.v_mean, ws.v_scale, tokens, ws.stats_groups);
  CUDA_CHECK(cudaGetLastError());

  const dim3 tile_grid(static_cast<unsigned>(ws.n_tiles), static_cast<unsigned>(heads));
  qkv_f16_quant_qk_vpeak_kernel<<<tile_grid, 128, 0, stream>>>(qkv_f16, ws.k_mean, ws.q_fp8, ws.k_fp8, ws.q_scale,
                                                               ws.k_scale, tokens, heads, ws.n_tiles);
  CUDA_CHECK(cudaGetLastError());

  v_f16_to_fp8_transpose_d256_kernel<<<tile_grid, 256, 0, stream>>>(qkv_f16, ws.v_mean, ws.v_scale, ws.v_fp8_t, tokens,
                                                                    heads, ws.n_tiles);
  CUDA_CHECK(cudaGetLastError());

  configure_smem<attn_d256_fp8_kernel, true>(k_fp8_smem_bytes);
  const dim3 attn_grid(blocks_for(static_cast<std::size_t>(tokens), k_br), static_cast<unsigned>(heads));
  attn_d256_fp8_kernel<<<attn_grid, k_threads, k_fp8_smem_bytes, stream>>>(
      ws.q_fp8, ws.k_fp8, ws.v_fp8_t, ws.q_scale, ws.k_scale, ws.v_mean, ws.v_scale, out, tokens, heads, ws.n_tiles);
  CUDA_CHECK(cudaGetLastError());
}

}
