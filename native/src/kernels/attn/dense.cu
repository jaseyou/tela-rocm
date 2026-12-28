#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/dense_fp8.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace tela::attn {

#if !defined(TELA_HAVE_SM120_ARCH)
namespace detail {
bool try_launch_dense_fp8_tma_120a(DenseParams, cudaStream_t) { return false; }
}  // namespace detail
#endif

namespace {

using detail::apply_max_rescale;
using detail::k_bytes;
using detail::load_q_stage;
using detail::min_ctas;
using detail::PvFp8;
using detail::reduce_top;
using detail::scale_log2;
using detail::Smem;
using Params = detail::DenseParams;

using namespace tela::attn::ptx;

struct PvF16 {
  static constexpr float pv_tau = -11.0f, limit = 32768.f;
  static constexpr int v_bytes = tile * head_dim * 2;
  static constexpr bool has_tile_v = false, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return swizzle_xor8(tid >> 4, tid & 15, 256); }

  __device__ static void accumulate_packed(const uint32_t (&a)[4][4], uint32_t v, int lane, float (&o)[16][4]) {
    const int key = ((lane >> 3) & 1) * 8 + (lane & 7), half = lane >> 4;
    uint32_t b[2][4];
    ldsm4_t(b[0], v + swizzle_xor8(key, half, 256));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int cur = dp & 1, nxt = cur ^ 1;
        if (dp + 1 < 8)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * kk + key, 2 * (dp + 1) + half, 256));
        else if (kk + 1 < 4)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * (kk + 1) + key, half, 256));
#if defined(TELA_ROCM)
        mma_f16_x2(o[2 * dp], o[2 * dp + 1], a[kk], b[cur][0], b[cur][1], b[cur][2], b[cur][3]);
#else
        mma_f16(o[2 * dp], a[kk], b[cur][0], b[cur][1]);
        mma_f16(o[2 * dp + 1], a[kk], b[cur][2], b[cur][3]);
#endif
      }
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f, 1.f); }
};

struct PvInt8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr float shift = 7.99435344f, pv_tau = -12.5f;
  static constexpr bool has_tile_v = true, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return PvFp8::v_dst(tid); }

  __device__ static void pack_softmax(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2],
                                      uint32_t (&pa)[2][4], unsigned (&sum)[2]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    sum[0] = sum[1] = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int n = 4 * kk;
      pa[kk][0] = pack_u8(ex2(fmaf(t[n][0], qs[0], r0)), ex2(fmaf(t[n][1], qs[0], r0)),
                          ex2(fmaf(t[n + 1][0], qs[0], r0)), ex2(fmaf(t[n + 1][1], qs[0], r0)));
      pa[kk][1] = pack_u8(ex2(fmaf(t[n][2], qs[1], r1)), ex2(fmaf(t[n][3], qs[1], r1)),
                          ex2(fmaf(t[n + 1][2], qs[1], r1)), ex2(fmaf(t[n + 1][3], qs[1], r1)));
      pa[kk][2] = pack_u8(ex2(fmaf(t[n + 2][0], qs[0], r0)), ex2(fmaf(t[n + 2][1], qs[0], r0)),
                          ex2(fmaf(t[n + 3][0], qs[0], r0)), ex2(fmaf(t[n + 3][1], qs[0], r0)));
      pa[kk][3] = pack_u8(ex2(fmaf(t[n + 2][2], qs[1], r1)), ex2(fmaf(t[n + 2][3], qs[1], r1)),
                          ex2(fmaf(t[n + 3][2], qs[1], r1)), ex2(fmaf(t[n + 3][3], qs[1], r1)));
      sum[0] = __dp4a(pa[kk][0], 0x01010101u, __dp4a(pa[kk][2], 0x01010101u, sum[0]));
      sum[1] = __dp4a(pa[kk][1], 0x01010101u, __dp4a(pa[kk][3], 0x01010101u, sum[1]));
    }
  }

  __device__ static void pv_accum(const uint32_t (&pa)[2][4], uint32_t v, const float* vpeak, int lane,
                                  const float (&alpha)[2], float (&o)[16][4]) {
    const uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[4], b1[4];
    ldsm4(b0, v0);
#pragma unroll
    for (int np = 0; np < 8; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      ldsm4(b1, v0 + uint32_t(nt1 * 8 * tile));
      int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
      mma_u8s8(d0, pa[0], b0[0], b0[1]);
      mma_u8s8(d1, pa[0], b1[0], b1[1]);
      mma_u8s8(d0, pa[1], b0[2], b0[3]);
      if (np + 1 < 8) ldsm4(b0, v0 + uint32_t((nt0 + 2) * 8 * tile));
      mma_u8s8(d1, pa[1], b1[2], b1[3]);
      const float2 u0 = *reinterpret_cast<const float2*>(vpeak + nt0 * 8 + vp_off);
      const float2 u1 = *reinterpret_cast<const float2*>(vpeak + nt1 * 8 + vp_off);
      const float bx0 = -k_i2f_bias * u0.x, by0 = -k_i2f_bias * u0.y;
      const float bx1 = -k_i2f_bias * u1.x, by1 = -k_i2f_bias * u1.y;
      o[nt0][0] = fmaf(o[nt0][0], alpha[0], fmaf(s32_to_f32_biased(d0[0]), u0.x, bx0));
      o[nt0][1] = fmaf(o[nt0][1], alpha[0], fmaf(s32_to_f32_biased(d0[1]), u0.y, by0));
      o[nt0][2] = fmaf(o[nt0][2], alpha[1], fmaf(s32_to_f32_biased(d0[2]), u0.x, bx0));
      o[nt0][3] = fmaf(o[nt0][3], alpha[1], fmaf(s32_to_f32_biased(d0[3]), u0.y, by0));
      o[nt1][0] = fmaf(o[nt1][0], alpha[0], fmaf(s32_to_f32_biased(d1[0]), u1.x, bx1));
      o[nt1][1] = fmaf(o[nt1][1], alpha[0], fmaf(s32_to_f32_biased(d1[1]), u1.y, by1));
      o[nt1][2] = fmaf(o[nt1][2], alpha[1], fmaf(s32_to_f32_biased(d1[2]), u1.x, bx1));
      o[nt1][3] = fmaf(o[nt1][3], alpha[1], fmaf(s32_to_f32_biased(d1[3]), u1.y, by1));
    }
  }

  __device__ static void pv_accum_lean(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2], uint32_t v,
                                       const float* vpeak, int lane, const float (&alpha)[2], float (&l)[2],
                                       float (&o)[16][4]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    uint32_t pa0[4], pa1[4];
    pa0[0] = pack_u8(ex2(fmaf(t[0][0], qs[0], r0)), ex2(fmaf(t[0][1], qs[0], r0)),
                     ex2(fmaf(t[1][0], qs[0], r0)), ex2(fmaf(t[1][1], qs[0], r0)));
    pa0[1] = pack_u8(ex2(fmaf(t[0][2], qs[1], r1)), ex2(fmaf(t[0][3], qs[1], r1)),
                     ex2(fmaf(t[1][2], qs[1], r1)), ex2(fmaf(t[1][3], qs[1], r1)));
    pa0[2] = pack_u8(ex2(fmaf(t[2][0], qs[0], r0)), ex2(fmaf(t[2][1], qs[0], r0)),
                     ex2(fmaf(t[3][0], qs[0], r0)), ex2(fmaf(t[3][1], qs[0], r0)));
    pa0[3] = pack_u8(ex2(fmaf(t[2][2], qs[1], r1)), ex2(fmaf(t[2][3], qs[1], r1)),
                     ex2(fmaf(t[3][2], qs[1], r1)), ex2(fmaf(t[3][3], qs[1], r1)));
    pa1[0] = pack_u8(ex2(fmaf(t[4][0], qs[0], r0)), ex2(fmaf(t[4][1], qs[0], r0)),
                     ex2(fmaf(t[5][0], qs[0], r0)), ex2(fmaf(t[5][1], qs[0], r0)));
    pa1[1] = pack_u8(ex2(fmaf(t[4][2], qs[1], r1)), ex2(fmaf(t[4][3], qs[1], r1)),
                     ex2(fmaf(t[5][2], qs[1], r1)), ex2(fmaf(t[5][3], qs[1], r1)));
    pa1[2] = pack_u8(ex2(fmaf(t[6][0], qs[0], r0)), ex2(fmaf(t[6][1], qs[0], r0)),
                     ex2(fmaf(t[7][0], qs[0], r0)), ex2(fmaf(t[7][1], qs[0], r0)));
    pa1[3] = pack_u8(ex2(fmaf(t[6][2], qs[1], r1)), ex2(fmaf(t[6][3], qs[1], r1)),
                     ex2(fmaf(t[7][2], qs[1], r1)), ex2(fmaf(t[7][3], qs[1], r1)));
    unsigned s0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
    unsigned s1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
    s0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, s0));
    s1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, s1));
    l[0] = fmaf(l[0], alpha[0], float(s0));
    l[1] = fmaf(l[1], alpha[1], float(s1));
    const uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1);
    const uint32_t v_hi = v_lo ^ 32u;
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[2], b1[2];
    ldsm2(b0, v_lo);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      int d[4] = {0, 0, 0, 0};
      ldsm2(b1, v_hi + uint32_t(nt * 8 * tile));
      mma_u8s8(d, pa0, b0[0], b0[1]);
      if (nt + 1 < 16) ldsm2(b0, v_lo + uint32_t((nt + 1) * 8 * tile));
      mma_u8s8(d, pa1, b1[0], b1[1]);
      const float2 u = *reinterpret_cast<const float2*>(vpeak + nt * 8 + vp_off);
      o[nt][0] = fmaf(o[nt][0], alpha[0], (s32_to_f32_biased(d[0]) - k_i2f_bias) * u.x);
      o[nt][1] = fmaf(o[nt][1], alpha[0], (s32_to_f32_biased(d[1]) - k_i2f_bias) * u.y);
      o[nt][2] = fmaf(o[nt][2], alpha[1], (s32_to_f32_biased(d[2]) - k_i2f_bias) * u.x);
      o[nt][3] = fmaf(o[nt][3], alpha[1], (s32_to_f32_biased(d[3]) - k_i2f_bias) * u.y);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f / 127.f, 1.f / 127.f); }
};

template <bool PairQk>
__device__ __forceinline__ void scores_and_scale(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4], int lane,
                                                 float (&t)[8][4], float (&top)[2]) {
  const int c = 2 * (lane & 3), r = lane & 7, col = lane >> 3;
  top[0] = top[1] = -3e38f;
  if constexpr (PairQk) {
    uint32_t b0[4], b1[4];
    ldsm4(b0, kt + swizzle_xor8(r, col, head_dim));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      int s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, col, head_dim));
      mma_s8(s0, qa[0], b0[0], b0[1]);
      mma_s8(s1, qa[0], b1[0], b1[1]);
      mma_s8(s0, qa[1], b0[2], b0[3]);
      ldsm4(b0, kt + swizzle_xor8(nt0 * 8 + r, 4 + col, head_dim));
      mma_s8(s1, qa[1], b1[2], b1[3]);
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, 4 + col, head_dim));
      mma_s8(s0, qa[2], b0[0], b0[1]);
      mma_s8(s1, qa[2], b1[0], b1[1]);
      mma_s8(s0, qa[3], b0[2], b0[3]);
      if (np + 1 < 4) ldsm4(b0, kt + swizzle_xor8((nt0 + 2) * 8 + r, col, head_dim));
      mma_s8(s1, qa[3], b1[2], b1[3]);
      const float4 kq0 = *reinterpret_cast<const float4*>(ks + nt0 * 8 + c);
      const float4 kq1 = *reinterpret_cast<const float4*>(ks + nt1 * 8 + c);
      t[nt0][0] = fmaf(s32_to_f32_biased(s0[0]), kq0.x, kq0.y);
      t[nt0][1] = fmaf(s32_to_f32_biased(s0[1]), kq0.z, kq0.w);
      t[nt0][2] = fmaf(s32_to_f32_biased(s0[2]), kq0.x, kq0.y);
      t[nt0][3] = fmaf(s32_to_f32_biased(s0[3]), kq0.z, kq0.w);
      t[nt1][0] = fmaf(s32_to_f32_biased(s1[0]), kq1.x, kq1.y);
      t[nt1][1] = fmaf(s32_to_f32_biased(s1[1]), kq1.z, kq1.w);
      t[nt1][2] = fmaf(s32_to_f32_biased(s1[2]), kq1.x, kq1.y);
      t[nt1][3] = fmaf(s32_to_f32_biased(s1[3]), kq1.z, kq1.w);
      top[0] = fmaxf(top[0], fmaxf(fmaxf(t[nt0][0], t[nt0][1]), fmaxf(t[nt1][0], t[nt1][1])));
      top[1] = fmaxf(top[1], fmaxf(fmaxf(t[nt0][2], t[nt0][3]), fmaxf(t[nt1][2], t[nt1][3])));
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int s[4] = {0, 0, 0, 0};
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b[4];
        ldsm4(b, kt + swizzle_xor8(nt * 8 + r, 4 * kp + col, head_dim));
        mma_s8(s, qa[2 * kp], b[0], b[1]);
        mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
      }
      const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
      t[nt][0] = fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y);
      t[nt][1] = fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w);
      t[nt][2] = fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y);
      t[nt][3] = fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[nt][0], t[nt][1]));
      top[1] = fmaxf(top[1], fmaxf(t[nt][2], t[nt][3]));
    }
  }
}

__device__ __forceinline__ void scores_ex2_pack_f16(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                    const float (&qs)[2], const float (&m)[2], int lane,
                                                    uint32_t (&a)[4][4], float (&sum)[2]) {
  const int c = 2 * (lane & 3);
  const float ref0 = -m[0], ref1 = -m[1];
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    const bool pad0 = (kq.x == 0.f && kq.y < 0.f);
    const bool pad1 = (kq.z == 0.f && kq.w < 0.f);
    const float v0 = pad0 ? 0.f : ex2(fmaf(fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y), qs[0], ref0));
    const float v1 = pad1 ? 0.f : ex2(fmaf(fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w), qs[0], ref0));
    const float v2 = pad0 ? 0.f : ex2(fmaf(fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y), qs[1], ref1));
    const float v3 = pad1 ? 0.f : ex2(fmaf(fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w), qs[1], ref1));
    sum[0] += v0 + v1;
    sum[1] += v2 + v3;
    const int kk = nt >> 1, off = (nt & 1) << 1;
    a[kk][off] = pack_f16(v0, v1);
    a[kk][off + 1] = pack_f16(v2, v3);
  }
}

__device__ __forceinline__ void scores_track_max(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                 int lane) {
  const int c = 2 * (lane & 3);
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y));
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    const float raw_top = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    top[r] = (raw_top <= -1e38f) ? -3e38f : (raw_top * qs[r]);
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) apply_max_rescale(top, up, m, l, o);
}

template <class Pv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<Pv, warps, stages>)) attend_dense(const Params p) {
  using S = Smem<Pv, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  constexpr bool k_fp8 = std::is_same_v<Pv, PvFp8>;
  constexpr bool k_pair = (warps <= 8);
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t base = to_smem(smem);

  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");

  tela::kernels::pdl_wait();

  if constexpr (!k_fp8) {
    const int warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, false>(p, smem, h, row0, warp, lane, gid, qa, qs)) return;
    const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    const char* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * k_bytes;
    const char* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * Pv::v_bytes;
    const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
    const float* vpg = Pv::has_tile_v ? p.ops.v_peak + std::size_t(h) * p.tiles * head_dim : nullptr;
    const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + Pv::v_dst(tid);
    const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
    const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;
    const char* ksrc = kg + start_tile * k_bytes + 16 * tid;
    const char* vsrc = vg + start_tile * Pv::v_bytes + 16 * tid;
    ksg += start_tile * tile;
    if constexpr (Pv::has_tile_v) vpg += start_tile * head_dim;
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const uint32_t st = base + slot * S::stage;
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
      if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
      if constexpr (Pv::has_tile_v)
        if (tid >= 32 && tid < 64)
          cp_async16(base + S::scales + slot * S::per_stage + tile * 8 + 16 * (tid - 32), vpg + 4 * (tid - 32));
      ksrc += step_dir * k_bytes, vsrc += step_dir * Pv::v_bytes, ksg += step_dir * tile;
      if constexpr (Pv::has_tile_v) vpg += step_dir * head_dim;
    };
#pragma unroll
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    float c[2] = {-INFINITY, -INFINITY};
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(next);
      cp_commit();
      next = next + 1 == stages ? 0 : next + 1;
      const uint32_t kt = base + slot * S::stage;
      const unsigned char* scales = smem + S::scales + slot * S::per_stage;
      slot = slot + 1 == stages ? 0 : slot + 1;
      const float2* ks = reinterpret_cast<const float2*>(scales);
      const float* vp = reinterpret_cast<const float*>(scales + tile * 8);
      if constexpr (std::is_same_v<Pv, PvF16>) {
        uint32_t a[4][4];
        float sum[2];
        scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        if (__any_sync(0xffffffffu, !(sum[0] <= Pv::limit && sum[1] <= Pv::limit))) {
          scores_track_max(kt, ks, qa, qs, m, l, o, lane);
          scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        }
        if (__any_sync(0xffffffffu, ((live_q & 1u) && sum[0] > p.pv_eps) || ((live_q & 2u) && sum[1] > p.pv_eps))) {
          l[0] += sum[0];
          l[1] += sum[1];
          Pv::accumulate_packed(a, kt + k_bytes, lane, o);
        }
      } else {
        float t[8][4], top[2];
        scores_and_scale<k_pair>(kt, ks, qa, lane, t, top);
        reduce_top(top, qs);
        if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + p.pv_tau) ||
                                         ((live_q & 2u) && top[1] > m[1] + p.pv_tau)))
          continue;
        float ref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          ref[r] = fmaxf(m[r] - 20.f, top[r]);
          alpha[r] = ex2(c[r] - ref[r]);
          c[r] = ref[r];
          m[r] = fmaxf(m[r], ref[r]);
        }
        if constexpr (k_pair) {
          uint32_t pa[2][4];
          unsigned sum[2];
          PvInt8::pack_softmax(t, qs, ref, pa, sum);
          l[0] = fmaf(l[0], alpha[0], float(sum[0]));
          l[1] = fmaf(l[1], alpha[1], float(sum[1]));
          PvInt8::pv_accum(pa, kt + k_bytes, vp, lane, alpha, o);
        } else {
          PvInt8::pv_accum_lean(t, qs, ref, kt + k_bytes, vp, lane, alpha, l, o);
        }
      }
    }
    cp_wait<0>();
    tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false>(o, l, row0, gid, t4, h, p.rows, p.src.queries, p.out_heads, p.order, p.out,
                                     [&](int d) { return Pv::v_scale2(p.ops, h, d); });
    return;
  }

  int* meta = reinterpret_cast<int*>(smem + S::bytes);
  if (tid == 0) meta[0] = int(blockIdx.x);
  __syncthreads();
  const std::uint64_t pol_kv = tela::l2::policy<tela::l2::Evict::last>();

  while (meta[0] < p.total_tiles) {
    if (tid == 0) {
      std::uint32_t h_u = 0u, qb_u = 0u;
      p.q_blocks_div.divmod(std::uint32_t(meta[0]), h_u, qb_u);
      meta[1] = int(h_u);
      meta[2] = int(qb_u) * block_rows;
    }
    __syncthreads();
    const int h_init = meta[1], warp_init = tid >> 5, row0_init = meta[2] + warp_init * 16;

    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, true>(p, smem, h_init, row0_init, warp_init, lane, lane >> 2, qa, qs)) {
      const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
      if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      continue;
    }
    float m[2] = {qs[0] >= 0.f ? -INFINITY : 1e30f, qs[1] >= 0.f ? -INFINITY : 1e30f};
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    int tile_off = h_init * p.tiles + (p.reverse_kv ? (p.tiles - 1) : 0);
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const std::size_t toff = std::size_t(tile_off);
      const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + toff * k_bytes + 16 * tid;
      const char* vsrc = static_cast<const char*>(p.ops.v) + toff * Pv::v_bytes + 16 * tid;
      const float2* ksg = p.ops.k_scale + toff * tile;
      const uint32_t st = base + slot * S::stage;
      const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim);
      const uint32_t vdst = k_bytes + Pv::v_dst(tid);
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + kdst + 16 * threads * n,
                                                                ksrc + 16 * threads * n, pol_kv);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + vdst + 16 * threads * n,
                                                                vsrc + 16 * threads * n, pol_kv);
      if (tid < tile * 8 / 16)
        tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(base + S::scales + slot * S::per_stage + 16 * tid,
                                                              ksg + 2 * tid, pol_kv);
      tile_off += p.reverse_kv ? -1 : 1;
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }

    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;

    uint32_t o16[16][2];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
    int acc_n = 0;
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      const int cur_slot = (stages == 2) ? (j & 1) : slot;
      const int nxt_slot = (stages == 2) ? (cur_slot ^ 1) : next;
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(nxt_slot);
      cp_commit();
      if constexpr (stages != 2) {
        slot = slot + 1 == stages ? 0 : slot + 1;
        next = next + 1 == stages ? 0 : next + 1;
      }
      const uint32_t kt = base + cur_slot * S::stage;
      const uint32_t ks_s = base + S::scales + cur_slot * S::per_stage;
      detail::process_fp8_tile(kt, ks_s, qa, qs, p.pv_tau, lane, m, l, o, o16, acc_n);
    }
    if (acc_n > 0) flush_f16(o16, o);
    cp_wait<0>();
    const int h_ep = meta[1], row0_ep = meta[2] + (tid >> 5) * 16;
    const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
    if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false, true>(o, l, row0_ep, lane >> 2, lane & 3, h_ep, p.rows, p.src.queries, p.out_heads,
                                           p.order, p.out, [&](int d) { return Pv::v_scale2(p.ops, h_ep, d); });
    if (next_tile < p.total_tiles) __syncthreads();
  }
}

#if defined(TELA_ROCM)

struct RocmDenseSmem {
  union {
    struct {
      alignas(128) std::int8_t k[64][144];     // 9,216 B (36 banks -> 0 bank conflict)
      alignas(16) float2 ks[64];               // 512 B
    } k;
    alignas(128) _Float16 v_t[4][128][24];     // 24,576 B (48 B/行 = 16B 对齐 12 bank，配 d ^ ((d>>3)&3) 读写全 128b 零冲突)
    struct {
      alignas(128) std::int8_t q8[8][16][128]; // 16,384 B
      alignas(16) float qscale[8][16];         // 512 B
    } q;
  };
  alignas(16) std::uint32_t vote[8];           // 32 B: 8-wave LDS block-OR (eliminates 3x global_inv per KV tile)
};

__device__ __forceinline__ int rocm_dense_v_swiz_d(int d) {
  return d ^ ((d >> 3) & 3);
}

extern "C" __device__ float __ocml_native_exp2_f32(float);

__device__ __forceinline__ void rocm_dense_lds_barrier() {
#if defined(__gfx1201__) || defined(__gfx1200__)
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

// Note: single LDS barrier inside; callers must have an intervening block-wide barrier
// between consecutive calls so fast waves cannot overwrite vote[] before slow waves read it.
[[maybe_unused]] __device__ __forceinline__ bool rocm_dense_block_or(std::uint32_t* vote, int warp, int lane, bool pred) {
  const std::uint32_t w_any = __any_sync(0xffffffffu, pred) ? 1u : 0u;
  if (lane == 0) vote[warp] = w_any;
  rocm_dense_lds_barrier();
  const std::uint32_t any =
      (vote[0] | vote[1] | vote[2] | vote[3]) | (vote[4] | vote[5] | vote[6] | vote[7]);
  return any != 0u;
}

__device__ __forceinline__ float rocm_dense_fmax(float a, float b) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  float r;
  asm("v_max_num_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  float r;
  asm("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#else
  return fmaxf(a, b);
#endif
}

#if defined(__gfx1201__) || defined(__gfx1200__)
__global__ void __launch_bounds__(256, 4) attend_dense_rocm_gfx12(const Params p) {
#else
__global__ void __launch_bounds__(256, 3) attend_dense_rocm_gfx12(const Params p) {
#endif
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  __shared__ RocmDenseSmem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int h = blockIdx.y;
  const int row0 = blockIdx.x * 128 + warp * 16;

  // 1. Load & quantize Q into shared memory (reusing KV LDS), then into native v_wmma registers
  bool any_query = false;
  if (p.ops.q) {
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i;
      uint32_t word = 0u;
      float qs_i = -1.f;
      if (r < p.rows) {
        qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
        if (qs_i >= 0.f) {
          any_query = true;
          word = *reinterpret_cast<const uint32_t*>(p.ops.q + (std::size_t(h) * p.rows + r) * head_dim + 4 * lane);
        }
      }
      *reinterpret_cast<uint32_t*>(&sm.q.q8[warp][i][4 * lane]) = word;
      if (lane == 0) sm.q.qscale[warp][i] = qs_i;
    }
  } else {
    for (int i = 0; i < 16; ++i) {
      const int r = row0 + i;
      const int e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (e >= 0 && e < p.src.queries) {
        any_query = true;
        load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
      }
      rotate(x, lane);
      float a = rocm_dense_fmax(rocm_dense_fmax(fabsf(x[0]), fabsf(x[1])), rocm_dense_fmax(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = rocm_dense_fmax(a, __shfl_xor(a, o));
      const float inv = a > 0.f ? 127.f / a : 0.f;
      *reinterpret_cast<uint32_t*>(&sm.q.q8[warp][i][4 * lane]) =
          pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
      if (lane == 0) sm.q.qscale[warp][i] = (e >= 0 && e < p.src.queries) ? a * (scale_log2 / 127.f) : -1.f;
    }
  }
  __syncwarp();

#if defined(__gfx1201__) || defined(__gfx1200__)
  rocm_int2v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const rocm_int2v*>(&sm.q.q8[warp][m_idx][kk * 16 + k_hi * 8]);
  }
#else
  rocm_int4v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const rocm_int4v*>(&sm.q.q8[warp][m_idx][kk * 16]);
  }
#endif
  float q_sc_raw = sm.q.qscale[warp][m_idx];
  const bool live_q = (q_sc_raw >= 0.f);
  const float q_sc = rocm_dense_fmax(q_sc_raw, 0.f);
  if (!rocm_dense_block_or(sm.vote, warp, lane, any_query)) return;

  const std::int8_t* kg = p.ops.k + std::size_t(h) * p.tiles * k_bytes;
  const _Float16* vg = reinterpret_cast<const _Float16*>(p.ops.v) + std::size_t(h) * p.tiles * (tile * head_dim);
  const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;

  const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
  const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;

  rocm_float8 o_acc[8];
#pragma unroll
  for (int dp = 0; dp < 8; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e38f;
  float l_sum = 0.f;

  // 软件流水预取 K[0]（拆成纯标量 VGPR 避免 Clang 将跨循环聚合体压入 Scratch）
  std::uint32_t k0x = 0u, k0y = 0u, k0z = 0u, k0w = 0u;
  std::uint32_t k1x = 0u, k1y = 0u, k1z = 0u, k1w = 0u;
  float ks_x = 0.f, ks_y = 0.f;
  if (p.tiles > 0) {
    const std::int8_t* k0_tile = kg + start_tile * k_bytes;
    const uint4 r0 = *reinterpret_cast<const uint4*>(k0_tile + tid * 16);
    const uint4 r1 = *reinterpret_cast<const uint4*>(k0_tile + (tid + 256) * 16);
    k0x = r0.x; k0y = r0.y; k0z = r0.z; k0w = r0.w;
    k1x = r1.x; k1y = r1.y; k1z = r1.z; k1w = r1.w;
    if (tid < 64) {
      const float2 ks0 = ksg[start_tile * tile + tid];
      ks_x = ks0.x; ks_y = ks0.y;
    }
  }

  for (int t_idx = 0; t_idx < p.tiles; ++t_idx) {
    const std::ptrdiff_t tile_id = start_tile + t_idx * step_dir;
    const _Float16* v_tile = vg + tile_id * (tile * head_dim);

    // 阶段 A：将已预取的 K[t] 写入 0-bank-conflict sm.k
    {
      const int i0 = tid, i1 = tid + 256;
      *reinterpret_cast<uint4*>(&sm.k.k[i0 >> 3][(i0 & 7) << 4]) = make_uint4(k0x, k0y, k0z, k0w);
      *reinterpret_cast<uint4*>(&sm.k.k[i1 >> 3][(i1 & 7) << 4]) = make_uint4(k1x, k1y, k1z, k1w);
    }
    if (tid < 64) sm.k.ks[tid] = make_float2(ks_x, ks_y);
    rocm_dense_lds_barrier();

    // 阶段 B：QK^T 4 路独立累加器 + 4 路双缓冲 LDS 预取（去掉硬 sched_barrier 让编译器重叠 LDS 读与 WMMA）
    rocm_float8 sc0, sc1, sc2, sc3;
    float tile_max = -1e38f;
#if defined(__gfx1201__) || defined(__gfx1200__)
    rocm_int8v a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0}, a2 = {0,0,0,0,0,0,0,0}, a3 = {0,0,0,0,0,0,0,0};
    rocm_int2v kb0 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[0 * 16 + m_idx][k_hi * 8]);
    rocm_int2v kb1 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[1 * 16 + m_idx][k_hi * 8]);
    rocm_int2v kb2 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[2 * 16 + m_idx][k_hi * 8]);
    rocm_int2v kb3 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[3 * 16 + m_idx][k_hi * 8]);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      rocm_int2v n0, n1, n2, n3;
      if (kk + 1 < 8) {
        n0 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[0 * 16 + m_idx][(kk + 1) * 16 + k_hi * 8]);
        n1 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[1 * 16 + m_idx][(kk + 1) * 16 + k_hi * 8]);
        n2 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[2 * 16 + m_idx][(kk + 1) * 16 + k_hi * 8]);
        n3 = *reinterpret_cast<const rocm_int2v*>(&sm.k.k[3 * 16 + m_idx][(kk + 1) * 16 + k_hi * 8]);
      }
      __builtin_amdgcn_sched_barrier(0);
      a0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb0, true, q_reg[kk], a0, false);
      a1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb1, true, q_reg[kk], a1, false);
      a2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb2, true, q_reg[kk], a2, false);
      a3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb3, true, q_reg[kk], a3, false);
      __builtin_amdgcn_sched_barrier(0);
      if (kk + 1 < 8) { kb0 = n0; kb1 = n1; kb2 = n2; kb3 = n3; }
    }
    // prepare_dense and dense_pad_last_tile_kernel only pad the physical last KV tile.
    // A valid zero key has bias -0.f and must participate even when q_sc is zero.
    auto score_tile = [&]<bool CheckPadding>() {
      float tm0 = -1e38f, tm1 = -1e38f, tm2 = -1e38f, tm3 = -1e38f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 k0s = sm.k.ks[0 * 16 + k_hi * 8 + i];
        const float2 k1s = sm.k.ks[1 * 16 + k_hi * 8 + i];
        const float2 k2s = sm.k.ks[2 * 16 + k_hi * 8 + i];
        const float2 k3s = sm.k.ks[3 * 16 + k_hi * 8 + i];
        sc0[i] = (CheckPadding && k0s.x == 0.f && k0s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a0[i]) + 0x4B400000u)), k0s.x, k0s.y) * q_sc; tm0 = rocm_dense_fmax(tm0, sc0[i]);
        sc1[i] = (CheckPadding && k1s.x == 0.f && k1s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a1[i]) + 0x4B400000u)), k1s.x, k1s.y) * q_sc; tm1 = rocm_dense_fmax(tm1, sc1[i]);
        sc2[i] = (CheckPadding && k2s.x == 0.f && k2s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a2[i]) + 0x4B400000u)), k2s.x, k2s.y) * q_sc; tm2 = rocm_dense_fmax(tm2, sc2[i]);
        sc3[i] = (CheckPadding && k3s.x == 0.f && k3s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a3[i]) + 0x4B400000u)), k3s.x, k3s.y) * q_sc; tm3 = rocm_dense_fmax(tm3, sc3[i]);
      }
      tile_max = rocm_dense_fmax(rocm_dense_fmax(tm0, tm1), rocm_dense_fmax(tm2, tm3));
    };
    if (tile_id + 1 == p.tiles) {
      score_tile.template operator()<true>();
    } else {
      score_tile.template operator()<false>();
    }
#else
    rocm_int8v a0 = {0,0,0,0,0,0,0,0}, a1 = {0,0,0,0,0,0,0,0}, a2 = {0,0,0,0,0,0,0,0}, a3 = {0,0,0,0,0,0,0,0};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const rocm_int4v kb0 = *reinterpret_cast<const rocm_int4v*>(&sm.k.k[0 * 16 + m_idx][kk * 16]);
      const rocm_int4v kb1 = *reinterpret_cast<const rocm_int4v*>(&sm.k.k[1 * 16 + m_idx][kk * 16]);
      a0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb0, true, q_reg[kk], a0, false);
      a1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb1, true, q_reg[kk], a1, false);
      const rocm_int4v kb2 = *reinterpret_cast<const rocm_int4v*>(&sm.k.k[2 * 16 + m_idx][kk * 16]);
      const rocm_int4v kb3 = *reinterpret_cast<const rocm_int4v*>(&sm.k.k[3 * 16 + m_idx][kk * 16]);
      a2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb2, true, q_reg[kk], a2, false);
      a3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb3, true, q_reg[kk], a3, false);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 k0s = sm.k.ks[0 * 16 + 2 * i + k_hi];
      const float2 k1s = sm.k.ks[1 * 16 + 2 * i + k_hi];
      const float2 k2s = sm.k.ks[2 * 16 + 2 * i + k_hi];
      const float2 k3s = sm.k.ks[3 * 16 + 2 * i + k_hi];
      sc0[i] = (k0s.x == 0.f && k0s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a0[i]) + 0x4B400000u)), k0s.x, k0s.y) * q_sc; tile_max = rocm_dense_fmax(tile_max, sc0[i]);
      sc1[i] = (k1s.x == 0.f && k1s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a1[i]) + 0x4B400000u)), k1s.x, k1s.y) * q_sc; tile_max = rocm_dense_fmax(tile_max, sc1[i]);
      sc2[i] = (k2s.x == 0.f && k2s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a2[i]) + 0x4B400000u)), k2s.x, k2s.y) * q_sc; tile_max = rocm_dense_fmax(tile_max, sc2[i]);
      sc3[i] = (k3s.x == 0.f && k3s.y < 0.f) ? -3e38f : fmaf(__int_as_float(int(unsigned(a3[i]) + 0x4B400000u)), k3s.x, k3s.y) * q_sc; tile_max = rocm_dense_fmax(tile_max, sc3[i]);
    }
#endif
    tile_max = rocm_dense_fmax(tile_max, __shfl_xor(tile_max, 16));

    const std::ptrdiff_t next_id = (t_idx + 1 < p.tiles) ? (tile_id + step_dir) : tile_id;
    const std::int8_t* k_next = kg + next_id * k_bytes;

    const bool active_row = live_q && (tile_max > m_max + p.pv_tau);
    const bool block_active = rocm_dense_block_or(sm.vote, warp, lane, active_row);  // 兼任 K->V 切换屏障，零 global_inv！
    if (block_active) {
      // 阶段 C：先算 p0..p3 释放 sc0..sc3（32 VGPRs），再读 V[t] 并寄存器转置 4x128b 写入 sm.v_t
      const bool warp_active = __any_sync(0xffffffffu, active_row);
      rocm_half8 p0{}, p1{}, p2{}, p3{};
      if (warp_active) {
        if (tile_max > m_max) {
          const float alpha = (m_max > -1e30f) ? __ocml_native_exp2_f32(m_max - tile_max) : 0.f;
          m_max = tile_max;
          l_sum *= alpha;
#pragma unroll
          for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
          }
        }
        auto make_pf = [&](const rocm_float8& sc, float& ts) -> rocm_half8 {
          const float w0 = __ocml_native_exp2_f32(sc[0] - m_max), w1 = __ocml_native_exp2_f32(sc[1] - m_max);
          const float w2 = __ocml_native_exp2_f32(sc[2] - m_max), w3 = __ocml_native_exp2_f32(sc[3] - m_max);
          const float w4 = __ocml_native_exp2_f32(sc[4] - m_max), w5 = __ocml_native_exp2_f32(sc[5] - m_max);
          const float w6 = __ocml_native_exp2_f32(sc[6] - m_max), w7 = __ocml_native_exp2_f32(sc[7] - m_max);
          ts += ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7));
          // 硬件 v_cvt_pkrtz_f16_f32 一次打包 2 个 FP16，消除 64 条 v_cmp_u_f32 与标量分支
          const auto h0 = __builtin_amdgcn_cvt_pkrtz(w0, w1);
          const auto h1 = __builtin_amdgcn_cvt_pkrtz(w2, w3);
          const auto h2 = __builtin_amdgcn_cvt_pkrtz(w4, w5);
          const auto h3 = __builtin_amdgcn_cvt_pkrtz(w6, w7);
          const uint4 packed = make_uint4(*reinterpret_cast<const std::uint32_t*>(&h0),
                                          *reinterpret_cast<const std::uint32_t*>(&h1),
                                          *reinterpret_cast<const std::uint32_t*>(&h2),
                                          *reinterpret_cast<const std::uint32_t*>(&h3));
          return *reinterpret_cast<const rocm_half8*>(&packed);
        };
        float tile_sum = 0.f;
        p0 = make_pf(sc0, tile_sum);
        p1 = make_pf(sc1, tile_sum);
        p2 = make_pf(sc2, tile_sum);
        p3 = make_pf(sc3, tile_sum);
        tile_sum += __shfl_xor(tile_sum, 16);
        l_sum += tile_sum;
      }

      // 此时 sc0..sc3 已全部释放，再加载 V[t] 8x uint2（256B 满合并）并逐条打包 128b 写入 sm.v_t
      const int nt_v = warp >> 1;
      const int k_base = (warp & 1) << 3;
      const int vr_base = warp << 3;
      const int d_base = lane << 2;
      uint2 vr_raw[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        vr_raw[r] = *reinterpret_cast<const uint2*>(v_tile + (vr_base + r) * head_dim + d_base);
      }
      auto pack_lo16 = [](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
        return (a & 0xFFFFu) | (b << 16);
      };
      auto pack_hi16 = [](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
      *reinterpret_cast<uint4*>(&sm.v_t[nt_v][rocm_dense_v_swiz_d(d_base + 0)][k_base]) =
          make_uint4(pack_lo16(vr_raw[0].x, vr_raw[1].x), pack_lo16(vr_raw[2].x, vr_raw[3].x),
                     pack_lo16(vr_raw[4].x, vr_raw[5].x), pack_lo16(vr_raw[6].x, vr_raw[7].x));
      *reinterpret_cast<uint4*>(&sm.v_t[nt_v][rocm_dense_v_swiz_d(d_base + 1)][k_base]) =
          make_uint4(pack_hi16(vr_raw[0].x, vr_raw[1].x), pack_hi16(vr_raw[2].x, vr_raw[3].x),
                     pack_hi16(vr_raw[4].x, vr_raw[5].x), pack_hi16(vr_raw[6].x, vr_raw[7].x));
      *reinterpret_cast<uint4*>(&sm.v_t[nt_v][rocm_dense_v_swiz_d(d_base + 2)][k_base]) =
          make_uint4(pack_lo16(vr_raw[0].y, vr_raw[1].y), pack_lo16(vr_raw[2].y, vr_raw[3].y),
                     pack_lo16(vr_raw[4].y, vr_raw[5].y), pack_lo16(vr_raw[6].y, vr_raw[7].y));
      *reinterpret_cast<uint4*>(&sm.v_t[nt_v][rocm_dense_v_swiz_d(d_base + 3)][k_base]) =
          make_uint4(pack_hi16(vr_raw[0].y, vr_raw[1].y), pack_hi16(vr_raw[2].y, vr_raw[3].y),
                     pack_hi16(vr_raw[4].y, vr_raw[5].y), pack_hi16(vr_raw[6].y, vr_raw[7].y));
      rocm_dense_lds_barrier();

      // 此时 vr_raw 已全部落盘 LDS 并释放 16 VGPRs，提前发射 K[t+1] 预取与下方 32 条 PV WMMA 交错隐藏访存延迟
      {
        const uint4 r0 = *reinterpret_cast<const uint4*>(k_next + tid * 16);
        const uint4 r1 = *reinterpret_cast<const uint4*>(k_next + (tid + 256) * 16);
        k0x = r0.x; k0y = r0.y; k0z = r0.z; k0w = r0.w;
        k1x = r1.x; k1y = r1.y; k1z = r1.z; k1w = r1.w;
        if (tid < 64) {
          const float2 ks1 = ksg[next_id * tile + tid];
          ks_x = ks1.x; ks_y = ks1.y;
        }
      }

      if (warp_active) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        // Carry two V fragments across nt boundaries, preserving PV accumulation order.
        auto read_v = [&](int idx) {
          const int d = rocm_dense_v_swiz_d((idx % 8) * 16 + m_idx);
          return *reinterpret_cast<const rocm_half8*>(&sm.v_t[idx / 8][d][k_hi * 8]);
        };
        rocm_half8 vb0 = read_v(0), vb1 = read_v(1);
#pragma unroll
        for (int idx = 0; idx < 32; idx += 2) {
          const int dp = idx % 8;
          const rocm_half8 pf = idx < 8 ? p0 : idx < 16 ? p1 : idx < 24 ? p2 : p3;
          rocm_half8 n0, n1;
          if (idx + 2 < 32) {
            n0 = read_v(idx + 2);
            n1 = read_v(idx + 3);
          }
          __builtin_amdgcn_sched_barrier(0);
          o_acc[dp] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb0, pf, o_acc[dp]);
          o_acc[dp + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb1, pf, o_acc[dp + 1]);
          __builtin_amdgcn_sched_barrier(0);
          if (idx + 2 < 32) { vb0 = n0; vb1 = n1; }
        }
#else
        auto do_pv11 = [&](int nt, const rocm_half8& w_loc) {
          std::uint32_t loc_u[4], peer_u[4];
          *reinterpret_cast<uint4*>(loc_u) = *reinterpret_cast<const uint4*>(&w_loc);
#pragma unroll
          for (int j = 0; j < 4; ++j) peer_u[j] = __shfl_xor(loc_u[j], 16);
          const rocm_half8 w_peer = *reinterpret_cast<const rocm_half8*>(peer_u);
          rocm_half16 pf16;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            pf16[2 * i] = k_hi ? w_peer[i] : w_loc[i];
            pf16[2 * i + 1] = k_hi ? w_loc[i] : w_peer[i];
          }
#pragma unroll
          for (int dp = 0; dp < 8; ++dp) {
            const rocm_half16 vb = *reinterpret_cast<const rocm_half16*>(&sm.v_t[nt][rocm_dense_v_swiz_d(dp * 16 + m_idx)][0]);
            __builtin_amdgcn_sched_barrier(0);
            o_acc[dp] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vb, pf16, o_acc[dp]);
            __builtin_amdgcn_sched_barrier(0);
          }
        };
        do_pv11(0, p0); do_pv11(1, p1); do_pv11(2, p2); do_pv11(3, p3);
#endif
      }
      rocm_dense_lds_barrier();
    } else {
      const uint4 r0 = *reinterpret_cast<const uint4*>(k_next + tid * 16);
      const uint4 r1 = *reinterpret_cast<const uint4*>(k_next + (tid + 256) * 16);
      k0x = r0.x; k0y = r0.y; k0z = r0.z; k0w = r0.w;
      k1x = r1.x; k1y = r1.y; k1z = r1.z; k1w = r1.w;
      if (tid < 64) {
        const float2 ks1 = ksg[next_id * tile + tid];
        ks_x = ks1.x; ks_y = ks1.y;
      }
    }
  }

  // Write output (128-bit vectorized bf16x8 stores)
  const int r = row0 + m_idx;
  if (r < p.rows && live_q) {
    const int e = p.order ? p.order[std::size_t(h) * p.rows + r] : r;
    if (e >= 0 && e < p.src.queries) {
      const float inv_l = l_sum > 0.f ? (1.f / l_sum) : 0.f;
      __nv_bfloat16* dst = p.out + (std::size_t(e) * p.out_heads + h) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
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
  }
#else
  (void)p;
#endif
}

int rocm_arch_gen_for_device() {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 0;
  static std::atomic<int> arch_gen[64]{};
  int gen = arch_gen[dev].load(std::memory_order_relaxed);
  if (gen == 0) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
      if (prop.major == 12 || std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) gen = 12;
      else if (prop.major == 11 || std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) gen = 11;
      else gen = -1;
    } else {
      gen = -1;
    }
    arch_gen[dev].store(gen, std::memory_order_relaxed);
  }
  return gen;
}

bool is_rdna34_device() {
  const int gen = rocm_arch_gen_for_device();
  return gen == 12 || gen == 11;
}

bool is_rdna4_device() {
  return rocm_arch_gen_for_device() == 12;
}

struct RocmBf16Smem {
  union {
    alignas(128) short q[4][16][128];  // 16 KiB: warps 0..3 then warps 4..7
    alignas(128) uint4 kv[1024];       // 16 KiB: K [64][16] or V_t [128][8] (8-way XOR swizzled)
  };
};

__device__ __forceinline__ short f32_to_bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const short*>(&b);
}

#if !(defined(__gfx1201__) || defined(__gfx1200__))
__device__ __forceinline__ rocm_bf16_16 join_bf16_16(uint4 lo, uint4 hi) {
  uint4 pair[2] = {lo, hi};
  return *reinterpret_cast<const rocm_bf16_16*>(pair);
}
#endif

__global__ void __launch_bounds__(256, 2)
prepare_dense_bf16_rocm(Source src, const std::int32_t* __restrict__ order, int kv_rows, int tiles, int /*heads*/,
                        short* __restrict__ k_out, short* __restrict__ vt_out) {
  // 16 KiB 8-way XOR swizzled V^T staging: eliminates 32-way LDS bank conflicts and cuts stores 8x (32x16b -> 4x128b)
  alignas(128) __shared__ uint4 sv_t[128][8];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int k_base = t_idx * tile;
  const std::size_t tile_elems = std::size_t(tile) * head_dim;
  const std::size_t tile_off = (std::size_t(h) * tiles + t_idx) * tile_elems;
  const long long v_stride = kv_stride_of(src);

  short* k_dst = k_out + tile_off;
  uint2 vr[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int kr = warp * 8 + j;
    const int r_k = k_base + kr;
    const int e_k = (r_k < kv_rows) ? (order ? order[std::size_t(h) * kv_rows + r_k] : r_k) : -1;
    const bool valid_k = (e_k >= 0 && e_k < kv_rows);
    float kx[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 v_raw = make_uint2(0u, 0u);
    if (valid_k) {
      load_head_row(src.k, src.k_norm, src, e_k, h, lane, kx);
      v_raw = *reinterpret_cast<const uint2*>(src.v + std::size_t(e_k) * std::size_t(v_stride) +
                                              std::size_t(h) * src.head_stride + 4 * lane);
    }
    *reinterpret_cast<uint2*>(k_dst + kr * head_dim + 4 * lane) = pack_bf16x4(kx);
    vr[j] = v_raw;
  }

  auto pack_lo16 = [](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
    return (a & 0xFFFFu) | (b << 16);
  };
  auto pack_hi16 = [](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
    return (a >> 16) | (b & 0xFFFF0000u);
  };
  const int d0 = 4 * lane;
  sv_t[d0 + 0][warp ^ ((d0 + 0) & 7)] =
      make_uint4(pack_lo16(vr[0].x, vr[1].x), pack_lo16(vr[2].x, vr[3].x),
                 pack_lo16(vr[4].x, vr[5].x), pack_lo16(vr[6].x, vr[7].x));
  sv_t[d0 + 1][warp ^ ((d0 + 1) & 7)] =
      make_uint4(pack_hi16(vr[0].x, vr[1].x), pack_hi16(vr[2].x, vr[3].x),
                 pack_hi16(vr[4].x, vr[5].x), pack_hi16(vr[6].x, vr[7].x));
  sv_t[d0 + 2][warp ^ ((d0 + 2) & 7)] =
      make_uint4(pack_lo16(vr[0].y, vr[1].y), pack_lo16(vr[2].y, vr[3].y),
                 pack_lo16(vr[4].y, vr[5].y), pack_lo16(vr[6].y, vr[7].y));
  sv_t[d0 + 3][warp ^ ((d0 + 3) & 7)] =
      make_uint4(pack_hi16(vr[0].y, vr[1].y), pack_hi16(vr[2].y, vr[3].y),
                 pack_hi16(vr[4].y, vr[5].y), pack_hi16(vr[6].y, vr[7].y));
  rocm_dense_lds_barrier();

  // Coalesced 128-bit store of pre-transposed V tile [128][64] (16 KiB = 1024 uint4, 4 per thread)
  uint4* vt_dst = reinterpret_cast<uint4*>(vt_out + tile_off);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * 256;
    const int d = idx >> 3;
    const int c = (idx & 7) ^ (d & 7);
    vt_dst[idx] = sv_t[d][c];
  }
}

#if defined(__gfx1201__) || defined(__gfx1200__)
__global__ void __launch_bounds__(256, 3)
#else
__global__ void __launch_bounds__(256, 2)
#endif
attend_dense_bf16_rocm(Source src, const std::int32_t* __restrict__ order, int q_rows, int kv_rows, int tiles,
                       int /*heads*/, int out_heads, const short* __restrict__ k_in, const short* __restrict__ vt_in,
                       __nv_bfloat16* __restrict__ out) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  __shared__ RocmBf16Smem sm;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int h = blockIdx.y;
  const int row0 = blockIdx.x * 128 + warp * 16;

  // 1. Load Q in two 4-warp halves into 16 KiB LDS (halves total LDS footprint to 16 KiB, no code bloat)
  bool any_query = false;
#if defined(__gfx1201__) || defined(__gfx1200__)
  rocm_bf16_8 q_reg[8];
#else
  rocm_bf16_16 q_reg[8];
#endif
  for (int half = 0; half < 2; ++half) {
    if ((warp >> 2) == half) {
      const int w = warp & 3;
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i;
        const int e = (r < q_rows) ? (order ? order[std::size_t(h) * q_rows + r] : r) : -1;
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (e >= 0 && e < src.queries) {
          any_query = true;
          load_head_row(src.q, src.q_norm, src, e, h, lane, x);
        }
        *reinterpret_cast<uint2*>(&sm.q[w][i][4 * lane]) = pack_bf16x4(x);
      }
      __syncwarp();
#if defined(__gfx1201__) || defined(__gfx1200__)
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        q_reg[kk] = *reinterpret_cast<const rocm_bf16_8*>(&sm.q[w][m_idx][kk * 16 + k_hi * 8]);
#else
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        q_reg[kk] = *reinterpret_cast<const rocm_bf16_16*>(&sm.q[w][m_idx][kk * 16]);
#endif
    }
    if (half == 0) rocm_dense_lds_barrier();
  }
  const int q_r = row0 + m_idx;
  const int q_e = (q_r < q_rows) ? (order ? order[std::size_t(h) * q_rows + q_r] : q_r) : -1;
  const bool live_q = (q_e >= 0 && q_e < src.queries);
  if (!__syncthreads_or(any_query)) return;

  rocm_float8 o_acc[8];
#pragma unroll
  for (int dp = 0; dp < 8; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e38f;
  float l_sum = 0.f;

  const std::size_t tile_elems = std::size_t(tile) * head_dim;
  const short* k_head = k_in + std::size_t(h) * tiles * tile_elems;
  const short* vt_head = vt_in + std::size_t(h) * tiles * tile_elems;
  const int swz_m = m_idx & 7;

  // Software-pipelined prefetch: issue K[0] global load before loop
  uint4 k_reg[4];
  if (tiles > 0) {
    const uint4* k0 = reinterpret_cast<const uint4*>(k_head);
#pragma unroll
    for (int i = 0; i < 4; ++i) k_reg[i] = k0[tid + i * 256];
  }

  for (int t_idx = 0; t_idx < tiles; ++t_idx) {
    // Store K[t] into 16 KiB LDS with 8-way XOR swizzle (zero bank conflict)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int kr = idx >> 4;
      const int c = (idx & 15) ^ (kr & 7);
      sm.kv[kr * 16 + c] = k_reg[i];
    }
    // Issue V_t[t] global prefetch immediately; rocm_dense_lds_barrier only waits on LDS dscnt,
    // keeping in-flight global HBM loads overlapped with the 32 QK^T WMMA instructions!
    uint4 v_reg[4];
    const uint4* vt_src_u4 = reinterpret_cast<const uint4*>(vt_head + std::size_t(t_idx) * tile_elems);
#pragma unroll
    for (int i = 0; i < 4; ++i) v_reg[i] = vt_src_u4[tid + i * 256];
    rocm_dense_lds_barrier();

    // QK^T: 4 independent accumulators + 4-way double-buffered LDS prefetch -> back-to-back v_wmma
    const bool is_last = (t_idx == tiles - 1);
    const int k_base = t_idx * tile;
    rocm_float8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if defined(__gfx1201__) || defined(__gfx1200__)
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
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int c0 = (kk * 2) ^ swz_m;
      const int c1 = (kk * 2 + 1) ^ swz_m;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int k_row_off = ((g * 2 + j) * 16 + m_idx) * 16;
          lo[j] = sm.kv[k_row_off + c0];
          hi[j] = sm.kv[k_row_off + c1];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[g * 2 + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              join_bf16_16(lo[j], hi[j]), q_reg[kk], acc[g * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif

    // Online softmax in-place on acc[4] (eliminates separate scores[4][8] scratch spill)
    float tile_max = -1e38f;
    if (!is_last) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = acc[nt][i] * scale_log2;
          acc[nt][i] = s;
          tile_max = rocm_dense_fmax(tile_max, s);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int k_col = kGfx12 ? (nt * 16 + k_hi * 8 + i) : (nt * 16 + 2 * i + k_hi);
          const float s = (k_base + k_col < kv_rows) ? (acc[nt][i] * scale_log2) : -1e38f;
          acc[nt][i] = s;
          tile_max = rocm_dense_fmax(tile_max, s);
        }
      }
    }
    tile_max = rocm_dense_fmax(tile_max, __shfl_xor(tile_max, 16));

    if (tile_max > m_max) {
      const float alpha = (m_max > -1e30f) ? __ocml_native_exp2_f32(m_max - tile_max) : 0.f;
      m_max = tile_max;
      l_sum *= alpha;
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }

#if defined(__gfx1201__) || defined(__gfx1200__)
    rocm_bf16_8 p_bf16[4];
    float tile_sum = 0.f;
    if (!is_last) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        __nv_bfloat162 pk4[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float w0 = __ocml_native_exp2_f32(acc[nt][2 * p] - m_max);
          const float w1 = __ocml_native_exp2_f32(acc[nt][2 * p + 1] - m_max);
          tile_sum += w0 + w1;
          pk4[p] = __floats2bfloat162_rn(w0, w1);
        }
        p_bf16[nt] = *reinterpret_cast<const rocm_bf16_8*>(pk4);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        __nv_bfloat162 pk4[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float w0 = (acc[nt][2 * p] > -1e30f) ? __ocml_native_exp2_f32(acc[nt][2 * p] - m_max) : 0.f;
          const float w1 = (acc[nt][2 * p + 1] > -1e30f) ? __ocml_native_exp2_f32(acc[nt][2 * p + 1] - m_max) : 0.f;
          tile_sum += w0 + w1;
          pk4[p] = __floats2bfloat162_rn(w0, w1);
        }
        p_bf16[nt] = *reinterpret_cast<const rocm_bf16_8*>(pk4);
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
        const float w = (acc[nt][i] > -1e30f) ? __ocml_native_exp2_f32(acc[nt][i] - m_max) : 0.f;
        w_loc[i] = f32_to_bf16_bits(w);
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
    rocm_dense_lds_barrier();

    // Reuse the same 16 KiB LDS for V_t[t] with 8-way XOR swizzle (zero bank conflict)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int d = idx >> 3;
      const int c = (idx & 7) ^ (d & 7);
      sm.kv[d * 8 + c] = v_reg[i];
    }
    // Issue K[t+1] global prefetch immediately so it overlaps with 32 PV WMMA instructions
    if (!is_last) {
      const uint4* kn_src_u4 = reinterpret_cast<const uint4*>(k_head + std::size_t(t_idx + 1) * tile_elems);
#pragma unroll
      for (int i = 0; i < 4; ++i) k_reg[i] = kn_src_u4[tid + i * 256];
    }
    rocm_dense_lds_barrier();

    // PV: 4-way double-buffered LDS prefetch + back-to-back v_wmma (zero s_wait_dscnt(0) stalls)
#if defined(__gfx1201__) || defined(__gfx1200__)
    uint4 vb_cur[4], vb_nxt[4];
    {
      const int c0 = (0 * 2 + k_hi) ^ swz_m;
#pragma unroll
      for (int j = 0; j < 4; ++j) vb_cur[j] = sm.kv[(j * 16 + m_idx) * 8 + c0];
    }
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int nt = step >> 1;
      const int dp0 = (step & 1) * 4;
      if (step + 1 < 8) {
        const int n_nt = (step + 1) >> 1;
        const int n_dp0 = ((step + 1) & 1) * 4;
        const int c_n = (n_nt * 2 + k_hi) ^ swz_m;
#pragma unroll
        for (int j = 0; j < 4; ++j) vb_nxt[j] = sm.kv[((n_dp0 + j) * 16 + m_idx) * 8 + c_n];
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
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = (nt * 2) ^ swz_m;
      const int c1 = (nt * 2 + 1) ^ swz_m;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int d_off = ((g * 2 + j) * 16 + m_idx) * 8;
          lo[j] = sm.kv[d_off + c0];
          hi[j] = sm.kv[d_off + c1];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          o_acc[g * 2 + j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
              join_bf16_16(lo[j], hi[j]), p_bf16[nt], o_acc[g * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
    if (!is_last) rocm_dense_lds_barrier();
  }

  if (live_q) {
    const float inv_l = l_sum > 0.f ? (1.f / l_sum) : 0.f;
    __nv_bfloat16* dst = out + (std::size_t(q_e) * out_heads + h) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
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
  (void)src; (void)order; (void)q_rows; (void)kv_rows; (void)tiles; (void)out_heads; (void)k_in; (void)vt_in; (void)out;
#endif
}

#endif

template <class Pv, int warps, int stages>
void launch(Params p, cudaStream_t stream) {
  if constexpr (std::is_same_v<Pv, PvFp8> && warps == 4 && stages == 2) {
    if (tela::kernels::device_has_fp4() && detail::try_launch_dense_fp8_tma_120a(p, stream)) return;
  }
  constexpr int bytes = Smem<Pv, stages>::total_bytes;
  configure_smem<attend_dense<Pv, warps, stages>>(bytes);
  p.q_blocks = div_up(p.rows, warps * 16);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return;
  if constexpr (!std::is_same_v<Pv, PvFp8>) {
    const dim3 grid(std::uint32_t(p.q_blocks), std::uint32_t(p.heads));
    CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                         tela::kernels::device_supports_pdl(), p));
    return;
  }
  const int max_ctas = tela::kernels::device_sm_count() * min_ctas<Pv, warps, stages>;
  dim3 grid(std::uint32_t(p.total_tiles));
  if (p.ops.k_sum != nullptr && p.total_tiles > max_ctas) {
    p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
    CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
    grid = dim3(std::uint32_t(max_ctas));
  } else {
    p.tile_counter = nullptr;
  }
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                       tela::kernels::device_supports_pdl(), p));
}

}

#if !defined(TELA_HAVE_SM120_ARCH)
Shape pick_fp4_shape_120a(const Device&, Fp4PvMode) { return Shape{8, 3}; }
void prepare_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Fp4PvMode, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void run_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, Fp4PvMode,
                        __nv_bfloat16*, cudaStream_t, int, int) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void repack_dense_int8_to_fp4_120a(const DenseOperands&, int, int, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
#endif

Shape pick_shape(Path path, const Device& device) {
  switch (path) {
    case Path::mma_int8_f16:
      return device.smem_per_sm >= Smem<PvF16, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp8:
      if (device.smem_per_sm >= 2 * (Smem<PvFp8, 2>::total_bytes + 1024)) return Shape{4, 2};
      return device.smem_per_sm >= Smem<PvFp8, 3>::total_bytes + 1024 ? Shape{8, 3} : Shape{4, 2};
    case Path::mma_int8:
      return device.smem_per_sm >= Smem<PvInt8, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp4:
      return pick_fp4_shape_120a(device, k_default_fp4_pv_mode);
  }
  return Shape{8, 3};
}

template <class Pv>
void dispatch(const Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42:
      if constexpr (!std::is_same_v<Pv, PvF16>) return launch<Pv, 4, 2>(p, stream);
      break;
    case 43: return launch<Pv, 4, 3>(p, stream);
    case 82: return launch<Pv, 8, 2>(p, stream);
    case 83: return launch<Pv, 8, 3>(p, stream);
    case 122:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 2>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
    case 123:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 3>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
  }
  throw std::runtime_error("dense attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads, int kv_rows) {
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  auto make_params = [&](float pv_tau) {
    const float pv_eps = pv_tau > -120.f ? std::exp2(pv_tau) : 0.f;
    return Params{src, order, ops, rows, div_up(eff_kv, tile), heads, eff_out_heads, out, pv_tau, pv_eps, true,
                  nullptr, 0, 0, {}};
  };
  switch (path) {
    case Path::mma_int8_f16: {
#if defined(TELA_ROCM)
      if (is_rdna34_device()) {
        const Params p = make_params(PvF16::pv_tau);
        const dim3 grid((p.rows + 127) / 128, p.heads);
        attend_dense_rocm_gfx12<<<grid, 256, 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
#endif
      return dispatch<PvF16>(make_params(PvF16::pv_tau), shape, stream);
    }
    case Path::mma_fp8: return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, stream);
    case Path::mma_int8: return dispatch<PvInt8>(make_params(PvInt8::pv_tau), shape, stream);
    case Path::mma_fp4:
      return run_dense_fp4_120a(src, order, rows, heads, ops, shape, k_default_fp4_pv_mode, out, stream, eff_out_heads,
                                eff_kv);
  }
}

#if defined(TELA_ROCM)
bool rocm_bf16_attn_enabled() {
  static const int env_mode = []() {
    const char* env = std::getenv("TELA_ATTN_BF16");
    if (!env || env[0] == '\0') return -1;  // RDNA4 (gfx1201/gfx1200) 默认开启，RDNA3 默认走 INT8/FP16 路径
    if (env[0] == '0' || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return 0;
    return 1;
  }();
  if (env_mode == 0) return false;
  if (env_mode == 1) return is_rdna34_device();
  return is_rdna4_device();
}

std::size_t rocm_bf16_dense_bytes(int kv_rows, int heads) {
  const std::size_t tiles = div_up(kv_rows, tile);
  const std::size_t rows_p = tiles * tile;
  const std::size_t kv_bytes = round_up(std::size_t(heads) * rows_p * head_dim * sizeof(short), std::size_t(256));
  return kv_bytes * 2;
}

void run_dense_bf16_rocm(const Source& src, const std::int32_t* order, int q_rows, int kv_rows, int heads,
                         void* workspace, std::size_t ws_bytes, __nv_bfloat16* out, cudaStream_t stream,
                         int out_heads) {
  const int eff_kv = kv_rows > 0 ? kv_rows : q_rows;
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const std::size_t need = rocm_bf16_dense_bytes(eff_kv, heads);
  if (!workspace || ws_bytes < need)
    throw std::runtime_error("attend_bf16_rocm: workspace smaller than rocm_bf16_dense_bytes()");
  const int tiles = div_up(eff_kv, tile);
  const std::size_t rows_p = std::size_t(tiles) * tile;
  const std::size_t kv_bytes = round_up(std::size_t(heads) * rows_p * head_dim * sizeof(short), std::size_t(256));
  auto* base = static_cast<std::byte*>(workspace);
  auto* k_buf = reinterpret_cast<short*>(base);
  auto* vt_buf = reinterpret_cast<short*>(base + kv_bytes);

  prepare_dense_bf16_rocm<<<dim3(tiles, heads), 256, 0, stream>>>(src, order, eff_kv, tiles, heads, k_buf, vt_buf);
  CUDA_CHECK(cudaGetLastError());
  const dim3 grid((q_rows + 127) / 128, heads);
  attend_dense_bf16_rocm<<<grid, 256, 0, stream>>>(src, order, q_rows, eff_kv, tiles, heads, eff_out_heads, k_buf,
                                                   vt_buf, out);
  CUDA_CHECK(cudaGetLastError());
}
#endif

}
