#include "models/h3/kernels/video_vae_common.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <atomic>
#include <cstddef>
#include <cstring>

namespace tela::vae {
namespace {

namespace ptx = tela::attn::ptx;

constexpr int k_attn_tile = 64;
constexpr float k_log2_e = 1.4426950408889634f;
constexpr float k_dec_attn_scale_log2 = 0.125f * k_log2_e;
constexpr float k_fp8_v_scale = 4.0f;
constexpr float k_fp8_v_inv_scale = 0.25f;
using ptx::k_i2f_bias;
using ptx::s32_to_f32_biased;

__device__ __forceinline__ int attn_orig_k(int slot) {
  return (slot & ~15) | ((slot & 2) << 2) | ((slot & 12) >> 1) | (slot & 1);
}

struct DecAttnBufs {
  std::int8_t* k_i8;
  std::uint8_t* vt_q;
  float* k_scale;
  float* v_scale;
  int num_tiles, s_pad;
};

DecAttnBufs carve_dec_attn(void* mem, int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  auto* p = static_cast<std::byte*>(mem);
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> void* {
    void* ptr = p + off;
    off = round_up(off + bytes, std::size_t(128));
    return ptr;
  };
  DecAttnBufs b{};
  b.k_i8 = static_cast<std::int8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.vt_q = static_cast<std::uint8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.k_scale = static_cast<float*>(take(bh * num_tiles * sizeof(float)));
  b.v_scale = static_cast<float*>(take(bh * num_tiles * k_dec_head_dim * sizeof(float)));
  b.num_tiles = num_tiles;
  b.s_pad = s_pad;
  return b;
}

__device__ __forceinline__ std::uint16_t pack_s8x2(float a, float b) {
  const int c0 = max(-127, min(127, __float2int_rn(a)));
  const int c1 = max(-127, min(127, __float2int_rn(b)));
  return std::uint16_t((c0 & 0xFF) | ((c1 & 0xFF) << 8));
}

template <bool IsFp8>
__global__ void __launch_bounds__(256)
prepare_kv_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, int S,
                            DecAttnBufs bufs) {
  __shared__ __align__(16) __nv_bfloat16 sm_k[64][68];
  __shared__ __align__(16) std::conditional_t<IsFp8, std::uint8_t, __nv_bfloat16> sm_v[64][68];
  __shared__ __align__(16) std::uint8_t sm_out[64][64];
  __shared__ float warp_max[8];

  const int tile_id = int(blockIdx.x), bh = int(blockIdx.y);
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile_row0 = tile_id * k_attn_tile;
  const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
  const float rope_sgn = lane < 12 ? -1.f : 1.f;
  const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;

  float w_kmax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const int r_seg = tile_row0 + r_loc;
    if (r_seg < S) {
      const int row = b * S + r_seg;
      const __nv_bfloat16* row_base = qkv + std::size_t(row) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
      float2 cs0 = make_float2(1.f, 0.f), cs1 = make_float2(1.f, 0.f);
      if (lane < 24) {
        const float4 cs = __ldg(reinterpret_cast<const float4*>(rope + std::size_t(r_seg) * k_dec_rope_pairs + rope_pair0));
        cs0 = make_float2(cs.x, cs.y);
        cs1 = make_float2(cs.z, cs.w);
      }

      const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(row_base + 2 * k_dec_head_dim)[lane];
      if constexpr (IsFp8) {
        const float2 vf = __bfloat1622float2(v2);
        *reinterpret_cast<std::uint16_t*>(&sm_v[r_loc][2 * lane]) =
            ptx::pack_e4m3x2(vf.x * k_fp8_v_inv_scale, vf.y * k_fp8_v_inv_scale);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) = v2;
      }

      const float2 kf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_base + k_dec_head_dim)[lane]);
      float kss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(k_all_lanes, kss, off);
      const float kinv = rsqrtf(kss * (1.f / 64.f) + k_dec_eps);
      float k0 = kf.x * kinv, k1 = kf.y * kinv;
      const float kp0 = __shfl_sync(k_all_lanes, k0, partner);
      const float kp1 = __shfl_sync(k_all_lanes, k1, partner);
      if (lane < 24) {
        k0 = fmaf(k0, cs0.x, rope_sgn * kp0 * cs0.y);
        k1 = fmaf(k1, cs1.x, rope_sgn * kp1 * cs1.y);
      }
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(k0, k1);
      w_kmax = fmaxf(w_kmax, fmaxf(fabsf(k0), fabsf(k1)));
    } else {
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
      if constexpr (IsFp8) *reinterpret_cast<std::uint16_t*>(&sm_v[r_loc][2 * lane]) = 0;
      else *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) w_kmax = fmaxf(w_kmax, __shfl_xor_sync(k_all_lanes, w_kmax, off));
  if (lane == 0) warp_max[warp] = w_kmax;
  __syncthreads();

  float tile_kmax = warp_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) tile_kmax = fmaxf(tile_kmax, warp_max[w]);
  const float k_top = fmaxf(tile_kmax, 1e-30f), inv_k = 127.f / k_top;
  if (tid == 0) bufs.k_scale[std::size_t(bh) * bufs.num_tiles + tile_id] = k_top * (1.f / 127.f);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const float2 kr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm_k[r_loc][2 * lane]));
    *reinterpret_cast<std::uint16_t*>(&sm_out[r_loc][2 * lane]) = pack_s8x2(kr.x * inv_k, kr.y * inv_k);
  }
  __syncthreads();
  {
    auto* k_tile = reinterpret_cast<uint4*>(bufs.k_i8 + (std::size_t(bh) * bufs.s_pad + tile_row0) * k_dec_head_dim);
    k_tile[tid] = reinterpret_cast<const uint4*>(sm_out)[tid];
  }
  __syncthreads();

  const int k0 = attn_orig_k(2 * lane), k1 = attn_orig_k(2 * lane + 1);
  const std::size_t vt_tile_base = (std::size_t(bh) * bufs.num_tiles + tile_id) * k_dec_head_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = warp * 8 + i;
    if constexpr (IsFp8) {
      const std::uint16_t p = std::uint16_t(sm_v[k0][d]) | (std::uint16_t(sm_v[k1][d]) << 8);
      *reinterpret_cast<std::uint16_t*>(&sm_out[d][2 * lane]) = p;
    } else {
      const float v0 = __bfloat162float(sm_v[k0][d]), v1 = __bfloat162float(sm_v[k1][d]);
      float peak = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
      const float top = fmaxf(peak, 1e-30f), inv_v = 127.f / top;
      if (lane == 0) bufs.v_scale[vt_tile_base + d] = top * (1.f / 127.f);
      *reinterpret_cast<std::uint16_t*>(&sm_out[d][2 * lane]) = pack_s8x2(v0 * inv_v, v1 * inv_v);
    }
  }
  __syncthreads();
  {
    auto* vt_tile = reinterpret_cast<uint4*>(bufs.vt_q + vt_tile_base * k_attn_tile);
    vt_tile[tid] = reinterpret_cast<const uint4*>(sm_out)[tid];
  }
  tela::kernels::pdl_launch_dependents();
}

// The FP8 path accumulates in FP32, which needs two registers more than a 4-CTA
// budget allows on sm_120 and spills there. Capping occupancy at 3 CTAs keeps every
// arch spill-free and measured 0.5% slower on sm_89 (0.387 ms vs 0.385 ms, S=4096).
template <bool IsFp8, bool OutputBf16>
__global__ void __launch_bounds__(IsFp8 ? 128 : 256, IsFp8 ? 3 : 2)
attend_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, DecAttnBufs bufs, int S,
                        std::uint8_t* __restrict__ q_out, __half* __restrict__ s_out, int s_out_stride,
                        __nv_bfloat16* __restrict__ bf16_out) {
  constexpr int kWarps = IsFp8 ? 4 : 8, kThreads = kWarps * 32, kBr = kWarps * 16;
  constexpr int kStages = IsFp8 ? 2 : 3;
  constexpr int kTileBytes = k_attn_tile * k_dec_head_dim;
  __shared__ __align__(128) std::uint8_t kv_smem[kStages * 2 * kTileBytes];
  __shared__ float vs_smem[IsFp8 ? 1 : kStages * k_dec_head_dim];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if constexpr (!IsFp8) {
    __trap();
    return;
  }
#endif

  const int q_block = blockIdx.x, bh = int(gridDim.y) - 1 - int(blockIdx.y);
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_row0 = q_block * kBr + warp * 16;
  if (q_block * kBr >= S) return;

  const std::uint32_t smem_base = ptx::to_smem(kv_smem);
  {
    constexpr int kQRawOff = 8192;
    static_assert(kBr * k_dec_head_dim <= kQRawOff);
    static_assert(kQRawOff + kBr * k_dec_head_dim * sizeof(__nv_bfloat16) <= sizeof(kv_smem));
    static_assert(IsFp8 ? (kBr * k_dec_head_dim + kBr * sizeof(float) <= kQRawOff) : (kBr <= kStages * k_dec_head_dim));
    const __nv_bfloat16* q_head_base =
        qkv + std::size_t(b) * S * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
    constexpr int kQRawChunks = kBr * 8;
#pragma unroll
    for (int idx = tid; idx < kQRawChunks; idx += kThreads) {
      const int r = idx >> 3, c = idx & 7;
      const int g_r = q_block * kBr + r;
      const bool valid = g_r < S;
      const __nv_bfloat16* src = valid ? (q_head_base + std::size_t(g_r) * k_dec_qkv_dim + c * 8) : q_head_base;
      ptx::cp_async16_z(smem_base + kQRawOff + std::uint32_t(r * 128 + c * 16), src, valid ? 16 : 0);
    }
    ptx::cp_commit();
    ptx::cp_wait<0>();
    __syncthreads();

    const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
    const float rope_sgn = lane < 12 ? -1.f : 1.f;
    const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;
    const auto* q_raw = reinterpret_cast<const __nv_bfloat162*>(kv_smem + kQRawOff);
    float* q_sc_smem = IsFp8 ? reinterpret_cast<float*>(kv_smem + 4096) : vs_smem;
#pragma unroll 1
    for (int i = 0; i < 16; i += 2) {
      const int r0 = warp * 16 + i, r1 = r0 + 1;
      const int s0 = q_row0 + i, s1 = s0 + 1;
      const bool v0 = s0 < S, v1 = s1 < S;
      float4 cs0 = make_float4(1.f, 0.f, 1.f, 0.f), cs1 = make_float4(1.f, 0.f, 1.f, 0.f);
      if (lane < 24) {
        if (v0) cs0 = *reinterpret_cast<const float4*>(rope + std::size_t(s0) * k_dec_rope_pairs + rope_pair0);
        if (v1) cs1 = *reinterpret_cast<const float4*>(rope + std::size_t(s1) * k_dec_rope_pairs + rope_pair0);
      }
      const float2 f0 = v0 ? __bfloat1622float2(q_raw[r0 * 32 + lane]) : make_float2(0.f, 0.f);
      const float2 f1 = v1 ? __bfloat1622float2(q_raw[r1 * 32 + lane]) : make_float2(0.f, 0.f);
      float ss0 = f0.x * f0.x + f0.y * f0.y;
      float ss1 = f1.x * f1.x + f1.y * f1.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ss0 += __shfl_xor_sync(k_all_lanes, ss0, off);
        ss1 += __shfl_xor_sync(k_all_lanes, ss1, off);
      }
      const float inv0 = rsqrtf(ss0 * (1.f / 64.f) + k_dec_eps);
      const float inv1 = rsqrtf(ss1 * (1.f / 64.f) + k_dec_eps);
      float q00 = f0.x * inv0, q01 = f0.y * inv0;
      float q10 = f1.x * inv1, q11 = f1.y * inv1;
      const float p00 = __shfl_sync(k_all_lanes, q00, partner), p01 = __shfl_sync(k_all_lanes, q01, partner);
      const float p10 = __shfl_sync(k_all_lanes, q10, partner), p11 = __shfl_sync(k_all_lanes, q11, partner);
      if (lane < 24) {
        q00 = fmaf(q00, cs0.x, rope_sgn * p00 * cs0.y);
        q01 = fmaf(q01, cs0.z, rope_sgn * p01 * cs0.w);
        q10 = fmaf(q10, cs1.x, rope_sgn * p10 * cs1.y);
        q11 = fmaf(q11, cs1.z, rope_sgn * p11 * cs1.w);
      }
      float pk0 = fmaxf(fabsf(q00), fabsf(q01)), pk1 = fmaxf(fabsf(q10), fabsf(q11));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        pk0 = fmaxf(pk0, __shfl_xor_sync(k_all_lanes, pk0, off));
        pk1 = fmaxf(pk1, __shfl_xor_sync(k_all_lanes, pk1, off));
      }
      const float top0 = fmaxf(pk0, 1e-30f), top1 = fmaxf(pk1, 1e-30f);
      const std::uint32_t sw0 = ptx::swizzle64(r0, lane >> 3) + std::uint32_t((lane & 7) * 2);
      const std::uint32_t sw1 = ptx::swizzle64(r1, lane >> 3) + std::uint32_t((lane & 7) * 2);
      *reinterpret_cast<std::uint16_t*>(kv_smem + sw0) = v0 ? pack_s8x2(q00 * (127.f / top0), q01 * (127.f / top0)) : 0;
      *reinterpret_cast<std::uint16_t*>(kv_smem + sw1) = v1 ? pack_s8x2(q10 * (127.f / top1), q11 * (127.f / top1)) : 0;
      if (lane == 0) {
        q_sc_smem[r0] = v0 ? (top0 * (1.f / 127.f) * k_dec_attn_scale_log2) : 0.f;
        q_sc_smem[r1] = v1 ? (top1 * (1.f / 127.f) * k_dec_attn_scale_log2) : 0.f;
      }
    }
    __syncwarp();
  }

  std::uint32_t qa[2][4];
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    const int r = warp * 16 + (lane & 15), c = kc * 2 + (lane >> 4);
    ptx::ldsm4(qa[kc], smem_base + ptx::swizzle64(r, c));
  }
  const float* q_sc_smem = IsFp8 ? reinterpret_cast<const float*>(kv_smem + 4096) : vs_smem;
  const int r0_seg = q_row0 + (lane >> 2), r1_seg = r0_seg + 8;
  const float q_sc0 = q_sc_smem[warp * 16 + (lane >> 2)];
  const float q_sc1 = q_sc_smem[warp * 16 + (lane >> 2) + 8];
  __syncthreads();
  tela::kernels::pdl_wait();

  const std::int8_t* k_head = bufs.k_i8 + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const std::uint8_t* vt_head = bufs.vt_q + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const float* ksc_head = bufs.k_scale + std::size_t(bh) * bufs.num_tiles;
  const float* vsc_head = bufs.v_scale + std::size_t(bh) * bufs.num_tiles * k_dec_head_dim;

  const int n_tiles = bufs.num_tiles;
  const std::uint32_t cp_off0 = ptx::swizzle64(tid >> 2, tid & 3);
  const std::uint32_t cp_off1 = ptx::swizzle64((tid + 128) >> 2, tid & 3);
  auto load_stage = [&](int step, int stage) {
    const int tile_idx = n_tiles - 1 - step;
    const std::uint32_t k_base = smem_base + stage * 2 * kTileBytes;
    const std::uint32_t v_base = k_base + kTileBytes;
    const std::int8_t* kp = k_head + std::size_t(tile_idx) * kTileBytes;
    const std::uint8_t* vp = vt_head + std::size_t(tile_idx) * kTileBytes;
    ptx::cp_async16(k_base + cp_off0, kp + tid * 16);
    ptx::cp_async16(v_base + cp_off0, vp + tid * 16);
    if constexpr (IsFp8) {
      ptx::cp_async16(k_base + cp_off1, kp + (tid + 128) * 16);
      ptx::cp_async16(v_base + cp_off1, vp + (tid + 128) * 16);
    } else {
      if (tid < k_dec_head_dim) vs_smem[stage * k_dec_head_dim + tid] = vsc_head[std::size_t(tile_idx) * k_dec_head_dim + tid];
    }
    ptx::cp_commit();
  };

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < n_tiles) load_stage(st, st);
    else ptx::cp_commit();
  }

  float m[2] = {-3e38f, -3e38f}, l[2] = {0.f, 0.f};
  float o_f[8][4] = {};

  const int k_key = lane & 15, k_half = lane >> 4;
  const int vt_r = lane & 7, vt_c = lane >> 3;
  const int col_pair = (lane & 3) * 2;
  const int tail_valid = S - (n_tiles - 1) * k_attn_tile;

  [[maybe_unused]] int stage = 0, next_stage = kStages - 1;
  for (int step = 0; step < n_tiles; ++step) {
    const int cur_stage = (kStages == 2) ? (step & 1) : stage;
    const int nxt_stage = (kStages == 2) ? (cur_stage ^ 1) : next_stage;
    ptx::cp_wait<kStages - 2>();
    __syncthreads();
    if (step + kStages - 1 < n_tiles) load_stage(step + kStages - 1, nxt_stage);
    else ptx::cp_commit();
    if constexpr (kStages != 2) next_stage = (next_stage + 1 == kStages) ? 0 : (next_stage + 1);

    const int t = n_tiles - 1 - step;
    const std::uint32_t k_smem = smem_base + cur_stage * 2 * kTileBytes;
    const std::uint32_t v_smem = k_smem + kTileBytes;
    const float k_sc = ksc_head[t];
    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    const float b0 = -k_i2f_bias * sc0, b1 = -k_i2f_bias * sc1;
    const bool is_last = (t == n_tiles - 1) && (tail_valid < k_attn_tile);

    float s[8][4];
    float top[2] = {-3e38f, -3e38f};
    std::uint32_t kb0[4], kb1[4];
    ptx::ldsm4(kb0, k_smem + ptx::swizzle64(k_key, k_half));
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      int is0[4] = {0, 0, 0, 0}, is1[4] = {0, 0, 0, 0};
      ptx::ldsm4(kb1, k_smem + ptx::swizzle64(nt2 * 16 + k_key, 2 + k_half));
      ptx::mma_s8(is0, qa[0], kb0[0], kb0[2]);
      ptx::mma_s8(is1, qa[0], kb0[1], kb0[3]);
      if (nt2 + 1 < 4) ptx::ldsm4(kb0, k_smem + ptx::swizzle64((nt2 + 1) * 16 + k_key, k_half));
      ptx::mma_s8(is0, qa[1], kb1[0], kb1[2]);
      ptx::mma_s8(is1, qa[1], kb1[1], kb1[3]);
      const int n0 = 2 * nt2, n1 = n0 + 1;
      s[n0][0] = fmaf(s32_to_f32_biased(is0[0]), sc0, b0);
      s[n0][1] = fmaf(s32_to_f32_biased(is0[1]), sc0, b0);
      s[n0][2] = fmaf(s32_to_f32_biased(is0[2]), sc1, b1);
      s[n0][3] = fmaf(s32_to_f32_biased(is0[3]), sc1, b1);
      s[n1][0] = fmaf(s32_to_f32_biased(is1[0]), sc0, b0);
      s[n1][1] = fmaf(s32_to_f32_biased(is1[1]), sc0, b0);
      s[n1][2] = fmaf(s32_to_f32_biased(is1[2]), sc1, b1);
      s[n1][3] = fmaf(s32_to_f32_biased(is1[3]), sc1, b1);
      if (is_last) {
        const int c0 = n0 * 8 + col_pair, c1 = n1 * 8 + col_pair;
        if (c0 >= tail_valid) s[n0][0] = s[n0][2] = -3e38f;
        if (c0 + 1 >= tail_valid) s[n0][1] = s[n0][3] = -3e38f;
        if (c1 >= tail_valid) s[n1][0] = s[n1][2] = -3e38f;
        if (c1 + 1 >= tail_valid) s[n1][1] = s[n1][3] = -3e38f;
      }
      top[0] = fmaxf(top[0], fmaxf(fmaxf(s[n0][0], s[n0][1]), fmaxf(s[n1][0], s[n1][1])));
      top[1] = fmaxf(top[1], fmaxf(fmaxf(s[n0][2], s[n0][3]), fmaxf(s[n1][2], s[n1][3])));
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 2));
    }

    if constexpr (IsFp8) {
      const bool up0 = top[0] > m[0] + 0.75f, up1 = top[1] > m[1] + 0.75f;
      if (__any_sync(k_all_lanes, up0 || up1)) {
        const float alpha0 = up0 ? ptx::ex2(m[0] - top[0]) : 1.f;
        const float alpha1 = up1 ? ptx::ex2(m[1] - top[1]) : 1.f;
        m[0] = up0 ? top[0] : m[0];
        m[1] = up1 ? top[1] : m[1];
        l[0] *= alpha0;
        l[1] *= alpha1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o_f[nt][0] *= alpha0;
          o_f[nt][1] *= alpha0;
          o_f[nt][2] *= alpha1;
          o_f[nt][3] *= alpha1;
        }
      }
      const float ref0 = 7.0f - m[0], ref1 = 7.0f - m[1];
      std::uint32_t a[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int n = 4 * kk;
        const float p00 = ptx::ex2(s[n][0] + ref0), p01 = ptx::ex2(s[n][1] + ref0);
        const float p10 = ptx::ex2(s[n + 1][0] + ref0), p11 = ptx::ex2(s[n + 1][1] + ref0);
        const float p20 = ptx::ex2(s[n + 2][0] + ref0), p21 = ptx::ex2(s[n + 2][1] + ref0);
        const float p30 = ptx::ex2(s[n + 3][0] + ref0), p31 = ptx::ex2(s[n + 3][1] + ref0);
        l[0] += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
        a[kk][0] = ptx::pack_e4m3(p00, p01, p10, p11);
        a[kk][2] = ptx::pack_e4m3(p20, p21, p30, p31);
        const float q02 = ptx::ex2(s[n][2] + ref1), q03 = ptx::ex2(s[n][3] + ref1);
        const float q12 = ptx::ex2(s[n + 1][2] + ref1), q13 = ptx::ex2(s[n + 1][3] + ref1);
        const float q22 = ptx::ex2(s[n + 2][2] + ref1), q23 = ptx::ex2(s[n + 2][3] + ref1);
        const float q32 = ptx::ex2(s[n + 3][2] + ref1), q33 = ptx::ex2(s[n + 3][3] + ref1);
        l[1] += (q02 + q03) + (q12 + q13) + (q22 + q23) + (q32 + q33);
        a[kk][1] = ptx::pack_e4m3(q02, q03, q12, q13);
        a[kk][3] = ptx::pack_e4m3(q22, q23, q32, q33);
      }
      const std::uint32_t v0 = v_smem + ptx::swizzle64(vt_r, vt_c);
      std::uint32_t vb0[4], vb1[4];
      ptx::ldsm4(vb0, v0);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int nt0 = 2 * np, nt1 = nt0 + 1;
        ptx::ldsm4(vb1, v0 + std::uint32_t(nt1 * 8 * k_attn_tile));
        std::uint32_t t[2] = {0u, 0u};
        ptx::mma_e4m3_f16(t, a[0], vb0[0], vb0[1]);
        ptx::mma_e4m3_f16(t, a[1], vb0[2], vb0[3]);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&t[0]));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&t[1]));
        o_f[nt0][0] += p0.x, o_f[nt0][1] += p0.y, o_f[nt0][2] += p1.x, o_f[nt0][3] += p1.y;
        if (np + 1 < 4) ptx::ldsm4(vb0, v0 + std::uint32_t((nt0 + 2) * 8 * k_attn_tile));
        t[0] = t[1] = 0u;
        ptx::mma_e4m3_f16(t, a[0], vb1[0], vb1[1]);
        ptx::mma_e4m3_f16(t, a[1], vb1[2], vb1[3]);
        const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&t[0]));
        const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&t[1]));
        o_f[nt1][0] += q0.x, o_f[nt1][1] += q0.y, o_f[nt1][2] += q1.x, o_f[nt1][3] += q1.y;
      }
    } else {
      constexpr float kU8Shift = 7.99435344f;
      const bool up0 = top[0] > m[0], up1 = top[1] > m[1];
      if (__any_sync(k_all_lanes, up0 || up1)) {
        const float nm0 = up0 ? top[0] : m[0], nm1 = up1 ? top[1] : m[1];
        const float alpha0 = up0 ? ptx::ex2(m[0] - nm0) : 1.f;
        const float alpha1 = up1 ? ptx::ex2(m[1] - nm1) : 1.f;
        m[0] = nm0;
        m[1] = nm1;
        l[0] *= alpha0;
        l[1] *= alpha1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o_f[nt][0] *= alpha0;
          o_f[nt][1] *= alpha0;
          o_f[nt][2] *= alpha1;
          o_f[nt][3] *= alpha1;
        }
      }
      const float ref0 = kU8Shift - m[0], ref1 = kU8Shift - m[1];
      std::uint32_t a[2][4];
      unsigned sum0 = 0u, sum1 = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int n = 4 * kk;
        a[kk][0] = ptx::pack_u8(ptx::ex2(s[n][0] + ref0), ptx::ex2(s[n][1] + ref0),
                                ptx::ex2(s[n + 1][0] + ref0), ptx::ex2(s[n + 1][1] + ref0));
        a[kk][1] = ptx::pack_u8(ptx::ex2(s[n][2] + ref1), ptx::ex2(s[n][3] + ref1),
                                ptx::ex2(s[n + 1][2] + ref1), ptx::ex2(s[n + 1][3] + ref1));
        a[kk][2] = ptx::pack_u8(ptx::ex2(s[n + 2][0] + ref0), ptx::ex2(s[n + 2][1] + ref0),
                                ptx::ex2(s[n + 3][0] + ref0), ptx::ex2(s[n + 3][1] + ref0));
        a[kk][3] = ptx::pack_u8(ptx::ex2(s[n + 2][2] + ref1), ptx::ex2(s[n + 2][3] + ref1),
                                ptx::ex2(s[n + 3][2] + ref1), ptx::ex2(s[n + 3][3] + ref1));
        sum0 = __dp4a(a[kk][0], 0x01010101u, __dp4a(a[kk][2], 0x01010101u, sum0));
        sum1 = __dp4a(a[kk][1], 0x01010101u, __dp4a(a[kk][3], 0x01010101u, sum1));
      }
      l[0] += float(sum0);
      l[1] += float(sum1);

      const std::uint32_t v0 = v_smem + ptx::swizzle64(vt_r, vt_c);
      std::uint32_t vb[4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ptx::ldsm4(vb, v0 + std::uint32_t(nt * 8 * k_attn_tile));
        int io[4] = {0, 0, 0, 0};
        ptx::mma_u8s8(io, a[0], vb[0], vb[1]);
        ptx::mma_u8s8(io, a[1], vb[2], vb[3]);
        const float2 vs = *reinterpret_cast<const float2*>(&vs_smem[cur_stage * k_dec_head_dim + nt * 8 + col_pair]);
        const float bx = -k_i2f_bias * vs.x, by = -k_i2f_bias * vs.y;
        o_f[nt][0] += fmaf(s32_to_f32_biased(io[0]), vs.x, bx);
        o_f[nt][1] += fmaf(s32_to_f32_biased(io[1]), vs.y, by);
        o_f[nt][2] += fmaf(s32_to_f32_biased(io[2]), vs.x, bx);
        o_f[nt][3] += fmaf(s32_to_f32_biased(io[3]), vs.y, by);
      }
    }
    if constexpr (kStages != 2) stage = (stage + 1 == kStages) ? 0 : (stage + 1);
  }
  ptx::cp_wait<0>();

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 1);
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 2);
  }
  const float out_scale = IsFp8 ? k_fp8_v_scale : 1.f;
  const float inv_l0 = l[0] > 0.f ? (out_scale / l[0]) : 0.f;
  const float inv_l1 = l[1] > 0.f ? (out_scale / l[1]) : 0.f;
  tela::kernels::pdl_launch_dependents();

  if constexpr (OutputBf16) {
    const int r_segs[2] = {r0_seg, r1_seg};
    const float inv_l[2] = {inv_l0, inv_l1};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (r_segs[half] >= S) continue;
      const int g_row = b * S + r_segs[half];
      __nv_bfloat16* dst = bf16_out + std::size_t(g_row) * k_dec_dim + h * k_dec_head_dim + col_pair;
      const float sc = inv_l[half];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        float2 fv;
        fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
      }
    }
  } else {
    __syncthreads();
    float* epi_w = reinterpret_cast<float*>(kv_smem) + warp * (8 * 68);
    const int gid = lane >> 2;
    const int qw = lane >> 3, l8 = lane & 7;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float sc = (half == 0) ? inv_l0 : inv_l1;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        float2 fv;
        fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        epi_w[gid * 68 + nt * 8 + col_pair] = fv.x * sc;
        epi_w[gid * 68 + nt * 8 + col_pair + 1] = fv.y * sc;
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 4 + qw;
        const int r_seg = q_row0 + half * 8 + r_loc;
        if (r_seg < S) {
          const float4 a4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8]);
          const float4 b4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8 + 4]);
          float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
          tela::linear::int4::detail::walsh_hadamard<64>(v, l8);
          __half sh;
          const std::uint32_t packed = tela::linear::int4::detail::quantize_group_pack<64>(v, 1.0f, sh);
          const int g_row = b * S + r_seg;
          l2::store_u32_cs(q_out + std::size_t(g_row) * (k_dec_dim / 2) + h * 32 + l8 * 4, packed);
          if (l8 == 0) s_out[std::size_t(h) * s_out_stride + g_row] = sh;
        }
      }
      __syncwarp();
    }
  }
}

#if 0 && defined(TELA_ROCM)
// gfx12 采用 72B 行步距（18 bank，ds_load_b64 16 通道零 bank 冲突）；gfx11 采用 80B 行步距（16B 对齐）
#if defined(__gfx1201__) || defined(__gfx1200__)
constexpr int kRocmDecSmemStride = 72;
#else
constexpr int kRocmDecSmemStride = 80;
#endif

struct RocmDecAttnSmem {
  alignas(128) std::int8_t k[64][kRocmDecSmemStride];
  alignas(128) std::int8_t vt[64][kRocmDecSmemStride];
  alignas(16) float vs[64];
};

__device__ __forceinline__ void rocm_vae_lds_barrier() {
#if defined(__gfx1201__) || defined(__gfx1200__)
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ float rocm_vae_fmax(float a, float b) {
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

__global__ void __launch_bounds__(256, 4)
attend_dec_quant_bf16_rocm_gfx12(DecAttnBufs bufs, int S, __nv_bfloat16* __restrict__ bf16_out) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int bh = int(blockIdx.y);
  const int b = bh / k_dec_heads;
  const int h = bh % k_dec_heads;
  const int q_row = int(blockIdx.x) * 128 + warp * 16 + m_idx;
  const int q_safe = min(q_row, S - 1);

  __shared__ RocmDecAttnSmem sm;

  const std::int8_t* q_ptr = bufs.q_i8 + (std::size_t(bh) * bufs.s_pad + q_safe) * k_dec_head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
  ptx::rocm_int2v q_reg[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int2v*>(q_ptr + kk * 16 + k_hi * 8);
  }
#else
  ptx::rocm_int4v q_reg[4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int4v*>(q_ptr + kk * 16);
  }
#endif
  const float q_sc = bufs.q_scale[std::size_t(bh) * bufs.s_pad + q_safe] * k_dec_attn_scale_log2;

  ptx::rocm_float8 o_acc[4];
#pragma unroll
  for (int dp = 0; dp < 4; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e30f;
  float l_sum = 0.f;

  const int n_tiles = bufs.num_tiles;
  const std::size_t k_bh_base = std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const std::size_t vt_bh_base = std::size_t(bh) * n_tiles * k_dec_head_dim * k_attn_tile;
  const std::size_t ks_bh_base = std::size_t(bh) * n_tiles;
  const std::size_t vs_bh_base = std::size_t(bh) * n_tiles * k_dec_head_dim;
  constexpr float kU8Shift = 7.99435344f;

  const int r_loc = tid >> 2;
  const int c_loc = (tid & 3) << 4;

  // 软件流水预取第 0 块 K / Vt / Vs 到寄存器
  uint4 k_reg{}, vt_reg{};
  float vs_reg = 0.f;
  if (n_tiles > 0) {
    k_reg = *reinterpret_cast<const uint4*>(bufs.k_i8 + k_bh_base + tid * 16);
    vt_reg = *reinterpret_cast<const uint4*>(reinterpret_cast<const std::int8_t*>(bufs.vt_q) + vt_bh_base + tid * 16);
    if (tid < 64) vs_reg = bufs.v_scale[vs_bh_base + tid];
  }

  for (int t = 0; t < n_tiles; ++t) {
    // 写入零 bank 冲突 LDS（gfx12 用两条 8B 写适配 72B 步距，gfx11 用 16B 写适配 80B 步距）
#if defined(__gfx1201__) || defined(__gfx1200__)
    *reinterpret_cast<uint2*>(&sm.k[r_loc][c_loc]) = make_uint2(k_reg.x, k_reg.y);
    *reinterpret_cast<uint2*>(&sm.k[r_loc][c_loc + 8]) = make_uint2(k_reg.z, k_reg.w);
    *reinterpret_cast<uint2*>(&sm.vt[r_loc][c_loc]) = make_uint2(vt_reg.x, vt_reg.y);
    *reinterpret_cast<uint2*>(&sm.vt[r_loc][c_loc + 8]) = make_uint2(vt_reg.z, vt_reg.w);
#else
    *reinterpret_cast<uint4*>(&sm.k[r_loc][c_loc]) = k_reg;
    *reinterpret_cast<uint4*>(&sm.vt[r_loc][c_loc]) = vt_reg;
#endif
    if (tid < 64) sm.vs[tid] = vs_reg;
    rocm_vae_lds_barrier();

    // 异步预取下一块 t+1，与当前块 QK^T + Softmax + PV 的 32 条 WMMA 完全重叠隐藏 HBM 延迟
    if (t + 1 < n_tiles) {
      const std::size_t nt1 = std::size_t(t + 1);
      k_reg = *reinterpret_cast<const uint4*>(bufs.k_i8 + k_bh_base + nt1 * (k_attn_tile * k_dec_head_dim) + tid * 16);
      vt_reg = *reinterpret_cast<const uint4*>(reinterpret_cast<const std::int8_t*>(bufs.vt_q) + vt_bh_base + nt1 * (k_dec_head_dim * k_attn_tile) + tid * 16);
      if (tid < 64) vs_reg = bufs.v_scale[vs_bh_base + nt1 * k_dec_head_dim + tid];
    }

    const float qk_scale = q_sc * bufs.k_scale[ks_bh_base + t];
    const int tile_k0 = t * k_attn_tile;
    const bool full_tile = (tile_k0 + k_attn_tile <= S);
    float tile_max = -1e30f;

    // QK^T：4 路独立累加器交错发射，消除单累加器 RAW 停顿
    ptx::rocm_int8v acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v acc3 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#if defined(__gfx1201__) || defined(__gfx1200__)
      const ptx::rocm_int2v kb0 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[0 * 16 + m_idx][kk * 16 + k_hi * 8]);
      const ptx::rocm_int2v kb1 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[1 * 16 + m_idx][kk * 16 + k_hi * 8]);
      const ptx::rocm_int2v kb2 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[2 * 16 + m_idx][kk * 16 + k_hi * 8]);
      const ptx::rocm_int2v kb3 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[3 * 16 + m_idx][kk * 16 + k_hi * 8]);
      acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb0, true, q_reg[kk], acc0, false);
      acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb1, true, q_reg[kk], acc1, false);
      acc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb2, true, q_reg[kk], acc2, false);
      acc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb3, true, q_reg[kk], acc3, false);
      __builtin_amdgcn_sched_barrier(0);
#else
      const ptx::rocm_int4v kb0 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[0 * 16 + m_idx][kk * 16]);
      const ptx::rocm_int4v kb1 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[1 * 16 + m_idx][kk * 16]);
      acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb0, true, q_reg[kk], acc0, false);
      acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb1, true, q_reg[kk], acc1, false);
      const ptx::rocm_int4v kb2 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[2 * 16 + m_idx][kk * 16]);
      const ptx::rocm_int4v kb3 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[3 * 16 + m_idx][kk * 16]);
      acc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb2, true, q_reg[kk], acc2, false);
      acc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb3, true, q_reg[kk], acc3, false);
#endif
    }

    ptx::rocm_float8 sc0, sc1, sc2, sc3;
    auto extract_scores = [&](int nt, const ptx::rocm_int8v& acc, ptx::rocm_float8& sc) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float s = static_cast<float>(acc[i]) * qk_scale;
        if (!full_tile) {
          const int k_pos = tile_k0 + (kGfx12 ? (nt * 16 + k_hi * 8 + i) : (nt * 16 + 2 * i + k_hi));
          if (k_pos >= S) s = -1e30f;
        }
        sc[i] = s;
        tile_max = rocm_vae_fmax(tile_max, s);
      }
    };
    extract_scores(0, acc0, sc0);
    extract_scores(1, acc1, sc1);
    extract_scores(2, acc2, sc2);
    extract_scores(3, acc3, sc3);
    tile_max = rocm_vae_fmax(tile_max, __shfl_xor(tile_max, 16));

    if (tile_max > m_max) {
      const float alpha = (m_max > -1e29f) ? ptx::ex2(m_max - tile_max) : 0.f;
      m_max = tile_max;
      l_sum *= alpha;
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }

#if defined(__gfx1201__) || defined(__gfx1200__)
    ptx::rocm_int2v p_u8[4];
    unsigned int tile_sum = 0u;
    const float ref = kU8Shift - m_max;
    auto pack_p_tile = [&](int nt, const ptx::rocm_float8& sc) {
      float pw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // 整块内无越界位，免除 32 次条件掩码；尾块对 -1e30f 经 exp2 直接归零
        pw[i] = ptx::ex2(sc[i] + ref);
      }
      // 先硬件打包为 u8x4 再做 1 次跨半波交换，将 ds_bpermute_b32 从 32 条压至 4 条
      const std::uint32_t u_lo = ptx::pack_u8(pw[0], pw[1], pw[2], pw[3]);
      const std::uint32_t u_hi = ptx::pack_u8(pw[4], pw[5], pw[6], pw[7]);
      tile_sum = __dp4a(u_lo, 0x01010101u, __dp4a(u_hi, 0x01010101u, tile_sum));
      const std::uint32_t recv_u = __shfl_xor(k_hi ? u_lo : u_hi, 16);
      const std::uint32_t lo_src = k_hi ? recv_u : u_lo;
      const std::uint32_t hi_src = k_hi ? u_hi : recv_u;
      const std::uint32_t w0 = (lo_src & 0xFFFFu) | ((hi_src & 0xFFFFu) << 16);
      const std::uint32_t w1 = (lo_src >> 16) | (hi_src & 0xFFFF0000u);
      p_u8[nt][0] = static_cast<int>(w0);
      p_u8[nt][1] = static_cast<int>(w1);
    };
    pack_p_tile(0, sc0);
    pack_p_tile(1, sc1);
    pack_p_tile(2, sc2);
    pack_p_tile(3, sc3);
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += static_cast<float>(tile_sum);

    // PV：4 路独立累加器交错发射，零 RAW 停顿
    ptx::rocm_int8v pv0 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv1 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv2 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv3 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const ptx::rocm_int2v vb0 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.vt[0 * 16 + m_idx][nt * 16 + k_hi * 8]);
      const ptx::rocm_int2v vb1 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.vt[1 * 16 + m_idx][nt * 16 + k_hi * 8]);
      const ptx::rocm_int2v vb2 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.vt[2 * 16 + m_idx][nt * 16 + k_hi * 8]);
      const ptx::rocm_int2v vb3 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.vt[3 * 16 + m_idx][nt * 16 + k_hi * 8]);
      pv0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb0, false, p_u8[nt], pv0, false);
      pv1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb1, false, p_u8[nt], pv1, false);
      pv2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb2, false, p_u8[nt], pv2, false);
      pv3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb3, false, p_u8[nt], pv3, false);
      __builtin_amdgcn_sched_barrier(0);
    }
    auto accum_pv = [&](int dp, const ptx::rocm_int8v& pv_i32) {
      const int col0 = dp * 16 + k_hi * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o_acc[dp][i] = fmaf(static_cast<float>(pv_i32[i]), sm.vs[col0 + i], o_acc[dp][i]);
      }
    };
    accum_pv(0, pv0);
    accum_pv(1, pv1);
    accum_pv(2, pv2);
    accum_pv(3, pv3);
#else
    ptx::rocm_int4v p_u8[4];
    unsigned int tile_sum = 0u;
    const float ref = kU8Shift - m_max;
    auto pack_p_tile11 = [&](int nt, const ptx::rocm_float8& sc) {
      float pw[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        pw[i] = ptx::ex2(sc[i] + ref);
      }
      const std::uint32_t u_lo = ptx::pack_u8(pw[0], pw[1], pw[2], pw[3]);
      const std::uint32_t u_hi = ptx::pack_u8(pw[4], pw[5], pw[6], pw[7]);
      tile_sum = __dp4a(u_lo, 0x01010101u, __dp4a(u_hi, 0x01010101u, tile_sum));
      const std::uint32_t p_lo = __shfl_xor(u_lo, 16);
      const std::uint32_t p_hi = __shfl_xor(u_hi, 16);
      const std::uint32_t ev_lo = k_hi ? p_lo : u_lo;
      const std::uint32_t od_lo = k_hi ? u_lo : p_lo;
      const std::uint32_t ev_hi = k_hi ? p_hi : u_hi;
      const std::uint32_t od_hi = k_hi ? u_hi : p_hi;
      p_u8[nt][0] = static_cast<int>((ev_lo & 0xFFu) | ((od_lo & 0xFFu) << 8) | ((ev_hi & 0xFFu) << 16) | ((od_hi & 0xFFu) << 24));
      p_u8[nt][1] = static_cast<int>(((ev_lo >> 8) & 0xFFu) | (od_lo & 0xFF00u) | ((ev_hi & 0xFF00u) << 8) | ((od_hi & 0xFF00u) << 16));
      p_u8[nt][2] = static_cast<int>(((ev_lo >> 16) & 0xFFu) | (((od_lo >> 16) & 0xFFu) << 8) | (ev_hi & 0xFF0000u) | ((od_hi & 0xFF0000u) << 8));
      p_u8[nt][3] = static_cast<int>((ev_lo >> 24) | ((od_lo >> 16) & 0xFF00u) | ((ev_hi >> 8) & 0xFF0000u) | (od_hi & 0xFF000000u));
    };
    pack_p_tile11(0, sc0);
    pack_p_tile11(1, sc1);
    pack_p_tile11(2, sc2);
    pack_p_tile11(3, sc3);
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += static_cast<float>(tile_sum);

    ptx::rocm_int8v pv0 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv1 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv2 = {0, 0, 0, 0, 0, 0, 0, 0};
    ptx::rocm_int8v pv3 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const ptx::rocm_int4v vb0 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.vt[0 * 16 + m_idx][nt * 16]);
      const ptx::rocm_int4v vb1 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.vt[1 * 16 + m_idx][nt * 16]);
      pv0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb0, false, p_u8[nt], pv0, false);
      pv1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb1, false, p_u8[nt], pv1, false);
      const ptx::rocm_int4v vb2 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.vt[2 * 16 + m_idx][nt * 16]);
      const ptx::rocm_int4v vb3 = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.vt[3 * 16 + m_idx][nt * 16]);
      pv2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb2, false, p_u8[nt], pv2, false);
      pv3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb3, false, p_u8[nt], pv3, false);
    }
    auto accum_pv11 = [&](int dp, const ptx::rocm_int8v& pv_i32) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o_acc[dp][i] = fmaf(static_cast<float>(pv_i32[i]), sm.vs[dp * 16 + 2 * i + k_hi], o_acc[dp][i]);
      }
    };
    accum_pv11(0, pv0);
    accum_pv11(1, pv1);
    accum_pv11(2, pv2);
    accum_pv11(3, pv3);
#endif
    if (t + 1 < n_tiles) rocm_vae_lds_barrier();
  }

  if (q_row < S) {
    const float inv_l = l_sum > 0.f ? (1.f / l_sum) : 0.f;
    const int g_row = b * S + q_row;
    __nv_bfloat16* dst = bf16_out + std::size_t(g_row) * k_dec_dim + h * k_dec_head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      const int col0 = dp * 16 + k_hi * 8;
      __nv_bfloat162 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out4[i] = __floats2bfloat162_rn(o_acc[dp][2 * i] * inv_l, o_acc[dp][2 * i + 1] * inv_l);
      }
      *reinterpret_cast<uint4*>(dst + col0) = *reinterpret_cast<const uint4*>(out4);
    }
#else
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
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
  (void)bufs; (void)S; (void)bf16_out;
#endif
}

bool vae_is_gfx12_device() {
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
#endif

#if defined(TELA_ROCM)
#if defined(__gfx1201__) || defined(__gfx1200__)
using lds_v2i_cp = const __attribute__((address_space(3))) ptx::rocm_int2v*;

__device__ __forceinline__ ptx::rocm_int2v vae_lds_v2i(std::uint32_t addr) {
  return *reinterpret_cast<lds_v2i_cp>(static_cast<std::uintptr_t>(addr));
}

__device__ __forceinline__ int vae_chunk_key(int r) { return 8 * ((r >> 1) & 1) + 2 * (r >> 2) + (r & 1); }
#endif

__global__ void __launch_bounds__(256, 2)
attend_dec_wmma_bf16_gfx12(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, DecAttnBufs bufs,
                           int S, __nv_bfloat16* __restrict__ bf16_out) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr int kStages = 3, kTileBytes = k_attn_tile * k_dec_head_dim, kSteps = k_dec_head_dim / 16;
  constexpr float kU8Shift = 7.99435344f;
  alignas(128) __shared__ std::uint8_t kv_smem[kStages * 2 * kTileBytes];
  alignas(16) __shared__ float vs_smem[kStages * k_dec_head_dim];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, half = 8 * (lane >> 4), row = lane & 15;
  const int q_row0 = q_block * 128 + warp * 16;
  if (q_block * 128 >= S) return;

  {
    const __nv_bfloat16* q_head_base = qkv + std::size_t(b) * S * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
    const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
    const float rope_sgn = lane < 12 ? -1.f : 1.f;
    const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;
    float* q_sc_smem = vs_smem;
    for (int i = 0; i < 16; ++i) {
      const int r = warp * 16 + i, s_row = q_row0 + i;
      const bool valid = s_row < S;
      float4 cs = make_float4(1.f, 0.f, 1.f, 0.f);
      if (lane < 24 && valid) {
        static_assert(sizeof(float4) == 2 * sizeof(float2));
        __builtin_memcpy(&cs, rope + std::size_t(s_row) * k_dec_rope_pairs + rope_pair0, sizeof(cs));
      }
      float2 f = make_float2(0.f, 0.f);
      if (valid) {
        const __nv_bfloat16* q_row = q_head_base + std::size_t(s_row) * k_dec_qkv_dim + 2 * lane;
        f = make_float2(__bfloat162float(q_row[0]), __bfloat162float(q_row[1]));
      }
      float ss = f.x * f.x + f.y * f.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_all_lanes, ss, off);
      const float inv = rsqrtf(ss * (1.f / 64.f) + k_dec_eps);
      float q0 = f.x * inv, q1 = f.y * inv;
      const float p0 = __shfl_sync(k_all_lanes, q0, partner), p1 = __shfl_sync(k_all_lanes, q1, partner);
      if (lane < 24) {
        q0 = fmaf(q0, cs.x, rope_sgn * p0 * cs.y);
        q1 = fmaf(q1, cs.z, rope_sgn * p1 * cs.w);
      }
      float pk = fmaxf(fabsf(q0), fabsf(q1));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) pk = fmaxf(pk, __shfl_xor_sync(k_all_lanes, pk, off));
      const float top = fmaxf(pk, 1e-30f);
      const std::uint16_t q_packed = valid ? pack_s8x2(q0 * (127.f / top), q1 * (127.f / top)) : std::uint16_t(0);
      __builtin_memcpy(kv_smem + ptx::swizzle64(r, lane >> 3) + (lane & 7) * 2, &q_packed, sizeof(q_packed));
      if (lane == 0) q_sc_smem[r] = valid ? (top * (1.f / 127.f) * k_dec_attn_scale_log2) : 0.f;
    }
  }
  __syncthreads();
  const std::uint32_t smem_base = ptx::to_smem(kv_smem);
  ptx::rocm_int2v q[kSteps];
#pragma unroll
  for (int ds = 0; ds < kSteps; ++ds) q[ds] = vae_lds_v2i(smem_base + ptx::swizzle64(warp * 16 + row, ds) + half);
  const float q_sc = vs_smem[warp * 16 + row];
  const int r_seg = q_row0 + row;
  __syncthreads();

  const std::int8_t* k_head = bufs.k_i8 + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const std::uint8_t* vt_head = bufs.vt_q + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const float* ksc_head = bufs.k_scale + std::size_t(bh) * bufs.num_tiles;
  const float* vsc_head = bufs.v_scale + std::size_t(bh) * bufs.num_tiles * k_dec_head_dim;
  const int cp_r = tid >> 2, cp_c = tid & 3;
  const std::uint32_t cp_off = ptx::swizzle64(cp_r, cp_c);
  auto load_stage = [&](int tile_idx, int stage) {
    const std::uint32_t k_dst = smem_base + stage * 2 * kTileBytes + cp_off;
    ptx::cp_async16(k_dst, k_head + (std::size_t(tile_idx) * k_attn_tile + cp_r) * k_dec_head_dim + cp_c * 16);
    ptx::cp_async16(k_dst + kTileBytes, vt_head + (std::size_t(tile_idx) * k_dec_head_dim + cp_r) * k_attn_tile + cp_c * 16);
    if (tid < k_dec_head_dim) vs_smem[stage * k_dec_head_dim + tid] = vsc_head[std::size_t(tile_idx) * k_dec_head_dim + tid];
  };

  const int n_tiles = bufs.num_tiles, tail_valid = S - (n_tiles - 1) * k_attn_tile;
  if (n_tiles > 0) load_stage(0, 0);
  if (n_tiles > 1) load_stage(1, 1);
  __syncthreads();

  float m = -3e38f, l[4] = {0.f, 0.f, 0.f, 0.f}, o[kSteps][8] = {};
  for (int t = 0; t < n_tiles; ++t) {
    const int stage = t % kStages;
    const std::uint32_t k_smem = smem_base + stage * 2 * kTileBytes, v_smem = k_smem + kTileBytes;
    const float sc = q_sc * ksc_head[t];
    const bool is_last = (t == n_tiles - 1) && (tail_valid < k_attn_tile);
    float s[k_attn_tile / 16][8];
#pragma unroll
    for (int kb = 0; kb < k_attn_tile / 16; ++kb) {
      ptx::rocm_int8v is = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ds = 0; ds < kSteps; ++ds) {
        const ptx::rocm_int2v ka = vae_lds_v2i(k_smem + ptx::swizzle64(16 * kb + vae_chunk_key(row), ds) + half);
        is = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ka, true, q[ds], is, false);
      }
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        s[kb][v] = float(is[v]) * sc;
        if (is_last && 16 * kb + vae_chunk_key(half + v) >= tail_valid) s[kb][v] = -3e38f;
      }
    }
    float top = -3e38f;
#pragma unroll
    for (int kb = 0; kb < k_attn_tile / 16; ++kb)
#pragma unroll
      for (int v = 0; v < 8; ++v) top = fmaxf(top, s[kb][v]);
    top = fmaxf(top, __shfl_xor_sync(k_all_lanes, top, 16));

    const bool up = top > m;
    if (__any_sync(k_all_lanes, up)) {
      const float nm = up ? top : m;
      const float alpha = up ? ptx::ex2(m - nm) : 1.f;
      m = nm;
#pragma unroll
      for (int j = 0; j < 4; ++j) l[j] *= alpha;
#pragma unroll
      for (int dt = 0; dt < kSteps; ++dt)
#pragma unroll
        for (int v = 0; v < 8; ++v) o[dt][v] *= alpha;
    }
    const float ref = kU8Shift - m;
    ptx::rocm_int2v p[k_attn_tile / 16];
    unsigned own[2] = {0u, 0u};
#pragma unroll
    for (int kb = 0; kb < k_attn_tile / 16; ++kb) {
      float e[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) e[v] = ptx::ex2(s[kb][v] + ref);
      p[kb][0] = int(ptx::pack_u8(e[0], e[1], e[2], e[3]));
      p[kb][1] = int(ptx::pack_u8(e[4], e[5], e[6], e[7]));
      own[0] = __dp4a(unsigned(p[kb][0]), 0x01010101u, own[0]);
      own[1] = __dp4a(unsigned(p[kb][1]), 0x01010101u, own[1]);
    }
    const unsigned other[2] = {unsigned(__shfl_xor_sync(k_all_lanes, int(own[0]), 16)),
                               unsigned(__shfl_xor_sync(k_all_lanes, int(own[1]), 16))};
    const unsigned sum[4] = {half ? other[0] : own[0], half ? other[1] : own[1], half ? own[0] : other[0],
                             half ? own[1] : other[1]};
#pragma unroll
    for (int j = 0; j < 4; ++j) l[j] += float(sum[j]);
#pragma unroll
    for (int dt = 0; dt < kSteps; ++dt) {
      ptx::rocm_int8v io = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int kb = 0; kb < k_attn_tile / 16; ++kb) {
        const ptx::rocm_int2v va = vae_lds_v2i(v_smem + ptx::swizzle64(16 * dt + row, kb) + half);
        io = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, false, p[kb], io, false);
      }
      float4 u0, u1;
      __builtin_memcpy(&u0, &vs_smem[stage * k_dec_head_dim + 16 * dt + half], sizeof(u0));
      __builtin_memcpy(&u1, &vs_smem[stage * k_dec_head_dim + 16 * dt + half + 4], sizeof(u1));
      const float vs[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
      for (int v = 0; v < 8; ++v) o[dt][v] = fmaf(float(io[v]), vs[v], o[dt][v]);
    }
    if (t + 2 < n_tiles) load_stage(t + 2, (t + 2) % kStages);
    if (t + 1 < n_tiles) __syncthreads();
  }

  const float total = (l[0] + l[1]) + (l[2] + l[3]);
  const float inv_l = total > 0.f ? (1.f / total) : 0.f;
  if (r_seg >= S) return;
  __nv_bfloat16* dst = bf16_out + std::size_t(b * S + r_seg) * k_dec_dim + h * k_dec_head_dim + half;
#pragma unroll
  for (int dt = 0; dt < kSteps; ++dt) {
    alignas(16) __nv_bfloat162 out4[4];
#pragma unroll
    for (int v = 0; v < 8; v += 2) {
      out4[v / 2] = __floats2bfloat162_rn(o[dt][v] * inv_l, o[dt][v + 1] * inv_l);
    }
    static_assert(sizeof(out4) == 16);
    __builtin_memcpy(dst + 16 * dt, out4, sizeof(out4));
  }
#else
  (void)qkv; (void)rope; (void)bufs; (void)S; (void)bf16_out;
#endif
}

bool vae_is_strict_gfx12_device() {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> cached[64]{};
  int st = cached[dev].load(std::memory_order_relaxed);
  if (st == 0) {
    hipDeviceProp_t prop{};
    auto is_exact_arch = [](const char* arch, const char* target) noexcept {
      return std::strncmp(arch, target, 7) == 0 && (arch[7] == '\0' || arch[7] == ':');
    };
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        (is_exact_arch(prop.gcnArchName, "gfx1200") || is_exact_arch(prop.gcnArchName, "gfx1201"))) {
      st = 1;
    } else {
      st = -1;
    }
    cached[dev].store(st, std::memory_order_relaxed);
  }
  return st == 1;
}
#endif

template <bool IsFp8, bool OutputBf16>
void launch_dec_attend(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                       std::uint8_t* q_out, __half* s_out, int s_out_stride, __nv_bfloat16* bf16_out,
                       cudaStream_t stream) {
  if (B <= 0 || S <= 0) return;
  const DecAttnBufs bufs = carve_dec_attn(workspace, B, S);
  const dim3 pgrid(unsigned(bufs.num_tiles), unsigned(B * k_dec_heads));
  constexpr int kAttendBr = IsFp8 ? 64 : 128;
  constexpr int kAttendThreads = IsFp8 ? 128 : 256;
  const dim3 agrid(unsigned(div_up(S, kAttendBr)), unsigned(B * k_dec_heads));
  const bool use_pdl = tela::kernels::device_supports_pdl();
  ptx::configure_smem<attend_dec_quant_kernel<IsFp8, OutputBf16>, true>(0);
  prepare_kv_dec_quant_kernel<IsFp8><<<pgrid, 256, 0, stream>>>(qkv, rope, S, bufs);
  CUDA_CHECK(cudaGetLastError());
#if defined(TELA_ROCM)
  if constexpr (!IsFp8 && OutputBf16) {
    if (vae_is_strict_gfx12_device()) {
      attend_dec_wmma_bf16_gfx12<<<agrid, 256, 0, stream>>>(qkv, rope, bufs, S, bf16_out);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
#endif
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dec_quant_kernel<IsFp8, OutputBf16>, agrid, dim3(kAttendThreads), 0, stream,
                                       use_pdl, qkv, rope, bufs, S, q_out, s_out, s_out_stride, bf16_out));
}

}

std::size_t dec_attn_workspace_bytes(int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  return round_up(bh * s_pad * k_dec_head_dim, std::size_t(128)) * 2 +
         round_up(bh * num_tiles * sizeof(float), std::size_t(128)) +
         round_up(bh * num_tiles * k_dec_head_dim * sizeof(float), std::size_t(128));
}

void launch_dec_attend_quant(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                             std::uint8_t* q_out, __half* s_out, int s_out_stride, cudaStream_t stream) {
  if (ptx::device_has_fp8())
    launch_dec_attend<true, false>(qkv, rope, B, S, workspace, q_out, s_out, s_out_stride, nullptr, stream);
  else
    launch_dec_attend<false, false>(qkv, rope, B, S, workspace, q_out, s_out, s_out_stride, nullptr, stream);
}

void launch_dec_attend_bf16(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            __nv_bfloat16* out, cudaStream_t stream) {
  if (ptx::device_has_fp8())
    launch_dec_attend<true, true>(qkv, rope, B, S, workspace, nullptr, nullptr, 0, out, stream);
  else
    launch_dec_attend<false, true>(qkv, rope, B, S, workspace, nullptr, nullptr, 0, out, stream);
}

}
