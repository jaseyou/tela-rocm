#include "kernels/attn/common/ptx.cuh"
#include "kernels/flash/flash.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tela::flash {
namespace {

constexpr int k_tile = 64;
constexpr float log2_e = 1.4426950408889634f;

using namespace tela::attn::ptx;

// D=72 pads to 176 B/row (44 banks = 12 mod 32) for conflict-free 8-row smem strides; D=64/128 use swizzle_xor8 at 0 byte overhead.
template <int D>
constexpr int k_pad = (D == 72) ? 80 : D;

template <int D>
constexpr int k_row_bytes = (D == 72) ? 176 : (k_pad<D> * 2);

template <int D>
__device__ __forceinline__ uint32_t swizzle(int r, int c) {
  if constexpr (D == 72) {
    return uint32_t(r * k_row_bytes<D> + (c << 4));
  } else {
    return swizzle_xor8(r, c, k_row_bytes<D>);
  }
}

template <class T>
struct Traits;

template <>
struct Traits<__nv_bfloat16> {
  using Vec2 = __nv_bfloat162;
  static __device__ __forceinline__ float to_f(const __nv_bfloat16& v) { return __bfloat162float(v); }
  static __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __bfloat1622float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2bfloat162_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_bf16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(d, a, b0, b1);
  }
};

template <>
struct Traits<__half> {
  using Vec2 = __half2;
  static __device__ __forceinline__ float to_f(const __half& v) { return __half2float(v); }
  static __device__ __forceinline__ __half from_f(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __half22float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2half2_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_f16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_f16(d, a, b0, b1);
  }
};

template <int D, class T>
__device__ __forceinline__ void copy_head(T* dst, const T* src, int lane, T* dst2 = nullptr) {
  if constexpr (D == 64) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(src)[lane];
    reinterpret_cast<uint32_t*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint32_t*>(dst2)[lane] = v;
  } else if constexpr (D == 128) {
    const uint2 v = reinterpret_cast<const uint2*>(src)[lane];
    reinterpret_cast<uint2*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint2*>(dst2)[lane] = v;
  } else {
    if (lane < D / 8) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[lane];
      reinterpret_cast<uint4*>(dst)[lane] = v;
      if (dst2 != nullptr) reinterpret_cast<uint4*>(dst2)[lane] = v;
    }
  }
}

template <int D, class T>
__device__ __forceinline__ float rope_elem(const float* frow, const float2* s_rope, int p, int d) {
  if (d < p) {
    const float2 cs = s_rope[d];
    return fmaf(frow[d], cs.x, -(frow[d + p] * cs.y));
  }
  if (d < 2 * p) {
    const float2 cs = s_rope[d - p];
    return fmaf(frow[d - p], cs.y, frow[d] * cs.x);
  }
  return frow[d];
}

template <int D, class T>
__global__ void __launch_bounds__(256) prepare_kernel(Args a) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int warps = 8;
  __shared__ float fmem[warps][D];
  __shared__ float2 s_rope[D / 2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * warps + warp;
  const int max_rows = max(a.rows, a.kv_rows);
  const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);

  if (has_rope) {
    if (r < max_rows && tid < a.rope_pairs) s_rope[tid] = a.rope[std::size_t(r) * a.rope_pairs + tid];
    __syncthreads();
  }
  if (r >= max_rows || slot >= total_heads) return;

  const bool paired_qk = (a.q_heads == a.kv_heads && a.kv_out == nullptr && a.kv_rows == a.rows);
  bool is_q = false;
  int h = 0;
  if (paired_qk) {
    is_q = (slot & 1) == 0;
    h = slot >> 1;
  } else if (slot >= a.q_heads + a.kv_heads) {
    if (r >= a.kv_rows) return;
    h = slot - a.q_heads - a.kv_heads;
    const T* src = reinterpret_cast<const T*>(a.v) + std::size_t(r) * a.kv_row_stride + std::size_t(h) * a.kv_head_stride;
    T* dst = reinterpret_cast<T*>(a.kv_out) + (std::size_t(a.kv_heads + h) * a.kv_rows + r) * D;
    copy_head<D, T>(dst, src, lane);
    return;
  } else {
    is_q = slot < a.q_heads;
    h = is_q ? slot : slot - a.q_heads;
    if (r >= (is_q ? a.rows : a.kv_rows)) return;
  }

  if (is_q && a.norm == Norm::none && !has_rope) return;

  const long long r_stride = is_q ? a.row_stride : a.kv_row_stride;
  const long long h_stride = is_q ? a.head_stride : a.kv_head_stride;
  T* ptr = reinterpret_cast<T*>(is_q ? a.q : a.k) + std::size_t(r) * r_stride + std::size_t(h) * h_stride;
  T* kv_dst = (!is_q && a.kv_out != nullptr) ? (reinterpret_cast<T*>(a.kv_out) + (std::size_t(h) * a.kv_rows + r) * D) : nullptr;

  if (!is_q && a.norm == Norm::none && !has_rope) {
    if (kv_dst != nullptr) copy_head<D, T>(kv_dst, ptr, lane);
    return;
  }

  float ss = 0.f;
  if constexpr (D == 64) {
    const float2 fv = Tr::to_f2(reinterpret_cast<const Vec2*>(ptr)[lane]);
    ss = fv.x * fv.x + fv.y * fv.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    }
    float x0 = fv.x, x1 = fv.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const float2 wv = Tr::to_f2(reinterpret_cast<const Vec2*>(is_q ? a.q_norm : a.k_norm)[lane]);
      x0 = x0 * inv * wv.x;
      x1 = x1 * inv * wv.y;
    }
    if (!has_rope) {
      const Vec2 out = Tr::from_f2(x0, x1);
      reinterpret_cast<Vec2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][2 * lane] = x0;
    fmem[warp][2 * lane + 1] = x1;
    __syncwarp();
    const int p = a.rope_pairs;
    const Vec2 out = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane),
                                 rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane + 1));
    reinterpret_cast<Vec2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
  } else if constexpr (D == 128) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const Vec2* v2 = reinterpret_cast<const Vec2*>(&raw);
    const float2 f0 = Tr::to_f2(v2[0]);
    const float2 f1 = Tr::to_f2(v2[1]);
    ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 128.f) + a.eps);
    }
    float x0 = f0.x, x1 = f0.y, x2 = f1.x, x3 = f1.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
      x2 *= inv;
      x3 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const uint2 wraw = reinterpret_cast<const uint2*>(is_q ? a.q_norm : a.k_norm)[lane];
      const Vec2* w2 = reinterpret_cast<const Vec2*>(&wraw);
      const float2 wf0 = Tr::to_f2(w2[0]);
      const float2 wf1 = Tr::to_f2(w2[1]);
      x0 = x0 * inv * wf0.x;
      x1 = x1 * inv * wf0.y;
      x2 = x2 * inv * wf1.x;
      x3 = x3 * inv * wf1.y;
    }
    if (!has_rope) {
      uint2 out;
      auto* op = reinterpret_cast<Vec2*>(&out);
      op[0] = Tr::from_f2(x0, x1);
      op[1] = Tr::from_f2(x2, x3);
      reinterpret_cast<uint2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][4 * lane] = x0;
    fmem[warp][4 * lane + 1] = x1;
    fmem[warp][4 * lane + 2] = x2;
    fmem[warp][4 * lane + 3] = x3;
    __syncwarp();
    const int p = a.rope_pairs;
    uint2 out;
    auto* op = reinterpret_cast<Vec2*>(&out);
    op[0] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 1));
    op[1] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 2),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 3));
    reinterpret_cast<uint2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
  } else {
    __shared__ __align__(16) T bmem[warps][D];
    if (lane < D / 8) reinterpret_cast<uint4*>(bmem[warp])[lane] = reinterpret_cast<const uint4*>(ptr)[lane];
    __syncwarp();
    float vals[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        const float x = Tr::to_f(bmem[warp][d]);
        vals[i] = x;
        ss += x * x;
      }
    }
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss / float(D) + a.eps);
    }
    const T* w = (a.norm == Norm::rms_weight) ? reinterpret_cast<const T*>(is_q ? a.q_norm : a.k_norm) : nullptr;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        float x = vals[i];
        if (a.norm == Norm::rms) x *= inv;
        else if (a.norm == Norm::rms_weight) x = x * inv * Tr::to_f(w[d]);
        fmem[warp][d] = x;
      }
    }
    __syncwarp();
    if (has_rope) {
      const int p = a.rope_pairs;
      for (int j = lane; j < p; j += 32) {
        const float2 cs = s_rope[j];
        const float x1 = fmem[warp][j];
        const float x2 = fmem[warp][j + p];
        bmem[warp][j] = Tr::from_f(x1 * cs.x - x2 * cs.y);
        bmem[warp][j + p] = Tr::from_f(x2 * cs.x + x1 * cs.y);
      }
      for (int d = 2 * p + lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    } else {
      for (int d = lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    }
    __syncwarp();
    copy_head<D, T>(ptr, bmem[warp], lane, kv_dst);
  }
}

template <int D, int k_iters, class T>
__device__ __forceinline__ void compute_qk(uint32_t k_smem, const uint32_t (&qa)[k_iters][4], int k_key_in_16,
                                           int k_chunk_half, float (&s)[8][4]) {
  using Tr = Traits<T>;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
  uint32_t b[2][4];
  ldsm4(b[0], k_smem + swizzle<D>(k_key_in_16, k_chunk_half));
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      const int cur = (kc * 4 + nt2) & 1;
      const int nxt_idx = kc * 4 + nt2 + 1;
      if (nxt_idx < k_iters * 4) {
        const int nkc = nxt_idx >> 2;
        const int nnt2 = nxt_idx & 3;
        ldsm4(b[cur ^ 1], k_smem + swizzle<D>(nnt2 * 16 + k_key_in_16, 2 * nkc + k_chunk_half));
      }
      Tr::mma(s[2 * nt2], qa[kc], b[cur][0], b[cur][1]);
      Tr::mma(s[2 * nt2 + 1], qa[kc], b[cur][2], b[cur][3]);
    }
  }
}

template <int D, int k_iters, int o_ntiles, class T>
__device__ __forceinline__ void accumulate_pv_interleaved(uint32_t v_smem, const float (&s)[8][4], float scale_log2,
                                                          const float (&m)[2], float (&l)[2], int lane,
                                                          uint32_t (&pa)[2][4], float (&sum)[2],
                                                          float (&o)[o_ntiles][4]) {
  using Tr = Traits<T>;
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;
  const float ref0 = -m[0], ref1 = -m[1];
  uint32_t b[2][4];
  ldsm4_t(b[0], v_smem + swizzle<D>(v_key_in_16, v_chunk_half));
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int pcur = kk & 1;
#pragma unroll
    for (int dp = 0; dp < k_iters; ++dp) {
      const int idx = kk * k_iters + dp;
      const int bcur = idx & 1;
      const int nxt = idx + 1;
      if (nxt < 4 * k_iters) {
        const int nkk = nxt / k_iters;
        const int ndp = nxt - nkk * k_iters;
        ldsm4_t(b[bcur ^ 1], v_smem + swizzle<D>(16 * nkk + v_key_in_16, 2 * ndp + v_chunk_half));
      }
      if (dp == 0 && kk + 1 < 4) {
        pack_p_chunk<Traits<T>::pack2>(s, kk + 1, scale_log2, ref0, ref1, sum, pa[pcur ^ 1]);
      }
      Tr::mma(o[2 * dp], pa[pcur], b[bcur][0], b[bcur][1]);
      Tr::mma(o[2 * dp + 1], pa[pcur], b[bcur][2], b[bcur][3]);
    }
  }
  l[0] += sum[0];
  l[1] += sum[1];
}

// SMEM rings: D=64 uses 3 stages (48 KB), D=72 uses 2 (44 KB, min_ctas=1 at 8 warps for 0 spills), D=128 uses 3 half-tile slots (48 KB).
template <int D, int warps>
constexpr int kv_stages_for = (D == 64) ? 3 : (D == 72 ? 2 : 0);

template <int D, int warps>
constexpr int smem_bytes_for =
    (D == 128) ? (3 * k_tile * k_row_bytes<D>) : (kv_stages_for<D, warps> * 2 * k_tile * k_row_bytes<D>);

template <int D, int warps>
constexpr int min_ctas_for = (D == 64) ? 2 : ((D == 72 && warps == 8) ? 1 : (warps == 4 ? 2 : 1));

template <int D, int warps, bool is_causal, class T>
__global__ void __launch_bounds__(warps * 32, (min_ctas_for<D, warps>)) attend_kernel(Args a, int max_tiles) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int D_pad = k_pad<D>;
  constexpr int threads = warps * 32;
  constexpr int Br = warps * 16;
  constexpr int chunks = D_pad / 8;
  constexpr int valid_chunks = D / 8;
  constexpr int k_iters = D_pad / 16;
  constexpr int o_ntiles = D_pad / 8;
  constexpr int out_ntiles = D / 8;
  constexpr int half_bytes = k_tile * k_row_bytes<D>;
  constexpr int stages = kv_stages_for<D, warps>;
  const float scale_log2 = (1.f / sqrtf(float(D))) * log2_e;
  const float bias_to_logit = sqrtf(float(D));  // ln(w) -> unscaled logit; softmax applies scale_log2

  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int seg_info[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h = blockIdx.y;
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * Br;
  if (a.segments != nullptr && a.segment_count > 1) {
    if (tid == 0) {
      int acc = 0, sb = 0, se = 0, ql = -1;
      for (int s = 0; s < a.segment_count; ++s) {
        const int b = a.segments[s];
        const int e = a.segments[s + 1];
        const int nt = (e - b + Br - 1) / Br;
        if (tile_idx < acc + nt) {
          sb = b;
          se = e;
          ql = (tile_idx - acc) * Br;
          break;
        }
        acc += nt;
      }
      seg_info[0] = sb;
      seg_info[1] = se;
      seg_info[2] = ql;
    }
    __syncthreads();
    seg_begin = seg_info[0];
    seg_end = seg_info[1];
    q_local0 = seg_info[2];
    if (q_local0 < 0) return;
  } else {
    if (q_local0 >= seg_end) return;
  }

  const int seg_len = seg_end - seg_begin;
  const uint32_t base = to_smem(smem);

  {
    const T* q_seg = reinterpret_cast<const T*>(a.q) + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
    constexpr int q_chunks = Br * chunks;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += threads) {
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const int ql = q_local0 + r;
      const bool valid = (ql < seg_len) && (c < valid_chunks);
      const T* src = valid ? (q_seg + std::size_t(ql) * a.row_stride + c * 8) : q_seg;
      cp_async16_z(base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  uint32_t qa[k_iters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc)
      ldsm4(qa[kc], base + swizzle<D>(warp * 16 + row_in_16, 2 * kc + half));
  }
  __syncthreads();

  const int kv_len = (a.segments != nullptr && a.segment_count > 1) ? seg_len : a.kv_rows;
  const T* k_ptr = reinterpret_cast<const T*>(a.k);
  const T* v_ptr = reinterpret_cast<const T*>(a.v);
  const T* p_ptr = reinterpret_cast<const T*>(a.prefix);
  const int prefix_rows = (p_ptr != nullptr && a.prefix_rows > 0) ? a.prefix_rows : 0;
  const int n_prefix_tiles = (prefix_rows + k_tile - 1) / k_tile;
  const int max_seg_k = is_causal ? min(kv_len, q_local0 + Br) : kv_len;
  const int total_tiles = n_prefix_tiles + (max_seg_k + k_tile - 1) / k_tile;

  const int p_stride = (a.prefix_stride > 0) ? a.prefix_stride : prefix_rows;
  const T* pk_base = (prefix_rows > 0) ? (p_ptr + std::size_t(kv_h) * p_stride * D) : k_ptr;
  const T* pv_base = (prefix_rows > 0) ? (p_ptr + std::size_t(a.kv_heads + kv_h) * p_stride * D) : v_ptr;
  const T* sk_base = k_ptr + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;
  const T* sv_base = v_ptr + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;

  constexpr int kv_chunks = k_tile * chunks;
  constexpr int kv_steps = (kv_chunks + threads - 1) / threads;

  auto issue_tile = [&](const T* src_base, int k0, int row_limit, std::size_t stride, uint32_t slot_base) {
    const bool full_rows = (k0 + k_tile <= row_limit);
    const T* tile_ptr = src_base + std::size_t(k0) * stride;
#pragma unroll
    for (int st = 0; st < kv_steps; ++st) {
      const int idx = tid + st * threads;
      if (kv_chunks % threads != 0 && idx >= kv_chunks) break;
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = (full_rows || (k0 + r < row_limit)) && (c < valid_chunks);
      const T* src = valid ? (tile_ptr + std::size_t(r) * stride + c * 8) : src_base;
      cp_async16_z(slot_base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
  };

  auto issue_half = [&](int t, bool is_v, uint32_t slot_base) {
    if (t < n_prefix_tiles) {
      issue_tile(is_v ? pv_base : pk_base, t * k_tile, prefix_rows, std::size_t(D), slot_base);
      return;
    }
    issue_tile(is_v ? sv_base : sk_base, (t - n_prefix_tiles) * k_tile, kv_len, std::size_t(a.kv_row_stride), slot_base);
  };

  float o[o_ntiles][4];
#pragma unroll
  for (int nt = 0; nt < o_ntiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  auto mask_tail = [&](int k0, int limit, float (&s)[8][4]) {
    if (k0 + k_tile <= limit) return;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = k0 + nt * 8 + 2 * t4;
      if (c0 >= limit) s[nt][0] = s[nt][2] = -INFINITY;
      if (c0 + 1 >= limit) s[nt][1] = s[nt][3] = -INFINITY;
    }
  };

  // `limit` is one past this tile's last real key: the lanes beyond it hold -INFINITY from the mask,
  // and a +INFINITY or NaN read past `key_bias` would turn that into NaN instead of leaving it alone.
  auto add_bias = [&](int key0, int limit, float (&s)[8][4]) {
    const int q_row_0 = seg_begin + q_local0 + warp * 16 + gid;
    const int q_row_1 = q_row_0 + 8;
    const bool hot_0 = q_row_0 >= a.bias_row0 && q_row_0 < a.bias_row1;
    const bool hot_1 = q_row_1 >= a.bias_row0 && q_row_1 < a.bias_row1;
    if (!hot_0 && !hot_1) return;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = key0 + nt * 8 + 2 * t4;
      const float b0 = c0 < limit ? a.key_bias[c0] * bias_to_logit : 0.f;
      const float b1 = c0 + 1 < limit ? a.key_bias[c0 + 1] * bias_to_logit : 0.f;
      if (hot_0) s[nt][0] += b0, s[nt][1] += b1;
      if (hot_1) s[nt][2] += b0, s[nt][3] += b1;
    }
  };

  auto apply_mask = [&](int t, float (&s)[8][4]) {
    if (t < n_prefix_tiles) {
      mask_tail(t * k_tile, prefix_rows, s);
      if (a.key_bias != nullptr) add_bias(t * k_tile, prefix_rows, s);
      return;
    }
    const int k0 = (t - n_prefix_tiles) * k_tile;
    if constexpr (is_causal) {
      if (k0 + k_tile - 1 > q_local0 || k0 + k_tile > kv_len) {
        const int q_row_0 = q_local0 + warp * 16 + gid;
        const int q_row_1 = q_row_0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          const int c1 = c0 + 1;
          if (c0 > q_row_0 || c0 >= kv_len) s[nt][0] = -INFINITY;
          if (c1 > q_row_0 || c1 >= kv_len) s[nt][1] = -INFINITY;
          if (c0 > q_row_1 || c0 >= kv_len) s[nt][2] = -INFINITY;
          if (c1 > q_row_1 || c1 >= kv_len) s[nt][3] = -INFINITY;
        }
      }
    } else {
      mask_tail(k0, kv_len, s);
    }
    if (a.key_bias != nullptr) add_bias(prefix_rows + k0, prefix_rows + kv_len, s);
  };

  if constexpr (stages > 0) {
    constexpr int stage_bytes = 2 * half_bytes;
#pragma unroll
    for (int st = 0; st < stages - 1; ++st) {
      if (st < total_tiles) {
        const uint32_t sbase = base + uint32_t(st * stage_bytes);
        issue_half(st, false, sbase);
        issue_half(st, true, sbase + half_bytes);
      }
      cp_commit();
    }
    int slot = 0, next_slot = stages - 1;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (t + stages - 1 < total_tiles) {
        const uint32_t nbase = base + uint32_t(next_slot * stage_bytes);
        issue_half(t + stages - 1, false, nbase);
        issue_half(t + stages - 1, true, nbase + half_bytes);
      }
      cp_commit();
      next_slot = (next_slot + 1 == stages) ? 0 : (next_slot + 1);

      const uint32_t cur = base + uint32_t(slot * stage_bytes);
      float s[8][4];
      compute_qk<D, k_iters, T>(cur, qa, (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa[2][4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<Traits<T>::pack2>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);
      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(cur + half_bytes, s, scale_log2, m, l, lane, pa, sum, o);
      slot = (slot + 1 == stages) ? 0 : (slot + 1);
    }
    cp_wait<0>();
  } else {
    if (total_tiles > 0) issue_half(0, false, base);
    cp_commit();
    if (total_tiles > 0) issue_half(0, true, base + half_bytes);
    cp_commit();

    int sk = 0, sv = 1, sf = 2;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, false, base + uint32_t(sf * half_bytes));
      cp_commit();

      float s[8][4];
      compute_qk<D, k_iters, T>(base + uint32_t(sk * half_bytes), qa, (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa[2][4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<Traits<T>::pack2>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);

      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, true, base + uint32_t(sk * half_bytes));
      cp_commit();

      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(base + uint32_t(sv * half_bytes), s, scale_log2, m, l, lane,
                                                         pa, sum, o);
      const int old_sk = sk, old_sv = sv, old_sf = sf;
      sk = old_sf;
      sv = old_sk;
      sf = old_sv;
    }
    cp_wait<0>();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
  T* o_ptr = reinterpret_cast<T*>(a.out);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q_local0 + warp * 16 + gid + 8 * rr;
    if (ql >= seg_len) continue;
    const int qg = seg_begin + ql;
    const float inv = l[rr] > 0.f ? (1.f / l[rr]) : 0.f;
    T* dst = o_ptr + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < out_ntiles; ++nt) {
      *reinterpret_cast<Vec2*>(dst + nt * 8) = Tr::from_f2(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

#if defined(TELA_ROCM)

#if defined(__gfx1201__) || defined(__gfx1200__)
#define TELA_FLASH64_ROCM_GFX12 1
#else
#define TELA_FLASH64_ROCM_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TELA_FLASH64_ROCM_GFX11 1
#else
#define TELA_FLASH64_ROCM_GFX11 0
#endif

[[maybe_unused]] constexpr int k_rocm64_d = 64;
constexpr int k_rocm64_br = 128;  // 8 warps * 16 Q rows
[[maybe_unused]] constexpr int k_rocm64_bc = 64;   // 64 KV tokens per tile
constexpr int k_rocm64_nt = 256;  // 8 warps * 32 lanes

// 16 KiB 总 LDS：前导 Q 暂存与主循环双独立 K/V_t 缓冲复用，仅需每块 2 次同步且零 bank 冲突
struct RocmFlash64Smem {
  union {
    alignas(128) uint4 q[128][8];  // 16 KiB: 128 Q rows * 8 uint4 (8 路 XOR 交错)
    struct {
      alignas(128) uint4 k[512];   // 8 KiB: K[64][8] uint4 (8 路 XOR 交错)
      alignas(128) uint4 vt[512];  // 8 KiB: V_t[64][8] uint4 (双重 XOR 交错)
    } kv;
  };
};
static_assert(sizeof(RocmFlash64Smem) == 16384);

template <class T>
struct RocmWmma64Traits;

template <>
struct RocmWmma64Traits<__nv_bfloat16> {
  using Elem = short;
#if TELA_FLASH64_ROCM_GFX12
  using Vec = rocm_bf16_8;
  static __device__ __forceinline__ rocm_float8 wmma(Vec b, Vec a, rocm_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b, a, c);
  }
#elif TELA_FLASH64_ROCM_GFX11
  using Vec = rocm_bf16_16;
  static __device__ __forceinline__ rocm_float8 wmma(Vec b, Vec a, rocm_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b, a, c);
  }
#endif
  static __device__ __forceinline__ Elem from_f_elem(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const short*>(&b);
  }
};

template <>
struct RocmWmma64Traits<__half> {
  using Elem = _Float16;
#if TELA_FLASH64_ROCM_GFX12
  using Vec = rocm_half8;
  static __device__ __forceinline__ rocm_float8 wmma(Vec b, Vec a, rocm_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b, a, c);
  }
#elif TELA_FLASH64_ROCM_GFX11
  using Vec = rocm_half16;
  static __device__ __forceinline__ rocm_float8 wmma(Vec b, Vec a, rocm_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a, c);
  }
#endif
  static __device__ __forceinline__ Elem from_f_elem(float v) {
    const __half h = __float2half_rn(v);
    return *reinterpret_cast<const _Float16*>(&h);
  }
};

#if TELA_FLASH64_ROCM_GFX11
template <class Vec16>
__device__ __forceinline__ Vec16 rocm_join_vec16(uint4 lo, uint4 hi) {
  uint4 pair[2] = {lo, hi};
  return *reinterpret_cast<const Vec16*>(pair);
}
#endif

template <class T>
__device__ __forceinline__ uint4 rocm64_load_u4(const T* __restrict__ base, long long row_stride, int row_limit,
                                                int row, int c_u4) {
  if (row >= row_limit) return make_uint4(0u, 0u, 0u, 0u);
  return *reinterpret_cast<const uint4*>(base + std::size_t(row) * row_stride + c_u4 * 8);
}

template <bool is_causal, class T>
__global__ void __launch_bounds__(k_rocm64_nt, 2)
attend_d64_rocm_kernel(Args a, int max_tiles) {
#if TELA_FLASH64_ROCM_GFX12 || TELA_FLASH64_ROCM_GFX11
  using Tr = Traits<T>;
  using RTr = RocmWmma64Traits<T>;
  constexpr bool kGfx12 = (TELA_FLASH64_ROCM_GFX12 != 0);
  const float scale_log2 = (1.f / 8.f) * log2_e;  // 1 / sqrt(64) = 1 / 8

  __shared__ RocmFlash64Smem sm;
  __shared__ int seg_info[4];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int h = int(blockIdx.y);
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * k_rocm64_br;
  if (a.segments != nullptr && a.segment_count > 1) {
    if (tid == 0) {
      int acc = 0, sb = 0, se = 0, ql = -1;
      for (int s = 0; s < a.segment_count; ++s) {
        const int b = a.segments[s];
        const int e = a.segments[s + 1];
        const int nt = (e - b + k_rocm64_br - 1) / k_rocm64_br;
        if (tile_idx < acc + nt) {
          sb = b;
          se = e;
          ql = (tile_idx - acc) * k_rocm64_br;
          break;
        }
        acc += nt;
      }
      seg_info[0] = sb;
      seg_info[1] = se;
      seg_info[2] = ql;
    }
    __syncthreads();
    seg_begin = seg_info[0];
    seg_end = seg_info[1];
    q_local0 = seg_info[2];
    if (q_local0 < 0) return;
  } else {
    if (q_local0 >= seg_end) return;
  }

  const int seg_len = seg_end - seg_begin;
  const int kv_len = (a.segments != nullptr && a.segment_count > 1) ? seg_len : a.kv_rows;
  const int kv_cta_end = is_causal ? min(kv_len, q_local0 + k_rocm64_br) : kv_len;
  const int n_tiles = (kv_cta_end + k_rocm64_bc - 1) / k_rocm64_bc;

  const T* const q_seg =
      reinterpret_cast<const T*>(a.q) + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
  const T* const k_seg =
      reinterpret_cast<const T*>(a.k) + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;
  const T* const v_seg =
      reinterpret_cast<const T*>(a.v) + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;

  // 1. 装载 Q[128][64] 到 16 KiB LDS，再零 bank 冲突载入每 warp 原生 WMMA 寄存器 q_reg[4]
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int id = tid + u * k_rocm64_nt;
    const int r = id >> 3;
    const int c = id & 7;
    sm.q[r][c ^ (r & 7)] = rocm64_load_u4(q_seg, a.row_stride, seg_len, q_local0 + r, c);
  }
  __syncthreads();

  const int q_sm_row = warp * 16 + m_idx;
  const int swz_m = m_idx & 7;
  typename RTr::Vec q_reg[4];
#if TELA_FLASH64_ROCM_GFX12
    using Vec2 = typename Tr::Vec2;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 u = sm.q[q_sm_row][(kk * 2 + k_hi) ^ swz_m];
    q_reg[kk] = *reinterpret_cast<const typename RTr::Vec*>(&u);
  }
#else
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 lo = sm.q[q_sm_row][(kk * 2) ^ swz_m];
    const uint4 hi = sm.q[q_sm_row][(kk * 2 + 1) ^ swz_m];
    q_reg[kk] = rocm_join_vec16<typename RTr::Vec>(lo, hi);
  }
#endif

  // 预取 K[0] 与 Q 同步重叠
  uint4 k_reg[2];
  if (n_tiles > 0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * k_rocm64_nt;
      k_reg[i] = rocm64_load_u4(k_seg, a.kv_row_stride, kv_cta_end, idx >> 3, idx & 7);
    }
  }
  __syncthreads();

  const int q_local = q_local0 + q_sm_row;
  const int v_rr = tid >> 3;      // 0..31（行对 2*v_rr, 2*v_rr+1）
  const int v_cu4 = tid & 7;      // 0..7（d 块 8*v_cu4 .. +7）
  const int v_col_u4 = v_rr >> 2; // 0..7
  const int v_win = v_rr & 3;     // 0..3
  const int m_hi = m_idx >> 3;

  rocm_float8 o_acc[4];
#pragma unroll
  for (int dp = 0; dp < 4; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = -1e38f;
  float l_sum = 0.f;

#pragma unroll 1
  for (int t_idx = 0; t_idx < n_tiles; ++t_idx) {
    const int j0 = t_idx * k_rocm64_bc;
    const bool is_last = (t_idx + 1 == n_tiles);

    // 2. 写入 K[t]（8 路 XOR 交错，0 bank 冲突），同时发射 V[t] 全局预取
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * k_rocm64_nt;
      const int kr = idx >> 3;
      const int c = (idx & 7) ^ (kr & 7);
      sm.kv.k[kr * 8 + c] = k_reg[i];
    }
    const uint4 v_lo = rocm64_load_u4(v_seg, a.kv_row_stride, kv_cta_end, j0 + 2 * v_rr, v_cu4);
    const uint4 v_hi = rocm64_load_u4(v_seg, a.kv_row_stride, kv_cta_end, j0 + 2 * v_rr + 1, v_cu4);
    __syncthreads();

    // 3. Q·K^T：原生零重排 v_wmma_f32_16x16x16_{bf16,f16}
    rocm_float8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if TELA_FLASH64_ROCM_GFX12
    uint4 kb_cur[4], kb_nxt[4];
    {
      const int c0 = (0 * 2 + k_hi) ^ swz_m;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) kb_cur[nt] = sm.kv.k[(nt * 16 + m_idx) * 8 + c0];
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      if (kk + 1 < 4) {
        const int c_nxt = ((kk + 1) * 2 + k_hi) ^ swz_m;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) kb_nxt[nt] = sm.kv.k[(nt * 16 + m_idx) * 8 + c_nxt];
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const typename RTr::Vec kb = *reinterpret_cast<const typename RTr::Vec*>(&kb_cur[nt]);
        acc[nt] = RTr::wmma(kb, q_reg[kk], acc[nt]);
      }
      __builtin_amdgcn_sched_barrier(0);
      if (kk + 1 < 4) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) kb_cur[nt] = kb_nxt[nt];
      }
    }
#else
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int c0 = (kk * 2) ^ swz_m;
      const int c1 = (kk * 2 + 1) ^ swz_m;
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int k_row_off = ((grp * 2 + j) * 16 + m_idx) * 8;
          lo[j] = sm.kv.k[k_row_off + c0];
          hi[j] = sm.kv.k[k_row_off + c1];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[grp * 2 + j] = RTr::wmma(rocm_join_vec16<typename RTr::Vec>(lo[j], hi[j]), q_reg[kk], acc[grp * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif

    // 4. 在线 Softmax（全掩码安全，无 NaN）
    float tile_max = -1e38f;
    const bool need_mask = (j0 + k_rocm64_bc > kv_len) || (is_causal && (j0 + k_rocm64_bc - 1 > q_local0));
    if (!need_mask) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float s = acc[nt][i] * scale_log2;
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
          const bool ok = (k_tok < kv_len) && (!is_causal || k_tok <= q_local);
          const float s = ok ? (acc[nt][i] * scale_log2) : -1e38f;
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
      for (int dp = 0; dp < 4; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }

    typename RTr::Vec p_reg[4];
    float tile_sum = 0.f;
#if TELA_FLASH64_ROCM_GFX12
    using Vec2 = typename Tr::Vec2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        p_reg[nt][i] = RTr::from_f_elem(w);
        tile_sum += w;
      }
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      typename RTr::Elem w_loc[8], w_peer[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float w = (acc[nt][i] > -1e30f) ? exp2f(acc[nt][i] - m_max) : 0.f;
        w_loc[i] = RTr::from_f_elem(w);
        tile_sum += w;
      }
      std::uint32_t loc_u32[4], peer_u32[4];
      *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(w_loc);
#pragma unroll
      for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
      *reinterpret_cast<uint4*>(w_peer) = *reinterpret_cast<const uint4*>(peer_u32);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        p_reg[nt][2 * i] = k_hi ? w_peer[i] : w_loc[i];
        p_reg[nt][2 * i + 1] = k_hi ? w_loc[i] : w_peer[i];
      }
    }
#endif
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += tile_sum;

    // 5. 将 V[t] 打包 32-bit 原地转置写入独立的 sm.kv.vt（无需额外 barrier）
    {
      const std::uint16_t* s0 = reinterpret_cast<const std::uint16_t*>(&v_lo);
      const std::uint16_t* s1 = reinterpret_cast<const std::uint16_t*>(&v_hi);
      const int d_base = v_cu4 * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = d_base + k;
        const int swz_c = v_col_u4 ^ k ^ v_cu4;
        const std::uint32_t packed = static_cast<std::uint32_t>(s0[k]) | (static_cast<std::uint32_t>(s1[k]) << 16);
        reinterpret_cast<std::uint32_t*>(&sm.kv.vt[d * 8 + swz_c])[v_win] = packed;
      }
    }

    // 发射 K[t+1] 预取与后续 P·V 重叠
    if (!is_last) {
      const int j_nxt = j0 + k_rocm64_bc;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * k_rocm64_nt;
        k_reg[i] = rocm64_load_u4(k_seg, a.kv_row_stride, kv_cta_end, j_nxt + (idx >> 3), idx & 7);
      }
    }
    __syncthreads();

    // 6. P·V：原生零重排 v_wmma_f32_16x16x16_{bf16,f16} + 双缓冲 LDS 预取
#if TELA_FLASH64_ROCM_GFX12
    uint4 vb_cur[4], vb_nxt[4];
    {
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        const int d = dp * 16 + m_idx;
        const int swz_c = (0 * 2 + k_hi) ^ swz_m ^ (dp * 2 + m_hi);
        vb_cur[dp] = sm.kv.vt[d * 8 + swz_c];
      }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      if (nt + 1 < 4) {
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          const int d = dp * 16 + m_idx;
          const int swz_c = ((nt + 1) * 2 + k_hi) ^ swz_m ^ (dp * 2 + m_hi);
          vb_nxt[dp] = sm.kv.vt[d * 8 + swz_c];
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        const typename RTr::Vec vb = *reinterpret_cast<const typename RTr::Vec*>(&vb_cur[dp]);
        o_acc[dp] = RTr::wmma(vb, p_reg[nt], o_acc[dp]);
      }
      __builtin_amdgcn_sched_barrier(0);
      if (nt + 1 < 4) {
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) vb_cur[dp] = vb_nxt[dp];
      }
    }
#else
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        uint4 lo[2], hi[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int dp = grp * 2 + j;
          const int d = dp * 16 + m_idx;
          const int mask_d = swz_m ^ (dp * 2 + m_hi);
          lo[j] = sm.kv.vt[d * 8 + ((nt * 2) ^ mask_d)];
          hi[j] = sm.kv.vt[d * 8 + ((nt * 2 + 1) ^ mask_d)];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          o_acc[grp * 2 + j] =
              RTr::wmma(rocm_join_vec16<typename RTr::Vec>(lo[j], hi[j]), p_reg[nt], o_acc[grp * 2 + j]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
  }

  // 7. 直接从寄存器合并写回输出（0 LDS 中转）
  if (q_local < seg_len) {
    const int qg = seg_begin + q_local;
    const float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
    T* dst = reinterpret_cast<T*>(a.out) + std::size_t(qg) * (a.q_heads * k_rocm64_d) + std::size_t(h) * k_rocm64_d;
#if TELA_FLASH64_ROCM_GFX12
    using Vec2 = typename Tr::Vec2;
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      Vec2 out4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out4[i] = Tr::from_f2(o_acc[dp][2 * i] * inv_l, o_acc[dp][2 * i + 1] * inv_l);
      }
      *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out4);
    }
#else
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      T loc_v[8], peer_v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) loc_v[i] = Tr::from_f(o_acc[dp][i] * inv_l);
      std::uint32_t loc_u32[4], peer_u32[4];
      *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(loc_v);
#pragma unroll
      for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
      *reinterpret_cast<uint4*>(peer_v) = *reinterpret_cast<const uint4*>(peer_u32);
      T out8[8];
      const int base = k_hi * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out8[2 * i] = k_hi ? peer_v[base + i] : loc_v[base + i];
        out8[2 * i + 1] = k_hi ? loc_v[base + i] : peer_v[base + i];
      }
      *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out8);
    }
#endif
  }
#else
  (void)a;
  (void)max_tiles;
#endif
}

bool rocm_use_native_d64() noexcept {
  static const bool legacy_off = []() {
    const char* legacy = std::getenv("TELA_ROCM_FLASH64_LEGACY");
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

template <bool is_causal, class T>
void launch_attend_d64_rocm(const Args& a, cudaStream_t stream) {
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (k_rocm64_br - 1)) / k_rocm64_br;
  if (max_tiles <= 0) return;
  const dim3 grid(unsigned(max_tiles), unsigned(a.q_heads));
  attend_d64_rocm_kernel<is_causal, T><<<grid, k_rocm64_nt, 0, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

#endif  // defined(TELA_ROCM)

template <int D, int warps, bool is_causal, class T>
void launch_attend(const Args& a, cudaStream_t stream) {
  constexpr int bytes = smem_bytes_for<D, warps>;
  if constexpr (bytes >= 32 * 1024) configure_smem<attend_kernel<D, warps, is_causal, T>, true>(bytes);
  constexpr int Br = warps * 16;
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (Br - 1)) / Br;
  if (max_tiles <= 0) return;
  const dim3 grid(max_tiles, a.q_heads);
  attend_kernel<D, warps, is_causal, T><<<grid, warps * 32, bytes, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, class T>
void run_for_dim(const Args& a, cudaStream_t stream) {
  const bool need_prepare = (a.norm != Norm::none) || (a.rope != nullptr && a.rope_pairs > 0) || (a.kv_out != nullptr);
  if (need_prepare) {
    const int eff_kv_rows = a.kv_rows > 0 ? a.kv_rows : a.rows;
    const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
    const dim3 grid(std::max(a.rows, eff_kv_rows), (total_heads + 7) / 8);
    prepare_kernel<D, T><<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }
  if (a.prepare_only) return;

#if defined(TELA_ROCM)
  if constexpr (D == 64) {
    auto aligned16 = [](const void* p) noexcept {
      return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
    };
    if (rocm_use_native_d64() && a.prefix == nullptr && a.prefix_rows == 0 && a.key_bias == nullptr &&
        (a.row_stride % 8 == 0) && (a.head_stride % 8 == 0) && (a.kv_row_stride % 8 == 0) &&
        (a.kv_head_stride % 8 == 0) && aligned16(a.q) && aligned16(a.k) && aligned16(a.v) && aligned16(a.out)) {
      if (a.mask == Mask::causal) launch_attend_d64_rocm<true, T>(a, stream);
      else launch_attend_d64_rocm<false, T>(a, stream);
      return;
    }
  }
#endif

  // D<=72 uses 8 warps (Br=128) when 2 CTAs fit in SMEM; D=128 uses 4 warps (Br=64) so 2 CTAs fit in 100 KB SMEM at 0 spills.
  if constexpr (D == 128) {
    if (a.mask == Mask::causal) launch_attend<128, 4, true, T>(a, stream);
    else launch_attend<128, 4, false, T>(a, stream);
    return;
  } else {
    if (tela::kernels::device_smem_per_sm() >= 2 * smem_bytes_for<D, 8> + 1024) {
      if (a.mask == Mask::causal) launch_attend<D, 8, true, T>(a, stream);
      else launch_attend<D, 8, false, T>(a, stream);
      return;
    }
    if (a.mask == Mask::causal) launch_attend<D, 4, true, T>(a, stream);
    else launch_attend<D, 4, false, T>(a, stream);
  }
}

template <class T>
void dispatch_dtype(const Args& args, cudaStream_t stream) {
  switch (args.head_dim) {
    case 64: return run_for_dim<64, T>(args, stream);
    case 72: return run_for_dim<72, T>(args, stream);
    case 128: return run_for_dim<128, T>(args, stream);
  }
  TELA_CHECK(false, "flash::attend: unsupported head_dim " + std::to_string(args.head_dim));
}

}

void attend(const Args& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  TELA_CHECK(args.q && args.k && args.v, "flash::attend: null q, k or v pointer");
  TELA_CHECK(args.out || args.prepare_only, "flash::attend: null out pointer without prepare_only");
  TELA_CHECK(args.prefix_rows >= 0 && (args.prefix_rows == 0 || args.prefix),
           "flash::attend: prefix_rows " + std::to_string(args.prefix_rows) + " without a prefix pointer");
  TELA_CHECK(args.prefix_stride == 0 || args.prefix_stride >= args.prefix_rows,
           "flash::attend: prefix_stride " + std::to_string(args.prefix_stride) + " below prefix_rows " +
               std::to_string(args.prefix_rows));
  TELA_CHECK(!args.key_bias || args.segment_count <= 1,
           "flash::attend: key_bias indexes one segment's keys, got segment_count " +
               std::to_string(args.segment_count));
  TELA_CHECK(!args.key_bias || (args.bias_row0 >= 0 && args.bias_row1 <= args.rows),
           "flash::attend: bias rows [" + std::to_string(args.bias_row0) + ", " + std::to_string(args.bias_row1) +
               ") outside [0, " + std::to_string(args.rows) + ")");
  TELA_CHECK(args.q_heads > 0 && args.kv_heads > 0 && args.q_heads % args.kv_heads == 0,
           "flash::attend: invalid q_heads/kv_heads (" + std::to_string(args.q_heads) + "/" +
               std::to_string(args.kv_heads) + ")");
  TELA_CHECK(!args.rope || (args.rope_pairs >= 0 && 2 * args.rope_pairs <= args.head_dim),
           "flash::attend: invalid rope_pairs " + std::to_string(args.rope_pairs));
  TELA_CHECK(args.norm != Norm::rms_weight || (args.q_norm && args.k_norm),
           "flash::attend: Norm::rms_weight requires q_norm and k_norm");
  TELA_CHECK(args.kv_rows >= 0, "flash::attend: negative kv_rows");
  TELA_CHECK(args.kv_row_stride >= 0 && args.kv_head_stride >= 0, "flash::attend: negative kv stride");
  Args normalized = args;
  if (normalized.kv_rows <= 0) normalized.kv_rows = normalized.rows;
  if (normalized.kv_row_stride <= 0) normalized.kv_row_stride = normalized.row_stride;
  if (normalized.kv_head_stride <= 0) normalized.kv_head_stride = normalized.head_stride;
  const bool has_rope = (normalized.rope != nullptr && normalized.rope_pairs > 0);
  TELA_CHECK(!(has_rope && normalized.kv_rows != normalized.rows),
           "flash::attend: fused RoPE requires kv_rows == rows");
  TELA_CHECK(!(normalized.segments != nullptr && normalized.kv_rows != normalized.rows),
           "flash::attend: segmented attention requires kv_rows == rows");

  if (normalized.dtype == Dtype::fp16) dispatch_dtype<__half>(normalized, stream);
  else dispatch_dtype<__nv_bfloat16>(normalized, stream);
}

}
