#pragma once

#include "kernels/attn/phases.h"
#include "kernels/common/l2.cuh"

#include <cuda_bf16.h>

namespace tela::attn {

__host__ __device__ constexpr int key_of(int slot) {
  return 16 * (slot >> 4) + 4 * ((slot & 7) >> 1) + 2 * ((slot >> 3) & 1) + (slot & 1);
}
__host__ __device__ constexpr int slot_of(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&x)[4]) {
  x[0] = __uint_as_float(u.x << 16);
  x[1] = __uint_as_float(u.x & 0xffff0000u);
  x[2] = __uint_as_float(u.y << 16);
  x[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&x)[4]) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
  const uint32_t lo = __byte_perm(__float2int_rn(a), __float2int_rn(b), 0x0040);
  const uint32_t hi = __byte_perm(__float2int_rn(c), __float2int_rn(d), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ float warp_absmax4(const float (&x)[4]) {
  float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  return a;
}

__device__ __forceinline__ void unpack_s8x4(uint32_t w, float sc, float (&x)[4]) {
  x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
  x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
  x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
  x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
}

__device__ __forceinline__ void store_reuse_kv_part(std::int8_t* base, std::size_t rh, std::size_t row_idx, int part,
                                                    int lane, const float (&x)[4]) {
  const std::size_t slot = std::size_t(part) * rh + row_idx;
  const float a = warp_absmax4(x), inv = a > 0.f ? 127.f / a : 0.f;
  *reinterpret_cast<uint32_t*>(base + slot * head_dim + 4 * lane) =
      pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
  if (lane == 0) reinterpret_cast<float*>(base + 2 * rh * head_dim)[slot] = a / 127.f;
}

__device__ __forceinline__ void store_reuse_kv_row(std::int8_t* base, std::size_t rh, std::size_t row_idx, int lane,
                                                   const float (&kx)[4], const float (&vx)[4]) {
  store_reuse_kv_part(base, rh, row_idx, 0, lane, kx);
  store_reuse_kv_part(base, rh, row_idx, 1, lane, vx);
}

__device__ __forceinline__ void load_reuse_kv_part(const std::int8_t* base, std::size_t rh, std::size_t row_idx,
                                                   int part, int lane, float (&out)[4]) {
  const std::size_t slot = std::size_t(part) * rh + row_idx;
  const float sc = reinterpret_cast<const float*>(base + 2 * rh * head_dim)[slot];
  unpack_s8x4(*reinterpret_cast<const uint32_t*>(base + slot * head_dim + 4 * lane), sc, out);
}

__device__ __forceinline__ float rocm_rope_partner(float v, int lane) {
#if defined(TELA_ROCM) && (defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
  // 零 ds_bpermute 实现 0..11 <-> 12..23 配对：
  // 同半波 0..3 <-> 12..15 走 permlane16；跨半波 4..11 -> 16..23 与 16..23 -> 4..11 走 permlanex16
  const uint32_t u = __builtin_bit_cast(uint32_t, v);
  const uint32_t same = __builtin_amdgcn_permlane16(u, u, 0x0000fedcu, 0x32100000u, false, true);
  const uint32_t c_lo = __builtin_amdgcn_permlanex16(u, u, 0x32100000u, 0x00007654u, false, true);
  const uint32_t c_hi = __builtin_amdgcn_permlanex16(u, u, 0xba987654u, 0x00000000u, false, true);
  const uint32_t r = (lane < 4 || (lane >= 12 && lane < 16)) ? same : (lane < 12 ? c_lo : c_hi);
  return __builtin_bit_cast(float, r);
#else
  const int partner = lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane;
  return __shfl_sync(0xffffffffu, v, partner);
#endif
}

__device__ __forceinline__ void apply_norm_rope(float (&x)[4], const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                                float eps, int e, int lane) {
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / head_dim) + eps);
  float w[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(norm + 4 * lane), w);
  float n[4], m[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) n[i] = x[i] * r * w[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = rocm_rope_partner(n[i], lane);
  if (lane >= 24) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = n[i];
    return;
  }

  const uint4* t = reinterpret_cast<const uint4*>(rope + e * 192LL + 16 * (lane % 12));
  const bool is_low = lane < 12;
  auto apply_pair = [&](uint32_t row, int i) {
    const float a = __uint_as_float(row << 16), b = __uint_as_float(row & 0xffff0000u);
    x[i] = is_low ? a * n[i] + b * m[i] : a * m[i] + b * n[i];
  };
  const uint4 t0 = t[0];
  apply_pair(is_low ? t0.x : t0.y, 0);
  apply_pair(is_low ? t0.z : t0.w, 1);
  const uint4 t1 = t[1];
  apply_pair(is_low ? t1.x : t1.y, 2);
  apply_pair(is_low ? t1.z : t1.w, 3);
}

__device__ __forceinline__ long long kv_stride_of(const Source& src) noexcept {
  return src.kv_row_stride ? src.kv_row_stride : src.row_stride;
}

__device__ __forceinline__ void load_head_row(const __nv_bfloat16* base, const __nv_bfloat16* norm, const Source& src,
                                              int e, int h, int lane, float (&x)[4]) {
  const long long stride = (base == src.q) ? src.row_stride : kv_stride_of(src);
  unpack_bf16x4(l2::load_u32x2_cs(base + e * stride + h * src.head_stride + 4 * lane), x);
  if (src.input != Input::qkv || (src.reuse_tail && e >= src.queries)) return;
  apply_norm_rope(x, norm, src.rope, src.eps, e, lane);
}

__device__ __forceinline__ void rotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * lane + i;
    if ((c < 64 ? lo >> c : hi >> (c - 64)) & 1) x[i] = -x[i];
  }
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#if defined(TELA_ROCM) && (defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
  // 零 ds_bpermute 的 RDNA3/4 DPP + permlane16/permlanex16 蝶形 H128 旋转
  auto shfl_xor_rdna = [&](float v, int o) -> float {
    if (o == 1) {
      return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0xB1, 0xf, 0xf, true));
    }
    if (o == 2) {
      return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x4E, 0xf, 0xf, true));
    }
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    if (o == 4) {
      return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
    }
    if (o == 8) {
      return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
    }
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
  };
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = shfl_xor_rdna(x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#else
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#endif
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= 0.08838834764831845f;
}

inline constexpr int k_vt8_stride = tile / 4 + 1;  // 17 uint32 words/ch: bank-conflict-free 64x128 V^T transpose

__device__ __forceinline__ void store_vt8_tile(const std::uint32_t* vt, void* dst, int tid) {
  auto* out = static_cast<unsigned char*>(dst);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const std::uint32_t* p = vt + ch * k_vt8_stride + q4 * 4;
    l2::st16<l2::Evict::none>(out + ch * tile + q4 * 16, make_uint4(p[0], p[1], p[2], p[3]), 0ull);
  }
}

__device__ __forceinline__ void transpose_store_u8_tile(const unsigned char* v_in, std::uint32_t* vt, void* dst,
                                                        int tid) {
  constexpr int half_g = tile / 8;
  const int ch = tid & (head_dim - 1), half = tid >> 7;
  std::uint32_t vq[half_g];
#pragma unroll
  for (int g = 0; g < half_g; ++g) {
    const int base_i = (half * half_g + g) * 4;
    const std::uint32_t b0 = v_in[(base_i + 0) * head_dim + ch];
    const std::uint32_t b1 = v_in[(base_i + 1) * head_dim + ch];
    const std::uint32_t b2 = v_in[(base_i + 2) * head_dim + ch];
    const std::uint32_t b3 = v_in[(base_i + 3) * head_dim + ch];
    vq[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < half_g; ++g) vt[ch * k_vt8_stride + half * half_g + g] = vq[g];
  __syncthreads();
  store_vt8_tile(vt, dst, tid);
}

__device__ __forceinline__ bool detect_same_tile(const std::int32_t* dense_inv, int h, int rows, int start_row,
                                                 int blk_r0, int len, int tid, int& tile_id_s, int& same_tile_s) {
  if (tid == 0) {
    const int r_first = dense_inv[std::size_t(h) * rows + start_row + blk_r0];
    const int t0 = r_first / tile;
    const int tile_len = min(tile, rows - t0 * tile);
    tile_id_s = t0;
    same_tile_s = (len == tile_len) ? 1 : 0;
  }
  __syncthreads();
  const int t0_ref = tile_id_s;
  if (same_tile_s && tid < len) {
    const int r_chk = dense_inv[std::size_t(h) * rows + start_row + blk_r0 + tid];
    if ((r_chk / tile) != t0_ref) atomicAnd(&same_tile_s, 0);
  }
  __syncthreads();
  return same_tile_s != 0;
}

__device__ __forceinline__ void reduce_vpeak_cta(float (&v_smem)[4][head_dim], const float (&top)[4], float* dst,
                                                 int tid, int warp, int lane) {
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp - 4][4 * lane + c] = fmaxf(v_smem[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float pk = fmaxf(fmaxf(v_smem[0][tid], v_smem[1][tid]), fmaxf(v_smem[2][tid], v_smem[3][tid]));
    const unsigned int bits = __float_as_uint(pk);
    if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(dst + tid), bits);
  }
}

}
