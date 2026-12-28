#pragma once

#if defined(TELA_ROCM)

#include "core/check.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/norm/find_mod.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace tela::linear::rocm_int8 {

namespace detail {

constexpr std::int32_t kTileM = 128;
constexpr std::int32_t kTileN = 128;
constexpr std::int32_t kTileH = 64;
constexpr std::int32_t kTileK = 64;

using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));

struct alignas(16) U64x2 {
  std::uint64_t x;
  std::uint64_t y;
};
static_assert(sizeof(U64x2) == 16, "U64x2 must be 16 bytes across LP64 and Windows LLP64");

struct alignas(16) Bf16x8 {
  __nv_bfloat16 v[8];
};

struct TileCoord {
  std::int32_t m;
  std::int32_t n;
};

// 双缓冲 32 KiB LDS（单 CTA 占用 32 KiB LDS，实际每 WGP/CU 驻留数受 VGPR 与 LDS 共同约束）
// 末尾写回阶段与 16 KiB Wave 私有 BF16x8 缓冲复用同一块共享内存
union GemmSmem {
  struct {
    alignas(16) U64x2 sA[2][128][4];  // 16 KiB: 2 缓冲 x 128 行 x 64 字节
    alignas(16) U64x2 sB[2][128][4];  // 16 KiB: 2 缓冲 x 128 行 x 64 字节（SwiGLU 为 64 gate + 64 up）
  } main;
  alignas(16) Bf16x8 epilogue[8][16][8];  // 16 KiB: 8 Wave32 x 16 行 x 64 bf16
};

__device__ __forceinline__ void lds_barrier_rdna() {
#if defined(__gfx1201__) || defined(__gfx1200__)
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ void wave_lds_fence_rdna() {
#if defined(__gfx1201__) || defined(__gfx1200__)
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ std::int32_t epi_swizzle(std::int32_t row16) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  return (row16 & 7) ^ ((row16 & 8) >> 1);
#else
  // gfx1100 写阶段 half=0/1 映射至 2*r / 2*r+1，将奇偶行放到 bit2 避免两半波撞同一 BF16x8 bank
  return ((row16 & 1) << 2) ^ ((row16 >> 1) & 3);
#endif
}

// 方向感知蛇形 CTA 调度：
// - NMajor=false（M >= N）：按 GroupM=8 沿 N 蛇形扫描，保持 L2/L3 均衡复用；
// - NMajor=true （N >  M）：按 GroupN=8 沿 M 蛇形扫描，让较小激活 A 常驻 64 MiB L3，大权重 B 仅读一遍 HBM。
template <bool NMajor>
__device__ __forceinline__ TileCoord cta_swizzle_serpentine(std::int32_t pid, std::int32_t grid_m,
                                                            std::int32_t grid_n) {
  constexpr std::int32_t kGrp = 8;
  if constexpr (!NMajor) {
    const std::int32_t num_in_grp = kGrp * grid_n;
    const std::int32_t grp_id = pid / num_in_grp;
    const std::int32_t first_m = grp_id * kGrp;
    const std::int32_t rem = grid_m - first_m;
    const std::int32_t grp_sz = rem < kGrp ? rem : kGrp;
    const std::int32_t in_grp = pid - grp_id * num_in_grp;
    const std::int32_t pm = first_m + (in_grp % grp_sz);
    const std::int32_t pn_raw = in_grp / grp_sz;
    const std::int32_t pn = (grp_id & 1) ? (grid_n - 1 - pn_raw) : pn_raw;
    return {pm, pn};
  } else {
    const std::int32_t num_in_grp = kGrp * grid_m;
    const std::int32_t grp_id = pid / num_in_grp;
    const std::int32_t first_n = grp_id * kGrp;
    const std::int32_t rem = grid_n - first_n;
    const std::int32_t grp_sz = rem < kGrp ? rem : kGrp;
    const std::int32_t in_grp = pid - grp_id * num_in_grp;
    const std::int32_t pn = first_n + (in_grp % grp_sz);
    const std::int32_t pm_raw = in_grp / grp_sz;
    const std::int32_t pm = (grp_id & 1) ? (grid_m - 1 - pm_raw) : pm_raw;
    return {pm, pn};
  }
}

__device__ __forceinline__ U64x2 load_row16_safe(const std::int8_t* __restrict__ base, std::int32_t row,
                                                 std::int32_t col, std::int32_t max_rows, std::int32_t K) {
  if (row >= max_rows || col >= K) return U64x2{0ULL, 0ULL};
  const std::int8_t* ptr = base + static_cast<std::int64_t>(row) * K + col;
  if (col + 16 <= K && ((reinterpret_cast<std::uintptr_t>(ptr) & 15ULL) == 0ULL)) {
    return *reinterpret_cast<const U64x2*>(ptr);
  }
  const std::int32_t rem = K - col;
  const std::int32_t cnt = rem < 16 ? rem : 16;
  std::uint64_t lo = 0ULL, hi = 0ULL;
#pragma unroll
  for (std::int32_t i = 0; i < 8; ++i) {
    if (i < cnt) lo |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(ptr[i])) << (i * 8);
    if (i + 8 < cnt) hi |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(ptr[i + 8])) << (i * 8);
  }
  return U64x2{lo, hi};
}

// 128-bit 零 bank 冲突写 LDS（phys = c16 ^ ((row >> 1) & 3)）：
// - gfx1200/gfx1201：将相邻两步 kk 的同半波 8B 拼成一个 16B，读取阶段单条 ds_load_b128 喂 2 步 WMMA（LDS 读减半）
// - gfx1100：直接按 16B 存入，读取阶段单条 ds_load_b128 喂 1 步完整 i32x4 WMMA（LDS 读减半）
__device__ __forceinline__ void store32_swz(U64x2 (&smem)[128][4], std::int32_t r, std::int32_t c,
                                            U64x2 v0, U64x2 v1) {
  const std::int32_t sw = (r >> 1) & 3;
  const std::int32_t p0 = (c * 2 + 0) ^ sw;
  const std::int32_t p1 = (c * 2 + 1) ^ sw;
#if defined(__gfx1201__) || defined(__gfx1200__)
  smem[r][p0] = U64x2{v0.x, v1.x};
  smem[r][p1] = U64x2{v0.y, v1.y};
#else
  smem[r][p0] = v0;
  smem[r][p1] = v1;
#endif
}

__device__ __forceinline__ std::int32_t wave32_sum_i32_rdna(std::int32_t sum) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xf, 0xf, true);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xf, 0xf, true);
  std::uint32_t u = static_cast<std::uint32_t>(sum);
  sum += static_cast<std::int32_t>(__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
  u = static_cast<std::uint32_t>(sum);
  sum += static_cast<std::int32_t>(__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
  u = static_cast<std::uint32_t>(sum);
  sum += static_cast<std::int32_t>(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
  return sum;
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
  return sum;
#endif
}

// ---------------------------------------------------------------------------
// 1. 小批量 GEMV（M <= 8）：每 CTA 8 Wave32 处理 8 输出行，24 KiB LDS 缓存 A
// ---------------------------------------------------------------------------
template <bool IsGate>
__global__ void __launch_bounds__(256)
gemv_i8_rdna_kernel(const std::int8_t* __restrict__ a_i8, const std::int8_t* __restrict__ b_i8,
                    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
                    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out_bf16,
                    Gate gate, std::int32_t M, std::int32_t N, std::int32_t K) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  constexpr std::int32_t kMaxSmemBytes = 24576;
  alignas(16) __shared__ std::int8_t s_a[kMaxSmemBytes];

  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t wave_id = tid >> 5;
  const std::int32_t lane = tid & 31;
  const std::int32_t n = static_cast<std::int32_t>(blockIdx.x) * 8 + wave_id;

  const std::int32_t total_a_bytes = M * K;
  const bool k_aligned16 = ((K & 15) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a_i8) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<std::uintptr_t>(b_i8) & 15ULL) == 0ULL);
  const bool use_smem_a = (total_a_bytes <= kMaxSmemBytes) && k_aligned16;

  if (use_smem_a) {
    const std::int32_t total_vec16 = total_a_bytes >> 4;
    U64x2* dst_a = reinterpret_cast<U64x2*>(s_a);
    const U64x2* src_a = reinterpret_cast<const U64x2*>(a_i8);
    for (std::int32_t idx16 = tid; idx16 < total_vec16; idx16 += 256) dst_a[idx16] = src_a[idx16];
    lds_barrier_rdna();
  }

  if (n >= N) return;

  std::int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (k_aligned16) {
    for (std::int32_t k = lane * 16; k < K; k += 32 * 16) {
      const ::int4 wv = *reinterpret_cast<const ::int4*>(b_i8 + static_cast<std::int64_t>(n) * K + k);
      for (std::int32_t m = 0; m < M; ++m) {
        const ::int4 av = use_smem_a
                              ? *reinterpret_cast<const ::int4*>(s_a + m * K + k)
                              : *reinterpret_cast<const ::int4*>(a_i8 + static_cast<std::int64_t>(m) * K + k);
        acc[m] = __builtin_amdgcn_sudot4(true, av.x, true, wv.x, acc[m], false);
        acc[m] = __builtin_amdgcn_sudot4(true, av.y, true, wv.y, acc[m], false);
        acc[m] = __builtin_amdgcn_sudot4(true, av.z, true, wv.z, acc[m], false);
        acc[m] = __builtin_amdgcn_sudot4(true, av.w, true, wv.w, acc[m], false);
      }
    }
  } else {
    for (std::int32_t k = lane; k < K; k += 32) {
      const std::int32_t wv = static_cast<std::int32_t>(b_i8[static_cast<std::int64_t>(n) * K + k]);
      for (std::int32_t m = 0; m < M; ++m) {
        acc[m] += static_cast<std::int32_t>(a_i8[static_cast<std::int64_t>(m) * K + k]) * wv;
      }
    }
  }

  const float ws = b_scale[n];
  const float bz = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;

  for (std::int32_t m = 0; m < M; ++m) {
    const std::int32_t sum = wave32_sum_i32_rdna(acc[m]);
    if (lane == 0) {
      float val = static_cast<float>(sum) * (a_scale[m] * ws);
      if (bias != nullptr) val += bz;
      const __nv_bfloat16 d_bf16 = __float2bfloat16_rn(val);
      if constexpr (IsGate) {
        const int mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + m);
        const float gv = gate.table[static_cast<std::size_t>(mod) * gate.stride + n];
        const std::size_t h_off = static_cast<std::size_t>(gate.begin + m) * N + n;
        const float xv = __bfloat162float(gate.h[h_off]);
        gate.h[h_off] = __float2bfloat16_rn(fmaf(__bfloat162float(d_bf16), gv, xv));
      } else {
        out_bf16[static_cast<std::size_t>(m) * N + n] = d_bf16;
      }
    }
  }
#else
  (void)a_i8; (void)b_i8; (void)a_scale; (void)b_scale; (void)bias; (void)out_bf16; (void)gate;
  (void)M; (void)N; (void)K;
#endif
}

// ---------------------------------------------------------------------------
// 2. 小批量 Dual-SwiGLU GEMV（M <= 8）：单核同时算 gate & up，零中间缓冲
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
dual_swiglu_gemv_i8_rdna_kernel(const std::int8_t* __restrict__ a_i8, const std::int8_t* __restrict__ b_i8,
                                const float* __restrict__ a_scale, const float* __restrict__ b_scale,
                                const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out_bf16,
                                std::int32_t M, std::int32_t H, std::int32_t K) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  constexpr std::int32_t kMaxSmemBytes = 24576;
  alignas(16) __shared__ std::int8_t s_a[kMaxSmemBytes];

  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t wave_id = tid >> 5;
  const std::int32_t lane = tid & 31;
  const std::int32_t h_col = static_cast<std::int32_t>(blockIdx.x) * 8 + wave_id;

  const std::int32_t total_a_bytes = M * K;
  const bool k_aligned16 = ((K & 15) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a_i8) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<std::uintptr_t>(b_i8) & 15ULL) == 0ULL);
  const bool use_smem_a = (total_a_bytes <= kMaxSmemBytes) && k_aligned16;

  if (use_smem_a) {
    const std::int32_t total_vec16 = total_a_bytes >> 4;
    U64x2* dst_a = reinterpret_cast<U64x2*>(s_a);
    const U64x2* src_a = reinterpret_cast<const U64x2*>(a_i8);
    for (std::int32_t idx16 = tid; idx16 < total_vec16; idx16 += 256) dst_a[idx16] = src_a[idx16];
    lds_barrier_rdna();
  }

  if (h_col >= H) return;

  std::int32_t acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  std::int32_t acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const std::int8_t* wg_row = b_i8 + static_cast<std::int64_t>(h_col) * K;
  const std::int8_t* wu_row = b_i8 + static_cast<std::int64_t>(H + h_col) * K;

  if (k_aligned16) {
    for (std::int32_t k = lane * 16; k < K; k += 32 * 16) {
      const ::int4 wgv = *reinterpret_cast<const ::int4*>(wg_row + k);
      const ::int4 wuv = *reinterpret_cast<const ::int4*>(wu_row + k);
      for (std::int32_t m = 0; m < M; ++m) {
        const ::int4 av = use_smem_a
                              ? *reinterpret_cast<const ::int4*>(s_a + m * K + k)
                              : *reinterpret_cast<const ::int4*>(a_i8 + static_cast<std::int64_t>(m) * K + k);
        acc_g[m] = __builtin_amdgcn_sudot4(true, av.x, true, wgv.x, acc_g[m], false);
        acc_g[m] = __builtin_amdgcn_sudot4(true, av.y, true, wgv.y, acc_g[m], false);
        acc_g[m] = __builtin_amdgcn_sudot4(true, av.z, true, wgv.z, acc_g[m], false);
        acc_g[m] = __builtin_amdgcn_sudot4(true, av.w, true, wgv.w, acc_g[m], false);
        acc_u[m] = __builtin_amdgcn_sudot4(true, av.x, true, wuv.x, acc_u[m], false);
        acc_u[m] = __builtin_amdgcn_sudot4(true, av.y, true, wuv.y, acc_u[m], false);
        acc_u[m] = __builtin_amdgcn_sudot4(true, av.z, true, wuv.z, acc_u[m], false);
        acc_u[m] = __builtin_amdgcn_sudot4(true, av.w, true, wuv.w, acc_u[m], false);
      }
    }
  } else {
    for (std::int32_t k = lane; k < K; k += 32) {
      const std::int32_t wgv = static_cast<std::int32_t>(wg_row[k]);
      const std::int32_t wuv = static_cast<std::int32_t>(wu_row[k]);
      for (std::int32_t m = 0; m < M; ++m) {
        const std::int32_t av = static_cast<std::int32_t>(a_i8[static_cast<std::int64_t>(m) * K + k]);
        acc_g[m] += av * wgv;
        acc_u[m] += av * wuv;
      }
    }
  }

  const float wsg = b_scale[h_col], wsu = b_scale[H + h_col];
  const float bzg = (bias != nullptr) ? __bfloat162float(bias[h_col]) : 0.0f;
  const float bzu = (bias != nullptr) ? __bfloat162float(bias[H + h_col]) : 0.0f;

  for (std::int32_t m = 0; m < M; ++m) {
    const std::int32_t sg = wave32_sum_i32_rdna(acc_g[m]);
    const std::int32_t su = wave32_sum_i32_rdna(acc_u[m]);
    if (lane == 0) {
      const float xs = a_scale[m];
      float gv = static_cast<float>(sg) * (xs * wsg);
      float uv = static_cast<float>(su) * (xs * wsu);
      if (bias != nullptr) {
        gv += bzg;
        uv += bzu;
      }
      out_bf16[static_cast<std::size_t>(m) * H + h_col] = __float2bfloat16_rn(swiglu(gv, uv));
    }
  }
#else
  (void)a_i8; (void)b_i8; (void)a_scale; (void)b_scale; (void)bias; (void)out_bf16;
  (void)M; (void)H; (void)K;
#endif
}

// ---------------------------------------------------------------------------
// 3. 原生双架构 RDNA4 (gfx1201) + RDNA3 (gfx1100) INT8 WMMA GEMM (128x128x64)
//    32 KiB 双缓冲 128-bit 零冲突 LDS + 无分支 2x 展开主循环 + 方向蛇形 L3 调度
// ---------------------------------------------------------------------------
template <bool KAligned64, bool IsGate, bool NMajor>
#if defined(__gfx1201__) || defined(__gfx1200__)
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256, 2)
#endif
gemm_i8_wmma_128x128x64_rdna_kernel(const std::int8_t* __restrict__ a_i8, const std::int8_t* __restrict__ b_i8,
                                    const float* __restrict__ a_scale, const float* __restrict__ b_scale,
                                    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out_bf16,
                                    Gate gate, std::int32_t M, std::int32_t N, std::int32_t K,
                                    std::int32_t grid_m, std::int32_t grid_n, std::int32_t num_k_tiles) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  __shared__ GemmSmem sh;

  const TileCoord tc = cta_swizzle_serpentine<NMajor>(static_cast<std::int32_t>(blockIdx.x), grid_m, grid_n);
  const std::int32_t pid_m = tc.m;
  const std::int32_t pid_n = tc.n;

  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t wave_id = tid >> 5;
  const std::int32_t lane = tid & 31;
  const std::int32_t wave_m_base = (wave_id >> 1) * 32;
  const std::int32_t wave_n_base = (wave_id & 1) * 64;
  const std::int32_t half = lane >> 4;
  const std::int32_t idx16 = lane & 15;

  const std::int32_t r = tid >> 1;  // 0..127
  const std::int32_t c = tid & 1;   // 0..1 -> 每线程负责同一行连续 32 字节

  const std::int32_t gm_raw = pid_m * 128 + r;
  const std::int32_t gn_raw = pid_n * 128 + r;
  const std::int32_t gm_clamped = gm_raw < M ? gm_raw : (M - 1);
  const std::int32_t gn_clamped = gn_raw < N ? gn_raw : (N - 1);
  const std::int8_t* a_ptr = a_i8 + static_cast<std::int64_t>(gm_clamped) * K + c * 32;
  const std::int8_t* b_ptr = b_i8 + static_cast<std::int64_t>(gn_clamped) * K + c * 32;

  i32x8 acc[2][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) acc[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  const std::int32_t rA0 = wave_m_base + 0 + idx16;
  const std::int32_t rA1 = wave_m_base + 16 + idx16;
  const std::int32_t swA0 = (rA0 >> 1) & 3;
  const std::int32_t swA1 = (rA1 >> 1) & 3;

  const std::int32_t rB0 = wave_n_base + 0 + idx16;
  const std::int32_t rB1 = wave_n_base + 16 + idx16;
  const std::int32_t rB2 = wave_n_base + 32 + idx16;
  const std::int32_t rB3 = wave_n_base + 48 + idx16;
  const std::int32_t swB0 = (rB0 >> 1) & 3;
  const std::int32_t swB1 = (rB1 >> 1) & 3;
  const std::int32_t swB2 = (rB2 >> 1) & 3;
  const std::int32_t swB3 = (rB3 >> 1) & 3;

  auto compute_buf = [&](auto BufTag) __attribute__((always_inline)) {
    constexpr int kBuf = decltype(BufTag)::value;
    if constexpr (kGfx12) {
      auto run8 = [&](i32x2 fa0, i32x2 fa1, i32x2 fb0, i32x2 fb1, i32x2 fb2, i32x2 fb3) __attribute__((always_inline)) {
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb2, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, fb3, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb2, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, fb3, acc[1][3], false);
      };
      const std::int32_t c0 = 0 + half;
      const std::int32_t c1 = 2 + half;
      const i32x4 a0_0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][c0 ^ swA0]);
      const i32x4 a1_0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][c0 ^ swA1]);
      const i32x4 b0_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB0][c0 ^ swB0]);
      const i32x4 b1_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB1][c0 ^ swB1]);
      const i32x4 b2_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB2][c0 ^ swB2]);
      const i32x4 b3_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB3][c0 ^ swB3]);
      run8(i32x2{a0_0[0], a0_0[1]}, i32x2{a1_0[0], a1_0[1]}, i32x2{b0_0[0], b0_0[1]},
           i32x2{b1_0[0], b1_0[1]}, i32x2{b2_0[0], b2_0[1]}, i32x2{b3_0[0], b3_0[1]});
      run8(i32x2{a0_0[2], a0_0[3]}, i32x2{a1_0[2], a1_0[3]}, i32x2{b0_0[2], b0_0[3]},
           i32x2{b1_0[2], b1_0[3]}, i32x2{b2_0[2], b2_0[3]}, i32x2{b3_0[2], b3_0[3]});
      const i32x4 a0_1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][c1 ^ swA0]);
      const i32x4 a1_1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][c1 ^ swA1]);
      const i32x4 b0_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB0][c1 ^ swB0]);
      const i32x4 b1_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB1][c1 ^ swB1]);
      const i32x4 b2_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB2][c1 ^ swB2]);
      const i32x4 b3_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB3][c1 ^ swB3]);
      run8(i32x2{a0_1[0], a0_1[1]}, i32x2{a1_1[0], a1_1[1]}, i32x2{b0_1[0], b0_1[1]},
           i32x2{b1_1[0], b1_1[1]}, i32x2{b2_1[0], b2_1[1]}, i32x2{b3_1[0], b3_1[1]});
      run8(i32x2{a0_1[2], a0_1[3]}, i32x2{a1_1[2], a1_1[3]}, i32x2{b0_1[2], b0_1[3]},
           i32x2{b1_1[2], b1_1[3]}, i32x2{b2_1[2], b2_1[3]}, i32x2{b3_1[2], b3_1[3]});
      __builtin_amdgcn_sched_barrier(0);
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const i32x4 fa0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][kk ^ swA0]);
        const i32x4 fa1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][kk ^ swA1]);
        const i32x4 fb0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB0][kk ^ swB0]);
        const i32x4 fb1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB1][kk ^ swB1]);
        const i32x4 fb2 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB2][kk ^ swB2]);
        const i32x4 fb3 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rB3][kk ^ swB3]);
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb2, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb3, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb2, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb3, acc[1][3], false);
      }
    }
  };

  if constexpr (KAligned64) {
    // Prologue: 载入 kt = 0 至缓冲 0（全无分支、满 128-bit 合并访存）
    {
      const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
      const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
      const U64x2 a0 = ap[0], a1 = ap[1];
      const U64x2 b0 = bp[0], b1 = bp[1];
      store32_swz(sh.main.sA[0], r, c, a0, a1);
      store32_swz(sh.main.sB[0], r, c, b0, b1);
      a_ptr += 64;
      b_ptr += 64;
    }
    lds_barrier_rdna();

    // 2x 展开双缓冲主循环：常量 LDS 偏移、每 kt 仅 1 次屏障、无分支预取与 WMMA 完全重叠
    std::int32_t kt = 0;
    for (; kt + 2 < num_k_tiles; kt += 2) {
      {
        const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
        const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
        const U64x2 ga0 = ap[0], ga1 = ap[1];
        const U64x2 gb0 = bp[0], gb1 = bp[1];
        a_ptr += 64;
        b_ptr += 64;
        compute_buf(std::integral_constant<int, 0>{});
        store32_swz(sh.main.sA[1], r, c, ga0, ga1);
        store32_swz(sh.main.sB[1], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
      {
        const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
        const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
        const U64x2 ga0 = ap[0], ga1 = ap[1];
        const U64x2 gb0 = bp[0], gb1 = bp[1];
        a_ptr += 64;
        b_ptr += 64;
        compute_buf(std::integral_constant<int, 1>{});
        store32_swz(sh.main.sA[0], r, c, ga0, ga1);
        store32_swz(sh.main.sB[0], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
    }
    if (kt + 1 < num_k_tiles) {
      const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
      const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
      const U64x2 ga0 = ap[0], ga1 = ap[1];
      const U64x2 gb0 = bp[0], gb1 = bp[1];
      compute_buf(std::integral_constant<int, 0>{});
      store32_swz(sh.main.sA[1], r, c, ga0, ga1);
      store32_swz(sh.main.sB[1], r, c, gb0, gb1);
      lds_barrier_rdna();
      compute_buf(std::integral_constant<int, 1>{});
    } else {
      compute_buf(std::integral_constant<int, 0>{});
    }
  } else {
    auto load_safe = [&](std::int32_t kt, U64x2& a0, U64x2& a1, U64x2& b0, U64x2& b1) __attribute__((always_inline)) {
      const std::int32_t k0 = kt * 64 + c * 32;
      a0 = load_row16_safe(a_i8, gm_raw, k0, M, K);
      a1 = load_row16_safe(a_i8, gm_raw, k0 + 16, M, K);
      b0 = load_row16_safe(b_i8, gn_raw, k0, N, K);
      b1 = load_row16_safe(b_i8, gn_raw, k0 + 16, N, K);
    };
    {
      U64x2 a0, a1, b0, b1;
      load_safe(0, a0, a1, b0, b1);
      store32_swz(sh.main.sA[0], r, c, a0, a1);
      store32_swz(sh.main.sB[0], r, c, b0, b1);
    }
    lds_barrier_rdna();
    std::int32_t kt = 0;
    for (; kt + 2 < num_k_tiles; kt += 2) {
      {
        U64x2 ga0, ga1, gb0, gb1;
        load_safe(kt + 1, ga0, ga1, gb0, gb1);
        compute_buf(std::integral_constant<int, 0>{});
        store32_swz(sh.main.sA[1], r, c, ga0, ga1);
        store32_swz(sh.main.sB[1], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
      {
        U64x2 ga0, ga1, gb0, gb1;
        load_safe(kt + 2, ga0, ga1, gb0, gb1);
        compute_buf(std::integral_constant<int, 1>{});
        store32_swz(sh.main.sA[0], r, c, ga0, ga1);
        store32_swz(sh.main.sB[0], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
    }
    if (kt + 1 < num_k_tiles) {
      U64x2 ga0, ga1, gb0, gb1;
      load_safe(kt + 1, ga0, ga1, gb0, gb1);
      compute_buf(std::integral_constant<int, 0>{});
      store32_swz(sh.main.sA[1], r, c, ga0, ga1);
      store32_swz(sh.main.sB[1], r, c, gb0, gb1);
      lds_barrier_rdna();
      compute_buf(std::integral_constant<int, 1>{});
    } else {
      compute_buf(std::integral_constant<int, 0>{});
    }
  }

  // 等待全部 Wave 读完 sA/sB 后复用共享内存做 Wave 私有 BF16x8 合并写回
  lds_barrier_rdna();

  float as[2][8];
  const bool full_m = (pid_m * 128 + 128 <= M);
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const std::int32_t tile_m0 = pid_m * 128 + wave_m_base + wm * 16;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      const std::int32_t row16 = kGfx12 ? (half * 8 + rr) : (2 * rr + half);
      const std::int32_t gm = tile_m0 + row16;
      as[wm][rr] = (full_m || gm < M) ? a_scale[gm] : 0.0f;
    }
  }

  float bs[4], bz[4];
  const bool full_n = (pid_n * 128 + 128 <= N);
#pragma unroll
  for (int wn = 0; wn < 4; ++wn) {
    const std::int32_t gn = pid_n * 128 + wave_n_base + wn * 16 + idx16;
    if (full_n || gn < N) {
      bs[wn] = b_scale[gn];
      bz[wn] = (bias != nullptr) ? __bfloat162float(bias[gn]) : 0.0f;
    } else {
      bs[wn] = 0.0f;
      bz[wn] = 0.0f;
    }
  }

  Bf16x8 (&wave_lds)[16][8] = sh.epilogue[wave_id];
  const std::int32_t elem_in_vec8 = idx16 & 7;
  const std::int32_t col_vec8_lo = idx16 >> 3;
  const std::int32_t read_r_off = lane >> 3;   // 0..3
  const std::int32_t read_c_vec8 = lane & 7;   // 0..7
  const bool fast_vec8_store = [&]() __attribute__((always_inline)) {
    if constexpr (IsGate) {
      return full_n && ((N & 7) == 0) &&
             ((reinterpret_cast<std::uintptr_t>(gate.h) & 15ULL) == 0ULL) &&
             ((reinterpret_cast<std::uintptr_t>(gate.table) & 15ULL) == 0ULL);
    } else {
      return full_n && ((N & 7) == 0) &&
             ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15ULL) == 0ULL);
    }
  }();

  int cached_mod = -2;
  float4 gv0{}, gv1{};

#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const float w_scale = bs[wn];
      const float w_bias = bz[wn];
      const std::int32_t log_vec8 = wn * 2 + col_vec8_lo;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const std::int32_t row16 = kGfx12 ? (half * 8 + rr) : (2 * rr + half);
        float val = static_cast<float>(acc[wm][wn][rr]) * (as[wm][rr] * w_scale);
        if (bias != nullptr) val += w_bias;
        const std::int32_t phys_vec8 = log_vec8 ^ epi_swizzle(row16);
        wave_lds[row16][phys_vec8].v[elem_in_vec8] = __float2bfloat16_rn(val);
      }
    }
    wave_lds_fence_rdna();

    const std::int32_t tile_m_base = pid_m * 128 + wave_m_base + wm * 16;
    const std::int32_t tile_n_base = pid_n * 128 + wave_n_base;
    const std::int32_t gn_base = tile_n_base + read_c_vec8 * 8;

    if constexpr (IsGate) {
      if (fast_vec8_store) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const std::int32_t row16 = p * 4 + read_r_off;
          const std::int32_t gm = tile_m_base + row16;
          if (gm < M) {
            const int mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + gm);
            if (mod != cached_mod) {
              const float* gp = gate.table + static_cast<std::size_t>(mod) * gate.stride + gn_base;
              gv0 = *reinterpret_cast<const float4*>(gp);
              gv1 = *reinterpret_cast<const float4*>(gp + 4);
              cached_mod = mod;
            }
            const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
            __nv_bfloat16* dst = gate.h + static_cast<std::size_t>(gate.begin + gm) * N + gn_base;
            const Bf16x8 px = *reinterpret_cast<const Bf16x8*>(dst);
            Bf16x8 po;
            auto* out_p = reinterpret_cast<__nv_bfloat162*>(po.v);
            out_p[0] = __floats2bfloat162_rn(fmaf(__bfloat162float(pak.v[0]), gv0.x, __bfloat162float(px.v[0])),
                                             fmaf(__bfloat162float(pak.v[1]), gv0.y, __bfloat162float(px.v[1])));
            out_p[1] = __floats2bfloat162_rn(fmaf(__bfloat162float(pak.v[2]), gv0.z, __bfloat162float(px.v[2])),
                                             fmaf(__bfloat162float(pak.v[3]), gv0.w, __bfloat162float(px.v[3])));
            out_p[2] = __floats2bfloat162_rn(fmaf(__bfloat162float(pak.v[4]), gv1.x, __bfloat162float(px.v[4])),
                                             fmaf(__bfloat162float(pak.v[5]), gv1.y, __bfloat162float(px.v[5])));
            out_p[3] = __floats2bfloat162_rn(fmaf(__bfloat162float(pak.v[6]), gv1.z, __bfloat162float(px.v[6])),
                                             fmaf(__bfloat162float(pak.v[7]), gv1.w, __bfloat162float(px.v[7])));
            *reinterpret_cast<Bf16x8*>(dst) = po;
          }
        }
      } else {
#pragma nounroll
        for (int p = 0; p < 4; ++p) {
          const std::int32_t row16 = p * 4 + read_r_off;
          const std::int32_t gm = tile_m_base + row16;
          if (gm < M && gn_base < N) {
            const int mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + gm);
            const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
            __nv_bfloat16* dst = gate.h + static_cast<std::size_t>(gate.begin + gm) * N + gn_base;
            const float* gp = gate.table + static_cast<std::size_t>(mod) * gate.stride + gn_base;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (gn_base + i < N) {
                dst[i] = __float2bfloat16_rn(fmaf(__bfloat162float(pak.v[i]), gp[i], __bfloat162float(dst[i])));
              }
            }
          }
        }
      }
    } else {
      if (fast_vec8_store) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const std::int32_t row16 = p * 4 + read_r_off;
          const std::int32_t gm = tile_m_base + row16;
          if (gm < M) {
            const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
            *reinterpret_cast<Bf16x8*>(out_bf16 + static_cast<std::size_t>(gm) * N + gn_base) = pak;
          }
        }
      } else {
#pragma nounroll
        for (int p = 0; p < 4; ++p) {
          const std::int32_t row16 = p * 4 + read_r_off;
          const std::int32_t gm = tile_m_base + row16;
          if (gm < M && gn_base < N) {
            const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
            __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(gm) * N + gn_base;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (gn_base + i < N) dst[i] = pak.v[i];
            }
          }
        }
      }
    }
    if (wm == 0) wave_lds_fence_rdna();
  }
#else
  (void)a_i8; (void)b_i8; (void)a_scale; (void)b_scale; (void)bias; (void)out_bf16; (void)gate;
  (void)M; (void)N; (void)K; (void)grid_m; (void)grid_n; (void)num_k_tiles;
#endif
}

// ---------------------------------------------------------------------------
// 4. 原生双架构 Dual-SwiGLU INT8 WMMA GEMM (128x64x64 = 64 gate + 64 up)
//    32 KiB 双缓冲 128-bit 零冲突 LDS + 无分支 2x 展开主循环 + 寄存器直出 SwiGLU
// ---------------------------------------------------------------------------
template <bool KAligned64, bool NMajor>
__global__ void __launch_bounds__(256, 2)
dual_swiglu_i8_wmma_128x64x64_rdna_kernel(const std::int8_t* __restrict__ a_i8,
                                          const std::int8_t* __restrict__ b_i8,
                                          const float* __restrict__ a_scale, const float* __restrict__ b_scale,
                                          const __nv_bfloat16* __restrict__ bias,
                                          __nv_bfloat16* __restrict__ out_bf16,
                                          std::int32_t M, std::int32_t H, std::int32_t K,
                                          std::int32_t grid_m, std::int32_t grid_h, std::int32_t num_k_tiles) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  __shared__ GemmSmem sh;

  const TileCoord tc = cta_swizzle_serpentine<NMajor>(static_cast<std::int32_t>(blockIdx.x), grid_m, grid_h);
  const std::int32_t pid_m = tc.m;
  const std::int32_t pid_h = tc.n;

  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t wave_id = tid >> 5;
  const std::int32_t lane = tid & 31;
  const std::int32_t wave_m_base = (wave_id >> 1) * 32;
  const std::int32_t wave_h_base = (wave_id & 1) * 32;
  const std::int32_t half = lane >> 4;
  const std::int32_t idx16 = lane & 15;

  const std::int32_t r = tid >> 1;  // 0..63 -> gate, 64..127 -> up
  const std::int32_t c = tid & 1;   // 0..1

  const std::int32_t gm_raw = pid_m * 128 + r;
  const std::int32_t gm_clamped = gm_raw < M ? gm_raw : (M - 1);
  const bool is_up = (r >= 64);
  const std::int32_t gh_local = pid_h * 64 + (is_up ? (r - 64) : r);
  const std::int32_t gh_clamped = gh_local < H ? gh_local : (H - 1);
  const std::int32_t b_row_clamped = (is_up ? H : 0) + gh_clamped;

  const std::int8_t* a_ptr = a_i8 + static_cast<std::int64_t>(gm_clamped) * K + c * 32;
  const std::int8_t* b_ptr = b_i8 + static_cast<std::int64_t>(b_row_clamped) * K + c * 32;

  i32x8 acc[2][4];  // [wm][0..1]=gate, [wm][2..3]=up
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) acc[wm][wn] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  const std::int32_t rA0 = wave_m_base + 0 + idx16;
  const std::int32_t rA1 = wave_m_base + 16 + idx16;
  const std::int32_t swA0 = (rA0 >> 1) & 3;
  const std::int32_t swA1 = (rA1 >> 1) & 3;

  const std::int32_t rBg0 = wave_h_base + 0 + idx16;
  const std::int32_t rBg1 = wave_h_base + 16 + idx16;
  const std::int32_t rBu0 = 64 + wave_h_base + 0 + idx16;
  const std::int32_t rBu1 = 64 + wave_h_base + 16 + idx16;
  const std::int32_t swBg0 = (rBg0 >> 1) & 3;
  const std::int32_t swBg1 = (rBg1 >> 1) & 3;
  const std::int32_t swBu0 = (rBu0 >> 1) & 3;
  const std::int32_t swBu1 = (rBu1 >> 1) & 3;

  auto compute_buf = [&](auto BufTag) __attribute__((always_inline)) {
    constexpr int kBuf = decltype(BufTag)::value;
    if constexpr (kGfx12) {
      auto run8 = [&](i32x2 fa0, i32x2 fa1, i32x2 bg0, i32x2 bg1, i32x2 bu0, i32x2 bu1) __attribute__((always_inline)) {
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, bg0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, bg1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, bu0, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa0, true, bu1, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, bg0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, bg1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, bu0, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa1, true, bu1, acc[1][3], false);
      };
      const std::int32_t c0 = 0 + half;
      const std::int32_t c1 = 2 + half;
      const i32x4 a0_0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][c0 ^ swA0]);
      const i32x4 a1_0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][c0 ^ swA1]);
      const i32x4 bg0_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg0][c0 ^ swBg0]);
      const i32x4 bg1_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg1][c0 ^ swBg1]);
      const i32x4 bu0_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu0][c0 ^ swBu0]);
      const i32x4 bu1_0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu1][c0 ^ swBu1]);
      run8(i32x2{a0_0[0], a0_0[1]}, i32x2{a1_0[0], a1_0[1]}, i32x2{bg0_0[0], bg0_0[1]},
           i32x2{bg1_0[0], bg1_0[1]}, i32x2{bu0_0[0], bu0_0[1]}, i32x2{bu1_0[0], bu1_0[1]});
      run8(i32x2{a0_0[2], a0_0[3]}, i32x2{a1_0[2], a1_0[3]}, i32x2{bg0_0[2], bg0_0[3]},
           i32x2{bg1_0[2], bg1_0[3]}, i32x2{bu0_0[2], bu0_0[3]}, i32x2{bu1_0[2], bu1_0[3]});
      __builtin_amdgcn_sched_barrier(0);
      const i32x4 a0_1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][c1 ^ swA0]);
      const i32x4 a1_1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][c1 ^ swA1]);
      const i32x4 bg0_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg0][c1 ^ swBg0]);
      const i32x4 bg1_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg1][c1 ^ swBg1]);
      const i32x4 bu0_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu0][c1 ^ swBu0]);
      const i32x4 bu1_1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu1][c1 ^ swBu1]);
      run8(i32x2{a0_1[0], a0_1[1]}, i32x2{a1_1[0], a1_1[1]}, i32x2{bg0_1[0], bg0_1[1]},
           i32x2{bg1_1[0], bg1_1[1]}, i32x2{bu0_1[0], bu0_1[1]}, i32x2{bu1_1[0], bu1_1[1]});
      run8(i32x2{a0_1[2], a0_1[3]}, i32x2{a1_1[2], a1_1[3]}, i32x2{bg0_1[2], bg0_1[3]},
           i32x2{bg1_1[2], bg1_1[3]}, i32x2{bu0_1[2], bu0_1[3]}, i32x2{bu1_1[2], bu1_1[3]});
    } else {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const i32x4 fa0 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA0][kk ^ swA0]);
        const i32x4 fa1 = *reinterpret_cast<const i32x4*>(&sh.main.sA[kBuf][rA1][kk ^ swA1]);
        const i32x4 bg0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg0][kk ^ swBg0]);
        const i32x4 bg1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBg1][kk ^ swBg1]);
        const i32x4 bu0 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu0][kk ^ swBu0]);
        const i32x4 bu1 = *reinterpret_cast<const i32x4*>(&sh.main.sB[kBuf][rBu1][kk ^ swBu1]);
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, bg0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, bg1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, bu0, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, bu1, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, bg0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, bg1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, bu0, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, bu1, acc[1][3], false);
      }
    }
  };

  if constexpr (KAligned64) {
    {
      const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
      const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
      const U64x2 a0 = ap[0], a1 = ap[1];
      const U64x2 b0 = bp[0], b1 = bp[1];
      store32_swz(sh.main.sA[0], r, c, a0, a1);
      store32_swz(sh.main.sB[0], r, c, b0, b1);
      a_ptr += 64;
      b_ptr += 64;
    }
    lds_barrier_rdna();

    std::int32_t kt = 0;
    for (; kt + 2 < num_k_tiles; kt += 2) {
      {
        const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
        const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
        const U64x2 ga0 = ap[0], ga1 = ap[1];
        const U64x2 gb0 = bp[0], gb1 = bp[1];
        a_ptr += 64;
        b_ptr += 64;
        compute_buf(std::integral_constant<int, 0>{});
        store32_swz(sh.main.sA[1], r, c, ga0, ga1);
        store32_swz(sh.main.sB[1], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
      {
        const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
        const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
        const U64x2 ga0 = ap[0], ga1 = ap[1];
        const U64x2 gb0 = bp[0], gb1 = bp[1];
        a_ptr += 64;
        b_ptr += 64;
        compute_buf(std::integral_constant<int, 1>{});
        store32_swz(sh.main.sA[0], r, c, ga0, ga1);
        store32_swz(sh.main.sB[0], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
    }
    if (kt + 1 < num_k_tiles) {
      const U64x2* ap = reinterpret_cast<const U64x2*>(a_ptr);
      const U64x2* bp = reinterpret_cast<const U64x2*>(b_ptr);
      const U64x2 ga0 = ap[0], ga1 = ap[1];
      const U64x2 gb0 = bp[0], gb1 = bp[1];
      compute_buf(std::integral_constant<int, 0>{});
      store32_swz(sh.main.sA[1], r, c, ga0, ga1);
      store32_swz(sh.main.sB[1], r, c, gb0, gb1);
      lds_barrier_rdna();
      compute_buf(std::integral_constant<int, 1>{});
    } else {
      compute_buf(std::integral_constant<int, 0>{});
    }
  } else {
    auto load_safe = [&](std::int32_t kt, U64x2& a0, U64x2& a1, U64x2& b0, U64x2& b1) __attribute__((always_inline)) {
      const std::int32_t k0 = kt * 64 + c * 32;
      a0 = load_row16_safe(a_i8, gm_raw, k0, M, K);
      a1 = load_row16_safe(a_i8, gm_raw, k0 + 16, M, K);
      if (gh_local < H) {
        const std::int32_t brow = (is_up ? H : 0) + gh_local;
        b0 = load_row16_safe(b_i8, brow, k0, 2 * H, K);
        b1 = load_row16_safe(b_i8, brow, k0 + 16, 2 * H, K);
      } else {
        b0 = U64x2{0ULL, 0ULL};
        b1 = U64x2{0ULL, 0ULL};
      }
    };
    {
      U64x2 a0, a1, b0, b1;
      load_safe(0, a0, a1, b0, b1);
      store32_swz(sh.main.sA[0], r, c, a0, a1);
      store32_swz(sh.main.sB[0], r, c, b0, b1);
    }
    lds_barrier_rdna();
    std::int32_t kt = 0;
    for (; kt + 2 < num_k_tiles; kt += 2) {
      {
        U64x2 ga0, ga1, gb0, gb1;
        load_safe(kt + 1, ga0, ga1, gb0, gb1);
        compute_buf(std::integral_constant<int, 0>{});
        store32_swz(sh.main.sA[1], r, c, ga0, ga1);
        store32_swz(sh.main.sB[1], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
      {
        U64x2 ga0, ga1, gb0, gb1;
        load_safe(kt + 2, ga0, ga1, gb0, gb1);
        compute_buf(std::integral_constant<int, 1>{});
        store32_swz(sh.main.sA[0], r, c, ga0, ga1);
        store32_swz(sh.main.sB[0], r, c, gb0, gb1);
        lds_barrier_rdna();
      }
    }
    if (kt + 1 < num_k_tiles) {
      U64x2 ga0, ga1, gb0, gb1;
      load_safe(kt + 1, ga0, ga1, gb0, gb1);
      compute_buf(std::integral_constant<int, 0>{});
      store32_swz(sh.main.sA[1], r, c, ga0, ga1);
      store32_swz(sh.main.sB[1], r, c, gb0, gb1);
      lds_barrier_rdna();
      compute_buf(std::integral_constant<int, 1>{});
    } else {
      compute_buf(std::integral_constant<int, 0>{});
    }
  }

  lds_barrier_rdna();

  float as[2][8];
  const bool full_m = (pid_m * 128 + 128 <= M);
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const std::int32_t tile_m0 = pid_m * 128 + wave_m_base + wm * 16;
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
      const std::int32_t row16 = kGfx12 ? (half * 8 + rr) : (2 * rr + half);
      const std::int32_t gm = tile_m0 + row16;
      as[wm][rr] = (full_m || gm < M) ? a_scale[gm] : 0.0f;
    }
  }

  float bsg[2], bsu[2], bzg[2], bzu[2];
  const bool full_h = (pid_h * 64 + 64 <= H);
#pragma unroll
  for (int wh = 0; wh < 2; ++wh) {
    const std::int32_t gh = pid_h * 64 + wave_h_base + wh * 16 + idx16;
    if (full_h || gh < H) {
      bsg[wh] = b_scale[gh];
      bsu[wh] = b_scale[H + gh];
      bzg[wh] = (bias != nullptr) ? __bfloat162float(bias[gh]) : 0.0f;
      bzu[wh] = (bias != nullptr) ? __bfloat162float(bias[H + gh]) : 0.0f;
    } else {
      bsg[wh] = bsu[wh] = bzg[wh] = bzu[wh] = 0.0f;
    }
  }

  Bf16x8 (&wave_lds)[16][8] = sh.epilogue[wave_id];
  const std::int32_t elem_in_vec8 = idx16 & 7;
  const std::int32_t col_vec8_lo = idx16 >> 3;
  const std::int32_t read_r_off = lane >> 2;   // 0..7（每轮 8 行 x 4 个 BF16x8）
  const std::int32_t read_c_vec8 = lane & 3;   // 0..3（32 列 = 4 个 BF16x8）
  const bool fast_vec8_store = full_h && ((H & 7) == 0) &&
                               ((reinterpret_cast<std::uintptr_t>(out_bf16) & 15ULL) == 0ULL);

#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wh = 0; wh < 2; ++wh) {
      const float wg_sc = bsg[wh], wu_sc = bsu[wh];
      const float wg_bz = bzg[wh], wu_bz = bzu[wh];
      const std::int32_t log_vec8 = wh * 2 + col_vec8_lo;
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const std::int32_t row16 = kGfx12 ? (half * 8 + rr) : (2 * rr + half);
        const float xs = as[wm][rr];
        float g_val = (static_cast<float>(acc[wm][wh][rr]) * xs) * wg_sc;
        float u_val = (static_cast<float>(acc[wm][wh + 2][rr]) * xs) * wu_sc;
        if (bias != nullptr) {
          g_val += wg_bz;
          u_val += wu_bz;
        }
        const std::int32_t phys_vec8 = log_vec8 ^ epi_swizzle(row16);
        wave_lds[row16][phys_vec8].v[elem_in_vec8] = __float2bfloat16_rn(swiglu(g_val, u_val));
      }
    }
    wave_lds_fence_rdna();

    const std::int32_t tile_m_base = pid_m * 128 + wave_m_base + wm * 16;
    const std::int32_t tile_h_base = pid_h * 64 + wave_h_base;
    const std::int32_t gh_base = tile_h_base + read_c_vec8 * 8;
    if (fast_vec8_store) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const std::int32_t row16 = p * 8 + read_r_off;
        const std::int32_t gm = tile_m_base + row16;
        if (gm < M) {
          const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
          *reinterpret_cast<Bf16x8*>(out_bf16 + static_cast<std::size_t>(gm) * H + gh_base) = pak;
        }
      }
    } else {
#pragma nounroll
      for (int p = 0; p < 2; ++p) {
        const std::int32_t row16 = p * 8 + read_r_off;
        const std::int32_t gm = tile_m_base + row16;
        if (gm < M && gh_base < H) {
          const Bf16x8 pak = wave_lds[row16][read_c_vec8 ^ epi_swizzle(row16)];
          __nv_bfloat16* dst = out_bf16 + static_cast<std::size_t>(gm) * H + gh_base;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (gh_base + i < H) dst[i] = pak.v[i];
          }
        }
      }
    }
    if (wm == 0) wave_lds_fence_rdna();
  }
#else
  (void)a_i8; (void)b_i8; (void)a_scale; (void)b_scale; (void)bias; (void)out_bf16;
  (void)M; (void)H; (void)K; (void)grid_m; (void)grid_h; (void)num_k_tiles;
#endif
}

}  // namespace detail

// 运行时判断当前卡是否为 RDNA3/RDNA4 且未通过 TELA_ROCM_INT8_WMMA=0 禁用
inline bool enabled_for_current_device() noexcept {
  static const bool env_on = []() {
    const char* v = std::getenv("TELA_ROCM_INT8_WMMA");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
  }();
  if (!env_on) return false;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> supported[64]{};
  int st = supported[dev].load(std::memory_order_relaxed);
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
    supported[dev].store(st, std::memory_order_relaxed);
  }
  return st == 1;
}

inline void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  const std::int32_t M = x.rows, N = w.rows, K = w.cols;
  if (M <= 0 || N <= 0 || K <= 0) return;
  const auto* a_i8 = static_cast<const std::int8_t*>(x.codes);
  const auto* b_i8 = static_cast<const std::int8_t*>(w.codes);
  if (M <= 8) {
    const unsigned blocks = static_cast<unsigned>((N + 7) / 8);
    detail::gemv_i8_rdna_kernel<false><<<dim3(blocks), dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, y, Gate{}, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const std::int32_t grid_m = (M + detail::kTileM - 1) / detail::kTileM;
  const std::int32_t grid_n = (N + detail::kTileN - 1) / detail::kTileN;
  const std::int32_t num_k_tiles = (K + detail::kTileK - 1) / detail::kTileK;
  const dim3 grid(static_cast<unsigned>(grid_m * grid_n));
  const bool k_aligned64 = ((K & 63) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a_i8) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<std::uintptr_t>(b_i8) & 15ULL) == 0ULL);
  if (k_aligned64) {
    if (grid_n > grid_m) {
      detail::gemm_i8_wmma_128x128x64_rdna_kernel<true, false, true><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, y, Gate{}, M, N, K, grid_m, grid_n, num_k_tiles);
    } else {
      detail::gemm_i8_wmma_128x128x64_rdna_kernel<true, false, false><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, y, Gate{}, M, N, K, grid_m, grid_n, num_k_tiles);
    }
  } else {
    detail::gemm_i8_wmma_128x128x64_rdna_kernel<false, false, false><<<grid, dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, y, Gate{}, M, N, K, grid_m, grid_n, num_k_tiles);
  }
  CUDA_CHECK(cudaGetLastError());
}

inline void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  const std::int32_t M = x.rows, N = w.rows, K = w.cols;
  if (M <= 0 || N <= 0 || K <= 0) return;
  const auto* a_i8 = static_cast<const std::int8_t*>(x.codes);
  const auto* b_i8 = static_cast<const std::int8_t*>(w.codes);
  if (M <= 8) {
    const unsigned blocks = static_cast<unsigned>((N + 7) / 8);
    detail::gemv_i8_rdna_kernel<true><<<dim3(blocks), dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, nullptr, gate, M, N, K);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const std::int32_t grid_m = (M + detail::kTileM - 1) / detail::kTileM;
  const std::int32_t grid_n = (N + detail::kTileN - 1) / detail::kTileN;
  const std::int32_t num_k_tiles = (K + detail::kTileK - 1) / detail::kTileK;
  const dim3 grid(static_cast<unsigned>(grid_m * grid_n));
  const bool k_aligned64 = ((K & 63) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a_i8) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<std::uintptr_t>(b_i8) & 15ULL) == 0ULL);
  if (k_aligned64) {
    if (grid_n > grid_m) {
      detail::gemm_i8_wmma_128x128x64_rdna_kernel<true, true, true><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, nullptr, gate, M, N, K, grid_m, grid_n, num_k_tiles);
    } else {
      detail::gemm_i8_wmma_128x128x64_rdna_kernel<true, true, false><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, nullptr, gate, M, N, K, grid_m, grid_n, num_k_tiles);
    }
  } else {
    detail::gemm_i8_wmma_128x128x64_rdna_kernel<false, true, false><<<grid, dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, nullptr, gate, M, N, K, grid_m, grid_n, num_k_tiles);
  }
  CUDA_CHECK(cudaGetLastError());
}

inline void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  const std::int32_t M = x.rows, H = w.rows / 2, K = w.cols;
  if (M <= 0 || H <= 0 || K <= 0) return;
  const auto* a_i8 = static_cast<const std::int8_t*>(x.codes);
  const auto* b_i8 = static_cast<const std::int8_t*>(w.codes);
  if (M <= 8) {
    const unsigned blocks = static_cast<unsigned>((H + 7) / 8);
    detail::dual_swiglu_gemv_i8_rdna_kernel<<<dim3(blocks), dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, y, M, H, K);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const std::int32_t grid_m = (M + detail::kTileM - 1) / detail::kTileM;
  const std::int32_t grid_h = (H + detail::kTileH - 1) / detail::kTileH;
  const std::int32_t num_k_tiles = (K + detail::kTileK - 1) / detail::kTileK;
  const dim3 grid(static_cast<unsigned>(grid_m * grid_h));
  const bool k_aligned64 = ((K & 63) == 0) &&
                           ((reinterpret_cast<std::uintptr_t>(a_i8) & 15ULL) == 0ULL) &&
                           ((reinterpret_cast<std::uintptr_t>(b_i8) & 15ULL) == 0ULL);
  if (k_aligned64) {
    if (grid_h > grid_m) {
      detail::dual_swiglu_i8_wmma_128x64x64_rdna_kernel<true, true><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, y, M, H, K, grid_m, grid_h, num_k_tiles);
    } else {
      detail::dual_swiglu_i8_wmma_128x64x64_rdna_kernel<true, false><<<grid, dim3(256), 0, stream>>>(
          a_i8, b_i8, x.scale, w.scale, w.bias, y, M, H, K, grid_m, grid_h, num_k_tiles);
    }
  } else {
    detail::dual_swiglu_i8_wmma_128x64x64_rdna_kernel<false, false><<<grid, dim3(256), 0, stream>>>(
        a_i8, b_i8, x.scale, w.scale, w.bias, y, M, H, K, grid_m, grid_h, num_k_tiles);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear::rocm_int8

#endif
