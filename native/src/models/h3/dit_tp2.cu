#include "models/h3/dit_tp2.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/attn/chunked.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/find_mod.cuh"
#include "models/h3/controlnet.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_weights_internal.h"
#include "plan/plan.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::model {

namespace {

constexpr int kTpHeads = heads / 2;            // 28 头/卡
constexpr int kTpInner = kTpHeads * head_dim;  // 3584
constexpr int kTpFfn = ffn / 2;                // 7168
constexpr int kAdalnRows = 6 * modalities * hidden;
constexpr int kMaxChunkEvents = 32;
constexpr int kMaxTp2Graphs = 4;

enum class Tp2Mode : int {
  auto_mode = 0,
  push_q8 = 1,
  push_bf16 = 2,
  sdma_overlap = 3,
  pull_bf16 = 4,
  sdma_q8_overlap = 5,
  hybrid_q8 = 6,
};

Tp2Mode parse_tp2_mode() {
  const char* raw = std::getenv("TELA_TP_MODE");
  if (!raw || !*raw) return Tp2Mode::auto_mode;
  const std::string s(raw);
  if (s == "push_q8" || s == "q8") return Tp2Mode::push_q8;
  if (s == "push_bf16" || s == "bf16" || s == "push") return Tp2Mode::push_bf16;
  if (s == "sdma_overlap" || s == "sdma" || s == "overlap") return Tp2Mode::sdma_overlap;
  if (s == "sdma_q8_overlap" || s == "sdma_q8") return Tp2Mode::sdma_q8_overlap;
  if (s == "hybrid_q8" || s == "hybrid") return Tp2Mode::hybrid_q8;
  if (s == "pull_bf16" || s == "pull") return Tp2Mode::pull_bf16;
  return Tp2Mode::auto_mode;
}

const char* tp2_mode_name(Tp2Mode m) noexcept {
  switch (m) {
    case Tp2Mode::push_q8: return "push_q8";
    case Tp2Mode::push_bf16: return "push_bf16";
    case Tp2Mode::sdma_overlap: return "sdma_overlap";
    case Tp2Mode::sdma_q8_overlap: return "sdma_q8_overlap";
    case Tp2Mode::hybrid_q8: return "hybrid_q8";
    case Tp2Mode::pull_bf16: return "pull_bf16";
    default: return "auto";
  }
}

bool tp2_graph_env_enabled() {
  const char* raw = std::getenv("TELA_TP_GRAPH");
  return !(raw && std::strcmp(raw, "0") == 0);
}

bool tp2_profile_env_enabled() {
  const char* raw = std::getenv("TELA_TP_PROFILE");
  return (raw && std::strcmp(raw, "1") == 0);
}

// ============================================================================
// 移植自 flash-engine 的 RDNA4 (gfx1201) PCIe 5.0 零 CPU 参与双卡 P2P 核函数族
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__)
using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ std::int8_t tp2_quant_i8(float v, float inv_sc) {
  int q = __float2int_rn(v * inv_sc);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  return static_cast<std::int8_t>(q);
}

__device__ __forceinline__ std::uint32_t tp2_load_step(const std::uint32_t* d_step) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __hip_atomic_load(const_cast<std::uint32_t*>(d_step), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
  return *reinterpret_cast<const volatile std::uint32_t*>(d_step);
#endif
}

// 纯 GPU 硬件双卡握手（零 CPU 栅栏、零跨卡 hipEvent、100% 兼容 HIP Graph）
// Posted Write 推旗标至对端本地 VRAM（严格晚于此前全部 peer_slot 过账写落盘），本卡纯轮询本地 my_flag（0 次跨 PCIe 读）
__global__ void tp2_p2p_sync_kernel(std::uint32_t* __restrict__ my_flag,
                                    std::uint32_t* __restrict__ peer_flag,
                                    std::uint32_t* __restrict__ d_local_step) {
#if defined(__HIP_DEVICE_COMPILE__)
  const std::uint32_t next_s =
      __hip_atomic_load(d_local_step, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
  __threadfence_system();
  __hip_atomic_store(d_local_step, next_s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  __hip_atomic_store(peer_flag, next_s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  while (__hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < next_s) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_s_sleep(1);
#endif
  }
#else
  const std::uint32_t next_s = *reinterpret_cast<volatile std::uint32_t*>(d_local_step) + 1u;
  __threadfence_system();
  *reinterpret_cast<volatile std::uint32_t*>(d_local_step) = next_s;
  atomicExch_system(peer_flag, next_s);
  while (atomicAdd_system(my_flag, 0u) < next_s) {
  }
#endif
}

// 128-bit Nontemporal Posted Push BF16（每次写 8 个 BF16 = 16B，绕过发送端 L2 直推对端槽，零跨 PCIe 读停顿）
__global__ void __launch_bounds__(256) tp2_push_bf16_128_kernel(const __nv_bfloat16* __restrict__ y_local,
                                                                void* __restrict__ peer_slot0,
                                                                void* __restrict__ peer_slot1,
                                                                const std::uint32_t* __restrict__ d_local_step,
                                                                std::size_t nvec8) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nvec8) return;
  const std::uint32_t next_s = tp2_load_step(d_local_step) + 1u;
  void* dst_raw = (next_s & 1u) ? peer_slot1 : peer_slot0;
#if defined(__HIP_DEVICE_COMPILE__)
  const u32x4* __restrict__ src = reinterpret_cast<const u32x4*>(y_local);
  u32x4* __restrict__ dst = reinterpret_cast<u32x4*>(dst_raw);
  __builtin_nontemporal_store(src[i], dst + i);
#if defined(__gfx1200__) || defined(__gfx1201__)
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
#else
  reinterpret_cast<uint4*>(dst_raw)[i] = reinterpret_cast<const uint4*>(y_local)[i];
#endif
}

// 100% 本地 HBM 128-bit 融合门控归约（读取本卡乒乓接收槽 + y_local + h_local，无跨 PCIe 读）
__global__ void __launch_bounds__(256) tp2_add_gated_local_bf16_128_kernel(
    const __nv_bfloat16* __restrict__ y_local,
    const void* __restrict__ my_slot0,
    const void* __restrict__ my_slot1,
    const std::uint32_t* __restrict__ d_local_step,
    const float* __restrict__ gate_table,
    int gate_stride,
    const norm::Range* __restrict__ ranges,
    int range_count,
    const std::int32_t* __restrict__ row_mod,
    __nv_bfloat16* __restrict__ h_local,
    int rows, int cols) {
  const int col8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col8 << 3;
  if (col >= cols) return;

  const std::uint32_t s = tp2_load_step(d_local_step);
  const __nv_bfloat16* __restrict__ y_peer = static_cast<const __nv_bfloat16*>((s & 1u) ? my_slot1 : my_slot0);

  auto fuse2 = [](std::uint32_t a_u, std::uint32_t b_u, std::uint32_t h_u, float ga, float gb) -> std::uint32_t {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a_u));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b_u));
    const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h_u));
    const __nv_bfloat162 o = __floats2bfloat162_rn(fmaf(ga, a.x + b.x, h.x), fmaf(gb, a.y + b.y, h.y));
    return *reinterpret_cast<const std::uint32_t*>(&o);
  };

  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const int mod = norm::find_mod(ranges, range_count, row_mod, row);
    const float* gp = gate_table + std::size_t(mod) * gate_stride + col;
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);

    const std::size_t off8 = (std::size_t(row) * cols + col) >> 3;
#if defined(__HIP_DEVICE_COMPILE__)
    const u32x4 yl_v = reinterpret_cast<const u32x4*>(y_local)[off8];
    // 非临时读确保绕过 RDNA4 本地 L1/L2 缓存，读到对端 SDMA 或 P2P 推送落盘的最新数据
    const u32x4 yp_v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(y_peer) + off8);
    const u32x4 hl_v = reinterpret_cast<const u32x4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_v[0], yl_v[1], yl_v[2], yl_v[3]};
    const std::uint32_t yp[4] = {yp_v[0], yp_v[1], yp_v[2], yp_v[3]};
    const std::uint32_t hl[4] = {hl_v[0], hl_v[1], hl_v[2], hl_v[3]};
#else
    const uint4 yl_q = reinterpret_cast<const uint4*>(y_local)[off8];
    const uint4 yp_q = reinterpret_cast<const uint4*>(y_peer)[off8];
    const uint4 hl_q = reinterpret_cast<const uint4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_q.x, yl_q.y, yl_q.z, yl_q.w};
    const std::uint32_t yp[4] = {yp_q.x, yp_q.y, yp_q.z, yp_q.w};
    const std::uint32_t hl[4] = {hl_q.x, hl_q.y, hl_q.z, hl_q.w};
#endif

    const std::uint32_t o0 = fuse2(yl[0], yp[0], hl[0], g0.x, g0.y);
    const std::uint32_t o1 = fuse2(yl[1], yp[1], hl[1], g0.z, g0.w);
    const std::uint32_t o2 = fuse2(yl[2], yp[2], hl[2], g1.x, g1.y);
    const std::uint32_t o3 = fuse2(yl[3], yp[3], hl[3], g1.z, g1.w);
#if defined(__HIP_DEVICE_COMPILE__)
    u32x4 out_v;
    out_v[0] = o0; out_v[1] = o1; out_v[2] = o2; out_v[3] = o3;
    reinterpret_cast<u32x4*>(h_local)[off8] = out_v;
#else
    reinterpret_cast<uint4*>(h_local)[off8] = make_uint4(o0, o1, o2, o3);
#endif
  }
}

// 128-bit Posted Push Q8_1（每 32 维独立 fp16 scale，PCIe 流量较 BF16 再砍 46.9%，要求 total_elems % 32 == 0）
// 槽位布局：[0 .. total_elems) 存 int8_t qs，[sc_off .. sc_off + (total_elems>>5)*2) 存 uint16_t fp16 scale
__global__ void __launch_bounds__(256) tp2_push_bf16_to_peer_q8_128_kernel(
    const __nv_bfloat16* __restrict__ y_local,
    void* __restrict__ peer_slot0,
    void* __restrict__ peer_slot1,
    const std::uint32_t* __restrict__ d_local_step,
    std::size_t total_elems,
    std::size_t sc_off) {
  const std::size_t nvec16 = total_elems >> 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const std::size_t wave_idx = std::size_t(blockIdx.x) * 8 + wave;
  const std::size_t wave_base_gid = wave_idx * 32;
  if (wave_base_gid >= nvec16) return;
  const std::size_t gid = wave_base_gid + lane;

  const std::uint32_t next_s = tp2_load_step(d_local_step) + 1u;
  std::uint8_t* peer_base = static_cast<std::uint8_t*>((next_s & 1u) ? peer_slot1 : peer_slot0);
  std::uint16_t* peer_sc16 = reinterpret_cast<std::uint16_t*>(peer_base + sc_off);

  std::uint16_t sc_u16 = 0;
  if (gid < nvec16) {
    const uint4* src4 = reinterpret_cast<const uint4*>(y_local) + gid * 2;
    const uint4 q0 = src4[0];
    const uint4 q1 = src4[1];
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
      vals[k * 2 + 0] = f2.x;
      vals[k * 2 + 1] = f2.y;
      amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
#if defined(__HIP_DEVICE_COMPILE__)
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
#else
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
#endif
    sc_u16 = __half_as_ushort(__float2half_rn(amax * (1.0f / 127.0f)));
    const float sc_f = __half2float(__ushort_as_half(sc_u16));
    const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    auto pack4 = [&](int base) -> std::uint32_t {
      const std::uint8_t b0 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 0], inv_sc));
      const std::uint8_t b1 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 1], inv_sc));
      const std::uint8_t b2 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 2], inv_sc));
      const std::uint8_t b3 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 3], inv_sc));
      return std::uint32_t(b0) | (std::uint32_t(b1) << 8) | (std::uint32_t(b2) << 16) | (std::uint32_t(b3) << 24);
    };
#if defined(__HIP_DEVICE_COMPILE__)
    u32x4 pk;
    pk[0] = pack4(0); pk[1] = pack4(4); pk[2] = pack4(8); pk[3] = pack4(12);
    __builtin_nontemporal_store(pk, reinterpret_cast<u32x4*>(peer_base) + gid);
#else
    reinterpret_cast<uint4*>(peer_base)[gid] = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
#endif
  }

  // 同 wave 16 个 32 维组的 fp16 scale 打包为 2 次 128-bit 非临时写推入对端
#if defined(__HIP_DEVICE_COMPILE__)
  const std::uint32_t sc_hi = static_cast<std::uint32_t>(__shfl_down(static_cast<std::uint32_t>(sc_u16), 2, 32));
  const std::uint32_t pair = static_cast<std::uint32_t>(sc_u16) | (sc_hi << 16);
  if (wave_base_gid + 32 <= nvec16) {
    const int base_lane = (lane & 1) * 16;
    const std::uint32_t p0 = __shfl(pair, base_lane + 0, 32);
    const std::uint32_t p1 = __shfl(pair, base_lane + 4, 32);
    const std::uint32_t p2 = __shfl(pair, base_lane + 8, 32);
    const std::uint32_t p3 = __shfl(pair, base_lane + 12, 32);
    if (lane < 2) {
      u32x4 spk;
      spk[0] = p0; spk[1] = p1; spk[2] = p2; spk[3] = p3;
      __builtin_nontemporal_store(spk, reinterpret_cast<u32x4*>(peer_sc16) + wave_idx * 2 + lane);
    }
  } else if (gid < nvec16 && (lane & 1) == 0) {
    __builtin_nontemporal_store(sc_u16, peer_sc16 + (gid >> 1));
  }
#if defined(__gfx1200__) || defined(__gfx1201__)
  asm volatile("s_wait_storecnt 0x0" ::: "memory");
#endif
#else
  if (gid < nvec16 && (lane & 1) == 0) {
    peer_sc16[gid >> 1] = sc_u16;
  }
#endif
}

// 100% 本地 HBM 读取 Q8_1 乒乓槽并融合反量化 + 门控残差回写 h_local（每线程 8 元素，cols=5376 整除 256）
__global__ void __launch_bounds__(256) tp2_add_gated_local_q8_128_kernel(
    const __nv_bfloat16* __restrict__ y_local,
    const void* __restrict__ my_slot0,
    const void* __restrict__ my_slot1,
    const std::uint32_t* __restrict__ d_local_step,
    std::size_t sc_off,
    const float* __restrict__ gate_table,
    int gate_stride,
    const norm::Range* __restrict__ ranges,
    int range_count,
    const std::int32_t* __restrict__ row_mod,
    __nv_bfloat16* __restrict__ h_local,
    int rows, int cols) {
  const int col8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col8 << 3;
  if (col >= cols) return;

  const std::uint32_t s = tp2_load_step(d_local_step);
  const std::uint8_t* __restrict__ base = static_cast<const std::uint8_t*>((s & 1u) ? my_slot1 : my_slot0);
  const std::uint16_t* __restrict__ sc16 = reinterpret_cast<const std::uint16_t*>(base + sc_off);

  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const std::size_t elem_base = std::size_t(row) * cols + col;
    const std::size_t off8 = elem_base >> 3;

    float sc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const u32x2 raw8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(base) + off8);
    if ((lane & 3) == 0) {
      sc = __half2float(__ushort_as_half(__builtin_nontemporal_load(sc16 + (elem_base >> 5))));
    }
    sc = __shfl(sc, lane & ~3, 32);
    const std::uint32_t r0 = raw8[0], r1 = raw8[1];
    const u32x4 yl_v = reinterpret_cast<const u32x4*>(y_local)[off8];
    const u32x4 hl_v = reinterpret_cast<const u32x4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_v[0], yl_v[1], yl_v[2], yl_v[3]};
    const std::uint32_t hl[4] = {hl_v[0], hl_v[1], hl_v[2], hl_v[3]};
#else
    const uint2 raw8 = reinterpret_cast<const uint2*>(base)[off8];
    sc = __half2float(__ushort_as_half(sc16[elem_base >> 5]));
    const std::uint32_t r0 = raw8.x, r1 = raw8.y;
    const uint4 yl_q = reinterpret_cast<const uint4*>(y_local)[off8];
    const uint4 hl_q = reinterpret_cast<const uint4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_q.x, yl_q.y, yl_q.z, yl_q.w};
    const std::uint32_t hl[4] = {hl_q.x, hl_q.y, hl_q.z, hl_q.w};
#endif

    const int mod = norm::find_mod(ranges, range_count, row_mod, row);
    const float* gp = gate_table + std::size_t(mod) * gate_stride + col;
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);

    auto fuse2_q8 = [&](std::uint32_t yl_u, std::uint32_t hl_u, std::int8_t qa, std::int8_t qb,
                        float ga, float gb) -> std::uint32_t {
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl_u));
      const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl_u));
      const float pa = static_cast<float>(qa) * sc;
      const float pb = static_cast<float>(qb) * sc;
      const __nv_bfloat162 o = __floats2bfloat162_rn(fmaf(ga, a.x + pa, h.x), fmaf(gb, a.y + pb, h.y));
      return *reinterpret_cast<const std::uint32_t*>(&o);
    };

    const std::uint32_t o0 = fuse2_q8(yl[0], hl[0], static_cast<std::int8_t>(r0 & 0xFFu),
                                      static_cast<std::int8_t>((r0 >> 8) & 0xFFu), g0.x, g0.y);
    const std::uint32_t o1 = fuse2_q8(yl[1], hl[1], static_cast<std::int8_t>((r0 >> 16) & 0xFFu),
                                      static_cast<std::int8_t>(r0 >> 24), g0.z, g0.w);
    const std::uint32_t o2 = fuse2_q8(yl[2], hl[2], static_cast<std::int8_t>(r1 & 0xFFu),
                                      static_cast<std::int8_t>((r1 >> 8) & 0xFFu), g1.x, g1.y);
    const std::uint32_t o3 = fuse2_q8(yl[3], hl[3], static_cast<std::int8_t>((r1 >> 16) & 0xFFu),
                                      static_cast<std::int8_t>(r1 >> 24), g1.z, g1.w);
#if defined(__HIP_DEVICE_COMPILE__)
    u32x4 out_v;
    out_v[0] = o0; out_v[1] = o1; out_v[2] = o2; out_v[3] = o3;
    reinterpret_cast<u32x4*>(h_local)[off8] = out_v;
#else
    reinterpret_cast<uint4*>(h_local)[off8] = make_uint4(o0, o1, o2, o3);
#endif
  }
}

// 行连续 Q8_1 本地分块量化核：每行 [0..cols) int8 + [cols..cols+(cols>>5)*2) uint16 fp16 scale（行长 5712B，16B 对齐）
// 命中 R9700 64 MiB L2 缓存极速量化，随后每个分块仅需 1 次连续 SDMA 推送（PCIe 流量再省 46.9%）
__global__ void __launch_bounds__(256) tp2_quant_chunk_bf16_to_q8_row_kernel(
    const __nv_bfloat16* __restrict__ y_chunk,
    std::uint8_t* __restrict__ q8_chunk_dst,
    int chunk_rows, int cols, std::size_t row_stride_q8) {
  const int g16 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int n_g16 = cols >> 4;
  if (g16 >= n_g16) return;

  for (int r = static_cast<int>(blockIdx.y); r < chunk_rows; r += static_cast<int>(gridDim.y)) {
    const uint4* src4 = reinterpret_cast<const uint4*>(y_chunk + std::size_t(r) * cols) + g16 * 2;
    const uint4 q0 = src4[0];
    const uint4 q1 = src4[1];
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
      vals[k * 2 + 0] = f2.x;
      vals[k * 2 + 1] = f2.y;
      amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
#if defined(__HIP_DEVICE_COMPILE__)
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
#else
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
#endif
    const std::uint16_t sc_u16 = __half_as_ushort(__float2half_rn(amax * (1.0f / 127.0f)));
    const float sc_f = __half2float(__ushort_as_half(sc_u16));
    const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    auto pack4 = [&](int base) -> std::uint32_t {
      const std::uint8_t b0 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 0], inv_sc));
      const std::uint8_t b1 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 1], inv_sc));
      const std::uint8_t b2 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 2], inv_sc));
      const std::uint8_t b3 = static_cast<std::uint8_t>(tp2_quant_i8(vals[base + 3], inv_sc));
      return std::uint32_t(b0) | (std::uint32_t(b1) << 8) | (std::uint32_t(b2) << 16) | (std::uint32_t(b3) << 24);
    };
    std::uint8_t* row_dst = q8_chunk_dst + std::size_t(r) * row_stride_q8;
    reinterpret_cast<uint4*>(row_dst)[g16] = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
    if ((g16 & 1) == 0) {
      reinterpret_cast<std::uint16_t*>(row_dst + cols)[g16 >> 1] = sc_u16;
    }
  }
}

// 100% 本地 HBM 读取行连续 Q8_1 乒乓槽并融合反量化 + 门控残差回写 h_local
__global__ void __launch_bounds__(256) tp2_add_gated_local_q8_row_128_kernel(
    const __nv_bfloat16* __restrict__ y_local,
    const void* __restrict__ my_slot0,
    const void* __restrict__ my_slot1,
    const std::uint32_t* __restrict__ d_local_step,
    std::size_t row_stride_q8,
    const float* __restrict__ gate_table,
    int gate_stride,
    const norm::Range* __restrict__ ranges,
    int range_count,
    const std::int32_t* __restrict__ row_mod,
    __nv_bfloat16* __restrict__ h_local,
    int rows, int cols) {
  const int col8 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col8 << 3;
  if (col >= cols) return;

  const std::uint32_t s = tp2_load_step(d_local_step);
  const std::uint8_t* __restrict__ slot_base = static_cast<const std::uint8_t*>((s & 1u) ? my_slot1 : my_slot0);

  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const std::uint8_t* __restrict__ row_base = slot_base + std::size_t(row) * row_stride_q8;
    const std::uint16_t* __restrict__ sc16 = reinterpret_cast<const std::uint16_t*>(row_base + cols);
    const std::size_t off8 = (std::size_t(row) * cols + col) >> 3;

    float sc = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const u32x2 raw8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(row_base) + col8);
    if ((lane & 3) == 0) {
      sc = __half2float(__ushort_as_half(__builtin_nontemporal_load(sc16 + (col8 >> 2))));
    }
    sc = __shfl(sc, lane & ~3, 32);
    const std::uint32_t r0 = raw8[0], r1 = raw8[1];
    const u32x4 yl_v = reinterpret_cast<const u32x4*>(y_local)[off8];
    const u32x4 hl_v = reinterpret_cast<const u32x4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_v[0], yl_v[1], yl_v[2], yl_v[3]};
    const std::uint32_t hl[4] = {hl_v[0], hl_v[1], hl_v[2], hl_v[3]};
#else
    const uint2 raw8 = reinterpret_cast<const uint2*>(row_base)[col8];
    sc = __half2float(__ushort_as_half(sc16[col8 >> 2]));
    const std::uint32_t r0 = raw8.x, r1 = raw8.y;
    const uint4 yl_q = reinterpret_cast<const uint4*>(y_local)[off8];
    const uint4 hl_q = reinterpret_cast<const uint4*>(h_local)[off8];
    const std::uint32_t yl[4] = {yl_q.x, yl_q.y, yl_q.z, yl_q.w};
    const std::uint32_t hl[4] = {hl_q.x, hl_q.y, hl_q.z, hl_q.w};
#endif

    const int mod = norm::find_mod(ranges, range_count, row_mod, row);
    const float* gp = gate_table + std::size_t(mod) * gate_stride + col;
    const float4 g0 = *reinterpret_cast<const float4*>(gp);
    const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);

    auto fuse2_q8 = [&](std::uint32_t yl_u, std::uint32_t hl_u, std::int8_t qa, std::int8_t qb,
                        float ga, float gb) -> std::uint32_t {
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl_u));
      const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl_u));
      const float pa = static_cast<float>(qa) * sc;
      const float pb = static_cast<float>(qb) * sc;
      const __nv_bfloat162 o = __floats2bfloat162_rn(fmaf(ga, a.x + pa, h.x), fmaf(gb, a.y + pb, h.y));
      return *reinterpret_cast<const std::uint32_t*>(&o);
    };

    const std::uint32_t o0 = fuse2_q8(yl[0], hl[0], static_cast<std::int8_t>(r0 & 0xFFu),
                                      static_cast<std::int8_t>((r0 >> 8) & 0xFFu), g0.x, g0.y);
    const std::uint32_t o1 = fuse2_q8(yl[1], hl[1], static_cast<std::int8_t>((r0 >> 16) & 0xFFu),
                                      static_cast<std::int8_t>(r0 >> 24), g0.z, g0.w);
    const std::uint32_t o2 = fuse2_q8(yl[2], hl[2], static_cast<std::int8_t>(r1 & 0xFFu),
                                      static_cast<std::int8_t>((r1 >> 8) & 0xFFu), g1.x, g1.y);
    const std::uint32_t o3 = fuse2_q8(yl[3], hl[3], static_cast<std::int8_t>((r1 >> 16) & 0xFFu),
                                      static_cast<std::int8_t>(r1 >> 24), g1.z, g1.w);
#if defined(__HIP_DEVICE_COMPILE__)
    u32x4 out_v;
    out_v[0] = o0; out_v[1] = o1; out_v[2] = o2; out_v[3] = o3;
    reinterpret_cast<u32x4*>(h_local)[off8] = out_v;
#else
    reinterpret_cast<uint4*>(h_local)[off8] = make_uint4(o0, o1, o2, o3);
#endif
  }
}

// 兼容旧版 / 无 P2P 宿主中转回退核函数（8B 向量化）
__global__ void tp2_allreduce_add_gated_vec4_kernel(const __nv_bfloat16* __restrict__ y_local,
                                                    const __nv_bfloat16* __restrict__ y_peer,
                                                    const float* __restrict__ gate_table,
                                                    int gate_stride,
                                                    const norm::Range* __restrict__ ranges,
                                                    int range_count,
                                                    const std::int32_t* __restrict__ row_mod,
                                                    __nv_bfloat16* __restrict__ h_local,
                                                    int rows, int cols) {
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col4 << 2;
  if (col >= cols) return;
  for (int row = static_cast<int>(blockIdx.y); row < rows; row += static_cast<int>(gridDim.y)) {
    const int mod = norm::find_mod(ranges, range_count, row_mod, row);
    const float4 g = *reinterpret_cast<const float4*>(gate_table + std::size_t(mod) * gate_stride + col);
    const std::size_t off = std::size_t(row) * cols + col;
    const uint2 yl = *reinterpret_cast<const uint2*>(y_local + off);
    const uint2 yp = *reinterpret_cast<const uint2*>(y_peer + off);
    const uint2 hl = *reinterpret_cast<const uint2*>(h_local + off);
    const float2 yl01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl.x));
    const float2 yl23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl.y));
    const float2 yp01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yp.x));
    const float2 yp23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yp.y));
    const float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl.x));
    const float2 h23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl.y));
    uint2 out;
    *reinterpret_cast<__nv_bfloat162*>(&out.x) =
        __floats2bfloat162_rn(fmaf(g.x, yl01.x + yp01.x, h01.x), fmaf(g.y, yl01.y + yp01.y, h01.y));
    *reinterpret_cast<__nv_bfloat162*>(&out.y) =
        __floats2bfloat162_rn(fmaf(g.z, yl23.x + yp23.x, h23.x), fmaf(g.w, yl23.y + yp23.y, h23.y));
    *reinterpret_cast<uint2*>(h_local + off) = out;
  }
}

// ============================================================================
// 多线程单遍连续切片工具（顺序扫描源权重一次，同时填满左半与右半，避免冷盘二次页错）
// ============================================================================

void split_cols_parallel(const std::byte* src, std::byte* dst0, std::byte* dst1, int rows, int full_cols,
                         int n_threads) {
  const int half_cols = full_cols / 2;
  const std::size_t src_stride = std::size_t(full_cols);
  const std::size_t dst_stride = std::size_t(half_cols);
  if (n_threads <= 1 || rows < 256) {
    for (int r = 0; r < rows; ++r) {
      const std::byte* s = src + std::size_t(r) * src_stride;
      std::memcpy(dst0 + std::size_t(r) * dst_stride, s, dst_stride);
      std::memcpy(dst1 + std::size_t(r) * dst_stride, s + dst_stride, dst_stride);
    }
    return;
  }
  const int workers = std::min(n_threads, rows);
  std::vector<std::thread> pool;
  pool.reserve(workers);
  const int chunk = (rows + workers - 1) / workers;
  for (int t = 0; t < workers; ++t) {
    const int r0 = t * chunk;
    const int r1 = std::min(rows, r0 + chunk);
    if (r0 >= r1) break;
    pool.emplace_back([=] {
      for (int r = r0; r < r1; ++r) {
        const std::byte* s = src + std::size_t(r) * src_stride;
        std::memcpy(dst0 + std::size_t(r) * dst_stride, s, dst_stride);
        std::memcpy(dst1 + std::size_t(r) * dst_stride, s + dst_stride, dst_stride);
      }
    });
  }
  for (auto& th : pool) th.join();
}

void split_rows_parallel(const std::byte* src, std::byte* dst0, std::byte* dst1, int n_parts, int part_rows, int cols,
                         int n_threads) {
  const int half_part = part_rows / 2;
  const std::size_t part_bytes = std::size_t(half_part) * cols;
  auto copy_range = [&](std::byte* d, const std::byte* s, std::size_t bytes) {
    if (n_threads <= 1 || bytes < (4ull << 20)) {
      std::memcpy(d, s, bytes);
      return;
    }
    const int w = std::min(n_threads, 8);
    const std::size_t step = (bytes + w - 1) / w;
    std::vector<std::thread> pool;
    pool.reserve(w);
    for (int t = 0; t < w; ++t) {
      const std::size_t off = std::size_t(t) * step;
      if (off >= bytes) break;
      const std::size_t len = std::min(step, bytes - off);
      pool.emplace_back([=] { std::memcpy(d + off, s + off, len); });
    }
    for (auto& th : pool) th.join();
  };
  for (int p = 0; p < n_parts; ++p) {
    const std::size_t src_r0 = std::size_t(p) * part_rows;
    const std::size_t src_r1 = src_r0 + half_part;
    const std::size_t dst_r = std::size_t(p) * half_part;
    copy_range(dst0 + dst_r * cols, src + src_r0 * cols, part_bytes);
    copy_range(dst1 + dst_r * cols, src + src_r1 * cols, part_bytes);
  }
}

bool parse_tp_device_pair(int count, int current_dev, int& dev0, int& dev1) {
  dev0 = current_dev;
  dev1 = (dev0 == 0) ? 1 : 0;
  const char* raw = std::getenv("TELA_TP_DEVICES");
  if (!raw || !*raw) return dev0 >= 0 && dev0 < count && dev1 >= 0 && dev1 < count && dev0 != dev1;
  int a = -1, b = -1;
  if (std::sscanf(raw, "%d,%d", &a, &b) == 2 && a >= 0 && a < count && b >= 0 && b < count && a != b) {
    dev0 = a;
    dev1 = b;
    return true;
  }
  return false;
}

#if defined(TELA_ROCM)
void warmup_rocm_blas_on_device(cudaStream_t stream) {
  constexpr int m = 64, n = 64, k = 64;
  void* d_buf = nullptr;
  const std::size_t bytes = 64 * 1024;
  CUDA_CHECK(cudaMalloc(&d_buf, bytes));
  CUDA_CHECK(cudaMemsetAsync(d_buf, 0, bytes, stream));
  auto* base = static_cast<std::uint8_t*>(d_buf);
  void* w_ptr = base;
  void* x_ptr = base + 16384;
  void* y_ptr = base + 32768;
  try {
    linear::dense_gemm(linear::DenseGemm{.w = w_ptr,
                                         .x = x_ptr,
                                         .y = y_ptr,
                                         .m = m,
                                         .n = n,
                                         .k = k,
                                         .ab_type = CUDA_R_8I,
                                         .cd_type = CUDA_R_32I,
                                         .compute = CUBLAS_COMPUTE_32I,
                                         .alpha = 1.f,
                                         .beta = 0.f,
                                         .trans_w = true,
                                         .trans_x = false},
                       stream);
    linear::dense_gemm(linear::DenseGemm{.w = w_ptr,
                                         .x = x_ptr,
                                         .y = y_ptr,
                                         .m = 16,
                                         .n = n,
                                         .k = k,
                                         .ab_type = CUDA_R_16BF,
                                         .cd_type = CUDA_R_32F,
                                         .compute = CUBLAS_COMPUTE_32F,
                                         .alpha = 1.f,
                                         .beta = 0.f,
                                         .trans_w = true,
                                         .trans_x = false},
                       stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (...) {
    (void)cudaFree(d_buf);
    throw;
  }
  CUDA_CHECK(cudaFree(d_buf));
}
#endif

void stage_step_tables_tp2(const Buffers& b, int step, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(b.step_curve, b.curve + std::size_t(step) * b.timesteps * curve_dim,
                             std::size_t(b.timesteps) * curve_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.step_ranges, b.ranges + std::size_t(step) * b.range_count,
                             std::size_t(b.range_count) * sizeof(norm::Range), cudaMemcpyDeviceToDevice, stream));
  if (b.row_mod && b.step_row_mod && b.row_mod_stride > 0) {
    CUDA_CHECK(cudaMemcpyAsync(b.step_row_mod, b.row_mod + std::size_t(step) * b.row_mod_stride,
                               std::size_t(b.row_mod_stride) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
  }
}

bool all_qkv_stats_valid_tp2(const Buffers& b) {
  for (int blk = 0; blk < block_count; ++blk)
    if (!b.qkv_stats_valid[blk * k_qkv_branches + b.qkv_cfg_branch]) return false;
  return true;
}

// 副卡分支缓存（0=cond, 1=uncond），避免 CFG>1 每步切表时销毁并重建 Spark reblock_cache
struct Rank1BranchCache {
  bool ready = false;
  Arena arena;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  std::int32_t* row_mod = nullptr;
  void* plan_state = nullptr;
  plan::Resources plan;
  bool plan_open = false;
  int range_count = 0;
  int row_mod_stride = 0;

  // 源表签名（与 GPU 0 当前活动分支比对，一致则零拷贝 O(1) 切换）
  const __nv_bfloat16* src_rope = nullptr;
  const norm::Range* src_ranges = nullptr;
  const std::int32_t* src_row_mod = nullptr;
  int src_rows = 0;
  int src_range_count = 0;
  int src_row_mod_stride = 0;
};

struct Tp2GraphKey {
  int rows = 0;
  int cfg_branch = 0;
  int mode = 0;
  bool has_lagged = false;
  std::uintptr_t h0 = 0;
  std::uintptr_t h1 = 0;
  std::uintptr_t rope0 = 0;
  std::uintptr_t plan_state0 = 0;
  std::uintptr_t stream0 = 0;
  bool operator==(const Tp2GraphKey&) const = default;
};

struct Tp2GraphEntry {
  Tp2GraphKey key{};
  cudaGraphExec_t exec0 = nullptr;
  cudaGraphExec_t exec1 = nullptr;
  int nodes0 = 0;
  int nodes1 = 0;
  perf::FusionList fusions{};
};

struct Tp2ProfEvents {
  bool created = false;
  // 每块 6 个时间点：0=qkv_attn前, 1=out_proj前, 2=ar0前, 3=mlp前, 4=ar1前, 5=块尾
  cudaEvent_t ev[block_count][6]{};
  cudaEvent_t ev_step_begin = nullptr;
  cudaEvent_t ev_step_end = nullptr;
  void ensure_created() {
    if (created) return;
    CUDA_CHECK(cudaEventCreate(&ev_step_begin));
    CUDA_CHECK(cudaEventCreate(&ev_step_end));
    for (int b = 0; b < block_count; ++b) {
      for (int s = 0; s < 6; ++s) CUDA_CHECK(cudaEventCreate(&ev[b][s]));
    }
    created = true;
  }
  void destroy() {
    if (!created) return;
    (void)cudaEventDestroy(ev_step_begin);
    (void)cudaEventDestroy(ev_step_end);
    for (int b = 0; b < block_count; ++b) {
      for (int s = 0; s < 6; ++s) (void)cudaEventDestroy(ev[b][s]);
    }
    created = false;
  }
};

}  // namespace

struct Tp2State {
  int dev0 = 0;
  int dev1 = 1;
  bool p2p_enabled = false;
  Tp2Mode req_mode = Tp2Mode::auto_mode;
  Tp2Mode active_step_mode = Tp2Mode::push_bf16;
  bool graph_enabled = true;
  bool profile_enabled = false;
  bool profiling_this_step = false;
  bool capturing_graph = false;

  cudaStream_t stream1 = nullptr;
  cudaStream_t copy_stream[2]{nullptr, nullptr};

  // GPU 1 专属模型实例（持有分片权重、显存池、激活区与注意力计划）
  std::unique_ptr<Model> rank1;
  Rank1BranchCache branches[2];
  int active_rank1_branch = -1;

  // 移植自 flash-engine 的双卡乒乓 P2P 接收槽 + 本地 Q8_1 分块量化暂存区 + GPU 端无锁旗标与步号
  void* p2p_slot[2][2]{{nullptr, nullptr}, {nullptr, nullptr}};
  void* q8_stage[2]{nullptr, nullptr};
  std::size_t p2p_slot_cap = 0;
  std::uint32_t* p2p_flag[2]{nullptr, nullptr};
  std::uint32_t* p2p_step[2]{nullptr, nullptr};
  std::uint64_t host_step[2]{0, 0};

  // SDMA 分块计算/通信重叠状态（每卡各自独立，零竞争）
  cudaEvent_t ev_chunk[2][kMaxChunkEvents]{};
  cudaEvent_t ev_copy_done[2]{nullptr, nullptr};
  const __nv_bfloat16* sdma_y_ptr[2]{nullptr, nullptr};
  int sdma_cols[2]{0, 0};
  int sdma_slot[2]{0, 0};
  int sdma_chunks[2]{0, 0};
  int sdma_phase[2]{0, 0};

  // 旧版 pull_bf16 / 无 P2P 宿主中转兼容事件与栅栏
  cudaEvent_t ev_ready[2][2]{};
  cudaEvent_t ev_done[2][2]{};
  cudaEvent_t ev_h_bcast = nullptr;
  std::atomic<int> phase_arrive[2]{0, 0};
  std::atomic<int> phase_gen[2]{0, 0};
  std::atomic<int> done_arrive[2]{0, 0};
  std::atomic<int> done_gen[2]{0, 0};
  const __nv_bfloat16* y_ptr[2]{nullptr, nullptr};
  __nv_bfloat16* peer_y_buf[2]{nullptr, nullptr};
  std::size_t peer_y_cap = 0;

  // 双卡独立 HIP Graph 缓存
  std::vector<Tp2GraphEntry> graphs;
  bool graph_warmed[3]{false, false, false};
  bool graph_failed = false;

  // 请求静态签名
  int prepared_eval_count = 0;
  int prepared_max_rows = 0;
  std::size_t max_plan_state_bytes = 0;
  const float* synced_curve = nullptr;

  // 可选分阶段剖析器
  Tp2ProfEvents prof;

  // 常驻 GPU 1 工作线程
  std::thread worker;
  std::mutex mu;
  std::condition_variable cv_job;
  std::condition_variable cv_done;
  std::function<void()> job;
  std::exception_ptr job_err;
  bool has_job = false;
  bool stop = false;

  void start_worker() {
    worker = std::thread([this] {
      CUDA_CHECK(cudaSetDevice(dev1));
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));
      CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream[1], cudaStreamNonBlocking));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_copy_done[1], cudaEventDisableTiming));
      for (int i = 0; i < kMaxChunkEvents; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_chunk[1][i], cudaEventDisableTiming));
      }
      for (int p = 0; p < 2; ++p) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready[1][p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_done[1][p], cudaEventDisableTiming));
      }
      CUDA_CHECK(cudaMalloc(&p2p_flag[1], 8 * sizeof(std::uint32_t)));
      CUDA_CHECK(cudaMalloc(&p2p_step[1], 8 * sizeof(std::uint32_t)));
      CUDA_CHECK(cudaMemset(p2p_flag[1], 0, 8 * sizeof(std::uint32_t)));
      CUDA_CHECK(cudaMemset(p2p_step[1], 0, 8 * sizeof(std::uint32_t)));

      for (;;) {
        std::function<void()> fn;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_job.wait(lk, [&] { return has_job || stop; });
          if (stop && !has_job) break;
          fn = std::move(job);
        }
        std::exception_ptr err;
        try {
          fn();
        } catch (...) {
          err = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          job_err = err;
          has_job = false;
        }
        cv_done.notify_one();
      }

      // 在 dev1 上安全清理图、分支缓存、P2P 槽、模型与流
      for (auto& g : graphs) {
        if (g.exec1) {
          (void)cudaGraphExecDestroy(g.exec1);
          g.exec1 = nullptr;
        }
      }
      if (rank1 && active_rank1_branch >= 0 && active_rank1_branch < 2) {
        branches[active_rank1_branch].plan = std::move(rank1->plan);
        active_rank1_branch = -1;
      }
      for (int br = 0; br < 2; ++br) {
        if (branches[br].plan_open) {
          plan::close(branches[br].plan);
          branches[br].plan_open = false;
        }
        branches[br].arena = {};
      }
      rank1.reset();
      for (int s = 0; s < 2; ++s) {
        if (p2p_slot[1][s]) {
          (void)cudaFree(p2p_slot[1][s]);
          p2p_slot[1][s] = nullptr;
        }
      }
      if (q8_stage[1]) {
        (void)cudaFree(q8_stage[1]);
        q8_stage[1] = nullptr;
      }
      if (p2p_flag[1]) {
        (void)cudaFree(p2p_flag[1]);
        p2p_flag[1] = nullptr;
      }
      if (p2p_step[1]) {
        (void)cudaFree(p2p_step[1]);
        p2p_step[1] = nullptr;
      }
      if (peer_y_buf[1]) {
        (void)cudaFree(peer_y_buf[1]);
        peer_y_buf[1] = nullptr;
      }
      for (int i = 0; i < kMaxChunkEvents; ++i) {
        if (ev_chunk[1][i]) (void)cudaEventDestroy(ev_chunk[1][i]);
      }
      if (ev_copy_done[1]) (void)cudaEventDestroy(ev_copy_done[1]);
      for (int p = 0; p < 2; ++p) {
        if (ev_ready[1][p]) (void)cudaEventDestroy(ev_ready[1][p]);
        if (ev_done[1][p]) (void)cudaEventDestroy(ev_done[1][p]);
      }
      if (copy_stream[1]) (void)cudaStreamDestroy(copy_stream[1]);
      if (stream1) (void)cudaStreamDestroy(stream1);
    });
  }

  void run_on_rank1_sync(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = std::move(fn);
      job_err = nullptr;
      has_job = true;
    }
    cv_job.notify_one();
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return !has_job; });
    if (job_err) std::rethrow_exception(job_err);
  }

  void launch_on_rank1(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = std::move(fn);
      job_err = nullptr;
      has_job = true;
    }
    cv_job.notify_one();
  }

  void wait_rank1() {
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return !has_job; });
    if (job_err) std::rethrow_exception(job_err);
  }

  void clear_graphs() {
    if (graphs.empty()) return;
    run_on_rank1_sync([&] {
      for (auto& g : graphs) {
        if (g.exec1) {
          (void)cudaGraphExecDestroy(g.exec1);
          g.exec1 = nullptr;
        }
      }
    });
    for (auto& g : graphs) {
      if (g.exec0) {
        (void)cudaGraphExecDestroy(g.exec0);
        g.exec0 = nullptr;
      }
    }
    graphs.clear();
    graph_warmed[0] = graph_warmed[1] = graph_warmed[2] = false;
    graph_failed = false;
  }

  void barrier_two(std::atomic<int>& arrive, std::atomic<int>& gen) {
    const int g = gen.load(std::memory_order_acquire);
    if (arrive.fetch_add(1, std::memory_order_acq_rel) == 1) {
      arrive.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) {
      }
    }
  }

  ~Tp2State() {
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_job.notify_one();
      worker.join();
    }
    (void)cudaSetDevice(dev0);
    for (auto& g : graphs) {
      if (g.exec0) {
        (void)cudaGraphExecDestroy(g.exec0);
        g.exec0 = nullptr;
      }
    }
    graphs.clear();
    prof.destroy();
    for (int s = 0; s < 2; ++s) {
      if (p2p_slot[0][s]) {
        (void)cudaFree(p2p_slot[0][s]);
        p2p_slot[0][s] = nullptr;
      }
    }
    if (q8_stage[0]) {
      (void)cudaFree(q8_stage[0]);
      q8_stage[0] = nullptr;
    }
    if (p2p_flag[0]) {
      (void)cudaFree(p2p_flag[0]);
      p2p_flag[0] = nullptr;
    }
    if (p2p_step[0]) {
      (void)cudaFree(p2p_step[0]);
      p2p_step[0] = nullptr;
    }
    if (peer_y_buf[0]) {
      (void)cudaFree(peer_y_buf[0]);
      peer_y_buf[0] = nullptr;
    }
    for (int i = 0; i < kMaxChunkEvents; ++i) {
      if (ev_chunk[0][i]) (void)cudaEventDestroy(ev_chunk[0][i]);
    }
    if (ev_copy_done[0]) (void)cudaEventDestroy(ev_copy_done[0]);
    for (int p = 0; p < 2; ++p) {
      if (ev_ready[0][p]) (void)cudaEventDestroy(ev_ready[0][p]);
      if (ev_done[0][p]) (void)cudaEventDestroy(ev_done[0][p]);
    }
    if (ev_h_bcast) (void)cudaEventDestroy(ev_h_bcast);
    if (copy_stream[0]) (void)cudaStreamDestroy(copy_stream[0]);
  }
};

bool tp2_requested() {
  const char* env = std::getenv("TELA_TP");
  if (!env || std::strcmp(env, "2") != 0) return false;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return false;
  return true;
}

void tp2_destroy(Tp2State* state) { delete state; }

bool tp2_uses_sdma_overlap(const Tp2State& tp2) noexcept {
  return tp2.p2p_enabled && !tp2.capturing_graph &&
         (tp2.active_step_mode == Tp2Mode::sdma_overlap ||
          tp2.active_step_mode == Tp2Mode::sdma_q8_overlap ||
          tp2.active_step_mode == Tp2Mode::hybrid_q8);
}

void tp2_sdma_chunk_begin(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local, int cols) noexcept {
  tp2.sdma_y_ptr[rank] = y_local;
  tp2.sdma_cols[rank] = cols;
  tp2.sdma_slot[rank] = static_cast<int>((tp2.host_step[rank] + 1u) & 1u);
  tp2.sdma_chunks[rank] = 0;
  tp2.sdma_phase[rank] = phase;
}

void tp2_sdma_on_chunk(void* raw_ctx, int row_begin, int rows, cudaStream_t stream) {
  auto* c = static_cast<Tp2ChunkCtx*>(raw_ctx);
  Tp2State& tp2 = *c->tp2;
  const int rank = c->rank;
  if (!tp2_uses_sdma_overlap(tp2) || rows <= 0) return;
  // hybrid_q8：phase 0 (out_proj) 极短不走 SDMA 避免争抢 HBM，直接由 phase 0 末尾 push_q8 推完；phase 1 (mlp) 全量走 Q8_1 SDMA 重叠
  if (tp2.active_step_mode == Tp2Mode::hybrid_q8 && c->phase == 0) return;

  const int peer = rank ^ 1;
  const int my_dev = (rank == 0) ? tp2.dev0 : tp2.dev1;
  const int peer_dev = (peer == 0) ? tp2.dev0 : tp2.dev1;
  const int slot = tp2.sdma_slot[rank];
  const int ev_idx = tp2.sdma_chunks[rank] % kMaxChunkEvents;
  ++tp2.sdma_chunks[rank];

  const bool use_q8 = (tp2.active_step_mode == Tp2Mode::sdma_q8_overlap ||
                       tp2.active_step_mode == Tp2Mode::hybrid_q8);
  if (use_q8 && (c->cols & 31) == 0) {
    const std::size_t row_stride_q8 = std::size_t(c->cols) + std::size_t(c->cols >> 5) * sizeof(std::uint16_t);
    const std::size_t byte_off = std::size_t(row_begin) * row_stride_q8;
    const std::size_t bytes = std::size_t(rows) * row_stride_q8;
    auto* local_q8 = static_cast<std::uint8_t*>(tp2.q8_stage[rank]) + byte_off;
    auto* peer_q8 = static_cast<std::uint8_t*>(tp2.p2p_slot[peer][slot]) + byte_off;
    const dim3 qgrid(((c->cols >> 4) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
    tp2_quant_chunk_bf16_to_q8_row_kernel<<<qgrid, 256, 0, stream>>>(
        c->y_local + std::size_t(row_begin) * c->cols, local_q8, rows, c->cols, row_stride_q8);
    CUDA_CHECK(cudaEventRecord(tp2.ev_chunk[rank][ev_idx], stream));
    CUDA_CHECK(cudaStreamWaitEvent(tp2.copy_stream[rank], tp2.ev_chunk[rank][ev_idx], 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(peer_q8, peer_dev, local_q8, my_dev, bytes, tp2.copy_stream[rank]));
    return;
  }

  const std::size_t elem_off = std::size_t(row_begin) * c->cols;
  const std::size_t bytes = std::size_t(rows) * c->cols * sizeof(__nv_bfloat16);
  auto* dst = static_cast<__nv_bfloat16*>(tp2.p2p_slot[peer][slot]) + elem_off;
  const __nv_bfloat16* src = c->y_local + elem_off;

  CUDA_CHECK(cudaEventRecord(tp2.ev_chunk[rank][ev_idx], stream));
  CUDA_CHECK(cudaStreamWaitEvent(tp2.copy_stream[rank], tp2.ev_chunk[rank][ev_idx], 0));
  CUDA_CHECK(cudaMemcpyPeerAsync(dst, peer_dev, src, my_dev, bytes, tp2.copy_stream[rank]));
}

void tp2_profile_mark(Tp2State& tp2, int rank, int block, int slot, cudaStream_t stream) {
  if (!tp2.profiling_this_step || rank != 0 || tp2.capturing_graph) return;
  if (block >= 0 && block < block_count && slot >= 0 && slot < 6) {
    CUDA_CHECK(cudaEventRecord(tp2.prof.ev[block][slot], stream));
  }
}

bool tp2_load_blocks(Model& model, const Safetensors& file, const std::string& root, cudaStream_t stream) {
  if (!tp2_requested()) return false;
  if (model.profile.precision.weights != linear::Format::int8) {
    log("tp2", "TELA_TP=2 requires INT8 DiT weights; falling back to single-GPU load");
    return false;
  }

  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  int cur_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  int dev0 = 0, dev1 = 1;
  if (!parse_tp_device_pair(count, cur_dev, dev0, dev1)) {
    log("tp2", "invalid TELA_TP_DEVICES or insufficient GPUs; falling back to single-GPU load");
    return false;
  }
  if (dev0 != cur_dev) {
    log("tp2", std::format("TELA_TP_DEVICES first GPU ({}) != active device ({}); use HIP_VISIBLE_DEVICES to bind pair",
                           dev0, cur_dev));
    return false;
  }

  int can01 = 0, can10 = 0;
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
  const bool p2p_ok = (can01 && can10);
  if (!p2p_ok) {
    log("tp2", std::format("GPU {} <-> GPU {} 无直接 P2P，启用宿主中转 TP=2 回退路径", dev0, dev1));
  } else {
    cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
    if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e0);
    (void)cudaGetLastError();
    CUDA_CHECK(cudaSetDevice(dev1));
    cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
    if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e1);
    (void)cudaGetLastError();
    CUDA_CHECK(cudaSetDevice(dev0));
  }

  std::unique_ptr<Tp2State, Tp2Deleter> tp2(new Tp2State());
  tp2->dev0 = dev0;
  tp2->dev1 = dev1;
  tp2->p2p_enabled = p2p_ok;
  tp2->req_mode = parse_tp2_mode();
  tp2->graph_enabled = tp2_graph_env_enabled();
  tp2->profile_enabled = tp2_profile_env_enabled();

  CUDA_CHECK(cudaStreamCreateWithFlags(&tp2->copy_stream[0], cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_copy_done[0], cudaEventDisableTiming));
  for (int i = 0; i < kMaxChunkEvents; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_chunk[0][i], cudaEventDisableTiming));
  }
  for (int p = 0; p < 2; ++p) {
    CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_ready[0][p], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_done[0][p], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_h_bcast, cudaEventDisableTiming));
  CUDA_CHECK(cudaMalloc(&tp2->p2p_flag[0], 8 * sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMalloc(&tp2->p2p_step[0], 8 * sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMemset(tp2->p2p_flag[0], 0, 8 * sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMemset(tp2->p2p_step[0], 0, 8 * sizeof(std::uint32_t)));
  if (tp2->profile_enabled) tp2->prof.ensure_created();

  tp2->start_worker();

  const gpu::Profile prof0 = model.profile;
  const bool has_audio = model.weights.has_audio;
  const bool adaln_unpruned = model.weights.adaln_unpruned;
  tp2->run_on_rank1_sync([&] {
    tp2->rank1 = std::make_unique<Model>();
    tp2->rank1->profile = prof0;
    tp2->rank1->profile.facts = gpu::read(dev1);
    tp2->rank1->weights.has_audio = has_audio;
    tp2->rank1->weights.adaln_unpruned = adaln_unpruned;
    tp2->rank1->tp_size = 2;
    tp2->rank1->tp_rank = 1;
    tp2->rank1->resident_blocks = block_count;
  });

  model.tp_size = 2;
  model.tp_rank = 0;
  model.resident_blocks = block_count;

  // 锁页双卡并发暂存缓冲（双槽乒乓：CPU 8 线程切片下一张量的同时，GPU 0 与 GPU 1 通过 PCIe 5.0 DMA 并行上传）
  constexpr std::size_t kPinnedSlotBytes = std::size_t(2) * kTpFfn * hidden;  // 77.07 MB，覆盖最大切片 fc1
  struct PinnedPool {
    std::byte* h0[2]{nullptr, nullptr};
    std::byte* h1[2]{nullptr, nullptr};
    bool pinned = false;
    std::vector<std::byte> fb0[2], fb1[2];
    PinnedPool() {
      cudaError_t e0 = cudaHostAlloc(&h0[0], kPinnedSlotBytes, cudaHostAllocDefault);
      cudaError_t e1 = (e0 == cudaSuccess) ? cudaHostAlloc(&h1[0], kPinnedSlotBytes, cudaHostAllocDefault) : e0;
      cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&h0[1], kPinnedSlotBytes, cudaHostAllocDefault) : e1;
      cudaError_t e3 = (e2 == cudaSuccess) ? cudaHostAlloc(&h1[1], kPinnedSlotBytes, cudaHostAllocDefault) : e2;
      if (e3 == cudaSuccess) {
        pinned = true;
      } else {
        (void)cudaGetLastError();
        release();
        for (int s = 0; s < 2; ++s) {
          fb0[s].resize(kPinnedSlotBytes);
          fb1[s].resize(kPinnedSlotBytes);
          h0[s] = fb0[s].data();
          h1[s] = fb1[s].data();
        }
      }
    }
    void release() {
      if (pinned) {
        for (int s = 0; s < 2; ++s) {
          if (h0[s]) (void)cudaFreeHost(h0[s]);
          if (h1[s]) (void)cudaFreeHost(h1[s]);
          h0[s] = h1[s] = nullptr;
        }
        pinned = false;
      }
    }
    ~PinnedPool() { release(); }
  } pool;

  const int slice_threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
  int ping = 0;
  bool inflight[2]{false, false};
  cudaEvent_t ev_h2d0[2]{nullptr, nullptr};
  cudaEvent_t ev_h2d1[2]{nullptr, nullptr};
  for (int s = 0; s < 2; ++s) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d0[s], cudaEventDisableTiming));
  }
  tp2->run_on_rank1_sync([&] {
    for (int s = 0; s < 2; ++s) {
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d1[s], cudaEventDisableTiming));
    }
  });
  auto cleanup_h2d_events = [&] {
    for (int s = 0; s < 2; ++s) {
      if (ev_h2d0[s]) (void)cudaEventDestroy(ev_h2d0[s]);
    }
    tp2->run_on_rank1_sync([&] {
      for (int s = 0; s < 2; ++s) {
        if (ev_h2d1[s]) (void)cudaEventDestroy(ev_h2d1[s]);
      }
    });
  };

  auto wait_slot = [&](int s) {
    if (!inflight[s]) return;
    CUDA_CHECK(cudaEventSynchronize(ev_h2d0[s]));
    tp2->run_on_rank1_sync([&] { CUDA_CHECK(cudaEventSynchronize(ev_h2d1[s])); });
    inflight[s] = false;
  };

  auto upload_both_async = [&](void* d0, void* d1, int s, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpyAsync(d0, pool.h0[s], bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(ev_h2d0[s], stream));
    tp2->launch_on_rank1([&, d1, s, bytes] {
      CUDA_CHECK(cudaMemcpyAsync(d1, pool.h1[s], bytes, cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaEventRecord(ev_h2d1[s], tp2->stream1));
    });
    tp2->wait_rank1();
    inflight[s] = true;
  };

  std::vector<float> scale0, scale1;
  std::vector<__nv_bfloat16> bias0, bias1;

  auto upload_small_both = [&](void* d0, const void* s0, void* d1, const void* s1, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpyAsync(d0, s0, bytes, cudaMemcpyHostToDevice, stream));
    tp2->launch_on_rank1([&, d1, s1, bytes] {
      CUDA_CHECK(cudaMemcpyAsync(d1, s1, bytes, cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
    });
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tp2->wait_rank1();
  };

  auto load_replicated_bf16 = [&](const std::string& name, std::size_t elem_count, const __nv_bfloat16*& p0,
                                  const __nv_bfloat16*& p1) {
    std::vector<__nv_bfloat16> buf(elem_count);
    read_into(file, root + name, buf.data(), elem_count);
    const std::size_t bytes = elem_count * sizeof(__nv_bfloat16);
    void* d0 = model.heap.alloc(bytes);
    void* d1 = nullptr;
    tp2->run_on_rank1_sync([&] { d1 = tp2->rank1->heap.alloc(bytes); });
    upload_small_both(d0, buf.data(), d1, buf.data(), bytes);
    p0 = static_cast<const __nv_bfloat16*>(d0);
    p1 = static_cast<const __nv_bfloat16*>(d1);
  };

  auto load_replicated_f32_bias = [&](const std::string& name, std::size_t elem_count, const float*& p0,
                                      const float*& p1) {
    std::vector<float> buf(elem_count, 0.f);
    if (file.has(root + name)) read_into(file, root + name, buf.data(), elem_count);
    const std::size_t bytes = elem_count * sizeof(float);
    void* d0 = model.heap.alloc(bytes);
    void* d1 = nullptr;
    tp2->run_on_rank1_sync([&] { d1 = tp2->rank1->heap.alloc(bytes); });
    upload_small_both(d0, buf.data(), d1, buf.data(), bytes);
    p0 = static_cast<const float*>(d0);
    p1 = static_cast<const float*>(d1);
  };

  auto alloc_int8_weight = [&](Heap& heap, int rows, int cols) -> linear::Weight {
    void* raw = heap.alloc(linear::weight_bytes(linear::Format::int8, rows, cols));
    auto* base = static_cast<std::byte*>(raw);
    const std::size_t code_b = round_up(std::size_t(rows) * cols, std::size_t(256));
    return linear::Weight{.codes = base,
                          .scale = reinterpret_cast<float*>(base + code_b),
                          .bias = nullptr,
                          .rows = rows,
                          .cols = cols};
  };

  auto load_row_sharded_int8 = [&](const std::string& base_name, int n_parts, int part_rows, int cols,
                                   linear::Weight& w0, linear::Weight& w1) {
    const int half_part = part_rows / 2;
    const int shard_rows = n_parts * half_part;
    const std::size_t code_bytes = std::size_t(shard_rows) * cols;
    const TensorView& tv_w = file.at(root + base_name + ".weight");
    const auto* src_w = static_cast<const std::byte*>(tv_w.data);

    w0 = alloc_int8_weight(model.heap, shard_rows, cols);
    tp2->run_on_rank1_sync([&] { w1 = alloc_int8_weight(tp2->rank1->heap, shard_rows, cols); });

    std::vector<float> src_s(std::size_t(n_parts) * part_rows);
    read_into(file, root + base_name + ".weight_scale", src_s.data(), src_s.size());
    scale0.resize(shard_rows);
    scale1.resize(shard_rows);
    for (int p = 0; p < n_parts; ++p) {
      const std::size_t src_r0 = std::size_t(p) * part_rows;
      const std::size_t src_r1 = src_r0 + half_part;
      const std::size_t dst_r = std::size_t(p) * half_part;
      std::memcpy(scale0.data() + dst_r, src_s.data() + src_r0, std::size_t(half_part) * sizeof(float));
      std::memcpy(scale1.data() + dst_r, src_s.data() + src_r1, std::size_t(half_part) * sizeof(float));
    }
    upload_small_both(w0.scale, scale0.data(), w1.scale, scale1.data(), scale0.size() * sizeof(float));

    if (file.has(root + base_name + ".bias")) {
      std::vector<__nv_bfloat16> src_b(std::size_t(n_parts) * part_rows);
      read_into(file, root + base_name + ".bias", src_b.data(), src_b.size());
      bias0.resize(shard_rows);
      bias1.resize(shard_rows);
      for (int p = 0; p < n_parts; ++p) {
        const std::size_t src_r0 = std::size_t(p) * part_rows;
        const std::size_t src_r1 = src_r0 + half_part;
        const std::size_t dst_r = std::size_t(p) * half_part;
        std::memcpy(bias0.data() + dst_r, src_b.data() + src_r0, std::size_t(half_part) * sizeof(__nv_bfloat16));
        std::memcpy(bias1.data() + dst_r, src_b.data() + src_r1, std::size_t(half_part) * sizeof(__nv_bfloat16));
      }
      const std::size_t b_bytes = bias0.size() * sizeof(__nv_bfloat16);
      void* db0 = model.heap.alloc(b_bytes);
      void* db1 = nullptr;
      tp2->run_on_rank1_sync([&] { db1 = tp2->rank1->heap.alloc(b_bytes); });
      upload_small_both(db0, bias0.data(), db1, bias1.data(), b_bytes);
      w0.bias = static_cast<const __nv_bfloat16*>(db0);
      w1.bias = static_cast<const __nv_bfloat16*>(db1);
    }

    const int s = ping;
    ping ^= 1;
    wait_slot(s);
    split_rows_parallel(src_w, pool.h0[s], pool.h1[s], n_parts, part_rows, cols, slice_threads);
    upload_both_async(w0.codes, w1.codes, s, code_bytes);
  };

  auto load_col_sharded_int8 = [&](const std::string& base_name, int rows, int full_cols,
                                   linear::Weight& w0, linear::Weight& w1) {
    const int half_cols = full_cols / 2;
    const std::size_t code_bytes = std::size_t(rows) * half_cols;
    const TensorView& tv_w = file.at(root + base_name + ".weight");
    const auto* src_w = static_cast<const std::byte*>(tv_w.data);

    w0 = alloc_int8_weight(model.heap, rows, half_cols);
    tp2->run_on_rank1_sync([&] { w1 = alloc_int8_weight(tp2->rank1->heap, rows, half_cols); });

    std::vector<float> src_s(rows);
    read_into(file, root + base_name + ".weight_scale", src_s.data(), src_s.size());
    upload_small_both(w0.scale, src_s.data(), w1.scale, src_s.data(), src_s.size() * sizeof(float));

    if (file.has(root + base_name + ".bias")) {
      bias0.resize(rows);
      read_into(file, root + base_name + ".bias", bias0.data(), bias0.size());
      const std::size_t b_bytes = bias0.size() * sizeof(__nv_bfloat16);
      void* db0 = model.heap.alloc(b_bytes);
      CUDA_CHECK(cudaMemcpyAsync(db0, bias0.data(), b_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      w0.bias = static_cast<const __nv_bfloat16*>(db0);
      w1.bias = nullptr;
    }

    const int s = ping;
    ping ^= 1;
    wait_slot(s);
    split_cols_parallel(src_w, pool.h0[s], pool.h1[s], rows, full_cols, slice_threads);
    upload_both_async(w0.codes, w1.codes, s, code_bytes);
  };

  try {
    for (int i = 0; i < block_count; ++i) {
      const std::string at = "blocks." + std::to_string(i) + ".";
      Block& b0 = model.weights.blocks[i];
      Block& b1 = tp2->rank1->weights.blocks[i];
      model.weights.block_offset[i] = model.heap.used();

      load_replicated_bf16(at + "norm1.weight", hidden, b0.norm1, b1.norm1);
      load_replicated_bf16(at + "norm2.weight", hidden, b0.norm2, b1.norm2);
      load_replicated_bf16(at + "attn.q_norm.weight", head_dim, b0.q_norm, b1.q_norm);
      load_replicated_bf16(at + "attn.k_norm.weight", head_dim, b0.k_norm, b1.k_norm);
      load_replicated_bf16(at + "adaln_proj.linear.weight", std::size_t(kAdalnRows) * curve_dim, b0.adaln, b1.adaln);
      load_replicated_f32_bias(at + "adaln_proj.linear.bias", kAdalnRows, b0.adaln_bias, b1.adaln_bias);

      load_row_sharded_int8(at + "attn.qkv_proj", 3, heads * head_dim, hidden, b0.qkv, b1.qkv);
      load_col_sharded_int8(at + "attn.out_proj", hidden, heads * head_dim, b0.out, b1.out);
      load_row_sharded_int8(at + "mlp.fc1", 2, ffn, hidden, b0.fc1, b1.fc1);
      load_col_sharded_int8(at + "mlp.fc2", hidden, ffn, b0.fc2, b1.fc2);

      b1.base_adaln = b1.adaln;
      b1.base_adaln_bias = b1.adaln_bias;
      model.weights.block_bytes[i] = model.heap.used() - model.weights.block_offset[i];
    }
    wait_slot(0);
    wait_slot(1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tp2->run_on_rank1_sync([&] { CUDA_CHECK(cudaStreamSynchronize(tp2->stream1)); });
  } catch (...) {
    cleanup_h2d_events();
    throw;
  }
  cleanup_h2d_events();

#if defined(TELA_ROCM)
  warmup_rocm_blas_on_device(stream);
  tp2->run_on_rank1_sync([&] { warmup_rocm_blas_on_device(tp2->stream1); });
#endif

  tp2->rank1->tp2_ref = tp2.get();
  model.tp2_ref = tp2.get();
  model.tp2 = std::move(tp2);

  log("tp2", std::format("loaded 50 DiT blocks in TP=2 across GPU {} ({:.2f} GB) and GPU {} ({:.2f} GB) | heads={}/gpu | p2p={} | mode={} | graph={} | pinned_load={}",
                         dev0, double(model.heap.used()) / 1e9, dev1,
                         double(model.tp2->rank1->heap.used()) / 1e9, kTpHeads,
                         p2p_ok ? "on" : "host_staged",
                         tp2_mode_name(model.tp2->req_mode),
                         model.tp2->graph_enabled ? "on" : "off",
                         pool.pinned ? "on" : "off"));
  return true;
}

namespace {

void sync_rank1_branch(Tp2State& tp2, int br_idx, const Buffers& b0, const layout::Layout& layout,
                       const plan::Settings& attention, int steps, cudaStream_t stream0) {
  Model& m1 = *tp2.rank1;
  Buffers& b1 = m1.buffers;
  Rank1BranchCache& br = tp2.branches[br_idx];
  const int rows = layout.rows;

  const bool hit = br.ready && br.src_rope == b0.rope && br.src_ranges == b0.ranges &&
                   br.src_row_mod == b0.row_mod && br.src_rows == rows &&
                   br.src_range_count == b0.range_count && br.src_row_mod_stride == b0.row_mod_stride;

  if (hit) {
    if (tp2.active_rank1_branch != br_idx) {
      if (tp2.active_rank1_branch >= 0) {
        tp2.branches[tp2.active_rank1_branch].plan = std::move(m1.plan);
      }
      m1.plan = std::move(br.plan);
      tp2.active_rank1_branch = br_idx;
      b1.rope = br.rope;
      b1.ranges = br.ranges;
      b1.row_mod = br.row_mod;
      b1.plan_state = br.plan_state;
      b1.range_count = br.range_count;
      b1.row_mod_stride = br.row_mod_stride;
    }
    return;
  }

  // 首次初始化或动态切布局：把 GPU 0 当前分支表同步到 GPU 1 专属分支缓存
  CUDA_CHECK(cudaStreamSynchronize(stream0));
  tp2.run_on_rank1_sync([&] {
    if (tp2.active_rank1_branch == br_idx) {
      br.plan = std::move(m1.plan);
      tp2.active_rank1_branch = -1;
    } else if (tp2.active_rank1_branch >= 0) {
      tp2.branches[tp2.active_rank1_branch].plan = std::move(m1.plan);
      tp2.active_rank1_branch = -1;
    }

    const plan::ModelDims tp_plan_dims{block_count, kTpHeads, head_dim, hidden};
    const std::size_t state_n = std::max(tp2.max_plan_state_bytes,
                                         plan::state_bytes(attention, layout.plan, tp_plan_dims));
    const int range_cap = std::max(b0.range_count, b0.step_ranges_cap);
    const int row_mod_cap = std::max(b0.row_mod_stride, rows);
    std::size_t total = 0;
    auto measure = [&](std::size_t bytes) {
      const std::size_t off = round_up(total, std::size_t(256));
      total = off + bytes;
      return off;
    };
    const std::size_t off_rope = measure(std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16));
    const std::size_t off_ranges = measure(std::size_t(steps) * range_cap * sizeof(norm::Range));
    const std::size_t off_row_mod = measure(std::size_t(steps) * row_mod_cap * sizeof(std::int32_t));
    const std::size_t off_state = measure(state_n);

    if (br.arena.capacity() < total) br.arena.resize(total);
    auto at_off = [&](std::size_t off) -> void* { return br.arena.at(off); };

    br.rope = static_cast<__nv_bfloat16*>(at_off(off_rope));
    br.ranges = static_cast<norm::Range*>(at_off(off_ranges));
    auto* rm_base = static_cast<std::int32_t*>(at_off(off_row_mod));
    br.row_mod = (b0.row_mod && b0.row_mod_stride > 0) ? rm_base : nullptr;
    br.plan_state = at_off(off_state);
    br.range_count = b0.range_count;
    br.row_mod_stride = b0.row_mod_stride;

    CUDA_CHECK(cudaMemcpyPeerAsync(br.rope, tp2.dev1, b0.rope, tp2.dev0,
                                   std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16), tp2.stream1));
    CUDA_CHECK(cudaMemcpyPeerAsync(br.ranges, tp2.dev1, b0.ranges, tp2.dev0,
                                   std::size_t(steps) * b0.range_count * sizeof(norm::Range), tp2.stream1));
    if (b0.row_mod && br.row_mod) {
      CUDA_CHECK(cudaMemcpyPeerAsync(br.row_mod, tp2.dev1, b0.row_mod, tp2.dev0,
                                     std::size_t(steps) * b0.row_mod_stride * sizeof(std::int32_t), tp2.stream1));
    }

    if (!br.plan_open) {
      br.plan = plan::open(attention);
      br.plan_open = true;
    } else {
      plan::release_caches(br.plan);
    }
    plan::begin(attention, layout.plan, tp_plan_dims, br.plan, br.plan_state, tp2.stream1);
    CUDA_CHECK(cudaStreamSynchronize(tp2.stream1));

    m1.plan = std::move(br.plan);
    tp2.active_rank1_branch = br_idx;
    b1.rope = br.rope;
    b1.ranges = br.ranges;
    b1.row_mod = br.row_mod;
    b1.plan_state = br.plan_state;
    b1.range_count = br.range_count;
    b1.row_mod_stride = br.row_mod_stride;

    br.src_rope = b0.rope;
    br.src_ranges = b0.ranges;
    br.src_row_mod = b0.row_mod;
    br.src_rows = rows;
    br.src_range_count = b0.range_count;
    br.src_row_mod_stride = b0.row_mod_stride;
    br.ready = true;
  });
}

}  // namespace

void tp2_prepare(Model& model, const Request& request, const plan::Settings& attention, int eval_count,
                 cudaStream_t stream) {
  if (!model.tp2) return;
  Tp2State& tp2 = *model.tp2;
  tp2.clear_graphs();

  const Buffers& b0 = model.buffers;
  const layout::Layout& layout = request.layout;
  int rows = std::max(layout.rows, request.layout_no_kf.rows);
  if (request.layout_uncond.rows > 0) rows = std::max(rows, request.layout_uncond.rows);
  if (request.layout_uncond_no_kf.rows > 0) rows = std::max(rows, request.layout_uncond_no_kf.rows);
  for (const layout::Layout& extra : request.extra_layouts) rows = std::max(rows, extra.rows);
  const int steps = std::max(1, eval_count);

  CUDA_CHECK(cudaStreamSynchronize(stream));

  // 为双卡分配乒乓 P2P 接收槽与 Q8_1 分块量化本地暂存区
  const std::size_t slot_need = round_up(std::size_t(rows) * hidden * sizeof(__nv_bfloat16) + 4096, std::size_t(256));
  const std::size_t q8_need = round_up(std::size_t(rows) * (std::size_t(hidden) + std::size_t(hidden >> 5) * 2) + 4096, std::size_t(256));
  if (tp2.p2p_enabled && tp2.p2p_slot_cap < slot_need) {
    for (int s = 0; s < 2; ++s) {
      if (tp2.p2p_slot[0][s]) {
        (void)cudaFree(tp2.p2p_slot[0][s]);
        tp2.p2p_slot[0][s] = nullptr;
      }
      CUDA_CHECK(cudaMalloc(&tp2.p2p_slot[0][s], slot_need));
    }
    if (tp2.q8_stage[0]) {
      (void)cudaFree(tp2.q8_stage[0]);
      tp2.q8_stage[0] = nullptr;
    }
    CUDA_CHECK(cudaMalloc(&tp2.q8_stage[0], q8_need));
    tp2.run_on_rank1_sync([&] {
      for (int s = 0; s < 2; ++s) {
        if (tp2.p2p_slot[1][s]) {
          (void)cudaFree(tp2.p2p_slot[1][s]);
          tp2.p2p_slot[1][s] = nullptr;
        }
        CUDA_CHECK(cudaMalloc(&tp2.p2p_slot[1][s], slot_need));
      }
      if (tp2.q8_stage[1]) {
        (void)cudaFree(tp2.q8_stage[1]);
        tp2.q8_stage[1] = nullptr;
      }
      CUDA_CHECK(cudaMalloc(&tp2.q8_stage[1], q8_need));
    });
    tp2.p2p_slot_cap = slot_need;
  }

  tp2.run_on_rank1_sync([&] {
    Model& m1 = *tp2.rank1;
    // 归还当前活动 plan 后重置双分支缓存状态
    if (tp2.active_rank1_branch >= 0 && tp2.active_rank1_branch < 2) {
      tp2.branches[tp2.active_rank1_branch].plan = std::move(m1.plan);
      tp2.active_rank1_branch = -1;
    }
    for (int br = 0; br < 2; ++br) {
      tp2.branches[br].ready = false;
      if (tp2.branches[br].plan_open) {
        plan::close(tp2.branches[br].plan);
        tp2.branches[br].plan_open = false;
      }
    }

    Buffers& b1 = m1.buffers;
    b1 = {};
    b1.timesteps = b0.timesteps;
    b1.range_count = b0.range_count;
    b1.step_ranges_cap = std::max(b0.step_ranges_cap, b0.range_count);
    b1.row_mod_stride = b0.row_mod_stride;
    b1.qkv_chunk = b0.qkv_chunk;
    b1.head_groups = b0.head_groups;
    b1.swiglu_chunk = b0.swiglu_chunk;
    b1.swiglu_quant = b0.swiglu_quant;
    b1.skip_reuse = b0.skip_reuse;
    b1.qkv_cfg_branch = b0.qkv_cfg_branch;
    b1.attn_ws_bytes = b0.attn_ws_bytes;
    b1.attn_scratch_bytes = b0.attn_scratch_bytes;
    b1.out_scratch_bytes = b0.out_scratch_bytes;
    b1.mlp_scratch_bytes = b0.mlp_scratch_bytes;
    b1.use_step_staging = false;

    const plan::ModelDims tp_plan_dims{block_count, kTpHeads, head_dim, hidden};
    auto max_plan_state = [&](const layout::Layout& l) -> std::size_t {
      return l.rows > 0 ? plan::state_bytes(attention, l.plan, tp_plan_dims) : 0;
    };
    auto max_plan_scratch = [&](const layout::Layout& l) -> std::size_t {
      return l.rows > 0 ? plan::scratch_bytes(attention, l.plan, kTpHeads) : 0;
    };
    std::size_t plan_state_n = std::max({max_plan_state(layout), max_plan_state(request.layout_no_kf),
                                         max_plan_state(request.layout_uncond), max_plan_state(request.layout_uncond_no_kf)});
    std::size_t plan_scratch_n = std::max({max_plan_scratch(layout), max_plan_scratch(request.layout_no_kf),
                                           max_plan_scratch(request.layout_uncond), max_plan_scratch(request.layout_uncond_no_kf)});
    for (const layout::Layout& extra : request.extra_layouts) {
      plan_state_n = std::max(plan_state_n, max_plan_state(extra));
      plan_scratch_n = std::max(plan_scratch_n, max_plan_scratch(extra));
    }
    tp2.max_plan_state_bytes = plan_state_n;

    std::size_t total = 0;
    auto measure = [&](std::size_t bytes) {
      const std::size_t off = round_up(total, std::size_t(256));
      total = off + bytes;
      return off;
    };
    const std::size_t off_h = measure(std::size_t(rows) * hidden * sizeof(__nv_bfloat16));
    const std::size_t off_y = measure(std::size_t(rows) * hidden * sizeof(__nv_bfloat16));
    const std::size_t off_attn = measure(std::size_t(rows) * kTpInner * sizeof(__nv_bfloat16));
    const std::size_t off_adaln = measure(std::size_t(b1.timesteps) * modalities * 6 * hidden * sizeof(float));
    const std::size_t off_curve = measure(std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float));
    const std::size_t off_step_curve = measure(std::size_t(b1.timesteps) * curve_dim * sizeof(float));
    const std::size_t off_step_ranges = measure(std::size_t(b1.step_ranges_cap) * sizeof(norm::Range));
    const std::size_t off_step_row_mod = measure(std::size_t(rows) * sizeof(std::int32_t));
    const std::size_t off_plan_scratch = measure(plan_scratch_n);
    const std::size_t off_attn_sc = measure(std::max<std::size_t>(b1.attn_scratch_bytes, 256));
    const std::size_t off_out_sc = measure(std::max<std::size_t>(b1.out_scratch_bytes, 256));
    const std::size_t off_mlp_sc = measure(std::max<std::size_t>(b1.mlp_scratch_bytes, 256));
    const std::size_t off_qkv_stats =
        b1.qkv_chunk > 0
            ? measure(std::size_t(block_count * k_qkv_branches) * attn::chunked::stats_floats_per_slot(kTpHeads) * sizeof(float))
            : 0;
    const std::size_t off_qkv_vpeak =
        b1.qkv_chunk > 0 ? measure(std::size_t(kTpHeads) * attn::head_dim * sizeof(float)) : 0;

    m1.arena.resize(total);
    auto at_off = [&](std::size_t off) -> void* { return m1.arena.at(off); };

    b1.h = static_cast<__nv_bfloat16*>(at_off(off_h));
    b1.y = static_cast<__nv_bfloat16*>(at_off(off_y));
    b1.attn = static_cast<__nv_bfloat16*>(at_off(off_attn));
    b1.adaln = static_cast<float*>(at_off(off_adaln));
    b1.curve = static_cast<float*>(at_off(off_curve));
    b1.step_curve = static_cast<float*>(at_off(off_step_curve));
    b1.step_ranges = static_cast<norm::Range*>(at_off(off_step_ranges));
    b1.step_row_mod = static_cast<std::int32_t*>(at_off(off_step_row_mod));
    b1.plan_scratch = at_off(off_plan_scratch);
    b1.attn_scratch = at_off(off_attn_sc);
    b1.out_scratch = at_off(off_out_sc);
    b1.mlp_scratch = at_off(off_mlp_sc);
    b1.qkv_stats = b1.qkv_chunk > 0 ? static_cast<float*>(at_off(off_qkv_stats)) : nullptr;
    b1.qkv_v_peak_next = b1.qkv_chunk > 0 ? static_cast<float*>(at_off(off_qkv_vpeak)) : nullptr;
    b1.qkv_stats_valid.fill(false);

    CUDA_CHECK(cudaMemcpyPeerAsync(b1.curve, tp2.dev1, b0.curve, tp2.dev0,
                                   std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float), tp2.stream1));
    CUDA_CHECK(cudaStreamSynchronize(tp2.stream1));
  });

  // 初始化分支 0 (cond) 表与注意力计划
  sync_rank1_branch(tp2, 0, b0, layout, attention, steps, stream);

  tp2.prepared_eval_count = steps;
  tp2.prepared_max_rows = rows;
  tp2.synced_curve = b0.curve;
  tp2.y_ptr[0] = b0.y;
  tp2.y_ptr[1] = tp2.rank1->buffers.y;

  if (!tp2.p2p_enabled) {
    const std::size_t need = std::size_t(rows) * hidden * sizeof(__nv_bfloat16);
    if (tp2.peer_y_cap < need) {
      if (tp2.peer_y_buf[0]) {
        (void)cudaFree(tp2.peer_y_buf[0]);
        tp2.peer_y_buf[0] = nullptr;
      }
      CUDA_CHECK(cudaMalloc(&tp2.peer_y_buf[0], need));
      tp2.run_on_rank1_sync([&] {
        if (tp2.peer_y_buf[1]) {
          (void)cudaFree(tp2.peer_y_buf[1]);
          tp2.peer_y_buf[1] = nullptr;
        }
        CUDA_CHECK(cudaMalloc(&tp2.peer_y_buf[1], need));
      });
      tp2.peer_y_cap = need;
    }
  }
}

void tp2_allreduce_add_gated(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local,
                             const float* gate_table, int gate_stride, const norm::Range* ranges,
                             int range_count, const std::int32_t* row_mod, __nv_bfloat16* h_local,
                             int rows, int cols, cudaStream_t stream) {
  const int peer = rank ^ 1;
  const Tp2Mode mode = tp2.active_step_mode;

  // 路径 A：无直接 P2P 或显式要求旧版 pull_bf16 基准对比
  if (!tp2.p2p_enabled || mode == Tp2Mode::pull_bf16) {
    CUDA_CHECK(cudaEventRecord(tp2.ev_ready[rank][phase], stream));
    tp2.barrier_two(tp2.phase_arrive[phase], tp2.phase_gen[phase]);
    CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_ready[peer][phase], 0));
    const __nv_bfloat16* peer_ptr = tp2.y_ptr[peer];
    if (!tp2.p2p_enabled) {
      const int my_dev = (rank == 0) ? tp2.dev0 : tp2.dev1;
      const int peer_dev = (peer == 0) ? tp2.dev0 : tp2.dev1;
      CUDA_CHECK(cudaMemcpyPeerAsync(tp2.peer_y_buf[rank], my_dev, tp2.y_ptr[peer], peer_dev,
                                     std::size_t(rows) * cols * sizeof(__nv_bfloat16), stream));
      peer_ptr = tp2.peer_y_buf[rank];
    }
    const dim3 grid(((cols >> 2) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
    tp2_allreduce_add_gated_vec4_kernel<<<grid, 256, 0, stream>>>(
        y_local, peer_ptr, gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(tp2.ev_done[rank][phase], stream));
    tp2.barrier_two(tp2.done_arrive[phase], tp2.done_gen[phase]);
    CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_done[peer][phase], 0));
    return;
  }

  const std::size_t total_elems = std::size_t(rows) * cols;

  // 路径 B1：分块 Q8_1 SDMA 计算/通信重叠（sdma_q8_overlap 全两阶段，或 hybrid_q8 的 phase 1 MLP 阶段）
  const bool run_sdma_q8 = !tp2.capturing_graph && (cols & 31) == 0 &&
                           (mode == Tp2Mode::sdma_q8_overlap || (mode == Tp2Mode::hybrid_q8 && phase == 1));
  if (run_sdma_q8) {
    const std::size_t row_stride_q8 = std::size_t(cols) + std::size_t(cols >> 5) * sizeof(std::uint16_t);
    if (tp2.sdma_chunks[rank] == 0) {
      const int my_dev = (rank == 0) ? tp2.dev0 : tp2.dev1;
      const int peer_dev = (peer == 0) ? tp2.dev0 : tp2.dev1;
      const int slot = static_cast<int>((tp2.host_step[rank] + 1u) & 1u);
      const dim3 qgrid(((cols >> 4) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
      tp2_quant_chunk_bf16_to_q8_row_kernel<<<qgrid, 256, 0, stream>>>(
          y_local, static_cast<std::uint8_t*>(tp2.q8_stage[rank]), rows, cols, row_stride_q8);
      CUDA_CHECK(cudaEventRecord(tp2.ev_chunk[rank][0], stream));
      CUDA_CHECK(cudaStreamWaitEvent(tp2.copy_stream[rank], tp2.ev_chunk[rank][0], 0));
      CUDA_CHECK(cudaMemcpyPeerAsync(tp2.p2p_slot[peer][slot], peer_dev, tp2.q8_stage[rank], my_dev,
                                     std::size_t(rows) * row_stride_q8, tp2.copy_stream[rank]));
    }
    CUDA_CHECK(cudaEventRecord(tp2.ev_copy_done[rank], tp2.copy_stream[rank]));
    CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_copy_done[rank], 0));
    tp2_p2p_sync_kernel<<<1, 1, 0, stream>>>(tp2.p2p_flag[rank], tp2.p2p_flag[peer], tp2.p2p_step[rank]);
    const dim3 grid(((cols >> 3) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
    tp2_add_gated_local_q8_row_128_kernel<<<grid, 256, 0, stream>>>(
        y_local, tp2.p2p_slot[rank][0], tp2.p2p_slot[rank][1], tp2.p2p_step[rank], row_stride_q8,
        gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    ++tp2.host_step[rank];
    return;
  }

  // 路径 B2：分块无损 BF16 SDMA 计算/通信重叠
  if (mode == Tp2Mode::sdma_overlap && !tp2.capturing_graph) {
    if (tp2.sdma_chunks[rank] == 0) {
      const int my_dev = (rank == 0) ? tp2.dev0 : tp2.dev1;
      const int peer_dev = (peer == 0) ? tp2.dev0 : tp2.dev1;
      const int slot = static_cast<int>((tp2.host_step[rank] + 1u) & 1u);
      CUDA_CHECK(cudaEventRecord(tp2.ev_chunk[rank][0], stream));
      CUDA_CHECK(cudaStreamWaitEvent(tp2.copy_stream[rank], tp2.ev_chunk[rank][0], 0));
      CUDA_CHECK(cudaMemcpyPeerAsync(tp2.p2p_slot[peer][slot], peer_dev, y_local, my_dev,
                                     total_elems * sizeof(__nv_bfloat16), tp2.copy_stream[rank]));
    }
    CUDA_CHECK(cudaEventRecord(tp2.ev_copy_done[rank], tp2.copy_stream[rank]));
    CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_copy_done[rank], 0));
    tp2_p2p_sync_kernel<<<1, 1, 0, stream>>>(tp2.p2p_flag[rank], tp2.p2p_flag[peer], tp2.p2p_step[rank]);
    const dim3 grid(((cols >> 3) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
    tp2_add_gated_local_bf16_128_kernel<<<grid, 256, 0, stream>>>(
        y_local, tp2.p2p_slot[rank][0], tp2.p2p_slot[rank][1], tp2.p2p_step[rank],
        gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    ++tp2.host_step[rank];
    return;
  }

  // 路径 C：flash-engine 128-bit Q8_1 半带宽 Posted Push + 纯 GPU 硬件同步 + 本地融合归约（100% 图安全；含 hybrid_q8 phase 0）
  if ((mode == Tp2Mode::push_q8 || (mode == Tp2Mode::hybrid_q8 && phase == 0)) && (cols & 31) == 0) {
    const std::size_t sc_off = round_up(total_elems, std::size_t(256));
    const std::size_t nvec16 = total_elems >> 4;
    const unsigned blocks_q8 = static_cast<unsigned>((nvec16 + 255) / 256);
    tp2_push_bf16_to_peer_q8_128_kernel<<<blocks_q8, 256, 0, stream>>>(
        y_local, tp2.p2p_slot[peer][0], tp2.p2p_slot[peer][1], tp2.p2p_step[rank], total_elems, sc_off);
    tp2_p2p_sync_kernel<<<1, 1, 0, stream>>>(tp2.p2p_flag[rank], tp2.p2p_flag[peer], tp2.p2p_step[rank]);
    const dim3 grid(((cols >> 3) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
    tp2_add_gated_local_q8_128_kernel<<<grid, 256, 0, stream>>>(
        y_local, tp2.p2p_slot[rank][0], tp2.p2p_slot[rank][1], tp2.p2p_step[rank], sc_off,
        gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    if (!tp2.capturing_graph) ++tp2.host_step[rank];
    return;
  }

  // 路径 D：flash-engine 128-bit 无损 BF16 Posted Push + 纯 GPU 硬件同步 + 本地融合归约（100% 图安全）
  const std::size_t nvec8 = total_elems >> 3;
  const unsigned blocks8 = static_cast<unsigned>((nvec8 + 255) / 256);
  tp2_push_bf16_128_kernel<<<blocks8, 256, 0, stream>>>(
      y_local, tp2.p2p_slot[peer][0], tp2.p2p_slot[peer][1], tp2.p2p_step[rank], nvec8);
  tp2_p2p_sync_kernel<<<1, 1, 0, stream>>>(tp2.p2p_flag[rank], tp2.p2p_flag[peer], tp2.p2p_step[rank]);
  const dim3 grid(((cols >> 3) + 255) / 256, static_cast<unsigned>(std::min(rows, 65535)));
  tp2_add_gated_local_bf16_128_kernel<<<grid, 256, 0, stream>>>(
      y_local, tp2.p2p_slot[rank][0], tp2.p2p_slot[rank][1], tp2.p2p_step[rank],
      gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
  CUDA_CHECK(cudaGetLastError());
  if (!tp2.capturing_graph) ++tp2.host_step[rank];
}

void tp2_run_blocks(Model& model, const Request& request, int eval_idx, int eval_count, float sigma,
                    const Modulation& mod, const plan::Settings& attention, bool allow_block_progress,
                    cudaStream_t stream, std::uint64_t skip_block_mask) {
  if (controlnet::is_on(request, sigma)) {
    throw std::runtime_error("tp2: ControlNet is not supported under TELA_TP=2 yet (unset TELA_TP for ControlNet)");
  }
  Tp2State& tp2 = *model.tp2;
  Model& m1 = *tp2.rank1;
  Buffers& b0 = model.buffers;
  Buffers& b1 = m1.buffers;
  const layout::Layout& layout = request.active_layout(sigma);
  const int rows = layout.rows;
  const int steps = std::max(1, std::min(tp2.prepared_eval_count, eval_count));

  // 若 curve 地址变化则同步一次
  if (b0.curve != tp2.synced_curve) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tp2.run_on_rank1_sync([&] {
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.curve, tp2.dev1, b0.curve, tp2.dev0,
                                     std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float), tp2.stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2.stream1));
    });
    tp2.synced_curve = b0.curve;
  }

  // O(1) 切换副卡双分支缓存（0=cond/SLG, 1=uncond），彻底保留 CFG 双路 Spark reblock_cache
  const int br_idx = (b0.qkv_cfg_branch == 1) ? 1 : 0;
  sync_rank1_branch(tp2, br_idx, b0, layout, attention, steps, stream);
  b1.qkv_cfg_branch = b0.qkv_cfg_branch;
  tp2.y_ptr[0] = b0.y;
  tp2.y_ptr[1] = b1.y;

  // 判断本步是否符合双卡独立 HIP Graph 捕获/回放门禁
  const plan::Position at0{.step = eval_idx, .steps = eval_count, .block = 0, .blocks = block_count, .layout = &layout.plan};
  const bool is_dense = plan::is_dense_step(attention, at0);
  const bool reuse_active =
      (((plan::reuse_max_blocks(attention, block_count) > 0 && eval_idx >= attention.reuse_anchor) ||
        plan::ref_cache_active(attention, layout.plan)) &&
       plan::reusable_begin(layout.plan) < layout.rows);
  const bool chunked_qkv = b0.qkv_chunk > 0 && linear::is_quantized(model.profile.precision.weights);
  const bool has_lagged = chunked_qkv && all_qkv_stats_valid_tp2(b0) && all_qkv_stats_valid_tp2(b1);
  const int cfg_slot = std::clamp(b0.qkv_cfg_branch, 0, 2);

  // 为本步决定实际传输模式
  auto pick_step_mode = [&](bool for_graph) -> Tp2Mode {
    if (!tp2.p2p_enabled) return Tp2Mode::pull_bf16;
    if (tp2.req_mode != Tp2Mode::auto_mode) {
      if (for_graph && (tp2.req_mode == Tp2Mode::sdma_overlap || tp2.req_mode == Tp2Mode::pull_bf16)) {
        return tp2.req_mode;  // 显式指定非图模式时不强切
      }
      return tp2.req_mode;
    }
    // auto 默认策略（基于双 R9700 全量实测）：
    // 小序列（<=6144 行，如 33f / CFG=2.5）走双卡独立 HIP Graph + push_q8；
    // 中大序列（>6144 行，如 768p×124f / 736p×124f / 2K×49f）走 sdma_q8_overlap（双阶段 Q8_1 分块 SDMA 与 GEMM 并发重叠）
    if (for_graph) return (rows <= 6144) ? Tp2Mode::push_q8 : Tp2Mode::sdma_q8_overlap;
    return (rows > 6144) ? Tp2Mode::sdma_q8_overlap : Tp2Mode::push_q8;
  };

  const Tp2Mode cand_graph_mode = pick_step_mode(true);
  const bool mode_graph_safe = (cand_graph_mode == Tp2Mode::push_bf16 || cand_graph_mode == Tp2Mode::push_q8);
  const bool graph_eligible =
      tp2.p2p_enabled && tp2.graph_enabled && !tp2.graph_failed && !tp2.profile_enabled &&
      attention.cuda_graph != plan::CudaGraph::off &&
      skip_block_mask == 0 && is_dense && !reuse_active && request.layout_no_kf.rows == 0 &&
      !(request.context_hf_damp > 0.f && request.prefix_video_t > 0) &&
      b0.step_curve != nullptr && b0.step_ranges != nullptr &&
      b1.step_curve != nullptr && b1.step_ranges != nullptr &&
      (!chunked_qkv || has_lagged) && tp2.graph_warmed[cfg_slot] && mode_graph_safe;

  if (graph_eligible) {
    tp2.active_step_mode = cand_graph_mode;
    const Tp2GraphKey gkey{
        .rows = rows,
        .cfg_branch = b0.qkv_cfg_branch,
        .mode = static_cast<int>(cand_graph_mode),
        .has_lagged = has_lagged,
        .h0 = reinterpret_cast<std::uintptr_t>(b0.h),
        .h1 = reinterpret_cast<std::uintptr_t>(b1.h),
        .rope0 = reinterpret_cast<std::uintptr_t>(b0.rope),
        .plan_state0 = reinterpret_cast<std::uintptr_t>(b0.plan_state),
        .stream0 = reinterpret_cast<std::uintptr_t>(stream),
    };
    Tp2GraphEntry* hit = nullptr;
    for (auto& e : tp2.graphs) {
      if (e.key == gkey) {
        hit = &e;
        break;
      }
    }

    // 图外每步仅一次：广播 b.h + 搬运本步固定址 step_curve/step_ranges/step_row_mod
    stage_step_tables_tp2(b0, eval_idx, stream);
    CUDA_CHECK(cudaEventRecord(tp2.ev_h_bcast, stream));
    tp2.launch_on_rank1([&] {
      CUDA_CHECK(cudaStreamWaitEvent(tp2.stream1, tp2.ev_h_bcast, 0));
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.h, tp2.dev1, b0.h, tp2.dev0,
                                     std::size_t(rows) * hidden * sizeof(__nv_bfloat16), tp2.stream1));
      stage_step_tables_tp2(b1, eval_idx, tp2.stream1);
    });
    tp2.wait_rank1();

    bool captured_now = false;
    if (!hit) {
      // 串行分别在 GPU 0 与 GPU 1 捕获独立 HIP Graph（捕获期间核不执行，零死锁风险）
      cudaGraph_t g0 = nullptr, g1 = nullptr;
      cudaGraphExec_t e0 = nullptr, e1 = nullptr;
      std::size_t n0 = 0, n1 = 0;
      const perf::FusionList saved_fusions = perf::state().snapshot().fusions;
      perf::FusionList captured_fusions;
      bool cap_ok = true;

      tp2.capturing_graph = true;
      perf::state().set_fusions({});
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        b0.use_step_staging = true;
        try {
          for (int block = 0; block < block_count; ++block) {
            const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
            run_block(model, model.weights.blocks[block], at, mod, attention, b0.h, stream, &layout);
          }
        } catch (...) {
          cap_ok = false;
        }
        b0.use_step_staging = false;
        if (cudaStreamEndCapture(stream, &g0) != cudaSuccess || !g0) cap_ok = false;
      } else {
        cap_ok = false;
      }
      captured_fusions = perf::state().snapshot().fusions;
      perf::state().set_fusions(saved_fusions);

      if (cap_ok) {
        (void)cudaGraphGetNodes(g0, nullptr, &n0);
        if (cudaGraphInstantiate(&e0, g0, 0) != cudaSuccess || !e0) cap_ok = false;
      }
      if (g0) {
        (void)cudaGraphDestroy(g0);
        g0 = nullptr;
      }

      if (cap_ok) {
        tp2.run_on_rank1_sync([&] {
          if (cudaStreamBeginCapture(tp2.stream1, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            b1.use_step_staging = true;
            try {
              for (int block = 0; block < block_count; ++block) {
                const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
                run_block(m1, m1.weights.blocks[block], at, mod, attention, b1.h, tp2.stream1, &layout);
              }
            } catch (...) {
              cap_ok = false;
            }
            b1.use_step_staging = false;
            if (cudaStreamEndCapture(tp2.stream1, &g1) != cudaSuccess || !g1) cap_ok = false;
          } else {
            cap_ok = false;
          }
          if (cap_ok) {
            (void)cudaGraphGetNodes(g1, nullptr, &n1);
            if (cudaGraphInstantiate(&e1, g1, 0) != cudaSuccess || !e1) cap_ok = false;
          }
          if (g1) {
            (void)cudaGraphDestroy(g1);
            g1 = nullptr;
          }
          (void)cudaGetLastError();
        });
      }
      tp2.capturing_graph = false;
      (void)cudaGetLastError();

      if (cap_ok) {
        if (tp2.graphs.size() >= kMaxTp2Graphs) {
          auto& old = tp2.graphs.front();
          if (old.exec0) (void)cudaGraphExecDestroy(old.exec0);
          tp2.run_on_rank1_sync([&] {
            if (old.exec1) (void)cudaGraphExecDestroy(old.exec1);
          });
          tp2.graphs.erase(tp2.graphs.begin());
        }
        tp2.graphs.push_back(Tp2GraphEntry{gkey, e0, e1, static_cast<int>(n0), static_cast<int>(n1), std::move(captured_fusions)});
        hit = &tp2.graphs.back();
        captured_now = true;
        log("tp2_graph", std::format("captured dual-GPU HIP Graphs nodes=({},{}) rows={} branch={} mode={}",
                                     n0, n1, rows, b0.qkv_cfg_branch, tp2_mode_name(cand_graph_mode)));
      } else {
        if (e0) (void)cudaGraphExecDestroy(e0);
        if (e1) tp2.run_on_rank1_sync([&] { (void)cudaGraphExecDestroy(e1); });
        tp2.graph_failed = true;
        perf::state().record_graph_off(perf::k_off_capture_failed);
      }
    }

    if (hit) {
      // 双卡并发回放各自独立的 HIP Graph（块内 100 次 P2P 握手完全由 GPU 硬件自治）
      tp2.launch_on_rank1([&] { CUDA_CHECK(cudaGraphLaunch(hit->exec1, tp2.stream1)); });
      CUDA_CHECK(cudaGraphLaunch(hit->exec0, stream));
      tp2.wait_rank1();
      tp2.host_step[0] += std::uint64_t(block_count) * 2u;
      tp2.host_step[1] += std::uint64_t(block_count) * 2u;
      perf::state().merge_fusions(hit->fusions);
      if (captured_now) perf::state().record_graph_capture(hit->nodes0);
      else perf::state().record_graph_replay(hit->nodes0);
      return;
    }
  } else {
    if (!is_dense) perf::state().record_graph_off(k_off_spark_reblock);
    else if (!tp2.graph_enabled || attention.cuda_graph == plan::CudaGraph::off) perf::state().record_graph_off(perf::k_off_user);
    else if (!mode_graph_safe) perf::state().record_graph_off(k_off_tp2);
  }

  // 急切双卡并发执行路径
  tp2.active_step_mode = pick_step_mode(false);
  tp2.profiling_this_step = (tp2.profile_enabled && (eval_idx == 1 || eval_idx == 2) && b0.qkv_cfg_branch == 0);
  if (tp2.profiling_this_step) {
    CUDA_CHECK(cudaEventRecord(tp2.prof.ev_step_begin, stream));
  }

  const auto video_seg_it = std::find_if(layout.segments.begin(), layout.segments.end(),
                                         [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  const int video_row_off = (video_seg_it != layout.segments.end() && video_seg_it->end > video_seg_it->begin)
                                ? layout.engine_row[video_seg_it->begin]
                                : -1;
  const bool apply_ctx_damp = request.context_hf_damp > 0.f && request.prefix_video_t > 0 && video_row_off >= 0;

  CUDA_CHECK(cudaEventRecord(tp2.ev_h_bcast, stream));
  tp2.launch_on_rank1([&] {
    CUDA_CHECK(cudaStreamWaitEvent(tp2.stream1, tp2.ev_h_bcast, 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(b1.h, tp2.dev1, b0.h, tp2.dev0,
                                   std::size_t(rows) * hidden * sizeof(__nv_bfloat16), tp2.stream1));
    for (int block = 0; block < block_count; ++block) {
      if (block < 64 && ((skip_block_mask >> block) & 1ULL) != 0) continue;
      const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
      run_block(m1, m1.weights.blocks[block], at, mod, attention, b1.h, tp2.stream1, &layout);
      if (apply_ctx_damp && block >= 18 && block <= 25) {
        damp_context_tokens_hf_gpu(b1.h + std::size_t(video_row_off) * hidden, b1.y, request.video_t,
                                   request.video_h / 2, request.video_w / 2, hidden, request.prefix_video_t,
                                   request.context_hf_damp, false, tp2.stream1);
      }
    }
  });

  for (int block = 0; block < block_count; ++block) {
    if (block < 64 && ((skip_block_mask >> block) & 1ULL) != 0) continue;
    const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
    run_block(model, model.weights.blocks[block], at, mod, attention, b0.h, stream, &layout);
    if (apply_ctx_damp && block >= 18 && block <= 25) {
      damp_context_tokens_hf_gpu(b0.h + std::size_t(video_row_off) * hidden, b0.y, request.video_t,
                                 request.video_h / 2, request.video_w / 2, hidden, request.prefix_video_t,
                                 request.context_hf_damp, false, stream);
    }
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, eval_idx, eval_count, block + 1, block_count, stream);
    }
  }

  tp2.wait_rank1();
  tp2.graph_warmed[cfg_slot] = true;

  if (tp2.profiling_this_step) {
    CUDA_CHECK(cudaEventRecord(tp2.prof.ev_step_end, stream));
    CUDA_CHECK(cudaEventSynchronize(tp2.prof.ev_step_end));
    double t_qkv = 0, t_out = 0, t_ar0 = 0, t_mlp = 0, t_ar1 = 0;
    for (int b = 0; b < block_count; ++b) {
      if (b < 64 && ((skip_block_mask >> b) & 1ULL) != 0) continue;
      float d = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&d, tp2.prof.ev[b][0], tp2.prof.ev[b][1])); t_qkv += d;
      CUDA_CHECK(cudaEventElapsedTime(&d, tp2.prof.ev[b][1], tp2.prof.ev[b][2])); t_out += d;
      CUDA_CHECK(cudaEventElapsedTime(&d, tp2.prof.ev[b][2], tp2.prof.ev[b][3])); t_ar0 += d;
      CUDA_CHECK(cudaEventElapsedTime(&d, tp2.prof.ev[b][3], tp2.prof.ev[b][4])); t_mlp += d;
      CUDA_CHECK(cudaEventElapsedTime(&d, tp2.prof.ev[b][4], tp2.prof.ev[b][5])); t_ar1 += d;
    }
    float t_tot = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&t_tot, tp2.prof.ev_step_begin, tp2.prof.ev_step_end));
    log("tp2_prof", std::format("step={} rows={} mode={} dense={} | qkv_attn={:.1f}ms out={:.1f}ms ar0={:.1f}ms mlp={:.1f}ms ar1={:.1f}ms | ar_sum={:.1f}ms total={:.1f}ms",
                                eval_idx, rows, tp2_mode_name(tp2.active_step_mode), is_dense ? 1 : 0,
                                t_qkv, t_out, t_ar0, t_mlp, t_ar1, t_ar0 + t_ar1, double(t_tot)));
    tp2.profiling_this_step = false;
  }
}

}  // namespace tela::model
