#include "kernels/attn/spark/reblock.h"
#include "kernels/attn/spark/reblock_project.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::attn {
namespace {

using Key = unsigned long long;

constexpr int k_leaf = tile, k_landmarks = 32, k_fanout = 16, k_directions = k_fanout - 1;
constexpr int k_big_level_threads = 1024, k_small_level_threads = 256, k_tiny_level_threads = 128;
constexpr int k_root_threads = 1024, k_record_warps = 8, k_tile_warps = 8, k_tile_stride = head_dim + 8;
constexpr int k_approx_min_rows = 1024;
constexpr Key k_group_shift = 56;
constexpr unsigned char k_finished = 0x80, k_set_aside = 0xff;
constexpr std::size_t k_level_smem_headroom_bytes = 256, k_route_static_smem_bytes = 9 * 1024, k_carve_smem_floor_bytes = 48 * 1024;
__host__ __device__ inline int children_of(int leaves) {
  int count = 1;
  while (count * 2 <= (leaves < k_fanout ? leaves : k_fanout)) count *= 2;
  return count;
}
__host__ __device__ inline void child_of(int leaves, int index, int& begin, int& size) {
  begin = 0, size = leaves;
  for (int bit = children_of(leaves) >> 1; bit; bit >>= 1) {
    const int left = (size + 1) / 2;
    if (index & bit) begin += left, size -= left;
    else size = left;
  }
}
__device__ __forceinline__ bool decode_node(int leaves, int level, int node_idx, int& begin, int& size) {
  size = leaves, begin = 0;
  for (int k = 0; k < level; ++k) {
    const int digit = (node_idx >> (4 * (level - 1 - k))) & 15;
    if (digit >= children_of(size)) return false;
    int offset, child_size;
    child_of(size, digit, offset, child_size);
    begin += offset, size = child_size;
  }
  return true;
}
struct Level { int max_leaves = 0, max_children = 0; };
void walk(int leaves, int level, std::vector<Level>& levels) {
  if (leaves < 2) return;
  if (level == int(levels.size())) levels.emplace_back();
  levels[level].max_leaves = std::max(levels[level].max_leaves, leaves);
  levels[level].max_children = std::max(levels[level].max_children, children_of(leaves));
  for (int c = 0; c < children_of(leaves); ++c) {
    int begin, size;
    child_of(leaves, c, begin, size);
    walk(size, level + 1, levels);
  }
}

__device__ __forceinline__ float div_full(float a, float b) {
#if defined(TELA_ROCM)
  return a / b;
#else
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ void unpack8(uint4 u, float (&x)[8]) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) x[2 * i] = __uint_as_float(w[i] << 16), x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}

struct Quant { int id_bits, levels; };

__device__ __forceinline__ Key make_key(float score, int id, Quant q, bool is_approx) {
  if (is_approx) {
    const int steps = min(max(int((score + 2.f) * (float(q.levels) * 0.25f)), 0), q.levels);
    return (Key(unsigned(steps)) << q.id_bits) | unsigned(id);
  }
  const unsigned bits = __float_as_uint(score);
  return (Key((bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u) << q.id_bits) | unsigned(id);
}
__device__ __forceinline__ float key_score(Key key, Quant q, bool is_approx) {
  const unsigned high = unsigned((key & ((Key(1) << k_group_shift) - 1)) >> q.id_bits);
  if (is_approx) return float(high) * (4.f / float(q.levels)) - 2.f;
  return __uint_as_float((high & 0x80000000u) ? high ^ 0x80000000u : ~high);
}
__device__ __forceinline__ void note_margin(float* margin, std::size_t index, Key key, Key cut, Quant q, bool is_approx) {
  if (margin) margin[index] = fminf(margin[index], fabsf(key_score(key, q, is_approx) - key_score(cut, q, is_approx)));
}
__device__ __forceinline__ Key shfl_xor_key(Key v, int mask) {
  const unsigned lo = __shfl_xor_sync(0xffffffffu, unsigned(v), mask);
  const unsigned hi = __shfl_xor_sync(0xffffffffu, unsigned(v >> 32), mask);
  return (Key(hi) << 32) | lo;
}
__device__ __forceinline__ void fill_child_cum(int leaves, int children, int* cum) {
  if (threadIdx.x != 0) return;
  cum[0] = 0;
  for (int c = 0; c < children; ++c) {
    int offset, child_size;
    child_of(leaves, c, offset, child_size);
    cum[c + 1] = cum[c] + child_size * k_leaf;
  }
}

__device__ void deal_to_children(int n, int children, const int* cum, const unsigned char* tag, const int* ids,
                                 int* tally, int* child_base, std::int32_t* dst) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  if (threadIdx.x < children) child_base[threadIdx.x] = 0;
  __syncthreads();
  for (int first = 0; first < n; first += int(blockDim.x)) {
    const int i = first + threadIdx.x;
    const int t = i < n ? tag[i] : k_set_aside;
    const int label = t == k_set_aside ? -1 : (t & ~k_finished);
    int rank = 0;
    for (int c = 0; c < children; ++c) {
      const unsigned mask = __ballot_sync(0xffffffffu, label == c);
      if (label == c) rank = __popc(mask & ((1u << lane) - 1));
      if (lane == 0) tally[warp * k_fanout + c] = __popc(mask);
    }
    __syncthreads();
    if (threadIdx.x < children) {
      int run = child_base[threadIdx.x];
      for (int w = 0; w < warps; ++w) {
        const int cnt = tally[w * k_fanout + threadIdx.x];
        tally[w * k_fanout + threadIdx.x] = run;
        run += cnt;
      }
      child_base[threadIdx.x] = run;
    }
    __syncthreads();
    if (label >= 0) dst[cum[label] + tally[warp * k_fanout + label] + rank] = ids ? ids[i] : i;
    __syncthreads();
  }
}

__device__ void sort_keys(Key* keys, int size) {
  const int lane = threadIdx.x & 31;
  auto warp_merge = [&](Key& v, int i, int k, int j_start) {
    const bool dir = (i & k) == 0;
#pragma unroll
    for (int j = j_start; j; j >>= 1) {
      const Key o = shfl_xor_key(v, j);
      const bool want_max = ((lane & j) != 0) ? dir : !dir;
      v = want_max ? (v > o ? v : o) : (v < o ? v : o);
    }
  };
  __syncthreads();
  for (int base = (threadIdx.x & ~31); base < size; base += int(blockDim.x)) {
    const int i = base + lane;
    Key v = keys[i];
#pragma unroll
    for (int k = 2; k <= 32 && k <= size; k <<= 1) warp_merge(v, i, k, k >> 1);
    keys[i] = v;
  }
  __syncthreads();
  for (int k = 64; k <= size; k <<= 1) {
    for (int j = k >> 1; j >= 32; j >>= 1) {
      for (int i = threadIdx.x; i < size; i += int(blockDim.x)) {
        const int other = i ^ j;
        if (other > i) {
          const Key a = keys[i], b = keys[other];
          if ((a > b) == ((i & k) == 0)) keys[i] = b, keys[other] = a;
        }
      }
      __syncthreads();
    }
    for (int base = (threadIdx.x & ~31); base < size; base += int(blockDim.x)) {
      const int i = base + lane;
      Key v = keys[i];
      warp_merge(v, i, k, 16);
      keys[i] = v;
    }
    __syncthreads();
  }
}

template <class Row, class Store>
__device__ void score_tile(const Row& row, __half* tile_buf, const __half* wanted, const Store& store) {
  const int lane = threadIdx.x & 31, chunk = lane & 15;
  uint4 loaded[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const __nv_bfloat16* source = row(2 * it + (lane >> 4));
    loaded[it] = source ? *reinterpret_cast<const uint4*>(source + 8 * chunk) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int i = 2 * it + (lane >> 4);
    float x[8];
    unpack8(loaded[it], x);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(x[j], x[j], sum);
#pragma unroll
    for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float norm = fmaxf(sqrtf(sum), 1e-12f);
    uint4 packed;
    unsigned* words = reinterpret_cast<unsigned*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __half2 pair = __floats2half2_rn(div_full(x[2 * j], norm), div_full(x[2 * j + 1], norm));
      words[j] = *reinterpret_cast<const unsigned*>(&pair);
    }
    *reinterpret_cast<uint4*>(&tile_buf[i * k_tile_stride + 8 * chunk]) = packed;
  }
  __syncwarp();
  float low[4] = {}, high[4] = {};
  for (int k = 0; k < head_dim / 16; ++k) {
    std::uint32_t a[4], b[4];
    ptx::ldsm4(a, ptx::to_smem(&tile_buf[((lane & 7) + ((lane >> 3) & 1) * 8) * k_tile_stride + k * 16 + (lane >> 4) * 8]));
    ptx::ldsm4(b, ptx::to_smem(&wanted[(((lane >> 4) & 1) * 8 + (lane & 7)) * k_tile_stride + k * 16 + ((lane >> 3) & 1) * 8]));
    ptx::mma_f16(low, a, b[0], b[1]);
    ptx::mma_f16(high, a, b[2], b[3]);
  }
  const int g = lane >> 2, t = lane & 3;
  __syncwarp();
  float* st = reinterpret_cast<float*>(tile_buf);
  constexpr int k_st_stride = 17;  // bank-conflict-free stride for 16 rows
  st[(2 * t) * k_st_stride + g] = low[0], st[(2 * t + 1) * k_st_stride + g] = low[1];
  st[(2 * t) * k_st_stride + g + 8] = low[2], st[(2 * t + 1) * k_st_stride + g + 8] = low[3];
  st[(8 + 2 * t) * k_st_stride + g] = high[0], st[(9 + 2 * t) * k_st_stride + g] = high[1];
  st[(8 + 2 * t) * k_st_stride + g + 8] = high[2], st[(9 + 2 * t) * k_st_stride + g + 8] = high[3];
  __syncwarp();
  const int r16 = lane & 15, d_half = lane >> 4;
#pragma unroll
  for (int d0 = 0; d0 < 16; d0 += 2) store(r16, d0 + d_half, st[(d0 + d_half) * k_st_stride + r16]);
  __syncwarp();
}

struct Proxy {
  __nv_bfloat16 centre[k_landmarks][head_dim];
  __align__(16) float unit[k_landmarks][head_dim + 4];
  float distance[k_landmarks - 1][k_landmarks + 1];
  int weight[k_directions][k_landmarks];
};
struct __align__(16) WarpScratch {
  float direction[head_dim];
  int rank[k_landmarks];
};
__device__ __forceinline__ float4 centre_of(const Proxy& p, int j, int lane) {
  const uint2 v = *reinterpret_cast<const uint2*>(&p.centre[j][4 * lane]);
  return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                     __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ float4 unit_of(float4 v) {
  const float norm = fmaxf(sqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w)), 1e-12f);
  return make_float4(div_full(v.x, norm), div_full(v.y, norm), div_full(v.z, norm), div_full(v.w, norm));
}
__device__ __forceinline__ float4 direction_of(float4 left, float4 right) {
  const float4 l = unit_of(left), r = unit_of(right);
  return make_float4(r.x - l.x, r.y - l.y, r.z - l.z, r.w - l.w);
}
__device__ __forceinline__ void load_landmarks(const __nv_bfloat16* kp, const std::int32_t* ids, int tokens, int h,
                                               int n, Proxy& p) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  for (int j = warp; j < k_landmarks; j += warps) {
    const int start = int(std::int64_t(j) * n / k_landmarks);
    const int length = int(std::int64_t(j + 1) * n / k_landmarks) - start;
    const uint2 v = *reinterpret_cast<const uint2*>(
        &kp[(std::size_t(h) * tokens + ids[start + length / 2]) * head_dim + 4 * lane]);
    *reinterpret_cast<uint2*>(&p.centre[j][4 * lane]) = v;
    if (lane == 0) p.weight[0][j] = length;
  }
}

template <bool half_out>
__device__ void split_record(Proxy& p, WarpScratch& w, int record, int lc, int rc, void* directions_out) {
  const int lane = threadIdx.x & 31, weight = p.weight[record][lane];
  const unsigned valid = __ballot_sync(0xffffffffu, weight > 0);
  float best = -INFINITY;
  int pair = INT_MAX;
  if (weight > 0)
    for (int other = lane + 1; other < k_landmarks; ++other)
      if ((valid >> other) & 1 && p.distance[lane][other] > best) best = p.distance[lane][other], pair = lane * k_landmarks + other;
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float other_best = __shfl_xor_sync(0xffffffffu, best, o);
    const int other_pair = __shfl_xor_sync(0xffffffffu, pair, o);
    if (other_best > best || (other_best == best && other_pair < pair)) best = other_best, pair = other_pair;
  }
  int first = pair / k_landmarks, second = pair % k_landmarks;
  if (__popc(valid) < 2) first = second = valid ? __ffs(valid) - 1 : 0;
  float4 left = centre_of(p, first, lane), right = centre_of(p, second, lane);
  int left_weight = 0, right_weight = weight;
  for (int round = 0; round < 2; ++round) {
    *reinterpret_cast<float4*>(&w.direction[4 * lane]) = direction_of(left, right);
    __syncwarp();
    float delta = 0.f;
    const float4* u_row = reinterpret_cast<const float4*>(p.unit[lane]);
    const float4* d_row = reinterpret_cast<const float4*>(w.direction);
#pragma unroll 4
    for (int c = 0; c < head_dim / 4; ++c) {
      const float4 u = u_row[c], d = d_row[c];
      delta = fmaf(u.w, d.w, fmaf(u.z, d.z, fmaf(u.y, d.y, fmaf(u.x, d.x, delta))));
    }
    int rank = 0, before = 0;
    for (int i = 0; i < k_landmarks; ++i) {
      const float other = __shfl_sync(0xffffffffu, delta, i);
      const int other_weight = __shfl_sync(0xffffffffu, weight, i);
      if (other < delta || (other == delta && i < lane)) ++rank, before += other_weight;
    }
    left_weight = min(max(lc - before, 0), weight), right_weight = weight - left_weight;
    w.rank[rank] = lane;
    __syncwarp();
    float4 left_sum = make_float4(0.f, 0.f, 0.f, 0.f), right_sum = left_sum;
    for (int r = 0; r < k_landmarks; ++r) {
      const int j = w.rank[r];
      const float lw = float(__shfl_sync(0xffffffffu, left_weight, j));
      const float rw = float(__shfl_sync(0xffffffffu, right_weight, j));
      const float4 c = centre_of(p, j, lane);
      left_sum.x += c.x * lw, left_sum.y += c.y * lw, left_sum.z += c.z * lw, left_sum.w += c.w * lw;
      right_sum.x += c.x * rw, right_sum.y += c.y * rw, right_sum.z += c.z * rw, right_sum.w += c.w * rw;
    }
    const float l = float(lc), r = float(rc);
    left = make_float4(div_full(left_sum.x, l), div_full(left_sum.y, l), div_full(left_sum.z, l), div_full(left_sum.w, l));
    right = make_float4(div_full(right_sum.x, r), div_full(right_sum.y, r), div_full(right_sum.z, r), div_full(right_sum.w, r));
    __syncwarp();
  }
  const float4 dir = direction_of(left, right);
  if constexpr (half_out) {
    const __half2 lo = __floats2half2_rn(dir.x, dir.y), hi = __floats2half2_rn(dir.z, dir.w);
    *reinterpret_cast<uint2*>(static_cast<__half*>(directions_out) + record * k_tile_stride + 4 * lane) =
        make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
  } else {
    *reinterpret_cast<float4*>(static_cast<float*>(directions_out) + record * head_dim + 4 * lane) = dir;
  }
  if (2 * record + 2 < k_directions) p.weight[2 * record + 1][lane] = left_weight, p.weight[2 * record + 2][lane] = right_weight;
}

template <bool half_out = false>
__device__ void build_directions(Proxy& p, WarpScratch* scratch, const int* cum, int children, void* directions_out,
                                 int max_rec_warps = k_record_warps) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  for (int j = warp; j < k_landmarks; j += warps) {
    const float4 v = centre_of(p, j, lane);
    const float partial = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)), __fmul_rn(v.z, v.z)),
                                    __fmul_rn(v.w, v.w));
    const float norm = fmaxf(sqrtf(warp_sum(partial)), 1e-12f);
    p.unit[j][4 * lane] = __fdiv_rn(v.x, norm), p.unit[j][4 * lane + 1] = __fdiv_rn(v.y, norm);
    p.unit[j][4 * lane + 2] = __fdiv_rn(v.z, norm), p.unit[j][4 * lane + 3] = __fdiv_rn(v.w, norm);
  }
  __syncthreads();
  constexpr int k_num_pairs = k_landmarks * (k_landmarks - 1) / 2;
  for (int idx = threadIdx.x; idx < k_num_pairs; idx += int(blockDim.x)) {
    int a = idx / (k_landmarks - 1), b = idx % (k_landmarks - 1) + 1;
    if (a >= b) a = k_landmarks - 1 - a, b = k_landmarks - b;
    const float4* ua = reinterpret_cast<const float4*>(p.unit[a]);
    const float4* ub = reinterpret_cast<const float4*>(p.unit[b]);
    float dot = 0.f;
#pragma unroll 4
    for (int c = 0; c < head_dim / 4; ++c) {
      const float4 x = ua[c], y = ub[c];
      dot = fmaf(x.w, y.w, fmaf(x.z, y.z, fmaf(x.y, y.y, fmaf(x.x, y.x, dot))));
    }
    p.distance[a][b] = 1.f - dot;
  }
  __syncthreads();
  const int rec_w = min(warps, max_rec_warps);
  for (int depth = 0; (1 << depth) < children; ++depth) {
    const int nodes = 1 << depth, size = children >> depth;
    if (warp < rec_w)
      for (int k = warp; k < nodes; k += rec_w) {
        const int start = k * size, mid = start + size / 2;
        split_record<half_out>(p, scratch[warp], nodes - 1 + k, cum[mid] - cum[start], cum[start + size] - cum[mid],
                               directions_out);
      }
    __syncthreads();
  }
}

__device__ __forceinline__ int block_ballot_prefix(bool pred, int* warp_counts, int& chunk_total) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = int(blockDim.x >> 5);
  const unsigned mask = __ballot_sync(0xffffffffu, pred);
  if (lane == 0) warp_counts[warp] = __popc(mask);
  __syncthreads();
  int before = 0, total = 0;
  for (int w = 0; w < warps; ++w) {
    if (w < warp) before += warp_counts[w];
    total += warp_counts[w];
  }
  chunk_total = total;
  return before + __popc(mask & ((1u << lane) - 1));
}

__global__ void __launch_bounds__(k_root_threads)
    root_kernel(const __nv_bfloat16* kp, const float* norms, int tokens, int leaves, std::int32_t* aside,
                float* directions_out, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  Proxy& p = *reinterpret_cast<Proxy*>(raw);
  WarpScratch* scratch = reinterpret_cast<WarpScratch*>(raw + sizeof(Proxy));
  int* cum = reinterpret_cast<int*>(scratch + k_record_warps);
  __shared__ int histogram[256], list[64], remaining, tie_counts[32];
  __shared__ unsigned prefix;
  const int h = h0 + blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rest = tokens - leaves * k_leaf, active = tokens - rest;
  const float* mine = norms + std::size_t(h) * tokens;
  if (rest) {
    if (threadIdx.x == 0) prefix = 0, remaining = rest;
    for (int pass = 3; pass >= 0; --pass) {
      for (int d = threadIdx.x; d < 256; d += int(blockDim.x)) histogram[d] = 0;
      __syncthreads();
      for (int r = threadIdx.x; r < tokens; r += int(blockDim.x)) {
        const unsigned bits = __float_as_uint(mine[r]);
        if (pass == 3 || (bits >> (8 * (pass + 1))) == prefix) atomicAdd(&histogram[(bits >> (8 * pass)) & 255], 1);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int digit = 255, seen = 0;
        while (seen + histogram[digit] < remaining) seen += histogram[digit--];
        remaining -= seen;
        prefix = (prefix << 8) | unsigned(digit);
      }
      __syncthreads();
    }
    int taken = 0, ties_seen = 0;
    for (int base = 0; base < tokens; base += int(blockDim.x)) {
      const int r = base + threadIdx.x;
      const unsigned bits = r < tokens ? __float_as_uint(mine[r]) : 0u;
      const bool is_tie = r < tokens && bits == prefix, is_above = r < tokens && bits > prefix;
      int chunk_ties = 0, chunk_selected = 0;
      const int tie_rank = ties_seen + block_ballot_prefix(is_tie, tie_counts, chunk_ties) + 1;
      const bool selected = is_above || (is_tie && tie_rank <= remaining);
      __syncthreads();
      const int sel_rank = block_ballot_prefix(selected, tie_counts, chunk_selected);
      if (selected) list[taken + sel_rank] = r;
      taken += chunk_selected, ties_seen += chunk_ties;
      __syncthreads();
    }
    if (threadIdx.x < rest) aside[h * 64 + threadIdx.x] = list[threadIdx.x];
    __syncthreads();
  }
  if (warp < k_landmarks) {
    const int start = int(std::int64_t(warp) * active / k_landmarks);
    const int length = int(std::int64_t(warp + 1) * active / k_landmarks) - start;
    int row = start + length / 2;
    for (int e = 0; e < rest; ++e)
      if (list[e] <= row) ++row;
      else break;
    *reinterpret_cast<uint2*>(&p.centre[warp][4 * lane]) =
        *reinterpret_cast<const uint2*>(&kp[(std::size_t(h) * tokens + row) * head_dim + 4 * lane]);
    if (lane == 0) p.weight[0][warp] = length;
  }
  const int children = children_of(leaves);
  fill_child_cum(leaves, children, cum);
  __syncthreads();
  build_directions(p, scratch, cum, children, directions_out + std::size_t(h) * k_directions * head_dim);
}

__device__ __forceinline__ void load_wanted(__half* wanted, const float* dirs, int count) {
  for (int i = threadIdx.x; i < 16 * head_dim; i += int(blockDim.x))
    wanted[(i / head_dim) * k_tile_stride + i % head_dim] = __float2half_rn(i / head_dim < count ? dirs[i] : 0.f);
  __syncthreads();
}

__global__ void __launch_bounds__(k_tile_warps * 32)
    root_score_kernel(const __nv_bfloat16* kp, const float* directions_in, int tokens, float* scores, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  __half* wanted = reinterpret_cast<__half*>(raw);
  __half* tiles = wanted + 16 * k_tile_stride;
  const int h = h0 + blockIdx.y, warp = threadIdx.x >> 5;
  load_wanted(wanted, directions_in + std::size_t(h) * k_directions * head_dim, k_directions);
  const int first = (blockIdx.x * k_tile_warps + warp) * 16;
  const __nv_bfloat16* base = kp + std::size_t(h) * tokens * head_dim;
  score_tile([&](int i) { return first + i < tokens ? base + std::size_t(first + i) * head_dim : nullptr; },
             tiles + warp * 16 * k_tile_stride, wanted, [&](int i, int t, float score) {
               if (t < k_directions && first + i < tokens) scores[(std::size_t(h) * k_directions + t) * tokens + first + i] = score;
             });
}

__device__ __forceinline__ int child_at(const int* cum, int position) {
  int child = 0;
  while (cum[child + 1] <= position) ++child;
  return child;
}

struct RouteShared {
  union { int histogram[8 * 256]; int tally[32 * k_fanout]; } counts;
  int need[8], base[k_fanout], cum[k_fanout + 1];
  unsigned cutoff[8];
};
static_assert(sizeof(RouteShared) + 512 <= k_route_static_smem_bytes);

template <bool CheckAside>
__device__ void radix_route(const float* mine, const int* ids, unsigned char* tags, const unsigned char* forced,
                            const int* cum, int* histogram, int* need, unsigned* cutoff, float* margin, int n,
                            int children, int bits, int tokens, int h, int margin_slot, Quant quant) {
  for (int depth = 0; depth < bits; ++depth) {
    const int nodes = 1 << depth, node_size = children >> depth;
    if (threadIdx.x < nodes) {
      const int start = threadIdx.x * node_size;
      need[threadIdx.x] = cum[start + node_size / 2] - cum[start], cutoff[threadIdx.x] = 0u;
    }
    if (forced)
      for (int r = threadIdx.x; r < n; r += int(blockDim.x))
        if (!CheckAside || tags[r] != k_set_aside)
          tags[r] = static_cast<unsigned char>((nodes - 1) + (forced[r] >> (bits - depth)));
    __syncthreads();
    for (int pass = 3; pass >= 0; --pass) {
      for (int i = threadIdx.x; i < nodes * 256; i += int(blockDim.x)) histogram[i] = 0;
      __syncthreads();
      for (int r = threadIdx.x; r < n; r += int(blockDim.x)) {
        const int t = tags[r];
        if (CheckAside && t == k_set_aside) continue;
        const int id = ids ? ids[r] : r, node = t - (nodes - 1);
        const unsigned key = unsigned(make_key(mine[std::size_t(t) * n + r], id, quant, true));
        if (pass == 3 || (key >> (8 * (pass + 1))) == cutoff[node])
          atomicAdd(&histogram[node * 256 + ((key >> (8 * pass)) & 255)], 1);
      }
      __syncthreads();
      if (threadIdx.x < nodes) {
        int digit = 0, seen = 0, want = need[threadIdx.x];
        while (seen + histogram[threadIdx.x * 256 + digit] < want) seen += histogram[threadIdx.x * 256 + digit++];
        need[threadIdx.x] = want - seen;
        cutoff[threadIdx.x] = (cutoff[threadIdx.x] << 8) | unsigned(digit);
      }
      __syncthreads();
    }
    for (int r = threadIdx.x; r < n; r += int(blockDim.x)) {
      const int t = tags[r];
      if (CheckAside && t == k_set_aside) continue;
      const int node = t - (nodes - 1), start = node * node_size, mid = start + node_size / 2, id = ids ? ids[r] : r;
      const Key cut = Key(cutoff[node]), key = make_key(mine[std::size_t(t) * n + r], id, quant, true);
      const bool is_left = key <= cut;
      if (!forced || is_left != (((forced[r] >> (bits - depth - 1)) & 1) == 0))
        note_margin(margin, (std::size_t(h) * tokens + id) * 2 + margin_slot, key, cut, quant, true);
      tags[r] = static_cast<unsigned char>(node_size == 2 ? (k_finished | (is_left ? start : mid))
                                                          : (2 * t + (is_left ? 1 : 2)));
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(k_root_threads)
    route_kernel(const float* scores, const std::int32_t* aside, const std::int32_t* teacher,
                 unsigned char* tags_global, int tokens, int leaves, Quant quant, std::int32_t* perm, float* margin,
                 int h0) {
  extern __shared__ unsigned char bytes[];
  __shared__ RouteShared s;
  const int h = h0 + blockIdx.x, children = children_of(leaves), rest = tokens - leaves * k_leaf, bits = __ffs(children) - 1;
  unsigned char* tags = tags_global ? (tags_global + std::size_t(h) * tokens) : bytes;
  unsigned char* forced = teacher ? (bytes + (tokens + 15) / 16 * 16) : nullptr;
  fill_child_cum(leaves, children, s.cum);
  for (int r = threadIdx.x; r < tokens; r += int(blockDim.x)) tags[r] = 0;
  __syncthreads();
  if (threadIdx.x < rest) tags[aside[h * 64 + threadIdx.x]] = k_set_aside;
  if (teacher)
    for (int p = threadIdx.x; p < tokens - rest; p += int(blockDim.x))
      forced[teacher[std::size_t(h) * tokens + p]] = static_cast<unsigned char>(child_at(s.cum, p));
  __syncthreads();
  radix_route<true>(scores + std::size_t(h) * k_directions * tokens, nullptr, tags, forced, s.cum, s.counts.histogram,
                    s.need, s.cutoff, margin, tokens, children, bits, tokens, h, 0, quant);
  deal_to_children(tokens, children, s.cum, tags, nullptr, s.counts.tally, s.base, perm + std::size_t(h) * tokens);
  if (threadIdx.x < rest) perm[std::size_t(h) * tokens + (tokens - rest) + threadIdx.x] = aside[h * 64 + threadIdx.x];
}

__global__ void __launch_bounds__(k_root_threads)
    level_directions_kernel(const __nv_bfloat16* __restrict__ kp, const std::int32_t* __restrict__ perm_in, int tokens,
                            int leaves, int level, int num_nodes, float* __restrict__ dirs_out) {
  const int node_idx = int(blockIdx.x), h = int(blockIdx.y);
  int begin, size;
  if (!decode_node(leaves, level, node_idx, begin, size) || size < 2) return;
  extern __shared__ __align__(16) unsigned char raw[];
  Proxy& p = *reinterpret_cast<Proxy*>(raw);
  WarpScratch* scratch = reinterpret_cast<WarpScratch*>(raw + sizeof(Proxy));
  int* cum = reinterpret_cast<int*>(scratch + k_record_warps);
  const int children = children_of(size);
  load_landmarks(kp, perm_in + std::size_t(h) * tokens + std::size_t(begin) * k_leaf, tokens, h, size * k_leaf, p);
  fill_child_cum(size, children, cum);
  __syncthreads();
  build_directions<false>(p, scratch, cum, children,
                          dirs_out + (std::size_t(h) * num_nodes + node_idx) * k_directions * head_dim);
}

// 39 KiB dynamic SMEM caps residency at <=2 CTAs/SM; bound avoids ptxas 48-reg spill on sm_89.
__global__ void __launch_bounds__(k_tile_warps * 32, 2)
    level_score_kernel(const __nv_bfloat16* __restrict__ kp, const std::int32_t* __restrict__ perm_in,
                       const float* __restrict__ dirs_in, int tokens, int leaves, int level, int num_nodes,
                       float* __restrict__ scores) {
  const int node_idx = int(blockIdx.x), tile_blk = int(blockIdx.y), h = int(blockIdx.z);
  int begin, size;
  if (!decode_node(leaves, level, node_idx, begin, size) || size < 2) return;
  const int n = size * k_leaf;
  if (tile_blk * k_tile_warps * 16 >= n) return;
  const int children = children_of(size), active = leaves * k_leaf, warp = threadIdx.x >> 5;
  extern __shared__ __align__(16) unsigned char raw[];
  __half* wanted = reinterpret_cast<__half*>(raw);
  __half* tiles = wanted + 16 * k_tile_stride;
  load_wanted(wanted, dirs_in + (std::size_t(h) * num_nodes + node_idx) * k_directions * head_dim, children - 1);
  const int first = (tile_blk * k_tile_warps + warp) * 16;
  const __nv_bfloat16* base = kp + std::size_t(h) * tokens * head_dim;
  const std::int32_t* ids = perm_in + std::size_t(h) * tokens + std::size_t(begin) * k_leaf;
  float* node_scores = scores + std::size_t(h) * k_directions * active + std::size_t(begin) * k_leaf * k_directions;
  score_tile([&](int i) { return first + i < n ? base + std::size_t(ids[first + i]) * head_dim : nullptr; },
             tiles + warp * 16 * k_tile_stride, wanted, [&](int i, int t, float score) {
               if (t < children - 1 && first + i < n) node_scores[std::size_t(t) * n + first + i] = score;
             });
}

__global__ void __launch_bounds__(k_root_threads)
    level_route_kernel(const float* __restrict__ scores, const std::int32_t* __restrict__ perm_in,
                       unsigned char* __restrict__ tags_global, int tokens, int leaves, int level, Quant quant,
                       std::int32_t* __restrict__ perm_out, float* __restrict__ margin) {
  extern __shared__ unsigned char bytes[];
  __shared__ RouteShared s;
  const int node_idx = int(blockIdx.x), h = int(blockIdx.y), active = leaves * k_leaf, rest = tokens - active;
  if (node_idx == 0 && threadIdx.x < rest)
    perm_out[std::size_t(h) * tokens + active + threadIdx.x] = perm_in[std::size_t(h) * tokens + active + threadIdx.x];
  int begin, size;
  if (!decode_node(leaves, level, node_idx, begin, size)) return;
  const int n = size * k_leaf;
  const std::int32_t* ids = perm_in + std::size_t(h) * tokens + std::size_t(begin) * k_leaf;
  std::int32_t* dst = perm_out + std::size_t(h) * tokens + std::size_t(begin) * k_leaf;
  if (size < 2) {
    for (int i = threadIdx.x; i < n; i += int(blockDim.x)) dst[i] = ids[i];
    return;
  }
  const int children = children_of(size), bits = __ffs(children) - 1;
  unsigned char* tags = tags_global ? (tags_global + std::size_t(h) * tokens + std::size_t(begin) * k_leaf) : bytes;
  fill_child_cum(size, children, s.cum);
  for (int i = threadIdx.x; i < n; i += int(blockDim.x)) tags[i] = 0;
  __syncthreads();
  const float* node_scores = scores + std::size_t(h) * k_directions * active + std::size_t(begin) * k_leaf * k_directions;
  radix_route<false>(node_scores, ids, tags, nullptr, s.cum, s.counts.histogram, s.need, s.cutoff, margin, n, children,
                     bits, tokens, h, 1, quant);
  deal_to_children(n, children, s.cum, tags, ids, s.counts.tally, s.base, dst);
}

struct LevelLayout {
  std::size_t scratch, wanted, dirs, cum, ids, tag, forced, total;
  int rec_warps;
  bool direct_wanted;
};
__host__ __device__ constexpr LevelLayout level_layout(int rows, int max_children, bool has_teacher) {
  std::size_t padded = 1;
  while (padded < std::size_t(rows)) padded *= 2;
  const bool direct_wanted = (max_children > 2);
  const int score_warps = max_children == 2 ? 4 : k_tile_warps, rec_warps = max_children == 2 ? 1 : 4;
  LevelLayout l{};
  l.rec_warps = rec_warps, l.direct_wanted = direct_wanted, l.scratch = sizeof(Proxy);
  std::size_t region = l.scratch + rec_warps * sizeof(WarpScratch);
  const std::size_t score_bytes = std::size_t(direct_wanted ? score_warps : (score_warps + 1)) * 16 * k_tile_stride * sizeof(__half);
  region = region > score_bytes ? region : score_bytes;
  if (has_teacher || rows <= 512) region = region > padded * sizeof(Key) ? region : padded * sizeof(Key);
  std::size_t at = (region + 15) & ~std::size_t(15);
  if (direct_wanted) l.wanted = at, l.dirs = at, at += 16 * k_tile_stride * sizeof(__half);
  else l.wanted = 0, l.dirs = at, at += (max_children - 1) * head_dim * sizeof(float);
  l.cum = at, l.ids = l.cum + std::size_t(max_children + 1) * sizeof(int);
  l.tag = l.ids + std::size_t(rows) * sizeof(int), l.forced = l.tag + std::size_t(rows);
  l.total = l.forced + (has_teacher ? std::size_t(rows) : 0);
  return l;
}
constexpr int max_node_rows_for_smem(std::size_t smem_optin_bytes, bool has_teacher) noexcept {
  if (smem_optin_bytes <= k_level_smem_headroom_bytes) return 0;
  const std::size_t budget = smem_optin_bytes - k_level_smem_headroom_bytes;
  const std::size_t max_leaves = std::min<std::size_t>(std::size_t(k_spark_max_rows / k_leaf), budget / (std::size_t(k_leaf) * (sizeof(int) + 1)));
  int lo = 0, hi = int(max_leaves);
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    if (level_layout(mid * k_leaf, k_fanout, has_teacher).total <= budget) lo = mid;
    else hi = mid - 1;
  }
  return lo * k_leaf;
}
constexpr int route_smem_max_tokens_for_smem(std::size_t smem_optin_bytes) noexcept {
  if (smem_optin_bytes <= k_route_static_smem_bytes) return 0;
  const std::size_t avail = std::min<std::size_t>(smem_optin_bytes - k_route_static_smem_bytes, std::size_t(k_spark_max_rows));
  return int((avail / 16) * 16);
}
constexpr int k_floor_node_rows = max_node_rows_for_smem(k_carve_smem_floor_bytes, false);
constexpr std::size_t k_root_smem_bytes = sizeof(Proxy) + k_record_warps * sizeof(WarpScratch) + 32 * sizeof(int);
constexpr std::size_t k_score_smem_bytes = (k_tile_warps + 1) * 16 * k_tile_stride * sizeof(__half);
static_assert(k_floor_node_rows > k_approx_min_rows);
static_assert(level_layout(max_node_rows_for_smem(48 * 1024, false), k_fanout, false).total <= 48 * 1024);
static_assert(level_layout(max_node_rows_for_smem(99 * 1024, false), k_fanout, false).total <= 99 * 1024);
static_assert(level_layout(max_node_rows_for_smem(163 * 1024, false), k_fanout, false).total <= 163 * 1024);
static_assert(level_layout(max_node_rows_for_smem(227 * 1024, false), k_fanout, false).total <= 227 * 1024);
static_assert(level_layout(max_node_rows_for_smem(99 * 1024, true), k_fanout, true).total <= 99 * 1024);

template <int Threads>
__global__ void __launch_bounds__(Threads, Threads == k_tiny_level_threads ? 3 : 1)
    level_kernel(const __nv_bfloat16* kp, std::int32_t* perm, const std::int32_t* teacher, float* scores, float* margin,
                 int tokens, int leaves, int level, int max_rows, int max_children, Quant quant, int h0) {
  const int h = h0 + int(blockIdx.y);
  int begin, size;
  if (!decode_node(leaves, level, int(blockIdx.x), begin, size) || size < 2) return;
  const int n = size * k_leaf, children = children_of(size), active = leaves * k_leaf, bits = __ffs(children) - 1;
  int padded = 1;
  while (padded < n) padded *= 2;
  extern __shared__ __align__(16) unsigned char raw[];
  const int threads = int(blockDim.x), warp = threadIdx.x >> 5, warps = threads / 32;
  const LevelLayout layout = level_layout(max_rows, max_children, teacher != nullptr);
  Proxy& p = *reinterpret_cast<Proxy*>(raw);
  Key* keys = reinterpret_cast<Key*>(raw);
  __half* wanted = reinterpret_cast<__half*>(raw + layout.wanted);
  __half* tiles = layout.direct_wanted ? reinterpret_cast<__half*>(raw) : (wanted + 16 * k_tile_stride);
  auto* scratch = reinterpret_cast<WarpScratch*>(raw + layout.scratch);
  float* dirs = reinterpret_cast<float*>(raw + layout.dirs);
  int *cum = reinterpret_cast<int*>(raw + layout.cum), *ids = reinterpret_cast<int*>(raw + layout.ids);
  unsigned char *tag = raw + layout.tag, *forced = teacher ? (raw + layout.forced) : nullptr;
  std::int32_t* node_rows = perm + std::size_t(h) * tokens + std::size_t(begin) * k_leaf;
  const std::int32_t* node_source = teacher ? teacher + std::size_t(h) * tokens + std::size_t(begin) * k_leaf : node_rows;
  for (int i = threadIdx.x; i < n; i += threads) ids[i] = node_source[i], tag[i] = 0;
  fill_child_cum(size, children, cum);
  __syncthreads();
  if (teacher) {
    for (int i = threadIdx.x; i < padded; i += threads) keys[i] = i < n ? (Key(ids[i]) << 8) | Key(child_at(cum, i)) : ~Key(0);
    sort_keys(keys, padded);
    for (int i = threadIdx.x; i < n; i += threads) ids[i] = int(keys[i] >> 8), forced[i] = static_cast<unsigned char>(keys[i] & 255);
    __syncthreads();
  }
  load_landmarks(kp, ids, tokens, h, n, p);
  __syncthreads();
  if (layout.direct_wanted) {
    for (int i = threadIdx.x; i < 16 * head_dim; i += threads)
      if (i / head_dim >= children - 1) wanted[(i / head_dim) * k_tile_stride + i % head_dim] = __float2half_rn(0.f);
    __syncthreads();
    build_directions<true>(p, scratch, cum, children, wanted, layout.rec_warps);
  } else {
    build_directions<false>(p, scratch, cum, children, dirs, layout.rec_warps);
    load_wanted(wanted, dirs, children - 1);
  }
  const bool local_scores = (!layout.direct_wanted && children == 2 && n <= 256);
  float* node_scores = local_scores ? reinterpret_cast<float*>(raw + 28672)
                                    : (scores + std::size_t(h) * k_directions * active + std::size_t(begin) * k_leaf * k_directions);
  const int scorers = min(warps, max_children == 2 ? 4 : k_tile_warps);
  for (int tile_i = warp; warp < scorers && tile_i * 16 < n; tile_i += scorers) {
    const int first = tile_i * 16;
    const __nv_bfloat16* base = kp + std::size_t(h) * tokens * head_dim;
    score_tile([&](int i) { return first + i < n ? base + std::size_t(ids[first + i]) * head_dim : nullptr; },
               tiles + warp * 16 * k_tile_stride, wanted, [&](int i, int t, float score) {
                 if (t < children - 1 && first + i < n) node_scores[std::size_t(t) * n + first + i] = score;
               });
  }
  __syncthreads();
  if (n > k_approx_min_rows) {
    int *histogram = reinterpret_cast<int*>(raw), *need = histogram + 8 * 256;
    radix_route<false>(node_scores, ids, tag, forced, cum, histogram, need, reinterpret_cast<unsigned*>(need + 8),
                       margin, n, children, bits, tokens, h, 1, quant);
  } else {
    for (int depth = 0; depth < bits; ++depth) {
      const int nodes = 1 << depth, node_size = children >> depth;
      if (teacher)
        for (int i = threadIdx.x; i < n; i += threads)
          tag[i] = static_cast<unsigned char>((nodes - 1) + (forced[i] >> (bits - depth)));
      __syncthreads();
      for (int i = threadIdx.x; i < padded; i += threads) {
        const int t = i < n ? tag[i] : 0;
        keys[i] = i < n ? ((Key(t - (nodes - 1)) << k_group_shift) | make_key(node_scores[std::size_t(t) * n + i], ids[i], quant, false))
                        : ~Key(0);
      }
      sort_keys(keys, padded);
      for (int i = threadIdx.x; i < n; i += threads) {
        const int t = tag[i], node = t - (nodes - 1), start = node * node_size, mid = start + node_size / 2;
        const Key cut = keys[cum[mid] - 1];
        const Key key = (Key(node) << k_group_shift) | make_key(node_scores[std::size_t(t) * n + i], ids[i], quant, false);
        const bool is_left = key <= cut;
        if (!teacher || is_left != (((forced[i] >> (bits - depth - 1)) & 1) == 0))
          note_margin(margin, (std::size_t(h) * tokens + ids[i]) * 2 + 1, key, cut, quant, false);
        tag[i] = static_cast<unsigned char>(node_size == 2 ? (k_finished | (is_left ? start : mid)) : (2 * t + (is_left ? 1 : 2)));
      }
      __syncthreads();
    }
  }
  int* tally = reinterpret_cast<int*>(raw);
  deal_to_children(n, children, cum, tag, ids, tally, tally + 32 * k_fanout, node_rows);
}

struct Carve {
  std::size_t factor = 0, kp = 0, norms = 0, aside = 0, directions = 0, scores = 0, tags = 0, total = 0, dir_nodes = 0;
  bool has_tags = false;
};
Carve carve(int tokens, int heads, int node_cap_override = 0) {
  if (tokens <= 0 || heads <= 0) return {};
  Carve c{};
  std::size_t at = 0, dir_nodes = 1;
  const auto take = [&](std::size_t bytes) { const std::size_t off = at; at += round_up(bytes, std::size_t(256)); return off; };
  const int floor_rows = node_cap_override > 0 ? std::min(k_floor_node_rows, node_cap_override) : k_floor_node_rows;
  for (int ml = tokens / k_leaf, lvl = 1; ml >= 2 && lvl < 7; ++lvl) {
    ml = div_up(ml, children_of(ml));
    if (ml * k_leaf > floor_rows) dir_nodes = std::max(dir_nodes, std::size_t(1) << (4 * lvl));
  }
  const std::size_t h = std::size_t(heads), n = std::size_t(tokens);
  c.dir_nodes = dir_nodes, c.has_tags = tokens > route_smem_max_tokens_for_smem(k_carve_smem_floor_bytes);
  c.factor = take(h * head_dim * head_dim * 2), c.kp = take(h * n * head_dim * 2), c.norms = take(h * n * 4);
  c.aside = take(h * 64 * 4), c.directions = take(h * dir_nodes * k_directions * head_dim * 4);
  c.scores = take(h * k_directions * n * 4), c.tags = c.has_tags ? take(h * n) : 0, c.total = at;
  return c;
}
Quant quant_of(int tokens) {
  static_assert(k_group_shift == 56);
  int id_bits = 1;
  while ((std::int64_t(1) << id_bits) < tokens) ++id_bits;
  if (id_bits > 24) throw std::runtime_error("reblock: video rows exceed 24-bit id key width");
  return {id_bits, int((std::int64_t(1) << (32 - id_bits)) - 1)};
}

struct Call {
  bool chunked = false;
  Source src{};
  const __nv_bfloat16 *q_samples = nullptr, *factor = nullptr;
  const std::int8_t* k_int8 = nullptr;
  const float* k_scale = nullptr;
  Domain domain{};
  void* scratch = nullptr;
  std::int32_t *query_perm = nullptr, *key_perm = nullptr;
  float* margin = nullptr;
  const std::int32_t* teacher = nullptr;
  int cap_override = 0;
};
struct LaunchPlan {
  Carve layout;
  Quant quant{};
  int node_limit = 0, route_smem_avail = 0;
  std::vector<Level> levels;
};
struct Scratch {
  __nv_bfloat16 *factor, *kp;
  float *norms, *dirs, *scores;
  std::int32_t* aside;
  unsigned char* tags;
};

LaunchPlan validate_inputs(const Call& call) {
  auto ensure = [](bool ok, const char* msg) { if (!ok) throw std::runtime_error(std::string("reblock: ") + msg); };
  const int tokens = call.domain.video_tokens, heads = call.domain.heads, cap = call.cap_override;
  ensure(heads >= 1 && heads <= 65535, "heads must be in [1, 65535]");
  ensure(tokens >= k_spark_min_sparse_rows, "video rows below minimum 1088");
  const Quant quant = quant_of(tokens);
  ensure(call.domain.rows && call.scratch && call.query_perm && call.key_perm, "null rows, scratch, or permutation");
  if (call.chunked) ensure(call.q_samples && call.k_int8 && call.k_scale, "null chunked inputs");
  else {
    ensure(call.factor || call.domain.samples, "missing sample table for factor fitting");
    ensure(call.src.input != Input::centred, "Input::centred is not supported");
  }
  ensure(cap == 0 || (cap > k_approx_min_rows && cap % k_leaf == 0), "max_node_rows_override must be 0 or >1024 multiple of 64");
  const Carve c = carve(tokens, heads, cap);
  const std::size_t perm_bytes = std::size_t(heads) * tokens * sizeof(std::int32_t);
  ensure(!overlaps(call.scratch, c.total, call.key_perm, perm_bytes) && !overlaps(call.scratch, c.total, call.query_perm, perm_bytes),
         "scratch overlaps permutation buffer");
  ensure(!call.teacher || !overlaps(call.scratch, c.total, call.teacher, perm_bytes), "scratch overlaps teacher buffer");
  ensure(!call.margin || !overlaps(call.scratch, c.total, call.margin, 2 * perm_bytes), "scratch overlaps margin buffer");
  const std::size_t smem_optin = std::size_t(ptx::device_smem_per_block_optin());
  ensure(smem_optin >= k_carve_smem_floor_bytes && smem_optin >= detail::project_smem_bytes() &&
             smem_optin >= k_root_smem_bytes && smem_optin >= k_score_smem_bytes &&
             (call.factor || smem_optin >= detail::factor_smem_bytes()),
         "device opt-in shared memory below kernel requirement");
  const int hw_limit = max_node_rows_for_smem(smem_optin, call.teacher != nullptr);
  const int node_limit = cap > 0 ? std::min(hw_limit, cap) : hw_limit;
  ensure(node_limit > (call.teacher ? 0 : k_approx_min_rows), "insufficient shared-memory node capacity");
  const int route_smem_avail = route_smem_max_tokens_for_smem(smem_optin);
  const std::size_t route_row_bytes = std::size_t(round_up(tokens, 16));
  if (call.teacher) ensure(2 * route_row_bytes <= std::size_t(route_smem_avail), "teacher mode exceeds route shared memory");
  else ensure(route_row_bytes <= std::size_t(route_smem_avail) || c.has_tags, "route requires global tag buffer");
  std::vector<Level> levels;
  walk(tokens / k_leaf, 0, levels);
  for (int level = 1; level < int(levels.size()); ++level) {
    const int rows = levels[level].max_leaves * k_leaf;
    if (call.teacher) ensure(rows <= node_limit, "teacher node rows exceed shared-memory limit");
    else if (rows > node_limit) {
      ensure(level < 7 && (std::size_t(1) << (4 * level)) <= c.dir_nodes, "global level exceeds direction slots");
      ensure(div_up(rows, 16 * k_tile_warps) <= 65535, "global score grid exceeds 16-bit gridDim.y");
      ensure(std::size_t(round_up(rows, 16)) <= std::size_t(route_smem_avail) || c.has_tags, "global route requires tag buffer");
    }
  }
  return {c, quant, node_limit, route_smem_avail, std::move(levels)};
}

void launch_root(const Call& call, const LaunchPlan& plan, const Scratch& sc, cudaStream_t stream) {
  const int tokens = call.domain.video_tokens, heads = call.domain.heads, leaves = tokens / k_leaf;
  const __nv_bfloat16* factor = call.factor;
  if (!factor) {
    if (call.chunked) detail::launch_factor_samples(call.q_samples, call.domain, sc.factor, stream);
    else fit_factor(call.src, call.domain, sc.factor, stream);
    factor = sc.factor;
  }
  detail::launch_project(call.chunked, call.src, call.k_int8, call.k_scale, call.domain, factor, sc.kp, sc.norms, stream);
  ptx::configure_smem<root_kernel>(int(k_root_smem_bytes));
  root_kernel<<<heads, k_root_threads, k_root_smem_bytes, stream>>>(sc.kp, sc.norms, tokens, leaves, sc.aside, sc.dirs, 0);
  CUDA_CHECK(cudaGetLastError());
  ptx::configure_smem<root_score_kernel>(int(k_score_smem_bytes));
  root_score_kernel<<<dim3(div_up(tokens, 16 * k_tile_warps), heads), k_tile_warps * 32, k_score_smem_bytes, stream>>>(
      sc.kp, sc.dirs, tokens, sc.scores, 0);
  CUDA_CHECK(cudaGetLastError());
  const std::size_t row_bytes = std::size_t(round_up(tokens, 16));
  const bool global_tags = !call.teacher && row_bytes > std::size_t(plan.route_smem_avail);
  const std::size_t route_bytes = global_tags ? 0 : (call.teacher ? 2 : 1) * row_bytes;
  if (route_bytes > 0) ptx::configure_smem<route_kernel>(int(route_bytes));
  route_kernel<<<heads, k_root_threads, route_bytes, stream>>>(
      sc.scores, sc.aside, call.teacher, global_tags ? sc.tags : nullptr, tokens, leaves, plan.quant, call.key_perm, call.margin, 0);
  CUDA_CHECK(cudaGetLastError());
}

template <int Threads>
void launch_level_t(dim3 grid, std::size_t bytes, const Scratch& sc, std::int32_t* perm, const std::int32_t* teacher,
                    float* margin, int tokens, int leaves, int level, int rows, int max_children, Quant quant,
                    cudaStream_t stream) {
  ptx::configure_smem<level_kernel<Threads>>(int(bytes));
  level_kernel<Threads><<<grid, Threads, bytes, stream>>>(sc.kp, perm, teacher, sc.scores, margin, tokens, leaves,
                                                          level, rows, max_children, quant, 0);
  CUDA_CHECK(cudaGetLastError());
}

void launch_level(const Scratch& sc, std::int32_t* perm, const std::int32_t* teacher, float* margin, int tokens,
                  int leaves, int heads, int level, const Level& shape, Quant quant, cudaStream_t stream) {
  const int rows = shape.max_leaves * k_leaf;
  const std::size_t bytes = level_layout(rows, shape.max_children, teacher != nullptr).total;
  const dim3 grid(1u << (4 * level), heads);
  if (rows > 512 && teacher) launch_level_t<k_big_level_threads>(grid, bytes, sc, perm, teacher, margin, tokens, leaves, level, rows, shape.max_children, quant, stream);
  else if (rows <= 256 && shape.max_children == 2 && !teacher) launch_level_t<k_tiny_level_threads>(grid, bytes, sc, perm, teacher, margin, tokens, leaves, level, rows, shape.max_children, quant, stream);
  else launch_level_t<k_small_level_threads>(grid, bytes, sc, perm, teacher, margin, tokens, leaves, level, rows, shape.max_children, quant, stream);
}

void launch_level_global(const Scratch& sc, const std::int32_t* perm_in, std::int32_t* perm_out, float* margin,
                         int tokens, int leaves, int heads, int level, int max_rows, int route_smem_avail, Quant quant,
                         cudaStream_t stream) {
  const int num_nodes = 1 << (4 * level);
  ptx::configure_smem<level_directions_kernel>(int(k_root_smem_bytes));
  level_directions_kernel<<<dim3(num_nodes, heads), k_root_threads, k_root_smem_bytes, stream>>>(sc.kp, perm_in, tokens, leaves, level, num_nodes, sc.dirs);
  CUDA_CHECK(cudaGetLastError());
  ptx::configure_smem<level_score_kernel>(int(k_score_smem_bytes));
  level_score_kernel<<<dim3(num_nodes, div_up(max_rows, 16 * k_tile_warps), heads), k_tile_warps * 32, k_score_smem_bytes, stream>>>(
      sc.kp, perm_in, sc.dirs, tokens, leaves, level, num_nodes, sc.scores);
  CUDA_CHECK(cudaGetLastError());
  const std::size_t row_bytes = std::size_t(round_up(max_rows, 16));
  const bool global_tags = row_bytes > std::size_t(route_smem_avail);
  const std::size_t route_bytes = global_tags ? 0 : row_bytes;
  if (route_bytes > 0) ptx::configure_smem<level_route_kernel>(int(route_bytes));
  level_route_kernel<<<dim3(num_nodes, heads), k_root_threads, route_bytes, stream>>>(
      sc.scores, perm_in, global_tags ? sc.tags : nullptr, tokens, leaves, level, quant, perm_out, margin);
  CUDA_CHECK(cudaGetLastError());
}

void execute(const Call& call, cudaStream_t stream) {
  const LaunchPlan plan = validate_inputs(call);
  auto* base = static_cast<unsigned char*>(call.scratch);
  const Carve& c = plan.layout;
  const Scratch sc{reinterpret_cast<__nv_bfloat16*>(base + c.factor), reinterpret_cast<__nv_bfloat16*>(base + c.kp),
                   reinterpret_cast<float*>(base + c.norms), reinterpret_cast<float*>(base + c.directions),
                   reinterpret_cast<float*>(base + c.scores), reinterpret_cast<std::int32_t*>(base + c.aside),
                   c.has_tags ? (base + c.tags) : nullptr};
  launch_root(call, plan, sc, stream);
  static_assert(sizeof(float) == sizeof(std::int32_t));
  const int tokens = call.domain.video_tokens, heads = call.domain.heads, leaves = tokens / k_leaf;
  std::int32_t *perm_cur = call.key_perm, *perm_alt = reinterpret_cast<std::int32_t*>(sc.norms);
  for (int level = 1; level < int(plan.levels.size()); ++level) {
    const int rows = plan.levels[level].max_leaves * k_leaf;
    if (!call.teacher && rows > plan.node_limit) {
      launch_level_global(sc, perm_cur, perm_alt, call.margin, tokens, leaves, heads, level, rows, plan.route_smem_avail, plan.quant, stream);
      std::swap(perm_cur, perm_alt);
    } else {
      launch_level(sc, perm_cur, call.teacher, call.margin, tokens, leaves, heads, level, plan.levels[level], plan.quant, stream);
    }
  }
  const std::size_t perm_bytes = std::size_t(heads) * tokens * sizeof(std::int32_t);
  if (perm_cur != call.key_perm) CUDA_CHECK(cudaMemcpyAsync(call.key_perm, perm_cur, perm_bytes, cudaMemcpyDeviceToDevice, stream));
  if (call.query_perm != call.key_perm) CUDA_CHECK(cudaMemcpyAsync(call.query_perm, call.key_perm, perm_bytes, cudaMemcpyDeviceToDevice, stream));
}

int device_node_rows(int device, bool has_teacher) {
  if (device < -1) throw std::runtime_error("reblock_max_node_rows: invalid device " + std::to_string(device));
  return max_node_rows_for_smem(std::size_t(ptx::device_smem_per_block_optin(device)), has_teacher);
}

}

std::size_t reblock_bytes(int video_tokens, int heads) { return carve(video_tokens, heads).total; }
std::size_t reblock_bytes_for_cap(int video_tokens, int heads, int cap) { return carve(video_tokens, heads, cap).total; }
int reblock_max_node_rows_for_smem(std::size_t smem_optin_bytes, bool has_teacher) noexcept { return max_node_rows_for_smem(smem_optin_bytes, has_teacher); }
int reblock_max_node_rows(int device, bool has_teacher) { return device_node_rows(device, has_teacher); }
void reblock_probed(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch,
                    std::int32_t* query_permutation, std::int32_t* key_permutation, float* margin,
                    const std::int32_t* teacher, cudaStream_t stream, int max_node_rows_override) {
  execute({.src = src, .factor = factor, .domain = domain, .scratch = scratch, .query_perm = query_permutation,
           .key_perm = key_permutation, .margin = margin, .teacher = teacher, .cap_override = max_node_rows_override}, stream);
}
void reblock(const Source& src, const Domain& domain, const __nv_bfloat16* factor, void* scratch,
             std::int32_t* query_permutation, std::int32_t* key_permutation, cudaStream_t stream) {
  execute({.src = src, .factor = factor, .domain = domain, .scratch = scratch, .query_perm = query_permutation, .key_perm = key_permutation}, stream);
}
void reblock_chunked(const __nv_bfloat16* q_samples, const std::int8_t* k_int8, const float* k_scale,
                     const Domain& domain, void* scratch, std::int32_t* key_permutation, cudaStream_t stream) {
  execute({.chunked = true, .q_samples = q_samples, .k_int8 = k_int8, .k_scale = k_scale, .domain = domain,
           .scratch = scratch, .query_perm = key_permutation, .key_perm = key_permutation}, stream);
}

}
