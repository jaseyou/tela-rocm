#include "kernels/attn/spark/reblock_project.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::attn {
namespace {

constexpr int k_leaf = tile;
constexpr int k_gram_threads = 1024;
constexpr int k_gram_stride = head_dim + 1;
#ifdef TELA_ROCM
constexpr int k_gram_tri_elems = head_dim * (head_dim + 1) / 2;
__device__ __forceinline__ int gram_tri_idx(int r, int c) { return ((r * (r + 1)) >> 1) + c; }
#endif
constexpr int k_project_warps = 7;
constexpr int k_project_threads = k_project_warps * 32;
constexpr int k_project_rows = k_project_warps * 16;
constexpr int k_project_pad = 8;
constexpr int k_project_tri_blocks = (head_dim / 16) * (head_dim / 16 + 1) / 2;
constexpr int k_project_chunks = 4;

std::pair<std::uint64_t, std::uint64_t> hilbert_distance(std::array<std::uint64_t, 3> v, int bits) {
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1) {
    const std::uint64_t mask = q - 1;
    for (int axis = 0; axis < 3; ++axis) {
      if (v[axis] & q) {
        v[0] ^= mask;
      } else {
        const std::uint64_t exchange = (v[0] ^ v[axis]) & mask;
        v[0] ^= exchange;
        v[axis] ^= exchange;
      }
    }
  }
  v[1] ^= v[0];
  v[2] ^= v[1];
  std::uint64_t exchange = 0;
  for (std::uint64_t q = std::uint64_t(1) << (bits - 1); q > 1; q >>= 1)
    if (v[2] & q) exchange ^= q - 1;
  for (auto& x : v) x ^= exchange;
  std::uint64_t hi = 0, lo = 0;
  for (int bit = bits - 1; bit >= 0; --bit) {
    for (int axis = 0; axis < 3; ++axis) {
      hi = (hi << 1) | (lo >> 63);
      lo = (lo << 1) | ((v[axis] >> bit) & std::uint64_t(1));
    }
  }
  return {hi, lo};
}

__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <bool from_samples>
__global__ void __launch_bounds__(k_gram_threads)
    factor_kernel(const Source src, const __nv_bfloat16* q_samples, const Domain domain, __nv_bfloat16* factor) {
  extern __shared__ __align__(16) float smem[];
  float* m = smem;
#ifdef TELA_ROCM
  float* batch = smem + k_gram_tri_elems;
#else
  float* batch = smem + head_dim * k_gram_stride;
#endif
  float* mean = batch + 32 * head_dim;
  __shared__ float ridge, diagonal;
  const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int count = domain.video_tokens / k_leaf;
  const int i = threadIdx.x >> 3, group = threadIdx.x & 7;
  float sum_col = 0.f;
#ifdef TELA_ROCM
  for (int idx = threadIdx.x; idx < k_gram_tri_elems; idx += k_gram_threads) m[idx] = 0.f;
  __syncthreads();
#else
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter)
#pragma unroll
    for (int e = 0; e < 4; ++e) m[i * k_gram_stride + quarter * 32 + group * 4 + e] = 0.f;
#endif
  for (int first = 0; first < count; first += 32) {
    if (first + warp < count) {
      float x[4];
      if constexpr (from_samples) {
        unpack_bf16x4(
            *reinterpret_cast<const uint2*>(q_samples + (std::size_t(first + warp) * domain.heads + h) * head_dim + 4 * lane),
            x);
      } else {
        load_head_row(src.q, src.q_norm, src, domain.rows[domain.samples[first + warp]], h, lane, x);
      }
      for (int k = 0; k < 4; ++k) batch[warp * head_dim + 4 * lane + k] = round_bf16(x[k]);
    }
    __syncthreads();
    const int n_rows = min(32, count - first);
    if (threadIdx.x < head_dim) {
      for (int r = 0; r < n_rows; ++r) sum_col += batch[r * head_dim + threadIdx.x];
    }
    for (int quarter = 0; quarter < 4; ++quarter) {
      const int j0 = quarter * 32 + group * 4;
#ifdef TELA_ROCM
      if (j0 > i) continue;
#endif
      float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
      for (int r = 0; r < n_rows; ++r) {
        const float xi = batch[r * head_dim + i];
        const float4 xj = *reinterpret_cast<const float4*>(&batch[r * head_dim + j0]);
        p0 = fmaf(xi, xj.x, p0);
        p1 = fmaf(xi, xj.y, p1);
        p2 = fmaf(xi, xj.z, p2);
        p3 = fmaf(xi, xj.w, p3);
      }
#ifdef TELA_ROCM
      const int base = gram_tri_idx(i, j0);
      m[base] += p0;
      if (j0 + 1 <= i) m[base + 1] += p1;
      if (j0 + 2 <= i) m[base + 2] += p2;
      if (j0 + 3 <= i) m[base + 3] += p3;
#else
      float* dst = m + i * k_gram_stride + j0;
      dst[0] += p0;
      dst[1] += p1;
      dst[2] += p2;
      dst[3] += p3;
#endif
    }
    __syncthreads();
  }
  const float inv_count = 1.f / float(count);
  if (threadIdx.x < head_dim) mean[threadIdx.x] = sum_col * inv_count;
  __syncthreads();
  const float mi = mean[i];
#ifdef TELA_ROCM
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
    const int col = quarter * 32 + group * 4;
    if (col > i) continue;
    const int base = gram_tri_idx(i, col);
    const float4 mj = *reinterpret_cast<const float4*>(mean + col);
    m[base] = fmaf(-mi, mj.x, m[base] * inv_count);
    if (col + 1 <= i) m[base + 1] = fmaf(-mi, mj.y, m[base + 1] * inv_count);
    if (col + 2 <= i) m[base + 2] = fmaf(-mi, mj.z, m[base + 2] * inv_count);
    if (col + 3 <= i) m[base + 3] = fmaf(-mi, mj.w, m[base + 3] * inv_count);
  }
  __syncthreads();
  if (threadIdx.x < head_dim) {
    const int d = gram_tri_idx(threadIdx.x, threadIdx.x);
    m[d] = fmaxf(m[d], 0.f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float trace = 0.f;
    for (int k = 0; k < head_dim; ++k) trace += m[gram_tri_idx(k, k)];
    ridge = fmaxf(1e-3f * (trace / float(head_dim)), 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x < head_dim) m[gram_tri_idx(threadIdx.x, threadIdx.x)] += ridge;
  const int row = threadIdx.x;
  for (int j = 0; j < head_dim; ++j) {
    float s = 0.f;
    if (row >= j && row < head_dim) {
      float dot = 0.f;
      for (int k = 0; k < j; ++k) dot = fmaf(m[gram_tri_idx(row, k)], m[gram_tri_idx(j, k)], dot);
      s = m[gram_tri_idx(row, j)] - dot;
      if (row == j) diagonal = sqrtf(fmaxf(s, 1e-12f));
    }
    __syncthreads();
    if (row > j && row < head_dim) m[gram_tri_idx(row, j)] = __fdiv_rn(s, diagonal);
    if (row == j) m[gram_tri_idx(j, j)] = diagonal;
    __syncthreads();
  }
  if (row < head_dim)
    for (int j = 0; j < head_dim; j += 2) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(j <= row ? m[gram_tri_idx(row, j)] : 0.f,
                                                        j + 1 <= row ? m[gram_tri_idx(row, j + 1)] : 0.f);
      *reinterpret_cast<__nv_bfloat162*>(&factor[(std::size_t(h) * head_dim + row) * head_dim + j]) = pair;
    }
#else
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
    const int col = quarter * 32 + group * 4;
    float* dst = m + i * k_gram_stride + col;
    const float4 mj = *reinterpret_cast<const float4*>(mean + col);
    dst[0] = fmaf(-mi, mj.x, dst[0] * inv_count);
    dst[1] = fmaf(-mi, mj.y, dst[1] * inv_count);
    dst[2] = fmaf(-mi, mj.z, dst[2] * inv_count);
    dst[3] = fmaf(-mi, mj.w, dst[3] * inv_count);
  }
  __syncthreads();
  if (threadIdx.x < head_dim)
    m[threadIdx.x * k_gram_stride + threadIdx.x] = fmaxf(m[threadIdx.x * k_gram_stride + threadIdx.x], 0.f);
  __syncthreads();
  if (threadIdx.x == 0) {
    float trace = 0.f;
    for (int k = 0; k < head_dim; ++k) trace += m[k * k_gram_stride + k];
    ridge = fmaxf(1e-3f * (trace / float(head_dim)), 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x < head_dim) m[threadIdx.x * k_gram_stride + threadIdx.x] += ridge;
  const int row = threadIdx.x;
  for (int j = 0; j < head_dim; ++j) {
    float s = 0.f;
    if (row >= j && row < head_dim) {
      float dot = 0.f;
      for (int k = 0; k < j; ++k) dot = fmaf(m[row * k_gram_stride + k], m[j * k_gram_stride + k], dot);
      s = m[row * k_gram_stride + j] - dot;
      if (row == j) diagonal = sqrtf(fmaxf(s, 1e-12f));
    }
    __syncthreads();
    if (row > j && row < head_dim) m[row * k_gram_stride + j] = __fdiv_rn(s, diagonal);
    if (row == j) m[j * k_gram_stride + j] = diagonal;
    __syncthreads();
  }
  if (row < head_dim)
    for (int j = 0; j < head_dim; j += 2) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(j <= row ? m[row * k_gram_stride + j] : 0.f,
                                                        j + 1 <= row ? m[row * k_gram_stride + j + 1] : 0.f);
      *reinterpret_cast<__nv_bfloat162*>(&factor[(std::size_t(h) * head_dim + row) * head_dim + j]) = pair;
    }
#endif
}

template <bool from_int8>
__global__ void __launch_bounds__(k_project_threads, 2)
    project_kernel(const Source src, const std::int8_t* k_int8, const float* k_scale, const Domain domain,
                   const __nv_bfloat16* factor, __nv_bfloat16* kp, float* norms, int h0) {
  extern __shared__ __align__(16) unsigned char raw[];
  using TriBlock = __nv_bfloat16[16 * 16];
  using Row = __nv_bfloat16[head_dim + k_project_pad];
  TriBlock* l_tri = reinterpret_cast<TriBlock*>(raw);
  Row* a = reinterpret_cast<Row*>(l_tri + k_project_tri_blocks);
  const int h = h0 + blockIdx.x, tile_blk = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = domain.video_tokens;
  const uint4* source = reinterpret_cast<const uint4*>(factor + std::size_t(h) * head_dim * head_dim);
  for (int index = threadIdx.x; index < head_dim * head_dim / 8; index += k_project_threads) {
    const int row = index >> 4, col8 = index & 15;
    const int ks = row >> 4, pair = col8 >> 1;
    if (pair <= ks) {
      const int blk = (ks * (ks + 1)) / 2 + pair;
      *reinterpret_cast<uint4*>(&l_tri[blk][(row & 15) * 16 + (col8 & 1) * 8]) = source[index];
    }
  }
  __syncthreads();
  const int g = lane >> 2, t = lane & 3;
  for (int chunk = 0; chunk < k_project_chunks; ++chunk) {
    const int base_row = (tile_blk * k_project_chunks + chunk) * k_project_rows;
    if (base_row >= n) break;
    const int first = base_row + warp * 16;
    for (int r = 0; r < 16; ++r) {
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if (first + r < n) {
        const int e = domain.rows[first + r];
        if constexpr (from_int8) {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(k_int8 + (std::size_t(e) * domain.heads + h) * head_dim + 4 * lane);
          const float sc = k_scale[std::size_t(e) * domain.heads + h];
          x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
          x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
          x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
          x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
        } else {
          load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        }
      }
      const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
      *reinterpret_cast<uint2*>(&a[warp * 16 + r][4 * lane]) =
          make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    }
    __syncwarp();
    float c[16][4] = {};
    for (int ks = 0; ks < head_dim / 16; ++ks) {
      std::uint32_t af[4];
      ptx::ldsm4(af, ptx::to_smem(&a[warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][ks * 16 + (lane >> 4) * 8]));
      const int blk_base = (ks * (ks + 1)) / 2;
#pragma unroll
      for (int pair = 0; pair <= ks; ++pair) {
        std::uint32_t bf[4];
        ptx::ldsm4_t(bf, ptx::to_smem(&l_tri[blk_base + pair][((lane & 7) + ((lane >> 3) & 1) * 8) * 16 + (lane >> 4) * 8]));
        ptx::mma_bf16(c[2 * pair], af, bf[0], bf[1]);
        ptx::mma_bf16(c[2 * pair + 1], af, bf[2], bf[3]);
      }
    }
    __syncwarp();
    float top = 0.f, bottom = 0.f;
#pragma unroll
    for (int tile_i = 0; tile_i < 16; ++tile_i) {
      const __nv_bfloat162 up = __floats2bfloat162_rn(c[tile_i][0], c[tile_i][1]),
                           down = __floats2bfloat162_rn(c[tile_i][2], c[tile_i][3]);
      *reinterpret_cast<__nv_bfloat162*>(&a[warp * 16 + g][tile_i * 8 + 2 * t]) = up;
      *reinterpret_cast<__nv_bfloat162*>(&a[warp * 16 + g + 8][tile_i * 8 + 2 * t]) = down;
      top += __low2float(up) * __low2float(up) + __high2float(up) * __high2float(up);
      bottom += __low2float(down) * __low2float(down) + __high2float(down) * __high2float(down);
    }
    top += __shfl_xor_sync(0xffffffffu, top, 1), bottom += __shfl_xor_sync(0xffffffffu, bottom, 1);
    top += __shfl_xor_sync(0xffffffffu, top, 2), bottom += __shfl_xor_sync(0xffffffffu, bottom, 2);
    if (t == 0) {
      if (first + g < n) norms[std::size_t(h) * n + first + g] = top;
      if (first + g + 8 < n) norms[std::size_t(h) * n + first + g + 8] = bottom;
    }
    __syncwarp();
    for (int r = 0; r < 16; ++r)
      if (first + r < n)
        *reinterpret_cast<uint2*>(&kp[(std::size_t(h) * n + first + r) * head_dim + 4 * lane]) =
            *reinterpret_cast<const uint2*>(&a[warp * 16 + r][4 * lane]);
    __syncwarp();
  }
}

}

std::vector<std::int32_t> hilbert_samples(std::array<int, 3> grid) {
  if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0)
    throw std::runtime_error("hilbert_samples: grid dimensions must be positive");
  const std::int64_t n01 = std::int64_t(grid[0]) * grid[1];
  if (n01 > std::numeric_limits<std::int32_t>::max() ||
      n01 > std::numeric_limits<std::int32_t>::max() / grid[2])
    throw std::runtime_error("hilbert_samples: grid volume exceeds int32 range");
  const std::int64_t n = n01 * grid[2];
  const int count = int(n / k_leaf);
  int bits = 1;
  const int max_dim = *std::max_element(grid.begin(), grid.end());
  while ((std::int64_t(1) << bits) < max_dim) ++bits;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> distance(static_cast<std::size_t>(n));
  const std::int64_t stride0 = std::int64_t(grid[1]) * grid[2];
  for (std::int64_t i = 0; i < n; ++i) {
    distance[std::size_t(i)] = hilbert_distance(
        {std::uint64_t(i / stride0), std::uint64_t((i / grid[2]) % grid[1]), std::uint64_t(i % grid[2])}, bits);
  }
  std::vector<std::int32_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::int32_t a, std::int32_t b) { return distance[std::size_t(a)] < distance[std::size_t(b)]; });
  std::vector<std::int32_t> samples(static_cast<std::size_t>(count));
  for (int c = 0; c < count; ++c) {
    const std::int64_t idx =
        std::min<std::int64_t>(std::int64_t(std::floor((double(c) + 0.5) * double(n) / double(count))), n - 1);
    samples[std::size_t(c)] = order[std::size_t(idx)];
  }
  return samples;
}

void fit_factor(const Source& src, const Domain& domain, __nv_bfloat16* factor, cudaStream_t stream) {
  if (domain.video_tokens < k_spark_min_sparse_rows)
    throw std::runtime_error("fit_factor: " + std::to_string(domain.video_tokens) +
                             " video rows are fewer than the minimum " + std::to_string(k_spark_min_sparse_rows));
  if (domain.heads < 1 || domain.heads > 65535 || !domain.rows || !domain.samples || !factor)
    throw std::runtime_error("fit_factor: invalid heads or null tables/output");
  if (src.input == Input::centred)
    throw std::runtime_error("fit_factor: Input::centred is not supported");
  const std::size_t bytes = detail::factor_smem_bytes();
  if (std::size_t(ptx::device_smem_per_block_optin()) < bytes)
    throw std::runtime_error("fit_factor: device opt-in shared memory smaller than factor kernel requirement");
  ptx::configure_smem<factor_kernel<false>>(int(bytes));
  factor_kernel<false><<<domain.heads, k_gram_threads, bytes, stream>>>(src, nullptr, domain, factor);
  CUDA_CHECK(cudaGetLastError());
}

namespace detail {

std::size_t factor_smem_bytes() noexcept {
#ifdef TELA_ROCM
  return (k_gram_tri_elems + 32 * head_dim + head_dim) * sizeof(float);
#else
  return (head_dim * k_gram_stride + 32 * head_dim + head_dim) * sizeof(float);
#endif
}

std::size_t project_smem_bytes() noexcept {
  return k_project_tri_blocks * 16 * 16 * sizeof(__nv_bfloat16) +
         k_project_rows * (head_dim + k_project_pad) * sizeof(__nv_bfloat16);
}

void launch_factor_samples(const __nv_bfloat16* q_samples, const Domain& domain, __nv_bfloat16* factor,
                           cudaStream_t stream) {
  const std::size_t bytes = factor_smem_bytes();
  ptx::configure_smem<factor_kernel<true>>(int(bytes));
  factor_kernel<true><<<domain.heads, k_gram_threads, bytes, stream>>>(Source{}, q_samples, domain, factor);
  CUDA_CHECK(cudaGetLastError());
}

void launch_project(bool chunked, const Source& src, const std::int8_t* k_int8, const float* k_scale,
                    const Domain& domain, const __nv_bfloat16* factor, __nv_bfloat16* kp, float* norms,
                    cudaStream_t stream) {
  const std::size_t bytes = project_smem_bytes();
  const dim3 grid(domain.heads, div_up(domain.video_tokens, k_project_rows * k_project_chunks));
  if (chunked) {
    ptx::configure_smem<project_kernel<true>>(int(bytes));
    project_kernel<true><<<grid, k_project_threads, bytes, stream>>>(src, k_int8, k_scale, domain, factor, kp, norms, 0);
  } else {
    ptx::configure_smem<project_kernel<false>>(int(bytes));
    project_kernel<false><<<grid, k_project_threads, bytes, stream>>>(src, k_int8, k_scale, domain, factor, kp, norms, 0);
  }
  CUDA_CHECK(cudaGetLastError());
}

}

}
