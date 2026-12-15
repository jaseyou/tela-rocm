#include "core/check.h"
#include "core/math.h"
#include "kernels/conv/conv.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::conv {
namespace {

constexpr int block_threads = 256;
constexpr int vector_width = 8;
constexpr int rows_per_thread = 32;
constexpr int max_channels = block_threads * vector_width;
constexpr std::size_t alignment = 256;
constexpr float int8_max = 127.f;

struct Floats8 {
  float v[vector_width];
};

__device__ __forceinline__ Floats8 unpack(uint4 raw) {
  Floats8 out;
  const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __half22float2(pairs[i]);
    out.v[2 * i] = pair.x, out.v[2 * i + 1] = pair.y;
  }
  return out;
}

__device__ __forceinline__ Floats8 load(const __half* pixel, int vector, int channels) {
  if (channels % vector_width == 0) return unpack(reinterpret_cast<const uint4*>(pixel)[vector]);
  Floats8 out;
#pragma unroll
  for (int i = 0; i < vector_width; ++i) {
    const int channel = vector * vector_width + i;
    out.v[i] = channel < channels ? __half2float(pixel[channel]) : 0.f;
  }
  return out;
}

struct Affine {
  float mean[vector_width], scale[vector_width];
};

__device__ __forceinline__ Affine affine_of(const float2* stats, const __half* gamma, int groups, int channels, int vector) {
  const Floats8 g = unpack(reinterpret_cast<const uint4*>(gamma)[vector]);
  Affine out;
  const int per_group = channels / groups;
#pragma unroll
  for (int i = 0; i < vector_width; ++i) {
    const float2 s = stats[(vector * vector_width + i) / per_group];
    out.mean[i] = s.x, out.scale[i] = s.y * g.v[i];
  }
  return out;
}

__device__ __forceinline__ float silu_affine(float x, float mean, float scale, float beta) {
  const float y = fmaf(x - mean, scale, beta);
  return y / (1.f + expf(-y));
}

__device__ __forceinline__ void activate_all(const Affine& a, Floats8& v, const uint4& beta_raw) {
  const __half2* bp = reinterpret_cast<const __half2*>(&beta_raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 b = __half22float2(bp[i]);
    v.v[2 * i] = silu_affine(v.v[2 * i], a.mean[2 * i], a.scale[2 * i], b.x);
    v.v[2 * i + 1] = silu_affine(v.v[2 * i + 1], a.mean[2 * i + 1], a.scale[2 * i + 1], b.y);
  }
}

__device__ int reflect(int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; }

struct Job {
  int d, h, w, c, groups, channels;
  Pad pad;
};

__global__ void __launch_bounds__(block_threads)
partial_kernel(const uint4* __restrict__ x, int rows, int vectors, int groups, float2* __restrict__ partial) {
  __shared__ float mean_of[max_channels], m2_of[max_channels];
  const int chunks = gridDim.x, frame = blockIdx.y, step = block_threads / vectors, lane = threadIdx.x % vectors;
  const int first = blockIdx.x * step * rows_per_thread, last = min(first + step * rows_per_thread, rows);
  const int channels = vectors * vector_width;

  float mean[vector_width] = {}, m2[vector_width] = {};
  int count = 0;
  for (int r = first + threadIdx.x / vectors; r < last; r += step) {
    const float inverse = 1.f / ++count;
    const Floats8 v = unpack(x[(std::size_t(frame) * rows + r) * vectors + lane]);
    for (int i = 0; i < vector_width; ++i) {
      const float delta = v.v[i] - mean[i];
      mean[i] += delta * inverse;
      m2[i] += delta * (v.v[i] - mean[i]);
    }
  }
  for (int i = 0; i < vector_width; ++i) mean_of[threadIdx.x * vector_width + i] = mean[i], m2_of[threadIdx.x * vector_width + i] = m2[i];
  __syncthreads();

  const int chunk_rows = last - first;
  float channel_mean[max_channels / block_threads], channel_m2[max_channels / block_threads];
#pragma unroll
  for (int k = 0; k < max_channels / block_threads; ++k) {
    const int channel = threadIdx.x + k * block_threads;
    if (channel >= channels) continue;
    float n = 0.f, merged_mean = 0.f, merged_m2 = 0.f;
    for (int j = 0; j < step; ++j) {
      const float nb = j < chunk_rows ? float((chunk_rows - j + step - 1) / step) : 0.f;
      if (nb == 0.f) break;
      const int at = j * channels + channel;
      const float total = n + nb, delta = mean_of[at] - merged_mean;
      merged_mean += delta * (nb / total);
      merged_m2 += m2_of[at] + delta * delta * n * (nb / total);
      n = total;
    }
    channel_mean[k] = merged_mean, channel_m2[k] = merged_m2;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < max_channels / block_threads; ++k) {
    const int channel = threadIdx.x + k * block_threads;
    if (channel >= channels) continue;
    mean_of[channel] = channel_mean[k], m2_of[channel] = channel_m2[k];
  }
  __syncthreads();

  const int group = threadIdx.x, per_group = channels / groups;
  if (group < groups) {
    float merged_mean = mean_of[group * per_group], merged_m2 = m2_of[group * per_group];
    for (int k = 1; k < per_group; ++k) {
      const float delta = mean_of[group * per_group + k] - merged_mean;
      merged_mean += delta / (k + 1);
      merged_m2 += m2_of[group * per_group + k] + delta * delta * float(chunk_rows) * (float(k) / (k + 1));
    }
    partial[(std::size_t(frame) * chunks + blockIdx.x) * groups + group] = make_float2(merged_mean, merged_m2);
  }
}

__global__ void finalize_kernel(const float2* __restrict__ partial, int rows, int chunks, int chunk_rows, int groups,
                                int per_group, float eps, float2* __restrict__ stats) {
  __shared__ double mean_of[block_threads], m2_of[block_threads], n_of[block_threads];
  const int frame = blockIdx.x, slices = blockDim.x / groups, group = threadIdx.x % groups, slice = threadIdx.x / groups;
  double n = 0, mean = 0, m2 = 0;
  for (int k = slice; k < chunks; k += slices) {
    const float2 p = partial[(std::size_t(frame) * chunks + k) * groups + group];
    const double nb = double(min(chunk_rows, rows - k * chunk_rows)) * per_group, total = n + nb, delta = p.x - mean;
    mean += delta * nb / total;
    m2 += p.y + delta * delta * n * nb / total;
    n = total;
  }
  mean_of[threadIdx.x] = mean, m2_of[threadIdx.x] = m2, n_of[threadIdx.x] = n;
  __syncthreads();
  if (slice != 0) return;
  n = n_of[group], mean = mean_of[group], m2 = m2_of[group];
  for (int s = 1; s < slices; ++s) {
    const int at = s * groups + group;
    if (n_of[at] == 0) continue;
    const double total = n + n_of[at], delta = mean_of[at] - mean;
    mean += delta * n_of[at] / total;
    m2 += m2_of[at] + delta * delta * n * n_of[at] / total;
    n = total;
  }
  stats[frame * groups + group] = make_float2(float(mean), float(1.0 / sqrt(m2 / n + double(eps))));
}

__device__ __forceinline__ Floats8 hadamard(Floats8 v, int lane, int vectors) {
#pragma unroll
  for (int i = 0; i < vector_width; i += 2) {
    const float a = v.v[i], b = v.v[i + 1];
    v.v[i] = a + b, v.v[i + 1] = a - b;
  }
#pragma unroll
  for (int i = 0; i < vector_width; i += 4)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = v.v[i + j], b = v.v[i + j + 2];
      v.v[i + j] = a + b, v.v[i + j + 2] = a - b;
    }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = v.v[j], b = v.v[j + 4];
    v.v[j] = a + b, v.v[j + 4] = a - b;
  }
  const int rot_vecs = vectors < 32 ? vectors : 32;
  const int rot_lane = lane & (rot_vecs - 1);
  const unsigned submask = rot_vecs == 32 ? 0xffffffffu
                                          : (((1u << rot_vecs) - 1u) << ((threadIdx.x & 31) & ~(rot_vecs - 1)));
  for (int offset = 1; offset < rot_vecs; offset <<= 1) {
    const bool is_upper = (rot_lane & offset) != 0;
#pragma unroll
    for (int i = 0; i < vector_width; ++i) {
      const float peer = __shfl_xor_sync(submask, v.v[i], offset);
      v.v[i] = is_upper ? (peer - v.v[i]) : (v.v[i] + peer);
    }
  }
  const float inv_sqrt = rsqrtf(float(rot_vecs * vector_width));
#pragma unroll
  for (int i = 0; i < vector_width; ++i) v.v[i] *= inv_sqrt;
  return v;
}

template <bool is_rot, int row_stride = 1>
__global__ void __launch_bounds__(block_threads, 4)
magnitude_kernel(Job job, const __half* __restrict__ x, const float2* __restrict__ stats, const __half* __restrict__ gamma,
                 const __half* __restrict__ beta, unsigned* __restrict__ amax) {
  __shared__ float warp_peak[block_threads / 32];
  extern __shared__ uint4 beta_bank[];  // one vector-wide beta per lane, allocated only when stats != nullptr
  const int rows = job.h * job.w, frame = blockIdx.y, vectors = (job.c + vector_width - 1) / vector_width;
  const int step = block_threads / vectors, lane = threadIdx.x % vectors;
  const int first = blockIdx.x * step * rows_per_thread * row_stride;
  const int last = min(first + step * rows_per_thread * row_stride, rows);
  Affine a;
  if (stats) {
    if (threadIdx.x < vectors) beta_bank[threadIdx.x] = reinterpret_cast<const uint4*>(beta)[threadIdx.x];
    a = affine_of(stats + std::size_t(frame) * job.groups, gamma, job.groups, job.c, lane);
  }
  __syncthreads();

  float peak = 0.f;
  for (int r = first + (threadIdx.x / vectors) * row_stride; r < last; r += step * row_stride) {
    Floats8 v = load(x + (std::size_t(frame) * rows + r) * job.c, lane, job.c);
    if (stats) activate_all(a, v, beta_bank[lane]);
    if constexpr (is_rot) v = hadamard(v, lane, vectors);
#pragma unroll
    for (int i = 0; i < vector_width; ++i) peak = fmaxf(peak, fabsf(v.v[i]));
  }
  for (int offset = 16; offset > 0; offset /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
  if (threadIdx.x % 32 == 0) warp_peak[threadIdx.x / 32] = peak;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < block_threads / 32; ++i) peak = fmaxf(peak, warp_peak[i]);
    if constexpr (row_stride > 1) peak *= 1.08f;
    atomicMax(&amax[frame / job.d], __float_as_uint(peak));
  }
}

__device__ __forceinline__ uint4 pack_half(const Floats8& v) {
  uint4 raw;
  __half2* pairs = reinterpret_cast<__half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2half2_rn(v.v[2 * i], v.v[2 * i + 1]);
  return raw;
}

__device__ __forceinline__ uint2 pack_int8(const Floats8& v, float inverse) {
  unsigned word[2] = {0, 0};
#pragma unroll
  for (int i = 0; i < vector_width; ++i) {
    const int code = __float2int_rn(fminf(fmaxf(v.v[i] * inverse, -int8_max), int8_max));
    word[i / 4] |= unsigned(code & 0xff) << (8 * (i % 4));
  }
  return make_uint2(word[0], word[1]);
}

template <bool is_int8, bool is_rot>
__global__ void __launch_bounds__(block_threads)
write_kernel(Job job, const __half* __restrict__ x, const float2* __restrict__ stats, const __half* __restrict__ gamma,
             const __half* __restrict__ beta, const unsigned* __restrict__ amax, float* __restrict__ scale, void* __restrict__ out) {
  const int frames_out = job.d + job.pad.front, frame_out = blockIdx.y, item = frame_out / frames_out;
  const int t = frame_out % frames_out - job.pad.front;
  const int h_out = job.h + job.pad.top + job.pad.bottom, w_out = job.w + job.pad.left + job.pad.right;
  const int rows_out = h_out * w_out, vectors = job.channels / vector_width;
  const int step = block_threads / vectors, lane = threadIdx.x % vectors;
  const int first = blockIdx.x * step * rows_per_thread, last = min(first + step * rows_per_thread, rows_out);
  const bool is_real = t >= 0 && lane * vector_width < job.c;

  float inverse = 0.f;
  if constexpr (is_int8) {
    const float item_scale = __uint_as_float(amax[item]) / int8_max;
    inverse = item_scale > 0.f ? 1.f / item_scale : 0.f;
    if (frame_out % frames_out == 0 && blockIdx.x == 0 && threadIdx.x == 0) scale[item] = item_scale;
  }
  const int frame = item * job.d + t;
  Affine a;
  uint4 beta_raw{};
  if (is_real && stats) {
    a = affine_of(stats + std::size_t(frame) * job.groups, gamma, job.groups, job.c, lane);
    beta_raw = reinterpret_cast<const uint4*>(beta)[lane];
  }

  for (int row = first + threadIdx.x / vectors; row < last; row += step) {
    Floats8 v = {};
    if (is_real) {
      const int y0 = row / w_out, x0 = row - y0 * w_out;
      const int y = reflect(y0 - job.pad.top, job.h), xx = reflect(x0 - job.pad.left, job.w);
      v = load(x + ((std::size_t(frame) * job.h + y) * job.w + xx) * job.c, lane, job.c);
      if (stats) activate_all(a, v, beta_raw);
      if constexpr (is_rot) v = hadamard(v, lane, vectors);
    }
    const std::size_t at = (std::size_t(frame_out) * rows_out + row) * vectors + lane;
    if constexpr (is_int8)
      reinterpret_cast<uint2*>(out)[at] = pack_int8(v, inverse);
    else
      reinterpret_cast<uint4*>(out)[at] = pack_half(v);
  }
}

[[noreturn]] void unknown(Path path) {
  throw std::runtime_error("conv: no prepare kernels for path " + std::to_string(int(path)));
}

void require(bool is_ok, const char* message) { TELA_CHECK(is_ok, std::string("conv: ") + message); }

void require_aligned(const void* pointer, const char* name) {
  require(reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0, (std::string(name) + " needs a 16-byte aligned pointer").c_str());
}

int vectors_of(int channels) {
  require(channels > 0, "channels must be positive");
  const int vectors = div_up(channels, vector_width);
  require(block_threads % vectors == 0, "a row of channels must be 1, 2, 4, ... 256 vectors of 8 wide");
  return vectors;
}

struct Chunks {
  int rows, vectors, chunk_rows, count;
};

Chunks chunks_of(Shape x, int groups) {
  require(x.n > 0 && x.d > 0 && x.h > 0 && x.w > 0, "shape must be positive");
  require(x.c % vector_width == 0 && groups > 0 && groups <= block_threads && x.c % groups == 0,
          "group norm needs channels a multiple of 8 and of the groups");
  require(std::int64_t(x.n) * x.d <= 65535, "n * d frames must be at most 65535");
  const int vectors = vectors_of(x.c), rows = x.h * x.w, chunk_rows = block_threads / vectors * rows_per_thread;
  return {rows, vectors, chunk_rows, div_up(rows, chunk_rows)};
}

Shape padded(Shape x, Pad pad, int channels) {
  return {x.n, x.d + pad.front, x.h + pad.top + pad.bottom, x.w + pad.left + pad.right, channels};
}

constexpr bool is_int8_format(Format format) { return format == Format::int8 || format == Format::int8_rot; }

std::size_t codes_bytes(Format format, Shape x, Pad pad, int channels) {
  const Shape y = padded(x, pad, channels);
  return round_up(std::size_t(y.n) * y.d * y.h * y.w * y.c * (format == Format::fp16 ? sizeof(__half) : sizeof(std::int8_t)), alignment);
}

}

std::size_t stats_bytes(Shape x, int groups) {
  const Chunks chunks = chunks_of(x, groups);
  const std::size_t frames = std::size_t(x.n) * x.d;
  return round_up(frames * groups * 2 * sizeof(float), alignment) + frames * chunks.count * groups * 2 * sizeof(float);
}

void stats(Path path, const __half* x, Shape shape, int groups, float eps, float* out, cudaStream_t stream) {
  const Chunks chunks = chunks_of(shape, groups);
  require_aligned(x, "x");
  require_aligned(out, "out");
  const std::size_t frames = std::size_t(shape.n) * shape.d;
  float2* partial = reinterpret_cast<float2*>(out + round_up(frames * groups * 2 * sizeof(float), alignment) / sizeof(float));
  switch (path) {
    case Path::base:
    case Path::fast: {
      partial_kernel<<<dim3(chunks.count, unsigned(frames)), block_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), chunks.rows, chunks.vectors, groups, partial);
      CUDA_CHECK(cudaGetLastError());
      const int slices = block_threads / groups;
      finalize_kernel<<<unsigned(frames), groups * slices, 0, stream>>>(partial, chunks.rows, chunks.count, chunks.chunk_rows,
                                                                        groups, shape.c / groups, eps, reinterpret_cast<float2*>(out));
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  unknown(path);
}

std::size_t prepared_bytes(Format format, Shape x, Pad pad, int channels) {
  const std::size_t scales = is_int8_format(format) ? 2 * std::size_t(x.n) * sizeof(float) : 0;
  return codes_bytes(format, x, pad, channels) + scales;
}

Input prepare(Path path, Format format, const __half* x, Shape shape, const float* stats, const __half* gamma,
              const __half* beta, int groups, Pad pad, int channels, void* memory, cudaStream_t stream) {
  const int vectors_in = vectors_of(shape.c), vectors_out = vectors_of(channels);
  require(channels % vector_width == 0 && channels >= shape.c, "channels must be a multiple of 8 and at least the input's");
  require(vectors_in <= vectors_out, "channels must cover the input's");
  require(pad.front >= 0 && pad.top >= 0 && pad.bottom >= 0 && pad.left >= 0 && pad.right >= 0, "padding must not be negative");
  require(pad.top < shape.h && pad.bottom < shape.h && pad.left < shape.w && pad.right < shape.w,
          "reflect padding must be smaller than the input");
  require(shape.n > 0 && shape.d > 0 && std::int64_t(shape.n) * (shape.d + pad.front) <= 65535, "n * (d + front) frames must be at most 65535");
  if (stats) {
    require(shape.c % vector_width == 0 && groups > 0 && shape.c % groups == 0, "group norm needs channels a multiple of 8 and of the groups");
    require(gamma && beta, "a normalised input needs gamma and beta");
    require_aligned(gamma, "gamma");
    require_aligned(beta, "beta");
  }
  if (format == Format::int8_rot) {
    const bool ok = (channels >= 16 && channels <= 256 && (channels & (channels - 1)) == 0) ||
                    (channels > 256 && channels % 256 == 0);
    require(channels == shape.c && ok,
            "int8_rot requires power-of-2 channels in [16, 256] or a multiple of 256 with no channel padding");
  }
  require_aligned(x, "x");
  require_aligned(memory, "memory");

  const Job job{shape.d, shape.h, shape.w, shape.c, groups, channels, pad};
  const Shape out = padded(shape, pad, channels);
  const int rows = shape.h * shape.w, rows_out = out.h * out.w;
  const float2* statistics = reinterpret_cast<const float2*>(stats);
  const std::size_t bytes = codes_bytes(format, shape, pad, channels);
  const bool is_int8 = is_int8_format(format), is_rot = format == Format::int8_rot;
  float* scale = is_int8 ? reinterpret_cast<float*>(static_cast<char*>(memory) + bytes) : nullptr;
  unsigned* amax = is_int8 ? reinterpret_cast<unsigned*>(scale + shape.n) : nullptr;
  switch (path) {
    case Path::base:
    case Path::fast: {
      if (is_int8) {
        const int step = block_threads / vectors_in;
        const std::size_t beta_bytes = statistics ? std::size_t(vectors_in) * sizeof(uint4) : 0;
        CUDA_CHECK(cudaMemsetAsync(amax, 0, std::size_t(shape.n) * sizeof(float), stream));
        if (path == Path::fast && rows >= 4096) {
          const dim3 mgrid(div_up(rows, step * rows_per_thread * 4), unsigned(std::size_t(shape.n) * shape.d));
          if (is_rot)
            magnitude_kernel<true, 4><<<mgrid, block_threads, beta_bytes, stream>>>(job, x, statistics, gamma, beta, amax);
          else
            magnitude_kernel<false, 4><<<mgrid, block_threads, beta_bytes, stream>>>(job, x, statistics, gamma, beta, amax);
        } else {
          const dim3 mgrid(div_up(rows, step * rows_per_thread), unsigned(std::size_t(shape.n) * shape.d));
          if (is_rot)
            magnitude_kernel<true, 1><<<mgrid, block_threads, beta_bytes, stream>>>(job, x, statistics, gamma, beta, amax);
          else
            magnitude_kernel<false, 1><<<mgrid, block_threads, beta_bytes, stream>>>(job, x, statistics, gamma, beta, amax);
        }
        CUDA_CHECK(cudaGetLastError());
      }
      const dim3 grid(div_up(rows_out, block_threads / vectors_out * rows_per_thread), unsigned(std::size_t(out.n) * out.d));
      if (is_rot)
        write_kernel<true, true><<<grid, block_threads, 0, stream>>>(job, x, statistics, gamma, beta, amax, scale, memory);
      else if (is_int8)
        write_kernel<true, false><<<grid, block_threads, 0, stream>>>(job, x, statistics, gamma, beta, amax, scale, memory);
      else
        write_kernel<false, false><<<grid, block_threads, 0, stream>>>(job, x, statistics, gamma, beta, nullptr, nullptr, memory);
      CUDA_CHECK(cudaGetLastError());
      return {memory, scale, out};
    }
  }
  unknown(path);
}

}
