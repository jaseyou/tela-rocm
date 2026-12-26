#include "models/h3/kernels/latent_upscaler_kernels.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::model::latent_upscaler {
namespace {

constexpr int k_threads = 256;

__global__ void renorm_video_to_ndhwc_kernel(const float* __restrict__ src, const float* __restrict__ mean,
                                             const float* __restrict__ std_dev, __nv_bfloat16* __restrict__ dst,
                                             std::size_t total, std::size_t thw, int c_in, int c_padded) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % std::size_t(c_padded));
  if (c >= c_in) {
    dst[idx] = from_f32<__nv_bfloat16>(0.0f);
    return;
  }
  const std::size_t pix = idx / std::size_t(c_padded);
  const float val = (src[std::size_t(c) * thw + pix] - __ldg(&mean[c])) / __ldg(&std_dev[c]);
  dst[idx] = from_f32<__nv_bfloat16>(val);
}

__global__ void unrenorm_ndhwc_to_video_kernel(const __nv_bfloat16* __restrict__ src, const float* __restrict__ mean,
                                               const float* __restrict__ std_dev, float* __restrict__ dst,
                                               std::size_t total, std::size_t thw, int c_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx / thw);
  const std::size_t pix = idx - std::size_t(c) * thw;
  const float y = to_f32(src[pix * std::size_t(c_out) + std::size_t(c)]);
  dst[idx] = fmaf(y, __ldg(&std_dev[c]), __ldg(&mean[c]));
}

__global__ void temporal_dwconv_vec8_kernel(const uint4* __restrict__ src, const float* __restrict__ weight,
                                            const float* __restrict__ bias, uint4* __restrict__ dst, int frames_in,
                                            int frames_out, int t_offset, int hw, int c_vec8, int kt) {
  const std::size_t frame_vecs = std::size_t(hw) * c_vec8;
  const std::size_t total = std::size_t(frames_out) * frame_vecs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int to = int(idx / frame_vecs);
  const std::size_t rem = idx - std::size_t(to) * frame_vecs;
  const int c_v = int(rem % std::size_t(c_vec8));
  const int c0 = c_v << 3;
  const int radius = kt >> 1;
  const int tc = to + t_offset;

  float acc[8];
  if (bias != nullptr) {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = __ldg(&bias[c0 + k]);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
  }

  for (int dt = 0; dt < kt; ++dt) {
    const int ti = tc + dt - radius;
    if (ti < 0 || ti >= frames_in) continue;
    float v[8];
    kernels::unpack_bf16x8(src[std::size_t(ti) * frame_vecs + rem], v);
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = fmaf(v[k], __ldg(&weight[(c0 + k) * kt + dt]), acc[k]);
  }
  dst[idx] = kernels::pack_bf16x8(acc);
}

__global__ void temporal_dwconv_scalar_kernel(const __nv_bfloat16* __restrict__ src, const float* __restrict__ weight,
                                              const float* __restrict__ bias, __nv_bfloat16* __restrict__ dst,
                                              int frames_in, int frames_out, int t_offset, int hw, int channels,
                                              int kt) {
  const std::size_t frame_elems = std::size_t(hw) * channels;
  const std::size_t total = std::size_t(frames_out) * frame_elems;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int to = int(idx / frame_elems);
  const std::size_t rem = idx - std::size_t(to) * frame_elems;
  const int c = int(rem % std::size_t(channels));
  const int radius = kt >> 1;
  const int tc = to + t_offset;

  float acc = (bias != nullptr) ? __ldg(&bias[c]) : 0.0f;
  for (int dt = 0; dt < kt; ++dt) {
    const int ti = tc + dt - radius;
    if (ti < 0 || ti >= frames_in) continue;
    acc = fmaf(to_f32(src[std::size_t(ti) * frame_elems + rem]), __ldg(&weight[c * kt + dt]), acc);
  }
  dst[idx] = from_f32<__nv_bfloat16>(acc);
}

__global__ void spatial_dwconv3x3_silu_vec8_kernel(const uint4* __restrict__ src, const float* __restrict__ weight,
                                                   const float* __restrict__ bias, uint4* __restrict__ dst, int frames,
                                                   int h, int w, int c_vec8) {
  const std::size_t frame_vecs = std::size_t(h) * w * c_vec8;
  const std::size_t total = std::size_t(frames) * frame_vecs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int f = int(idx / frame_vecs);
  std::size_t rem = idx - std::size_t(f) * frame_vecs;
  const int c_v = int(rem % std::size_t(c_vec8));
  rem /= std::size_t(c_vec8);
  const int ox = int(rem % std::size_t(w));
  const int oy = int(rem / std::size_t(w));
  const int c0 = c_v << 3;

  float acc[8];
  if (bias != nullptr) {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = __ldg(&bias[c0 + k]);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
  }

  const uint4* fptr = src + std::size_t(f) * frame_vecs;
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = oy + kh - 1;
    if (iy < 0 || iy >= h) continue;
    const uint4* row_ptr = fptr + std::size_t(iy) * w * c_vec8;
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = ox + kw - 1;
      if (ix < 0 || ix >= w) continue;
      float v[8];
      kernels::unpack_bf16x8(row_ptr[std::size_t(ix) * c_vec8 + c_v], v);
      const int tap = kh * 3 + kw;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = fmaf(v[k], __ldg(&weight[(c0 + k) * 9 + tap]), acc[k]);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = kernels::silu_f32(acc[k]);
  dst[idx] = kernels::pack_bf16x8(acc);
}

__global__ void spatial_dwconv3x3_silu_scalar_kernel(const __nv_bfloat16* __restrict__ src,
                                                     const float* __restrict__ weight, const float* __restrict__ bias,
                                                     __nv_bfloat16* __restrict__ dst, int frames, int h, int w,
                                                     int channels) {
  const std::size_t frame_elems = std::size_t(h) * w * channels;
  const std::size_t total = std::size_t(frames) * frame_elems;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int f = int(idx / frame_elems);
  std::size_t rem = idx - std::size_t(f) * frame_elems;
  const int c = int(rem % std::size_t(channels));
  rem /= std::size_t(channels);
  const int ox = int(rem % std::size_t(w));
  const int oy = int(rem / std::size_t(w));

  float acc = (bias != nullptr) ? __ldg(&bias[c]) : 0.0f;
  const __nv_bfloat16* fptr = src + std::size_t(f) * frame_elems;
  for (int kh = 0; kh < 3; ++kh) {
    const int iy = oy + kh - 1;
    if (iy < 0 || iy >= h) continue;
    const __nv_bfloat16* row_ptr = fptr + std::size_t(iy) * w * channels;
    for (int kw = 0; kw < 3; ++kw) {
      const int ix = ox + kw - 1;
      if (ix < 0 || ix >= w) continue;
      acc = fmaf(to_f32(row_ptr[std::size_t(ix) * channels + c]), __ldg(&weight[c * 9 + kh * 3 + kw]), acc);
    }
  }
  dst[idx] = from_f32<__nv_bfloat16>(kernels::silu_f32(acc));
}

__global__ void resize_bilinear_vec8_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int frames,
                                            int h_in, int w_in, int h_out, int w_out, int c_vec8, float scale_y,
                                            float scale_x) {
  const std::size_t out_frame = std::size_t(h_out) * w_out * c_vec8;
  const std::size_t in_frame = std::size_t(h_in) * w_in * c_vec8;
  const std::size_t total = std::size_t(frames) * out_frame;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int f = int(idx / out_frame);
  std::size_t rem = idx - std::size_t(f) * out_frame;
  const int c_v = int(rem % std::size_t(c_vec8));
  rem /= std::size_t(c_vec8);
  const int ox = int(rem % std::size_t(w_out));
  const int oy = int(rem / std::size_t(w_out));

  const float sy = fminf(fmaxf((float(oy) + 0.5f) * scale_y - 0.5f, 0.0f), float(h_in - 1));
  const float sx = fminf(fmaxf((float(ox) + 0.5f) * scale_x - 0.5f, 0.0f), float(w_in - 1));
  const int y0 = int(floorf(sy));
  const int x0 = int(floorf(sx));
  const int y1 = min(y0 + 1, h_in - 1);
  const int x1 = min(x0 + 1, w_in - 1);
  const float fy = sy - float(y0);
  const float fx = sx - float(x0);
  const float w00 = (1.0f - fy) * (1.0f - fx);
  const float w01 = (1.0f - fy) * fx;
  const float w10 = fy * (1.0f - fx);
  const float w11 = fy * fx;

  const uint4* fptr = src + std::size_t(f) * in_frame;
  float v00[8], v01[8], v10[8], v11[8], out_v[8];
  kernels::unpack_bf16x8(fptr[(std::size_t(y0) * w_in + x0) * c_vec8 + c_v], v00);
  kernels::unpack_bf16x8(fptr[(std::size_t(y0) * w_in + x1) * c_vec8 + c_v], v01);
  kernels::unpack_bf16x8(fptr[(std::size_t(y1) * w_in + x0) * c_vec8 + c_v], v10);
  kernels::unpack_bf16x8(fptr[(std::size_t(y1) * w_in + x1) * c_vec8 + c_v], v11);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    out_v[k] = fmaf(v00[k], w00, fmaf(v01[k], w01, fmaf(v10[k], w10, v11[k] * w11)));
  }
  dst[idx] = kernels::pack_bf16x8(out_v);
}

__global__ void resize_bilinear_scalar_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                              int frames, int h_in, int w_in, int h_out, int w_out, int channels,
                                              float scale_y, float scale_x) {
  const std::size_t out_frame = std::size_t(h_out) * w_out * channels;
  const std::size_t in_frame = std::size_t(h_in) * w_in * channels;
  const std::size_t total = std::size_t(frames) * out_frame;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int f = int(idx / out_frame);
  std::size_t rem = idx - std::size_t(f) * out_frame;
  const int c = int(rem % std::size_t(channels));
  rem /= std::size_t(channels);
  const int ox = int(rem % std::size_t(w_out));
  const int oy = int(rem / std::size_t(w_out));

  const float sy = fminf(fmaxf((float(oy) + 0.5f) * scale_y - 0.5f, 0.0f), float(h_in - 1));
  const float sx = fminf(fmaxf((float(ox) + 0.5f) * scale_x - 0.5f, 0.0f), float(w_in - 1));
  const int y0 = int(floorf(sy));
  const int x0 = int(floorf(sx));
  const int y1 = min(y0 + 1, h_in - 1);
  const int x1 = min(x0 + 1, w_in - 1);
  const float fy = sy - float(y0);
  const float fx = sx - float(x0);
  const float w00 = (1.0f - fy) * (1.0f - fx);
  const float w01 = (1.0f - fy) * fx;
  const float w10 = fy * (1.0f - fx);
  const float w11 = fy * fx;

  const __nv_bfloat16* fptr = src + std::size_t(f) * in_frame;
  const float v00 = to_f32(fptr[(std::size_t(y0) * w_in + x0) * channels + c]);
  const float v01 = to_f32(fptr[(std::size_t(y0) * w_in + x1) * channels + c]);
  const float v10 = to_f32(fptr[(std::size_t(y1) * w_in + x0) * channels + c]);
  const float v11 = to_f32(fptr[(std::size_t(y1) * w_in + x1) * channels + c]);
  dst[idx] = from_f32<__nv_bfloat16>(fmaf(v00, w00, fmaf(v01, w01, fmaf(v10, w10, v11 * w11))));
}

template <class SrcT>
__global__ void transpose_conv3d_weight_kernel(const SrcT* __restrict__ src, __nv_bfloat16* __restrict__ dst, int c_out,
                                               int c_in, int c_in_padded, int kt) {
  const std::size_t total = std::size_t(kt) * c_out * 9 * c_in_padded;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ci = int(idx % std::size_t(c_in_padded));
  if (ci >= c_in) {
    dst[idx] = from_f32<__nv_bfloat16>(0.0f);
    return;
  }
  std::size_t rem = idx / std::size_t(c_in_padded);
  const int sp = int(rem % 9);
  rem /= 9;
  const int co = int(rem % std::size_t(c_out));
  const int dt = int(rem / std::size_t(c_out));

  const std::size_t src_idx = ((std::size_t(co) * c_in + ci) * kt + dt) * 9 + sp;
  if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
    dst[idx] = src[src_idx];
  } else {
    dst[idx] = from_f32<__nv_bfloat16>(to_f32(src[src_idx]));
  }
}

}

void renorm_video_to_ndhwc_bf16(const float* src_cthw, const float* mean, const float* std_dev,
                                __nv_bfloat16* dst_ndhwc, int t, int h, int w, int c_in, int c_padded,
                                cudaStream_t stream) {
  TELA_CHECK(src_cthw != nullptr && mean != nullptr && std_dev != nullptr && dst_ndhwc != nullptr,
           "latent_upscaler::renorm_video_to_ndhwc_bf16: null pointer");
  TELA_CHECK(t > 0 && h > 0 && w > 0 && c_in > 0 && c_padded >= c_in,
           "latent_upscaler::renorm_video_to_ndhwc_bf16: invalid dimensions");
  const std::size_t thw = std::size_t(t) * h * w;
  const std::size_t total = thw * c_padded;
  TELA_CHECK(!overlaps(src_cthw, thw * c_in * sizeof(float), dst_ndhwc, total * sizeof(__nv_bfloat16)),
           "latent_upscaler::renorm_video_to_ndhwc_bf16: dst overlaps src");
  renorm_video_to_ndhwc_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      src_cthw, mean, std_dev, dst_ndhwc, total, thw, c_in, c_padded);
  CUDA_CHECK(cudaGetLastError());
}

void unrenorm_ndhwc_bf16_to_video(const __nv_bfloat16* src_ndhwc, const float* mean, const float* std_dev,
                                  float* dst_cthw, int t, int h, int w, int c_out, cudaStream_t stream) {
  TELA_CHECK(src_ndhwc != nullptr && mean != nullptr && std_dev != nullptr && dst_cthw != nullptr,
           "latent_upscaler::unrenorm_ndhwc_bf16_to_video: null pointer");
  TELA_CHECK(t > 0 && h > 0 && w > 0 && c_out > 0, "latent_upscaler::unrenorm_ndhwc_bf16_to_video: invalid dimensions");
  const std::size_t thw = std::size_t(t) * h * w;
  const std::size_t total = thw * c_out;
  TELA_CHECK(!overlaps(src_ndhwc, total * sizeof(__nv_bfloat16), dst_cthw, total * sizeof(float)),
           "latent_upscaler::unrenorm_ndhwc_bf16_to_video: dst overlaps src");
  unrenorm_ndhwc_to_video_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      src_ndhwc, mean, std_dev, dst_cthw, total, thw, c_out);
  CUDA_CHECK(cudaGetLastError());
}

void temporal_dwconv_ndhwc_bf16(const __nv_bfloat16* src, const float* weight, const float* bias, __nv_bfloat16* dst,
                                int frames_in, int frames_out, int t_offset, int hw, int channels, int kt,
                                cudaStream_t stream) {
  TELA_CHECK(src != nullptr && weight != nullptr && dst != nullptr,
           "latent_upscaler::temporal_dwconv_ndhwc_bf16: null pointer");
  TELA_CHECK(frames_in > 0 && frames_out > 0 && t_offset >= 0 && t_offset + frames_out <= frames_in && hw > 0 &&
               channels > 0 && kt >= 1 && (kt & 1) == 1,
           "latent_upscaler::temporal_dwconv_ndhwc_bf16: invalid dimensions");
  const std::size_t in_bytes = std::size_t(frames_in) * hw * channels * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(frames_out) * hw * channels * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(src, in_bytes, dst, out_bytes),
           "latent_upscaler::temporal_dwconv_ndhwc_bf16: dst overlaps src");

  if ((channels & 7) == 0 && kernels::is_aligned16(src) && kernels::is_aligned16(dst)) {
    const int c_vec8 = channels >> 3;
    const std::size_t total = std::size_t(frames_out) * hw * c_vec8;
    temporal_dwconv_vec8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), weight, bias, reinterpret_cast<uint4*>(dst), frames_in, frames_out,
        t_offset, hw, c_vec8, kt);
  } else {
    const std::size_t total = std::size_t(frames_out) * hw * channels;
    temporal_dwconv_scalar_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        src, weight, bias, dst, frames_in, frames_out, t_offset, hw, channels, kt);
  }
  CUDA_CHECK(cudaGetLastError());
}

void spatial_dwconv3x3_silu_ndhwc_bf16(const __nv_bfloat16* src, const float* weight, const float* bias,
                                       __nv_bfloat16* dst, int frames, int h, int w, int channels,
                                       cudaStream_t stream) {
  TELA_CHECK(src != nullptr && weight != nullptr && dst != nullptr,
             "latent_upscaler::spatial_dwconv3x3_silu_ndhwc_bf16: null pointer");
  TELA_CHECK(frames > 0 && h > 0 && w > 0 && channels > 0,
             "latent_upscaler::spatial_dwconv3x3_silu_ndhwc_bf16: invalid dimensions");
  const std::size_t bytes = std::size_t(frames) * h * w * channels * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(src, bytes, dst, bytes),
             "latent_upscaler::spatial_dwconv3x3_silu_ndhwc_bf16: dst overlaps src");

  if ((channels & 7) == 0 && kernels::is_aligned16(src) && kernels::is_aligned16(dst)) {
    const int c_vec8 = channels >> 3;
    const std::size_t total = std::size_t(frames) * h * w * c_vec8;
    spatial_dwconv3x3_silu_vec8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), weight, bias, reinterpret_cast<uint4*>(dst), frames, h, w, c_vec8);
  } else {
    const std::size_t total = std::size_t(frames) * h * w * channels;
    spatial_dwconv3x3_silu_scalar_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        src, weight, bias, dst, frames, h, w, channels);
  }
  CUDA_CHECK(cudaGetLastError());
}

void resize_bilinear_ndhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int frames, int h_in, int w_in, int h_out,
                                int w_out, int channels, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && dst != nullptr, "latent_upscaler::resize_bilinear_ndhwc_bf16: null pointer");
  TELA_CHECK(frames > 0 && h_in > 0 && w_in > 0 && h_out > 0 && w_out > 0 && channels > 0,
           "latent_upscaler::resize_bilinear_ndhwc_bf16: invalid dimensions");
  const std::size_t in_bytes = std::size_t(frames) * h_in * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(frames) * h_out * w_out * channels * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(src, in_bytes, dst, out_bytes),
           "latent_upscaler::resize_bilinear_ndhwc_bf16: dst overlaps src");

  const float scale_y = float(h_in) / float(h_out);
  const float scale_x = float(w_in) / float(w_out);
  if ((channels & 7) == 0 && kernels::is_aligned16(src) && kernels::is_aligned16(dst)) {
    const int c_vec8 = channels >> 3;
    const std::size_t total = std::size_t(frames) * h_out * w_out * c_vec8;
    resize_bilinear_vec8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), frames, h_in, w_in, h_out, w_out, c_vec8,
        scale_y, scale_x);
  } else {
    const std::size_t total = std::size_t(frames) * h_out * w_out * channels;
    resize_bilinear_scalar_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        src, dst, frames, h_in, w_in, h_out, w_out, channels, scale_y, scale_x);
  }
  CUDA_CHECK(cudaGetLastError());
}

void transpose_conv3d_weight_to_bf16(const void* src, Dtype src_dtype, __nv_bfloat16* dst, int c_out, int c_in,
                                     int c_in_padded, int kt, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && dst != nullptr, "latent_upscaler::transpose_conv3d_weight_to_bf16: null pointer");
  TELA_CHECK(c_out > 0 && c_in > 0 && c_in_padded >= c_in && (kt == 1 || kt == 3),
           "latent_upscaler::transpose_conv3d_weight_to_bf16: invalid dimensions");
  TELA_CHECK(is_float_dtype(src_dtype), "latent_upscaler::transpose_conv3d_weight_to_bf16: unsupported dtype");
  const std::size_t elem_size = (src_dtype == Dtype::f32) ? 4u : 2u;
  const std::size_t src_bytes = std::size_t(c_out) * c_in * kt * 9 * elem_size;
  const std::size_t total = std::size_t(kt) * c_out * 9 * c_in_padded;
  TELA_CHECK(!overlaps(src, src_bytes, dst, total * sizeof(__nv_bfloat16)),
           "latent_upscaler::transpose_conv3d_weight_to_bf16: dst overlaps src");

  const unsigned grid = blocks_for(total, k_threads);
  switch (src_dtype) {
    case Dtype::bf16:
      transpose_conv3d_weight_kernel<<<grid, k_threads, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(src), dst, c_out, c_in, c_in_padded, kt);
      break;
    case Dtype::f16:
      transpose_conv3d_weight_kernel<<<grid, k_threads, 0, stream>>>(
          static_cast<const __half*>(src), dst, c_out, c_in, c_in_padded, kt);
      break;
    case Dtype::f32:
      transpose_conv3d_weight_kernel<<<grid, k_threads, 0, stream>>>(
          static_cast<const float*>(src), dst, c_out, c_in, c_in_padded, kt);
      break;
    default:
      throw std::runtime_error("latent_upscaler::transpose_conv3d_weight_to_bf16: unsupported dtype");
  }
  CUDA_CHECK(cudaGetLastError());
}

}
