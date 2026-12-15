#include "models/common/wan_image_vae.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "kernels/common/launch.cuh"

#include <cmath>
#include <cstdint>

namespace tela::models::wan_img_vae::ops {
namespace {

using ::tela::blocks_for;

constexpr int k_threads = 256;

__device__ __forceinline__ float ramp_weight(int pos, int len, int ov_lo, int ov_hi) {
  float w = 1.0f;
  if (ov_lo > 0 && pos < ov_lo) w *= (float(pos) + 0.5f) / float(ov_lo);
  if (ov_hi > 0 && pos >= len - ov_hi) w *= (float(len - pos) - 0.5f) / float(ov_hi);
  return w;
}

__global__ void image_u8_to_hwc_bf16_kernel(const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                            int full_h, int full_w, int src_ch, int y0, int x0, int tile_h, int tile_w,
                                            int dst_ch) {
  const std::size_t total = std::size_t(tile_h) * tile_w * dst_ch;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % dst_ch);
  std::size_t rem = idx / dst_ch;
  const int dx = int(rem % tile_w);
  const int dy = int(rem / tile_w);
  const int sy = min(max(y0 + dy, 0), full_h - 1);
  const int sx = min(max(x0 + dx, 0), full_w - 1);

  float v = 1.0f;
  if (c < src_ch) {
    const std::uint8_t px = src[(std::size_t(sy) * full_w + sx) * src_ch + c];
    v = float(px) * (2.0f / 255.0f) - 1.0f;
  }
  dst[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void hwc_bf16_to_rgb_f32_kernel(const __nv_bfloat16* __restrict__ src_hwc, float* __restrict__ rgb_chw,
                                           float* __restrict__ weight_acc, int full_h, int full_w, int tile_h,
                                           int tile_w, int src_ch, wan_vae::ops::FeatherSpec feather, bool accumulate) {
  const std::size_t total = std::size_t(3) * tile_h * tile_w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int dx = int(idx % tile_w);
  std::size_t rem = idx / tile_w;
  const int dy = int(rem % tile_h);
  const int c = int(rem / tile_h);

  const std::size_t src_idx = (std::size_t(dy) * tile_w + dx) * src_ch + c;
  float val = to_f32(src_hwc[src_idx]);
  val = fminf(fmaxf(val, -1.0f), 1.0f);

  const int oy = feather.y0 + dy;
  const int ox = feather.x0 + dx;
  const std::size_t dst_idx = (std::size_t(c) * full_h + oy) * full_w + ox;
  if (!accumulate) {
    rgb_chw[dst_idx] = val;
  } else {
    const float w = ramp_weight(dy, tile_h, feather.ov_top, feather.ov_bottom) *
                    ramp_weight(dx, tile_w, feather.ov_left, feather.ov_right);
    rgb_chw[dst_idx] += w * val;
    if (weight_acc != nullptr && c == 0) weight_acc[std::size_t(oy) * full_w + ox] += w;
  }
}

__global__ void rgb_chw_f32_to_u8_kernel(const float* __restrict__ rgb_chw, std::uint8_t* __restrict__ rgb_u8, int h,
                                         int w) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= hw) return;

  for (int c = 0; c < 3; ++c) {
    const float v = rgb_chw[std::size_t(c) * hw + idx];
    const float f = fminf(fmaxf((v + 1.0f) * 0.5f, 0.0f), 1.0f) * 255.0f;
    const int iv = int(f + 0.5f);
    rgb_u8[idx * 3 + c] = static_cast<std::uint8_t>(min(max(iv, 0), 255));
  }
}

__global__ void norm_latent_2d_kernel(const float* __restrict__ mu_hwc, const float* __restrict__ bias,
                                      const float* __restrict__ mean, const float* __restrict__ std_dev,
                                      float* __restrict__ latent_chw, float* __restrict__ weight_acc, int full_h,
                                      int full_w, int tile_h, int tile_w, int z_dim, wan_vae::ops::FeatherSpec feather,
                                      bool accumulate) {
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % z_dim);
  std::size_t rem = idx / z_dim;
  const int dx = int(rem % tile_w);
  const int dy = int(rem / tile_w);

  float v = mu_hwc[idx];
  if (bias != nullptr) v += bias[c];
  v = (v - mean[c]) / std_dev[c];

  const int oy = feather.y0 + dy;
  const int ox = feather.x0 + dx;
  const std::size_t dst_idx = (std::size_t(c) * full_h + oy) * full_w + ox;
  if (!accumulate) {
    latent_chw[dst_idx] = v;
  } else {
    const float w = ramp_weight(dy, tile_h, feather.ov_top, feather.ov_bottom) *
                    ramp_weight(dx, tile_w, feather.ov_left, feather.ov_right);
    latent_chw[dst_idx] += w * v;
    if (weight_acc != nullptr && c == 0) weight_acc[std::size_t(oy) * full_w + ox] += w;
  }
}

__global__ void denorm_latent_2d_kernel(const float* __restrict__ latent_chw, const float* __restrict__ mean,
                                        const float* __restrict__ std_dev, __nv_bfloat16* __restrict__ dst_hwc,
                                        int full_h, int full_w, int y0, int x0, int tile_h, int tile_w, int z_dim) {
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % z_dim);
  std::size_t rem = idx / z_dim;
  const int dx = int(rem % tile_w);
  const int dy = int(rem / tile_w);

  const std::size_t src_idx = (std::size_t(c) * full_h + (y0 + dy)) * full_w + (x0 + dx);
  dst_hwc[idx] = from_f32<__nv_bfloat16>(latent_chw[src_idx] * std_dev[c] + mean[c]);
}

}  // namespace

void image_u8_to_hwc_bf16(const std::uint8_t* src_u8, __nv_bfloat16* dst_hwc, int full_h, int full_w, int src_ch,
                          int y0, int x0, int tile_h, int tile_w, int dst_ch, cudaStream_t stream) {
  TELA_CHECK(src_u8 && dst_hwc && tile_h > 0 && tile_w > 0 && dst_ch > 0, "image_u8_to_hwc_bf16: invalid args");
  const std::size_t total = std::size_t(tile_h) * tile_w * dst_ch;
  image_u8_to_hwc_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      src_u8, dst_hwc, full_h, full_w, src_ch, y0, x0, tile_h, tile_w, dst_ch);
  CUDA_CHECK(cudaGetLastError());
}

void hwc_bf16_to_rgb_f32(const __nv_bfloat16* src_hwc, float* rgb_chw, float* weight_acc, int full_h, int full_w,
                         int tile_h, int tile_w, int src_ch, const wan_vae::ops::FeatherSpec& feather, bool accumulate,
                         cudaStream_t stream) {
  TELA_CHECK(src_hwc && rgb_chw && tile_h > 0 && tile_w > 0 && src_ch >= 3, "hwc_bf16_to_rgb_f32: invalid args");
  const std::size_t total = std::size_t(3) * tile_h * tile_w;
  hwc_bf16_to_rgb_f32_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      src_hwc, rgb_chw, weight_acc, full_h, full_w, tile_h, tile_w, src_ch, feather, accumulate);
  CUDA_CHECK(cudaGetLastError());
}

void rgb_chw_f32_to_u8(const float* rgb_chw, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream) {
  TELA_CHECK(rgb_chw && rgb_u8 && h > 0 && w > 0, "rgb_chw_f32_to_u8: invalid args");
  const std::size_t hw = std::size_t(h) * w;
  rgb_chw_f32_to_u8_kernel<<<blocks_for(hw, k_threads), k_threads, 0, stream>>>(rgb_chw, rgb_u8, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void norm_latent_2d(const float* mu_hwc, const float* bias, const float* mean, const float* std_dev,
                    float* latent_chw, float* weight_acc, int full_h, int full_w, int tile_h, int tile_w, int z_dim,
                    const wan_vae::ops::FeatherSpec& feather, bool accumulate, cudaStream_t stream) {
  TELA_CHECK(mu_hwc && mean && std_dev && latent_chw && z_dim > 0, "norm_latent_2d: invalid args");
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  norm_latent_2d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      mu_hwc, bias, mean, std_dev, latent_chw, weight_acc, full_h, full_w, tile_h, tile_w, z_dim, feather, accumulate);
  CUDA_CHECK(cudaGetLastError());
}

void denorm_latent_2d(const float* latent_chw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc,
                      int full_h, int full_w, int y0, int x0, int tile_h, int tile_w, int z_dim, cudaStream_t stream) {
  TELA_CHECK(latent_chw && mean && std_dev && dst_hwc && z_dim > 0, "denorm_latent_2d: invalid args");
  const std::size_t total = std::size_t(tile_h) * tile_w * z_dim;
  denorm_latent_2d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      latent_chw, mean, std_dev, dst_hwc, full_h, full_w, y0, x0, tile_h, tile_w, z_dim);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::models::wan_img_vae::ops
