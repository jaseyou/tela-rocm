#include "models/seedvr2/kernels/vae_ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tela::models::seedvr2::vae_ops {
namespace {

constexpr int k_threads = 256;

__global__ void rgb_u8_to_bf16_pad_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_bf16,
                                          int t_in, int h_in, int w_in, int t_pad, int h_pad, int w_pad) {
  const std::size_t total = std::size_t(t_pad) * h_pad * w_pad * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_pad);
  rem /= w_pad;
  const int y = int(rem % h_pad);
  const int f = int(rem / h_pad);

  float v = -1.0f;
  if (y < h_in && x < w_in) {
    const int src_f = (f < t_in) ? f : (t_in - 1);
    const std::size_t s_off = ((std::size_t(src_f) * h_in + y) * w_in + x) * 3 + c;
    v = float(rgb_u8[s_off]) * (2.0f / 255.0f) - 1.0f;
  }
  out_bf16[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void rgb_u8_to_f32_norm_vec4_kernel(const uchar4* __restrict__ src, float4* __restrict__ dst,
                                               std::size_t n_vec4) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const uchar4 u = src[i];
  constexpr float k_s = 2.0f / 255.0f;
  dst[i] = make_float4(fmaf(float(u.x), k_s, -1.0f), fmaf(float(u.y), k_s, -1.0f), fmaf(float(u.z), k_s, -1.0f),
                       fmaf(float(u.w), k_s, -1.0f));
}

__global__ void rgb_u8_to_f32_norm_scalar_kernel(const std::uint8_t* __restrict__ src, float* __restrict__ dst,
                                                 std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = fmaf(float(src[i]), 2.0f / 255.0f, -1.0f);
}

__global__ void bf16_to_f32_crop_kernel(const __nv_bfloat16* __restrict__ in_bf16, float* __restrict__ out_f32,
                                        int t_out, int h_pad, int w_pad, int h_out, int w_out) {
  const std::size_t total = std::size_t(t_out) * h_out * w_out * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_out);
  rem /= w_out;
  const int y = int(rem % h_out);
  const int f = int(rem / h_out);

  const std::size_t s_off = ((std::size_t(f) * h_pad + y) * w_pad + x) * 3 + c;
  out_f32[idx] = to_f32(in_bf16[s_off]);
}

__global__ void bf16_to_f32_vec4_kernel(const uint2* __restrict__ src, float4* __restrict__ dst, std::size_t n_vec4) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const uint2 u = src[i];
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  dst[i] = make_float4(a.x, a.y, b.x, b.y);
}

__global__ void f32_to_rgb_u8_kernel(const float* __restrict__ in_f32, std::uint8_t* __restrict__ out_u8, int t,
                                     int h_in, int w_in, int h_out, int w_out) {
  const std::size_t total = std::size_t(t) * h_out * w_out * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_out);
  rem /= w_out;
  const int y = int(rem % h_out);
  const int f = int(rem / h_out);

  const std::size_t s_off = ((std::size_t(f) * h_in + y) * w_in + x) * 3 + c;
  const float u01 = fminf(fmaxf((in_f32[s_off] + 1.0f) * 0.5f, 0.0f), 1.0f);
  out_u8[idx] = static_cast<std::uint8_t>(rintf(u01 * 255.0f));
}

__global__ void f32_to_rgb_u8_vec4_kernel(const float4* __restrict__ src, uchar4* __restrict__ dst,
                                          std::size_t n_vec4) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec4) return;
  const float4 f = src[i];
  auto cvt = [](float v) -> std::uint8_t {
    const float u01 = fminf(fmaxf((v + 1.0f) * 0.5f, 0.0f), 1.0f);
    return static_cast<std::uint8_t>(rintf(u01 * 255.0f));
  };
  dst[i] = make_uchar4(cvt(f.x), cvt(f.y), cvt(f.z), cvt(f.w));
}

__global__ void split_latent_mean_scale_kernel(const __nv_bfloat16* __restrict__ enc_out, float* __restrict__ lat_cthw,
                                               int t_lat, int h_lat, int w_lat, float scale) {
  const std::size_t total = std::size_t(16) * t_lat * h_lat * w_lat;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int x = int(idx % w_lat);
  std::size_t rem = idx / w_lat;
  const int y = int(rem % h_lat);
  rem /= h_lat;
  const int f = int(rem % t_lat);
  const int c = int(rem / t_lat);

  const std::size_t s_off = ((std::size_t(f) * h_lat + y) * w_lat + x) * 32 + c;
  lat_cthw[idx] = to_f32(enc_out[s_off]) * scale;
}

__global__ void unscale_latent_to_ndhwc_kernel(const float* __restrict__ lat_cthw, __nv_bfloat16* __restrict__ dst,
                                               int t_lat, int h_lat, int w_lat, float inv_scale) {
  const std::size_t total = std::size_t(t_lat) * h_lat * w_lat * 16;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx & 15u);
  std::size_t rem = idx >> 4;
  const int x = int(rem % w_lat);
  rem /= w_lat;
  const int y = int(rem % h_lat);
  const int f = int(rem / h_lat);

  const std::size_t s_off = ((std::size_t(c) * t_lat + f) * h_lat + y) * w_lat + x;
  dst[idx] = from_f32<__nv_bfloat16>(lat_cthw[s_off] * inv_scale);
}

__global__ void __launch_bounds__(k_threads)
    pixel_shuffle_3d_vec8_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int frames_out, int h, int w,
                                 int c_vec8, int tr, bool drop_head) {
  const int h_out = h << 1;
  const int w_out = w << 1;
  const int ox = int(blockIdx.x);
  const int oy = int(blockIdx.y);
  const int of = int(blockIdx.z);
  if (ox >= w_out || oy >= h_out || of >= frames_out) return;

  const int ih = oy >> 1;
  const int iw = ox >> 1;
  const int si = oy & 1;
  const int sj = ox & 1;

  int in_f = of;
  int t_phase = 0;
  if (tr == 2) {
    if (drop_head) {
      if (of == 0) {
        in_f = 0;
        t_phase = 0;
      } else {
        const int shifted = of + 1;
        in_f = shifted >> 1;
        t_phase = shifted & 1;
      }
    } else {
      in_f = of >> 1;
      t_phase = of & 1;
    }
  }

  const int sub_slot = (si * 2 + sj) * tr + t_phase;
  const std::size_t in_pix = (std::size_t(in_f) * h + ih) * w + iw;
  const std::size_t src_base = (in_pix * (4 * tr) + sub_slot) * c_vec8;
  const std::size_t dst_base = ((std::size_t(of) * h_out + oy) * w_out + ox) * c_vec8;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  for (int c = int(threadIdx.x); c < c_vec8; c += blockDim.x) {
    const uint4 u = l2::ld_stream<l2::Evict::first>(src + src_base + c, pol);
    l2::st16<l2::Evict::first>(dst + dst_base + c, u, pol);
  }
}

__global__ void pixel_shuffle_3d_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                        int frames_out, int h, int w, int channels, int tr, bool drop_head) {
  const int h_out = h << 1;
  const int w_out = w << 1;
  const std::size_t total = std::size_t(frames_out) * h_out * w_out * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int ox = int(rem % w_out);
  rem /= w_out;
  const int oy = int(rem % h_out);
  const int of = int(rem / h_out);

  const int ih = oy >> 1;
  const int iw = ox >> 1;
  const int si = oy & 1;
  const int sj = ox & 1;

  int in_f = 0;
  int t_phase = 0;
  if (tr == 1) {
    in_f = of;
    t_phase = 0;
  } else if (drop_head) {
    if (of == 0) {
      in_f = 0;
      t_phase = 0;
    } else {
      const int shifted = of + 1;
      in_f = shifted >> 1;
      t_phase = shifted & 1;
    }
  } else {
    in_f = of >> 1;
    t_phase = of & 1;
  }

  const int in_ch_stride = 4 * tr * channels;
  const int in_c = (((si * 2 + sj) * tr) + t_phase) * channels + c;
  const std::size_t s_off = ((std::size_t(in_f) * h + ih) * w + iw) * in_ch_stride + in_c;
  dst[idx] = src[s_off];
}

__global__ void collapse_t1_kernel(const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
                                   const __nv_bfloat16* __restrict__ w2, __nv_bfloat16* __restrict__ out,
                                   std::size_t elems) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elems) out[i] = from_f32<__nv_bfloat16>(to_f32(w0[i]) + to_f32(w1[i]) + to_f32(w2[i]));
}

}

void rgb_u8_to_bf16_pad(const std::uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int t_in, int h_in, int w_in, int t_pad,
                        int h_pad, int w_pad, cudaStream_t stream) {
  TELA_CHECK(rgb_u8 && out_bf16 && t_in > 0 && h_in > 0 && w_in > 0 && t_pad >= t_in && h_pad >= h_in && w_pad >= w_in,
           "seedvr2::rgb_u8_to_bf16_pad: invalid args");
  const std::size_t total = std::size_t(t_pad) * h_pad * w_pad * 3;
  rgb_u8_to_bf16_pad_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      rgb_u8, out_bf16, t_in, h_in, w_in, t_pad, h_pad, w_pad);
  CUDA_CHECK(cudaGetLastError());
}

void rgb_u8_to_f32_norm(const std::uint8_t* rgb_u8, float* out_f32, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(rgb_u8 && out_f32, "seedvr2::rgb_u8_to_f32_norm: null pointer");
  if ((count & 3u) == 0 && kernels::is_aligned16(out_f32) && (reinterpret_cast<std::uintptr_t>(rgb_u8) & 3u) == 0) {
    const std::size_t n4 = count >> 2;
    rgb_u8_to_f32_norm_vec4_kernel<<<blocks_for(n4, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uchar4*>(rgb_u8), reinterpret_cast<float4*>(out_f32), n4);
  } else {
    rgb_u8_to_f32_norm_scalar_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(rgb_u8, out_f32, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32_crop(const __nv_bfloat16* in_bf16, float* out_f32, int t_out, int h_pad, int w_pad, int h_out,
                      int w_out, cudaStream_t stream) {
  TELA_CHECK(in_bf16 && out_f32 && t_out > 0 && h_out > 0 && w_out > 0 && h_pad >= h_out && w_pad >= w_out,
           "seedvr2::bf16_to_f32_crop: invalid args");
  const std::size_t total = std::size_t(t_out) * h_out * w_out * 3;
  if (h_pad == h_out && w_pad == w_out && (total & 3u) == 0 && kernels::is_aligned8(in_bf16) &&
      kernels::is_aligned16(out_f32)) {
    const std::size_t n4 = total >> 2;
    bf16_to_f32_vec4_kernel<<<blocks_for(n4, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint2*>(in_bf16), reinterpret_cast<float4*>(out_f32), n4);
  } else {
    bf16_to_f32_crop_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        in_bf16, out_f32, t_out, h_pad, w_pad, h_out, w_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_rgb_u8(const float* in_f32, std::uint8_t* out_u8, int t, int h_in, int w_in, int h_out, int w_out,
                   cudaStream_t stream) {
  TELA_CHECK(in_f32 && out_u8 && t > 0 && h_out > 0 && w_out > 0 && h_in >= h_out && w_in >= w_out,
           "seedvr2::f32_to_rgb_u8: invalid args");
  const std::size_t total = std::size_t(t) * h_out * w_out * 3;
  if (h_in == h_out && w_in == w_out && (total & 3u) == 0 && kernels::is_aligned16(in_f32) &&
      (reinterpret_cast<std::uintptr_t>(out_u8) & 3u) == 0) {
    const std::size_t n4 = total >> 2;
    f32_to_rgb_u8_vec4_kernel<<<blocks_for(n4, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const float4*>(in_f32), reinterpret_cast<uchar4*>(out_u8), n4);
  } else {
    f32_to_rgb_u8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        in_f32, out_u8, t, h_in, w_in, h_out, w_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

void split_latent_mean_scale(const __nv_bfloat16* enc_out_ndhwc, float* lat_cthw, int t_lat, int h_lat, int w_lat,
                             float scale, cudaStream_t stream) {
  TELA_CHECK(enc_out_ndhwc && lat_cthw && t_lat > 0 && h_lat > 0 && w_lat > 0,
           "seedvr2::split_latent_mean_scale: invalid args");
  const std::size_t total = std::size_t(16) * t_lat * h_lat * w_lat;
  split_latent_mean_scale_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      enc_out_ndhwc, lat_cthw, t_lat, h_lat, w_lat, scale);
  CUDA_CHECK(cudaGetLastError());
}

void unscale_latent_to_ndhwc(const float* lat_cthw, __nv_bfloat16* dst_ndhwc, int t_lat, int h_lat, int w_lat,
                             float inv_scale, cudaStream_t stream) {
  TELA_CHECK(lat_cthw && dst_ndhwc && t_lat > 0 && h_lat > 0 && w_lat > 0,
           "seedvr2::unscale_latent_to_ndhwc: invalid args");
  const std::size_t total = std::size_t(t_lat) * h_lat * w_lat * 16;
  unscale_latent_to_ndhwc_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      lat_cthw, dst_ndhwc, t_lat, h_lat, w_lat, inv_scale);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_3d(const __nv_bfloat16* src, __nv_bfloat16* dst, int frames, int h, int w, int channels,
                      int temporal_ratio, bool drop_head, cudaStream_t stream) {
  TELA_CHECK(src && dst && frames > 0 && h > 0 && w > 0 && channels > 0 && (temporal_ratio == 1 || temporal_ratio == 2),
           "seedvr2::pixel_shuffle_3d: invalid args");
  const int frames_out = frames * temporal_ratio - (temporal_ratio == 2 && drop_head ? 1 : 0);
  TELA_CHECK(frames_out > 0, "seedvr2::pixel_shuffle_3d: non-positive frames_out");
  const bool drop = (temporal_ratio == 2 && drop_head);
  if ((channels & 7) == 0 && kernels::is_aligned16(src) && kernels::is_aligned16(dst) && (h << 1) <= 65535 &&
      frames_out <= 65535) {
    const int c_vec8 = channels >> 3;
    const int threads = std::min(k_threads, std::max(32, c_vec8));
    const dim3 grid(static_cast<unsigned>(w << 1), static_cast<unsigned>(h << 1), static_cast<unsigned>(frames_out));
    pixel_shuffle_3d_vec8_kernel<<<grid, static_cast<unsigned>(threads), 0, stream>>>(
        reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), frames_out, h, w, c_vec8, temporal_ratio,
        drop);
  } else {
    const std::size_t total = std::size_t(frames_out) * (h << 1) * (w << 1) * channels;
    pixel_shuffle_3d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
        src, dst, frames_out, h, w, channels, temporal_ratio, drop);
  }
  CUDA_CHECK(cudaGetLastError());
}

void collapse_temporal_weights_t1(const __nv_bfloat16* w_3d, __nv_bfloat16* w_2d, std::size_t elems_per_dt,
                                  cudaStream_t stream) {
  TELA_CHECK(w_3d && w_2d && elems_per_dt > 0, "seedvr2::collapse_temporal_weights_t1: invalid args");
  collapse_t1_kernel<<<blocks_for(elems_per_dt, k_threads), k_threads, 0, stream>>>(
      w_3d, w_3d + elems_per_dt, w_3d + 2 * elems_per_dt, w_2d, elems_per_dt);
  CUDA_CHECK(cudaGetLastError());
}

}
