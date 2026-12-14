#pragma once

#include "models/h3/audio_vae.h"

#include <cuda_runtime.h>

#include <cstddef>

#if (defined(__CUDACC__) || defined(__HIPCC__)) || defined(__HIPCC__)
#define H3_AUDIO_HD __host__ __device__
#else
#define H3_AUDIO_HD
#endif

namespace tela::audio_vae {

inline constexpr int k_audio_block = 256;
inline constexpr int k_halo = 32;
inline constexpr int k_heads = 8;
inline constexpr int k_head_dim = 256;
inline constexpr int k_width = k_heads * k_head_dim;

struct Act {
  float* data = nullptr;
  int rows = 0, cols = 0, pad = 0;
  H3_AUDIO_HD float* at(int stream, int row = 0) const {
    return data + (std::size_t(pad) + std::size_t(stream) * (rows + pad) + row) * cols;
  }
  std::size_t stride() const { return std::size_t(rows + pad) * cols; }
  std::size_t floats() const { return (std::size_t(k_streams) * rows + 3 * std::size_t(pad)) * cols; }
};

void launch_stem(const float* wave, int length, const float* weight, const float* bias, Act y, cudaStream_t stream);
void launch_attention(const float* qkv, float* pooled, int steps, cudaStream_t stream);
void launch_gate(const float* gate_up, float* y, std::size_t count, cudaStream_t stream);
void launch_latent(const float* z, const float* mean, const float* stddev, float* latent, int steps,
                   cudaStream_t stream);
void launch_unnorm(const float* latent, const float* mean, const float* stddev, float* out, int steps,
                   cudaStream_t stream);
void launch_upsample_snake(Act x, const float* filter, const float* alpha, const float* inv_beta, float* up,
                           cudaStream_t stream);
void launch_downsample(const float* up, const float* filter, Act y, cudaStream_t stream);
void launch_add_act(Act x, Act y, cudaStream_t stream);
void launch_scale_act(Act x, float scale, Act y, cudaStream_t stream);
void launch_conv_post(Act x, const float* weight, float* pcm, cudaStream_t stream);

}

#undef H3_AUDIO_HD
