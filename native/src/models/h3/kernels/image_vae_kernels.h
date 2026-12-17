#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::vae {

inline constexpr int k_img_dim = 1024;
inline constexpr int k_img_heads = 16;
inline constexpr int k_img_head_dim = 64;
inline constexpr int k_img_qkv_dim = k_img_dim * 3;
inline constexpr int k_img_ff_dim = k_img_dim * 4;
inline constexpr int k_img_ff_w1_dim = k_img_ff_dim * 2;
inline constexpr int k_img_proj_dim = 3 * 16 * 16;
inline constexpr int k_img_reg_tokens = 4;
inline constexpr int k_img_suffix_tokens = k_img_reg_tokens + 1;
inline constexpr int k_img_rope_pairs = 16;
inline constexpr float k_img_rope_theta = 100.f;
inline constexpr float k_img_eps = 1e-5f;

void launch_build_rope_2d(int batch_tiles, int h_lat, int w_lat, float2* rope, std::int32_t* segs,
                          cudaStream_t stream);
void launch_embed_image_tiles(const float* z, int batch_tiles, int h_lat, int w_lat, const float* post_q_w,
                              const float* post_q_b, const float* x_emb_w, const float* x_emb_b,
                              const float* reg_tokens, __half* x_out, cudaStream_t stream);
void launch_unpatchify_image_tiles(const __half* proj, int batch_tiles, int th_lat, int tw_lat, __half* tiles_px,
                                   cudaStream_t stream);

}
