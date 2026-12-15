#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::models::krea2 {

inline constexpr int k_spatial_multiple = 16;  // VAE 8x * patch 2x = 16
inline constexpr int k_vae_scale = 8;
inline constexpr int k_patch_size = 2;
inline constexpr int k_latent_channels = 16;
inline constexpr int k_head_dim = 128;
inline constexpr double k_rope_theta = 1000.0;
inline constexpr std::array<int, 3> k_axes_dims_rope = {32, 48, 48};
inline constexpr float k_eps = 1e-5f;

inline constexpr int k_default_steps = 8;
inline constexpr float k_default_cfg = 1.0f;
inline constexpr float k_default_shift = 1.15f;
inline constexpr int k_default_width = 1024;
inline constexpr int k_default_height = 1024;
inline constexpr std::size_t k_min_vram_bytes = std::size_t(10) << 30;

// ComfyUI KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
// 对应 tela::text_encoder::encode_taps 的 0-based 层号（k - 1）
inline constexpr std::array<int, 12> k_qwen3vl_tap_layers = {
    1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34,
};

inline constexpr const char* k_system_prompt =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n";
inline constexpr std::int32_t k_im_start_id = 151644;
inline constexpr std::int32_t k_user_id = 872;
inline constexpr std::int32_t k_newline_id = 198;

struct ArchConfig {
  std::string prefix;
  int features = 6144;
  int tdim = 256;
  int txtdim = 2560;
  int txtlayers = 12;
  int txtheads = 20;
  int txtmlpdim = 6912;
  int heads = 48;
  int kvheads = 12;
  int headdim = k_head_dim;
  int mlpdim = 16384;
  int layers = 28;
  int patch = k_patch_size;
  int channels = k_latent_channels;
  linear::Format ckpt_format = linear::Format::bf16;

  constexpr int q_dim() const noexcept { return heads * headdim; }
  constexpr int kv_dim() const noexcept { return kvheads * headdim; }
  constexpr int qkvg_rows() const noexcept { return q_dim() + 2 * kv_dim() + features; }
  constexpr int patch_channels() const noexcept { return channels * patch * patch; }

  bool operator==(const ArchConfig&) const = default;
};

}  // namespace tela::models::krea2
