#pragma once

#include "kernels/linear/linear.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::models::qwen_image21 {

inline constexpr int k_spatial_multiple = 16;
inline constexpr int k_vae_scale = 16;
inline constexpr int k_head_dim = 128;
inline constexpr double k_rope_theta = 10000.0;
inline constexpr std::array<int, 3> k_axes_dims_rope = {16, 56, 56};
inline constexpr float k_eps = 1e-6f;

inline constexpr int k_default_steps_base = 40;
inline constexpr int k_default_steps_turbo = 8;
inline constexpr float k_default_cfg_base = 4.0f;
inline constexpr float k_default_cfg_turbo = 1.0f;
inline constexpr float k_default_base_shift = 0.5f;
inline constexpr float k_default_max_shift = 0.9f;
inline constexpr int k_default_width = 1024;
inline constexpr int k_default_height = 1024;
inline constexpr std::size_t k_min_vram_bytes = std::size_t(8) << 30;

// 官方 Qwen-Image 2.1 Turbo 8 步固定时间表（1:1 抄自 ComfyUI 官方工作流 / ModelSampling）
inline constexpr std::array<float, 9> k_turbo_sigmas_8 = {
    1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0.0f,
};

// Qwen-Image 2.1 文本编码提示词模板（1:1 抄自 comfy/text_encoders/qwen_image21.py）
inline constexpr const char* k_system_prompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
inline constexpr std::int32_t k_im_start_id = 151644;

struct ArchConfig {
  std::string prefix;
  int in_channels = 64;
  int out_channels = 64;
  int num_layers = 32;
  int num_heads = 32;
  int head_dim = k_head_dim;
  int inner_dim = 4096;
  int context_in_dim = 4096;
  int mlp_hidden = 12288;
  bool fused_mlp = true;
  bool is_turbo = false;
  linear::Format ckpt_format = linear::Format::bf16;

  bool operator==(const ArchConfig&) const = default;
};

}  // namespace tela::models::qwen_image21
