#pragma once

#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/config.h"

#include <cuda_bf16.h>

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tela::model {

inline constexpr std::string_view k_h3_default_root = "model.diffusion_model.";
inline constexpr int k_time_freq_dim = 256;
inline constexpr int k_time_hidden_dim = hidden;
inline constexpr int k_time_out_dim = hidden / 2;

inline std::string_view detect_h3_root(const Safetensors& file) noexcept {
  return (file.has("adaln_t_table") || file.has("time_embedder.proj_in.weight")) ? std::string_view("")
                                                                                  : k_h3_default_root;
}

inline bool is_unpruned_adaln_checkpoint(const Safetensors& file) noexcept {
  const std::string r(detect_h3_root(file));
  return !file.has(r + "adaln_t_table") && file.has(r + "time_embedder.proj_in.weight");
}

inline bool is_adaln_key(std::string_view key) noexcept { return key.ends_with("adaln_proj.linear"); }

struct UnprunedAdaln {
  std::array<float, curve_rows * curve_dim> table{};
  std::array<float, k_time_out_dim> mu{};
  std::array<float, curve_dim * k_time_out_dim> v8{};
  std::array<float, k_time_out_dim> mu_rot64{};
  std::array<float, curve_dim * k_time_out_dim> v8_rot64{};
};

struct ProjectedAdaln {
  std::vector<__nv_bfloat16> weight;
  std::vector<float> bias;
};

std::shared_ptr<const UnprunedAdaln> build_unpruned_adaln(const Safetensors& file, std::string_view root,
                                                          const std::filesystem::path& path);

void validate_unpruned_adaln_layer(const Safetensors& file, const std::filesystem::path& path,
                                   std::string_view tensor_prefix, int rows);

ProjectedAdaln project_unpruned_adaln(const UnprunedAdaln& basis, const Safetensors& file,
                                      const std::filesystem::path& path, std::string_view tensor_prefix, int rows);

void reject_adaln_loras(const lora::Stack& stack, const std::filesystem::path& checkpoint);

}
