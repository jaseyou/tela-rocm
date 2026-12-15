#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "kernels/linear/linear.h"
#include "models/qwen_image21/config.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace tela::models::qwen_image21 {

enum class TurboMode : std::uint8_t { auto_, on, off };

struct Options {
  std::filesystem::path vae;
  std::optional<linear::Format> dit_quant;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool has_explicit_text_precision = false;
  int steps = 0;  // 0 表示按 base/turbo/LoRA 自动推导
  float cfg_scale = 0.0f;
  bool has_explicit_cfg = false;
  std::optional<float> shift;
  TurboMode turbo = TurboMode::auto_;
  int ref_resolution = 0;  // 0 表示按输出尺寸 clamp(round(sqrt(W*H)/32)*32, 512, 2048) 自动推导
  bool prefix_cache = true;

  bool operator==(const Options&) const = default;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<ArchConfig> probe_arch(const Safetensors& st);
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);
void validate(const engine::Options& base);
Options parse(const engine::Options& base);

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts);
std::filesystem::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log = true);
std::filesystem::path resolve_tokenizer_path(const engine::Options& base);

// 1:1 复刻 ComfyUI Qwen-Image 2.1 动态时间表与 Turbo 固定时间表。
// 返回长度 steps + 1，起点 1.0，终点 0.0。
std::vector<float> build_sigmas(int steps, int height, int width, bool is_turbo,
                                std::optional<float> explicit_shift = std::nullopt);

// 将输入 RGB uint8 图像按 Lanczos-3 缩放至目标宽高（1:1 对齐 ComfyUI TextEncodeQwenImage21）。
std::vector<std::uint8_t> resize_rgb_lanczos(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h);

// 计算参考图按 TextEncodeQwenImage21 规则取整到 32 倍数后的尺寸。
std::pair<int, int> compute_ref_size(int src_w, int src_h, int resolution);

}  // namespace tela::models::qwen_image21
