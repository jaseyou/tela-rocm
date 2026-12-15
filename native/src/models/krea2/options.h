#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "kernels/linear/linear.h"
#include "models/krea2/config.h"
#include "models/qwen3vl/qwen3vl.h"

#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace tela::models::krea2 {

struct Options {
  std::filesystem::path vae;
  std::optional<linear::Format> dit_quant;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  bool has_explicit_text_precision = false;
  int steps = k_default_steps;
  float cfg_scale = k_default_cfg;
  bool has_explicit_cfg = false;
  float shift = k_default_shift;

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

// 1:1 复刻 ComfyUI ModelSamplingFlux(shift=1.15) + simple_scheduler。
std::vector<float> build_sigmas(int steps, float shift = k_default_shift);

}  // namespace tela::models::krea2
