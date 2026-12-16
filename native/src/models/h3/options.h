#pragma once

#include "core/parse.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "models/h3/codecopsd.h"
#include "models/h3/refmod.h"
#include "models/h3/stages.h"
#include "models/qwen3vl/qwen3vl.h"
#include "plan/plan.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::model {

inline constexpr std::string_view k_text_nvfp4_awq_file = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors";
inline constexpr std::string_view k_text_nvfp4_file = "qwen3vl_32b_minimax_h3_nvfp4.safetensors";
inline constexpr std::string_view k_text_w4a8_file = "qwen3vl_32b_minimax_h3_int4.safetensors";
inline constexpr std::string_view k_text_int8_file = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_32b_minimax_h3_bf16.safetensors";
inline constexpr std::string_view k_vae_fp16_file = "minimax_h3_video_vae_fp16.safetensors";
inline constexpr std::string_view k_vae_int8_file = "minimax_h3_video_vae_int8_convrot.safetensors";
inline constexpr std::string_view k_ostris_image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view k_minimax_image_vae_file = "minimax_h3_image_vae_fp16.safetensors";

inline constexpr dial::Schema k_h3_dial_schema{
    .hidden = hidden, .model_family = k_dial_family, .shift_names = k_dial_shift_names, .bias_names = k_dial_bias_names};

struct LatentUpscalerSpec {
  std::filesystem::path checkpoint;
  enum class Mode : std::uint8_t { upscale_only, split, refine };
  Mode mode = Mode::upscale_only;
  int stage1_steps = 0;
  int stage2_steps = 0;
  float split_sigma = 0.f;
  float denoise = 0.f;
  float scale = 2.0f;
  int width = 0, height = 0;
  bool active() const noexcept { return !checkpoint.empty(); }
  bool operator==(const LatentUpscalerSpec&) const = default;
};

using LatentUpscaleMode = LatentUpscalerSpec::Mode;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_int8_file;
    sampler_name = "lcm";
  }

  std::filesystem::path video_vae = k_vae_fp16_file;
  std::filesystem::path video_vae_decode = k_vae_int8_file;
  std::filesystem::path image_vae = "auto";
  std::filesystem::path audio_vae = "minimax_h3_audio_vae_fp32.safetensors";
  std::vector<refmod::Spec> refmods;
  std::vector<float> dial_condition_bias;
  std::string dial_bias_key;
  bool force_host_refiner = false;
  bool is_vae_encode_int8 = true;
  vae::DecodePrecision vae_decode_precision = vae::DecodePrecision::int8;
  text_encoder::WeightPrecision text_precision = text_encoder::WeightPrecision::int8;
  int window_frames = 0;
  int window_overlap = 0;
  bool is_window_rope_global = false;
  engine::WindowBlend window_blend{};
  std::filesystem::path dwd_adapter;
  LatentUpscalerSpec latent_upscaler;
  int stop_after_step = 0;
  std::filesystem::path plato_key;
  std::filesystem::path first_frame;
  std::filesystem::path last_frame;
  std::vector<engine::GuideClipSpec> guide_clips;
  std::filesystem::path canvas;
  std::filesystem::path dub;
  engine::MaskSpec mask;
  // 吸收 ComfyUI-Tela-Bridge（潜空间前缀接续）与 PrefixStream（零 NFE 防烧糊）
  std::filesystem::path prefix_latent;
  std::filesystem::path spectral_ref_latent;
  std::filesystem::path decode_latent;
  int prefix_frames = 0;
  int history_frames = 0;
  float spectral_clamp = 0.f;
  float join_match = 0.f;
  float context_hf_damp = 0.f;
  bool is_audio_only_decode = false;
  bool has_explicit_audio_mode = false;
  bool has_explicit_knots = false;
  bool has_explicit_video_vae = false;
  bool has_explicit_video_vae_decode = false;
  bool has_explicit_image_vae = false;
  bool has_explicit_text_precision = false;
  plan::Settings attention;
  engine::PackSettings pack;
  engine::CodecOpsdSettings codec_opsd;
};

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4 = false);
inline std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir, bool prefer_nvfp4 = false) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_checkpoint(std::span(&root, 1), prefer_nvfp4);
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4 = false);
inline std::filesystem::path find_default_text_encoder(const std::filesystem::path& models_dir, bool prefer_nvfp4 = false) {
  if (models_dir.empty()) return k_text_int8_file;
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_text_encoder(std::span(&root, 1), prefer_nvfp4);
}

text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4);

std::filesystem::path find_default_image_vae(std::span<const parse::ModelRoot> roots);
inline std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_image_vae(std::span(&root, 1));
}

std::span<const engine::OptionDef> option_defs() noexcept;
LatentUpscalerSpec parse_latent_upscaler_spec(std::string_view key, std::string_view value);
Options parse(const engine::Options& common, bool dedupe_loras = true);
Options parse(std::span<const std::string_view> pairs, Options options = {});

const char* apply_head_defaults(Options& options, const StepHead& head, bool has_audio);
void resolve_vae_paths(Options& opts, std::span<const parse::ModelRoot> roots, bool include_image_vae,
                       bool emit_log = true);
engine::CodecPaths make_codec_paths(const Options& opts, bool refmod_only = false);

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options);

const char* quant_label(const gpu::Precision& p) noexcept;
std::filesystem::path resolve_adapter_overlay(const Options& options);
bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff);

}
