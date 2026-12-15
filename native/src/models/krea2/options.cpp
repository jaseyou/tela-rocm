#include "models/krea2/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;

std::optional<std::string> detect_prefix(const Safetensors& st) {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "first.weight") && st.has(p + "tproj.1.weight") &&
        st.has(p + "txtfusion.projector.weight") && st.has(p + "last.linear.weight")) {
      return p;
    }
  }
  return std::nullopt;
}

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "checkpoint");
}

text_encoder::WeightPrecision parse_text_precision(std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "int8") return text_encoder::WeightPrecision::int8;
  if (low == "bf16") return text_encoder::WeightPrecision::bf16;
  if (low == "int4") return text_encoder::WeightPrecision::int4;
  if (low == "w4a8") return text_encoder::WeightPrecision::w4a8;
  if (low == "nvfp4") return text_encoder::WeightPrecision::nvfp4;
  if (low == "nvfp4a8") return text_encoder::WeightPrecision::nvfp4a8;
  fail("quant", value, "text must be one of auto int8 int4 w4a8 nvfp4 nvfp4a8 bf16");
}

bool is_tokenizer_dir(const fs::path& dir) noexcept {
  std::error_code ec;
  return fs::is_directory(dir, ec) && !ec &&
         (fs::is_regular_file(dir / "tokenizer.json", ec) ||
          (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)));
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
      {.key = "shift", .kind = OptionKind::number, .http = HttpPolicy::allow},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  const auto pfx_opt = detect_prefix(st);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg{};
  cfg.prefix = pfx;

  const TensorView& first_w = quant::require_tensor(st, pfx + "first.weight", "checkpoint");
  const TensorView& proj_w = quant::require_tensor(st, pfx + "txtfusion.projector.weight", "checkpoint");
  const TensorView& txt_norm = quant::require_tensor(st, pfx + "txtmlp.0.scale", "checkpoint");
  const TensorView& tf_gate = quant::require_tensor(st, pfx + "txtfusion.layerwise_blocks.0.mlp.gate.weight", "checkpoint");

  if (first_w.shape.size() != 2 || first_w.shape[0] <= 0 || first_w.shape[1] != k_latent_channels * k_patch_size * k_patch_size)
    bad_ckpt(st, "first.weight must have shape [features, 64]");
  cfg.features = static_cast<int>(first_w.shape[0]);

  if (proj_w.shape.size() != 2 || proj_w.shape[0] != 1 || proj_w.shape[1] != 12)
    bad_ckpt(st, "txtfusion.projector.weight must have shape [1, 12]");
  cfg.txtlayers = static_cast<int>(proj_w.shape[1]);

  if (txt_norm.shape.size() != 1 || txt_norm.shape[0] <= 0)
    bad_ckpt(st, "txtmlp.0.scale must be 1-D");
  cfg.txtdim = static_cast<int>(txt_norm.shape[0]);
  if ((cfg.txtdim % k_head_dim) != 0) bad_ckpt(st, "txtdim not divisible by 128");
  cfg.txtheads = cfg.txtdim / k_head_dim;

  if (tf_gate.shape.size() != 2 || tf_gate.shape[1] != cfg.txtdim)
    bad_ckpt(st, "invalid txtfusion.layerwise_blocks.0.mlp.gate.weight shape");
  cfg.txtmlpdim = static_cast<int>(tf_gate.shape[0]);

  cfg.layers = 0;
  while (st.has(pfx + "blocks." + std::to_string(cfg.layers) + ".attn.wq.weight")) {
    ++cfg.layers;
  }
  if (cfg.layers <= 0) bad_ckpt(st, "no contiguous blocks.<i>.attn.wq.weight found");

  const std::string b0 = pfx + "blocks.0.";
  const TensorView& nq0 = quant::require_tensor(st, b0 + "attn.qknorm.qnorm.scale", "checkpoint");
  const TensorView& wk0 = quant::require_tensor(st, b0 + "attn.wk.weight", "checkpoint");
  const TensorView& mg0 = quant::require_tensor(st, b0 + "mlp.gate.weight", "checkpoint");
  if (nq0.shape.size() != 1 || nq0.shape[0] != k_head_dim) bad_ckpt(st, "Krea 2 requires headdim == 128");
  cfg.headdim = static_cast<int>(nq0.shape[0]);
  if ((cfg.features % cfg.headdim) != 0) bad_ckpt(st, "features not divisible by headdim");
  cfg.heads = cfg.features / cfg.headdim;

  if (wk0.shape.size() != 2 || wk0.shape[1] != cfg.features || (wk0.shape[0] % cfg.headdim) != 0)
    bad_ckpt(st, "invalid blocks.0.attn.wk.weight shape");
  cfg.kvheads = static_cast<int>(wk0.shape[0] / cfg.headdim);
  if ((cfg.heads % cfg.kvheads) != 0) bad_ckpt(st, "heads must be divisible by kvheads");

  if (mg0.shape.size() != 2 || mg0.shape[1] != cfg.features) bad_ckpt(st, "invalid blocks.0.mlp.gate.weight shape");
  cfg.mlpdim = static_cast<int>(mg0.shape[0]);

  const TensorView& wq0 = st.at(b0 + "attn.wq.weight");
  if (wq0.dtype == Dtype::i8) {
    cfg.ckpt_format = linear::Format::int8;
    try {
      quant::verify_convrot_256(st, b0 + "attn.wq", cfg.features);
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "checkpoint");
    }
  } else if (wq0.dtype == Dtype::bf16 || wq0.dtype == Dtype::f16 || wq0.dtype == Dtype::f32) {
    cfg.ckpt_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, "unsupported weight dtype " + std::string(dtype_name(wq0.dtype)));
  }

  return cfg;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  engine::ModelSpec ms{};
  ms.family = "krea2";
  ms.total_blocks = arch->layers;
  ms.spatial_multiple = k_spatial_multiple;
  ms.latent_channels = arch->channels;
  ms.default_fps = 0.f;
  ms.supports_video = false;
  ms.supports_audio = false;
  ms.requires_prompt = true;
  ms.is_upscaler = false;
  ms.supports_image = true;
  ms.supports_controlnet = false;
  ms.supports_dials = false;
  ms.min_vram_bytes = k_min_vram_bytes;
  return ms;
}

void validate(const engine::Options& base) {
  (void)parse(base);
  if (!base.dials.empty()) throw parse::ValidationError("krea2: --dial is not supported", "dial");
  if (!base.controlnet.empty() || !base.control.empty())
    throw parse::ValidationError("krea2: --controlnet is not supported", "controlnet");
  if (base.overrides.weights && *base.overrides.weights != linear::Format::bf16 &&
      *base.overrides.weights != linear::Format::int8) {
    throw parse::ValidationError("krea2: --quant dit supports only bf16 or int8", "quant");
  }
}

Options parse(const engine::Options& base) {
  Options opts{};
  if (base.steps > 0) opts.steps = base.steps;
  if (base.has_explicit_cfg) {
    opts.cfg_scale = base.cfg_scale;
    opts.has_explicit_cfg = true;
  }
  if (base.overrides.weights) opts.dit_quant = *base.overrides.weights;
  if (base.has_explicit_text_quant && !base.text_quant.empty()) {
    opts.text_precision = parse_text_precision(base.text_quant);
    opts.has_explicit_text_precision = (ascii_lower(base.text_quant) != "auto");
  }
  for (const std::string& raw : base.extra) {
    const parse::OptionPair pair = split_pair(raw);
    const std::string_view key = pair.key;
    const std::string_view value = pair.value;
    if (key == "vae") {
      if (value.empty()) fail("vae", value, "path must not be empty");
      opts.vae = parse::path_from_utf8(value);
    } else if (key == "shift") {
      try {
        std::size_t end = 0;
        const float v = std::stof(std::string(value), &end);
        if (end != value.size() || !std::isfinite(v) || v < 0.0f) throw std::invalid_argument("invalid");
        opts.shift = v;
      } catch (const std::exception&) {
        fail("shift", value, "must be a non-negative finite number");
      }
    } else {
      fail(key, value, "unsupported Krea 2 option (allowed: vae, shift)");
    }
  }
  return opts;
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  if (!opts.dit_quant) return arch.ckpt_format;
  const linear::Format req = *opts.dit_quant;
  if (req != linear::Format::bf16 && req != linear::Format::int8) {
    throw parse::ValidationError("krea2: --quant dit supports only bf16 or int8", "quant");
  }
  if (arch.ckpt_format == linear::Format::int8 && req == linear::Format::bf16) {
    throw parse::ValidationError("krea2: checkpoint is pre-quantized INT8; --quant dit=bf16 requires BF16 weights",
                                 "quant");
  }
  if (req == linear::Format::int8 && ((arch.features % 256) != 0 || (arch.mlpdim % 256) != 0)) {
    throw parse::ValidationError("krea2: INT8 requires features and mlpdim divisible by 256", "quant");
  }
  return req;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "qwen_image_vae.safetensors",
      "wan_2.1_vae.safetensors",
      "wan21_vae.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "krea2 vae", k_pref, "qwen_image", "vae", "2.1",
                                  emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty())
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  if (opts.has_explicit_text_precision && opts.text_precision == text_encoder::WeightPrecision::bf16) {
    static constexpr std::string_view k_pref_bf16[] = {
        "qwen3vl_4b_bf16.safetensors",
        "qwen_3_vl_4b_bf16.safetensors",
    };
    const fs::path found = quant::find_matching_safetensors(search, k_folders, k_pref_bf16, "qwen3", "4b", "int8", "fp8");
    if (!found.empty()) return found;
  }
  static constexpr std::string_view k_pref_i8[] = {
      "qwen3vl_4b_int8_convrot.safetensors",
      "qwen_3_vl_4b_int8_convrot.safetensors",
      "qwen3vl_4b_bf16.safetensors",
      "qwen_3_vl_4b_bf16.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref_i8, "qwen3", "4b", "fp8", "8b");
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty()) {
    if (!is_tokenizer_dir(base.tokenizer)) {
      throw parse::ValidationError(base.tokenizer.string() + ": missing tokenizer.json or vocab.json+merges.txt",
                                   "tokenizer");
    }
    return base.tokenizer;
  }
  std::vector<fs::path> cands;
  if (!base.text_encoder.empty()) {
    const fs::path te_dir = base.text_encoder.parent_path();
    cands.push_back(te_dir / "tokenizer");
    cands.push_back(te_dir / "qwen2-tokenizer");
  }
  if (!base.checkpoint.empty()) {
    const fs::path root = base.checkpoint.parent_path().parent_path();
    cands.push_back(root / "tokenizer");
  }
  const fs::path exe_dir = os::executable_dir();
  if (!exe_dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer", "../../assets/qwen2-tokenizer",
                            "../../../assets/qwen2-tokenizer"}) {
      cands.push_back(exe_dir / rel);
    }
  }
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  for (const auto& r : roots) {
    cands.push_back(r.dir / "text_encoders" / "qwen2-tokenizer");
    cands.push_back(r.dir / "qwen2-tokenizer");
    cands.push_back(r.dir / "tokenizer");
  }
#ifdef TELA_ASSETS_DIR
  cands.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  cands.push_back("native/assets/qwen2-tokenizer");
  cands.push_back("assets/qwen2-tokenizer");
  for (const fs::path& d : cands) {
    if (is_tokenizer_dir(d)) return d;
  }
  throw parse::ValidationError("krea2: Qwen tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
}

std::vector<float> build_sigmas(int steps, float shift) {
  if (steps <= 0) throw parse::ValidationError("krea2: steps must be positive", "steps");
  const double exp_mu = std::exp(static_cast<double>(shift));
  constexpr int k_timesteps = 10000;
  auto sigma_at_idx = [&](int idx_1_based) -> float {
    const double t = static_cast<double>(idx_1_based) / static_cast<double>(k_timesteps);
    if (t >= 1.0) return 1.0f;
    if (t <= 0.0) return 0.0f;
    return static_cast<float>(exp_mu / (exp_mu + (1.0 / t - 1.0)));
  };
  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1u);
  const double ss = static_cast<double>(k_timesteps) / static_cast<double>(steps);
  for (int x = 0; x < steps; ++x) {
    const int offset = 1 + static_cast<int>(static_cast<double>(x) * ss);
    const int idx = std::clamp(k_timesteps + 1 - offset, 1, k_timesteps);
    sigmas[static_cast<std::size_t>(x)] = sigma_at_idx(idx);
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0f;
  return sigmas;
}

}  // namespace tela::models::krea2
