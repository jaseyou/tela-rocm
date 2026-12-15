#include "models/qwen_image21/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "models/common/quantize.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

namespace fs = std::filesystem;
using parse::ascii_lower;
using parse::fail;
using parse::split_pair;
using parse::toggle;

std::optional<std::string> detect_prefix(const Safetensors& st) {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model.", "transformer."}) {
    const std::string p(pfx);
    if (st.has(p + "txt_in.text_norm.weight") && st.has(p + "modulation.1.weight") &&
        st.has(p + "norm_out.linear.weight") && st.has(p + "proj_out.weight")) {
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

double sinc(double x) noexcept {
  if (std::abs(x) < 1e-12) return 1.0;
  const double px = std::numbers::pi * x;
  return std::sin(px) / px;
}

double lanczos3(double x) noexcept {
  const double ax = std::abs(x);
  if (ax >= 3.0) return 0.0;
  return sinc(ax) * sinc(ax / 3.0);
}

}  // namespace

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
      {.key = "shift", .kind = OptionKind::number, .http = HttpPolicy::allow},
      {.key = "turbo", .kind = OptionKind::text, .http = HttpPolicy::allow},
      {.key = "ref-res", .kind = OptionKind::integer, .http = HttpPolicy::allow},
      {.key = "prefix-cache", .kind = OptionKind::flag, .http = HttpPolicy::allow},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  const auto pfx_opt = detect_prefix(st);
  if (!pfx_opt) return std::nullopt;
  const std::string& pfx = *pfx_opt;

  ArchConfig cfg;
  cfg.prefix = pfx;

  const TensorView& txt_norm = quant::require_tensor(st, pfx + "txt_in.text_norm.weight", "checkpoint");
  const TensorView& img_in = quant::require_tensor(st, pfx + "img_in.weight", "checkpoint");
  const TensorView& proj_out = quant::require_tensor(st, pfx + "proj_out.weight", "checkpoint");
  const TensorView& mod_w = quant::require_tensor(st, pfx + "modulation.1.weight", "checkpoint");

  if (txt_norm.shape.size() != 1 || txt_norm.shape[0] <= 0)
    bad_ckpt(st, "txt_in.text_norm.weight must be 1-D");
  cfg.context_in_dim = static_cast<int>(txt_norm.shape[0]);

  if (img_in.shape.size() != 2 || img_in.shape[0] <= 0 || img_in.shape[1] <= 0)
    bad_ckpt(st, "img_in.weight must be 2-D [inner_dim, in_channels]");
  cfg.inner_dim = static_cast<int>(img_in.shape[0]);
  cfg.in_channels = static_cast<int>(img_in.shape[1]);

  if (proj_out.shape.size() != 2 || proj_out.shape[1] != cfg.inner_dim || proj_out.shape[0] <= 0)
    bad_ckpt(st, "proj_out.weight must have shape [out_channels, inner_dim]");
  cfg.out_channels = static_cast<int>(proj_out.shape[0]);

  if (mod_w.shape.size() != 2 || mod_w.shape[0] != 4 * cfg.inner_dim || mod_w.shape[1] != cfg.inner_dim)
    bad_ckpt(st, "modulation.1.weight must have shape [4*inner_dim, inner_dim]");

  cfg.num_layers = 0;
  while (st.has(pfx + "transformer_blocks." + std::to_string(cfg.num_layers) + ".attn.to_q.weight")) {
    ++cfg.num_layers;
  }
  if (cfg.num_layers <= 0) bad_ckpt(st, "no contiguous transformer_blocks.<i>.attn.to_q.weight found");

  const std::string b0 = pfx + "transformer_blocks.0.";
  const TensorView& nq0 = quant::require_tensor(st, b0 + "attn.norm_q.weight", "checkpoint");
  if (nq0.shape.size() != 1 || nq0.shape[0] != k_head_dim)
    bad_ckpt(st, "Qwen-Image 2.1 requires head_dim == 128");
  cfg.head_dim = static_cast<int>(nq0.shape[0]);
  if ((cfg.inner_dim % cfg.head_dim) != 0) bad_ckpt(st, "inner_dim not divisible by head_dim");
  cfg.num_heads = cfg.inner_dim / cfg.head_dim;

  if (st.has(b0 + "img_mlp.gate_up.weight")) {
    cfg.fused_mlp = true;
    const TensorView& gu = st.at(b0 + "img_mlp.gate_up.weight");
    if (gu.shape.size() != 2 || gu.shape[1] != cfg.inner_dim || (gu.shape[0] & 1) != 0)
      bad_ckpt(st, "invalid img_mlp.gate_up.weight shape");
    cfg.mlp_hidden = static_cast<int>(gu.shape[0] / 2);
  } else if (st.has(b0 + "img_mlp.gate_layer.weight") && st.has(b0 + "img_mlp.proj.weight")) {
    cfg.fused_mlp = false;
    const TensorView& gl = st.at(b0 + "img_mlp.gate_layer.weight");
    if (gl.shape.size() != 2 || gl.shape[1] != cfg.inner_dim)
      bad_ckpt(st, "invalid img_mlp.gate_layer.weight shape");
    cfg.mlp_hidden = static_cast<int>(gl.shape[0]);
  } else {
    bad_ckpt(st, "missing img_mlp.gate_up.weight or img_mlp.gate_layer/proj.weight");
  }

  // Turbo 自动探测：ComfyUI Turbo 权重带有 comfy_attention.config 或文件名含 turbo。
  const std::string fname_low = ascii_lower(st.path().filename().string());
  cfg.is_turbo = st.has(pfx + "transformer_blocks.1.attn.comfy_attention.config") ||
                 (fname_low.find("turbo") != std::string::npos);

  const TensorView& q0 = st.at(b0 + "attn.to_q.weight");
  if (q0.dtype == Dtype::i8) {
    cfg.ckpt_format = linear::Format::int8;
    try {
      quant::verify_convrot_256(st, b0 + "attn.to_q", cfg.inner_dim);
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "checkpoint");
    }
  } else if (q0.dtype == Dtype::bf16 || q0.dtype == Dtype::f16 || q0.dtype == Dtype::f32) {
    cfg.ckpt_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, "unsupported weight dtype " + std::string(dtype_name(q0.dtype)));
  }

  return cfg;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  engine::ModelSpec ms{};
  ms.family = "qwen_image21";
  ms.total_blocks = arch->num_layers;
  ms.spatial_multiple = k_spatial_multiple;
  ms.latent_channels = arch->in_channels;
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
  if (!base.dials.empty()) throw parse::ValidationError("qwen_image21: --dial is not supported", "dial");
  if (!base.controlnet.empty() || !base.control.empty())
    throw parse::ValidationError("qwen_image21: --controlnet is not supported", "controlnet");
  if (base.overrides.weights && *base.overrides.weights != linear::Format::bf16 &&
      *base.overrides.weights != linear::Format::int8) {
    throw parse::ValidationError("qwen_image21: --quant dit supports only bf16 or int8", "quant");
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
    } else if (key == "turbo") {
      const std::string low = ascii_lower(value);
      if (low == "auto") opts.turbo = TurboMode::auto_;
      else if (low == "on" || low == "true" || low == "1") opts.turbo = TurboMode::on;
      else if (low == "off" || low == "false" || low == "0") opts.turbo = TurboMode::off;
      else fail("turbo", value, "must be auto, on, or off");
    } else if (key == "ref-res" || key == "ref_res") {
      try {
        std::size_t end = 0;
        const int v = std::stoi(std::string(value), &end);
        if (end != value.size() || v < 0 || v > 4096) throw std::invalid_argument("invalid");
        opts.ref_resolution = v;
      } catch (const std::exception&) {
        fail("ref-res", value, "must be an integer in [0, 4096]");
      }
    } else if (key == "prefix-cache" || key == "prefix_cache") {
      opts.prefix_cache = toggle("prefix-cache", value);
    } else {
      fail(key, value, "unsupported Qwen-Image 2.1 option (allowed: vae, shift, turbo, ref-res, prefix-cache)");
    }
  }
  return opts;
}

linear::Format resolve_weight_format(const ArchConfig& arch, const Options& opts) {
  if (!opts.dit_quant) return arch.ckpt_format;
  const linear::Format req = *opts.dit_quant;
  if (req != linear::Format::bf16 && req != linear::Format::int8) {
    throw parse::ValidationError("qwen_image21: --quant dit supports only bf16 or int8", "quant");
  }
  if (arch.ckpt_format == linear::Format::int8 && req == linear::Format::bf16) {
    throw parse::ValidationError("qwen_image21: checkpoint is pre-quantized INT8; --quant dit=bf16 requires BF16 weights",
                                 "quant");
  }
  if (req == linear::Format::int8 && ((arch.inner_dim % 256) != 0 || (arch.mlp_hidden % 256) != 0)) {
    throw parse::ValidationError("qwen_image21: INT8 requires inner_dim and mlp_hidden divisible by 256", "quant");
  }
  return req;
}

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "qwen_image_2.1_vae_bf16.safetensors",
      "qwen_image_2.1_vae.safetensors",
      "qwen21_vae.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "qwen_image21 vae", k_pref, "qwen_image_2.1", "vae",
                                  "vae", emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty())
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  if (opts.has_explicit_text_precision && opts.text_precision == text_encoder::WeightPrecision::bf16) {
    static constexpr std::string_view k_pref_bf16[] = {
        "qwen3vl_8b_bf16.safetensors",
        "qwen_3_vl_8b_bf16.safetensors",
    };
    const fs::path found = quant::find_matching_safetensors(search, k_folders, k_pref_bf16, "qwen3", "8b", "int8", "fp8");
    if (!found.empty()) return found;
  }
  static constexpr std::string_view k_pref_i8[] = {
      "qwen3vl_8b_int8_convrot.safetensors",
      "qwen_3_vl_8b_int8_convrot.safetensors",
      "qwen3vl_8b_bf16.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref_i8, "qwen3", "8b", "fp8", "32b");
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
  throw parse::ValidationError("qwen_image21: Qwen3 tokenizer not found (pass --tokenizer <dir>)", "tokenizer");
}

std::vector<float> build_sigmas(int steps, int height, int width, bool is_turbo, std::optional<float> explicit_shift) {
  if (steps <= 0) throw parse::ValidationError("qwen_image21: steps must be positive", "steps");
  if (is_turbo && steps == 8 && !explicit_shift.has_value()) {
    return std::vector<float>(k_turbo_sigmas_8.begin(), k_turbo_sigmas_8.end());
  }

  // 1:1 复刻 ComfyUI ModelSamplingFlux + simple_scheduler（10000 级查表）
  // QwenImage21 动态 shift：base 0.5 @ 256 tokens，max 0.9 @ 8192 tokens（1024x1024 -> 4096 tokens -> mu = 0.6935）
  double mu = 0.69;
  if (explicit_shift.has_value()) {
    mu = static_cast<double>(*explicit_shift);
  } else {
    const double tokens = static_cast<double>(width / k_vae_scale) * static_cast<double>(height / k_vae_scale);
    constexpr double x1 = 256.0;
    constexpr double x2 = 8192.0;
    const double slope = (static_cast<double>(k_default_max_shift) - static_cast<double>(k_default_base_shift)) / (x2 - x1);
    mu = static_cast<double>(k_default_base_shift) + slope * (tokens - x1);
  }
  const double exp_mu = std::exp(mu);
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

std::pair<int, int> compute_ref_size(int src_w, int src_h, int resolution) {
  int w = 0, h = 0;
  if (resolution > 0) {
    const double ratio = static_cast<double>(src_w) / static_cast<double>(src_h);
    w = static_cast<int>(std::llround(std::sqrt(double(resolution) * double(resolution) * ratio) / 32.0)) * 32;
    h = static_cast<int>(std::llround(std::sqrt(double(resolution) * double(resolution) / ratio) / 32.0)) * 32;
  } else {
    w = static_cast<int>(std::llround(static_cast<double>(src_w) / 32.0)) * 32;
    h = static_cast<int>(std::llround(static_cast<double>(src_h) / 32.0)) * 32;
  }
  return {std::max(32, w), std::max(32, h)};
}

std::vector<std::uint8_t> resize_rgb_lanczos(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h) {
  if (src_w == dst_w && src_h == dst_h) {
    return std::vector<std::uint8_t>(src, src + std::size_t(src_w) * src_h * 3);
  }
  // 分离式双通道 Lanczos-3（对齐 PIL Image.Resampling.LANCZOS）
  auto build_weights = [](int in_len, int out_len, std::vector<int>& starts, std::vector<int>& counts,
                          std::vector<float>& weights) {
    const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
    const double filter_scale = std::max(1.0, scale);
    const double support = 3.0 * filter_scale;
    starts.resize(static_cast<std::size_t>(out_len));
    counts.resize(static_cast<std::size_t>(out_len));
    weights.clear();
    for (int o = 0; o < out_len; ++o) {
      const double center = (static_cast<double>(o) + 0.5) * scale;
      const int lo = std::max(0, static_cast<int>(std::floor(center - support)));
      const int hi = std::min(in_len, static_cast<int>(std::ceil(center + support)));
      starts[static_cast<std::size_t>(o)] = lo;
      counts[static_cast<std::size_t>(o)] = hi - lo;
      const std::size_t w0 = weights.size();
      double sum = 0.0;
      for (int i = lo; i < hi; ++i) {
        const double w = lanczos3((static_cast<double>(i) + 0.5 - center) / filter_scale);
        weights.push_back(static_cast<float>(w));
        sum += w;
      }
      if (sum > 0.0) {
        for (std::size_t k = w0; k < weights.size(); ++k) weights[k] = static_cast<float>(weights[k] / sum);
      }
    }
  };

  std::vector<int> x_starts, x_counts, y_starts, y_counts;
  std::vector<float> x_weights, y_weights;
  build_weights(src_w, dst_w, x_starts, x_counts, x_weights);
  build_weights(src_h, dst_h, y_starts, y_counts, y_weights);

  // 水平 pass: [src_h, dst_w, 3]
  std::vector<float> tmp(std::size_t(src_h) * dst_w * 3, 0.0f);
  for (int y = 0; y < src_h; ++y) {
    const std::uint8_t* row_in = src + std::size_t(y) * src_w * 3;
    float* row_out = tmp.data() + std::size_t(y) * dst_w * 3;
    std::size_t w_off = 0;
    for (int x = 0; x < dst_w; ++x) {
      const int lo = x_starts[static_cast<std::size_t>(x)];
      const int cnt = x_counts[static_cast<std::size_t>(x)];
      float r = 0.f, g = 0.f, b = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const float wt = x_weights[w_off + static_cast<std::size_t>(k)];
        const std::uint8_t* p = row_in + std::size_t(lo + k) * 3;
        r += wt * float(p[0]);
        g += wt * float(p[1]);
        b += wt * float(p[2]);
      }
      w_off += static_cast<std::size_t>(cnt);
      row_out[std::size_t(x) * 3 + 0] = r;
      row_out[std::size_t(x) * 3 + 1] = g;
      row_out[std::size_t(x) * 3 + 2] = b;
    }
  }

  // 垂直 pass: [dst_h, dst_w, 3]
  std::vector<std::uint8_t> dst(std::size_t(dst_h) * dst_w * 3);
  std::size_t wy_off = 0;
  for (int y = 0; y < dst_h; ++y) {
    const int lo = y_starts[static_cast<std::size_t>(y)];
    const int cnt = y_counts[static_cast<std::size_t>(y)];
    std::uint8_t* row_out = dst.data() + std::size_t(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      float r = 0.f, g = 0.f, b = 0.f;
      for (int k = 0; k < cnt; ++k) {
        const float wt = y_weights[wy_off + static_cast<std::size_t>(k)];
        const float* p = tmp.data() + (std::size_t(lo + k) * dst_w + x) * 3;
        r += wt * p[0];
        g += wt * p[1];
        b += wt * p[2];
      }
      row_out[std::size_t(x) * 3 + 0] = static_cast<std::uint8_t>(std::clamp(int(std::lround(r)), 0, 255));
      row_out[std::size_t(x) * 3 + 1] = static_cast<std::uint8_t>(std::clamp(int(std::lround(g)), 0, 255));
      row_out[std::size_t(x) * 3 + 2] = static_cast<std::uint8_t>(std::clamp(int(std::lround(b)), 0, 255));
    }
    wy_off += static_cast<std::size_t>(cnt);
  }
  return dst;
}

}  // namespace tela::models::qwen_image21
