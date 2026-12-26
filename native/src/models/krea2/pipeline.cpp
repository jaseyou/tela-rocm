#include "text/tokenizer.h"
#include "models/krea2/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/common/codec_retain.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/common/codec_retain.h"
#include "models/common/wan_image_vae.h"
#include "models/krea2/config.h"
#include "models/krea2/dit.h"
#include "models/krea2/kernels/ops.h"
#include "models/krea2/options.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/tokens.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::krea2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

text_encoder::WeightPrecision resolve_text_precision(const fs::path& te_path, const Options& opts) {
  if (opts.has_explicit_text_precision) return opts.text_precision;
  const Safetensors st(te_path);
  if (text_encoder::is_nvfp4_checkpoint(st)) return text_encoder::WeightPrecision::nvfp4;
  if (text_encoder::is_w4a8_checkpoint(st)) return text_encoder::WeightPrecision::w4a8;
  if (text_encoder::is_bf16_checkpoint(st)) return text_encoder::WeightPrecision::bf16;
  return text_encoder::WeightPrecision::int8;
}

bool lora_files_equal(std::span<const lora::File> a, std::span<const lora::File> b) noexcept {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].path != b[i].path || a[i].strength != b[i].strength || a[i].apply != b[i].apply) return false;
  }
  return true;
}

struct EncodedTaps {
  std::vector<__nv_bfloat16> taps;  // [l_text, 12, hidden] BF16
  int l_text = 0;
};

// 1:1 复刻 ComfyUI Krea2Tokenizer + Krea2TEModel（Qwen3-VL-4B 12 层 tap + 剥离 system + user\n 前缀）
EncodedTaps encode_krea2_prompt(text_encoder::Encoder& enc, const std::string& prompt, cudaStream_t stream) {
  const text_encoder::Config& cfg = text_encoder::config(enc);
  const text::Tokenizer& tok = text_encoder::tokenizer(enc);

  text_encoder::Tokens toks{};
  if (prompt.starts_with("<|im_start|>") || prompt.starts_with("<|start_header_id|>")) {
    text_encoder::append_text(toks, tok, prompt);
  } else {
    text_encoder::append_text(toks, tok, k_system_prompt);
    text_encoder::append_text(toks, tok, "<|im_start|>user\n");
    if (!prompt.empty()) {
      text_encoder::append_text(toks, tok, prompt);
    }
    text_encoder::append_text(toks, tok, "<|im_end|>\n<|im_start|>assistant\n");
  }

  text_encoder::TapBatch batch{};
  batch.ids = toks.ids;
  batch.tap_layers = k_qwen3vl_tap_layers;
  batch.apply_final_norm_on_last = false;

  // encode_taps 返回 [12, total_tokens, hidden]
  const std::vector<__nv_bfloat16> raw_taps = text_encoder::encode_taps(enc, batch, stream);
  const int total_tokens = static_cast<int>(toks.ids.size());
  const int hidden = cfg.hidden;
  constexpr int n_layers = static_cast<int>(k_qwen3vl_tap_layers.size());
  TELA_CHECK(raw_taps.size() == std::size_t(n_layers) * total_tokens * hidden,
             "krea2: encode_taps output size mismatch");

  // 1:1 复刻 comfy/text_encoders/krea2.py:43-56
  int template_end = -1;
  int count_im_start = 0;
  for (int i = 0; i < total_tokens; ++i) {
    if (toks.ids[static_cast<std::size_t>(i)] == k_im_start_id && count_im_start < 2) {
      template_end = i;
      ++count_im_start;
    }
  }
  if (template_end >= 0 && total_tokens > template_end + 3 &&
      toks.ids[static_cast<std::size_t>(template_end + 1)] == k_user_id &&
      toks.ids[static_cast<std::size_t>(template_end + 2)] == k_newline_id) {
    template_end += 3;
  }
  const int start_tok = (template_end >= 0 && template_end < total_tokens) ? template_end : 0;
  const int l_text = total_tokens - start_tok;
  TELA_CHECK(l_text > 0, "krea2: empty prompt after stripping template prefix");

  // 转置 [12, total_tokens, hidden] -> [l_text, 12, hidden]
  EncodedTaps out{};
  out.l_text = l_text;
  out.taps.resize(std::size_t(l_text) * n_layers * hidden);
  const std::size_t row_bytes = std::size_t(hidden) * sizeof(__nv_bfloat16);
  for (int t = 0; t < l_text; ++t) {
    const int src_tok = start_tok + t;
    for (int l = 0; l < n_layers; ++l) {
      const __nv_bfloat16* src = raw_taps.data() + (std::size_t(l) * total_tokens + src_tok) * hidden;
      __nv_bfloat16* dst = out.taps.data() + (std::size_t(t) * n_layers + l) * hidden;
      std::memcpy(dst, src, row_bytes);
    }
  }
  return out;
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path vae_path;
  fs::path te_path;
  fs::path tok_path;
  fs::path spill_dir;
  ArchConfig arch{};
  linear::Format target_format = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision = text_encoder::WeightPrecision::int8;
  std::vector<lora::File> loras;
  Options opts{};
  std::string prompt_neg;
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool is_oneshot = false;
  bool preload_aux = false;
};

class Krea2Pipeline final : public engine::Pipeline {
 public:
  Krea2Pipeline() = default;
  ~Krea2Pipeline() noexcept override { release_vram_impl(); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec ms{};
    ms.family = "krea2";
    ms.total_blocks = arch_.layers;
    ms.spatial_multiple = k_spatial_multiple;
    ms.latent_channels = arch_.channels;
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

  engine::RenderMeta meta() const override {
    engine::RenderMeta m{};
    m.family = "krea2";
    m.model = ckpt_path_.empty() ? "krea2" : ckpt_path_.filename().string();
    m.quant = (target_format_ == linear::Format::int8) ? "int8" : "bf16";
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.vram_bytes() + (text_enc_ ? text_encoder::vram_bytes(*text_enc_) : 0);
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    st.has_aux_stages = true;
    st.preload_requested = preload_aux_;
    st.aux_resident = (text_enc_ != nullptr);
    st.aux_tier = text_enc_ ? text_encoder::host_tier(*text_enc_) : os::HostTier::none;
    st.host_resident_bytes =
        dit_.host_shadow_bytes() + (text_enc_ ? text_encoder::host_allocated_bytes(*text_enc_) : 0);
    st.spill_bytes = dit_.spill_bytes() + (text_enc_ ? text_encoder::host_spill_bytes(*text_enc_) : 0);
    st.aux_evictions = aux_evictions_;
    st.heap_parks = heap_parks_;
    st.degraded_reason = degraded_reason_;
    return st;
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;
    validate(base);

    ConfigurePlan plan;
    plan.device = base.device;
    plan.ckpt_path = base.checkpoint;
    plan.opts = parse(base);
    plan.prompt_neg = base.prompt_neg;
    plan.vae_path = resolve_vae_path(base, plan.opts);
    plan.te_path = resolve_text_encoder_path(base, plan.opts);
    plan.tok_path = resolve_tokenizer_path(base);
    plan.spill_dir = base.has_explicit_spill_dir ? base.spill_dir : parse::default_spill_dir();
    plan.vram_budget_bytes = base.vram_budget_bytes;
    plan.cuda_graph = base.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.is_oneshot = base.is_oneshot;
    plan.preload_aux = base.is_preload_codecs;
    plan.loras = base.loras;

    if (plan.ckpt_path.empty()) throw parse::ValidationError("krea2: checkpoint path is empty", "checkpoint");
    if (plan.vae_path.empty())
      throw parse::ValidationError("krea2: WanVAE 2.1 (qwen_image_vae.safetensors) not found (pass --option vae=<path>)",
                                   "vae");
    if (plan.te_path.empty())
      throw parse::ValidationError("krea2: Qwen3-VL-4B text encoder not found (pass --text-encoder <path>)",
                                   "text-encoder");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt) {
      throw parse::ValidationError(plan.ckpt_path.string() + ": not a Krea 2 checkpoint", "checkpoint");
    }
    plan.arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan.arch, plan.opts);
    plan.te_precision = resolve_text_precision(plan.te_path, plan.opts);

    {
      const Safetensors vae_st(plan.vae_path);
      const auto vcfg = wan_img_vae::Config::probe(vae_st);
      if (!vcfg || vcfg->kind != wan_img_vae::Kind::wan21_16ch) {
        throw parse::ValidationError(plan.vae_path.string() + ": expected WanVAE 2.1 16-channel VAE", "vae");
      }
    }
    {
      const Safetensors te_st(plan.te_path);
      if (!text_encoder::is_qwen3vl_checkpoint(te_st)) {
        throw parse::ValidationError(plan.te_path.string() + ": not a Qwen3-VL checkpoint", "text-encoder");
      }
      const text_encoder::Config te_cfg = text_encoder::Config::load(te_st);
      if (te_cfg.hidden != plan.arch.txtdim || te_cfg.layers <= k_qwen3vl_tap_layers.back()) {
        throw parse::ValidationError(std::format("krea2: text encoder hidden={} layers={} incompatible with Krea 2 (expected hidden={} layers>=36)",
                                                 te_cfg.hidden, te_cfg.layers, plan.arch.txtdim),
                                     "text-encoder");
      }
    }

    if (configured_ && plan.device == device_ && plan.ckpt_path == ckpt_path_ && plan.vae_path == vae_path_ &&
        plan.te_path == te_path_ && plan.tok_path == tok_path_ && plan.arch == arch_ &&
        plan.target_format == target_format_ && plan.te_precision == te_precision_ &&
        lora_files_equal(plan.loras, loras_)) {
      plan.action = (plan.vram_budget_bytes == vram_budget_bytes_) ? WeightAction::keep : WeightAction::rebudget;
    } else {
      plan.action = WeightAction::reload;
    }

    gpu::DeviceGuard dg(plan.device);
    if (plan.action == WeightAction::keep) {
      opts_ = plan.opts;
      prompt_neg_ = std::move(plan.prompt_neg);
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      preload_aux_ = plan.preload_aux;
      return;
    }
    if (plan.action == WeightAction::rebudget) {
      vram_budget_bytes_ = plan.vram_budget_bytes;
      opts_ = plan.opts;
      prompt_neg_ = std::move(plan.prompt_neg);
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      preload_aux_ = plan.preload_aux;
      if (dit_.is_loaded()) dit_.rebudget(vram_budget_bytes_, stream);
      return;
    }

    release_vram_impl();
    device_ = plan.device;
    ckpt_path_ = std::move(plan.ckpt_path);
    vae_path_ = std::move(plan.vae_path);
    te_path_ = std::move(plan.te_path);
    tok_path_ = std::move(plan.tok_path);
    spill_dir_ = std::move(plan.spill_dir);
    gpu_name_ = gpu::device_name(device_);
    cc_ = profile.facts.cc;
    arch_ = plan.arch;
    target_format_ = plan.target_format;
    te_precision_ = plan.te_precision;
    loras_ = std::move(plan.loras);
    opts_ = plan.opts;
    prompt_neg_ = std::move(plan.prompt_neg);
    vram_budget_bytes_ = plan.vram_budget_bytes;
    cuda_graph_ = plan.cuda_graph;
    is_oneshot_ = plan.is_oneshot;
    preload_aux_ = plan.preload_aux;
    dit_.set_device(device_);
    vae_.set_device(device_);
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(configured_, "krea2: configure() must be called before render()");
    gpu::DeviceGuard dg(device_);
    throw_if_cancelled(cancel_flag_);

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(device_)); };
    sample_peak();

    const std::string prompt = (in.prompt != nullptr) ? std::string(in.prompt) : std::string{};
    const std::string neg_prompt =
        (in.prompt_neg != nullptr && in.prompt_neg[0] != '\0') ? std::string(in.prompt_neg) : prompt_neg_;

    const int steps = (opts_.steps > 0) ? opts_.steps : k_default_steps;
    float cfg_scale = k_default_cfg;
    if (in.cfg_scale > 0.0f) cfg_scale = in.cfg_scale;
    else if (opts_.has_explicit_cfg) cfg_scale = opts_.cfg_scale;
    if (cfg_scale < 1.0f) cfg_scale = 1.0f;
    const bool use_cfg = (cfg_scale > 1.0001f);

    const int out_w = (in.width > 0) ? in.width : k_default_width;
    const int out_h = (in.height > 0) ? in.height : k_default_height;
    if ((out_w % k_spatial_multiple) != 0 || (out_h % k_spatial_multiple) != 0) {
      throw parse::ValidationError(
          std::format("krea2: width ({}) and height ({}) must be multiples of {}", out_w, out_h, k_spatial_multiple),
          "size");
    }
    const int lat_h = out_h / k_vae_scale;
    const int lat_w = out_w / k_vae_scale;

    engine::ProgressMeta pm{
        .gpu_name = gpu_name_.empty() ? nullptr : gpu_name_.c_str(),
        .quant = (target_format_ == linear::Format::int8) ? "INT8" : "BF16",
        .cc = cc_,
        .resident_blocks = dit_.is_loaded() ? dit_.resident_blocks() : arch_.layers,
        .total_blocks = arch_.layers,
        .vram_budget = vram_budget_bytes_,
    };
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps, 0, arch_.layers, out_w, out_h, 1, pm);

    // 1. Qwen3-VL-4B 12 层 tap 编码
    const auto t_enc0 = Clock::now();
    EncodedTaps pos_taps{};
    EncodedTaps neg_taps{};
    {
      perf::Range nvtx_te("krea2_qwen3vl_4b");
      if (dit_.is_loaded() && dit_.vram_mapped_bytes() > 0 &&
          vram::usable_bytes(device_, 0, vram_budget_bytes_) < (std::size_t(4) << 30)) {
        if (dit_.free_vram(stream)) {
          ++heap_parks_;
          perf::state().record_heap_park("te_vram");
        }
      }
      if (!text_enc_) {
        text_encoder::OpenOptions te_opts{};
        te_opts.precision = te_precision_;
        te_opts.load_vision = false;
        te_opts.spill_dir = spill_dir_;
        te_opts.vram_budget_bytes = vram_budget_bytes_;
        te_opts.allow_vram_cache = false;
        text_enc_ = text_encoder::open(te_path_, tok_path_, te_opts);
      }

      pos_taps = encode_krea2_prompt(*text_enc_, prompt, stream);
      if (use_cfg) {
        neg_taps = encode_krea2_prompt(*text_enc_, neg_prompt, stream);
      }
      sample_peak();
      text_encoder::release_vram(*text_enc_);
      text_encoder::release_scratch(*text_enc_);

      if (is_oneshot_) {
        text_enc_.reset();
      } else {
        const std::size_t te_ram = text_encoder::host_allocated_bytes(*text_enc_);
        const std::size_t peer_ram = dit_.host_shadow_bytes();
        const std::size_t extra_ram =
            (te_ram > 0) ? peer_ram : vram::sat_add(text_encoder::estimate_host_bytes(te_path_, te_precision_), peer_ram);
        os::HostBudget hb = cuda::probe_host_budget(device_);
        const std::size_t usable_vram = vram::usable_bytes(device_, 0, vram_budget_bytes_);
        const vram::CodecRetain retain = vram::eval_codec_retention(extra_ram, hb, usable_vram, std::size_t(0), preload_aux_, false);
        if (retain != vram::CodecRetain::keep) {
          text_enc_.reset();
          ++aux_evictions_;
          perf::state().record_text_eviction();
          degraded_reason_ = (retain == vram::CodecRetain::vram_tight) ? "vram_tight" : "host_ram_insufficient";
        } else {
          degraded_reason_ = "";
        }
      }
    }
    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, steps, 0, arch_.layers, out_w, out_h, 1, pm);

    // 2. 加载 Krea 2 DiT + 预计算时间表 + 运行 txtfusion 适配器
    throw_if_cancelled(cancel_flag_);
    const auto t_pack0 = Clock::now();
    if (!dit_.is_loaded()) {
      auto dit_st = std::make_shared<const Safetensors>(ckpt_path_);
      dit_.load(dit_st, arch_, target_format_, loras_, vram_budget_bytes_, spill_dir_, stream);
    }

    const std::vector<float> sigmas = build_sigmas(steps, opts_.shift);
    std::vector<float> step_ts(static_cast<std::size_t>(steps));
    std::vector<float> step_deltas(static_cast<std::size_t>(steps));
    for (int s = 0; s < steps; ++s) {
      step_ts[static_cast<std::size_t>(s)] = sigmas[static_cast<std::size_t>(s)];
      step_deltas[static_cast<std::size_t>(s)] = sigmas[static_cast<std::size_t>(s + 1)] - sigmas[static_cast<std::size_t>(s)];
    }

    dit_.prepare_timesteps(step_ts, stream);
    {
      CondSpec cpos{.taps_host = pos_taps.taps.data(), .l_text = pos_taps.l_text, .lat_h = lat_h, .lat_w = lat_w};
      dit_.prepare_conditioning(0, cpos, stream);
      if (use_cfg) {
        CondSpec cneg{.taps_host = neg_taps.taps.data(), .l_text = neg_taps.l_text, .lat_h = lat_h, .lat_w = lat_w};
        dit_.prepare_conditioning(1, cneg, stream);
      }
    }
    res.pack_ms = elapsed_ms(t_pack0);

    const int resident_blocks = dit_.resident_blocks();
    pm.resident_blocks = resident_blocks;
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps, 0, arch_.layers, out_w, out_h, 1, pm);

    // 3. Euler 采样循环（支持可选 CFG 与全常驻 HIP Graph）
    const std::size_t z_elems = std::size_t(arch_.channels) * lat_h * lat_w;
    Arena z_arena, v_cond_arena, v_uncond_arena;
    z_arena.resize(z_elems * sizeof(float));
    v_cond_arena.resize(z_elems * sizeof(float));
    if (use_cfg) v_uncond_arena.resize(z_elems * sizeof(float));

    auto* z_dev = reinterpret_cast<float*>(z_arena.at(0));
    auto* v_cond_dev = reinterpret_cast<float*>(v_cond_arena.at(0));
    auto* v_uncond_dev = use_cfg ? reinterpret_cast<float*>(v_uncond_arena.at(0)) : nullptr;

    kernels::fill_normal_philox(z_dev, z_elems, in.seed, stream);

    const auto t_sample0 = Clock::now();
    res.step_ms.reserve(static_cast<std::size_t>(steps));
    gpu::Event step_done = gpu::Event::create();
    for (int s = 0; s < steps; ++s) {
      throw_if_cancelled(cancel_flag_);
      const auto t_s0 = Clock::now();
      {
        perf::Range nvtx_step("krea2_dit_step");
        dit_.evaluate_step(0, s, z_dev, v_cond_dev, cuda_graph_, stream);
        if (use_cfg) {
          dit_.evaluate_step(1, s, z_dev, v_uncond_dev, cuda_graph_, stream);
          kernels::cfg_combine_f32(v_cond_dev, v_uncond_dev, cfg_scale, v_cond_dev, z_elems, stream);
        }
        kernels::euler_step_f32(z_dev, v_cond_dev, step_deltas[static_cast<std::size_t>(s)], z_elems, stream);
        step_done.record(stream);
        gpu::sync_diagnostic(step_done);
      }
      const double ms = elapsed_ms(t_s0);
      res.step_ms.push_back(ms);
      sample_peak();
      pm.stage_ms = ms;
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, s, steps, arch_.layers, arch_.layers, out_w, out_h, 1, pm);
    }
    res.sample_ms = elapsed_ms(t_sample0);
    v_cond_arena.release();
    v_uncond_arena.release();

    // 4. WanVAE 2.1 (16ch 8x) 解码（超 2.5MP 或显存紧绷自动 512/64 羽化分块）
    const auto t_dec0 = Clock::now();
    pm.dit_ms = res.sample_ms;
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, steps, steps, 0, arch_.layers, out_w, out_h, 1, pm);

    const std::size_t est_dec_need =
        std::min<std::size_t>(std::size_t(out_h) * out_w, std::size_t(1024) * 1024) * 96u * 8u + (std::size_t(1) << 30);
    if (vram::usable_bytes(device_, 0, vram_budget_bytes_) < est_dec_need) {
      gpu::sync_setup(stream);
      if (is_oneshot_) {
        dit_.release_vram();
      } else if (dit_.free_vram(stream)) {
        ++heap_parks_;
        perf::state().record_heap_park("vae_vram");
      }
    }

    std::vector<std::uint8_t> final_rgb;
    {
      perf::Range nvtx_vae("krea2_vae_decode");
      if (!vae_.has_decoder()) {
        const Safetensors vae_st(vae_path_);
        vae_.load_decoder(vae_st, stream);
      }
      final_rgb = vae_.decode_device(z_dev, lat_h, lat_w, vram_budget_bytes_, stream);
      sample_peak();
      z_arena.release();
      if (is_oneshot_ || vram::usable_bytes(device_, 0, vram_budget_bytes_) < (std::size_t(1) << 30)) {
        vae_.release_decoder();
      }
    }

    res.decode_ms = elapsed_ms(t_dec0);
    res.frames = std::move(final_rgb);
    res.frame_count = 1;
    res.width = out_w;
    res.height = out_h;
    res.peak_bytes = peak_vram;

    const double total_ms = elapsed_ms(t_total0);
    perf::state().set_field("vram_plan", std::format("resident={}/{}", resident_blocks, arch_.layers));
    perf::state().emit({
        .streamed_blocks = arch_.layers - resident_blocks,
        .total_blocks = arch_.layers,
        .cc = cc_,
        .enc_ms = res.encode_ms,
        .dit_ms = res.sample_ms,
        .vae_ms = res.decode_ms,
        .total_ms = total_ms,
        .load_ms = res.restore_ms,
        .peak_vram_bytes = peak_vram,
    });

    pm.decode_ms = res.decode_ms;
    pm.stage_ms = total_ms;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, steps, steps, 0, arch_.layers, out_w, out_h, 1, pm);
    emit_progress(fn, ctx, TELA_STAGE_DONE, steps, steps, 0, arch_.layers, out_w, out_h, 1, pm);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    if (!configured_) return;
    gpu::DeviceGuard dg(device_);
    dit_.free_vram(stream);
    vae_.release_vram();
    if (text_enc_) {
      text_encoder::release_vram(*text_enc_);
      text_encoder::release_scratch(*text_enc_);
    }
  }

  void release_vram(cudaStream_t stream) noexcept override {
    (void)stream;
    release_vram_impl();
  }

 private:
  void release_vram_impl() noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    dit_.release_vram();
    vae_.release_vram();
    text_enc_.reset();
  }

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  bool configured_ = false;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path te_path_;
  fs::path tok_path_;
  fs::path spill_dir_;
  std::string gpu_name_;
  int cc_ = 0;
  ArchConfig arch_{};
  linear::Format target_format_ = linear::Format::bf16;
  text_encoder::WeightPrecision te_precision_ = text_encoder::WeightPrecision::int8;
  std::vector<lora::File> loras_;
  Options opts_{};
  std::string prompt_neg_;
  std::size_t vram_budget_bytes_ = 0;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool is_oneshot_ = false;
  bool preload_aux_ = false;
  std::uint64_t aux_evictions_ = 0;
  std::uint64_t heap_parks_ = 0;
  const char* degraded_reason_ = "";

  Krea2Dit dit_;
  wan_img_vae::WanImageVae vae_;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text_enc_;
};

std::unique_ptr<engine::Pipeline> create_pipeline() { return std::make_unique<Krea2Pipeline>(); }

}  // namespace

engine::Family family() {
  engine::Family f{};
  f.name = "krea2";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = &create_pipeline;
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}  // namespace tela::models::krea2
