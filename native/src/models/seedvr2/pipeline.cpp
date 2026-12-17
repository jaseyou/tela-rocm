#include "models/seedvr2/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "models/common/fit.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/dit.h"
#include "models/seedvr2/kernels/color_fix.h"
#include "models/seedvr2/kernels/ops.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/options.h"
#include "models/seedvr2/vae.h"
#include "models/seedvr2/window.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;

int pick_auto_batch_frames(int t_lat, int h_lat, int w_lat, int dim, std::size_t usable_bytes) noexcept {
  const int t_pixel = 4 * (t_lat - 1) + 1;
  const std::size_t tok_per_frame = std::size_t(h_lat / 2) * std::size_t(w_lat / 2);
  const std::size_t bytes_per_lat_frame = tok_per_frame * std::size_t(dim) * 16u + (std::size_t(32) << 20);
  const std::size_t act_budget = (usable_bytes > (std::size_t(512) << 20)) ? (usable_bytes * 65) / 100 : (std::size_t(256) << 20);
  const int max_lat = std::max(1, static_cast<int>(act_budget / std::max<std::size_t>(bytes_per_lat_frame, 1)));
  if (t_lat <= max_lat) return 0;
  const int clamped_lat = std::min(t_lat, std::max(1, max_lat));
  return std::min(t_pixel, 4 * (clamped_lat - 1) + 1);
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path vae_path;
  fs::path spill_dir;
  ArchConfig arch{};
  linear::Format target_format = linear::Format::bf16;
  Options opts{};
  std::size_t vram_budget_bytes = 0;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool is_oneshot = false;
};

class SeedVr2Pipeline final : public engine::Pipeline {
 public:
  SeedVr2Pipeline() = default;
  ~SeedVr2Pipeline() noexcept override { release_vram_impl(nullptr); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec ms;
    ms.family = "seedvr2";
    ms.total_blocks = arch_.depth;
    ms.spatial_multiple = 16;
    ms.latent_channels = k_latent_channels;
    ms.default_fps = 0.f;
    ms.supports_video = true;
    ms.supports_audio = false;
    ms.requires_prompt = false;
    ms.is_upscaler = true;
    ms.supports_image = true;
    return ms;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "seedvr2";
    m.model = ckpt_path_.empty() ? "seedvr2" : ckpt_path_.filename().string();
    m.quant = (target_format_ == linear::Format::int8) ? "int8" : "bf16";
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    vae_.set_cancel_flag(flag);
  }

  void configure(const engine::Options& base, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn fn,
                 void* ctx) override {
    (void)fn;
    (void)ctx;

    ConfigurePlan plan;
    plan.device = base.device;
    plan.ckpt_path = base.checkpoint;
    plan.opts = parse(base);
    plan.vae_path = resolve_vae_path(base, plan.opts);
    plan.spill_dir = base.has_explicit_spill_dir ? base.spill_dir : parse::default_spill_dir();
    plan.vram_budget_bytes = base.vram_budget_bytes;
    plan.cuda_graph = base.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.is_oneshot = base.is_oneshot;

    if (plan.ckpt_path.empty()) throw parse::ValidationError("seedvr2: checkpoint path is empty", "upscaler");
    if (plan.vae_path.empty())
      throw parse::ValidationError("seedvr2: EMA VAE not found (pass :vae=<path>)", "upscaler");

    auto dit_st = std::make_shared<const Safetensors>(plan.ckpt_path);
    const auto arch_opt = probe_arch(*dit_st);
    if (!arch_opt) throw parse::ValidationError(plan.ckpt_path.string() + ": not a SeedVR2 checkpoint", "upscaler");
    plan.arch = *arch_opt;
    plan.target_format = resolve_weight_format(plan.arch, plan.opts);

    const Safetensors vae_st(plan.vae_path);
    if (!vae_st.has("encoder.conv_in.weight") || !vae_st.has("decoder.conv_out.weight"))
      throw parse::ValidationError(plan.vae_path.string() + ": not a valid SeedVR2 EMA VAE checkpoint", "upscaler");

    if (configured_ && plan.device == device_ && plan.ckpt_path == ckpt_path_ && plan.vae_path == vae_path_ &&
        plan.arch == arch_ && plan.target_format == target_format_) {
      plan.action = (plan.vram_budget_bytes == vram_budget_bytes_) ? WeightAction::keep : WeightAction::rebudget;
    } else {
      plan.action = WeightAction::reload;
    }

    gpu::DeviceGuard dg(plan.device);
    if (plan.action == WeightAction::keep) {
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      spill_dir_ = plan.spill_dir;
      return;
    }

    if (plan.action == WeightAction::rebudget) {
      if (dit_.is_loaded()) dit_.rebudget(plan.vram_budget_bytes, stream);
      vram_budget_bytes_ = plan.vram_budget_bytes;
      opts_ = plan.opts;
      cuda_graph_ = plan.cuda_graph;
      is_oneshot_ = plan.is_oneshot;
      spill_dir_ = plan.spill_dir;
      return;
    }

    release_vram_impl(stream);
    configured_ = false;
    bool committed = false;
    ScopeGuard rollback([&] {
      if (!committed) {
        release_vram_impl(stream);
        configured_ = false;
      }
    });

    device_ = plan.device;
    dit_.set_device(device_);
    vae_.set_device(device_);
    dit_.set_cancel_flag(cancel_flag_);
    vae_.set_cancel_flag(cancel_flag_);

    const std::size_t usable = vram::usable_bytes_or_fallback(device_, 0, plan.vram_budget_bytes);
    const std::size_t elem_bytes = (plan.target_format == linear::Format::int8) ? 1u : 2u;
    const std::size_t mlp_mult = (plan.arch.mlp_kind == MlpKind::swiglu) ? 3u : 2u;
    const std::size_t per_blk =
        2u * (4u * std::size_t(plan.arch.dim) * plan.arch.dim + mlp_mult * std::size_t(plan.arch.dim) * plan.arch.mlp_hidden) *
        elem_bytes;
    const std::size_t est_dit_bytes = std::size_t(plan.arch.depth) * per_blk + (std::size_t(512) << 20);
    const bool eager_dit = !plan.is_oneshot && usable >= est_dit_bytes + (std::size_t(1536) << 20);
    if (eager_dit) {
      dit_.load(dit_st, plan.arch, plan.target_format, plan.vram_budget_bytes, plan.spill_dir, stream);
    }

    ckpt_path_ = std::move(plan.ckpt_path);
    vae_path_ = std::move(plan.vae_path);
    spill_dir_ = std::move(plan.spill_dir);
    gpu_name_ = gpu::device_name(device_);
    cc_ = profile.facts.cc;
    arch_ = plan.arch;
    target_format_ = plan.target_format;
    opts_ = plan.opts;
    vram_budget_bytes_ = plan.vram_budget_bytes;
    cuda_graph_ = plan.cuda_graph;
    is_oneshot_ = plan.is_oneshot;
    configured_ = true;
    committed = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!configured_) throw std::runtime_error("seedvr2: pipeline is not configured");
    gpu::DeviceGuard dg(device_);
    throw_if_cancelled(cancel_flag_);

    const engine::MediaInputView media = engine::require_media_input(in, "seedvr2");
    const std::uint8_t* src_rgb = media.rgb;
    const int t_in = media.frames;
    const int h_in = media.height;
    const int w_in = media.width;
    const float in_fps = media.fps;

    const int target_h =
        (in.height > 0) ? in.height : std::max(2, static_cast<int>(std::llround(double(h_in) * opts_.scale)));
    const int target_w =
        (in.width > 0) ? in.width : std::max(2, static_cast<int>(std::llround(double(w_in) * opts_.scale)));
    if (target_h < 2 || target_w < 2)
      throw parse::ValidationError("seedvr2: target dimensions must be at least 2x2");

    const auto t_total0 = Clock::now();
    engine::RenderResult res{};
    std::size_t peak_vram = 0;
    auto sample_peak = [&] { peak_vram = std::max(peak_vram, engine::current_vram_used_bytes(device_)); };

    const int out_h = (t_in > 1) ? (target_h & ~1) : target_h;
    const int out_w = (t_in > 1) ? (target_w & ~1) : target_w;
    engine::ProgressMeta pm{
        .gpu_name = gpu_name_.empty() ? nullptr : gpu_name_.c_str(),
        .quant = (target_format_ == linear::Format::int8) ? "INT8" : "BF16",
        .cc = cc_,
        .resident_blocks = dit_.is_loaded() ? dit_.resident_blocks() : arch_.depth,
        .total_blocks = arch_.depth,
        .vram_budget = vram_budget_bytes_,
    };
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    const std::vector<std::uint8_t> resized_u8 = tela::vae::fit_frames(src_rgb, t_in, w_in, h_in, target_w, target_h);
    const auto [h_pad, w_pad] = pad_spatial_dims(target_h, target_w, 16);
    const int t_pad = pad_temporal_frames(t_in);
    const int t_lat = (t_pad - 1) / 4 + 1;
    const int h_lat = h_pad / 8;
    const int w_lat = w_pad / 8;

    const Safetensors vae_st(vae_path_);
    const std::size_t enc_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1) << 30);
    if (dit_.is_loaded() && (is_oneshot_ || vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes_) < enc_need)) {
      if (is_oneshot_ || os::plan_host_tier(dit_.host_bytes(), 0, vram::probe_host_budget(device_)) == os::HostTier::disk)
        dit_.release_vram();
      else if (dit_.free_vram(stream))
        perf::state().record_heap_park("vae_vram");
    }
    const auto t_enc0 = Clock::now();
    vae_.load_encoder(vae_st, stream);
    bool enc_tiled = false;
    const std::vector<float> z_cond =
        vae_.encode(resized_u8.data(), t_in, target_h, target_w, opts_.tile_size, opts_.tile_overlap,
                    vram_budget_bytes_, stream, &enc_tiled);
    sample_peak();
    if (is_oneshot_ || vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes_) <
                           vram::sat_add(dit_.host_bytes(), std::size_t(512) << 20))
      vae_.release_vram();
    else
      vae_.release_encoder();
    res.encode_ms = elapsed_ms(t_enc0);
    pm.encode_ms = res.encode_ms;
    pm.stage_ms = res.encode_ms;
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    throw_if_cancelled(cancel_flag_);
    if (!dit_.is_loaded()) {
      const auto t_load0 = Clock::now();
      auto dit_st = std::make_shared<const Safetensors>(ckpt_path_);
      dit_.load(std::move(dit_st), arch_, target_format_, vram_budget_bytes_, spill_dir_, stream);
      res.restore_ms += elapsed_ms(t_load0);
      sample_peak();
    }
    pm.resident_blocks = dit_.resident_blocks();
    const int streamed_blocks = arch_.depth - dit_.resident_blocks();

    const auto t_samp0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, 0, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);
    const std::size_t dit_avail = vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes_);
    const int eff_batch = (opts_.batch_frames > 0) ? opts_.batch_frames
                                                   : pick_auto_batch_frames(t_lat, h_lat, w_lat, arch_.dim, dit_avail);
    int eff_overlap = 0;
    const std::vector<TemporalChunk> chunks = make_temporal_chunks(t_lat, eff_batch, opts_.temporal_overlap, eff_overlap);
    if (chunks.size() > 1) {
      const std::string msg = std::format("SeedVR2 DiT split {} latent frames into {} temporal chunks (overlap={})",
                                          t_lat, chunks.size(), eff_overlap);
      perf::state().note("seedvr2_temporal_chunked", msg.c_str());
    }

    const std::uint64_t base_seed = opts_.seed.value_or(in.seed);
    const std::size_t hw_l = std::size_t(h_lat) * w_lat;
    std::vector<float> z_merged(std::size_t(k_latent_channels) * t_lat * hw_l, 0.0f);
    int filled = 0;

    Arena chunk_arena;
    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      throw_if_cancelled(cancel_flag_);
      const TemporalChunk& ch = chunks[ci];
      const std::size_t chunk_elems = std::size_t(k_latent_channels) * ch.len * hw_l;
      const bool do_cfg = (opts_.cfg > 1.0f);
      Bump cb{};
      (void)cb.alloc<float>(chunk_elems);
      (void)cb.alloc<float>(chunk_elems);
      (void)cb.alloc<float>(chunk_elems);
      if (do_cfg) (void)cb.alloc<float>(chunk_elems);
      chunk_arena.resize(cb.bytes());

      Bump rb = Bump::over(chunk_arena.at(0), chunk_arena.capacity());
      float* x_dev = rb.alloc<float>(chunk_elems);
      float* cond_dev = rb.alloc<float>(chunk_elems);
      float* v_dev = rb.alloc<float>(chunk_elems);
      float* v_neg_dev = do_cfg ? rb.alloc<float>(chunk_elems) : nullptr;

      std::vector<float> cond_host(chunk_elems);
      for (int c = 0; c < k_latent_channels; ++c) {
        const float* s = z_cond.data() + (std::size_t(c) * t_lat + ch.start) * hw_l;
        float* d = cond_host.data() + std::size_t(c) * ch.len * hw_l;
        std::memcpy(d, s, std::size_t(ch.len) * hw_l * sizeof(float));
      }
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(cond_dev, cond_host.data(), chunk_elems * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
      }

      ops::fill_normal(x_dev, chunk_elems, base_seed + ci, opts_.noise_scale, stream);

      const int steps = std::max(1, opts_.steps);
      for (int k = 0; k < steps; ++k) {
        throw_if_cancelled(cancel_flag_);
        const auto t_step0 = Clock::now();
        const float sigma = float(steps - k) / float(steps);
        const float sigma_next = float(steps - k - 1) / float(steps);
        const float dt = sigma_next - sigma;

        struct BlockCb {
          tela_progress_fn fn;
          void* ctx;
          int step;
          int steps;
          int w, h, f;
          const engine::ProgressMeta* pm;
          cudaStream_t stream;
        } bcb{fn, ctx, k, steps, out_w, out_h, t_in, &pm, stream};
        auto on_blk = [](void* raw, int blk, int tot) {
          auto* b = static_cast<BlockCb*>(raw);
          emit_progress(b->fn, b->ctx, TELA_STAGE_BLOCK, b->step, b->steps, blk, tot, b->w, b->h, b->f, *b->pm,
                        b->stream);
        };

        int same_len_chunks = 0;
        for (const TemporalChunk& other : chunks) same_len_chunks += (other.len == ch.len) ? 1 : 0;
        const int shape_calls = same_len_chunks * steps * (do_cfg ? 2 : 1);
        dit_.forward(x_dev, cond_dev, v_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, false, cuda_graph_,
                     vram_budget_bytes_, stream, fn ? +on_blk : nullptr, &bcb, shape_calls);
        if (do_cfg) {
          dit_.forward(x_dev, cond_dev, v_neg_dev, ch.len, h_lat, w_lat, sigma * 1000.0f, true, cuda_graph_,
                       vram_budget_bytes_, stream, nullptr, nullptr, shape_calls);
          model::steps::cfg_combine(v_dev, v_neg_dev, opts_.cfg, chunk_elems, stream);
        }
        model::steps::linear(x_dev, v_dev, nullptr, nullptr, nullptr, chunk_elems, {1.0f, dt, 0.f, 0.f, 0.f}, stream);
        gpu::sync_download(stream);
        sample_peak();
        const double step_elapsed = elapsed_ms(t_step0);
        res.step_ms.push_back(step_elapsed);
        pm.dit_ms = (pm.dit_ms < 0.0 ? 0.0 : pm.dit_ms) + step_elapsed;
        pm.stage_ms = step_elapsed;
        emit_progress(fn, ctx, TELA_STAGE_STEP_X0, k, steps, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
      }

      std::vector<float> chunk_out(chunk_elems);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(chunk_out.data(), x_dev, chunk_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
      }

      if (ci == 0) {
        for (int c = 0; c < k_latent_channels; ++c) {
          std::memcpy(z_merged.data() + std::size_t(c) * t_lat * hw_l,
                      chunk_out.data() + std::size_t(c) * ch.len * hw_l, std::size_t(ch.len) * hw_l * sizeof(float));
        }
        filled = ch.len;
      } else {
        const int fade = (eff_overlap > 0) ? std::min(filled - ch.start, ch.len) : 0;
        const std::vector<float> w_prev = hann_crossfade_weights(fade);
        for (int c = 0; c < k_latent_channels; ++c) {
          float* dst_c = z_merged.data() + std::size_t(c) * t_lat * hw_l;
          const float* src_c = chunk_out.data() + std::size_t(c) * ch.len * hw_l;
          for (int fi = 0; fi < fade; ++fi) {
            const float wp = w_prev[static_cast<std::size_t>(fi)];
            const float wn = 1.0f - wp;
            float* dm = dst_c + std::size_t(ch.start + fi) * hw_l;
            const float* sm = src_c + std::size_t(fi) * hw_l;
            for (std::size_t p = 0; p < hw_l; ++p) dm[p] = dm[p] * wp + sm[p] * wn;
          }
          if (ch.len > fade) {
            std::memcpy(dst_c + std::size_t(ch.start + fade) * hw_l, src_c + std::size_t(fade) * hw_l,
                        std::size_t(ch.len - fade) * hw_l * sizeof(float));
          }
        }
        filled = ch.start + ch.len;
      }
    }
    chunk_arena.release();
    res.sample_ms = elapsed_ms(t_samp0);
    pm.dit_ms = res.sample_ms;

    const std::size_t dec_need = vram::sat_add(vae_st.total_bytes(), std::size_t(1536) << 20);
    if (is_oneshot_) {
      dit_.release_vram();
    } else if (vram::usable_bytes_or_fallback(device_, 0, vram_budget_bytes_) < dec_need) {
      if (os::plan_host_tier(dit_.host_bytes(), 0, vram::probe_host_budget(device_)) == os::HostTier::disk)
        dit_.release_vram();
      else if (dit_.free_vram(stream))
        perf::state().record_heap_park("vae_vram");
    }

    throw_if_cancelled(cancel_flag_);
    const auto t_dec0 = Clock::now();
    pm.stage_ms = 0.0;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_START, opts_.steps, opts_.steps, 0, arch_.depth, out_w, out_h, t_in, pm);

    vae_.load_decoder(vae_st, stream);
    bool dec_tiled = false;
    std::vector<float> dec_f32 =
        vae_.decode(z_merged.data(), t_lat, h_lat, w_lat, t_in, target_h, target_w, opts_.tile_size, opts_.tile_overlap,
                    vram_budget_bytes_, stream, &dec_tiled);
    sample_peak();
    vae_.release_vram();

    const std::size_t target_frame_elems = std::size_t(target_h) * target_w * 3;
    const std::size_t out_frame_bytes = std::size_t(out_h) * out_w * 3;
    res.frames.resize(std::size_t(t_in) * out_frame_bytes);

    const std::size_t cf_ws = color_fix::workspace_bytes(target_h, target_w, opts_.color_fix);
    Bump cf_m{};
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<float>(target_frame_elems);
    (void)cf_m.alloc<std::uint8_t>(target_frame_elems);
    (void)cf_m.alloc<std::uint8_t>(out_frame_bytes);
    if (cf_ws > 0) (void)cf_m.alloc<std::byte>(cf_ws);
    Arena cf_arena;
    cf_arena.resize(cf_m.bytes());

    Bump cf_b = Bump::over(cf_arena.at(0), cf_arena.capacity());
    float* content_dev = cf_b.alloc<float>(target_frame_elems);
    float* style_dev = cf_b.alloc<float>(target_frame_elems);
    float* fixed_dev = cf_b.alloc<float>(target_frame_elems);
    auto* style_u8_dev = cf_b.alloc<std::uint8_t>(target_frame_elems);
    auto* u8_dev = cf_b.alloc<std::uint8_t>(out_frame_bytes);
    void* ws_dev = cf_ws > 0 ? cf_b.alloc<std::byte>(cf_ws) : nullptr;

    const std::size_t content_bytes = target_frame_elems * sizeof(float);
    const std::size_t cf_stage_bytes =
        round_up(content_bytes, std::size_t(256)) + round_up(target_frame_elems, std::size_t(256)) +
        round_up(out_frame_bytes, std::size_t(256));
    std::unique_ptr<Pinned> cf_stage = try_pin(cf_stage_bytes, os::host_pin_headroom_bytes());
    auto* content_pin = reinterpret_cast<float*>(cf_stage->data());
    auto* style_u8_pin = reinterpret_cast<std::uint8_t*>(cf_stage->data() + round_up(content_bytes, std::size_t(256)));
    auto* out_u8_pin = reinterpret_cast<std::uint8_t*>(cf_stage->data() + round_up(content_bytes, std::size_t(256)) +
                                                       round_up(target_frame_elems, std::size_t(256)));

    for (int f = 0; f < t_in; ++f) {
      throw_if_cancelled(cancel_flag_);
      const float* dec_frame = dec_f32.data() + std::size_t(f) * target_frame_elems;
      const std::uint8_t* ref_u8 = resized_u8.data() + std::size_t(f) * target_frame_elems;
      std::memcpy(content_pin, dec_frame, content_bytes);
      std::memcpy(style_u8_pin, ref_u8, target_frame_elems);
      CUDA_CHECK(cudaMemcpyAsync(content_dev, content_pin, content_bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(style_u8_dev, style_u8_pin, target_frame_elems, cudaMemcpyHostToDevice, stream));
      vae_ops::rgb_u8_to_f32_norm(style_u8_dev, style_dev, target_frame_elems, stream);
      color_fix::apply(content_dev, style_dev, fixed_dev, ws_dev, cf_ws, target_h, target_w, opts_.color_fix, stream);
      vae_ops::f32_to_rgb_u8(fixed_dev, u8_dev, 1, target_h, target_w, out_h, out_w, stream);
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(out_u8_pin, u8_dev, out_frame_bytes, cudaMemcpyDeviceToHost, stream));
      }
      std::memcpy(res.frames.data() + std::size_t(f) * out_frame_bytes, out_u8_pin, out_frame_bytes);
    }
    sample_peak();
    res.decode_ms = elapsed_ms(t_dec0);
    res.frame_count = t_in;
    res.width = out_w;
    res.height = out_h;
    res.fps = in_fps;
    res.peak_bytes = peak_vram;

    const double total_ms = elapsed_ms(t_total0);
    pm.decode_ms = res.decode_ms;
    pm.stage_ms = res.decode_ms;
    emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, opts_.steps, opts_.steps, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
    pm.stage_ms = total_ms;
    emit_progress(fn, ctx, TELA_STAGE_DONE, opts_.steps, opts_.steps, arch_.depth, arch_.depth, out_w, out_h, t_in, pm);
    perf::state().emit({
        .streamed_blocks = streamed_blocks,
        .total_blocks = arch_.depth,
        .cc = cc_,
        .enc_ms = res.encode_ms,
        .dit_ms = res.sample_ms,
        .vae_ms = res.decode_ms,
        .total_ms = total_ms,
        .load_ms = res.restore_ms,
        .peak_vram_bytes = peak_vram,
    });
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    gpu::DeviceGuard dg(device_);
    if (stream) gpu::sync_setup(stream);
    dit_.free_vram(stream);
    vae_.release_vram();
  }

  void release_vram(cudaStream_t stream) noexcept override { release_vram_impl(stream); }

  std::size_t vram_mapped_bytes() const noexcept override {
    return dit_.vram_mapped_bytes() + vae_.encoder_weight_bytes() + vae_.decoder_weight_bytes();
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    return {
        .has_aux_stages = false,
        .aux_tier = os::HostTier::none,
        .host_resident_bytes = dit_.host_shadow_bytes(),
        .spill_bytes = dit_.spill_bytes(),
    };
  }

 private:
  void release_vram_impl(cudaStream_t stream) noexcept {
    gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    dit_.release_vram();
    vae_.release_vram();
  }

  int device_ = 0;
  int cc_ = 0;
  std::string gpu_name_;
  bool configured_ = false;
  fs::path ckpt_path_;
  fs::path vae_path_;
  fs::path spill_dir_;
  ArchConfig arch_{};
  linear::Format target_format_ = linear::Format::bf16;
  Options opts_{};
  std::size_t vram_budget_bytes_ = 0;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool is_oneshot_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  SeedVr2Dit dit_;
  SeedVr2Vae vae_;
};

}

engine::Family family() {
  engine::Family f{};
  f.name = "seedvr2";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;
  f.create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<SeedVr2Pipeline>(); };
  f.quantize = nullptr;
  f.resolve_alias = &resolve_alias;
  return f;
}

}
