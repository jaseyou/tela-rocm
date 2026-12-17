#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/video_vae.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::h3 {

bool is_latent_canvas_path(const std::filesystem::path& path) {
  return parse::ascii_lower(path.extension().string()) == ".safetensors";
}

LoadedLatentFile load_latent_safetensors(const std::filesystem::path& path, const char* param_name) {
  const Safetensors st(path);
  if (!st.has("video"))
    throw engine::ValidationError(std::format("{}: missing 'video' tensor", param_name), param_name);
  const TensorView& info = st.at("video");
  if (!is_float_dtype(info.dtype))
    throw engine::ValidationError(std::format("{}: 'video' must be F32/F16/BF16", param_name), param_name);
  std::int64_t t = 0, h = 0, w = 0;
  if (info.shape.size() == 4 && info.shape[0] == model::latent_channels) {
    t = info.shape[1], h = info.shape[2], w = info.shape[3];
  } else if (info.shape.size() == 5 && info.shape[0] == 1 && info.shape[1] == model::latent_channels) {
    t = info.shape[2], h = info.shape[3], w = info.shape[4];
  } else {
    throw engine::ValidationError(std::format("{}: expected video shape [24,T,H,W] or [1,24,T,H,W]", param_name),
                                  param_name);
  }
  if (t < 1 || h < model::patch || w < model::patch || (h % model::patch) != 0 || (w % model::patch) != 0)
    throw engine::ValidationError(std::format("{}: invalid latent video shape {}x{}x{}", param_name, t, h, w),
                                  param_name);

  LoadedLatentFile out;
  out.video = read_as<float>(st, "video");
  const std::size_t expected_v = std::size_t(model::latent_channels) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  if (out.video.size() != expected_v || !std::ranges::all_of(out.video, [](float v) { return std::isfinite(v); }))
    throw engine::ValidationError(std::format("{}: invalid or non-finite video latent data", param_name), param_name);
  out.video_t = int(t), out.video_h = int(h), out.video_w = int(w);

  if (st.has("audio")) {
    const TensorView& ainfo = st.at("audio");
    std::int64_t at = 0;
    if (ainfo.shape.size() == 3 && ainfo.shape[0] == model::audio_in && ainfo.shape[1] == model::audio_streams) {
      at = ainfo.shape[2];
    } else if (ainfo.shape.size() == 4 && ainfo.shape[0] == 1 && ainfo.shape[1] == model::audio_in &&
               ainfo.shape[2] == model::audio_streams) {
      at = ainfo.shape[3];
    } else {
      throw engine::ValidationError(std::format("{}: invalid 'audio' shape", param_name), param_name);
    }
    out.audio_unscaled = read_as<float>(st, "audio");
    out.audio_t = int(at);
  } else if (st.has("audio_scaled")) {
    const TensorView& ainfo = st.at("audio_scaled");
    std::int64_t at = 0;
    if (ainfo.shape.size() == 4 && ainfo.shape[0] == 1 && ainfo.shape[1] == model::audio_in &&
        ainfo.shape[2] == model::audio_streams) {
      at = ainfo.shape[3];
    } else if (ainfo.shape.size() == 3 && ainfo.shape[0] == model::audio_in && ainfo.shape[1] == model::audio_streams) {
      at = ainfo.shape[2];
    } else {
      throw engine::ValidationError(std::format("{}: invalid 'audio_scaled' shape", param_name), param_name);
    }
    out.audio_unscaled = read_as<float>(st, "audio_scaled");
    float scale = 1.f;
    if (st.has("audio_scale")) {
      const std::vector<float> sv = read_as<float>(st, "audio_scale");
      if (sv.size() == 1 && std::isfinite(sv[0]) && sv[0] > 0.f) scale = sv[0];
    }
    if (scale != 1.f) {
      const float inv = 1.f / scale;
      for (float& v : out.audio_unscaled) v *= inv;
    }
    out.audio_t = int(at);
  }
  if (out.audio_t > 0) {
    const std::size_t expected_a = std::size_t(model::audio_in) * model::audio_streams * std::size_t(out.audio_t);
    if (out.audio_unscaled.size() != expected_a ||
        !std::ranges::all_of(out.audio_unscaled, [](float v) { return std::isfinite(v); }))
      throw engine::ValidationError(std::format("{}: invalid or non-finite audio latent data", param_name), param_name);
  }
  return out;
}

namespace {

CanvasState read_latent_canvas(const model::Options& opts, const tela_inputs& eff) {
  const Safetensors st(opts.canvas);
  if (!st.has("video")) throw engine::ValidationError("inpaint: latent --canvas missing 'video' tensor", "canvas");
  const TensorView& info = st.at("video");
  if (!is_float_dtype(info.dtype))
    throw engine::ValidationError("inpaint: latent --canvas needs F32, F16 or BF16 'video' values", "canvas");
  if (info.shape.size() != 4 || info.shape[0] != model::latent_channels)
    throw engine::ValidationError(std::format("inpaint: latent --canvas needs 'video' shape [{},T,H,W], got {}",
                                              model::latent_channels, format_shape(info.shape)), "canvas");
  const std::int64_t t = info.shape[1], h = info.shape[2], w = info.shape[3];
  constexpr int k_int_max = std::numeric_limits<int>::max();
  if (t < 1 || t > ((k_int_max - 5) / vae::k_clip_length) * 5 + 2 || (t != 1 && (t - 2) % 5 != 0))
    throw engine::ValidationError(std::format("inpaint: invalid latent --canvas time dimension {}", t), "canvas");
  if (h < model::patch || w < model::patch || h % model::patch || w % model::patch ||
      h > k_int_max / vae::k_vae_ratio || w > k_int_max / vae::k_vae_ratio)
    throw engine::ValidationError(std::format("inpaint: invalid latent --canvas spatial dimensions {}x{}", w, h), "canvas");

  CanvasState next;
  next.frames = vae::Decoder::output_frames(int(t));
  next.width = int(w) * vae::k_vae_ratio, next.height = int(h) * vae::k_vae_ratio;
  if (engine::latent_frames(next.frames) != int(t))
    throw engine::ValidationError("inpaint: latent --canvas frames do not round-trip", "canvas");
  if (opts.has_explicit_megapixels)
    throw engine::ValidationError(std::format("inpaint: cannot resize {}x{} latent --canvas via megapixels",
                                              next.width, next.height), "size");
  if ((eff.width || eff.height) && (eff.width != next.width || eff.height != next.height))
    throw engine::ValidationError(std::format("inpaint: requested {}x{}, latent --canvas is {}x{}",
                                              eff.width, eff.height, next.width, next.height), "size");
  if (eff.frames != 0 && (eff.frames == 1 ? 1 : engine::round_up_frames(eff.frames)) != next.frames)
    throw engine::ValidationError(std::format("inpaint: requested {} frames, latent --canvas has {}",
                                              eff.frames, next.frames), "frames");

  std::size_t count = 1;
  for (const auto dim : info.shape) {
    if (count > next.encoded.latent.max_size() / std::size_t(dim))
      throw engine::ValidationError("inpaint: latent --canvas exceeds float storage limit", "canvas");
    count *= std::size_t(dim);
  }
  next.encoded.latent = read_as<float>(st, "video");
  if (next.encoded.latent.size() != count)
    throw engine::ValidationError("inpaint: latent --canvas element count mismatch", "canvas");
  if (!std::ranges::all_of(next.encoded.latent, [](float v) { return std::isfinite(v); }))
    throw engine::ValidationError("inpaint: latent --canvas contains non-finite values", "canvas");
  next.encoded.t = int(t), next.encoded.h = int(h), next.encoded.w = int(w);
  if (st.has("audio")) {
    const TensorView& ainfo = st.at("audio");
    if (!is_float_dtype(ainfo.dtype))
      throw engine::ValidationError("inpaint: latent --canvas needs F32, F16 or BF16 'audio' values", "canvas");
    if (ainfo.shape.size() != 3 || ainfo.shape[0] != model::audio_in || ainfo.shape[1] != model::audio_streams ||
        ainfo.shape[2] <= 0 || ainfo.shape[2] > k_int_max)
      throw engine::ValidationError(std::format("inpaint: latent --canvas needs 'audio' shape [{},{},A], got {}",
                                                model::audio_in, model::audio_streams, format_shape(ainfo.shape)),
                                    "canvas");
    next.encoded.audio_t = int(ainfo.shape[2]);
    next.encoded.audio_latent = read_as<float>(st, "audio");
    if (next.encoded.audio_latent.size() != std::size_t(model::audio_in) * model::audio_streams * next.encoded.audio_t)
      throw engine::ValidationError("inpaint: latent --canvas 'audio' element count mismatch", "canvas");
    if (!std::ranges::all_of(next.encoded.audio_latent, [](float v) { return std::isfinite(v); }))
      throw engine::ValidationError("inpaint: latent --canvas 'audio' contains non-finite values", "canvas");
  }
  next.active = true;
  return next;
}

}

void check_canvas_options(const model::Options& opts) {
  if (opts.pack.is_lock_video || !opts.dub.empty()) {
    if (!opts.canvas.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --canvas", "dub");
    if (!opts.guide_clips.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --extend", "dub");
    if (opts.dub.empty())
      throw engine::ValidationError("dub: --dub requires a video file", "dub");
    if (engine::inpaint::is_image_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a still image", "dub");
    if (is_latent_canvas_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a latent .safetensors", "dub");
    if (!opts.dwd_adapter.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --dwd-adapter", "dub");
    if (opts.latent_upscaler.active())
      throw engine::ValidationError("dub: --dub cannot be combined with --latent-upscaler", "dub");
    if (opts.upscaler.has_value())
      throw engine::ValidationError("dub: --dub cannot be combined with --upscaler", "dub");
    if (!opts.mask.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --mask", "dub");
    if (opts.pack.is_facefix)
      throw engine::ValidationError("dub: --dub cannot be combined with --facefix", "dub");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("dub: --dub cannot be combined with --denoise < 1.0", "dub");
    if (opts.pack.audio_mode == engine::AudioMode::none)
      throw engine::ValidationError("dub: --dub cannot be combined with --audio none", "dub");
    if (opts.has_explicit_audio_mode && opts.pack.audio_mode == engine::AudioMode::forced &&
        !opts.pack.has_audio_window())
      throw engine::ValidationError(
          "dub: --dub cannot be combined with full --audio forced; use --audio generate or --audio <path>:START-END",
          "dub");
    engine::check_file(opts.dub, "dub");
    return;
  }
  if (opts.canvas.empty()) {
    if (!opts.mask.empty() || opts.pack.is_facefix)
      throw engine::ValidationError("inpaint: --mask and --facefix require --canvas <image|video>",
                                    !opts.mask.empty() ? "mask" : "facefix");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("inpaint: --denoise < 1.0 requires --canvas", "denoise");
    return;
  }
  engine::check_file(opts.canvas, "canvas");
  if ((!opts.mask.empty() || opts.pack.is_facefix) && is_latent_canvas_path(opts.canvas))
    throw engine::ValidationError("inpaint: latent --canvas cannot be combined with --mask or --facefix",
                                  !opts.mask.empty() ? "mask" : "facefix");
  if (!opts.mask.empty()) engine::check_file(opts.mask.path, "mask");
  if (opts.pack.is_facefix) {
    if (opts.mask.empty())
      throw engine::ValidationError("inpaint: --facefix requires --mask <mask.png|mask.mp4>", "mask");
    if (opts.pack.is_remake)
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --remake", "facefix");
    if (!opts.first_frame.empty() || !opts.last_frame.empty() || !opts.pack.pins.empty())
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --first-frame, --last-frame, or --pins",
                                    "facefix");
  }
}

void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, tela_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm) {
  check_canvas_options(opts);
  const std::filesystem::path& media_path = pack.is_lock_video ? opts.dub : opts.canvas;
  if (media_path.empty()) return;
  if (pack.is_lock_video && eff.frames == 1)
    throw engine::ValidationError("dub: --dub requires a multi-frame video (--frames >= 5)", "dub");
  if (!pack.is_lock_video && is_latent_canvas_path(media_path)) {
    CanvasState next = read_latent_canvas(opts, eff);
    log("inpaint", std::format("mode=canvas_latent shape={}x{}x{}x{} size={}x{} frames={} denoise={:.2f}",
                               model::latent_channels, next.encoded.t, next.encoded.h, next.encoded.w,
                               next.width, next.height, next.frames, pack.denoise));
    canvas = std::move(next);
    cm = {};
    eff.width = canvas.width, eff.height = canvas.height, eff.frames = canvas.frames;
    return;
  }
  const int max_frames = eff.frames > 0 ? engine::round_up_frames(eff.frames) : 0;
  cm = engine::inpaint::load_canvas(media_path, max_frames);
  int full_frames = 1;
  if (eff.frames > 1) full_frames = engine::round_up_frames(eff.frames);
  else if (eff.frames == 0 && cm.count >= 5) full_frames = ((cm.count - 5) / 17) * 17 + 5;
  else if (eff.frames == 0 && cm.count != 1)
    throw std::runtime_error(pack.is_lock_video
                                 ? "dub: --dub video needs at least 5 frames"
                                 : "inpaint: canvas video needs at least 5 frames (or pass --frames 1)");
  if (cm.count < full_frames)
    throw std::runtime_error((pack.is_lock_video ? "dub: --dub video has " : "inpaint: canvas has ") +
                             std::to_string(cm.count) + " frames, " + std::to_string(full_frames) + " needed");

  const double scale = opts.has_explicit_megapixels
                           ? std::sqrt(pack.megapixels * 1024.0 * 1024.0 / (double(cm.width) * cm.height))
                           : 1.0;
  const auto round32 = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
  const int full_w = (eff.width || eff.height) ? eff.width : round32(cm.width * scale);
  const int full_h = (eff.width || eff.height) ? eff.height : round32(cm.height * scale);
  if (full_w <= 0 || full_h <= 0 || full_w % 32 != 0 || full_h % 32 != 0)
    throw std::runtime_error("inpaint: canvas output size " + std::to_string(full_w) + "x" +
                             std::to_string(full_h) + " must be a positive multiple of 32");

  canvas.active = true;
  canvas.frames = full_frames, canvas.width = full_w, canvas.height = full_h;
  canvas.orig_rgb = vae::fit_cover(cm.frames.data(), full_frames, cm.width, cm.height, full_w, full_h);
  if (!opts.mask.empty())
    canvas.orig_mask = engine::inpaint::load_mask(opts.mask, full_frames, full_h, full_w);

  if (pack.is_facefix) {
    if (canvas.orig_mask.empty())
      throw std::runtime_error("inpaint: --facefix requires --mask <mask.png|mask.mp4>");
    const double explicit_mp = opts.has_explicit_megapixels ? pack.megapixels : 0.0;
    canvas.crop_plan = engine::inpaint::plan_facefix_crop(canvas.orig_mask, full_frames, full_h, full_w, explicit_mp, 32);
    canvas.render_rgb = engine::inpaint::crop_and_resize_rgb(canvas.orig_rgb.data(), full_frames, canvas.crop_plan);
    canvas.render_mask = engine::inpaint::crop_and_resize_mask(canvas.orig_mask, full_frames, canvas.crop_plan);
    eff.width = canvas.crop_plan.render_w, eff.height = canvas.crop_plan.render_h, eff.frames = full_frames;
    log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={:.2f}",
                               full_w, full_h, canvas.crop_plan.x, canvas.crop_plan.y, canvas.crop_plan.w,
                               canvas.crop_plan.h, canvas.crop_plan.render_w, canvas.crop_plan.render_h, full_frames,
                               pack.denoise));
  } else {
    eff.width = full_w, eff.height = full_h, eff.frames = full_frames;
    log(pack.is_lock_video ? "dub" : "inpaint",
        std::format("mode={} size={}x{} frames={} mask={} denoise={:.2f}", pack.is_lock_video ? "dub" : "canvas",
                    full_w, full_h, full_frames, canvas.orig_mask.empty() ? "none" : "yes", pack.denoise));
  }
}

void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out) {
  if (!canvas.active || !canvas.encoded.latent.empty()) return;
  const auto c0 = Clock::now();
  const std::uint8_t* rgb = canvas.crop_plan.active ? canvas.render_rgb.data() : canvas.orig_rgb.data();
  const std::span<const float> mask =
      canvas.crop_plan.active ? std::span<const float>(canvas.render_mask) : std::span<const float>(canvas.orig_mask);
  const std::size_t need = codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width);
  ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(512) << 20);
  canvas.encoded.latent = codecs.encode_canvas(rgb, g.frames, g.height, g.width, model.arena, stream);
  canvas.encoded.t = g.video_t;
  canvas.encoded.h = g.height / 16;
  canvas.encoded.w = g.width / 16;
  if (!mask.empty()) {
    std::vector<int> starts;
    const engine::inpaint::MaskGrid grid = engine::h3_mask_grid(g.frames, starts);
    canvas.encoded.mask = engine::inpaint::reduce_mask_to_latent(mask, g.frames, g.height, g.width, grid);
  }
  out.encode_ms += since_ms(c0);
}

void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded) {
  if (!canvas.active || canvas.orig_mask.empty() || decoded.frames.empty()) return;
  if (canvas.crop_plan.active) {
    if (decoded.width != canvas.crop_plan.render_w || decoded.height != canvas.crop_plan.render_h ||
        decoded.frame_count != canvas.frames)
      throw std::runtime_error("inpaint: decoded facefix crop size does not match canvas plan");
    decoded.frames = engine::inpaint::paste_back_crop(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                      canvas.frames, canvas.crop_plan, mask.feather_px);
    decoded.width = canvas.crop_plan.full_w;
    decoded.height = canvas.crop_plan.full_h;
  } else {
    if (decoded.width != canvas.width || decoded.height != canvas.height || decoded.frame_count != canvas.frames)
      throw std::runtime_error("inpaint: decoded size does not match canvas size");
    decoded.frames = engine::inpaint::composite_full(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                     canvas.frames, canvas.height, canvas.width, mask.feather_px);
  }
}

}
