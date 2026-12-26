#include "models/h3/stages.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace tela::engine {

namespace {

constexpr double k_fps = 24, k_audio_hz = 40;
constexpr int k_canvas_multiple = 32, k_feed_multiple = 16;
constexpr int k_canvas_short_edge = 768, k_canvas_max_pixels = 768 * 1344;
constexpr int k_audio_vae_rate = 32000, k_samples_per_step = k_audio_vae_rate / int(k_audio_hz);

int round_to(double value, int multiple) { return int(std::nearbyint(value / multiple)) * multiple; }

std::pair<int, int> fit_mp(int width, int height, double megapixels, int multiple) {
  const double scale = std::sqrt(megapixels * 1024 * 1024 / (double(width) * height));
  return {std::max(multiple, round_to(width * scale, multiple)),
          std::max(multiple, round_to(height * scale, multiple))};
}

std::pair<int, int> reference_canvas(int width, int height) {
  const double ratio = double(width) / height;
  double w = ratio >= 1 ? k_canvas_short_edge * ratio : k_canvas_short_edge, h = ratio >= 1 ? k_canvas_short_edge : k_canvas_short_edge / ratio;
  if (w * h > k_canvas_max_pixels) {
    const double scale = std::sqrt(double(k_canvas_max_pixels) / (w * h));
    w *= scale, h *= scale;
  }
  const int canvas_w = std::max(k_canvas_multiple, round_to(w, k_canvas_multiple)), canvas_h = std::max(k_canvas_multiple, round_to(h, k_canvas_multiple));
  if (std::int64_t(width) * height < std::int64_t(canvas_w) * canvas_h)
    return {std::max(k_canvas_multiple, round_to(width, k_canvas_multiple)), std::max(k_canvas_multiple, round_to(height, k_canvas_multiple))};
  return {canvas_w, canvas_h};
}

int clip_frames(int count) { return (count - 5) / 17 * 17 + 5; }

AudioGeometry compute_audio(int samples, int rate, int channels, int max_frames, bool is_remake) {
  if (rate <= 0 || channels < 1 || channels > 2)
    throw std::runtime_error("inputs: the sound needs a sample rate and one or two channels");
  AudioGeometry a;
  a.cut = int(std::min<double>(samples, std::nearbyint(max_frames / k_fps * rate)));
  if (!is_remake) {
    a.samples = int((std::int64_t(a.cut) * k_audio_vae_rate + rate - 1) / rate);
    a.reference_t = a.samples / k_samples_per_step;
    a.reference_offset = a.samples % k_samples_per_step / 2;
  }
  return a;
}

bool has_single_guide(const tela_inputs& in) noexcept {
  return in.guide_count == 1 ||
         (in.guide_count == 0 && (in.guide || in.guide_frames > 0 || in.guide_width > 0 || in.guide_height > 0));
}

bool attaches_ext_to_single_guide(const tela_inputs& in, std::size_t ext_count, AudioMode audio_mode,
                                  bool guide0_prompt_only, AudioWindow audio_window = {}) noexcept {
  if (ext_count != 1 || !has_single_guide(in) || guide0_prompt_only) return false;
  if (in.guide_count == 0) return true;
  return audio_mode == AudioMode::forced || is_partial_audio_lock(audio_mode, audio_window) || !in.guides ||
         in.guides[0].audio == nullptr;
}

}

std::pair<int, int> size_short_edge(int width, int height, int low, int high) {
  if (width <= 0 || height <= 0 || low <= 0 || high < low)
    throw std::runtime_error("geometry: size_short_edge needs positive dimensions and low <= high");
  const int short_edge = std::min(width, height);
  const double scale = double(std::clamp(short_edge, low, high)) / double(short_edge);
  return {std::max(k_canvas_multiple, round_to(width * scale, k_canvas_multiple)),
          std::max(k_canvas_multiple, round_to(height * scale, k_canvas_multiple))};
}

int latent_frames(int frames) {
  if (frames <= 0) return 0;
  if (frames == 1) return 1;
  return frames <= 5 ? 2 : (frames - 5) / 17 * 5 + 2;
}

int round_up_frames(int frames) {
  if (frames < 0) throw std::runtime_error("inputs: frames must be non-negative");
  const int rem = (5 - (frames % 17) + 17) % 17;
  if (frames > std::numeric_limits<int>::max() - rem)
    throw std::runtime_error("inputs: frames exceeds maximum supported value");
  return frames + rem;
}

int audio_ticks_for_frames(int frames) {
  if (frames <= 1) return 0;
  const double audio_ticks = std::nearbyint(double(frames) / k_fps * k_audio_hz);
  if (!std::isfinite(audio_ticks) || audio_ticks < 0.0 || audio_ticks > double(std::numeric_limits<int>::max()))
    throw std::runtime_error("inputs: audio tick count exceeds maximum supported value");
  return int(audio_ticks);
}

std::vector<tela_picture> input_sheets(const tela_inputs& in) {
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must not be negative");
  if (in.sheet_count > 0) {
    if (!in.sheets) throw std::runtime_error("inputs: sheets is NULL with positive sheet_count");
    return {in.sheets, in.sheets + in.sheet_count};
  }
  if (!in.sheet && in.sheet_width == 0 && in.sheet_height == 0) return {};
  return {tela_picture{in.sheet, in.sheet_width, in.sheet_height, 0.0, 0}};
}

std::vector<tela_audio_ref> input_audios(const tela_inputs& in) {
  if (in.audio_ref_count < 0) throw std::runtime_error("inputs: audio_ref_count must not be negative");
  if (in.audio_ref_count > k_max_audio_refs)
    throw std::runtime_error("inputs: audio_ref_count exceeds maximum of " + std::to_string(k_max_audio_refs));
  if (in.audio_ref_count > 0) {
    if (!in.audio_refs) throw std::runtime_error("inputs: audio_refs is NULL with positive audio_ref_count");
    return {in.audio_refs, in.audio_refs + in.audio_ref_count};
  }
  if (!in.audio) return {};
  if (in.guide_count == 1 && in.guides && in.audio == in.guides[0].audio) return {};
  return {tela_audio_ref{in.audio, in.audio_samples, in.audio_rate, in.audio_channels}};
}

std::vector<tela_audio_ref> standalone_audios(const tela_inputs& in, AudioMode audio_mode, bool guide0_prompt_only,
                                              AudioWindow audio_window) {
  std::vector<tela_audio_ref> ext = input_audios(in);
  if (attaches_ext_to_single_guide(in, ext.size(), audio_mode, guide0_prompt_only, audio_window)) return {};
  return ext;
}

std::vector<tela_video> input_guides(const tela_inputs& in, AudioMode audio_mode, bool guide0_prompt_only,
                                     AudioWindow audio_window) {
  if (in.guide_count < 0) throw std::runtime_error("inputs: guide_count must not be negative");
  if (in.guide_count > k_max_guides)
    throw std::runtime_error("inputs: guide_count exceeds maximum of " + std::to_string(k_max_guides));
  const std::vector<tela_audio_ref> ext = input_audios(in);
  if (in.guide_count > 0) {
    if (!in.guides) throw std::runtime_error("inputs: guides is NULL with positive guide_count");
    std::vector<tela_video> out(in.guides, in.guides + in.guide_count);
    if (attaches_ext_to_single_guide(in, ext.size(), audio_mode, guide0_prompt_only, audio_window)) {
      out[0].audio = ext[0].pcm;
      out[0].audio_samples = ext[0].samples;
      out[0].audio_rate = ext[0].rate;
      out[0].audio_channels = ext[0].channels;
    }
    return out;
  }
  if (!in.guide && in.guide_frames == 0 && in.guide_width == 0 && in.guide_height == 0) return {};
  const tela_audio_ref leg = (ext.size() == 1 && !guide0_prompt_only) ? ext[0] : tela_audio_ref{};
  return {tela_video{in.guide, in.guide_frames, in.guide_width, in.guide_height, in.guide_fps, 0.0,
                   leg.pcm, leg.samples, leg.rate, leg.channels, 0}};
}

tela_audio_ref forced_audio_source(const tela_inputs& in, AudioMode audio_mode, bool guide0_prompt_only,
                                   AudioWindow audio_window) {
  const std::vector<tela_video> guides = input_guides(in, audio_mode, guide0_prompt_only, audio_window);
  const std::vector<tela_audio_ref> sa = standalone_audios(in, audio_mode, guide0_prompt_only, audio_window);
  if (guides.size() == 1 && !guide0_prompt_only && sa.empty())
    return {guides[0].audio, guides[0].audio_samples, guides[0].audio_rate, guides[0].audio_channels};
  if (sa.size() == 1) return sa[0];
  return {};
}

void resolve_render_audio(tela_inputs& eff, PackSettings& pack, bool has_explicit_audio_mode,
                          std::vector<float>& canvas_audio_buf, inpaint::CanvasMedia& canvas, int canvas_frames,
                          bool has_canvas_audio_latent) {
  if (pack.audio_mode == AudioMode::none) return;
  const bool g0_prompt = pack.is_prompt_guide(0);
  const std::vector<tela_video> raw_guides = input_guides(eff, pack.audio_mode, g0_prompt, pack.audio_window);
  const std::vector<tela_audio_ref> raw_sa = standalone_audios(eff, pack.audio_mode, g0_prompt, pack.audio_window);
  const bool has_external_audio = !input_audios(eff).empty();
  bool prompt_only_guides = !raw_guides.empty();
  for (std::size_t i = 0; i < raw_guides.size(); ++i)
    if (!pack.is_prompt_guide(i)) { prompt_only_guides = false; break; }
  if (pack.audio_mode == AudioMode::forced && prompt_only_guides && !has_external_audio && !pack.is_remake) {
    if (has_explicit_audio_mode)
      throw std::runtime_error(
          "inputs: --audio forced needs the guide's soundtrack, but every guide video is :prompt and has no VAE "
          "audio rows; pass --audio generate or --audio none");
    pack.audio_mode = AudioMode::generate;
  }
  if (has_canvas_audio_latent && raw_guides.empty() && !has_external_audio) {
    if (!has_explicit_audio_mode)
      pack.audio_mode = pack.resume_step > 0 ? AudioMode::generate : AudioMode::locked_latent;
    else if (pack.audio_mode == AudioMode::forced)
      pack.audio_mode = AudioMode::locked_latent;
    return;
  }
  if (pack.is_lock_video && !has_explicit_audio_mode && !pack.has_audio_window()) {
    pack.audio_mode = AudioMode::generate;
  }
  const bool usable_canvas_audio =
      canvas_frames > 1 && raw_guides.empty() && !has_external_audio && pack.audio_mode == AudioMode::forced &&
      canvas.audio_samples > 0 && canvas.audio_rate > 0 &&
      canvas.audio.size() >= std::size_t(canvas.audio_samples) * 2 &&
      (std::int64_t(canvas.audio_samples) * k_audio_vae_rate + canvas.audio_rate - 1) / canvas.audio_rate >=
          k_samples_per_step;
  if (usable_canvas_audio) {
    canvas_audio_buf = std::move(canvas.audio);
    eff.audio = canvas_audio_buf.data();
    eff.audio_samples = canvas.audio_samples;
    eff.audio_rate = canvas.audio_rate;
    eff.audio_channels = 2;
  }
  const std::vector<tela_audio_ref> eff_sa =
      usable_canvas_audio ? standalone_audios(eff, pack.audio_mode, g0_prompt, pack.audio_window) : raw_sa;
  const bool has_single_audio =
      (raw_guides.size() == 1 && !g0_prompt && raw_guides[0].audio != nullptr && eff_sa.empty()) ||
      ((raw_guides.empty() || prompt_only_guides) && eff_sa.size() == 1);
  const bool scoped_single_guide =
      raw_guides.size() == 1 && !g0_prompt && raw_guides[0].window_mask != 0 && !has_external_audio;
  if (pack.audio_mode == AudioMode::forced && !has_explicit_audio_mode && !pack.is_remake) {
    if (raw_guides.size() >= 2 || scoped_single_guide || !has_single_audio) pack.audio_mode = AudioMode::generate;
  }
}

Geometry geometry(const tela_inputs& in, const PackSettings& settings, const KeyframeInputs* keyframes) {
  const auto refuse = [](const std::string& what) { throw std::runtime_error("inputs: " + what); };
  const bool g0_prompt = settings.is_prompt_guide(0);
  const std::vector<tela_video> guides = input_guides(in, settings.audio_mode, g0_prompt, settings.audio_window);
  for (int idx : settings.prompt_refs.guides) {
    if (idx < 0 || std::size_t(idx) >= guides.size())
      refuse("prompt-refs guide index " + std::to_string(idx) + " is out of range for " +
             std::to_string(guides.size()) + " guide(s)");
  }
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const std::string label = guides.size() == 1 ? "the guide" : "guide " + std::to_string(i + 1);
    const bool prompt_only = settings.is_prompt_guide(i);
    if (settings.is_remake && prompt_only)
      refuse(label + " is :prompt, but remake runs the text encoder without vision embeddings and needs VAE latents");
    if (guides[i].frames < 5 || std::min(guides[i].width, guides[i].height) <= 0)
      refuse(label + " needs at least 5 frames of a positive size");
    if (std::abs(guides[i].fps - k_fps) > 1e-3)
      refuse(label + " is " + std::to_string(guides[i].fps) + " fps, the engine renders at 24");
    if (!std::isfinite(guides[i].megapixels) || guides[i].megapixels < 0)
      refuse(label + " megapixels must be non-negative");
  }
  const bool has_first = keyframes != nullptr && keyframes->has_first();
  const bool has_last = keyframes != nullptr && keyframes->has_last();
  if (has_first && std::min(keyframes->first.width, keyframes->first.height) <= 0)
    refuse("first_frame has no pixels");
  if (has_last && std::min(keyframes->last.width, keyframes->last.height) <= 0)
    refuse("last_frame has no pixels");
  const std::vector<tela_picture> pics = input_sheets(in);
  for (int idx : settings.prompt_refs.sheets) {
    if (idx < 0 || std::size_t(idx) >= pics.size())
      refuse("prompt-refs sheet index " + std::to_string(idx) + " is out of range for " +
             std::to_string(pics.size()) + " sheet(s)");
  }
  for (std::size_t i = 0; i < pics.size(); ++i) {
    if (settings.is_prompt_sheet(i)) {
      const bool pinned = i < settings.pins.size() && settings.pins[i] >= 0;
      if (pinned)
        refuse("sheet " + std::to_string(i + 1) + " is :prompt but its --pins entry makes it a VAE keyframe");
      if (settings.is_remake)
        refuse("remake runs the text encoder without vision embeddings and needs VAE latents from every reference image");
    }
    if (std::min(pics[i].width, pics[i].height) <= 0)
      refuse(pics.size() == 1 ? "the sheet has no pixels" : "sheet " + std::to_string(i + 1) + " has no pixels");
    if (!std::isfinite(pics[i].megapixels) || pics[i].megapixels < 0)
      refuse("sheet " + std::to_string(i + 1) + " megapixels must be non-negative");
  }
  if (in.frames < 0) refuse("frames must be non-negative");
  const int visual_refmod_count = std::max(0, settings.visual_refmod_count);
  if (settings.is_remake) {
    if (guides.empty()) refuse("remake mode requires a guide video (--ref <video.mp4>)");
    if (guides.size() > 1) refuse("remake mode supports at most one guide video");
    if (pics.size() + std::size_t(visual_refmod_count) == 0)
      refuse("remake mode requires at least one reference image (--ref <image.png> or --refmod <name>)");
    if (in.frames == 1) refuse("remake mode requires video generation (--frames >= 5)");
  }

  Geometry g;
  g.is_remake = settings.is_remake;
  g.audio_mode = settings.audio_mode;
  g.audio_window = settings.audio_window;
  g.visual_refmod_count = visual_refmod_count;
  if (in.frames == 1 || (in.frames == 0 && settings.is_image_model)) {
    g.frames = 1;
  } else if (in.frames > 1) {
    if (settings.is_image_model)
      refuse("image-only checkpoint only supports single-frame rendering (--frames 1)");
    g.frames = round_up_frames(in.frames);
  } else {
    g.frames = !guides.empty() ? clip_frames(guides[0].frames) : 73;
  }
  if (!guides.empty() && g.frames < 5)
    refuse("guide video requires video generation (--frames >= 5)");
  if (settings.is_facefix && settings.is_remake)
    refuse("--facefix cannot be combined with --remake");
  if (settings.is_facefix && (has_first || has_last || !settings.pins.empty()))
    refuse("--facefix cannot be combined with --first-frame, --last-frame, or --pins");
  if (settings.is_remake && guides[0].frames < g.frames)
    refuse("remake guide has " + std::to_string(guides[0].frames) + " frames, " + std::to_string(g.frames) + " needed");
  if ((has_first || has_last) && g.frames < 5)
    refuse("first_frame and last_frame require video generation (--frames >= 5)");
  if (!settings.pins.empty()) {
    if (g.frames < 5) refuse("--pins requires video generation (--frames >= 5)");
    if (settings.pins.size() != pics.size())
      refuse("--pins must specify one frame index per reference image (" + std::to_string(settings.pins.size()) +
             " pins for " + std::to_string(pics.size()) + " refs)");
    for (std::size_t i = 0; i < settings.pins.size(); ++i) {
      const int pin = settings.pins[i];
      if (pin < -1 || pin >= g.frames)
        refuse("pin " + std::to_string(pin) + " must be in [0, " + std::to_string(g.frames) + ") or none");
      if (pin < 0) continue;
      if (has_first && pin == 0) refuse("--pins index 0 collides with --first-frame");
      if (has_last && pin == g.frames - 1)
        refuse("--pins index " + std::to_string(pin) + " collides with --last-frame");
      if (std::find(g.pins.begin(), g.pins.end(), pin) != g.pins.end())
        refuse("duplicate keyframe index " + std::to_string(pin) + " in --pins");
      g.pins.push_back(pin);
      g.pinned_sheets.push_back(int(i));
    }
    if (g.pins.empty()) refuse("--pins leaves every reference image unpinned; omit --pins instead");
  }
  if (in.width || in.height) {
    if (in.width % k_canvas_multiple || in.height % k_canvas_multiple || std::min(in.width, in.height) <= 0)
      refuse("the output size " + std::to_string(in.width) + "x" + std::to_string(in.height) + " is not a positive multiple of 32");
    g.width = in.width, g.height = in.height;
  } else if (extend_geometry_is_inherited(settings) && g.frames > 1 && guides.empty() && !has_first && !has_last) {
    // --extend keeps clip WxH
    // with or without a --ref sheet
    g.width = std::max(k_canvas_multiple, round_to(settings.extend_width, k_canvas_multiple));
    g.height = std::max(k_canvas_multiple, round_to(settings.extend_height, k_canvas_multiple));
    g.extend_canvas_inherited = true;
  } else if (!guides.empty()) {
    std::tie(g.width, g.height) = fit_mp(guides[0].width, guides[0].height, settings.megapixels, k_canvas_multiple);
  } else if (has_first) {
    std::tie(g.width, g.height) = fit_mp(keyframes->first.width, keyframes->first.height, settings.megapixels, k_canvas_multiple);
  } else if (has_last) {
    std::tie(g.width, g.height) = fit_mp(keyframes->last.width, keyframes->last.height, settings.megapixels, k_canvas_multiple);
  } else if (!pics.empty()) {
    std::tie(g.width, g.height) = fit_mp(pics[0].width, pics[0].height, settings.megapixels, k_canvas_multiple);
  } else if (g.frames == 1) {
    std::tie(g.width, g.height) = fit_mp(1, 1, settings.megapixels, k_canvas_multiple);
  } else {
    std::tie(g.width, g.height) = fit_mp(16, 9, settings.megapixels, k_canvas_multiple);
  }
  g.has_first_frame = has_first;
  g.has_last_frame = has_last;
  g.video_t = latent_frames(g.frames);
  g.audio_t = audio_ticks_for_frames(g.frames);

  if (!guides.empty() && g.frames >= 5) {
    g.guides.reserve(guides.size());
    for (std::size_t gi = 0; gi < guides.size(); ++gi) {
      const tela_video& v = guides[gi];
      GuideGeometry gg{};
      if (settings.is_remake) {
        gg.frames = g.frames;
        if (v.megapixels > 0 || settings.has_explicit_guide_megapixels) {
          const double mp = v.megapixels > 0 ? v.megapixels : settings.guide_megapixels;
          if (!std::isfinite(mp) || mp <= 0) refuse("guide_megapixels must be positive");
          const auto [gw, gh] = fit_mp(g.width, g.height, mp, k_canvas_multiple);
          gg.width = gg.feed_width = std::max(k_canvas_multiple, gw);
          gg.height = gg.feed_height = std::max(k_canvas_multiple, gh);
        } else {
          gg.width = gg.feed_width = g.width, gg.height = gg.feed_height = g.height;
        }
      } else {
        gg.frames = clip_frames(std::min(v.frames, g.frames));
        const double mp = v.megapixels > 0 ? v.megapixels : settings.guide_megapixels;
        if (!std::isfinite(mp) || mp <= 0) refuse("guide_megapixels must be positive");
        std::tie(gg.feed_width, gg.feed_height) = fit_mp(v.width, v.height, mp, k_feed_multiple);
        std::tie(gg.width, gg.height) = reference_canvas(gg.feed_width, gg.feed_height);
      }
      if (v.audio && g.audio_t > 0)
        gg.audio = compute_audio(v.audio_samples, v.audio_rate, v.audio_channels, g.frames, settings.is_remake);
      gg.window_mask = v.window_mask;
      gg.is_prompt_only = settings.is_prompt_guide(gi);
      g.guides.push_back(gg);
    }
  }

  if (settings.sheet_megapixels && (!std::isfinite(*settings.sheet_megapixels) || *settings.sheet_megapixels <= 0))
    refuse("sheet_megapixels must be positive");
  const double default_pixels = settings.sheet_megapixels ? *settings.sheet_megapixels * 1024 * 1024 : double(g.width) * g.height;
  const int remake_short_edge = std::min(g.width, g.height);
  g.sheets.reserve(pics.size());
  for (std::size_t si = 0; si < pics.size(); ++si) {
    const tela_picture& pic = pics[si];
    const bool prompt_only = settings.is_prompt_sheet(si);
    if (settings.sheet_short_edge > 0 && pic.megapixels <= 0 && !settings.sheet_megapixels) {
      const auto [sw, sh] = size_short_edge(pic.width, pic.height, settings.sheet_short_edge, settings.sheet_short_edge);
      g.sheets.push_back({sw, sh, sw, sh, pic.window_mask, prompt_only});
    } else if (settings.is_remake && pic.megapixels <= 0 && !settings.sheet_megapixels) {
      const auto [sw, sh] = size_short_edge(pic.width, pic.height, remake_short_edge, remake_short_edge);
      g.sheets.push_back({sw, sh, 0, 0, pic.window_mask, prompt_only});
    } else if (settings.is_image_model && pic.megapixels <= 0 && !settings.sheet_megapixels) {
      const auto [vw, vh] = size_short_edge(pic.width, pic.height, 1024, 2048);
      const auto [qw, qh] = size_short_edge(pic.width, pic.height, 1024, 1024);
      g.sheets.push_back({vw, vh, qw, qh, pic.window_mask, prompt_only});
    } else {
      const double sheet_pixels = pic.megapixels > 0 ? pic.megapixels * 1024 * 1024 : default_pixels;
      const double scale = std::min(1.0, std::sqrt(sheet_pixels / (double(pic.width) * pic.height)));
      const int sw = std::max(k_canvas_multiple, round_to(pic.width * scale, k_canvas_multiple));
      const int sh = std::max(k_canvas_multiple, round_to(pic.height * scale, k_canvas_multiple));
      g.sheets.push_back({sw, sh, sw, sh, pic.window_mask, prompt_only});
    }
  }
  g.sheet_width = g.sheets.empty() ? 0 : g.sheets[0].width;
  g.sheet_height = g.sheets.empty() ? 0 : g.sheets[0].height;

  const std::vector<tela_audio_ref> sa_in = standalone_audios(in, settings.audio_mode, g0_prompt, settings.audio_window);
  const bool track_sa = g.audio_t > 0 && !settings.is_remake;
  if (track_sa) g.standalone_audios.reserve(sa_in.size());
  for (std::size_t i = 0; i < sa_in.size(); ++i) {
    const std::string label = sa_in.size() == 1 ? "the audio" : "audio ref " + std::to_string(i + 1);
    if (!sa_in[i].pcm || sa_in[i].samples <= 0) refuse(label + " has no samples");
    if (sa_in[i].rate <= 0 || sa_in[i].channels < 1 || sa_in[i].channels > 2)
      refuse(label + " needs a sample rate and one or two channels");
    if (track_sa) g.standalone_audios.push_back(compute_audio(sa_in[i].samples, sa_in[i].rate, sa_in[i].channels, g.frames, false));
  }
  if (settings.is_remake && settings.audio_mode == AudioMode::forced && g.audio_t > 0) {
    const std::int64_t target_32k =
        std::int64_t(std::nearbyint(double(std::int64_t(g.frames) + 1) / k_fps * k_audio_vae_rate));
    const std::int64_t aligned =
        ((target_32k + k_samples_per_step - 1) / k_samples_per_step) * k_samples_per_step;
    if (aligned > std::numeric_limits<int>::max())
      refuse("audio sample count exceeds maximum supported value");
    g.target_audio_samples = int(aligned);
  }
  return g;
}

}
