#include "models/h3/av_latent.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <numbers>
#include <string>
#include <utility>

namespace tela::models::h3::av_latent {
namespace {

constexpr int k_int_max = std::numeric_limits<int>::max();
constexpr int k_max_valid_t = ((k_int_max - 5) / vae::k_clip_length) * 5 + 2;
constexpr int k_audio_rows = model::audio_in * model::audio_streams;
constexpr float k_exact_l1_thresh = 1e-4f;
constexpr float k_auto_l1_max = 0.05f;
constexpr float k_auto_tie_margin = 1e-3f;
constexpr int k_audio_fade_ticks = 4;

[[noreturn]] void fail(std::string_view tag, const std::string& msg) {
  throw engine::ValidationError(std::string(tag) + ": " + msg, std::string(tag));
}

bool valid_latent_t(std::int64_t t) noexcept {
  return t >= 1 && t <= k_max_valid_t && (t == 1 || (t - 2) % 5 == 0);
}

bool valid_latent_hw(std::int64_t h, std::int64_t w) noexcept {
  return h >= model::patch && w >= model::patch && (h % model::patch) == 0 && (w % model::patch) == 0 &&
         h <= k_int_max / vae::k_vae_ratio && w <= k_int_max / vae::k_vae_ratio;
}

std::size_t checked_video_count(int t, int h, int w, std::string_view tag) {
  const std::size_t max_elems = std::vector<float>{}.max_size();
  std::size_t count = std::size_t(model::latent_channels);
  for (int dim : {t, h, w}) {
    if (dim <= 0 || count > max_elems / std::size_t(dim))
      fail(tag, "latent video tensor exceeds float storage limit");
    count *= std::size_t(dim);
  }
  return count;
}

std::size_t checked_audio_count(int audio_t, std::string_view tag) {
  const std::size_t max_elems = std::vector<float>{}.max_size();
  if (audio_t <= 0 || std::size_t(k_audio_rows) > max_elems / std::size_t(audio_t))
    fail(tag, "latent audio tensor exceeds float storage limit");
  return std::size_t(k_audio_rows) * std::size_t(audio_t);
}

int validate_audio_header(const Safetensors& st, const char* name, std::string_view tag) {
  const TensorView& ainfo = st.at(name);
  if (!is_float_dtype(ainfo.dtype))
    fail(tag, std::format("needs F32, F16 or BF16 '{}' values", name));
  if (ainfo.shape.size() != 3 || ainfo.shape[0] != model::audio_in || ainfo.shape[1] != model::audio_streams ||
      ainfo.shape[2] <= 0 || ainfo.shape[2] > k_int_max)
    fail(tag, std::format("needs '{}' shape [{},{},A], got {}", name, model::audio_in, model::audio_streams,
                          format_shape(ainfo.shape)));
  const int at = int(ainfo.shape[2]);
  (void)checked_audio_count(at, tag);
  return at;
}

std::vector<float> read_checked_floats(const Safetensors& st, const char* name, std::size_t expected,
                                       std::string_view tag) {
  std::vector<float> data = read_as<float>(st, name);
  if (data.size() != expected) fail(tag, std::format("'{}' element count mismatch", name));
  if (!std::ranges::all_of(data, [](float v) { return std::isfinite(v); }))
    fail(tag, std::format("'{}' contains non-finite values", name));
  return data;
}

void validate_info(const Info& info, std::string_view tag) {
  if (!valid_latent_t(info.t)) fail(tag, std::format("invalid latent time dimension {}", info.t));
  if (!valid_latent_hw(info.h, info.w))
    fail(tag, std::format("invalid latent spatial dimensions {}x{}", info.w, info.h));
  const int expected_frames = vae::Decoder::output_frames(info.t);
  if (info.frames != expected_frames || engine::latent_frames(expected_frames) != info.t)
    fail(tag, std::format("latent frames {} do not match time dimension {}", info.frames, info.t));
  (void)checked_video_count(info.t, info.h, info.w, tag);
  if (info.audio_t < 0) fail(tag, "negative audio time dimension");
  if (info.audio_t > 0) (void)checked_audio_count(info.audio_t, tag);
}

void validate_data(const Data& d, std::string_view tag) {
  validate_info(d.info, tag);
  const std::size_t vcount = checked_video_count(d.info.t, d.info.h, d.info.w, tag);
  if (d.video.size() != vcount) fail(tag, "'video' element count mismatch");
  if (!std::ranges::all_of(d.video, [](float v) { return std::isfinite(v); }))
    fail(tag, "'video' contains non-finite values");
  if (!d.audio.empty()) {
    const std::size_t acount = checked_audio_count(d.info.audio_t, tag);
    if (d.audio.size() != acount) fail(tag, "'audio' element count mismatch");
    if (!std::ranges::all_of(d.audio, [](float v) { return std::isfinite(v); }))
      fail(tag, "'audio' contains non-finite values");
  }
  if (!d.audio_state.empty()) {
    const std::size_t scount = checked_audio_count(d.info.audio_t, tag);
    if (d.audio_state.size() != scount) fail(tag, "'audio_state' element count mismatch");
    if (!std::ranges::all_of(d.audio_state, [](float v) { return std::isfinite(v); }))
      fail(tag, "'audio_state' contains non-finite values");
  }
  if (d.audio.empty() && d.audio_state.empty() && d.info.audio_t != 0)
    fail(tag, "'audio_t' is non-zero with empty audio tensors");
}

float overlap_mean_l1(const Data& prev, const Data& curr, int ov_t) noexcept {
  const std::size_t hw = std::size_t(prev.info.h) * std::size_t(prev.info.w);
  const std::size_t ov_plane = std::size_t(ov_t) * hw;
  const int prev_start = prev.info.t - ov_t;
  double sum = 0.0;
  for (int c = 0; c < model::latent_channels; ++c) {
    const float* p = prev.video.data() + (std::size_t(c) * std::size_t(prev.info.t) + std::size_t(prev_start)) * hw;
    const float* q = curr.video.data() + (std::size_t(c) * std::size_t(curr.info.t)) * hw;
    for (std::size_t i = 0; i < ov_plane; ++i) sum += std::fabs(double(p[i]) - double(q[i]));
  }
  return float(sum / double(std::size_t(model::latent_channels) * ov_plane));
}

int detect_overlap_t(const Data& prev, const Data& curr, std::size_t join_idx) {
  int best_exact_t = -1;
  int best_t = -1;
  int candidates = 0;
  float best_l1 = std::numeric_limits<float>::infinity();
  float second_l1 = std::numeric_limits<float>::infinity();
  for (int ov_t = 2; ov_t <= prev.info.t && ov_t < curr.info.t; ov_t += 5) {
    const float l1 = overlap_mean_l1(prev, curr, ov_t);
    ++candidates;
    if (l1 <= k_exact_l1_thresh) best_exact_t = ov_t;
    if (l1 < best_l1) {
      second_l1 = best_l1;
      best_l1 = l1;
      best_t = ov_t;
    } else if (l1 < second_l1) {
      second_l1 = l1;
    }
  }
  if (candidates == 0) {
    fail("stitch", std::format("join {}->{}: segments ({}f, {}f) have no valid 5+17k overlap", join_idx, join_idx + 1,
                               prev.info.frames, curr.info.frames));
  }
  if (best_exact_t > 0) return best_exact_t;
  if (best_t < 0 || best_l1 > k_auto_l1_max) {
    fail("stitch",
         std::format("join {}->{}: cannot auto-detect overlap (best mean L1 {:.5f} > {:.2f}); pass --overlap <N> or "
                     ":overlap=<N>",
                     join_idx, join_idx + 1, best_l1, k_auto_l1_max));
  }
  if (candidates >= 2 && (second_l1 - best_l1) <= k_auto_tie_margin) {
    fail("stitch",
         std::format("join {}->{}: ambiguous auto-detected overlap (best mean L1 {:.5f}, runner-up {:.5f}, margin <= "
                     "{:.4f}); pass --overlap <N> or :overlap=<N>",
                     join_idx, join_idx + 1, best_l1, second_l1, k_auto_tie_margin));
  }
  return best_t;
}

}

bool is_path(const std::filesystem::path& path) {
  return parse::ascii_lower(parse::utf8_from_path(path.extension())) == ".safetensors";
}

Info probe(const Safetensors& st, std::string_view tag) {
  if (!st.has("video")) fail(tag, "missing 'video' tensor");
  const TensorView& vinfo = st.at("video");
  if (!is_float_dtype(vinfo.dtype)) fail(tag, "needs F32, F16 or BF16 'video' values");
  if (vinfo.shape.size() != 4 || vinfo.shape[0] != model::latent_channels)
    fail(tag, std::format("needs 'video' shape [{},T,H,W], got {}", model::latent_channels, format_shape(vinfo.shape)));
  const std::int64_t t = vinfo.shape[1], h = vinfo.shape[2], w = vinfo.shape[3];
  if (!valid_latent_t(t)) fail(tag, std::format("invalid latent time dimension {}", t));
  if (!valid_latent_hw(h, w)) fail(tag, std::format("invalid latent spatial dimensions {}x{}", w, h));

  Info info;
  info.t = int(t);
  info.h = int(h);
  info.w = int(w);
  info.frames = vae::Decoder::output_frames(info.t);
  if (engine::latent_frames(info.frames) != info.t) fail(tag, "latent frames do not round-trip");
  (void)checked_video_count(info.t, info.h, info.w, tag);

  if (st.has("audio")) info.audio_t = validate_audio_header(st, "audio", tag);
  if (st.has("audio_state")) {
    const int st_t = validate_audio_header(st, "audio_state", tag);
    if (info.audio_t > 0 && st_t != info.audio_t)
      fail(tag, std::format("'audio_state' time {} does not match 'audio' time {}", st_t, info.audio_t));
    info.audio_t = st_t;
    info.has_audio_state = true;
  }
  return info;
}

Info probe(const std::filesystem::path& path, std::string_view tag) {
  const Safetensors st(path);
  return probe(st, tag);
}

Data read(const Safetensors& st, std::string_view tag) {
  Data out;
  out.info = probe(st, tag);
  const std::size_t vcount = checked_video_count(out.info.t, out.info.h, out.info.w, tag);
  out.video = read_checked_floats(st, "video", vcount, tag);
  if (st.has("audio")) {
    const std::size_t acount = checked_audio_count(out.info.audio_t, tag);
    out.audio = read_checked_floats(st, "audio", acount, tag);
  }
  if (st.has("audio_state")) {
    const std::size_t scount = checked_audio_count(out.info.audio_t, tag);
    out.audio_state = read_checked_floats(st, "audio_state", scount, tag);
  }
  return out;
}

Data read(const std::filesystem::path& path, std::string_view tag) {
  const Safetensors st(path);
  return read(st, tag);
}

void write(const std::filesystem::path& path, const Data& data, std::string_view family,
           std::string_view metadata_json) {
  validate_data(data, "write");
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.emplace_back("video", TensorView{Dtype::f32,
                                           {model::latent_channels, data.info.t, data.info.h, data.info.w},
                                           reinterpret_cast<const std::byte*>(data.video.data()),
                                           data.video.size() * sizeof(float)});
  if (!data.audio.empty()) {
    tensors.emplace_back("audio", TensorView{Dtype::f32,
                                             {model::audio_in, model::audio_streams, data.info.audio_t},
                                             reinterpret_cast<const std::byte*>(data.audio.data()),
                                             data.audio.size() * sizeof(float)});
  }
  if (!data.audio_state.empty()) {
    tensors.emplace_back("audio_state", TensorView{Dtype::f32,
                                                   {model::audio_in, model::audio_streams, data.info.audio_t},
                                                   reinterpret_cast<const std::byte*>(data.audio_state.data()),
                                                   data.audio_state.size() * sizeof(float)});
  }
  std::vector<std::pair<std::string, std::string>> meta = {{"format", "tela_av_latent_v1"}};
  if (!family.empty()) meta.emplace_back("family", std::string(family));
  if (!metadata_json.empty()) meta.emplace_back("tela", std::string(metadata_json));
  write_safetensors(path, tensors, meta);
}

SlicePlan plan_slice(const Info& src, int requested_frames, bool from_tail, bool include_audio, std::string_view tag) {
  validate_info(src, tag);
  if (src.has_audio_state)
    fail(tag, "cannot slice incomplete early-stop latent containing 'audio_state'; finish denoising or use --canvas --resume-step");
  if (requested_frames < 0) fail(tag, "requested frame count must be non-negative");
  const int raw_frames = requested_frames > 0 ? std::min(src.frames, requested_frames) : src.frames;
  const int snapped = engine::snap_guide_frames(raw_frames);
  const int slice_t = engine::latent_frames(snapped);
  if (slice_t <= 0 || slice_t > src.t) fail(tag, "sliced latent length exceeds source");
  if (from_tail && src.t > 1 && slice_t == 1)
    fail(tag, "cannot tail-slice 1 frame from a multi-frame video latent (requires phase-0 start, 5+17k frames)");
  const int start_t = from_tail ? (src.t - slice_t) : 0;
  if (start_t < 0 || (start_t % 5) != 0)
    fail(tag, std::format("latent slice start {} is not on an H3 phase-0 (5-latent) boundary", start_t));

  SlicePlan plan;
  plan.out.t = slice_t;
  plan.out.h = src.h;
  plan.out.w = src.w;
  plan.out.frames = snapped;
  plan.start_t = start_t;

  if (include_audio && src.audio_t > 0 && snapped > 1) {
    const int want_ticks = engine::audio_ticks_for_frames(snapped);
    if (want_ticks <= 0 || want_ticks > src.audio_t)
      fail(tag, std::format("latent audio has {} ticks, need at least {} for {} frames", src.audio_t, want_ticks,
                            snapped));
    plan.out.audio_t = want_ticks;
    plan.audio_start = from_tail ? (src.audio_t - want_ticks) : 0;
  }
  return plan;
}

Data slice(const Data& src, int requested_frames, bool from_tail, bool include_audio, std::string_view tag) {
  validate_data(src, tag);
  if (!src.audio_state.empty())
    fail(tag, "cannot slice incomplete early-stop latent containing 'audio_state'; finish denoising or use --canvas --resume-step");
  const SlicePlan plan = plan_slice(src.info, requested_frames, from_tail, include_audio && !src.audio.empty(), tag);

  Data out;
  out.info = plan.out;
  const std::size_t hw = std::size_t(src.info.h) * std::size_t(src.info.w);
  out.video.resize(std::size_t(model::latent_channels) * std::size_t(plan.out.t) * hw);
  for (int c = 0; c < model::latent_channels; ++c) {
    const float* s = src.video.data() + (std::size_t(c) * std::size_t(src.info.t) + std::size_t(plan.start_t)) * hw;
    float* d = out.video.data() + (std::size_t(c) * std::size_t(plan.out.t)) * hw;
    std::copy_n(s, std::size_t(plan.out.t) * hw, d);
  }

  if (plan.out.audio_t > 0) {
    out.audio.resize(std::size_t(k_audio_rows) * std::size_t(plan.out.audio_t));
    for (int r = 0; r < k_audio_rows; ++r) {
      const float* s = src.audio.data() + std::size_t(r) * std::size_t(src.info.audio_t) + std::size_t(plan.audio_start);
      float* d = out.audio.data() + std::size_t(r) * std::size_t(plan.out.audio_t);
      std::copy_n(s, std::size_t(plan.out.audio_t), d);
    }
  }
  return out;
}

void validate_stitch_headers(std::span<const Info> infos, std::span<const int> join_overlaps, std::string_view tag) {
  if (infos.empty()) fail(tag, "at least one latent segment is required");
  if (infos.size() > k_max_stitch_segments)
    fail(tag, std::format("at most {} latent segments are supported, got {}", k_max_stitch_segments, infos.size()));
  if (!join_overlaps.empty() && join_overlaps.size() != infos.size() - 1)
    fail(tag, std::format("join_overlaps size {} must be empty or match {} joins", join_overlaps.size(),
                          infos.size() - 1));

  const int h = infos[0].h;
  const int w = infos[0].w;
  const bool has_audio = infos[0].audio_t > 0;
  for (std::size_t i = 0; i < infos.size(); ++i) {
    validate_info(infos[i], tag);
    if (infos[i].has_audio_state)
      fail(tag, std::format("segment {} contains 'audio_state' (incomplete early-stop latent); finish denoising first", i));
    if (infos[i].h != h || infos[i].w != w)
      fail(tag, std::format("segment {} spatial size {}x{} does not match segment 0 ({}x{})", i,
                            infos[i].width(), infos[i].height(), infos[0].width(), infos[0].height()));
    if ((infos[i].audio_t > 0) != has_audio)
      fail(tag, std::format("cannot mix audio and silent latent segments (segment {} disagrees with segment 0)", i));
    if (infos.size() > 1 && infos[i].t < 2)
      fail(tag, std::format("segment {} is a 1-frame still and cannot be stitched with other segments", i));
    if (i > 0 && !join_overlaps.empty() && join_overlaps[i - 1] >= 0) {
      const int ov = join_overlaps[i - 1];
      if (ov == 0)
        fail(tag, std::format("join {}->{}: overlap 0 is invalid on H3 5+17k grids", i - 1, i));
      if (ov < 5 || (ov - 5) % 17 != 0)
        fail(tag, std::format("join {}->{}: overlap {} must be 5 + 17k (5, 22, 39, ...)", i - 1, i, ov));
      const int ov_t = engine::latent_frames(ov);
      if (ov_t > infos[i - 1].t)
        fail(tag, std::format("join {}->{}: overlap {}f ({} latents) exceeds previous segment {}f ({} latents)", i - 1,
                              i, ov, ov_t, infos[i - 1].frames, infos[i - 1].t));
      if (ov_t >= infos[i].t)
        fail(tag, std::format("join {}->{}: overlap {}f ({} latents) consumes entire segment {} ({}f)", i - 1, i, ov,
                              ov_t, i, infos[i].frames));
    }
  }
}

StitchResult stitch(std::span<const Data> segments, std::span<const int> join_overlaps) {
  std::vector<Info> infos;
  infos.reserve(segments.size());
  for (std::size_t i = 0; i < segments.size(); ++i) {
    validate_data(segments[i], std::format("stitch[{}]", i));
    if (!segments[i].audio_state.empty())
      fail("stitch", std::format("segment {} contains 'audio_state' (incomplete early-stop latent); finish denoising first", i));
    infos.push_back(segments[i].info);
  }
  validate_stitch_headers(infos, join_overlaps, "stitch");

  if (segments.size() == 1) return {segments[0], {}};

  const int h = infos[0].h;
  const int w = infos[0].w;
  const bool has_audio = !segments[0].audio.empty();

  struct JoinPlan {
    int ov_t = 0;
    int ov_frames = 0;
    int ov_audio_ticks = 0;
    int add_audio_ticks = 0;
    int curr_audio_start = 0;
  };
  std::vector<JoinPlan> joins(segments.size() - 1);
  std::vector<int> overlap_frames;
  overlap_frames.reserve(segments.size() - 1);

  int total_t = segments[0].info.t;
  int total_frames = segments[0].info.frames;
  int cur_audio_t = has_audio ? segments[0].info.audio_t : 0;

  for (std::size_t j = 0; j + 1 < segments.size(); ++j) {
    const Data& prev = segments[j];
    const Data& curr = segments[j + 1];
    const int req_ov = join_overlaps.empty() ? -1 : join_overlaps[j];
    const int ov_t = req_ov < 0 ? detect_overlap_t(prev, curr, j) : engine::latent_frames(req_ov);
    const int ov_frames = req_ov < 0 ? vae::Decoder::output_frames(ov_t) : req_ov;
    const int add_t = curr.info.t - ov_t;
    const int add_frames = curr.info.frames - ov_frames;
    if (add_t <= 0 || add_frames <= 0)
      fail("stitch", std::format("join {}->{}: overlap exhausts segment {}", j, j + 1, j + 1));
    if (total_t > k_max_valid_t - add_t || total_frames > k_int_max - add_frames)
      fail("stitch", "stitched timeline exceeds maximum supported frame count");
    total_t += add_t;
    total_frames += add_frames;

    int ov_ticks = 0;
    int add_ticks = 0;
    int curr_start = 0;
    if (has_audio) {
      ov_ticks = engine::audio_ticks_for_frames(ov_frames);
      const int want_total_ticks = engine::audio_ticks_for_frames(total_frames);
      add_ticks = want_total_ticks - cur_audio_t;
      curr_start = curr.info.audio_t - add_ticks;
      if (ov_ticks <= 0 || ov_ticks >= curr.info.audio_t || ov_ticks > cur_audio_t ||
          add_ticks <= 0 || curr_start <= 0 || curr_start >= curr.info.audio_t || curr_start > cur_audio_t)
        fail("stitch",
             std::format("join {}->{}: audio overlap exhausted (accumulated={} ticks, target={} ticks, seg{} has {} ticks)",
                         j, j + 1, cur_audio_t, want_total_ticks, j + 1, curr.info.audio_t));
      cur_audio_t = want_total_ticks;
    }

    joins[j] = {ov_t, ov_frames, ov_ticks, add_ticks, curr_start};
    overlap_frames.push_back(ov_frames);
  }

  Data out;
  out.info.t = total_t;
  out.info.h = h;
  out.info.w = w;
  out.info.frames = total_frames;
  out.info.audio_t = cur_audio_t;

  const std::size_t hw = std::size_t(h) * std::size_t(w);
  out.video.resize(checked_video_count(total_t, h, w, "stitch"));
  for (int c = 0; c < model::latent_channels; ++c) {
    float* dst_c = out.video.data() + std::size_t(c) * std::size_t(total_t) * hw;
    const float* src0 = segments[0].video.data() + std::size_t(c) * std::size_t(segments[0].info.t) * hw;
    std::copy_n(src0, std::size_t(segments[0].info.t) * hw, dst_c);
    std::size_t write_t = std::size_t(segments[0].info.t);
    for (std::size_t j = 0; j < joins.size(); ++j) {
      const Data& curr = segments[j + 1];
      const int ov_t = joins[j].ov_t;
      const std::size_t add_t = std::size_t(curr.info.t - ov_t);
      const float* src = curr.video.data() + (std::size_t(c) * std::size_t(curr.info.t) + std::size_t(ov_t)) * hw;
      std::copy_n(src, add_t * hw, dst_c + write_t * hw);
      write_t += add_t;
    }
  }

  if (has_audio) {
    out.audio.resize(checked_audio_count(cur_audio_t, "stitch"));
    for (int r = 0; r < k_audio_rows; ++r) {
      const float* src0 = segments[0].audio.data() + std::size_t(r) * std::size_t(segments[0].info.audio_t);
      float* dst_r = out.audio.data() + std::size_t(r) * std::size_t(cur_audio_t);
      std::copy_n(src0, std::size_t(segments[0].info.audio_t), dst_r);
    }
    int write_a = segments[0].info.audio_t;
    for (std::size_t j = 0; j < joins.size(); ++j) {
      const Data& curr = segments[j + 1];
      const int ov_ticks = joins[j].ov_audio_ticks;
      const int curr_start = joins[j].curr_audio_start;
      const int add_ticks = joins[j].add_audio_ticks;
      const int fade = std::min({k_audio_fade_ticks, write_a, ov_ticks});
      if (fade > 0) {
        double tail_sum = 0.0;
        for (int r = 0; r < k_audio_rows; ++r) {
          const float* a = out.audio.data() + std::size_t(r) * std::size_t(cur_audio_t) + std::size_t(write_a - fade);
          const float* b =
              curr.audio.data() + std::size_t(r) * std::size_t(curr.info.audio_t) + std::size_t(ov_ticks - fade);
          for (int k = 0; k < fade; ++k) tail_sum += std::fabs(double(a[k]) - double(b[k]));
        }
        const float tail_l1 = float(tail_sum / double(std::size_t(k_audio_rows) * std::size_t(fade)));
        if (tail_l1 > k_exact_l1_thresh) {
          for (int k = 0; k < fade; ++k) {
            const float w_prev = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * (float(k) + 0.5f) / float(fade)));
            const float w_curr = 1.0f - w_prev;
            for (int r = 0; r < k_audio_rows; ++r) {
              float& dst_v =
                  out.audio[std::size_t(r) * std::size_t(cur_audio_t) + std::size_t(write_a - fade + k)];
              const float curr_v =
                  curr.audio[std::size_t(r) * std::size_t(curr.info.audio_t) + std::size_t(ov_ticks - fade + k)];
              dst_v = w_prev * dst_v + w_curr * curr_v;
            }
          }
        }
      }
      for (int r = 0; r < k_audio_rows; ++r) {
        const float* src =
            curr.audio.data() + std::size_t(r) * std::size_t(curr.info.audio_t) + std::size_t(curr_start);
        float* dst = out.audio.data() + std::size_t(r) * std::size_t(cur_audio_t) + std::size_t(write_a);
        std::copy_n(src, std::size_t(add_ticks), dst);
      }
      write_a += add_ticks;
    }
  }

  return {std::move(out), std::move(overlap_frames)};
}

}
