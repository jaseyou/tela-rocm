#pragma once

#include "models/h3/config.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace tela {
class Safetensors;
}

namespace tela::models::h3::av_latent {

inline constexpr std::size_t k_max_stitch_segments = 64;

struct Info {
  int t = 0;
  int h = 0;
  int w = 0;
  int frames = 0;
  int audio_t = 0;
  bool has_audio_state = false;

  int width() const noexcept { return w * model::latent_pixels; }
  int height() const noexcept { return h * model::latent_pixels; }
};

struct Data {
  Info info;
  std::vector<float> video;
  std::vector<float> audio;
  std::vector<float> audio_state;
};

struct SlicePlan {
  Info out;
  int start_t = 0;
  int audio_start = 0;
};

struct StitchResult {
  Data data;
  std::vector<int> overlap_frames;
};

bool is_path(const std::filesystem::path& path);
Info probe(const Safetensors& st, std::string_view tag = "latent");
Info probe(const std::filesystem::path& path, std::string_view tag = "latent");
Data read(const Safetensors& st, std::string_view tag = "latent");
Data read(const std::filesystem::path& path, std::string_view tag = "latent");
void write(const std::filesystem::path& path, const Data& data, std::string_view family = "h3",
           std::string_view metadata_json = {});
SlicePlan plan_slice(const Info& src, int requested_frames, bool from_tail, bool include_audio,
                     std::string_view tag = "latent");
Data slice(const Data& src, int requested_frames, bool from_tail, bool include_audio,
           std::string_view tag = "latent");
void validate_stitch_headers(std::span<const Info> infos, std::span<const int> join_overlaps = {},
                             std::string_view tag = "stitch");
StitchResult stitch(std::span<const Data> segments, std::span<const int> join_overlaps = {});

}
