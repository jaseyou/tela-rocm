#pragma once

#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

namespace palette {
inline constexpr std::string_view smoke700 = "\x1b[38;2;57;52;49m";
inline constexpr std::string_view smoke600 = "\x1b[38;2;89;84;80m";
inline constexpr std::string_view smoke500 = "\x1b[38;2;132;127;122m";
inline constexpr std::string_view smoke400 = "\x1b[38;2;163;157;152m";
inline constexpr std::string_view smoke300 = "\x1b[38;2;200;195;189m";
inline constexpr std::string_view bone100 = "\x1b[38;2;244;239;231m";
inline constexpr std::string_view bone_bold = "\x1b[1;38;2;244;239;231m";
inline constexpr std::string_view reset = "\x1b[0m";
inline constexpr std::string_view sfumato_mark =
    "\x1b[38;2;132;127;122m\xe2\x96\x91"
    "\x1b[38;2;163;157;152m\xe2\x96\x92"
    "\x1b[38;2;200;195;189m\xe2\x96\x93"
    "\x1b[38;2;244;239;231m\xe2\x96\x88\x1b[0m";
}

struct Banner {
  std::string model;
  std::string preset;
  double ready_s = 0;
  std::string gpu;
  gpu::Profile profile;
  std::optional<int> power_limit_w;
  std::vector<lora::File> loras;
  plan::Settings attention;
  int dense_steps = 0;
  std::size_t weights_bytes = 0, arena_bytes = 0, peak_bytes = 0, vram_bytes = 0;
  bool is_colour = false;
  bool kernel_image_ok = true;
  int resident_blocks = 0, total_blocks = 0;
};

struct RenderLine {
  std::string name;
  double output_s = 0;
  double megapixels = 0;
  double total_s = 0;
  double dit_s = 0;
  std::optional<double> encode_s, decode_s;
  std::optional<double> joules;
  int frames = 0;
  std::string vae;
};

bool has_colour(int fd);

std::string banner(const Banner& banner);
std::string render_line(const RenderLine& line);

}
