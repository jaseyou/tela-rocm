#pragma once

#include <cstdint>
#include <vector>

namespace tela::models::ideogram4 {

struct SnapbackParams {
  float change_thr = 15.0f;
  float blur_sigma = 8.0f;
  float feather = 60.0f;
  bool shade_match = true;
};

std::vector<std::uint8_t> resize_rgb_bicubic(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h);

std::vector<std::uint8_t> apply_snapback(const std::uint8_t* out_rgb, const std::uint8_t* ref_rgb, int width,
                                         int height, const SnapbackParams& params = {});

}
