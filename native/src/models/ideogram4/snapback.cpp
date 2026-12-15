#include "models/ideogram4/snapback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tela::models::ideogram4 {
namespace {

float bicubic_weight(float x) noexcept {
  x = std::fabs(x);
  if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
  if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  return 0.0f;
}

int reflect101(int i, int n) noexcept {
  if (n <= 1) return 0;
  while (i < 0 || i >= n) {
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
  }
  return i;
}

void gaussian_blur_separable(std::vector<float>& img, int width, int height, float sigma) {
  if (!(sigma > 0.0f)) return;
  const int radius = std::max(1, static_cast<int>(std::lround(sigma * 4.0f)));
  std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1));
  double sum = 0.0;
  const double inv_2s2 = 1.0 / (2.0 * double(sigma) * double(sigma));
  for (int k = -radius; k <= radius; ++k) {
    const double v = std::exp(-double(k * k) * inv_2s2);
    kernel[static_cast<std::size_t>(k + radius)] = static_cast<float>(v);
    sum += v;
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (float& w : kernel) w *= inv_sum;

  std::vector<float> tmp(img.size());
  for (int y = 0; y < height; ++y) {
    const float* src = img.data() + std::size_t(y) * width;
    float* dst = tmp.data() + std::size_t(y) * width;
    for (int x = 0; x < width; ++x) {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k) {
        acc += src[reflect101(x + k, width)] * kernel[static_cast<std::size_t>(k + radius)];
      }
      dst[x] = acc;
    }
  }
  for (int y = 0; y < height; ++y) {
    float* dst = img.data() + std::size_t(y) * width;
    for (int x = 0; x < width; ++x) dst[x] = 0.0f;
    for (int k = -radius; k <= radius; ++k) {
      const float w = kernel[static_cast<std::size_t>(k + radius)];
      const float* src = tmp.data() + std::size_t(reflect101(y + k, height)) * width;
      for (int x = 0; x < width; ++x) dst[x] += src[x] * w;
    }
  }
}

constexpr float k_edt_inf = 1e20f;

void edt_1d(const float* f, float* d, int n, int* v, float* z) noexcept {
  int k = 0;
  bool any = false;
  for (int q = 0; q < n; ++q) {
    if (f[q] >= k_edt_inf) continue;
    if (!any) {
      v[0] = q;
      z[0] = -k_edt_inf;
      z[1] = k_edt_inf;
      k = 0;
      any = true;
      continue;
    }
    float s = 0.0f;
    for (;;) {
      const int p = v[k];
      s = ((f[q] + float(q) * float(q)) - (f[p] + float(p) * float(p))) / (2.0f * float(q - p));
      if (s > z[k] || k == 0) break;
      --k;
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = k_edt_inf;
  }
  if (!any) {
    for (int q = 0; q < n; ++q) d[q] = k_edt_inf;
    return;
  }
  int cur = 0;
  for (int q = 0; q < n; ++q) {
    while (z[cur + 1] < float(q)) ++cur;
    const float diff = float(q - v[cur]);
    d[q] = diff * diff + f[v[cur]];
  }
}

std::vector<float> euclidean_distance_transform(const std::vector<std::uint8_t>& core, int width, int height) {
  const std::size_t npix = std::size_t(width) * height;
  std::vector<float> dist(npix);
  const int max_dim = std::max(width, height);
  std::vector<float> f(static_cast<std::size_t>(max_dim));
  std::vector<float> d(static_cast<std::size_t>(max_dim));
  std::vector<int> v(static_cast<std::size_t>(max_dim));
  std::vector<float> z(static_cast<std::size_t>(max_dim + 1));

  for (int x = 0; x < width; ++x) {
    for (int y = 0; y < height; ++y) {
      f[static_cast<std::size_t>(y)] = core[std::size_t(y) * width + x] ? 0.0f : k_edt_inf;
    }
    edt_1d(f.data(), d.data(), height, v.data(), z.data());
    for (int y = 0; y < height; ++y) dist[std::size_t(y) * width + x] = d[static_cast<std::size_t>(y)];
  }
  for (int y = 0; y < height; ++y) {
    const float* row = dist.data() + std::size_t(y) * width;
    edt_1d(row, d.data(), width, v.data(), z.data());
    float* dst = dist.data() + std::size_t(y) * width;
    for (int x = 0; x < width; ++x) dst[x] = std::sqrt(d[static_cast<std::size_t>(x)]);
  }
  return dist;
}

float srgb_to_linear(float u) noexcept {
  return (u <= 0.04045f) ? (u / 12.92f) : std::pow((u + 0.055f) / 1.055f, 2.4f);
}

float linear_to_srgb(float u) noexcept {
  u = std::clamp(u, 0.0f, 1.0f);
  return (u <= 0.0031308f) ? (12.92f * u) : (1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f);
}

float lab_f(float t) noexcept {
  return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f);
}

float lab_finv(float t) noexcept {
  const float t3 = t * t * t;
  return (t3 > 0.008856f) ? t3 : ((t - 16.0f / 116.0f) / 7.787f);
}

std::array<float, 3> rgb_u8_to_lab(std::uint8_t r8, std::uint8_t g8, std::uint8_t b8) noexcept {
  const float r = srgb_to_linear(float(r8) / 255.0f);
  const float g = srgb_to_linear(float(g8) / 255.0f);
  const float b = srgb_to_linear(float(b8) / 255.0f);
  const float x = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f;
  const float y = (0.212671f * r + 0.715160f * g + 0.072169f * b);
  const float z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f;
  const float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
  const float l = (y > 0.008856f) ? (116.0f * fy - 16.0f) : (903.3f * y);
  return {l, 500.0f * (fx - fy), 200.0f * (fy - fz)};
}

std::array<std::uint8_t, 3> lab_to_rgb_u8(float l, float a, float b) noexcept {
  const float fy = (l + 16.0f) / 116.0f;
  const float fx = fy + a / 500.0f;
  const float fz = fy - b / 200.0f;
  const float x = 0.950456f * lab_finv(fx);
  const float y = (l > 8.0f) ? (fy * fy * fy) : (l / 903.3f);
  const float z = 1.088754f * lab_finv(fz);
  const float rl = 3.240479f * x - 1.537150f * y - 0.498535f * z;
  const float gl = -0.969256f * x + 1.875992f * y + 0.041556f * z;
  const float bl = 0.055648f * x - 0.204043f * y + 1.057311f * z;
  auto quant = [](float lin) -> std::uint8_t {
    return static_cast<std::uint8_t>(std::lround(std::clamp(linear_to_srgb(lin), 0.0f, 1.0f) * 255.0f));
  };
  return {quant(rl), quant(gl), quant(bl)};
}

}

std::vector<std::uint8_t> resize_rgb_bicubic(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h) {
  if (!src || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    throw std::invalid_argument("resize_rgb_bicubic: invalid dimensions");
  }
  if (src_w == dst_w && src_h == dst_h) {
    return std::vector<std::uint8_t>(src, src + std::size_t(src_w) * src_h * 3);
  }

  auto build_taps = [](int in_n, int out_n, std::vector<int>& starts, std::vector<int>& counts,
                       std::vector<float>& weights) {
    const float scale = float(in_n) / float(out_n);
    const float filter_scale = std::max(1.0f, scale);
    const float support = 2.0f * filter_scale;
    const int max_taps = static_cast<int>(std::ceil(support)) * 2 + 2;
    starts.resize(static_cast<std::size_t>(out_n));
    counts.resize(static_cast<std::size_t>(out_n));
    weights.assign(static_cast<std::size_t>(out_n) * max_taps, 0.0f);
    for (int i = 0; i < out_n; ++i) {
      const float center = (float(i) + 0.5f) * scale - 0.5f;
      const int left = std::max(0, static_cast<int>(std::floor(center - support)));
      const int right = std::min(in_n - 1, static_cast<int>(std::ceil(center + support)));
      starts[static_cast<std::size_t>(i)] = left;
      const int cnt = right - left + 1;
      counts[static_cast<std::size_t>(i)] = cnt;
      float sum = 0.0f;
      float* wrow = weights.data() + std::size_t(i) * max_taps;
      for (int k = 0; k < cnt; ++k) {
        const float w = bicubic_weight((float(left + k) - center) / filter_scale);
        wrow[k] = w;
        sum += w;
      }
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
      for (int k = 0; k < cnt; ++k) wrow[k] *= inv;
    }
    return max_taps;
  };

  std::vector<int> x_start, x_cnt, y_start, y_cnt;
  std::vector<float> x_w, y_w;
  const int x_stride = build_taps(src_w, dst_w, x_start, x_cnt, x_w);
  const int y_stride = build_taps(src_h, dst_h, y_start, y_cnt, y_w);

  std::vector<float> mid(std::size_t(src_h) * dst_w * 3);
  for (int y = 0; y < src_h; ++y) {
    const std::uint8_t* srow = src + std::size_t(y) * src_w * 3;
    float* mrow = mid.data() + std::size_t(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      const int st = x_start[static_cast<std::size_t>(x)];
      const int cnt = x_cnt[static_cast<std::size_t>(x)];
      const float* w = x_w.data() + std::size_t(x) * x_stride;
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < cnt; ++k) {
        const std::uint8_t* px = srow + std::size_t(st + k) * 3;
        const float wk = w[k];
        r += float(px[0]) * wk;
        g += float(px[1]) * wk;
        b += float(px[2]) * wk;
      }
      mrow[std::size_t(x) * 3 + 0] = r;
      mrow[std::size_t(x) * 3 + 1] = g;
      mrow[std::size_t(x) * 3 + 2] = b;
    }
  }

  std::vector<std::uint8_t> dst(std::size_t(dst_h) * dst_w * 3);
  for (int y = 0; y < dst_h; ++y) {
    const int st = y_start[static_cast<std::size_t>(y)];
    const int cnt = y_cnt[static_cast<std::size_t>(y)];
    const float* w = y_w.data() + std::size_t(y) * y_stride;
    std::uint8_t* drow = dst.data() + std::size_t(y) * dst_w * 3;
    for (int x = 0; x < dst_w; ++x) {
      float r = 0.0f, g = 0.0f, b = 0.0f;
      for (int k = 0; k < cnt; ++k) {
        const float* mp = mid.data() + (std::size_t(st + k) * dst_w + x) * 3;
        const float wk = w[k];
        r += mp[0] * wk;
        g += mp[1] * wk;
        b += mp[2] * wk;
      }
      drow[std::size_t(x) * 3 + 0] = static_cast<std::uint8_t>(std::lround(std::clamp(r, 0.0f, 255.0f)));
      drow[std::size_t(x) * 3 + 1] = static_cast<std::uint8_t>(std::lround(std::clamp(g, 0.0f, 255.0f)));
      drow[std::size_t(x) * 3 + 2] = static_cast<std::uint8_t>(std::lround(std::clamp(b, 0.0f, 255.0f)));
    }
  }
  return dst;
}

std::vector<std::uint8_t> apply_snapback(const std::uint8_t* out_rgb, const std::uint8_t* ref_rgb, int width,
                                         int height, const SnapbackParams& params) {
  if (!out_rgb || !ref_rgb || width <= 0 || height <= 0) {
    throw std::invalid_argument("apply_snapback: invalid arguments");
  }
  const std::size_t npix = std::size_t(width) * height;
  std::vector<float> diff(npix);
  for (std::size_t i = 0; i < npix; ++i) {
    const float dr = std::fabs(float(out_rgb[i * 3 + 0]) - float(ref_rgb[i * 3 + 0]));
    const float dg = std::fabs(float(out_rgb[i * 3 + 1]) - float(ref_rgb[i * 3 + 1]));
    const float db = std::fabs(float(out_rgb[i * 3 + 2]) - float(ref_rgb[i * 3 + 2]));
    diff[i] = (dr + dg + db) * (1.0f / 3.0f);
  }
  if (params.blur_sigma > 0.0f) gaussian_blur_separable(diff, width, height, params.blur_sigma);

  std::vector<std::uint8_t> core(npix, 0);
  bool any_core = false;
  for (std::size_t i = 0; i < npix; ++i) {
    if (diff[i] >= params.change_thr) {
      core[i] = 1;
      any_core = true;
    }
  }
  if (!any_core) {
    return std::vector<std::uint8_t>(ref_rgb, ref_rgb + npix * 3);
  }

  std::vector<float> dist;
  if (params.feather > 0.0f || params.shade_match) dist = euclidean_distance_transform(core, width, height);
  std::vector<float> alpha(npix);
  if (params.feather > 0.0f) {
    const float inv_f = 1.0f / params.feather;
    for (std::size_t i = 0; i < npix; ++i) {
      const float u = std::clamp(1.0f - dist[i] * inv_f, 0.0f, 1.0f);
      alpha[i] = u * u * (3.0f - 2.0f * u);
    }
  } else {
    for (std::size_t i = 0; i < npix; ++i) alpha[i] = core[i] ? 1.0f : 0.0f;
  }

  std::vector<std::uint8_t> out_adj(out_rgb, out_rgb + npix * 3);
  if (params.shade_match) {
    const float ring_rad = static_cast<float>(std::max(static_cast<int>(std::lround(params.feather)), 1));
    std::size_t ring_count = 0;
    double sum_dl = 0.0, sum_da = 0.0, sum_db = 0.0;
    for (std::size_t i = 0; i < npix; ++i) {
      if (core[i] || dist[i] > ring_rad) continue;
      const auto lo = rgb_u8_to_lab(out_rgb[i * 3 + 0], out_rgb[i * 3 + 1], out_rgb[i * 3 + 2]);
      const auto lr = rgb_u8_to_lab(ref_rgb[i * 3 + 0], ref_rgb[i * 3 + 1], ref_rgb[i * 3 + 2]);
      sum_dl += double(lr[0] - lo[0]);
      sum_da += double(lr[1] - lo[1]);
      sum_db += double(lr[2] - lo[2]);
      ++ring_count;
    }
    if (ring_count > 50) {
      const float dl = static_cast<float>(sum_dl / double(ring_count));
      const float da = static_cast<float>(sum_da / double(ring_count));
      const float db = static_cast<float>(sum_db / double(ring_count));
      for (std::size_t i = 0; i < npix; ++i) {
        const auto lo = rgb_u8_to_lab(out_rgb[i * 3 + 0], out_rgb[i * 3 + 1], out_rgb[i * 3 + 2]);
        const auto rgb = lab_to_rgb_u8(lo[0] + dl, lo[1] + da, lo[2] + db);
        out_adj[i * 3 + 0] = rgb[0];
        out_adj[i * 3 + 1] = rgb[1];
        out_adj[i * 3 + 2] = rgb[2];
      }
    }
  }

  std::vector<std::uint8_t> res(npix * 3);
  for (std::size_t i = 0; i < npix; ++i) {
    const float a = alpha[i];
    const float inv_a = 1.0f - a;
    for (int c = 0; c < 3; ++c) {
      const float v = float(ref_rgb[i * 3 + c]) * inv_a + float(out_adj[i * 3 + c]) * a;
      res[i * 3 + c] = static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f));
    }
  }
  return res;
}

}
