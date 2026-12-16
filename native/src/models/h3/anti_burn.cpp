#include "models/h3/anti_burn.h"

#include "models/h3/config.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace tela::model {
namespace {

// 对应 H3 24 通道潜空间中对 16x16 块内 2~8px 过锐烧糊敏感的 17 个细纹通道
constexpr std::array<float, 24> k_detail_channel_mask = {
    1.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f,
    1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
    1.f, 1.f, 1.f, 0.f, 1.f, 1.f, 1.f, 1.f,
};

constexpr int k_pcm_hop_32k = 800;  // 32000 Hz / 40 Hz

void box_blur_3x3_plane(const float* src, float* dst, int h, int w) {
  for (int y = 0; y < h; ++y) {
    const int y0 = std::max(0, y - 1);
    const int y2 = std::min(h - 1, y + 1);
    const float* r0 = src + std::size_t(y0) * w;
    const float* r1 = src + std::size_t(y) * w;
    const float* r2 = src + std::size_t(y2) * w;
    float* out = dst + std::size_t(y) * w;
    for (int x = 0; x < w; ++x) {
      const int x0 = std::max(0, x - 1);
      const int x2 = std::min(w - 1, x + 1);
      const float sum = r0[x0] + r0[x] + r0[x2] +
                        r1[x0] + r1[x] + r1[x2] +
                        r2[x0] + r2[x] + r2[x2];
      out[x] = sum * (1.f / 9.f);
    }
  }
}

void split_smooth_fine_and_flat_mask(std::span<const float> x, int c_dim, int t_dim, int h, int w,
                                     std::vector<float>& smooth, std::vector<float>& fine,
                                     std::vector<float>& flat_mask) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c_dim) * t_dim * hw;
  smooth.resize(total);
  fine.resize(total);
  for (int c = 0; c < c_dim; ++c) {
    for (int ti = 0; ti < t_dim; ++ti) {
      const std::size_t off = (std::size_t(c) * t_dim + ti) * hw;
      box_blur_3x3_plane(x.data() + off, smooth.data() + off, h, w);
      for (std::size_t p = 0; p < hw; ++p) fine[off + p] = x[off + p] - smooth[off + p];
    }
  }

  flat_mask.resize(std::size_t(t_dim) * hw);
  std::vector<float> grad(hw);
  std::vector<float> tmp(hw);
  const float inv_c = 1.f / float(c_dim);
  for (int ti = 0; ti < t_dim; ++ti) {
    std::fill(grad.begin(), grad.end(), 0.f);
    for (int c = 0; c < c_dim; ++c) {
      const float* sm = smooth.data() + (std::size_t(c) * t_dim + ti) * hw;
      for (int y = 0; y < h; ++y) {
        const float* row = sm + std::size_t(y) * w;
        const float* row_dn = (y + 1 < h) ? (sm + std::size_t(y + 1) * w) : nullptr;
        float* g_row = grad.data() + std::size_t(y) * w;
        for (int x = 0; x < w; ++x) {
          const float gx = (x + 1 < w) ? (row[x + 1] - row[x]) : 0.f;
          const float gy = row_dn ? (row_dn[x] - row[x]) : 0.f;
          g_row[x] += gx * gx + gy * gy;
        }
      }
    }
    for (std::size_t p = 0; p < hw; ++p) {
      grad[p] = std::sqrt(grad[p] * inv_c + 1e-8f);
      tmp[p] = grad[p];
    }
    // 使用下中位数（与 PyTorch median 一致），防强结构边缘拉偏平坦区判据
    const std::size_t mid = (hw > 0) ? ((hw - 1) / 2) : 0;
    std::nth_element(tmp.begin(), tmp.begin() + std::ptrdiff_t(mid), tmp.end());
    const float g_med = std::max(tmp[mid], 1e-4f);
    float* fm = flat_mask.data() + std::size_t(ti) * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      fm[p] = 0.25f + 0.75f * std::exp(-0.7f * (grad[p] / g_med));
    }
  }
}

void split_smooth_fine_only(std::span<const float> x, int c_dim, int t_dim, int h, int w,
                            std::vector<float>& smooth, std::vector<float>& fine) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c_dim) * t_dim * hw;
  smooth.resize(total);
  fine.resize(total);
  for (int c = 0; c < c_dim; ++c) {
    for (int ti = 0; ti < t_dim; ++ti) {
      const std::size_t off = (std::size_t(c) * t_dim + ti) * hw;
      box_blur_3x3_plane(x.data() + off, smooth.data() + off, h, w);
      for (std::size_t p = 0; p < hw; ++p) fine[off + p] = x[off + p] - smooth[off + p];
    }
  }
}

std::vector<float> slice_video_time(std::span<const float> video, int t_total, int h, int w, int t_begin, int t_len) {
  const std::size_t hw = std::size_t(h) * w;
  std::vector<float> out(std::size_t(latent_channels) * t_len * hw);
  for (int c = 0; c < latent_channels; ++c) {
    const float* src = video.data() + (std::size_t(c) * t_total + t_begin) * hw;
    float* dst = out.data() + std::size_t(c) * t_len * hw;
    std::copy_n(src, std::size_t(t_len) * hw, dst);
  }
  return out;
}

void write_video_time(std::span<float> video, int t_total, int h, int w, int t_begin, int t_len,
                      std::span<const float> src_slice) {
  const std::size_t hw = std::size_t(h) * w;
  for (int c = 0; c < latent_channels; ++c) {
    const float* src = src_slice.data() + std::size_t(c) * t_len * hw;
    float* dst = video.data() + (std::size_t(c) * t_total + t_begin) * hw;
    std::copy_n(src, std::size_t(t_len) * hw, dst);
  }
}

bool all_finite(std::span<const float> s) noexcept {
  return std::all_of(s.begin(), s.end(), [](float v) { return std::isfinite(v); });
}

}  // namespace

int audio_ticks_for_frames(int frames) {
  if (frames < 0) throw std::invalid_argument("audio_ticks_for_frames: frames must be non-negative");
  return (5 * frames + 1) / 3;
}

PrefixSpan compute_prefix_span(int history_frames, int frames, int overlap_frames) {
  for (const int f : {history_frames, frames, overlap_frames}) {
    if (f < 5 || f > 2878 || (f % 17) != 5)
      throw std::invalid_argument("prefix_span: history/frames/overlap must be 17n+5 in [5, 2878]");
  }
  if (overlap_frames >= std::min(history_frames, frames) || history_frames + frames - overlap_frames > 2878)
    throw std::invalid_argument("prefix_span: overlap must be smaller than both history and frames, and total <= 2878");
  const int v = 5 * (overlap_frames / 17) + 2;
  const int a = audio_ticks_for_frames(history_frames) + audio_ticks_for_frames(frames) -
                audio_ticks_for_frames(history_frames + frames - overlap_frames);
  return {v, a};
}

SpectralBaseline extract_spectral_baseline(std::span<const float> video, int t, int h, int w, int source_start_step) {
  SpectralBaseline base{};
  if (t < 1 || h < 1 || w < 1) return base;
  const std::size_t hw = std::size_t(h) * w;
  if (video.size() != std::size_t(latent_channels) * t * hw) return base;

  std::vector<float> smooth, fine, flat_mask;
  split_smooth_fine_and_flat_mask(video, latent_channels, t, h, w, smooth, fine, flat_mask);

  std::vector<int> p0_idx, p14_idx;
  p0_idx.reserve(std::size_t(t));
  p14_idx.reserve(std::size_t(t));
  for (int ti = 0; ti < t; ++ti) {
    const int ph = ((source_start_step + ti) % 5 + 5) % 5;
    if (ph == 0) p0_idx.push_back(ti);
    else p14_idx.push_back(ti);
  }
  auto compute_group = [&](const std::vector<int>& raw_indices, std::array<float, 24>& out_hf,
                           std::array<float, 24>& out_std) {
    std::vector<int> fallback;
    const std::vector<int>& idxs = raw_indices.empty() ? fallback : raw_indices;
    if (raw_indices.empty()) {
      fallback.resize(std::size_t(t));
      for (int i = 0; i < t; ++i) fallback[std::size_t(i)] = i;
    }
    double w_sum = 0.0;
    for (int ti : idxs) {
      const float* fm = flat_mask.data() + std::size_t(ti) * hw;
      for (std::size_t p = 0; p < hw; ++p) w_sum += double(std::max(fm[p], 1e-6f));
    }
    w_sum = std::max(w_sum, 1e-6);
    const double n_elems = double(idxs.size()) * double(hw);
    for (int c = 0; c < latent_channels; ++c) {
      double hf_num = 0.0;
      double sum = 0.0;
      double sq = 0.0;
      for (int ti : idxs) {
        const std::size_t off = (std::size_t(c) * t + ti) * hw;
        const float* x_ptr = video.data() + off;
        const float* f_ptr = fine.data() + off;
        const float* fm = flat_mask.data() + std::size_t(ti) * hw;
        for (std::size_t p = 0; p < hw; ++p) {
          const double fv = double(f_ptr[p]);
          const double mw = double(std::max(fm[p], 1e-6f));
          hf_num += fv * fv * mw;
          const double xv = double(x_ptr[p]);
          sum += xv;
          sq += xv * xv;
        }
      }
      out_hf[std::size_t(c)] = std::max(float(std::sqrt(hf_num / w_sum)), 1e-5f);
      const double mean = sum / std::max(n_elems, 1.0);
      const double var = std::max(sq / std::max(n_elems, 1.0) - mean * mean, 0.0);
      out_std[std::size_t(c)] = std::max(float(std::sqrt(var)), 1e-5f);
    }
  };

  compute_group(p0_idx, base.hf_rms_p0, base.ch_std_p0);
  compute_group(p14_idx, base.hf_rms_p14, base.ch_std_p14);
  base.valid = true;
  return base;
}

float spectral_step_window_weight(float sigma, int step, int total_steps, float sigma_next, float min_sigma,
                                  float max_sigma) noexcept {
  if (sigma < min_sigma || sigma > max_sigma) return 0.f;
  if (total_steps > 0 && (step >= total_steps - 1 || sigma_next <= 1e-4f)) return 0.f;
  const float u = (sigma - min_sigma) / std::max(1e-5f, max_sigma - min_sigma);
  return 0.5f * (1.f - std::cos(2.f * std::numbers::pi_v<float> * u));
}

void clamp_x0_spectral_envelope(std::span<float> denoised_x0, int t, int h, int w, int prefix_t,
                                const SpectralBaseline& base, float sigma, int step, int total_steps,
                                float sigma_next, float strength, float overshoot_ratio, float detail_std_strength,
                                int phase_offset) {
  const int eff_prefix = std::max(0, prefix_t);
  if (!base.valid || t <= eff_prefix || h < 1 || w < 1 || sigma <= 1e-4f || strength <= 0.f) return;
  const std::size_t hw = std::size_t(h) * w;
  if (denoised_x0.size() < std::size_t(latent_channels) * t * hw) return;

  const float win_w = spectral_step_window_weight(sigma, step, total_steps, sigma_next);
  if (win_w <= 1e-4f) return;

  const float clamp_str = std::clamp(strength, 0.f, 1.f);
  const float eff_strength = clamp_str * win_w;
  const float eff_std_strength = detail_std_strength * clamp_str * win_w;
  const int t_gen = t - eff_prefix;
  const int p_off = (phase_offset < 0) ? eff_prefix : phase_offset;

  std::vector<float> x0 = slice_video_time(denoised_x0, t, h, w, eff_prefix, t_gen);
  std::vector<float> smooth, fine, flat_mask;
  split_smooth_fine_and_flat_mask(x0, latent_channels, t_gen, h, w, smooth, fine, flat_mask);

  std::vector<float> ramp(std::size_t(t_gen), 1.f);
  if (eff_prefix > 0) {
    if (t_gen >= 1) ramp[0] = 0.50f;
    if (t_gen >= 2) ramp[1] = 0.85f;
  }

  std::vector<int> p0_idx, p14_idx;
  for (int i = 0; i < t_gen; ++i) {
    const int ph = ((p_off + i) % 5 + 5) % 5;
    if (ph == 0) p0_idx.push_back(i);
    else p14_idx.push_back(i);
  }

  auto clamp_hf_group = [&](const std::vector<int>& idxs, const std::array<float, 24>& base_hf) {
    if (idxs.empty()) return;
    double w_den = 0.0;
    for (int ti : idxs) {
      const float* fm = flat_mask.data() + std::size_t(ti) * hw;
      for (std::size_t p = 0; p < hw; ++p) w_den += double(fm[p]);
    }
    w_den = std::max(w_den, 1e-6);
    for (int c = 0; c < latent_channels; ++c) {
      double hf_num = 0.0;
      for (int ti : idxs) {
        const float* f_ptr = fine.data() + (std::size_t(c) * t_gen + ti) * hw;
        const float* fm = flat_mask.data() + std::size_t(ti) * hw;
        for (std::size_t p = 0; p < hw; ++p) hf_num += double(f_ptr[p]) * double(f_ptr[p]) * double(fm[p]);
      }
      const float curr_rms = std::max(float(std::sqrt(hf_num / w_den)), 1e-5f);
      const float cap = std::max(base_hf[std::size_t(c)] * overshoot_ratio, 1e-5f);
      const float excess = std::max(curr_rms - cap, 0.f);
      if (excess <= 0.f) continue;
      const float compressed = excess / (1.f + 2.5f * eff_strength * (excess / cap));
      const float target_rms = cap + compressed;
      const float raw_scale = std::clamp(target_rms / curr_rms, 0.75f, 1.f);
      const float one_minus = 1.f - raw_scale;
      for (int ti : idxs) {
        float* f_ptr = fine.data() + (std::size_t(c) * t_gen + ti) * hw;
        const float* fm = flat_mask.data() + std::size_t(ti) * hw;
        const float r = ramp[std::size_t(ti)];
        for (std::size_t p = 0; p < hw; ++p) {
          const float spatial_scale = 1.f - one_minus * fm[p] * r;
          f_ptr[p] *= spatial_scale;
        }
      }
    }
  };

  clamp_hf_group(p0_idx, base.hf_rms_p0);
  clamp_hf_group(p14_idx, base.hf_rms_p14);

  for (std::size_t i = 0; i < x0.size(); ++i) x0[i] = smooth[i] + fine[i];

  // 对 17 个块内细纹敏感通道施加单侧软拐点标准差压顶（抑制 2~8px 颗粒烧糊）
  if (eff_std_strength > 1e-4f) {
    auto clamp_std_group = [&](const std::vector<int>& idxs, const std::array<float, 24>& base_std) {
      if (idxs.empty()) return;
      const double n_elems = double(idxs.size()) * double(hw);
      for (int c = 0; c < latent_channels; ++c) {
        const float ch_m = k_detail_channel_mask[std::size_t(c)];
        if (ch_m <= 0.f) continue;
        double sum = 0.0, sq = 0.0;
        for (int ti : idxs) {
          const float* xp = x0.data() + (std::size_t(c) * t_gen + ti) * hw;
          for (std::size_t p = 0; p < hw; ++p) {
            const double v = double(xp[p]);
            sum += v;
            sq += v * v;
          }
        }
        const float mu = float(sum / std::max(n_elems, 1.0));
        const double var = std::max(sq / std::max(n_elems, 1.0) - double(mu) * double(mu), 0.0);
        const float curr_std = std::max(float(std::sqrt(var)), 1e-5f);
        const float cap_std = std::max(base_std[std::size_t(c)] * (overshoot_ratio + 0.03f), 1e-5f);
        const float ex = std::max(curr_std - cap_std, 0.f);
        if (ex <= 0.f) continue;
        const float tgt_std = cap_std + ex / (1.f + 2.5f * eff_std_strength * (ex / cap_std));
        const float s_std = 1.f - (1.f - std::clamp(tgt_std / curr_std, 0.85f, 1.f)) * ch_m;
        const float one_minus = 1.f - s_std;
        for (int ti : idxs) {
          float* xp = x0.data() + (std::size_t(c) * t_gen + ti) * hw;
          const float* fm = flat_mask.data() + std::size_t(ti) * hw;
          const float r = ramp[std::size_t(ti)];
          for (std::size_t p = 0; p < hw; ++p) {
            const float sub_scale = 1.f - one_minus * fm[p] * r;
            xp[p] = mu + (xp[p] - mu) * sub_scale;
          }
        }
      }
    };
    clamp_std_group(p0_idx, base.ch_std_p0);
    clamp_std_group(p14_idx, base.ch_std_p14);
  }

  write_video_time(denoised_x0, t, h, w, eff_prefix, t_gen, x0);
}

void join_match_video_latent(std::span<float> video, int t, int h, int w, std::span<const float> parent_tail5,
                             int prefix_t, float detail_strength, float stat_strength, float max_scale) {
  if (prefix_t <= 0 || t < prefix_t + 5 || h < 1 || w < 1) return;
  const std::size_t hw = std::size_t(h) * w;
  if (video.size() != std::size_t(latent_channels) * t * hw ||
      parent_tail5.size() != std::size_t(latent_channels) * 5 * hw)
    return;
  if (detail_strength <= 0.f && stat_strength <= 0.f) return;

  const int t_new = t - prefix_t;
  const bool has_next = t_new >= 10;
  const float lo_s = 1.f / std::max(max_scale, 1.001f);
  const float hi_s = std::max(max_scale, 1.001f);

  std::vector<float> new_tail = slice_video_time(video, t, h, w, prefix_t, t_new);

  // 1. 3x3 细节高频能量接缝对齐（带自然段内变化死区 norm_d，不抹平正常运动变化）
  if (detail_strength > 0.f) {
    std::vector<float> sm_prev, fn_prev;
    split_smooth_fine_only(parent_tail5, latent_channels, 5, h, w, sm_prev, fn_prev);
    std::vector<float> sm_all, fn_all;
    split_smooth_fine_only(new_tail, latent_channels, t_new, h, w, sm_all, fn_all);

    const double n5 = 5.0 * double(hw);
    for (int c = 0; c < latent_channels; ++c) {
      double prev_sq = 0.0, curr_sq = 0.0, next_sq = 0.0;
      const float* fp = fn_prev.data() + std::size_t(c) * 5 * hw;
      for (std::size_t i = 0; i < 5 * hw; ++i) prev_sq += double(fp[i]) * double(fp[i]);
      const float* fc = fn_all.data() + std::size_t(c) * t_new * hw;
      for (std::size_t i = 0; i < 5 * hw; ++i) curr_sq += double(fc[i]) * double(fc[i]);
      const float d_prev = std::max(float(std::sqrt(prev_sq / n5)), 1e-5f);
      const float d_curr = std::max(float(std::sqrt(curr_sq / n5)), 1e-5f);
      float norm_d = 1e-4f;
      if (has_next) {
        const float* fn = fn_all.data() + (std::size_t(c) * t_new + 5) * hw;
        for (std::size_t i = 0; i < 5 * hw; ++i) next_sq += double(fn[i]) * double(fn[i]);
        const float d_next = std::max(float(std::sqrt(next_sq / n5)), 1e-5f);
        norm_d = std::max(std::abs(d_next - d_curr), 1e-4f);
      }
      const float jump = d_curr - d_prev;
      const float excess = std::max(std::abs(jump) - norm_d, 0.f);
      if (excess <= 0.f) continue;
      const float sign = (jump >= 0.f) ? 1.f : -1.f;
      const float target_d = d_curr - detail_strength * sign * excess;
      const float d_scale = std::clamp(target_d / d_curr, lo_s, hi_s);
      float* dst = new_tail.data() + std::size_t(c) * t_new * hw;
      const float* sm_c = sm_all.data() + std::size_t(c) * t_new * hw;
      const float* fn_c = fn_all.data() + std::size_t(c) * t_new * hw;
      for (std::size_t i = 0; i < std::size_t(t_new) * hw; ++i) dst[i] = sm_c[i] + fn_c[i] * d_scale;
    }
  }

  // 2. 每通道空间均值与对比度离散度接缝对齐
  if (stat_strength > 0.f) {
    const double n5 = 5.0 * double(hw);
    for (int c = 0; c < latent_channels; ++c) {
      auto stats5 = [&](const float* ptr) -> std::pair<float, float> {
        double sum = 0.0, sq = 0.0;
        for (std::size_t i = 0; i < 5 * hw; ++i) {
          const double v = double(ptr[i]);
          sum += v;
          sq += v * v;
        }
        const double mu = sum / n5;
        const double sd = std::sqrt(std::max(sq / n5 - mu * mu, 0.0));
        return {float(mu), std::max(float(sd), 1e-5f)};
      };
      const auto [mu_prev, sd_prev] = stats5(parent_tail5.data() + std::size_t(c) * 5 * hw);
      float* dst = new_tail.data() + std::size_t(c) * t_new * hw;
      const auto [mu_curr, sd_curr] = stats5(dst);

      float norm_mu = 1e-4f, norm_sd = 1e-4f;
      if (has_next) {
        const auto [mu_next, sd_next] = stats5(dst + 5 * hw);
        norm_mu = std::max(std::abs(mu_next - mu_curr), 1e-4f);
        norm_sd = std::max(std::abs(sd_next - sd_curr), 1e-4f);
      }

      const float jump_mu = mu_curr - mu_prev;
      const float ex_mu = std::max(std::abs(jump_mu) - norm_mu, 0.f);
      const float delta_mu = -stat_strength * ((jump_mu >= 0.f) ? 1.f : -1.f) * ex_mu;

      const float jump_sd = sd_curr - sd_prev;
      const float ex_sd = std::max(std::abs(jump_sd) - norm_sd, 0.f);
      const float target_sd = sd_curr - stat_strength * ((jump_sd >= 0.f) ? 1.f : -1.f) * ex_sd;
      const float sd_scale = std::clamp(target_sd / sd_curr, lo_s, hi_s);

      if (std::abs(delta_mu) > 1e-6f || std::abs(sd_scale - 1.f) > 1e-6f) {
        for (std::size_t i = 0; i < std::size_t(t_new) * hw; ++i) {
          dst[i] = (dst[i] - mu_curr) * sd_scale + (mu_curr + delta_mu);
        }
      }
    }
  }

  write_video_time(video, t, h, w, prefix_t, t_new, new_tail);
}

void pin_latent_prefix(Request& r, PrefixSpan span, std::span<const float> video_tail,
                       std::span<const float> audio_tail_unscaled) {
  if (!r.mask_video.empty())
    throw std::runtime_error("prefix-latent: cannot be combined with --canvas/--mask/--extend");
  const std::size_t hw = std::size_t(r.video_h) * r.video_w;
  if (span.video_t <= 0 || span.video_t >= r.video_t)
    throw std::runtime_error("prefix-latent: video prefix span out of bounds");
  const std::size_t need_v = std::size_t(latent_channels) * std::size_t(span.video_t) * hw;
  if (video_tail.size() != need_v || !all_finite(video_tail))
    throw std::runtime_error("prefix-latent: video tail shape mismatch or non-finite values");
  const std::size_t total_v = std::size_t(latent_channels) * std::size_t(r.video_t) * hw;
  if (r.clean_video.size() != total_v || r.noise_video.size() != total_v || r.sigmas.empty())
    throw std::runtime_error("prefix-latent: target request buffers not initialized");

  r.mask_video.assign(total_v, 1.f);
  for (int c = 0; c < latent_channels; ++c) {
    const std::size_t src_off = std::size_t(c) * std::size_t(span.video_t) * hw;
    const std::size_t dst_off = std::size_t(c) * std::size_t(r.video_t) * hw;
    std::copy_n(video_tail.data() + src_off, std::size_t(span.video_t) * hw, r.clean_video.data() + dst_off);
    std::fill_n(r.mask_video.data() + dst_off, std::size_t(span.video_t) * hw, 0.f);
  }
  const float s0 = r.sigmas.front();
  const float one_minus_s0 = 1.f - s0;
  r.video.resize(total_v);
  for (std::size_t i = 0; i < total_v; ++i) r.video[i] = s0 * r.noise_video[i] + one_minus_s0 * r.clean_video[i];

  if (span.audio_t > 0 && r.audio_t > 0 && !audio_tail_unscaled.empty()) {
    if (span.audio_t >= r.audio_t)
      throw std::runtime_error("prefix-latent: audio prefix span exceeds target audio_t");
    const std::size_t lanes = std::size_t(audio_in) * audio_streams;
    const std::size_t need_a = lanes * std::size_t(span.audio_t);
    const std::size_t total_a = lanes * std::size_t(r.audio_t);
    if (audio_tail_unscaled.size() != need_a || !all_finite(audio_tail_unscaled))
      throw std::runtime_error("prefix-latent: audio tail shape mismatch or non-finite values");
    if (r.clean_audio.size() != total_a || r.noise_audio.size() != total_a)
      throw std::runtime_error("prefix-latent: target audio buffers not initialized");
    if (r.mask_audio.empty()) r.mask_audio.assign(total_a, 1.f);
    for (std::size_t l = 0; l < lanes; ++l) {
      const float* src = audio_tail_unscaled.data() + l * std::size_t(span.audio_t);
      float* dst = r.clean_audio.data() + l * std::size_t(r.audio_t);
      float* msk = r.mask_audio.data() + l * std::size_t(r.audio_t);
      for (int k = 0; k < span.audio_t; ++k) {
        dst[k] = src[k] * r.audio_scale;
        msk[k] = 0.f;
      }
    }
    r.audio.resize(total_a);
    for (std::size_t i = 0; i < total_a; ++i) r.audio[i] = s0 * r.noise_audio[i] + one_minus_s0 * r.clean_audio[i];
  }
}

void verify_exact_prefix(std::span<const float> video, int t, int h, int w, std::span<const float> expected_video_tail,
                         int prefix_v, std::span<const float> audio_unscaled, int audio_t,
                         std::span<const float> expected_audio_tail_unscaled, int prefix_a, float tol) {
  const std::size_t hw = std::size_t(h) * w;
  if (prefix_v > 0) {
    if (t < prefix_v || video.size() != std::size_t(latent_channels) * t * hw ||
        expected_video_tail.size() != std::size_t(latent_channels) * prefix_v * hw)
      throw std::runtime_error("verify_exact_prefix: invalid video prefix geometry");
    float max_err = 0.f;
    for (int c = 0; c < latent_channels; ++c) {
      const float* act = video.data() + std::size_t(c) * t * hw;
      const float* exp = expected_video_tail.data() + std::size_t(c) * prefix_v * hw;
      for (std::size_t i = 0; i < std::size_t(prefix_v) * hw; ++i)
        max_err = std::max(max_err, std::abs(act[i] - exp[i]));
    }
    if (max_err > tol)
      throw std::runtime_error("verify_exact_prefix: video prefix drift exceeded tolerance (" +
                               std::to_string(max_err) + ")");
  }
  if (prefix_a > 0 && !audio_unscaled.empty() && !expected_audio_tail_unscaled.empty()) {
    const std::size_t lanes = std::size_t(audio_in) * audio_streams;
    if (audio_t < prefix_a || audio_unscaled.size() != lanes * audio_t ||
        expected_audio_tail_unscaled.size() != lanes * prefix_a)
      throw std::runtime_error("verify_exact_prefix: invalid audio prefix geometry");
    float max_err = 0.f;
    for (std::size_t l = 0; l < lanes; ++l) {
      const float* act = audio_unscaled.data() + l * audio_t;
      const float* exp = expected_audio_tail_unscaled.data() + l * prefix_a;
      for (int k = 0; k < prefix_a; ++k) max_err = std::max(max_err, std::abs(act[k] - exp[k]));
    }
    if (max_err > tol)
      throw std::runtime_error("verify_exact_prefix: audio prefix drift exceeded tolerance (" +
                               std::to_string(max_err) + ")");
  }
}

void append_pcm_crossfade(std::vector<float>& out_stereo, std::span<const float> seg_stereo, int seg_ticks,
                          int overlap_ticks) {
  if (seg_ticks <= 0 || overlap_ticks < 0 || overlap_ticks >= seg_ticks)
    throw std::invalid_argument("append_pcm_crossfade: invalid tick counts");
  const std::size_t expected_floats = std::size_t(seg_ticks) * k_pcm_hop_32k * 2;
  if (seg_stereo.size() != expected_floats)
    throw std::invalid_argument("append_pcm_crossfade: PCM length does not match native 40 Hz grid (ticks * 800 * 2)");

  const std::size_t start_frames = std::size_t(overlap_ticks) * k_pcm_hop_32k;
  if (!out_stereo.empty()) {
    const std::size_t two_hops = std::size_t(2) * k_pcm_hop_32k;
    if (start_frames < two_hops || out_stereo.size() < two_hops * 2)
      throw std::invalid_argument("append_pcm_crossfade: overlap requires at least 2 audio ticks (50 ms)");
    const std::size_t prev_base = out_stereo.size() - two_hops * 2;
    const std::size_t seg_tail_base = (start_frames - two_hops) * 2;
    // 前 1 个 hop (25 ms) 在共享重叠区内做线性交叉淡化
    const float inv = (k_pcm_hop_32k > 1) ? (1.f / float(k_pcm_hop_32k - 1)) : 1.f;
    for (int f = 0; f < k_pcm_hop_32k; ++f) {
      const float alpha = float(f) * inv;
      const float beta = 1.f - alpha;
      for (int ch = 0; ch < 2; ++ch) {
        const std::size_t po = prev_base + std::size_t(f) * 2 + ch;
        const std::size_t so = seg_tail_base + std::size_t(f) * 2 + ch;
        out_stereo[po] = beta * out_stereo[po] + alpha * seg_stereo[so];
      }
    }
    // 末 1 个 hop (25 ms) 直接采用后段解码器（含左侧上下文）输出，避开前段右边界失真
    const std::size_t copy_off = std::size_t(k_pcm_hop_32k) * 2;
    std::copy_n(seg_stereo.data() + seg_tail_base + copy_off, copy_off, out_stereo.data() + prev_base + copy_off);
  }
  out_stereo.insert(out_stereo.end(), seg_stereo.begin() + std::ptrdiff_t(start_frames * 2), seg_stereo.end());
}

void align_final_pcm(std::vector<float>& stereo, int sample_rate, int total_frames) {
  if (sample_rate <= 0 || total_frames <= 0) return;
  const std::size_t target_frames = std::size_t(std::llround(double(total_frames) * double(sample_rate) / 24.0));
  const std::size_t target_floats = target_frames * 2;
  if (stereo.size() > target_floats) {
    stereo.resize(target_floats);
  } else if (stereo.size() < target_floats) {
    stereo.resize(target_floats, 0.f);
  }
}

}  // namespace tela::model
