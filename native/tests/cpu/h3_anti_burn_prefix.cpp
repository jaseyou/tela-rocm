#include "models/h3/anti_burn.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace tela::model;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void test_prefix_span_40hz_exact() {
  // 对拍 ComfyUI-Tela-Bridge RESEARCH.zh-CN.md §5 经典算例：
  // H=107, F=107, O=22 -> A(107)=178, A(192)=320 -> 178+178-320 = 36 (而非固定 37)
  const PrefixSpan s1 = compute_prefix_span(107, 107, 22);
  check(s1.video_t == 7 && s1.audio_t == 36, "H=107,F=107,O=22 须得到 video_t=7, audio_t=36");

  // H=583, F=294, O=22 -> A(583)=972, A(294)=490, A(855)=1425 -> 972+490-1425 = 37
  const PrefixSpan s2 = compute_prefix_span(583, 294, 22);
  check(s2.video_t == 7 && s2.audio_t == 37, "H=583,F=294,O=22 须得到 video_t=7, audio_t=37");

  // 5 段不同长度链式累加，验证总音频步数严格等于 audio_ticks_for_frames(总帧数)，零慢漂
  const int segs[5] = {107, 124, 141, 107, 124};
  const int overlaps[5] = {0, 22, 39, 22, 22};
  int hist = segs[0];
  int total_v = 5 * (segs[0] / 17) + 2;
  int total_a = audio_ticks_for_frames(segs[0]);
  for (int i = 1; i < 5; ++i) {
    const PrefixSpan sp = compute_prefix_span(hist, segs[i], overlaps[i]);
    const int seg_v = 5 * (segs[i] / 17) + 2;
    const int seg_a = audio_ticks_for_frames(segs[i]);
    total_v += seg_v - sp.video_t;
    total_a += seg_a - sp.audio_t;
    hist = hist + segs[i] - overlaps[i];
  }
  check(total_v == 5 * (hist / 17) + 2, "5 段链式拼接总视频步数须严格对齐");
  check(total_a == audio_ticks_for_frames(hist), "5 段链式拼接总音频步数须严格等于 A(总帧数)");

  bool threw = false;
  try {
    (void)compute_prefix_span(100, 107, 22);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "非法非 17n+5 帧数必须拒绝");
}

void test_pin_and_verify_prefix() {
  Request r;
  r.video_t = 32;  // 107f
  r.video_h = 8;
  r.video_w = 8;
  r.audio_t = 178;
  r.audio_scale = 2.0f;
  r.sigmas = {1.0f, 0.5f, 0.0f};
  const std::size_t hw = std::size_t(r.video_h) * r.video_w;
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * hw;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.clean_video.assign(vf, 0.f);
  r.noise_video.assign(vf, 0.25f);
  r.clean_audio.assign(af, 0.f);
  r.noise_audio.assign(af, -0.5f);

  const PrefixSpan sp = compute_prefix_span(107, 107, 22);  // v=7, a=36
  std::vector<float> v_tail(std::size_t(latent_channels) * sp.video_t * hw);
  for (std::size_t i = 0; i < v_tail.size(); ++i) v_tail[i] = float(i % 97) * 0.01f - 0.5f;
  std::vector<float> a_tail(std::size_t(audio_in) * audio_streams * sp.audio_t);
  for (std::size_t i = 0; i < a_tail.size(); ++i) a_tail[i] = float(i % 53) * 0.02f - 0.4f;

  pin_latent_prefix(r, sp, v_tail, a_tail);
  check(r.mask_video.size() == vf && r.mask_audio.size() == af, "pin_latent_prefix 须填充完整掩码");
  check(r.mask_video[0] == 0.f && r.mask_video[(sp.video_t - 1) * hw] == 0.f && r.mask_video[sp.video_t * hw] == 1.f,
        "视频前缀掩码边界须精确为 0/1");
  check(r.mask_audio[0] == 0.f && r.mask_audio[sp.audio_t - 1] == 0.f && r.mask_audio[sp.audio_t] == 1.f,
        "音频前缀掩码边界须精确为 0/1");
  check(std::abs(r.clean_audio[0] - a_tail[0] * r.audio_scale) < 1e-6f, "音频前缀须正确乘以 audio_scale");

  // 模拟完美锁定的输出，verify 须通过
  std::vector<float> out_v = r.clean_video;
  std::vector<float> out_a(af, 0.f);
  for (std::size_t i = 0; i < af; ++i) out_a[i] = r.clean_audio[i] / r.audio_scale;
  verify_exact_prefix(out_v, r.video_t, r.video_h, r.video_w, v_tail, sp.video_t, out_a, r.audio_t, a_tail, sp.audio_t);

  // 篡改视频前缀 1 个值，verify 须抛异常拦截
  out_v[3] += 0.05f;
  bool caught = false;
  try {
    verify_exact_prefix(out_v, r.video_t, r.video_h, r.video_w, v_tail, sp.video_t);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  check(caught, "视频前缀漂移时 verify_exact_prefix 必须拦截");
}

void test_pcm_crossfade_and_align() {
  // 3 段：107f(178t), 124f(207t), 107f(178t), overlap=22f -> 总 294f (490t)
  const int f0 = 107, f1 = 124, f2 = 107, ov = 22;
  const int t0 = audio_ticks_for_frames(f0);  // 178
  const int t1 = audio_ticks_for_frames(f1);  // 207
  const int t2 = audio_ticks_for_frames(f2);  // 178
  const PrefixSpan sp1 = compute_prefix_span(f0, f1, ov);
  const PrefixSpan sp2 = compute_prefix_span(f0 + f1 - ov, f2, ov);

  std::vector<float> pcm0(std::size_t(t0) * 800 * 2, 1.0f);
  std::vector<float> pcm1(std::size_t(t1) * 800 * 2, 0.0f);
  std::vector<float> pcm2(std::size_t(t2) * 800 * 2, -1.0f);

  std::vector<float> full;
  append_pcm_crossfade(full, pcm0, t0, 0);
  append_pcm_crossfade(full, pcm1, t1, sp1.audio_t);
  // 检查第一处切缝前 2 hop：倒数第 2 hop 从 1.0 线性淡化到 0.0，倒数第 1 hop 全为 0.0
  const std::size_t cut1_frames = std::size_t(t0) * 800;
  const std::size_t fade_start = (cut1_frames - 1600) * 2;
  check(std::abs(full[fade_start] - 1.0f) < 1e-5f, "交叉淡化起点须为前段值 1.0");
  check(std::abs(full[fade_start + 400 * 2] - 0.5f) < 0.01f, "交叉淡化中点须约为 0.5");
  check(std::abs(full[(cut1_frames - 800) * 2] - 0.0f) < 1e-5f, "共享区末步须直接采用后段 0.0");

  append_pcm_crossfade(full, pcm2, t2, sp2.audio_t);
  const int total_frames = f0 + f1 - ov + f2 - ov;  // 294
  const int total_ticks = audio_ticks_for_frames(total_frames);  // 490
  check(full.size() == std::size_t(total_ticks) * 800 * 2, "3 段拼接后原生 40Hz 采样点数须严格吻合");

  align_final_pcm(full, 32000, total_frames);
  check(full.size() == std::size_t(std::llround(total_frames * 32000.0 / 24.0)) * 2,
        "最终对齐采样点数须精确匹配 24fps");
}

void test_spectral_clamp_and_join_match() {
  // 1. 步窗权重验证：末步必为 0，[0.20, 0.90] 外为 0，中点 0.55 为 1.0
  check(spectral_step_window_weight(0.55f, 5, 6, 0.0f) == 0.0f, "末步频谱限幅权重必须严格为 0");
  check(spectral_step_window_weight(0.15f, 3, 6, 0.05f) == 0.0f, "低于 min_sigma 权重必须为 0");
  check(spectral_step_window_weight(0.95f, 0, 6, 0.85f) == 0.0f, "高于 max_sigma 权重必须为 0");
  check(std::abs(spectral_step_window_weight(0.55f, 2, 6, 0.35f) - 1.0f) < 1e-4f, "中点 0.55 权重须为 1.0");

  // 2. 构造 12 步 16x16 干净潜空间，提取相分离基线
  const int T = 12, H = 16, W = 16, prefix_t = 2;
  const std::size_t hw = std::size_t(H) * W;
  std::vector<float> clean(std::size_t(latent_channels) * T * hw, 0.f);
  for (int c = 0; c < latent_channels; ++c) {
    for (int t = 0; t < T; ++t) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const float base_v = std::sin(0.2f * x + 0.15f * y + 0.1f * c);
          const float tiny_hf = ((x + y) & 1) ? 0.05f : -0.05f;
          clean[(std::size_t(c) * T + t) * hw + y * W + x] = base_v + tiny_hf;
        }
      }
    }
  }
  const SpectralBaseline base = extract_spectral_baseline(clean, T, H, W, 0);
  check(base.valid, "干净潜空间提取频谱基线须有效");

  // 2a. 单侧验证：干净潜空间本身不应被修改
  std::vector<float> no_overshoot = clean;
  clamp_x0_spectral_envelope(no_overshoot, T, H, W, prefix_t, base, 0.55f, 2, 6, 0.35f, 0.7f);
  float max_clean_diff = 0.f;
  for (std::size_t i = 0; i < clean.size(); ++i) max_clean_diff = std::max(max_clean_diff, std::abs(no_overshoot[i] - clean[i]));
  check(max_clean_diff < 1e-6f, "未过冲潜空间在单侧限幅下必须零改动");

  // 2b. 过冲验证：向新生成区 [prefix_t..T) 注入 4x 棋盘高频烧糊，验证前缀零改动且新生成高频被压回
  std::vector<float> burned = clean;
  for (int c = 0; c < latent_channels; ++c) {
    for (int t = prefix_t; t < T; ++t) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const float spike = ((x + y) & 1) ? 0.40f : -0.40f;
          burned[(std::size_t(c) * T + t) * hw + y * W + x] += spike;
        }
      }
    }
  }
  const SpectralBaseline before_b = extract_spectral_baseline(burned, T, H, W, 0);
  std::vector<float> clamped = burned;
  clamp_x0_spectral_envelope(clamped, T, H, W, prefix_t, base, 0.55f, 2, 6, 0.35f, 0.8f);
  float max_prefix_diff = 0.f;
  for (int c = 0; c < latent_channels; ++c) {
    for (int t = 0; t < prefix_t; ++t) {
      for (std::size_t p = 0; p < hw; ++p) {
        const std::size_t idx = (std::size_t(c) * T + t) * hw + p;
        max_prefix_diff = std::max(max_prefix_diff, std::abs(clamped[idx] - burned[idx]));
      }
    }
  }
  check(max_prefix_diff == 0.f, "频谱限幅绝不可修改前缀锁定区");
  const SpectralBaseline after_b = extract_spectral_baseline(clamped, T, H, W, 0);
  check(after_b.hf_rms_p14[0] < before_b.hf_rms_p14[0] * 0.95f, "频谱限幅须明显压回新生成区过冲高频");

  // 3. join_match 5-step 接缝后校准验证
  std::vector<float> parent_tail5(std::size_t(latent_channels) * 5 * hw);
  for (int c = 0; c < latent_channels; ++c)
    std::copy_n(clean.data() + (std::size_t(c) * T + (T - 5)) * hw, 5 * hw, parent_tail5.data() + std::size_t(c) * 5 * hw);

  std::vector<float> shifted = clean;
  for (int c = 0; c < latent_channels; ++c) {
    for (int t = prefix_t; t < T; ++t) {
      for (std::size_t p = 0; p < hw; ++p) {
        shifted[(std::size_t(c) * T + t) * hw + p] += 0.5f;  // 人为制造亮度台阶
      }
    }
  }
  join_match_video_latent(shifted, T, H, W, parent_tail5, prefix_t, 0.85f, 0.85f, 1.10f);
  // 前缀仍须严格零修改
  float jm_prefix_diff = 0.f;
  for (int c = 0; c < latent_channels; ++c)
    for (int t = 0; t < prefix_t; ++t)
      for (std::size_t p = 0; p < hw; ++p)
        jm_prefix_diff = std::max(jm_prefix_diff, std::abs(shifted[(std::size_t(c) * T + t) * hw + p] -
                                                           clean[(std::size_t(c) * T + t) * hw + p]));
  check(jm_prefix_diff == 0.f, "join_match 绝不可修改前缀锁定区");
  // 新生成区均值台阶 (+0.5) 须大幅收敛
  double diff_sum = 0.0;
  for (std::size_t p = 0; p < 5 * hw; ++p)
    diff_sum += std::abs(shifted[prefix_t * hw + p] - clean[prefix_t * hw + p]);
  const double mean_residual = diff_sum / double(5 * hw);
  check(mean_residual < 0.15, "join_match 须显著收敛接缝通道亮度台阶");
}

}  // namespace

int main() {
  test_prefix_span_40hz_exact();
  test_pin_and_verify_prefix();
  test_pcm_crossfade_and_align();
  test_spectral_clamp_and_join_match();
  if (g_failures > 0) {
    std::cerr << "h3_anti_burn_prefix: " << g_failures << " failure(s)\n";
    return 1;
  }
  std::cout << "h3_anti_burn_prefix: ALL PASS\n";
  return 0;
}
