#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::model {

struct Request;

// 从首段干净潜空间提取的按 5-token 时间相位分离的频谱基线（用于零 NFE 防烧糊限幅）
struct SpectralBaseline {
  std::array<float, 24> hf_rms_p0{};
  std::array<float, 24> hf_rms_p14{};
  std::array<float, 24> ch_std_p0{};
  std::array<float, 24> ch_std_p14{};
  bool valid = false;
};

// 跨段潜空间接续的精确音视频时间步长
struct PrefixSpan {
  int video_t = 0;
  int audio_t = 0;
};

// 按 40 Hz 音频潜空间时钟精确换算像素帧数：A(F) = floor((5F + 1) / 3)
int audio_ticks_for_frames(int frames);

// 计算跨段接续的精确音视频锁定步数：
// video_t = 5 * (overlap / 17) + 2
// audio_t = A(history) + A(frames) - A(history + frames - overlap)
PrefixSpan compute_prefix_span(int history_frames, int frames, int overlap_frames);

// 从干净视频潜空间 [24, T, H, W] 提取按相位（phase 0 与 phase 1..4）分离的高频 RMS 与通道标准差基线
SpectralBaseline extract_spectral_baseline(std::span<const float> video, int t, int h, int w,
                                           int source_start_step = 0);

// 计算循环内频谱限幅的 C1 余弦钟形窗权重（末步严格返回 0.0，确保末步自然生成真实细节）
float spectral_step_window_weight(float sigma, int step, int total_steps, float sigma_next,
                                  float min_sigma = 0.20f, float max_sigma = 0.90f) noexcept;

// 零 NFE 循环内单侧 C1 软拐点 x0 频谱包络限幅（仅作用于新生成区域 t >= prefix_t）
void clamp_x0_spectral_envelope(std::span<float> denoised_x0, int t, int h, int w, int prefix_t,
                                const SpectralBaseline& base, float sigma, int step, int total_steps,
                                float sigma_next, float strength, float overshoot_ratio = 1.05f,
                                float detail_std_strength = 0.25f, int phase_offset = -1);

// 相对齐 5-step 接缝后校准（仅校正新生成区域 [prefix_t, t)，不修改锁定前缀 [0, prefix_t)）
void join_match_video_latent(std::span<float> video, int t, int h, int w, std::span<const float> parent_tail5,
                             int prefix_t, float detail_strength = 0.85f, float stat_strength = 0.85f,
                             float max_scale = 1.10f);

// 将上段尾部的视频潜空间 [24, span.video_t, H, W] 与未缩放音频潜空间 [32, 2, span.audio_t]
// 逐位锁定到目标请求 r 的前部（mask 置 0.0 并重初始化起始加噪态）
void pin_latent_prefix(Request& r, PrefixSpan span, std::span<const float> video_tail,
                       std::span<const float> audio_tail_unscaled);

// 校验输出潜空间的前缀区是否严格保持逐值锁定
void verify_exact_prefix(std::span<const float> video, int t, int h, int w, std::span<const float> expected_video_tail,
                         int prefix_v, std::span<const float> audio_unscaled = {}, int audio_t = 0,
                         std::span<const float> expected_audio_tail_unscaled = {}, int prefix_a = 0,
                         float tol = 1e-4f);

// 无补零 40 Hz 网格 32 kHz 立体声 PCM 接续拼接（共享区末 2 步内前 1 步做 25 ms 线性交叉淡化）
void append_pcm_crossfade(std::vector<float>& out_stereo, std::span<const float> seg_stereo, int seg_ticks,
                          int overlap_ticks);

// 整片最终收口一次，按 24 fps 精确对齐总采样点数
void align_final_pcm(std::vector<float>& stereo, int sample_rate, int total_frames);

// GPU 核：DiT 中后层（第 18..25 块）对继承的前缀隐藏状态做轻度 3x3 空间高频阻尼
// scratch_buf 至少需容纳 (end_step - start_step) * hp * wp * hidden 个 bf16（复用 b.y）
void damp_context_tokens_hf_gpu(__nv_bfloat16* video_h, __nv_bfloat16* scratch_buf, int video_t, int hp, int wp,
                                int hidden_dim, int prefix_t, float strength, bool skip_first, cudaStream_t stream);

}  // namespace tela::model
