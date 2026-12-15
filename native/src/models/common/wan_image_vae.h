#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/wan_vae/kernels/wan_vae_kernels.h"
#include "models/wan_vae/wan_vae.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace tela::models::wan_img_vae {

// 两种共享的 2D Wan 图像 VAE 架构：
// - qwen21_wan22: Qwen-Image 2.1（WanVAE2_2 变体，64 通道，16x 空间缩放，RGBA 4 通道，5 阶段，AvgDown3D/DupUp3D，kT=1）
// - wan21_16ch:   Krea 2 / Qwen-Image 1.x（WanVAE 2.1，16 通道，8x 空间缩放，RGB 3 通道，4 阶段，扁平键名，kT=3 取切片 2）
enum class Kind : std::uint8_t {
  qwen21_wan22,
  wan21_16ch,
};

struct Config {
  Kind kind = Kind::qwen21_wan22;
  int z_dim = 64;
  int image_channels = 4;
  int spatial_ratio = 16;
  int enc_dim = 96;
  int dec_dim = 144;
  int enc_res_blocks = 2;
  int dec_res_blocks = 3;
  int num_stages = 5;
  int temporal_kernel = 1;
  std::array<int, 5> dim_mult = {1, 2, 4, 8, 8};
  std::array<bool, 4> temporal_downsample = {false, true, true, true};
  std::array<bool, 4> temporal_upsample = {true, true, true, false};
  bool has_encoder = false;
  bool has_decoder = false;

  static std::optional<Config> probe(const Safetensors& st);
};

// Qwen-Image 2.1 64 通道潜空间均值与标准差（1:1 抄自 ComfyUI comfy/latent_formats.py::QwenImage21）
inline constexpr std::array<float, 64> k_qwen21_latent_mean = {
    0.5126f,  0.7721f, -0.0631f,  1.3506f, -0.7855f, -2.1025f, -0.3458f,  1.3722f,
    1.8873f, -1.7177f, -0.6510f,  0.2732f,  0.7562f, -0.6163f, -1.0277f,  3.8363f,
    2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f, -0.1391f, -1.4249f,  1.8464f,
   -0.5236f,  1.2826f,  3.7046f, -1.3035f,  2.7286f, -1.4518f, -1.9036f, -1.9955f,
   -0.0342f, -1.0265f, -0.7636f,  3.0555f,  0.0746f, -3.0751f, -0.1076f,  1.7376f,
   -1.0914f, -1.9435f, -0.2784f, -1.3680f,  0.4809f, -0.4433f,  0.3764f,  0.5729f,
   -2.0595f,  1.0960f, -1.3260f, -2.0211f, -5.0179f,  0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f, -1.7121f, -0.1562f,  0.0304f,
};

inline constexpr std::array<float, 64> k_qwen21_latent_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

// Wan2.1 16 通道潜空间均值与标准差（1:1 抄自 ComfyUI comfy/latent_formats.py::Wan21）
inline constexpr std::array<float, 16> k_wan21_latent_mean = {
   -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
    0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f,
};

inline constexpr std::array<float, 16> k_wan21_latent_std = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

namespace ops {

// 将 RGB(A) uint8 图像（[full_h, full_w, src_ch]，src_ch 为 3 或 4）裁取 tile 并归一化到 [-1, 1]，
// 写入 [tile_h, tile_w, dst_ch] BF16（dst_ch==4 且 src_ch==3 时第 4 通道填 1.0）。
void image_u8_to_hwc_bf16(const std::uint8_t* src_u8, __nv_bfloat16* dst_hwc, int full_h, int full_w, int src_ch,
                          int y0, int x0, int tile_h, int tile_w, int dst_ch, cudaStream_t stream);

// 将解码输出 [tile_h, tile_w, src_ch]（取前 3 通道 RGB，clamp [-1, 1]）写入或按羽化权重累加到 [3, full_h, full_w] FP32。
void hwc_bf16_to_rgb_f32(const __nv_bfloat16* src_hwc, float* rgb_chw, float* weight_acc, int full_h, int full_w,
                         int tile_h, int tile_w, int src_ch, const wan_vae::ops::FeatherSpec& feather, bool accumulate,
                         cudaStream_t stream);

// 将 [-1, 1] FP32 [3, H, W] 转换为 RGB uint8 [H, W, 3]。
void rgb_chw_f32_to_u8(const float* rgb_chw, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream);

// 将编码器输出 mu [tile_h, tile_w, z_dim] FP32 加上偏置、按 (x - mean) / std 归一化，并写入/羽化累加到 [z_dim, full_h, full_w]。
void norm_latent_2d(const float* mu_hwc, const float* bias, const float* mean, const float* std_dev,
                    float* latent_chw, float* weight_acc, int full_h, int full_w, int tile_h, int tile_w, int z_dim,
                    const wan_vae::ops::FeatherSpec& feather, bool accumulate, cudaStream_t stream);

// 将归一化潜空间 [z_dim, full_h, full_w] FP32 裁取 tile、反归一化 (x * std + mean) 并转为 [tile_h, tile_w, z_dim] BF16。
void denorm_latent_2d(const float* latent_chw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc,
                      int full_h, int full_w, int y0, int x0, int tile_h, int tile_w, int z_dim, cudaStream_t stream);

}  // namespace ops

class WanImageVae {
 public:
  WanImageVae() noexcept = default;
  ~WanImageVae() noexcept;
  WanImageVae(const WanImageVae&) = delete;
  WanImageVae& operator=(const WanImageVae&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load_encoder(const Safetensors& st, cudaStream_t stream);
  void load_decoder(const Safetensors& st, cudaStream_t stream);

  bool has_encoder() const noexcept { return enc_loaded_; }
  bool has_decoder() const noexcept { return dec_loaded_; }
  const Config& config() const noexcept { return cfg_; }

  void release_encoder() noexcept;
  void release_decoder() noexcept;
  void release_vram() noexcept;

  std::size_t vram_bytes() const noexcept {
    return enc_arena_.capacity() + dec_arena_.capacity() + scratch_.capacity();
  }

  // 编码 RGB uint8 [H, W, 3] -> 归一化潜空间 FP32 [z_dim, H/ratio, W/ratio]（主机端返回）。
  std::vector<float> encode_rgb_u8(const std::uint8_t* rgb_u8, int h, int w, std::size_t vram_budget_bytes,
                                   cudaStream_t stream, int force_tile_px = 0);

  // 解码已归一化潜空间 FP32 [z_dim, lat_h, lat_w]（设备端指针）-> RGB uint8 [lat_h*ratio, lat_w*ratio, 3]（主机端返回）。
  std::vector<std::uint8_t> decode_device(const float* latent_chw_dev, int lat_h, int lat_w,
                                          std::size_t vram_budget_bytes, cudaStream_t stream, int force_tile_px = 0);

  // 同上，额外输出 [-1, 1] FP32 [3, H, W]（便于单测与 ComfyUI 数值对拍）。
  std::vector<float> decode_device_f32(const float* latent_chw_dev, int lat_h, int lat_w,
                                       std::size_t vram_budget_bytes, cudaStream_t stream, int force_tile_px = 0);

 private:
  struct Stage2D {
    std::vector<wan_vae::detail::ResBlockWeights> blocks;
    wan_vae::detail::ConvWeights resample{};
    int in_c = 0;
    int out_c = 0;
    bool has_resample = false;
    bool temporal = false;
    bool has_stage_shortcut = false;
  };

  struct EncWeights {
    wan_vae::detail::ConvWeights conv_in{};
    std::vector<Stage2D> stages;
    wan_vae::detail::ResBlockWeights mid0{};
    wan_vae::detail::AttnWeights mid_attn{};
    wan_vae::detail::ResBlockWeights mid2{};
    wan_vae::detail::NormWeights head_norm{};
    wan_vae::detail::ConvWeights conv_head{};
    wan_vae::detail::ConvWeights conv1{};
    const float* mean = nullptr;
    const float* std_dev = nullptr;
  };

  struct DecWeights {
    wan_vae::detail::ConvWeights conv2{};
    wan_vae::detail::ConvWeights conv_in{};
    wan_vae::detail::ResBlockWeights mid0{};
    wan_vae::detail::AttnWeights mid_attn{};
    wan_vae::detail::ResBlockWeights mid2{};
    std::vector<Stage2D> stages;
    wan_vae::detail::NormWeights head_norm{};
    wan_vae::detail::ConvWeights conv_head{};
    const float* mean = nullptr;
    const float* std_dev = nullptr;
  };

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  Config cfg_{};
  bool enc_loaded_ = false;
  bool dec_loaded_ = false;
  Arena enc_arena_;
  Arena dec_arena_;
  Arena scratch_;
  EncWeights enc_{};
  DecWeights dec_{};
};

}  // namespace tela::models::wan_img_vae
