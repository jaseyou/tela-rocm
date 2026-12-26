#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::flux2_vae {

struct Config {
  int ch = 128;
  std::array<int, 4> ch_mult = {1, 2, 4, 4};
  int num_res_blocks = 2;
  int z_channels = 32;
  int norm_groups = 32;
  float eps = 1e-6f;
  bool is_diffusers = false;

  static Config probe(const Safetensors& st);
  bool operator==(const Config&) const = default;
};

struct NormW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int channels = 0;
};

struct ConvW {
  const __nv_bfloat16* w = nullptr;
  const float* b = nullptr;
  const __nv_bfloat16* b_bf16 = nullptr;
  int c_out = 0;
  int c_in = 0;
  int k = 3;
};

struct ResnetW {
  NormW norm1;
  ConvW conv1;
  NormW norm2;
  ConvW conv2;
  ConvW shortcut;
  bool has_shortcut = false;
};

struct MidAttnW {
  NormW norm;
  ConvW q;
  ConvW k;
  ConvW v;
  ConvW proj_out;
};

struct MidW {
  ResnetW block1;
  MidAttnW attn;
  ResnetW block2;
};

struct DownLevelW {
  std::array<ResnetW, 2> blocks{};
  ConvW downsample;
  bool has_downsample = false;
};

struct UpLevelW {
  std::array<ResnetW, 3> blocks{};
  ConvW upsample;
  bool has_upsample = false;
};

struct EncoderW {
  ConvW conv_in;
  std::array<DownLevelW, 4> down{};
  MidW mid;
  NormW norm_out;
  ConvW conv_out;
  ConvW quant_conv;
};

struct DecoderW {
  ConvW post_quant_conv;
  ConvW conv_in;
  MidW mid;
  std::array<UpLevelW, 4> up{};
  NormW norm_out;
  ConvW conv_out;
};

class AutoEncoder {
 public:
  AutoEncoder() = default;
  ~AutoEncoder() noexcept;
  AutoEncoder(const AutoEncoder&) = delete;
  AutoEncoder& operator=(const AutoEncoder&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load_encoder(const Safetensors& st, cudaStream_t stream);
  void load_decoder(const Safetensors& st, cudaStream_t stream);
  void release_encoder() noexcept;
  void release_decoder() noexcept;
  void release_vram() noexcept;

  bool has_encoder() const noexcept { return has_enc_; }
  bool has_decoder() const noexcept { return has_dec_; }
  const Config& config() const noexcept { return cfg_; }
  std::size_t scratch_bytes() const noexcept { return scratch_.capacity(); }
  std::size_t vram_bytes() const noexcept {
    return enc_arena_.capacity() + dec_arena_.capacity() + scratch_.capacity();
  }

  static std::size_t encode_working_bytes(int height, int width, int ch = 128) noexcept;
  static std::size_t decode_working_bytes(int height, int width, int ch = 128) noexcept;

  std::vector<float> encode(const std::uint8_t* rgb_u8, int height, int width, std::size_t vram_budget_bytes,
                            cudaStream_t stream);

  std::vector<std::uint8_t> decode(const float* z_chw, int latent_h, int latent_w, std::size_t vram_budget_bytes,
                                   cudaStream_t stream);

  std::vector<std::uint8_t> decode_device(const float* z_chw_dev, int latent_h, int latent_w,
                                          std::size_t vram_budget_bytes, cudaStream_t stream);

 private:
  void ensure_scratch(std::size_t bytes);
  std::vector<float> encode_tile(const std::uint8_t* rgb_u8, int height, int width, cudaStream_t stream);
  std::vector<std::uint8_t> decode_tile(const float* z_chw, bool is_device_ptr, int latent_h, int latent_w,
                                        cudaStream_t stream);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  Config cfg_{};
  Arena enc_arena_;
  Arena dec_arena_;
  Arena scratch_;
  EncoderW enc_{};
  DecoderW dec_{};
  bool has_enc_ = false;
  bool has_dec_ = false;
};

}
