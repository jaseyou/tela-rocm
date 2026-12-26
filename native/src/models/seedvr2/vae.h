#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::seedvr2 {

struct VaeConvW {
  const __nv_bfloat16* w = nullptr;
  const float* b = nullptr;
  const __nv_bfloat16* b_bf16 = nullptr;
  int c_out = 0;
  int c_in = 0;
  int kt = 3;
  int kh = 3;
  int kw = 3;
  bool im2col_layout = false;
};

struct VaeNormW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int channels = 0;
};

struct VaeResnetW {
  VaeNormW norm1;
  VaeConvW conv1;
  VaeNormW norm2;
  VaeConvW conv2;
  VaeConvW shortcut;
  bool has_shortcut = false;
};

struct VaeMidAttnW {
  VaeNormW group_norm;
  VaeConvW to_q;
  VaeConvW to_k;
  VaeConvW to_v;
  VaeConvW to_out;
};

struct VaeMidW {
  VaeResnetW resnet0;
  VaeMidAttnW attn;
  VaeResnetW resnet1;
};

struct VaeDownBlockW {
  VaeResnetW resnets[2];
  VaeConvW downsample;
  bool has_downsample = false;
  bool temporal_down = false;
};

struct VaeUpBlockW {
  VaeResnetW resnets[3];
  VaeConvW upscale_conv;
  VaeConvW conv;
  bool has_upsample = false;
  bool temporal_up = false;
};

struct VaeEncoderW {
  VaeConvW conv_in;
  VaeDownBlockW down[4];
  VaeMidW mid;
  VaeNormW norm_out;
  VaeConvW conv_out;
};

struct VaeDecoderW {
  VaeConvW conv_in;
  VaeMidW mid;
  VaeUpBlockW up[4];
  VaeNormW norm_out;
  VaeConvW conv_out;
};

class SeedVr2Vae {
 public:
  SeedVr2Vae() noexcept = default;
  ~SeedVr2Vae() noexcept;
  SeedVr2Vae(const SeedVr2Vae&) = delete;
  SeedVr2Vae& operator=(const SeedVr2Vae&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load_encoder(const Safetensors& st, cudaStream_t stream);
  void load_decoder(const Safetensors& st, cudaStream_t stream);
  void release_encoder() noexcept;
  void release_decoder() noexcept;
  void release_vram() noexcept;

  bool has_encoder() const noexcept { return has_enc_; }
  bool has_decoder() const noexcept { return has_dec_; }
  std::size_t encoder_weight_bytes() const noexcept { return enc_arena_.capacity(); }
  std::size_t decoder_weight_bytes() const noexcept { return dec_arena_.capacity(); }

  std::vector<float> encode(const std::uint8_t* rgb_u8, int t_in, int h_in, int w_in, int tile_px, int tile_overlap_px,
                            std::size_t vram_budget_bytes, cudaStream_t stream, bool* used_tiling = nullptr);

  std::vector<float> decode(const float* lat_cthw, int t_lat, int h_lat, int w_lat, int t_out, int h_out, int w_out,
                            int tile_px, int tile_overlap_px, std::size_t vram_budget_bytes, cudaStream_t stream,
                            bool* used_tiling = nullptr);

 private:
  void ensure_scratch(std::size_t bytes);
  std::vector<float> encode_tile(const std::uint8_t* rgb_u8, int src_h, int src_w, int y0, int x0, int t_in, int tile_h,
                                 int tile_w, int t_pad, int slice_latents, cudaStream_t stream);
  void decode_tile_slices(const float* lat_cthw, int full_h_lat, int full_w_lat, int ly0, int lx0, int t_lat,
                          int th_lat, int tw_lat, int slice_latents, cudaStream_t stream,
                          void (*on_slice)(void* ctx, int f_start, int f_count, const float* slice_host),
                          void* on_slice_ctx);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  Arena enc_arena_;
  Arena dec_arena_;
  Arena scratch_;
  Arena cache_arena_;
  VaeEncoderW enc_{};
  VaeDecoderW dec_{};
  bool has_enc_ = false;
  bool has_dec_ = false;
};

}
