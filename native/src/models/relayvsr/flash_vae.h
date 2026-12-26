#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/common/graph.h"
#include "models/relayvsr/config.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::relayvsr {

struct FlashBlockWeights {
  const __nv_bfloat16* attn_norm = nullptr;
  const __nv_bfloat16* ffn_norm = nullptr;
  nn::Linear qkv{};
  nn::Linear cond_qkv{};
  const __nv_bfloat16* key_norm = nullptr;
  const __nv_bfloat16* value_norm = nullptr;
  nn::Linear output{};
  nn::Linear gate_up{};
  nn::Linear down{};
};

struct FlashWeights {
  const __nv_bfloat16* lr_conv0_w = nullptr;
  const float* lr_conv0_b = nullptr;
  const __nv_bfloat16* lr_conv2_w = nullptr;
  const float* lr_conv2_b = nullptr;
  const __nv_bfloat16* lr_conv4_w = nullptr;
  const float* lr_conv4_b = nullptr;
  nn::Linear lr_conv6{};
  const __nv_bfloat16* lr_norm = nullptr;

  nn::Linear cond_proj{};
  const __nv_bfloat16* cond_norm = nullptr;
  const __nv_bfloat16* video_type_embed = nullptr;
  const __nv_bfloat16* cond_type_embed = nullptr;

  nn::Linear spatial_head{};
  nn::Linear residual_proj{};

  std::vector<FlashBlockWeights> blocks;
};

struct FlashKvSlot {
  std::vector<__nv_bfloat16*> k;
  std::vector<__nv_bfloat16*> v;
};

struct FlashWarmKey {
  int device = 0;
  int h_lat = 0;
  int w_lat = 0;
  int out_h = 0;
  int out_w = 0;
  bool has_past = false;
  bool emit_output = false;

  bool operator==(const FlashWarmKey&) const = default;
};

struct FlashGraphKey {
  FlashWarmKey shape{};
  std::uintptr_t weights_ptr = 0;
  std::uintptr_t lr_ptr = 0;
  std::uintptr_t out_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  int cond_start_slot = 0;
  int cond_end_slot = 0;
  int hist_in_slot = 0;
  std::uint32_t detail_bits = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const FlashGraphKey&) const = default;
};

class RelayFlashVae {
 public:
  RelayFlashVae() noexcept = default;
  ~RelayFlashVae() noexcept;
  RelayFlashVae(const RelayFlashVae&) = delete;
  RelayFlashVae& operator=(const RelayFlashVae&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(const Safetensors& st, int expected_upscale_factor, cudaStream_t stream);
  void release_vram() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  const FlashConfig& config() const noexcept { return cfg_; }
  std::size_t vram_mapped_bytes() const noexcept {
    return weights_arena_.capacity() + state_arena_.capacity() + scratch_.capacity();
  }

  using ReadFrameFn = bool (*)(void* ctx, std::uint8_t* dst_rgb);
  using WriteFrameFn = void (*)(void* ctx, const std::uint8_t* src_rgb);

  void decode(const __nv_bfloat16* z0_fhwc_host, ReadFrameFn read_frame, void* read_ctx, int frames, int h_in,
              int w_in, const std::vector<int>& keyframes, float detail, plan::CudaGraph graph_mode,
              WriteFrameFn write_frame, void* write_ctx, cudaStream_t stream,
              void (*on_frame)(void* ctx, int frame, int total) = nullptr, void* on_frame_ctx = nullptr,
              float* out_f32_chw_host = nullptr);

  void decode(const __nv_bfloat16* z0_fhwc_host, const std::uint8_t* lr_rgb_u8_host, int frames, int h_in, int w_in,
              const std::vector<int>& keyframes, float detail, plan::CudaGraph graph_mode, std::uint8_t* out_rgb_u8_host,
              cudaStream_t stream, void (*on_frame)(void* ctx, int frame, int total) = nullptr,
              void* on_frame_ctx = nullptr, float* out_f32_chw_host = nullptr);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }

 private:
  void ensure_state(int h_lat, int w_lat, int h_in, int w_in, int out_h, int out_w, bool need_f32_out,
                    cudaStream_t stream);
  void run_prepare_condition(const __nv_bfloat16* z0_hwc_dev, int cond_slot, int h_lat, int w_lat, cudaStream_t stream);
  void run_decode_frame(const __nv_bfloat16* lr_padded_dev, int cond_start_slot, int cond_end_slot, int hist_in_slot,
                        bool has_past, bool emit_output, std::uint8_t* out_u8_dev, float* out_f32_dev, int h_lat,
                        int w_lat, int out_h, int out_w, float detail, cudaStream_t stream);
  void run_cond_block(nn::Ctx& ctx, int blk_idx, nn::Tensor<__nv_bfloat16> x, int cond_slot, int h_lat, int w_lat);
  void run_video_block(nn::Ctx& ctx, int blk_idx, nn::Tensor<__nv_bfloat16> x, int cond_start_slot, int cond_end_slot,
                       int hist_in_slot, int hist_out_slot, bool has_past, int h_lat, int w_lat);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  FlashConfig cfg_{};
  bool loaded_ = false;

  Arena weights_arena_;
  FlashWeights w_{};

  int state_h_lat_ = 0;
  int state_w_lat_ = 0;
  int state_h_in_ = 0;
  int state_w_in_ = 0;
  int state_out_h_ = 0;
  int state_out_w_ = 0;
  bool state_f32_out_ = false;
  Arena state_arena_;
  const float2* freqs_curr_dev_ = nullptr;
  const float2* freqs_past_dev_ = nullptr;
  __nv_bfloat16* z0_kf_dev_ = nullptr;
  std::uint8_t* u8_in_dev_ = nullptr;
  __nv_bfloat16* lr_padded_dev_ = nullptr;
  std::uint8_t* u8_out_dev_[2] = {nullptr, nullptr};
  float* f32_out_dev_ = nullptr;
  FlashKvSlot cond_slots_[2]{};
  FlashKvSlot hist_slots_[2]{};

  Arena scratch_;
  model::GraphCache<FlashGraphKey, std::monostate, 8, FlashWarmKey, 8> graph_cache_;
};

}
