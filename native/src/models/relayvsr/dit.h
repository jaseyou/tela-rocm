#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/graph.h"
#include "models/common/quantize.h"
#include "models/relayvsr/config.h"
#include "nn/linear.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela::models::relayvsr {

struct LinearOffsets {
  std::size_t w = 0;
  std::size_t scale = 0;
  std::size_t bias = 0;
};

struct BlockLayout {
  std::size_t heap_offset = 0;
  std::size_t bytes = 0;
  std::vector<quant::F16Range> f16_ranges;

  std::size_t modulation = 0;
  std::size_t sa_norm_q = 0;
  std::size_t sa_norm_k = 0;
  std::size_t ca_norm_q = 0;
  std::size_t ca_norm_k = 0;
  std::size_t norm3_w = 0;
  std::size_t norm3_b = 0;

  LinearOffsets sa_q{};
  LinearOffsets sa_k{};
  LinearOffsets sa_v{};
  LinearOffsets sa_o{};
  LinearOffsets ca_q{};
  LinearOffsets ca_k{};
  LinearOffsets ca_v{};
  LinearOffsets ca_o{};
  LinearOffsets ffn0{};
  LinearOffsets ffn2{};
};

struct FixedWeights {
  const __nv_bfloat16* pos_cond = nullptr;
  nn::Linear lq_conv1{};
  const __nv_bfloat16* lq_norm1 = nullptr;
  const __nv_bfloat16* lq_conv2_w = nullptr;
  const float* lq_conv2_bias = nullptr;
  const __nv_bfloat16* lq_norm2 = nullptr;
  nn::Linear lq_linear{};

  const float* patch_embed_w_f32 = nullptr;
  const float* patch_embed_bias_f32 = nullptr;

  nn::Linear text_emb0{};
  nn::Linear text_emb2{};
  nn::Linear time_emb0{};
  nn::Linear time_emb2{};
  nn::Linear time_proj{};

  const __nv_bfloat16* head_mod = nullptr;
  nn::Linear head_proj{};
  const float* ones_f32 = nullptr;
};

struct WarmShapeKey {
  int device = 0;
  int k_frames = 0;
  int h_in = 0;
  int w_in = 0;
  int h_lat = 0;
  int w_lat = 0;
  int depth = 0;
  int dim = 0;
  int heads = 0;
  int ffn_dim = 0;
  int mlp_chunk = 0;
  linear::Format weight_format = linear::Format::int8;

  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uintptr_t kf_rgb_ptr = 0;
  std::uintptr_t x1_ptr = 0;
  std::uintptr_t z0_ptr = 0;
  std::uintptr_t v_out_ptr = 0;
  std::uintptr_t mod_staging_ptr = 0;
  std::uintptr_t head_shift_ptr = 0;
  std::uintptr_t head_scale_ptr = 0;
  std::uintptr_t context_ptr = 0;
  std::uintptr_t rope_ptr = 0;
  std::uintptr_t range_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const GraphKey&) const = default;
};

struct KvCacheBlock {
  std::int8_t* k_codes = nullptr;
  __nv_bfloat16* k_scale = nullptr;
  std::int8_t* v_codes = nullptr;
  __nv_bfloat16* v_scale = nullptr;
};

class RelayDit {
 public:
  RelayDit() noexcept = default;
  ~RelayDit() noexcept;
  RelayDit(const RelayDit&) = delete;
  RelayDit& operator=(const RelayDit&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
            std::size_t vram_budget_bytes, const std::filesystem::path& spill_dir, cudaStream_t stream);
  void rebudget(std::size_t vram_budget_bytes, cudaStream_t stream);
  bool free_vram(cudaStream_t stream);
  void release_vram() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  int resident_blocks() const noexcept { return resident_blocks_; }
  int ring_slots() const noexcept { return ring_slots_; }
  std::size_t vram_mapped_bytes() const noexcept {
    return fixed_arena_.capacity() + heap_.mapped() + ring_arena_.capacity() + step_arena_.capacity() +
           rope_arena_.capacity() + kv_cache_arena_.capacity() + scratch_.capacity();
  }
  std::size_t host_bytes() const noexcept { return heap_.used() + fixed_arena_.capacity(); }
  std::size_t host_shadow_bytes() const noexcept { return heap_.host_shadow_bytes(); }
  std::size_t spill_bytes() const noexcept { return heap_.spill_bytes(); }

  void forward(const std::uint8_t* kf_rgb_u8_dev, const float* x1_cthw_dev, __nv_bfloat16* z0_fhwc_dev,
               float* v_out_cthw_dev, int k_frames, int h_in, int w_in, float timestep, plan::CudaGraph graph_mode,
               std::size_t vram_budget_bytes, cudaStream_t stream,
               void (*on_block)(void* ctx, int block, int total) = nullptr, void* on_block_ctx = nullptr,
               int force_chunk_frames = 0);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }

 private:
  void ensure_restored(cudaStream_t stream);
  void ensure_scratch(std::size_t bytes);
  void ensure_rope(int k_frames, int hp, int wp, cudaStream_t stream);
  void ensure_kv_cache(int hp, int wp, bool needed);
  void stage_all_resident_mods(cudaStream_t stream);

  void run_chunk(const std::uint8_t* kf_rgb_u8_dev, const float* x1_cthw_dev, __nv_bfloat16* z0_fhwc_dev,
                 float* v_out_cthw_dev, int k_frames, int start, int fc, int h_in, int w_in, int h_lat, int w_lat,
                 int mlp_chunk, bool all_resident, bool store_kv, cudaStream_t stream,
                 void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);
  void run_block(nn::Ctx& ctx, int blk_idx, const std::byte* blk_base, const float* mod_6d,
                 nn::Tensor<__nv_bfloat16> hidden, const float2* chunk_rope, int fc, int hp, int wp, int past,
                 bool store_kv, int mlp_chunk);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  ArchConfig arch_{};
  bool loaded_ = false;
  bool parked_ = false;
  std::uint64_t weights_hash_ = 0;

  Arena fixed_arena_;
  FixedWeights fixed_{};
  Heap heap_;
  std::vector<BlockLayout> blocks_;
  int resident_blocks_ = 0;
  int ring_slots_ = 0;
  Arena ring_arena_;
  Pieces ring_pieces_;

  Arena step_arena_;
  __nv_bfloat16* t_sin_dev_ = nullptr;
  __nv_bfloat16* e_dev_ = nullptr;
  __nv_bfloat16* e0_dev_ = nullptr;
  __nv_bfloat16* context_dev_ = nullptr;
  float* mod_staging_dev_ = nullptr;
  float* head_shift_dev_ = nullptr;
  float* head_scale_dev_ = nullptr;
  norm::Range* range_dev_ = nullptr;
  bool context_ready_ = false;
  bool host_pin_degraded_ = false;
  bool single_ring_slot_ = false;

  int rope_k_ = 0, rope_hp_ = 0, rope_wp_ = 0;
  Arena rope_arena_;
  const float2* rope_dev_ = nullptr;

  Arena kv_cache_arena_;
  std::vector<KvCacheBlock> kv_caches_;
  int kv_hp_ = 0, kv_wp_ = 0;

  Arena scratch_;
  model::PinnedStepStage step_stage_;
  model::GraphCache<GraphKey, std::monostate, 4, WarmShapeKey, 16> graph_cache_;
};

}
