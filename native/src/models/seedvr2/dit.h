#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/graph.h"
#include "models/common/quantize.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/window.h"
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

namespace tela::models::seedvr2 {

struct BranchOffsets {
  std::size_t attn_shift = 0;
  std::size_t attn_scale = 0;
  std::size_t attn_gate = 0;
  std::size_t mlp_shift = 0;
  std::size_t mlp_scale = 0;
  std::size_t mlp_gate = 0;
  std::size_t norm_q = 0;
  std::size_t norm_k = 0;

  std::size_t qkv_w = 0;
  std::size_t qkv_scale = 0;
  std::size_t out_w = 0;
  std::size_t out_scale = 0;
  std::size_t out_bias = 0;

  std::size_t fc1_w = 0;
  std::size_t fc1_scale = 0;
  std::size_t fc1_bias = 0;
  std::size_t fc2_w = 0;
  std::size_t fc2_scale = 0;
  std::size_t fc2_bias = 0;
  bool has_mlp_bias = false;
};

struct BlockLayout {
  std::size_t heap_offset = 0;
  std::size_t bytes = 0;
  bool shared = false;
  bool last_vid_only = false;
  std::vector<quant::F16Range> f16_ranges;
  BranchOffsets vid{};
  BranchOffsets txt{};
};

struct FixedWeights {
  const __nv_bfloat16* pos_cond = nullptr;
  const __nv_bfloat16* neg_cond = nullptr;
  nn::Linear vid_in{};
  nn::Linear txt_in{};
  nn::Linear emb_in{};
  nn::Linear emb_hid{};
  nn::Linear emb_out{};
  nn::Linear vid_out{};
  const __nv_bfloat16* vid_out_norm = nullptr;
  const __nv_bfloat16* vid_out_shift = nullptr;
  const __nv_bfloat16* vid_out_scale = nullptr;
  const __nv_bfloat16* ones = nullptr;
  const float* rope_freqs = nullptr;
};

struct WarmShapeKey {
  int device = 0;
  int t_lat = 0;
  int h_lat = 0;
  int w_lat = 0;
  int txt_len = 0;
  int depth = 0;
  int dim = 0;
  int heads = 0;
  int mm_layers = 0;
  int mlp_chunk_rows = 0;
  linear::Format weight_format = linear::Format::bf16;
  MlpKind mlp_kind = MlpKind::swiglu;
  RopeKind rope_kind = RopeKind::mm_lang_3d;

  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uintptr_t x_ptr = 0;
  std::uintptr_t cond_ptr = 0;
  std::uintptr_t txt_ptr = 0;
  std::uintptr_t out_ptr = 0;
  std::uintptr_t ones_ptr = 0;
  std::uintptr_t mod_staging_ptr = 0;
  std::uintptr_t vid_out_shift_ptr = 0;
  std::uintptr_t vid_out_scale_ptr = 0;
  std::uintptr_t win_even_meta_ptr = 0;
  std::uintptr_t win_odd_meta_ptr = 0;
  std::uintptr_t cu_even_ptr = 0;
  std::uintptr_t cu_odd_ptr = 0;
  std::uintptr_t vid_scat_even_ptr = 0;
  std::uintptr_t vid_scat_odd_ptr = 0;
  std::uintptr_t txt_off_even_ptr = 0;
  std::uintptr_t txt_off_odd_ptr = 0;
  std::uintptr_t rope_freqs_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const GraphKey&) const = default;
};

struct WindowGpu {
  Arena buf;
  int num_windows = 0;
  int total_rows = 0;
  const WindowRowMeta* row_meta = nullptr;
  const std::int32_t* cu_seqlens = nullptr;
  const std::int32_t* vid_scatter_src = nullptr;
  const std::int32_t* txt_win_offsets = nullptr;
};

class SeedVr2Dit {
 public:
  SeedVr2Dit() noexcept = default;
  ~SeedVr2Dit() noexcept;
  SeedVr2Dit(const SeedVr2Dit&) = delete;
  SeedVr2Dit& operator=(const SeedVr2Dit&) = delete;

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
  std::size_t fixed_weight_bytes() const noexcept { return fixed_arena_.capacity(); }
  std::size_t block_bytes(int idx) const noexcept { return blocks_[static_cast<std::size_t>(idx)].bytes; }
  std::size_t vram_mapped_bytes() const noexcept {
    return fixed_arena_.capacity() + heap_.mapped() + ring_arena_.capacity() + step_arena_.capacity() + scratch_.capacity();
  }
  std::size_t host_bytes() const noexcept { return heap_.used() + fixed_arena_.capacity(); }
  std::size_t host_shadow_bytes() const noexcept { return heap_.host_shadow_bytes(); }
  std::size_t spill_bytes() const noexcept { return heap_.spill_bytes(); }

  void forward(const float* x_cthw_dev, const float* cond_cthw_dev, float* v_out_cthw_dev, int t_lat, int h_lat,
               int w_lat, float timestep, bool negative_cond, plan::CudaGraph graph_mode,
               std::size_t vram_budget_bytes, cudaStream_t stream,
               void (*on_block)(void* ctx, int block, int total) = nullptr, void* on_block_ctx = nullptr,
               int total_calls = 1);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }

 private:
  void ensure_restored(cudaStream_t stream);
  void ensure_scratch(std::size_t bytes);
  void prepare_windows(int t_lat, int h_lat, int w_lat, int txt_len, cudaStream_t stream);
  void stage_all_resident_mods(cudaStream_t stream);
  void run_body(const float* x_cthw_dev, const float* cond_cthw_dev, float* v_out_cthw_dev, const __nv_bfloat16* txt_src,
                int t_lat, int h_lat, int w_lat, int txt_len, int mlp_chunk, bool all_resident, cudaStream_t stream,
                void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);
  void run_block(nn::Ctx& ctx, int blk_idx, const std::byte* blk_base, const float* mod_vid, const float* mod_txt,
                 nn::Tensor<__nv_bfloat16> vid, nn::Tensor<__nv_bfloat16> txt, const WindowGpu& win, int txt_len,
                 int mlp_chunk, bool is_final_block);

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
  __nv_bfloat16* emb_6d_dev_ = nullptr;
  float* mod_staging_dev_ = nullptr;
  float* vid_out_shift_dev_ = nullptr;
  float* vid_out_scale_dev_ = nullptr;
  norm::Range* vid_range_dev_ = nullptr;
  norm::Range* txt_range_dev_ = nullptr;

  int cached_win_t_ = 0, cached_win_h_ = 0, cached_win_w_ = 0, cached_win_txt_ = 0;
  WindowGpu win_even_{};
  WindowGpu win_odd_{};
  Arena scratch_;
  model::PinnedStepStage step_stage_;

  model::GraphCache<GraphKey, std::monostate, 4, WarmShapeKey, 16> graph_cache_;
  bool host_pin_degraded_ = false;
  bool single_ring_slot_ = false;
};

}
