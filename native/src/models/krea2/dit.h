#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/common/graph.h"
#include "models/common/quantize.h"
#include "models/krea2/config.h"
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
#include <span>
#include <vector>

namespace tela::models::krea2 {

struct LinearSlot {
  std::size_t codes_off = 0;
  std::size_t scale_off = 0;
  int rows = 0;
  int cols = 0;
  linear::Format format = linear::Format::bf16;
  std::span<const lora::Factors> branch{};
};

struct BlockLayout {
  std::size_t heap_offset = 0;
  std::size_t bytes = 0;
  std::vector<quant::F16Range> f16_ranges;

  std::size_t mod_lin = 0;        // [6 * features] BF16
  std::size_t prenorm_scale = 0;  // [features] F32
  std::size_t postnorm_scale = 0; // [features] F32
  std::size_t qnorm_scale = 0;    // [128] F32
  std::size_t knorm_scale = 0;    // [128] F32

  LinearSlot qkvg{};     // 融合 [wq; wk; wv; gate], [q_dim + 2*kv_dim + features, features]
  LinearSlot wo{};       // [features, features]
  LinearSlot gate_up{};  // 融合 [mlp.gate; mlp.up], [2*mlpdim, features]
  LinearSlot down{};     // [features, mlpdim]
};

struct TextFusionBlockWeights {
  const float* prenorm_scale = nullptr;   // [txtdim] F32
  const float* postnorm_scale = nullptr;  // [txtdim] F32
  const float* qnorm_scale = nullptr;     // [128] F32
  const float* knorm_scale = nullptr;     // [128] F32
  nn::Linear qkvg{};                      // [4 * txtdim, txtdim]
  nn::Linear wo{};                        // [txtdim, txtdim]
  nn::Linear gate_up{};                   // [2 * txtmlpdim, txtdim]
  nn::Linear down{};                      // [txtdim, txtmlpdim]
};

struct FixedWeights {
  nn::Linear first{};                    // [features, 64] + bias
  nn::Linear tmlp_0{};                   // [features, tdim] + bias
  nn::Linear tmlp_2{};                   // [features, features] + bias
  nn::Linear tproj_1{};                  // [6*features, features] + bias
  const float* txtmlp_norm = nullptr;    // [txtdim] F32
  nn::Linear txtmlp_1{};                 // [features, txtdim] + bias
  nn::Linear txtmlp_3{};                 // [features, features] + bias
  const float* last_norm = nullptr;      // [features] F32
  const __nv_bfloat16* last_mod_lin = nullptr;  // [2 * features] BF16
  nn::Linear last_linear{};              // [64, features] + bias

  std::array<TextFusionBlockWeights, 2> layerwise_blocks{};
  const __nv_bfloat16* projector_w = nullptr;  // [12] BF16（已合并任意 fold/branch LoRA）
  std::array<TextFusionBlockWeights, 2> refiner_blocks{};
};

struct CondSpec {
  const __nv_bfloat16* taps_host = nullptr;  // [l_text, 12, txtdim] BF16
  int l_text = 0;
  int lat_h = 0;
  int lat_w = 0;
};

struct WarmShapeKey {
  int device = 0;
  int l_text = 0;
  int img_tokens = 0;
  int layers = 0;
  int features = 0;
  int heads = 0;
  int kvheads = 0;
  int mlpdim = 0;
  int linear_chunk_rows = 0;
  linear::Format format = linear::Format::bf16;

  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uint64_t lora_generation = 0;
  std::uintptr_t z_ptr = 0;
  std::uintptr_t v_ptr = 0;
  std::uintptr_t ctx_ptr = 0;
  std::uintptr_t cos_ptr = 0;
  std::uintptr_t sin_ptr = 0;
  std::uintptr_t t_slot_ptr = 0;
  std::uintptr_t tvec_slot_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const GraphKey&) const = default;
};

struct CondSlotState {
  Arena arena;
  __nv_bfloat16* context_dev = nullptr;  // [l_text, features]（已过 txtfusion + txtmlp）
  float* rope_cos_dev = nullptr;         // [l_text + img_tokens, 64]
  float* rope_sin_dev = nullptr;         // [l_text + img_tokens, 64]
  int l_text = 0;
  int lat_h = 0;
  int lat_w = 0;
  bool ready = false;
};

class Krea2Dit {
 public:
  Krea2Dit() noexcept = default;
  ~Krea2Dit() noexcept;
  Krea2Dit(const Krea2Dit&) = delete;
  Krea2Dit& operator=(const Krea2Dit&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
            std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
            const std::filesystem::path& spill_dir, cudaStream_t stream);
  void set_resident(int resident_blocks, cudaStream_t stream, int ring_slots = 2);
  void rebudget(std::size_t vram_budget_bytes, cudaStream_t stream);
  bool free_vram(cudaStream_t stream);
  void release_vram() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  const ArchConfig& arch() const noexcept { return arch_; }
  linear::Format format() const noexcept { return format_; }
  int resident_blocks() const noexcept { return resident_blocks_; }
  int ring_slots() const noexcept { return ring_slots_; }
  std::uint64_t lora_generation() const noexcept { return lora_generation_; }
  std::size_t fixed_weight_bytes() const noexcept { return fixed_arena_.capacity() + branch_arena_.capacity(); }
  std::size_t vram_mapped_bytes() const noexcept {
    std::size_t cond_bytes = 0;
    for (const auto& cs : cond_slots_) cond_bytes += cs.arena.capacity();
    return fixed_arena_.capacity() + branch_arena_.capacity() + heap_.mapped() + ring_arena_.capacity() + cond_bytes +
           step_arena_.capacity() + scratch_.capacity();
  }
  std::size_t host_shadow_bytes() const noexcept { return heap_.host_shadow_bytes(); }
  std::size_t spill_bytes() const noexcept { return heap_.spill_bytes(); }

  void prepare_conditioning(int slot_idx, const CondSpec& spec, cudaStream_t stream);
  void prepare_timesteps(std::span<const float> sigmas_t, cudaStream_t stream);

  void evaluate_step(int slot_idx, int step_idx, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                     plan::CudaGraph graph_mode, cudaStream_t stream,
                     void (*on_block)(void* ctx, int block, int total) = nullptr, void* on_block_ctx = nullptr);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }
  std::size_t graph_cache_size() const noexcept { return graph_cache_.entries.size(); }

 private:
  void ensure_restored(cudaStream_t stream);
  void refresh_weights_hash() noexcept;
  void run_step_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                     bool all_resident, void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  ArchConfig arch_{};
  linear::Format format_ = linear::Format::bf16;
  bool loaded_ = false;
  bool parked_ = false;
  std::uint64_t weights_hash_ = 0;
  std::uint64_t lora_generation_ = 0;

  Arena fixed_arena_;
  Arena branch_arena_;
  std::vector<std::vector<lora::Factors>> branch_tables_;
  FixedWeights fixed_{};

  Heap heap_;
  std::vector<BlockLayout> blocks_;
  int resident_blocks_ = 0;
  int ring_slots_ = 0;
  Arena ring_arena_;
  Pieces ring_pieces_;

  std::array<CondSlotState, 2> cond_slots_{};

  Arena step_arena_;
  __nv_bfloat16* t_all_dev_ = nullptr;      // [steps, features] BF16
  __nv_bfloat16* tvec_all_dev_ = nullptr;   // [steps, 6*features] BF16
  __nv_bfloat16* t_slot_dev_ = nullptr;     // [features] BF16（图捕获稳定地址）
  __nv_bfloat16* tvec_slot_dev_ = nullptr;  // [6*features] BF16（图捕获稳定地址）
  int prepared_steps_ = 0;

  Arena scratch_;
  model::GraphCache<GraphKey, std::monostate, model::k_max_graph_entries, WarmShapeKey> graph_cache_;
};

}  // namespace tela::models::krea2
