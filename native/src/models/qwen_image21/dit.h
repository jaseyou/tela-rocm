#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"
#include "models/common/graph.h"
#include "models/common/quantize.h"
#include "models/qwen_image21/config.h"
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
#include <utility>
#include <vector>

namespace tela::models::qwen_image21 {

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

  std::size_t norm_q = 0;
  std::size_t norm_k = 0;

  LinearSlot qkv{};      // 融合 [to_q; to_k; to_v], [3*D, D]
  LinearSlot to_out{};   // [D, D]
  LinearSlot gate_up{};  // [2*MLP, D]
  LinearSlot mlp_out{};  // [D, MLP]
};

struct FixedWeights {
  const __nv_bfloat16* txt_norm = nullptr;  // ZeroCenteredRMSNorm weight [context_in_dim]

  nn::Linear txt_in_1{};
  nn::Linear txt_in_2{};
  nn::Linear img_in{};
  nn::Linear time_l1{};
  nn::Linear time_l2{};
  nn::Linear modulation{};  // [4*D, D]
  nn::Linear norm_out{};    // [D, D]
  nn::Linear proj_out{};    // [out_channels, D]
};

struct SegmentSpec {
  int start = 0;
  int end = 0;
  bool causal = false;
};

struct RefLatentInput {
  const float* latent_chw_host = nullptr;  // [64, h, w] 归一化潜空间
  int h = 0;
  int w = 0;
};

struct CondSpec {
  const __nv_bfloat16* text_hidden_host = nullptr;  // [l_text, context_in_dim]
  int l_text = 0;
  std::span<const RefLatentInput> refs{};
  std::span<const int> image_slots{};
  int target_h = 0;
  int target_w = 0;
  bool use_prefix_cache = true;
};

struct WarmShapeKey {
  int device = 0;
  int prefix_len = 0;
  int target_len = 0;
  int num_layers = 0;
  int inner_dim = 0;
  int num_heads = 0;
  int mlp_hidden = 0;
  int linear_chunk_rows = 0;
  linear::Format format = linear::Format::bf16;
  bool use_prefix_cache = true;

  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  WarmShapeKey shape{};
  std::uint64_t weights_hash = 0;
  std::uint64_t lora_generation = 0;
  std::uintptr_t z_ptr = 0;
  std::uintptr_t v_ptr = 0;
  std::uintptr_t prefix_kv_ptr = 0;
  std::uintptr_t target_cos_ptr = 0;
  std::uintptr_t target_sin_ptr = 0;
  std::uintptr_t mod_slot_ptr = 0;
  std::uintptr_t final_scale_slot_ptr = 0;
  std::uintptr_t scratch_ptr = 0;
  std::size_t scratch_bytes = 0;
  cudaStream_t stream = nullptr;

  bool operator==(const GraphKey&) const = default;
};

// 每个条件槽（slot 0 = cond，slot 1 = 可选 CFG uncond）的独立前缀状态与缓存。
struct CondSlotState {
  Arena arena;
  __nv_bfloat16* prefix_kv_dev = nullptr;  // 若开启前缀缓存：[num_layers, 2, prefix_len, D]
  __nv_bfloat16* prefix_h_dev = nullptr;   // 若关闭前缀缓存：[prefix_len, D]（供整序列验证）
  float* prefix_cos_dev = nullptr;
  float* prefix_sin_dev = nullptr;
  float* target_cos_dev = nullptr;
  float* target_sin_dev = nullptr;
  std::vector<SegmentSpec> prefix_segments;
  int prefix_len = 0;
  int target_h = 0;
  int target_w = 0;
  bool use_prefix_cache = true;
  bool ready = false;
};

class QwenImage21Dit {
 public:
  QwenImage21Dit() noexcept = default;
  ~QwenImage21Dit() noexcept;
  QwenImage21Dit(const QwenImage21Dit&) = delete;
  QwenImage21Dit& operator=(const QwenImage21Dit&) = delete;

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

  // 准备指定条件槽（slot_idx = 0 或 1），若启用前缀缓存则一次性前向填满 32 层 prefix KV。
  void prepare_conditioning(int slot_idx, const CondSpec& spec, cudaStream_t stream);
  // 预计算所有采样步的共享调制向量 [steps, 4*D] 与 norm_out 缩放 [steps, D]，以及 t=0 前缀调制 [4*D]。
  void prepare_timesteps(std::span<const float> sigmas_t, cudaStream_t stream);

  // 执行单步预测：z_chw_f32_dev [64, H, W] -> v_chw_f32_dev [64, H, W]
  void evaluate_step(int slot_idx, int step_idx, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                     plan::CudaGraph graph_mode, cudaStream_t stream,
                     void (*on_block)(void* ctx, int block, int total) = nullptr, void* on_block_ctx = nullptr);

  void clear_graph_cache() noexcept { graph_cache_.clear(); }
  std::size_t graph_cache_size() const noexcept { return graph_cache_.entries.size(); }

 private:
  void ensure_restored(cudaStream_t stream);
  void refresh_weights_hash() noexcept;
  void compute_t0_mod(cudaStream_t stream);

  void run_target_cached_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                              bool all_resident, void (*on_block)(void* ctx, int block, int total), void* on_block_ctx);
  void run_full_uncached_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev, float* v_chw_f32_dev,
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
  float* mod_all_dev_ = nullptr;           // [steps, 4*D] FP32
  __nv_bfloat16* final_scale_all_dev_ = nullptr;  // [steps, D] BF16
  float* mod_t0_dev_ = nullptr;            // [4*D] FP32（t=0 调制，供前缀使用）
  float* mod_slot_dev_ = nullptr;          // [4*D] FP32（图捕获稳定指针）
  __nv_bfloat16* final_scale_slot_dev_ = nullptr;  // [D] BF16（图捕获稳定指针）
  int prepared_steps_ = 0;

  Arena scratch_;
  model::GraphCache<GraphKey, std::monostate, model::k_max_graph_entries, WarmShapeKey> graph_cache_;
};

}  // namespace tela::models::qwen_image21
