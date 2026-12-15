#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/ring.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace tela::plan {

std::size_t host_pin_budget_bytes(std::size_t current_owned_bytes) noexcept;
void rel_l1_accum_gpu(const float* curr, const float* prev, std::size_t count, double* out_pair, cudaStream_t stream);
void forecast_x0_gpu(const float* prev, const float* prev2, float* out, std::size_t count, float alpha,
                     cudaStream_t stream);

class ReuseCache {
 public:
  ReuseCache();
  ~ReuseCache();
  ReuseCache(const ReuseCache&) = delete;
  ReuseCache& operator=(const ReuseCache&) = delete;

  static std::size_t slot_bytes(int reusable_rows, int heads, int head_dim);
  static std::size_t boundary_bytes(int reusable_rows, int hidden);

  void prepare(int blocks, int reusable_rows, int heads, int head_dim, int hidden, void* slot_device,
               cudaStream_t compute);
  void release() noexcept;

  __nv_bfloat16* acquire_store(int block, cudaStream_t compute);
  void commit_store(int block, cudaStream_t compute);

  void store_boundary(const __nv_bfloat16* h_tail, cudaStream_t compute);
  void load_boundary(__nv_bfloat16* h_tail, cudaStream_t compute);

  void begin_load_step(cudaStream_t compute);
  const __nv_bfloat16* acquire_load(int block, cudaStream_t compute);
  void release_load(int block, cudaStream_t compute, bool prefetch_next = true);

  std::size_t host_bytes() const { return pinned_ ? pinned_->size() : 0; }
  cudaStream_t copy_stream() const { return copy_.get(); }
  std::size_t copy_bytes() const { return copy_bytes_; }
  int heads() const noexcept { return heads_; }
  int head_dim() const noexcept { return head_dim_; }
  int hidden() const noexcept { return hidden_; }

 private:
  std::unique_ptr<Pinned> pinned_;
  gpu::Stream copy_;
  gpu::Event ready_;
  gpu::Event done_;
  gpu::Event step_sync_;
  gpu::Event h_ready_;
  gpu::Event h_done_;
  std::byte* slot_ = nullptr;
  int blocks_ = 0;
  int heads_ = 0;
  int head_dim_ = 0;
  int hidden_ = 0;
  std::size_t slot_bytes_ = 0, copy_bytes_ = 0, h_bytes_ = 0;

  std::byte* host_slot(int block) const { return pinned_->data() + std::size_t(block) * slot_bytes_; }
  std::byte* host_h() const { return pinned_->data() + std::size_t(blocks_) * slot_bytes_; }
  void issue_prefetch(int block);
};

class ReblockCache {
 public:
  ReblockCache();
  ~ReblockCache();
  ReblockCache(const ReblockCache&) = delete;
  ReblockCache& operator=(const ReblockCache&) = delete;

  void prepare(int blocks, int sparse, int heads, bool use_stage = true);
  void wait_d2h(cudaStream_t compute);
  void invalidate(cudaStream_t compute);
  bool can_reuse(int block, int step, int sparse, int heads) const;
  void store_async(int block, int step, const std::int32_t* dev_perm, cudaStream_t compute);
  void load_async(int block, int step, std::int32_t* dev_perm, cudaStream_t compute);
  std::size_t host_bytes() const noexcept { return pinned_ ? pinned_->size() : 0; }
  void sync() const;
  void release() noexcept;

 private:
  void* slot(int block) const { return pinned_->data() + std::size_t(block) * slot_stride_; }
  void issue_prefetch_unlocked(int block);

  std::unique_ptr<Pinned> pinned_;
  std::vector<int> cached_step_;
  Arena dev_stage_;
  gpu::Stream copy_;
  gpu::Event ready_;
  gpu::Event done_;
  gpu::Event d2h_done_;
  std::size_t perm_bytes_ = 0, slot_stride_ = 0;
  int blocks_ = 0, sparse_ = 0, heads_ = 0;
  int prefetched_block_ = -1;
  bool d2h_pending_ = false;
};

}
