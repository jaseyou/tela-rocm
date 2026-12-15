#include "plan/cache.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace tela::plan {
namespace {

constexpr double k_max_host_pin_fraction = 0.30;

std::size_t raw_kv_bytes(int reusable_rows, int heads, int head_dim) {
  return std::size_t(reusable_rows) * std::size_t(heads) *
         (2 * std::size_t(head_dim) * sizeof(std::int8_t) + 2 * sizeof(float));
}

__global__ void rel_l1_accum_kernel(const float* curr, const float* prev, std::size_t count, double* out_pair) {
  __shared__ double s_diff[256], s_ref[256];
  double d = 0.0, r = 0.0;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const double p = double(prev[i]);
    d += fabs(double(curr[i]) - p);
    r += fabs(p);
  }
  s_diff[threadIdx.x] = d;
  s_ref[threadIdx.x] = r;
  __syncthreads();
  for (int w = 128; w > 0; w >>= 1) {
    if (threadIdx.x < w) s_diff[threadIdx.x] += s_diff[threadIdx.x + w], s_ref[threadIdx.x] += s_ref[threadIdx.x + w];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out_pair, s_diff[0]), atomicAdd(out_pair + 1, s_ref[0]);
}

__global__ void forecast_x0_kernel(const float* prev, const float* prev2, float* out, std::size_t count, double w1, double w2) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = float(w1 * double(prev[i]) + w2 * double(prev2[i]));
}

}

std::size_t host_pin_budget_bytes(std::size_t current_owned_bytes) noexcept {
  const os::HostBudget b = os::probe_host_budget(true);
  if (b.total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  const std::size_t reserve = os::host_reserve_bytes(b.total_bytes);
  const std::size_t pool =
      b.avail_bytes > (std::numeric_limits<std::size_t>::max() - current_owned_bytes)
          ? std::numeric_limits<std::size_t>::max()
          : (b.avail_bytes + current_owned_bytes);
  if (pool <= reserve) return 0;
  const std::size_t raw = std::min(pool - reserve, std::size_t(double(pool) * k_max_host_pin_fraction));
  const std::size_t pin_rem =
      b.pin_free_bytes > (std::numeric_limits<std::size_t>::max() - current_owned_bytes)
          ? std::numeric_limits<std::size_t>::max()
          : (b.pin_free_bytes + current_owned_bytes);
  return std::min(raw, pin_rem);
}

void rel_l1_accum_gpu(const float* curr, const float* prev, std::size_t count, double* out_pair, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(out_pair, 0, 2 * sizeof(double), stream));
  if (count == 0) return;
  rel_l1_accum_kernel<<<std::min<unsigned>(256u, blocks_for(count, 256)), 256, 0, stream>>>(curr, prev, count, out_pair);
  CUDA_CHECK(cudaGetLastError());
}

void forecast_x0_gpu(const float* prev, const float* prev2, float* out, std::size_t count, float alpha, cudaStream_t stream) {
  if (count == 0) return;
  forecast_x0_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(prev, prev2, out, count, 1.0 + double(alpha), -double(alpha));
  CUDA_CHECK(cudaGetLastError());
}

ReuseCache::ReuseCache()
    : copy_(gpu::Stream::create(true)),
      ready_(gpu::Event::create()),
      done_(gpu::Event::create()),
      step_sync_(gpu::Event::create()),
      h_ready_(gpu::Event::create()),
      h_done_(gpu::Event::create()) {}

ReuseCache::~ReuseCache() { release(); }

void ReuseCache::release() noexcept {
  gpu::drain_teardown(copy_);
  pinned_.reset();
  blocks_ = 0;
  heads_ = 0;
  head_dim_ = 0;
  hidden_ = 0;
  slot_ = nullptr;
  copy_bytes_ = slot_bytes_ = h_bytes_ = 0;
}

std::size_t ReuseCache::slot_bytes(int reusable_rows, int heads, int head_dim) {
  return (reusable_rows > 0 && heads > 0 && head_dim > 0)
             ? round_up(raw_kv_bytes(reusable_rows, heads, head_dim), 256)
             : 0;
}

std::size_t ReuseCache::boundary_bytes(int reusable_rows, int hidden) {
  return (reusable_rows > 0 && hidden > 0)
             ? round_up(std::size_t(reusable_rows) * std::size_t(hidden) * sizeof(__nv_bfloat16), 256)
             : 0;
}

void ReuseCache::prepare(int blocks, int reusable_rows, int heads, int head_dim, int hidden, void* ring_device,
                         cudaStream_t compute) {
  if (blocks <= 0 || reusable_rows <= 0 || heads <= 0 || head_dim <= 0 || hidden <= 0) {
    blocks_ = 0;
    heads_ = 0;
    head_dim_ = 0;
    hidden_ = 0;
    slot_ = nullptr;
    return;
  }
  if (!ring_device) throw std::runtime_error("reuse cache: null device staging buffer");
  copy_bytes_ = raw_kv_bytes(reusable_rows, heads, head_dim);
  slot_bytes_ = slot_bytes(reusable_rows, heads, head_dim);
  h_bytes_ = std::size_t(reusable_rows) * std::size_t(hidden) * sizeof(__nv_bfloat16);
  const std::size_t b_bytes = boundary_bytes(reusable_rows, hidden);
  std::size_t need = std::size_t(blocks) * slot_bytes_ + b_bytes;
  const std::size_t cap = host_pin_budget_bytes(pinned_ ? pinned_->size() : 0);
  bool capped = false;
  if (need > cap) {
    const int fit = (cap > b_bytes && slot_bytes_ > 0) ? std::min(blocks, int((cap - b_bytes) / slot_bytes_)) : 0;
    log("reuse_cache", std::format("capped blocks={}/{} need_gib={:.2f} cap_gib={:.2f}", fit, blocks,
                                   double(need) / (1024.0 * 1024.0 * 1024.0), double(cap) / (1024.0 * 1024.0 * 1024.0)));
    if (fit == 0) {
      gpu::sync_setup(copy_);
      pinned_.reset();
      blocks_ = 0, heads_ = 0, head_dim_ = 0, hidden_ = 0, slot_ = nullptr, copy_bytes_ = slot_bytes_ = h_bytes_ = 0;
      return;
    }
    blocks = fit;
    need = std::size_t(blocks) * slot_bytes_ + b_bytes;
    capped = true;
  }
  if (!pinned_ || (capped ? pinned_->size() != need : pinned_->size() < need)) {
    gpu::sync_setup(copy_);
    pinned_ = try_pin(need, os::host_pin_headroom_bytes());
  }
  blocks_ = blocks;
  heads_ = heads;
  head_dim_ = head_dim;
  hidden_ = hidden;
  slot_ = static_cast<std::byte*>(ring_device);
  step_sync_.record(compute);
  step_sync_.wait_on(copy_);
}

__nv_bfloat16* ReuseCache::acquire_store(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: store block " + std::to_string(block) + " out of range");
  done_.wait_on(compute);
  return reinterpret_cast<__nv_bfloat16*>(slot_);
}

void ReuseCache::commit_store(int block, cudaStream_t compute) {
  ready_.record(compute);
  ready_.wait_on(copy_);
  CUDA_CHECK(cudaMemcpyAsync(host_slot(block), slot_, copy_bytes_, cudaMemcpyDeviceToHost, copy_));
  done_.record(copy_);
}

void ReuseCache::store_boundary(const __nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  h_ready_.record(compute);
  h_ready_.wait_on(copy_);
  CUDA_CHECK(cudaMemcpyAsync(host_h(), h_tail, h_bytes_, cudaMemcpyDeviceToHost, copy_));
  h_done_.record(copy_);
}

void ReuseCache::load_boundary(__nv_bfloat16* h_tail, cudaStream_t compute) {
  if (h_bytes_ == 0 || !h_tail) return;
  h_done_.wait_on(compute);
  CUDA_CHECK(cudaMemcpyAsync(h_tail, host_h(), h_bytes_, cudaMemcpyHostToDevice, compute));
}

void ReuseCache::issue_prefetch(int block) {
  CUDA_CHECK(cudaMemcpyAsync(slot_, host_slot(block), copy_bytes_, cudaMemcpyHostToDevice, copy_));
  done_.record(copy_);
}

void ReuseCache::begin_load_step(cudaStream_t compute) {
  if (blocks_ <= 0) return;
  step_sync_.record(compute);
  step_sync_.wait_on(copy_);
  issue_prefetch(0);
}

const __nv_bfloat16* ReuseCache::acquire_load(int block, cudaStream_t compute) {
  if (block < 0 || block >= blocks_)
    throw std::out_of_range("reuse cache: load block " + std::to_string(block) + " out of range");
  done_.wait_on(compute);
  return reinterpret_cast<const __nv_bfloat16*>(slot_);
}

void ReuseCache::release_load(int block, cudaStream_t compute, bool prefetch_next) {
  ready_.record(compute);
  if (prefetch_next && block + 1 < blocks_) {
    ready_.wait_on(copy_);
    issue_prefetch(block + 1);
  }
}

ReblockCache::ReblockCache()
    : copy_(gpu::Stream::create(true)),
      ready_(gpu::Event::create()),
      done_(gpu::Event::create()),
      d2h_done_(gpu::Event::create()) {}

ReblockCache::~ReblockCache() { release(); }

void ReblockCache::release() noexcept {
  gpu::drain_teardown(copy_);
  pinned_.reset();
  dev_stage_.release();
  blocks_ = sparse_ = heads_ = 0;
  cached_step_.clear();
  prefetched_block_ = -1;
  d2h_pending_ = false;
}

void ReblockCache::prepare(int blocks, int sparse, int heads, bool use_stage) {
  gpu::sync_setup(copy_);
  perm_bytes_ = std::size_t(heads) * sparse * sizeof(std::int32_t);
  slot_stride_ = round_up(perm_bytes_, 256);
  const std::size_t need = std::size_t(blocks) * slot_stride_;
  const std::size_t cap = host_pin_budget_bytes(pinned_ ? pinned_->size() : 0);
  if (need > cap) {
    log("reblock_cache", std::format("disabled need_gib={:.2f} cap_gib={:.2f}",
                                     double(need) / (1024.0 * 1024.0 * 1024.0), double(cap) / (1024.0 * 1024.0 * 1024.0)));
    pinned_.reset();
    dev_stage_.release();
    blocks_ = sparse_ = heads_ = 0, cached_step_.clear(), prefetched_block_ = -1, d2h_pending_ = false;
    return;
  }
  if (need > 0 && (!pinned_ || pinned_->size() < need))
    pinned_ = try_pin(need, os::host_pin_headroom_bytes());
  if (!use_stage) {
    dev_stage_.release();
  } else if (perm_bytes_ > dev_stage_.capacity()) {
    if (!dev_stage_.try_resize(perm_bytes_)) {
      perf::state().note("reblock_stage_fallback", "vram_oom; direct_h2d");
    }
  }
  blocks_ = blocks, sparse_ = sparse, heads_ = heads;
  cached_step_.assign(blocks, -1);
  prefetched_block_ = -1, d2h_pending_ = false;
}

void ReblockCache::wait_d2h(cudaStream_t compute) {
  if (d2h_pending_) {
    d2h_done_.wait_on(compute);
    d2h_pending_ = false;
  }
}

void ReblockCache::invalidate(cudaStream_t compute) {
  wait_d2h(compute);
  if (prefetched_block_ >= 0) {
    done_.wait_on(compute);
    prefetched_block_ = -1;
  }
  std::fill(cached_step_.begin(), cached_step_.end(), -1);
}

bool ReblockCache::can_reuse(int block, int step, int sparse, int heads) const {
  return sparse == sparse_ && heads == heads_ && block >= 0 && block < int(cached_step_.size()) &&
         cached_step_[block] == step - 1;
}

void ReblockCache::issue_prefetch_unlocked(int block) {
  CUDA_CHECK(cudaMemcpyAsync(dev_stage_.at(0), slot(block), perm_bytes_, cudaMemcpyHostToDevice, copy_));
  done_.record(copy_);
  prefetched_block_ = block;
}

void ReblockCache::store_async(int block, int step, const std::int32_t* dev_perm, cudaStream_t compute) {
  if (block < 0 || block >= int(cached_step_.size()) || perm_bytes_ == 0) return;
  ready_.record(compute);
  ready_.wait_on(copy_);
  CUDA_CHECK(cudaMemcpyAsync(slot(block), dev_perm, perm_bytes_, cudaMemcpyDeviceToHost, copy_));
  cached_step_[block] = step, prefetched_block_ = -1;
  d2h_done_.record(copy_);
  d2h_pending_ = true;
  if (dev_stage_.capacity() > 0 && block == blocks_ - 1 && blocks_ > 0 && cached_step_[0] == step)
    issue_prefetch_unlocked(0);
}

void ReblockCache::load_async(int block, int step, std::int32_t* dev_perm, cudaStream_t compute) {
  if (dev_stage_.capacity() > 0 && prefetched_block_ == block) {
    done_.wait_on(compute);
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, dev_stage_.at(0), perm_bytes_, cudaMemcpyDeviceToDevice, compute));
    prefetched_block_ = -1;
  } else {
    CUDA_CHECK(cudaMemcpyAsync(dev_perm, slot(block), perm_bytes_, cudaMemcpyHostToDevice, compute));
  }
  if (dev_stage_.capacity() > 0 && step >= 0 && block + 1 < blocks_ && can_reuse(block + 1, step, sparse_, heads_)) {
    ready_.record(compute);
    ready_.wait_on(copy_);
    issue_prefetch_unlocked(block + 1);
  }
}

void ReblockCache::sync() const {
  if (copy_) gpu::sync_download(copy_);
}

}
