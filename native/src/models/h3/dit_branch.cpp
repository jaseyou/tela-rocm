#include "models/h3/dit_weights_internal.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "models/h3/dit_graph.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model {
namespace {

using bf16 = __nv_bfloat16;
using linear::Format;

constexpr std::size_t k_fold_gemm_scratch_bytes = std::size_t(64) << 20;

void reset_branch_head_state(StepHead& head) noexcept {
  head.video_w = head.base_video_w;
  head.video_b = head.base_video_b;
  head.audio_w = head.base_audio_w;
  head.audio_b = head.base_audio_b;
  if (!head.basis_in_main_heap && head.kind == HeadKind::horizon_basis) {
    head.kind = head.pdd_steps > 1 ? HeadKind::pdd : HeadKind::plain;
    head.video_basis = {};
    head.audio_basis = {};
    head.default_final_step_scale = 0.5f;
    head.default_steps = 4;
  }
}

bool is_mapped_in_heap(const Heap& heap, const void* ptr, std::size_t bytes, std::size_t& out_off) noexcept {
  const std::uintptr_t base = heap.base_address();
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
  if (base == 0 || addr < base || (addr - base) + bytes > heap.used()) return false;
  out_off = static_cast<std::size_t>(addr - base);
  return true;
}

void read_base_to_host(const Heap& heap, const void* base_ptr, std::size_t bytes, void* host_dst,
                       PinnedUploader& uploader, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!base_ptr) {
    std::memset(host_dst, 0, bytes);
    return;
  }
  std::size_t heap_off = 0;
  const bool in_heap = is_mapped_in_heap(heap, base_ptr, bytes, heap_off);
  if (!in_heap || (!heap.is_parked() && heap_off + bytes <= heap.mapped())) {
    uploader.download(host_dst, base_ptr, bytes, stream);
    return;
  }
  const std::vector<Copy> copies = heap.host_copies(heap_off, bytes);
  std::vector<HostCopy> batch;
  batch.reserve(copies.size());
  auto* dst = static_cast<std::byte*>(host_dst);
  for (const Copy& c : copies) {
    const std::size_t file_off = c.file ? static_cast<std::size_t>(c.host - c.file->data()) : 0;
    batch.push_back({dst + c.offset, ByteSource{c.host, c.bytes, c.file, file_off}});
  }
  uploader.read_host_batch(batch);
}

void read_base_to_device(const Heap& heap, const void* base_ptr, std::size_t bytes, void* dev_dst,
                         std::vector<std::byte>& host_stage, PinnedUploader& uploader, cudaStream_t stream) {
  if (bytes == 0) return;
  std::size_t heap_off = 0;
  const bool in_heap = is_mapped_in_heap(heap, base_ptr, bytes, heap_off);
  if (!in_heap || (!heap.is_parked() && heap_off + bytes <= heap.mapped())) {
    CUDA_CHECK(cudaMemcpyAsync(dev_dst, base_ptr, bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }
  host_stage.resize(bytes);
  read_base_to_host(heap, base_ptr, bytes, host_stage.data(), uploader, stream);
  uploader.upload(dev_dst, host_stage.data(), bytes, stream);
  uploader.drain();
}

struct ShadowFoldScratch {
  Heap heap;
  float* values = nullptr;
  void* stage = nullptr;
  void* factors = nullptr;
  void* fold_ws = nullptr;
  std::size_t fold_ws_bytes = 0;
  std::vector<std::byte> host_stage;
};

const bf16* shadow_fold_bf16(const Heap& base_heap, const bf16* base_w, const lora::Linear& lin,
                             const lora::Stack& stack, Heap& dst_heap, ShadowFoldScratch& sc,
                             PinnedUploader& uploader, cudaStream_t stream) {
  if (!base_w || !lora::has_entries(stack, lora::Apply::branch, lin.key)) return base_w;
  const std::size_t bytes = std::size_t(lin.rows) * std::size_t(lin.cols) * sizeof(bf16);
  read_base_to_device(base_heap, base_w, bytes, sc.stage, sc.host_stage, uploader, stream);
  const linear::Weight in = detail::wrap_weight(sc.stage, Format::bf16, lin.rows, lin.cols);
  linear::dequantize_weight(Format::bf16, in, sc.values, stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(stack, lora::Apply::branch, lin.key, sc.factors, stream, &uploader);
  uploader.drain();
  if (!factors.empty())
    lora::fold(sc.values, lin.rows, lin.cols, factors, stream, sc.fold_ws, sc.fold_ws_bytes);
  void* dst = dst_heap.alloc(bytes, 256);
  linear::quantize_weight(Format::bf16, sc.values, std::nullopt,
                          detail::wrap_weight(dst, Format::bf16, lin.rows, lin.cols), stream);
  return static_cast<const bf16*>(dst);
}

const float* shadow_fold_bias(const Heap& base_heap, const float* base_b, const lora::Linear& lin,
                              const lora::Stack& stack, Heap& dst_heap, bool round_bf16,
                              PinnedUploader& uploader, cudaStream_t stream) {
  if (!lora::has_bias_entries(stack, lora::Apply::branch, lin.key)) return base_b;
  const std::size_t count = static_cast<std::size_t>(lin.rows);
  const std::size_t bytes = count * sizeof(float);
  std::vector<float> values(count, 0.f);
  if (base_b) read_base_to_host(base_heap, base_b, bytes, values.data(), uploader, stream);
  const int steps = (lin.base_rows > 0 && lin.rows > lin.base_rows) ? (lin.rows / lin.base_rows) : 1;
  const std::size_t one = static_cast<std::size_t>(lin.base_rows);
  if (steps > 1) {
    for (int k = 1; k < steps; ++k)
      for (std::size_t i = 0; i < one; ++i) values[std::size_t(k) * one + i] -= values[i];
  }
  lora::fold_bias(stack, lora::Apply::branch, lin.key, values);
  if (steps > 1) {
    for (int k = 1; k < steps; ++k)
      for (std::size_t i = 0; i < one; ++i) values[std::size_t(k) * one + i] += values[i];
  } else if (round_bf16) {
    for (float& v : values) v = __bfloat162float(__float2bfloat16_rn(v));
  }
  void* dst = dst_heap.alloc(bytes, 256);
  uploader.upload(dst, values.data(), bytes, stream);
  uploader.drain();
  return static_cast<const float*>(dst);
}

const bf16* shadow_fold_pdd_weight(const Heap& base_heap, const bf16* base_w, const lora::Linear& lin,
                                   const lora::Stack& stack, Heap& dst_heap, ShadowFoldScratch& sc,
                                   PinnedUploader& uploader, cudaStream_t stream) {
  if (!base_w || !lora::has_entries(stack, lora::Apply::branch, lin.key)) return base_w;
  const int steps = (lin.base_rows > 0 && lin.rows > lin.base_rows) ? (lin.rows / lin.base_rows) : 1;
  if (steps <= 1) return shadow_fold_bf16(base_heap, base_w, lin, stack, dst_heap, sc, uploader, stream);

  const std::size_t one_w = std::size_t(lin.base_rows) * std::size_t(lin.cols);
  const std::size_t total_w = std::size_t(steps) * one_w;
  std::vector<bf16> bank_w(total_w);
  read_base_to_host(base_heap, base_w, total_w * sizeof(bf16), bank_w.data(), uploader, stream);

  std::vector<float> raw_w(total_w);
  for (std::size_t i = 0; i < one_w; ++i) raw_w[i] = __bfloat162float(bank_w[i]);
  for (int k = 1; k < steps; ++k) {
    for (std::size_t i = 0; i < one_w; ++i)
      raw_w[std::size_t(k) * one_w + i] = __bfloat162float(bank_w[std::size_t(k) * one_w + i]) - raw_w[i];
  }
  uploader.upload(sc.values, raw_w.data(), total_w * sizeof(float), stream);
  const std::vector<lora::Factors> factors =
      lora::read_factors(stack, lora::Apply::branch, lin.key, sc.factors, stream, &uploader);
  uploader.drain();
  if (!factors.empty())
    lora::fold(sc.values, lin.rows, lin.cols, factors, stream, sc.fold_ws, sc.fold_ws_bytes);
  uploader.download(raw_w.data(), sc.values, total_w * sizeof(float), stream);

  for (int k = 0; k < steps; ++k) {
    for (std::size_t i = 0; i < one_w; ++i) {
      bank_w[std::size_t(k) * one_w + i] =
          __float2bfloat16_rn(k == 0 ? raw_w[i] : raw_w[i] + raw_w[std::size_t(k) * one_w + i]);
    }
  }
  void* dst = dst_heap.alloc(total_w * sizeof(bf16), 256);
  uploader.upload(dst, bank_w.data(), total_w * sizeof(bf16), stream);
  uploader.drain();
  return static_cast<const bf16*>(dst);
}

}

void clear_branches(Model& model, bool release_va) noexcept {
  model.graph_cache.reset();
  Weights& w = model.weights;
  w.io = w.base_io;
  reset_branch_head_state(w.head);
  w.branch_factors.clear();
  w.branch_block_offset = {};
  w.branch_block_bytes = {};
  w.branch_non_block_bytes = 0;
  for (int i = 0; i < block_count; ++i) {
    w.blocks[i].adaln = w.blocks[i].base_adaln;
    w.blocks[i].adaln_bias = w.blocks[i].base_adaln_bias;
    w.blocks[i].branch = {};
    w.block_span[i].branch_offset = {};
    w.block_span[i].branch_bytes = {};
  }
  for (RefinerBlock& blk : w.refiner) blk.branch = {};
  w.condition_branch = {};
  model.branch_resident_blocks = block_count;
  model.branch_rebase_buf.clear();
  ++w.branch_generation;
  if (release_va) model.branch_heap.release_va();
  else model.branch_heap.reset_nothrow();
}

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream) {
  gpu::DeviceGuard dev_guard(model.heap.device());
  Weights& w = model.weights;
  if (w.adaln_unpruned) reject_adaln_loras(stack, {});
  const H3Linears h3_lin = linears_for(w);

  StepHead next_head = w.head;
  reset_branch_head_state(next_head);
  const auto branch_basis = resolve_branch_basis(stack, next_head, w.has_audio);

  std::size_t max_sf_values = 0, max_sf_stage = 0, max_sf_factors = 0;
  auto scan_shadow = [&](const lora::Linear& lin) {
    const std::size_t fb = lora::factor_bytes(stack, lora::Apply::branch, lin.key);
    if (fb == 0) return;
    max_sf_values = std::max(max_sf_values, std::size_t(lin.rows) * std::size_t(lin.cols) * sizeof(float));
    max_sf_stage = std::max(max_sf_stage, std::size_t(lin.rows) * std::size_t(lin.cols) * sizeof(bf16));
    max_sf_factors = std::max(max_sf_factors, fb);
  };
  for (const lora::Linear& lin : h3_lin.block_adalns()) scan_shadow(lin);
  for (const lora::Linear& lin : h3_lin.head_io()) scan_shadow(lin);

  const auto blk_gemms = h3_lin.block_gemms();
  const auto ref_gemms = h3_lin.refiner_gemms();
  const lora::Linear& cond_lin = h3_lin.condition();
  const std::size_t kernel_count = blk_gemms.size() + ref_gemms.size() + 1;
  struct Slice { std::size_t begin = 0, count = 0; };
  std::vector<Slice> slices(kernel_count);
  std::vector<std::size_t> linear_bytes(kernel_count, 0);
  bool any_block_branch = false;
  for (std::size_t i = 0; i < blk_gemms.size(); ++i) {
    linear_bytes[i] = lora::factor_bytes(stack, lora::Apply::branch, blk_gemms[i].key);
    if (linear_bytes[i] > 0) any_block_branch = true;
  }
  for (std::size_t i = 0; i < ref_gemms.size(); ++i)
    linear_bytes[blk_gemms.size() + i] = lora::factor_bytes(stack, lora::Apply::branch, ref_gemms[i].key);
  linear_bytes[blk_gemms.size() + ref_gemms.size()] = lora::factor_bytes(stack, lora::Apply::branch, cond_lin.key);

  Heap next_heap;
  std::vector<lora::Factors> next_factors;
  HeadIoWeights next_io = w.base_io;
  std::array<const bf16*, block_count> next_adaln{};
  std::array<const float*, block_count> next_adaln_bias{};
  for (int i = 0; i < block_count; ++i) {
    next_adaln[i] = w.blocks[i].base_adaln;
    next_adaln_bias[i] = w.blocks[i].base_adaln_bias;
  }
  std::array<std::size_t, block_count> next_branch_block_offset{};
  std::array<std::size_t, block_count> next_branch_block_bytes{};
  std::array<std::array<std::size_t, 4>, block_count> next_span_offset{};
  std::array<std::array<std::size_t, 4>, block_count> next_span_bytes{};
  std::size_t next_non_block_bytes = 0;
  int next_resident_blocks = block_count;
  std::size_t total_factor_bytes = 0;
  std::size_t shadow_count = 0;

  PinnedUploader uploader("lora_branch_unpinned");
  {
    ShadowFoldScratch sc;
    if (max_sf_factors > 0) {
      sc.values = static_cast<float*>(sc.heap.alloc(max_sf_values, 256));
      sc.stage = sc.heap.alloc(max_sf_stage, 256);
      sc.factors = sc.heap.alloc(max_sf_factors, 256);
      sc.fold_ws_bytes = k_fold_gemm_scratch_bytes;
      sc.fold_ws = sc.heap.alloc(sc.fold_ws_bytes, 256);
    }

    const auto blk_adalns = h3_lin.block_adalns();
    for (int i = 0; i < block_count; ++i) {
      const lora::Linear& lin = blk_adalns[static_cast<std::size_t>(i)];
      const bf16* folded_w =
          shadow_fold_bf16(model.heap, w.blocks[i].base_adaln, lin, stack, next_heap, sc, uploader, stream);
      const float* folded_b =
          shadow_fold_bias(model.heap, w.blocks[i].base_adaln_bias, lin, stack, next_heap, true, uploader, stream);
      if (folded_w != w.blocks[i].base_adaln || folded_b != w.blocks[i].base_adaln_bias) ++shadow_count;
      next_adaln[i] = folded_w;
      next_adaln_bias[i] = folded_b;
    }

    for (const lora::Linear& lin : h3_lin.head_io()) {
      const std::string_view rel = lora::strip_prefixes(lin.key);
      if (rel == "video_patch_proj") {
        next_io.video_patch =
            shadow_fold_bf16(model.heap, w.base_io.video_patch, lin, stack, next_heap, sc, uploader, stream);
        next_io.video_patch_bias =
            shadow_fold_bias(model.heap, w.base_io.video_patch_bias, lin, stack, next_heap, false, uploader, stream);
        if (next_io.video_patch != w.base_io.video_patch || next_io.video_patch_bias != w.base_io.video_patch_bias)
          ++shadow_count;
      } else if (rel == "audio_patch_proj") {
        next_io.audio_patch =
            shadow_fold_bf16(model.heap, w.base_io.audio_patch, lin, stack, next_heap, sc, uploader, stream);
        next_io.audio_patch_bias =
            shadow_fold_bias(model.heap, w.base_io.audio_patch_bias, lin, stack, next_heap, false, uploader, stream);
        if (next_io.audio_patch != w.base_io.audio_patch || next_io.audio_patch_bias != w.base_io.audio_patch_bias)
          ++shadow_count;
      } else if (rel == "final_layer.adaln_proj.linear") {
        next_io.head_adaln =
            shadow_fold_bf16(model.heap, w.base_io.head_adaln, lin, stack, next_heap, sc, uploader, stream);
        next_io.head_adaln_bias =
            shadow_fold_bias(model.heap, w.base_io.head_adaln_bias, lin, stack, next_heap, true, uploader, stream);
        if (next_io.head_adaln != w.base_io.head_adaln || next_io.head_adaln_bias != w.base_io.head_adaln_bias)
          ++shadow_count;
      } else if (rel == "final_layer.video_out") {
        next_head.video_w =
            shadow_fold_pdd_weight(model.heap, w.head.base_video_w, lin, stack, next_heap, sc, uploader, stream);
        next_head.video_b =
            shadow_fold_bias(model.heap, w.head.base_video_b, lin, stack, next_heap, false, uploader, stream);
        if (next_head.video_w != w.head.base_video_w || next_head.video_b != w.head.base_video_b) ++shadow_count;
      } else if (rel == "final_layer.audio_out") {
        next_head.audio_w =
            shadow_fold_pdd_weight(model.heap, w.head.base_audio_w, lin, stack, next_heap, sc, uploader, stream);
        next_head.audio_b =
            shadow_fold_bias(model.heap, w.head.base_audio_b, lin, stack, next_heap, false, uploader, stream);
        if (next_head.audio_w != w.head.base_audio_w || next_head.audio_b != w.head.base_audio_b) ++shadow_count;
      }
    }

    if (max_sf_factors > 0) gpu::sync_setup(stream);
  }

  auto load_resident_kernel = [&](std::size_t idx, const lora::Linear& lin) {
    const std::size_t bytes = linear_bytes[idx];
    if (bytes == 0) return;
    void* mem = next_heap.alloc(bytes, 256);
    std::vector<lora::Factors> factors =
        lora::read_factors(stack, lora::Apply::branch, lin.key, mem, stream, &uploader);
    slices[idx] = {next_factors.size(), factors.size()};
    next_factors.insert(next_factors.end(), factors.begin(), factors.end());
    total_factor_bytes += bytes;
  };
  for (std::size_t i = 0; i < ref_gemms.size(); ++i) load_resident_kernel(blk_gemms.size() + i, ref_gemms[i]);
  load_resident_kernel(blk_gemms.size() + ref_gemms.size(), cond_lin);

  if (branch_basis && next_head.has_output_head())
    load_basis_head(*branch_basis, next_heap, w.has_audio, next_head, false, stream, &uploader);

  if (next_heap.used() > 0 || any_block_branch) {
    next_heap.align_granularity();
    next_non_block_bytes = next_heap.used();
  }

  if (any_block_branch) {
    const std::size_t gran = next_heap.ensure_granularity();
    if (gran == 0) throw std::runtime_error("model::attach_branches: branch_heap granularity is zero");
    std::array<std::size_t, block_count> aligned_branch{};
    std::size_t total_logical = next_non_block_bytes;
    for (int i = 0; i < block_count; ++i) {
      std::size_t raw = 0;
      for (int j = 0; j < 4; ++j)
        if (const std::size_t lb = linear_bytes[std::size_t(i) * 4 + j]; lb > 0) raw = round_up(raw, std::size_t(256)) + lb;
      aligned_branch[i] = round_up(raw, gran);
      total_logical += aligned_branch[i];
    }
    const std::size_t owned = model.heap.mapped() + model.arena.capacity() + next_heap.mapped();
    const std::size_t budget = vram::usable_bytes(model.heap.device(), owned, model.vram_budget);
    const std::size_t avail = vram::sat_sub(budget, model.heap.mapped() + model.arena.capacity() + next_non_block_bytes);
    const int init_resident =
        std::min(std::clamp(model.resident_blocks, 0, block_count), vram::fit_resident(avail, aligned_branch));
    for (int i = 0; i < block_count; ++i) {
      next_heap.align_granularity();
      next_branch_block_offset[i] = next_heap.used();
      if (i == init_resident && total_logical > next_non_block_bytes) next_heap.reserve_host(total_logical);
      for (int j = 0; j < 4; ++j) {
        const std::size_t k = std::size_t(i) * 4 + j, bytes = linear_bytes[k];
        if (bytes == 0) continue;
        void* ptr = (i < init_resident) ? next_heap.alloc(bytes, 256) : next_heap.alloc_unmapped(bytes, 256);
        const std::size_t off_in_heap = reinterpret_cast<std::uintptr_t>(ptr) - next_heap.base_address();
        next_span_offset[i][j] = off_in_heap - next_branch_block_offset[i];
        next_span_bytes[i][j] = bytes;
        auto factors =
            (i < init_resident)
                ? lora::read_factors(stack, lora::Apply::branch, blk_gemms[k].key, ptr, stream, &uploader)
                : lora::read_factors_host(stack, lora::Apply::branch, blk_gemms[k].key,
                                          next_heap.host_mut_at(off_in_heap), reinterpret_cast<std::uintptr_t>(ptr),
                                          &uploader);
        slices[k] = {next_factors.size(), factors.size()};
        next_factors.insert(next_factors.end(), factors.begin(), factors.end());
        total_factor_bytes += bytes;
      }
      next_branch_block_bytes[i] = next_heap.used() - next_branch_block_offset[i];
    }
    next_heap.align_granularity();
    next_resident_blocks = init_resident;
  }

  std::size_t max_blk_factors = 0;
  for (int i = 0; i < block_count; ++i) {
    std::size_t cnt = 0;
    for (int j = 0; j < 4; ++j) cnt += slices[std::size_t(i) * 4 + j].count;
    max_blk_factors = std::max(max_blk_factors, cnt);
  }
  std::vector<lora::Factors> next_rebase_buf;
  next_rebase_buf.reserve(max_blk_factors);

  uploader.drain();
  gpu::sync_setup(stream);

  model.graph_cache.reset();
  std::swap(model.branch_heap, next_heap);
  std::swap(w.branch_factors, next_factors);
  std::swap(model.branch_rebase_buf, next_rebase_buf);
  w.io = next_io;
  w.head = std::move(next_head);
  w.branch_non_block_bytes = next_non_block_bytes;
  w.branch_block_offset = next_branch_block_offset;
  w.branch_block_bytes = next_branch_block_bytes;
  model.branch_resident_blocks = next_resident_blocks;

  auto span_at = [&](std::size_t k) noexcept -> std::span<const lora::Factors> {
    if (slices[k].count == 0) return {};
    return {w.branch_factors.data() + slices[k].begin, slices[k].count};
  };
  for (int i = 0; i < block_count; ++i) {
    w.blocks[i].adaln = next_adaln[i];
    w.blocks[i].adaln_bias = next_adaln_bias[i];
    for (int j = 0; j < 4; ++j) {
      w.blocks[i].branch[j] = span_at(std::size_t(i) * 4 + j);
      w.block_span[i].branch_offset[j] = next_span_offset[i][j];
      w.block_span[i].branch_bytes[j] = next_span_bytes[i][j];
    }
  }
  for (int i = 0; i < refiner_block_count; ++i)
    for (int j = 0; j < 4; ++j)
      w.refiner[i].branch[j] = span_at(blk_gemms.size() + std::size_t(i) * 4 + j);
  w.condition_branch = span_at(blk_gemms.size() + ref_gemms.size());
  ++w.branch_generation;

  if (!w.branch_factors.empty() || shadow_count > 0) {
    log("lora_branch",
        std::format("attached {} factor pairs + {} shadow-folded linears ({:.1f} MiB, mapped={:.1f} MiB)",
                    w.branch_factors.size(), shadow_count, double(total_factor_bytes) / (1024.0 * 1024.0),
                    double(model.branch_heap.mapped()) / (1024.0 * 1024.0)));
  }
}

}
