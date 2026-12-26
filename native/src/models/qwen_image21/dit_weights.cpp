#include "models/qwen_image21/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/common/quantize.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/common/codec_retain.h"
#include "models/qwen_image21/lora_policy.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

constexpr std::size_t k_align = 256;

bool is_i8_tensor(const Safetensors& st, const std::string& weight_key) {
  return st.has(weight_key) && st.at(weight_key).dtype == Dtype::i8;
}

linear::Format slot_format_for(const Safetensors& st, const std::string& first_w_key, linear::Format target_format,
                               bool allow_otf_int8) {
  if (is_i8_tensor(st, first_w_key)) return linear::Format::int8;
  if (allow_otf_int8 && target_format == linear::Format::int8) return linear::Format::int8;
  return linear::Format::bf16;
}

void layout_linear_slot(std::size_t& cur, int rows, int cols, linear::Format fmt, LinearSlot& out) {
  out.rows = rows;
  out.cols = cols;
  out.format = fmt;
  const std::size_t w_elem = (fmt == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.codes_off = quant::advance_offset(cur, std::size_t(rows) * std::size_t(cols) * w_elem, k_align);
  out.scale_off = (fmt == linear::Format::int8) ? quant::advance_offset(cur, std::size_t(rows) * sizeof(float), k_align) : 0;
}

std::string block_prefix(const ArchConfig& arch, int idx) {
  return arch.prefix + "transformer_blocks." + std::to_string(idx) + ".";
}

std::vector<lora::Linear> build_lora_linears(const ArchConfig& arch) {
  std::vector<lora::Linear> out;
  out.reserve(static_cast<std::size_t>(arch.num_layers) * 4u + 8u);
  auto add = [&](std::string key, int rows, int cols) {
    out.push_back(lora::Linear{std::move(key), rows, cols, rows, lora::BranchKind::kernel, false});
  };
  add("txt_in.in_layer", arch.inner_dim, arch.context_in_dim);
  add("txt_in.out_layer", arch.inner_dim, arch.inner_dim);
  add("img_in", arch.inner_dim, arch.in_channels);
  add("time_text_embed.timestep_embedder.linear_1", arch.inner_dim, 256);
  add("time_text_embed.timestep_embedder.linear_2", arch.inner_dim, arch.inner_dim);
  add("modulation.1", 4 * arch.inner_dim, arch.inner_dim);
  add("norm_out.linear", arch.inner_dim, arch.inner_dim);
  add("proj_out", arch.out_channels, arch.inner_dim);
  for (int i = 0; i < arch.num_layers; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    add(p + "attn.qkv", 3 * arch.inner_dim, arch.inner_dim);
    add(p + "attn.to_out.0", arch.inner_dim, arch.inner_dim);
    add(p + "img_mlp.gate_up", 2 * arch.mlp_hidden, arch.inner_dim);
    add(p + "img_mlp.out", arch.inner_dim, arch.mlp_hidden);
  }
  return out;
}

struct FoldScratch {
  Arena dev;
  float* w_f32 = nullptr;
  std::byte* raw = nullptr;
  std::byte* fold_ws = nullptr;
  std::size_t fold_ws_bytes = 0;
  std::size_t max_elems = 0;

  void ensure(std::size_t elems, std::size_t factor_bytes) {
    const std::size_t ws = std::max<std::size_t>(factor_bytes + (std::size_t(32) << 20), std::size_t(64) << 20);
    if (elems <= max_elems && ws <= fold_ws_bytes && dev.capacity() > 0) return;
    max_elems = std::max(max_elems, elems);
    fold_ws_bytes = std::max(fold_ws_bytes, ws);
    Bump m{};
    (void)m.alloc<float>(max_elems);
    (void)m.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    (void)m.alloc<std::byte>(fold_ws_bytes);
    dev.resize(m.bytes());
    Bump b = Bump::over(dev.at(0), dev.capacity());
    w_f32 = b.alloc<float>(max_elems);
    raw = b.alloc<std::byte>(max_elems * sizeof(__nv_bfloat16) + 1024 * sizeof(float));
    fold_ws = b.alloc<std::byte>(fold_ws_bytes);
  }
};

void load_tensor_to_f32_dev(const Safetensors& st, const std::string& stem, int rows, int cols, float* dst_f32,
                            std::byte* raw_tmp, cudaStream_t stream) {
  const std::string w_key = stem + ".weight";
  const TensorView& tv = quant::require_tensor(st, w_key, "qwen_image21");
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  if (tv.dtype == Dtype::i8) {
    quant::verify_convrot_256(st, stem, cols);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, stem, rows, scales.data());
    auto* codes_dev = reinterpret_cast<std::int8_t*>(raw_tmp);
    auto* scales_dev = reinterpret_cast<float*>(raw_tmp + round_up(elems, k_align));
    std::vector<std::int8_t> codes_host(elems);
    quant::read_tensor_bytes(st, w_key, codes_host.data(), elems, "qwen_image21 dit");
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(codes_dev, codes_host.data(), elems, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scales_dev, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    linear::Weight w{};
    w.codes = codes_dev;
    w.scale = scales_dev;
    w.rows = rows;
    w.cols = cols;
    linear::int8::dequantize_weight(w, dst_f32, stream);
  } else {
    std::vector<float> host_f32(elems);
    read_into(st, w_key, host_f32.data(), elems);
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(dst_f32, host_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
}

void write_folded_matrix_dev(const Safetensors& st, std::span<const std::string> part_stems,
                             std::span<const int> part_rows, int total_rows, int cols, linear::Format dst_fmt,
                             const lora::Stack* stack, const std::string& lora_key, std::byte* dst_codes_dev,
                             float* dst_scale_dev, FoldScratch& fs, cudaStream_t stream) {
  const std::size_t total_elems = std::size_t(total_rows) * std::size_t(cols);
  const bool has_fold = stack && lora::has_entries(*stack, lora::Apply::fold, lora_key);
  const std::size_t fbytes = has_fold ? lora::factor_bytes(*stack, lora::Apply::fold, lora_key) : 0;
  fs.ensure(total_elems, fbytes);

  std::size_t row_off = 0;
  for (std::size_t p = 0; p < part_stems.size(); ++p) {
    load_tensor_to_f32_dev(st, part_stems[p], part_rows[p], cols, fs.w_f32 + row_off * std::size_t(cols), fs.raw, stream);
    row_off += static_cast<std::size_t>(part_rows[p]);
  }
  if (has_fold) {
    Arena fac_arena;
    fac_arena.resize(fbytes);
    const std::vector<lora::Factors> factors = lora::read_factors(*stack, lora::Apply::fold, lora_key, fac_arena.at(0), stream);
    gpu::StreamSyncGuard sg(stream);
    lora::fold(fs.w_f32, total_rows, cols, factors, stream, fs.fold_ws, fs.fold_ws_bytes);
  }

  if (dst_fmt == linear::Format::int8) {
    linear::Weight w{};
    w.codes = dst_codes_dev;
    w.scale = dst_scale_dev;
    w.rows = total_rows;
    w.cols = cols;
    linear::int8::quantize_weight(fs.w_f32, std::nullopt, w, stream);
  } else {
    norm::f32_to_bf16(fs.w_f32, reinterpret_cast<__nv_bfloat16*>(dst_codes_dev), total_elems, stream);
  }
}

void block_matrix_parts(const ArchConfig& arch, const std::string& bp, int which, std::vector<std::string>& stems,
                        std::vector<int>& rows, std::string& lora_key) {
  stems.clear();
  rows.clear();
  const std::string base_lora = bp.substr(arch.prefix.size());
  switch (which) {
    case 0:
      stems = {bp + "attn.to_q", bp + "attn.to_k", bp + "attn.to_v"};
      rows = {arch.inner_dim, arch.inner_dim, arch.inner_dim};
      lora_key = base_lora + "attn.qkv";
      break;
    case 1:
      stems = {bp + "attn.to_out.0"};
      rows = {arch.inner_dim};
      lora_key = base_lora + "attn.to_out.0";
      break;
    case 2:
      if (arch.fused_mlp) {
        stems = {bp + "img_mlp.gate_up"};
        rows = {2 * arch.mlp_hidden};
      } else {
        stems = {bp + "img_mlp.gate_layer", bp + "img_mlp.proj"};
        rows = {arch.mlp_hidden, arch.mlp_hidden};
      }
      lora_key = base_lora + "img_mlp.gate_up";
      break;
    case 3:
    default:
      stems = {bp + "img_mlp.out"};
      rows = {arch.inner_dim};
      lora_key = base_lora + "img_mlp.out";
      break;
  }
}

const LinearSlot& block_slot_by_idx(const BlockLayout& blk, int which) noexcept {
  switch (which) {
    case 0: return blk.qkv;
    case 1: return blk.to_out;
    case 2: return blk.gate_up;
    default: return blk.mlp_out;
  }
}

void layout_block(const Safetensors& st, const ArchConfig& arch, int blk_idx, linear::Format target_format,
                  BlockLayout& out) {
  const std::string bp = block_prefix(arch, blk_idx);
  const std::size_t hd_bf16 = std::size_t(arch.head_dim) * sizeof(__nv_bfloat16);

  std::size_t cur = 0;
  out.norm_q = quant::advance_offset(cur, hd_bf16, k_align);
  out.norm_k = quant::advance_offset(cur, hd_bf16, k_align);

  const linear::Format qkv_fmt = slot_format_for(st, bp + "attn.to_q.weight", target_format, true);
  const linear::Format o_fmt = slot_format_for(st, bp + "attn.to_out.0.weight", target_format, true);
  const std::string gu_key = arch.fused_mlp ? (bp + "img_mlp.gate_up.weight") : (bp + "img_mlp.gate_layer.weight");
  const linear::Format gu_fmt = slot_format_for(st, gu_key, target_format, true);
  const linear::Format mo_fmt = slot_format_for(st, bp + "img_mlp.out.weight", target_format, true);

  layout_linear_slot(cur, 3 * arch.inner_dim, arch.inner_dim, qkv_fmt, out.qkv);
  layout_linear_slot(cur, arch.inner_dim, arch.inner_dim, o_fmt, out.to_out);
  layout_linear_slot(cur, 2 * arch.mlp_hidden, arch.inner_dim, gu_fmt, out.gate_up);
  layout_linear_slot(cur, arch.inner_dim, arch.mlp_hidden, mo_fmt, out.mlp_out);
  out.bytes = round_up(cur, k_align);
}

bool block_needs_gpu_build(const Safetensors& st, const ArchConfig& arch, int blk_idx, const BlockLayout& blk,
                           const lora::Stack* stack) {
  const std::string bp = block_prefix(arch, blk_idx);
  std::vector<std::string> stems;
  std::vector<int> rows;
  std::string lkey;
  for (int m = 0; m < 4; ++m) {
    block_matrix_parts(arch, bp, m, stems, rows, lkey);
    const LinearSlot& slot = block_slot_by_idx(blk, m);
    if (stack && lora::has_entries(*stack, lora::Apply::fold, lkey)) return true;
    for (const std::string& s : stems) {
      const bool src_i8 = is_i8_tensor(st, s + ".weight");
      if (slot.format == linear::Format::int8 && !src_i8) return true;
      if (slot.format == linear::Format::bf16 && src_i8) return true;
    }
  }
  return false;
}

std::size_t estimate_workspace_bytes(const ArchConfig& arch) noexcept {
  // 估算 1024x1024 采样（4096 target tokens）与 prefix cache 的安全留白
  return (std::size_t(arch.inner_dim) * 4096u * 24u) + (std::size_t(768) << 20);
}

}  // namespace

void QwenImage21Dit::refresh_weights_hash() noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  mix(reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)));
  mix(reinterpret_cast<std::uintptr_t>(branch_arena_.at(0)));
  mix(reinterpret_cast<std::uintptr_t>(heap_.base()));
  mix(static_cast<std::uint64_t>(resident_blocks_));
  mix(static_cast<std::uint64_t>(format_));
  mix(lora_generation_);
  weights_hash_ = h;
}

void QwenImage21Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch,
                          linear::Format target_format, std::span<const lora::File> lora_files,
                          std::size_t vram_budget_bytes, const std::filesystem::path& spill_dir, cudaStream_t stream) {
  TELA_CHECK(st_owner != nullptr, "qwen_image21 dit: null safetensors");
  gpu::DeviceGuard dg(device_);
  release_vram();

  bool committed = false;
  struct Guard {
    QwenImage21Dit* self;
    bool& ok;
    ~Guard() noexcept {
      if (!ok) self->release_vram();
    }
  } rollback{this, committed};

  arch_ = arch;
  format_ = target_format;
  const Safetensors& st = *st_owner;
  const std::string& pfx = arch_.prefix;

  // 解析 LoRA（支持 fold + branch，含 qwen_image_2.1_lightning_4step.safetensors）
  std::optional<lora::Stack> stack_opt;
  if (!lora_files.empty()) {
    const std::vector<lora::Linear> linears = build_lora_linears(arch_);
    stack_opt = lora::open(lora_files, linears, lora_policy(arch_));
    ++lora_generation_;
  }
  const lora::Stack* stack_ptr = stack_opt ? &(*stack_opt) : nullptr;

  std::vector<std::string> branch_keys;
  if (stack_ptr) {
    const std::vector<lora::Linear> linears = build_lora_linears(arch_);
    std::size_t total_branch_bytes = 0;
    for (const lora::Linear& lin : linears) {
      if (lora::has_entries(*stack_ptr, lora::Apply::branch, lin.key)) {
        total_branch_bytes = round_up(total_branch_bytes, k_align);
        total_branch_bytes += lora::factor_bytes(*stack_ptr, lora::Apply::branch, lin.key);
        branch_keys.push_back(lin.key);
      }
    }
    if (total_branch_bytes > 0) {
      branch_arena_.resize(round_up(total_branch_bytes, k_align));
      branch_tables_.clear();
      branch_tables_.reserve(branch_keys.size());
      std::size_t off = 0;
      for (const std::string& key : branch_keys) {
        off = round_up(off, k_align);
        const std::size_t bytes = lora::factor_bytes(*stack_ptr, lora::Apply::branch, key);
        branch_tables_.push_back(lora::read_factors(*stack_ptr, lora::Apply::branch, key, branch_arena_.at(off), stream));
        off += bytes;
      }
    }
  }
  auto find_branch = [&](std::string_view k) -> std::span<const lora::Factors> {
    for (std::size_t i = 0; i < branch_keys.size(); ++i) {
      if (branch_keys[i] == k) return branch_tables_[i];
    }
    return {};
  };

  // 布局固定权重（保持原 checkpoint 精度，不额外做 OTF 量化，确保首末层与调制层零精度损失）
  struct FixedLinearSpec {
    std::string stem;
    std::string lora_key;
    int rows = 0;
    int cols = 0;
    LinearSlot slot{};
    nn::Linear* target = nullptr;
  };
  std::vector<FixedLinearSpec> fixed_specs = {
      {pfx + "txt_in.in_layer", "txt_in.in_layer", arch_.inner_dim, arch_.context_in_dim, {}, &fixed_.txt_in_1},
      {pfx + "txt_in.out_layer", "txt_in.out_layer", arch_.inner_dim, arch_.inner_dim, {}, &fixed_.txt_in_2},
      {pfx + "img_in", "img_in", arch_.inner_dim, arch_.in_channels, {}, &fixed_.img_in},
      {pfx + "time_text_embed.timestep_embedder.linear_1", "time_text_embed.timestep_embedder.linear_1",
       arch_.inner_dim, 256, {}, &fixed_.time_l1},
      {pfx + "time_text_embed.timestep_embedder.linear_2", "time_text_embed.timestep_embedder.linear_2",
       arch_.inner_dim, arch_.inner_dim, {}, &fixed_.time_l2},
      {pfx + "modulation.1", "modulation.1", 4 * arch_.inner_dim, arch_.inner_dim, {}, &fixed_.modulation},
      {pfx + "norm_out.linear", "norm_out.linear", arch_.inner_dim, arch_.inner_dim, {}, &fixed_.norm_out},
      {pfx + "proj_out", "proj_out", arch_.out_channels, arch_.inner_dim, {}, &fixed_.proj_out},
  };

  std::size_t fixed_cur = 0;
  const std::size_t txt_norm_off =
      quant::advance_offset(fixed_cur, std::size_t(arch_.context_in_dim) * sizeof(__nv_bfloat16), k_align);
  for (auto& fl : fixed_specs) {
    const linear::Format fmt = slot_format_for(st, fl.stem + ".weight", linear::Format::bf16, false);
    layout_linear_slot(fixed_cur, fl.rows, fl.cols, fmt, fl.slot);
    fl.slot.branch = find_branch(fl.lora_key);
  }
  fixed_arena_.resize(round_up(fixed_cur, k_align));
  auto* const fbase = reinterpret_cast<std::byte*>(fixed_arena_.at(0));

  fixed_.txt_norm = reinterpret_cast<const __nv_bfloat16*>(fbase + txt_norm_off);
  for (auto& fl : fixed_specs) {
    nn::Linear l{};
    l.format = fl.slot.format;
    l.w.codes = fbase + fl.slot.codes_off;
    l.w.scale = (fl.slot.format == linear::Format::int8) ? reinterpret_cast<float*>(fbase + fl.slot.scale_off) : nullptr;
    l.w.bias = nullptr;
    l.w.rows = fl.rows;
    l.w.cols = fl.cols;
    l.branch = fl.slot.branch;
    *fl.target = l;
  }

  FoldScratch fold_scratch;
  std::vector<const FixedLinearSpec*> folded_fixed;
  {
    PinnedUploader uploader("qwen_image21_fixed_upload");
    quant::StagedSmall small;
    std::vector<DevCopy> copies;
    std::vector<quant::F16Range> fixed_f16;
    read_into(st, pfx + "txt_in.text_norm.weight",
              reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(
                  fbase + txt_norm_off, std::size_t(arch_.context_in_dim) * sizeof(__nv_bfloat16))),
              std::size_t(arch_.context_in_dim));
    for (const auto& fl : fixed_specs) {
      if (stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, fl.lora_key)) {
        folded_fixed.push_back(&fl);
      } else {
        quant::queue_matrix_resident(st, fl.stem, fl.rows, fl.cols, fl.slot.format, fbase, fl.slot.codes_off,
                                     fl.slot.scale_off, small, copies, fixed_f16, "qwen_image21 fixed");
      }
    }
    small.append_copies(copies);
    uploader.upload_batch(copies, stream);
    if (!fixed_f16.empty()) quant::cast_f16_ranges(fixed_f16, fbase, stream);
  }
  if (!folded_fixed.empty()) {
    gpu::StreamSyncGuard sg(stream);
    for (const FixedLinearSpec* fl : folded_fixed) {
      const std::string stems[1] = {fl->stem};
      const int rows[1] = {fl->rows};
      write_folded_matrix_dev(st, stems, rows, fl->rows, fl->cols, fl->slot.format, stack_ptr, fl->lora_key,
                              fbase + fl->slot.codes_off,
                              (fl->slot.format == linear::Format::int8)
                                  ? reinterpret_cast<float*>(fbase + fl->slot.scale_off)
                                  : nullptr,
                              fold_scratch, stream);
    }
  }

  // 布局 32 层 Transformer blocks
  blocks_.resize(static_cast<std::size_t>(arch_.num_layers));
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.num_layers));
  std::size_t max_blk_bytes = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    layout_block(st, arch_, i, target_format, blk);
    const std::string base_lora = "transformer_blocks." + std::to_string(i) + ".";
    blk.qkv.branch = find_branch(base_lora + "attn.qkv");
    blk.to_out.branch = find_branch(base_lora + "attn.to_out.0");
    blk.gate_up.branch = find_branch(base_lora + "img_mlp.gate_up");
    blk.mlp_out.branch = find_branch(base_lora + "img_mlp.out");
    blk_bytes_list[static_cast<std::size_t>(i)] = blk.bytes;
    max_blk_bytes = std::max(max_blk_bytes, blk.bytes);
  }

  const std::size_t usable = vram::usable_bytes(device_, 0, vram_budget_bytes,
                                                            fixed_weight_bytes() + estimate_workspace_bytes(arch_));
  const vram::RingPlan rplan = vram::pick_ring_plan(usable, blk_bytes_list, max_blk_bytes, 24.0, 2.5);
  resident_blocks_ = std::clamp(rplan.resident_layers, 0, arch_.num_layers);
  ring_slots_ = (resident_blocks_ < arch_.num_layers) ? std::max(2, rplan.ring_slots) : 0;

  heap_.set_spill_dir(spill_dir);
  const std::size_t gran = heap_.ensure_granularity();
  std::size_t total_heap = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    total_heap += round_up(blocks_[static_cast<std::size_t>(i)].bytes, gran);
  }
  heap_.reserve(total_heap);
  if (resident_blocks_ < arch_.num_layers) heap_.reserve_host(total_heap);

  bool any_otf_no_fold = false;
  std::size_t max_raw_bytes = 0;
  std::vector<std::string> stems;
  std::vector<int> part_rows;
  std::string lkey;
  for (int i = 0; i < arch_.num_layers; ++i) {
    if (block_needs_gpu_build(st, arch_, i, blocks_[static_cast<std::size_t>(i)], stack_ptr)) {
      any_otf_no_fold = true;
      const std::string bp = block_prefix(arch_, i);
      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        for (const std::string& s : stems) {
          const std::string wk = s + ".weight";
          if (st.has(wk)) max_raw_bytes = std::max(max_raw_bytes, st.at(wk).bytes);
        }
      }
    }
  }

  quant::OnTheFlyInt8Stage otf_stage("qwen_image21_otf_int8");
  if (any_otf_no_fold) {
    otf_stage.init(max_raw_bytes, resident_blocks_ < arch_.num_layers ? max_blk_bytes : 0);
  }

  std::size_t unmapped_total = 0;
  for (int i = resident_blocks_; i < arch_.num_layers; ++i) unmapped_total += blk_bytes_list[static_cast<std::size_t>(i)];
  const bool spill_tail = (unmapped_total > 0) && os::prefers_nvme_spill(unmapped_total);

  PinnedUploader resident_uploader("qwen_image21_resident_upload");
  for (int i = 0; i < arch_.num_layers; ++i) {
    throw_if_cancelled(cancel_flag_);
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    const bool is_resident = (i < resident_blocks_);
    const std::string bp = block_prefix(arch_, i);
    const bool gpu_build = block_needs_gpu_build(st, arch_, i, blk, stack_ptr);

    if (is_resident) {
      const std::size_t chunk = round_up(blk.bytes, gran);
      heap_.grow(heap_.used() + chunk, chunk);
    }
    void* ptr = is_resident ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
    blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::byte*>(ptr) - reinterpret_cast<std::byte*>(heap_.base()));
    heap_.align_granularity();

    if (gpu_build) {
      std::byte* const dst_dev = is_resident ? reinterpret_cast<std::byte*>(ptr) : otf_stage.blk_dev();
      quant::StagedSmall small;
      const std::size_t hd = static_cast<std::size_t>(arch_.head_dim);
      read_into(st, bp + "attn.norm_q.weight",
                reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + blk.norm_q, hd * sizeof(__nv_bfloat16))), hd);
      read_into(st, bp + "attn.norm_k.weight",
                reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + blk.norm_k, hd * sizeof(__nv_bfloat16))), hd);
      std::vector<DevCopy> sc;
      small.append_copies(sc);
      if (!sc.empty()) otf_stage.upload_batch(sc, stream);

      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const bool has_fold = stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, lkey);
        if (has_fold) {
          write_folded_matrix_dev(st, stems, part_rows, slot.rows, slot.cols, slot.format, stack_ptr, lkey,
                                  dst_dev + slot.codes_off,
                                  (slot.format == linear::Format::int8)
                                      ? reinterpret_cast<float*>(dst_dev + slot.scale_off)
                                      : nullptr,
                                  fold_scratch, stream);
        } else if (slot.format == linear::Format::int8) {
          std::size_t r_off = 0;
          for (std::size_t p = 0; p < stems.size(); ++p) {
            const int pr = part_rows[p];
            if (is_i8_tensor(st, stems[p] + ".weight")) {
              quant::StagedSmall ms;
              std::vector<DevCopy> mc;
              quant::queue_matrix_resident(st, stems[p], pr, slot.cols, linear::Format::int8, dst_dev,
                                           slot.codes_off + r_off * std::size_t(slot.cols),
                                           slot.scale_off + r_off * sizeof(float), ms, mc, blk.f16_ranges,
                                           "qwen_image21 dit");
              ms.append_copies(mc);
              otf_stage.upload_batch(mc, stream);
            } else {
              otf_stage.quantize_matrix(st, stems[p] + ".weight", pr, slot.cols,
                                        dst_dev + slot.codes_off + r_off * std::size_t(slot.cols),
                                        reinterpret_cast<float*>(dst_dev + slot.scale_off) + r_off, stream);
            }
            r_off += static_cast<std::size_t>(pr);
          }
        } else {
          quant::StagedSmall ms;
          std::vector<DevCopy> mc;
          std::size_t r_off = 0;
          for (std::size_t p = 0; p < stems.size(); ++p) {
            quant::queue_matrix_resident(st, stems[p], part_rows[p], slot.cols, linear::Format::bf16, dst_dev,
                                         slot.codes_off + r_off * std::size_t(slot.cols) * sizeof(__nv_bfloat16), 0, ms,
                                         mc, blk.f16_ranges, "qwen_image21 dit");
            r_off += static_cast<std::size_t>(part_rows[p]);
          }
          ms.append_copies(mc);
          otf_stage.upload_batch(mc, stream);
          if (!blk.f16_ranges.empty()) {
            quant::cast_f16_ranges(blk.f16_ranges, dst_dev, stream);
            blk.f16_ranges.clear();
          }
        }
      }
      if (!is_resident) {
        if (spill_tail) {
          heap_.spill_device_range(blk.heap_offset, blk.bytes, dst_dev, stream);
        } else {
          std::byte* host_dst = heap_.host_mut_at(blk.heap_offset, blk.bytes);
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(host_dst, dst_dev, blk.bytes, cudaMemcpyDeviceToHost, stream));
        }
      }
    } else if (is_resident) {
      std::byte* const dst_dev = reinterpret_cast<std::byte*>(ptr);
      quant::StagedSmall small;
      std::vector<DevCopy> copies;
      const std::size_t hd = static_cast<std::size_t>(arch_.head_dim);
      read_into(st, bp + "attn.norm_q.weight",
                reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + blk.norm_q, hd * sizeof(__nv_bfloat16))), hd);
      read_into(st, bp + "attn.norm_k.weight",
                reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + blk.norm_k, hd * sizeof(__nv_bfloat16))), hd);
      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::queue_matrix_resident(st, stems[p], part_rows[p], slot.cols, slot.format, dst_dev,
                                       slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                       slot.scale_off + r_off * sizeof(float), small, copies, blk.f16_ranges,
                                       "qwen_image21 dit");
          r_off += static_cast<std::size_t>(part_rows[p]);
        }
      }
      small.append_copies(copies);
      resident_uploader.upload_batch(copies, stream);
      if (!blk.f16_ranges.empty()) {
        quant::cast_f16_ranges(blk.f16_ranges, dst_dev, stream);
        blk.f16_ranges.clear();
      }
    } else {
      const std::size_t hd = static_cast<std::size_t>(arch_.head_dim);
      const std::size_t hd_bytes = hd * sizeof(__nv_bfloat16);
      read_into(st, bp + "attn.norm_q.weight",
                reinterpret_cast<__nv_bfloat16*>(heap_.host_mut_at(blk.heap_offset + blk.norm_q, hd_bytes)), hd);
      read_into(st, bp + "attn.norm_k.weight",
                reinterpret_cast<__nv_bfloat16*>(heap_.host_mut_at(blk.heap_offset + blk.norm_k, hd_bytes)), hd);
      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::populate_matrix_unmapped(st_owner, stems[p], part_rows[p], slot.cols, slot.format, heap_,
                                          blk.heap_offset, slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                          slot.scale_off + r_off * sizeof(float), blk.f16_ranges, "qwen_image21 dit");
          r_off += static_cast<std::size_t>(part_rows[p]);
        }
      }
    }
  }

  {
    gpu::StreamSyncGuard sg(stream);
    if (any_otf_no_fold) otf_stage.finish(stream);
  }

  if (resident_blocks_ < arch_.num_layers) {
    heap_.pin_host_tail(blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset);
    quant::build_block_ring_pieces(heap_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  }

  loaded_ = true;
  refresh_weights_hash();
  committed = true;
}

void QwenImage21Dit::set_resident(int new_resident, cudaStream_t stream, int ring_slots) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  const int target = std::clamp(new_resident, 0, arch_.num_layers);
  const std::size_t keep_bytes =
      (target >= arch_.num_layers) ? heap_.used() : blocks_[static_cast<std::size_t>(target)].heap_offset;
  heap_.set_resident(keep_bytes, stream, target < arch_.num_layers ? HostPin::tail : HostPin::unpinned);
  for (int i = 0; i < target; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      quant::cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset, stream);
      blk.f16_ranges.clear();
    }
  }
  resident_blocks_ = target;
  if (resident_blocks_ < arch_.num_layers) {
    ring_slots_ = std::max(1, ring_slots);
    heap_.pin_host_tail(blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset);
    quant::build_block_ring_pieces(heap_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  } else {
    ring_slots_ = 0;
    ring_pieces_ = {};
    ring_arena_.release();
  }
  refresh_weights_hash();
}

void QwenImage21Dit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.num_layers));
  std::size_t max_blk = 0;
  for (int i = 0; i < arch_.num_layers; ++i) {
    blk_bytes_list[static_cast<std::size_t>(i)] = blocks_[static_cast<std::size_t>(i)].bytes;
    max_blk = std::max(max_blk, blk_bytes_list[static_cast<std::size_t>(i)]);
  }
  const std::size_t usable = vram::usable_bytes(device_, heap_.mapped() + ring_arena_.capacity(),
                                                            vram_budget_bytes,
                                                            fixed_weight_bytes() + estimate_workspace_bytes(arch_));
  const vram::RingPlan rplan = vram::pick_ring_plan(usable, blk_bytes_list, max_blk, 24.0, 2.5);
  set_resident(rplan.resident_layers, stream, rplan.ring_slots);
}

}  // namespace tela::models::qwen_image21
