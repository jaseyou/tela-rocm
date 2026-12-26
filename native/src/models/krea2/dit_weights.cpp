#include "models/krea2/dit.h"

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
#include "models/krea2/lora_policy.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::krea2 {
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
  return arch.prefix + "blocks." + std::to_string(idx) + ".";
}

std::vector<lora::Linear> build_lora_linears(const ArchConfig& arch) {
  std::vector<lora::Linear> out;
  out.reserve(static_cast<std::size_t>(arch.layers) * 4u + 32u);
  auto add = [&](std::string key, int rows, int cols) {
    out.push_back(lora::Linear{std::move(key), rows, cols, rows, lora::BranchKind::kernel, false});
  };
  add("first", arch.features, arch.patch_channels());
  add("tmlp.0", arch.features, arch.tdim);
  add("tmlp.2", arch.features, arch.features);
  add("tproj.1", 6 * arch.features, arch.features);
  add("txtmlp.1", arch.features, arch.txtdim);
  add("txtmlp.3", arch.features, arch.features);
  add("last.linear", arch.patch_channels(), arch.features);
  add("txtfusion.projector", 1, arch.txtlayers);

  for (const char* sub : {"layerwise_blocks", "refiner_blocks"}) {
    for (int i = 0; i < 2; ++i) {
      const std::string p = std::string("txtfusion.") + sub + "." + std::to_string(i) + ".";
      add(p + "attn.qkvg", 4 * arch.txtdim, arch.txtdim);
      add(p + "attn.wo", arch.txtdim, arch.txtdim);
      add(p + "mlp.gate_up", 2 * arch.txtmlpdim, arch.txtdim);
      add(p + "mlp.down", arch.txtdim, arch.txtmlpdim);
    }
  }

  for (int i = 0; i < arch.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add(p + "attn.qkvg", arch.qkvg_rows(), arch.features);
    add(p + "attn.wo", arch.features, arch.features);
    add(p + "mlp.gate_up", 2 * arch.mlpdim, arch.features);
    add(p + "mlp.down", arch.features, arch.mlpdim);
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
  const TensorView& tv = quant::require_tensor(st, w_key, "krea2");
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  if (tv.dtype == Dtype::i8) {
    quant::verify_convrot_256(st, stem, cols);
    std::vector<float> scales(static_cast<std::size_t>(rows));
    quant::read_int8_row_scales(st, stem, rows, scales.data());
    auto* codes_dev = reinterpret_cast<std::int8_t*>(raw_tmp);
    auto* scales_dev = reinterpret_cast<float*>(raw_tmp + round_up(elems, k_align));
    std::vector<std::int8_t> codes_host(elems);
    quant::read_tensor_bytes(st, w_key, codes_host.data(), elems, "krea2 dit");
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
                             const lora::Stack* stack, const std::string& lora_key, bool also_fold_branch,
                             std::byte* dst_codes_dev, float* dst_scale_dev, FoldScratch& fs, cudaStream_t stream) {
  const std::size_t total_elems = std::size_t(total_rows) * std::size_t(cols);
  const bool has_fold = stack && lora::has_entries(*stack, lora::Apply::fold, lora_key);
  const bool has_br = also_fold_branch && stack && lora::has_entries(*stack, lora::Apply::branch, lora_key);
  const std::size_t fbytes = (has_fold ? lora::factor_bytes(*stack, lora::Apply::fold, lora_key) : 0) +
                             (has_br ? lora::factor_bytes(*stack, lora::Apply::branch, lora_key) : 0);
  fs.ensure(total_elems, fbytes);

  std::size_t row_off = 0;
  for (std::size_t p = 0; p < part_stems.size(); ++p) {
    load_tensor_to_f32_dev(st, part_stems[p], part_rows[p], cols, fs.w_f32 + row_off * std::size_t(cols), fs.raw, stream);
    row_off += static_cast<std::size_t>(part_rows[p]);
  }
  auto apply_kind = [&](lora::Apply mode) {
    if (!stack || !lora::has_entries(*stack, mode, lora_key)) return;
    const std::size_t bytes = lora::factor_bytes(*stack, mode, lora_key);
    Arena fac_arena;
    fac_arena.resize(bytes);
    const std::vector<lora::Factors> factors = lora::read_factors(*stack, mode, lora_key, fac_arena.at(0), stream);
    gpu::StreamSyncGuard sg(stream);
    lora::fold(fs.w_f32, total_rows, cols, factors, stream, fs.fold_ws, fs.fold_ws_bytes);
  };
  if (has_fold) apply_kind(lora::Apply::fold);
  if (has_br) apply_kind(lora::Apply::branch);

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
      stems = {bp + "attn.wq", bp + "attn.wk", bp + "attn.wv", bp + "attn.gate"};
      rows = {arch.q_dim(), arch.kv_dim(), arch.kv_dim(), arch.features};
      lora_key = base_lora + "attn.qkvg";
      break;
    case 1:
      stems = {bp + "attn.wo"};
      rows = {arch.features};
      lora_key = base_lora + "attn.wo";
      break;
    case 2:
      stems = {bp + "mlp.gate", bp + "mlp.up"};
      rows = {arch.mlpdim, arch.mlpdim};
      lora_key = base_lora + "mlp.gate_up";
      break;
    case 3:
    default:
      stems = {bp + "mlp.down"};
      rows = {arch.features};
      lora_key = base_lora + "mlp.down";
      break;
  }
}

const LinearSlot& block_slot_by_idx(const BlockLayout& blk, int which) noexcept {
  switch (which) {
    case 0: return blk.qkvg;
    case 1: return blk.wo;
    case 2: return blk.gate_up;
    default: return blk.down;
  }
}

void layout_block(const Safetensors& st, const ArchConfig& arch, int blk_idx, linear::Format target_format,
                  BlockLayout& out) {
  const std::string bp = block_prefix(arch, blk_idx);
  const std::size_t mod_bytes = std::size_t(6) * std::size_t(arch.features) * sizeof(__nv_bfloat16);
  const std::size_t norm_bytes = std::size_t(arch.features) * sizeof(float);
  const std::size_t qk_bytes = std::size_t(arch.headdim) * sizeof(float);

  std::size_t cur = 0;
  out.mod_lin = quant::advance_offset(cur, mod_bytes, k_align);
  out.prenorm_scale = quant::advance_offset(cur, norm_bytes, k_align);
  out.postnorm_scale = quant::advance_offset(cur, norm_bytes, k_align);
  out.qnorm_scale = quant::advance_offset(cur, qk_bytes, k_align);
  out.knorm_scale = quant::advance_offset(cur, qk_bytes, k_align);

  const linear::Format qkvg_fmt = slot_format_for(st, bp + "attn.wq.weight", target_format, true);
  const linear::Format wo_fmt = slot_format_for(st, bp + "attn.wo.weight", target_format, true);
  const linear::Format gu_fmt = slot_format_for(st, bp + "mlp.gate.weight", target_format, true);
  const linear::Format down_fmt = slot_format_for(st, bp + "mlp.down.weight", target_format, true);

  layout_linear_slot(cur, arch.qkvg_rows(), arch.features, qkvg_fmt, out.qkvg);
  layout_linear_slot(cur, arch.features, arch.features, wo_fmt, out.wo);
  layout_linear_slot(cur, 2 * arch.mlpdim, arch.features, gu_fmt, out.gate_up);
  layout_linear_slot(cur, arch.features, arch.mlpdim, down_fmt, out.down);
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
  // 估算 1024x1024（4096 img tokens + 文本）在 6144 维下安全留白
  return (std::size_t(arch.features) * 4352u * 20u) + (std::size_t(768) << 20);
}

}  // namespace

void Krea2Dit::refresh_weights_hash() noexcept {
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

void Krea2Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, linear::Format target_format,
                    std::span<const lora::File> lora_files, std::size_t vram_budget_bytes,
                    const std::filesystem::path& spill_dir, cudaStream_t stream) {
  TELA_CHECK(st_owner != nullptr, "krea2 dit: null safetensors");
  gpu::DeviceGuard dg(device_);
  release_vram();

  bool committed = false;
  struct Guard {
    Krea2Dit* self;
    bool& ok;
    ~Guard() noexcept {
      if (!ok) self->release_vram();
    }
  } rollback{this, committed};

  arch_ = arch;
  format_ = target_format;
  const Safetensors& st = *st_owner;
  const std::string& pfx = arch_.prefix;

  // 解析 LoRA（同时兼容 Diffusers 风格如 krea2_retroanime/krea2_softwatercolor 与原生风格 krea2_style_reference）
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
      if (lin.key == "txtfusion.projector") continue;  // projector 为 [1, 12]，直接在加载期折叠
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

  // 1. 布局全部固定权重（含 first/tmlp/tproj/txtmlp/last 与 4 层 txtfusion，均保持原 BF16 精度零损失）
  struct FixedMatSpec {
    std::vector<std::string> stems;
    std::vector<int> part_rows;
    std::string bias_key;  // 为空则无 bias
    std::string lora_key;
    int rows = 0;
    int cols = 0;
    LinearSlot slot{};
    std::size_t bias_off = 0;
    nn::Linear* target = nullptr;
  };
  std::vector<FixedMatSpec> fixed_mats;
  auto add_mat = [&](std::vector<std::string> stems, std::vector<int> part_rows, std::string bias_key,
                     std::string lora_key, int rows, int cols, nn::Linear* target) {
    fixed_mats.push_back(FixedMatSpec{std::move(stems), std::move(part_rows), std::move(bias_key), std::move(lora_key),
                                      rows, cols, {}, 0, target});
  };

  add_mat({pfx + "first"}, {arch_.features}, pfx + "first.bias", "first", arch_.features, arch_.patch_channels(),
          &fixed_.first);
  add_mat({pfx + "tmlp.0"}, {arch_.features}, pfx + "tmlp.0.bias", "tmlp.0", arch_.features, arch_.tdim,
          &fixed_.tmlp_0);
  add_mat({pfx + "tmlp.2"}, {arch_.features}, pfx + "tmlp.2.bias", "tmlp.2", arch_.features, arch_.features,
          &fixed_.tmlp_2);
  add_mat({pfx + "tproj.1"}, {6 * arch_.features}, pfx + "tproj.1.bias", "tproj.1", 6 * arch_.features, arch_.features,
          &fixed_.tproj_1);
  add_mat({pfx + "txtmlp.1"}, {arch_.features}, pfx + "txtmlp.1.bias", "txtmlp.1", arch_.features, arch_.txtdim,
          &fixed_.txtmlp_1);
  add_mat({pfx + "txtmlp.3"}, {arch_.features}, pfx + "txtmlp.3.bias", "txtmlp.3", arch_.features, arch_.features,
          &fixed_.txtmlp_3);
  add_mat({pfx + "last.linear"}, {arch_.patch_channels()}, pfx + "last.linear.bias", "last.linear",
          arch_.patch_channels(), arch_.features, &fixed_.last_linear);

  struct TfNormOffsets {
    std::string bp;
    std::size_t prenorm = 0;
    std::size_t postnorm = 0;
    std::size_t qnorm = 0;
    std::size_t knorm = 0;
    TextFusionBlockWeights* dst = nullptr;
  };
  std::vector<TfNormOffsets> tf_norms;
  auto register_tf = [&](const char* sub, std::array<TextFusionBlockWeights, 2>& arr) {
    for (int i = 0; i < 2; ++i) {
      const std::string bp = pfx + "txtfusion." + sub + "." + std::to_string(i) + ".";
      const std::string lk = std::string("txtfusion.") + sub + "." + std::to_string(i) + ".";
      tf_norms.push_back({bp, 0, 0, 0, 0, &arr[static_cast<std::size_t>(i)]});
      const int td = arch_.txtdim;
      const int md = arch_.txtmlpdim;
      add_mat({bp + "attn.wq", bp + "attn.wk", bp + "attn.wv", bp + "attn.gate"}, {td, td, td, td}, "", lk + "attn.qkvg",
              4 * td, td, &arr[static_cast<std::size_t>(i)].qkvg);
      add_mat({bp + "attn.wo"}, {td}, "", lk + "attn.wo", td, td, &arr[static_cast<std::size_t>(i)].wo);
      add_mat({bp + "mlp.gate", bp + "mlp.up"}, {md, md}, "", lk + "mlp.gate_up", 2 * md, td,
              &arr[static_cast<std::size_t>(i)].gate_up);
      add_mat({bp + "mlp.down"}, {td}, "", lk + "mlp.down", td, md, &arr[static_cast<std::size_t>(i)].down);
    }
  };
  register_tf("layerwise_blocks", fixed_.layerwise_blocks);
  register_tf("refiner_blocks", fixed_.refiner_blocks);

  std::size_t fixed_cur = 0;
  const std::size_t txtmlp_norm_off = quant::advance_offset(fixed_cur, std::size_t(arch_.txtdim) * sizeof(float), k_align);
  const std::size_t last_norm_off = quant::advance_offset(fixed_cur, std::size_t(arch_.features) * sizeof(float), k_align);
  const std::size_t last_mod_off =
      quant::advance_offset(fixed_cur, std::size_t(2) * std::size_t(arch_.features) * sizeof(__nv_bfloat16), k_align);
  const std::size_t proj_w_off =
      quant::advance_offset(fixed_cur, std::size_t(arch_.txtlayers) * sizeof(__nv_bfloat16), k_align);

  for (auto& tn : tf_norms) {
    tn.prenorm = quant::advance_offset(fixed_cur, std::size_t(arch_.txtdim) * sizeof(float), k_align);
    tn.postnorm = quant::advance_offset(fixed_cur, std::size_t(arch_.txtdim) * sizeof(float), k_align);
    tn.qnorm = quant::advance_offset(fixed_cur, std::size_t(arch_.headdim) * sizeof(float), k_align);
    tn.knorm = quant::advance_offset(fixed_cur, std::size_t(arch_.headdim) * sizeof(float), k_align);
  }
  for (auto& fm : fixed_mats) {
    const linear::Format fmt = slot_format_for(st, fm.stems[0] + ".weight", linear::Format::bf16, false);
    layout_linear_slot(fixed_cur, fm.rows, fm.cols, fmt, fm.slot);
    fm.slot.branch = find_branch(fm.lora_key);
    if (!fm.bias_key.empty() && st.has(fm.bias_key)) {
      fm.bias_off = quant::advance_offset(fixed_cur, std::size_t(fm.rows) * sizeof(__nv_bfloat16), k_align);
    }
  }

  fixed_arena_.resize(round_up(fixed_cur, k_align));
  auto* const fbase = reinterpret_cast<std::byte*>(fixed_arena_.at(0));

  fixed_.txtmlp_norm = reinterpret_cast<const float*>(fbase + txtmlp_norm_off);
  fixed_.last_norm = reinterpret_cast<const float*>(fbase + last_norm_off);
  fixed_.last_mod_lin = reinterpret_cast<const __nv_bfloat16*>(fbase + last_mod_off);
  fixed_.projector_w = reinterpret_cast<const __nv_bfloat16*>(fbase + proj_w_off);

  for (auto& tn : tf_norms) {
    tn.dst->prenorm_scale = reinterpret_cast<const float*>(fbase + tn.prenorm);
    tn.dst->postnorm_scale = reinterpret_cast<const float*>(fbase + tn.postnorm);
    tn.dst->qnorm_scale = reinterpret_cast<const float*>(fbase + tn.qnorm);
    tn.dst->knorm_scale = reinterpret_cast<const float*>(fbase + tn.knorm);
  }
  for (auto& fm : fixed_mats) {
    nn::Linear l{};
    l.format = fm.slot.format;
    l.w.codes = fbase + fm.slot.codes_off;
    l.w.scale = (fm.slot.format == linear::Format::int8) ? reinterpret_cast<float*>(fbase + fm.slot.scale_off) : nullptr;
    l.w.bias = (fm.bias_off != 0) ? reinterpret_cast<const __nv_bfloat16*>(fbase + fm.bias_off) : nullptr;
    l.w.rows = fm.rows;
    l.w.cols = fm.cols;
    l.branch = fm.slot.branch;
    *fm.target = l;
  }

  FoldScratch fold_scratch;
  std::vector<const FixedMatSpec*> folded_fixed;
  const bool proj_has_lora = stack_ptr && (lora::has_entries(*stack_ptr, lora::Apply::fold, "txtfusion.projector") ||
                                           lora::has_entries(*stack_ptr, lora::Apply::branch, "txtfusion.projector"));
  {
    PinnedUploader uploader("krea2_fixed_upload");
    quant::StagedSmall small;
    std::vector<DevCopy> copies;
    std::vector<quant::F16Range> fixed_f16;

    read_into(st, pfx + "txtmlp.0.scale",
              reinterpret_cast<float*>(small.alloc_patch(fbase + txtmlp_norm_off, std::size_t(arch_.txtdim) * sizeof(float))),
              std::size_t(arch_.txtdim));
    read_into(st, pfx + "last.norm.scale",
              reinterpret_cast<float*>(small.alloc_patch(fbase + last_norm_off, std::size_t(arch_.features) * sizeof(float))),
              std::size_t(arch_.features));
    read_into(st, pfx + "last.modulation.lin",
              reinterpret_cast<__nv_bfloat16*>(
                  small.alloc_patch(fbase + last_mod_off, std::size_t(2) * arch_.features * sizeof(__nv_bfloat16))),
              std::size_t(2) * arch_.features);
    if (!proj_has_lora) {
      read_into(st, pfx + "txtfusion.projector.weight",
                reinterpret_cast<__nv_bfloat16*>(
                    small.alloc_patch(fbase + proj_w_off, std::size_t(arch_.txtlayers) * sizeof(__nv_bfloat16))),
                std::size_t(arch_.txtlayers));
    }

    for (const auto& tn : tf_norms) {
      read_into(st, tn.bp + "prenorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(fbase + tn.prenorm, std::size_t(arch_.txtdim) * sizeof(float))),
                std::size_t(arch_.txtdim));
      read_into(st, tn.bp + "postnorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(fbase + tn.postnorm, std::size_t(arch_.txtdim) * sizeof(float))),
                std::size_t(arch_.txtdim));
      read_into(st, tn.bp + "attn.qknorm.qnorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(fbase + tn.qnorm, std::size_t(arch_.headdim) * sizeof(float))),
                std::size_t(arch_.headdim));
      read_into(st, tn.bp + "attn.qknorm.knorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(fbase + tn.knorm, std::size_t(arch_.headdim) * sizeof(float))),
                std::size_t(arch_.headdim));
    }

    for (const auto& fm : fixed_mats) {
      if (fm.bias_off != 0) {
        read_into(st, fm.bias_key,
                  reinterpret_cast<__nv_bfloat16*>(
                      small.alloc_patch(fbase + fm.bias_off, std::size_t(fm.rows) * sizeof(__nv_bfloat16))),
                  std::size_t(fm.rows));
      }
      if (stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, fm.lora_key)) {
        folded_fixed.push_back(&fm);
      } else {
        const std::size_t w_elem = (fm.slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < fm.stems.size(); ++p) {
          quant::queue_matrix_resident(st, fm.stems[p], fm.part_rows[p], fm.cols, fm.slot.format, fbase,
                                       fm.slot.codes_off + r_off * std::size_t(fm.cols) * w_elem,
                                       fm.slot.scale_off + r_off * sizeof(float), small, copies, fixed_f16, "krea2 fixed");
          r_off += static_cast<std::size_t>(fm.part_rows[p]);
        }
      }
    }
    small.append_copies(copies);
    uploader.upload_batch(copies, stream);
    if (!fixed_f16.empty()) quant::cast_f16_ranges(fixed_f16, fbase, stream);
  }

  if (proj_has_lora || !folded_fixed.empty()) {
    gpu::StreamSyncGuard sg(stream);
    if (proj_has_lora) {
      const std::string stems[1] = {pfx + "txtfusion.projector"};
      const int rows[1] = {1};
      write_folded_matrix_dev(st, stems, rows, 1, arch_.txtlayers, linear::Format::bf16, stack_ptr,
                              "txtfusion.projector", true, fbase + proj_w_off, nullptr, fold_scratch, stream);
    }
    for (const FixedMatSpec* fm : folded_fixed) {
      write_folded_matrix_dev(st, fm->stems, fm->part_rows, fm->rows, fm->cols, fm->slot.format, stack_ptr,
                              fm->lora_key, false, fbase + fm->slot.codes_off,
                              (fm->slot.format == linear::Format::int8)
                                  ? reinterpret_cast<float*>(fbase + fm->slot.scale_off)
                                  : nullptr,
                              fold_scratch, stream);
    }
  }

  // 2. 布局 28 层 SingleStreamBlock（常驻 + 流式 Ring 计划）
  blocks_.resize(static_cast<std::size_t>(arch_.layers));
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.layers));
  std::size_t max_blk_bytes = 0;
  for (int i = 0; i < arch_.layers; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    layout_block(st, arch_, i, target_format, blk);
    const std::string base_lora = "blocks." + std::to_string(i) + ".";
    blk.qkvg.branch = find_branch(base_lora + "attn.qkvg");
    blk.wo.branch = find_branch(base_lora + "attn.wo");
    blk.gate_up.branch = find_branch(base_lora + "mlp.gate_up");
    blk.down.branch = find_branch(base_lora + "mlp.down");
    blk_bytes_list[static_cast<std::size_t>(i)] = blk.bytes;
    max_blk_bytes = std::max(max_blk_bytes, blk.bytes);
  }

  const std::size_t usable = vram::usable_bytes(device_, 0, vram_budget_bytes,
                                                            fixed_weight_bytes() + estimate_workspace_bytes(arch_));
  const vram::RingPlan rplan = vram::pick_ring_plan(usable, blk_bytes_list, max_blk_bytes, 24.0, 2.5);
  resident_blocks_ = std::clamp(rplan.resident_layers, 0, arch_.layers);
  ring_slots_ = (resident_blocks_ < arch_.layers) ? std::max(2, rplan.ring_slots) : 0;

  heap_.set_spill_dir(spill_dir);
  const std::size_t gran = heap_.ensure_granularity();
  std::size_t total_heap = 0;
  for (int i = 0; i < arch_.layers; ++i) {
    total_heap += round_up(blocks_[static_cast<std::size_t>(i)].bytes, gran);
  }
  heap_.reserve(total_heap);
  if (resident_blocks_ < arch_.layers) heap_.reserve_host(total_heap);

  bool any_otf = false;
  std::size_t max_raw_bytes = 0;
  std::vector<std::string> stems;
  std::vector<int> part_rows;
  std::string lkey;
  for (int i = 0; i < arch_.layers; ++i) {
    if (block_needs_gpu_build(st, arch_, i, blocks_[static_cast<std::size_t>(i)], stack_ptr)) {
      any_otf = true;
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

  quant::OnTheFlyInt8Stage otf_stage("krea2_otf_int8");
  if (any_otf) {
    otf_stage.init(max_raw_bytes, resident_blocks_ < arch_.layers ? max_blk_bytes : 0);
  }

  std::size_t unmapped_total = 0;
  for (int i = resident_blocks_; i < arch_.layers; ++i) unmapped_total += blk_bytes_list[static_cast<std::size_t>(i)];
  const bool spill_tail = (unmapped_total > 0) && os::prefers_nvme_spill(unmapped_total);

  PinnedUploader resident_uploader("krea2_resident_upload");
  const std::size_t mod_elems = std::size_t(6) * std::size_t(arch_.features);
  const std::size_t norm_elems = static_cast<std::size_t>(arch_.features);
  const std::size_t qk_elems = static_cast<std::size_t>(arch_.headdim);

  for (int i = 0; i < arch_.layers; ++i) {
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

    auto stage_block_scalars = [&](std::byte* dst_dev, quant::StagedSmall& small) {
      read_into(st, bp + "mod.lin",
                reinterpret_cast<__nv_bfloat16*>(small.alloc_patch(dst_dev + blk.mod_lin, mod_elems * sizeof(__nv_bfloat16))),
                mod_elems);
      read_into(st, bp + "prenorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(dst_dev + blk.prenorm_scale, norm_elems * sizeof(float))),
                norm_elems);
      read_into(st, bp + "postnorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(dst_dev + blk.postnorm_scale, norm_elems * sizeof(float))),
                norm_elems);
      read_into(st, bp + "attn.qknorm.qnorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(dst_dev + blk.qnorm_scale, qk_elems * sizeof(float))),
                qk_elems);
      read_into(st, bp + "attn.qknorm.knorm.scale",
                reinterpret_cast<float*>(small.alloc_patch(dst_dev + blk.knorm_scale, qk_elems * sizeof(float))),
                qk_elems);
    };

    if (gpu_build) {
      std::byte* const dst_dev = is_resident ? reinterpret_cast<std::byte*>(ptr) : otf_stage.blk_dev();
      quant::StagedSmall small;
      stage_block_scalars(dst_dev, small);
      std::vector<DevCopy> sc;
      small.append_copies(sc);
      if (!sc.empty()) otf_stage.upload_batch(sc, stream);

      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const bool has_fold = stack_ptr && lora::has_entries(*stack_ptr, lora::Apply::fold, lkey);
        if (has_fold) {
          write_folded_matrix_dev(st, stems, part_rows, slot.rows, slot.cols, slot.format, stack_ptr, lkey, false,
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
                                           slot.scale_off + r_off * sizeof(float), ms, mc, blk.f16_ranges, "krea2 dit");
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
                                         mc, blk.f16_ranges, "krea2 dit");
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
      stage_block_scalars(dst_dev, small);
      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::queue_matrix_resident(st, stems[p], part_rows[p], slot.cols, slot.format, dst_dev,
                                       slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                       slot.scale_off + r_off * sizeof(float), small, copies, blk.f16_ranges, "krea2 dit");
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
      read_into(st, bp + "mod.lin",
                reinterpret_cast<__nv_bfloat16*>(
                    heap_.host_mut_at(blk.heap_offset + blk.mod_lin, mod_elems * sizeof(__nv_bfloat16))),
                mod_elems);
      read_into(st, bp + "prenorm.scale",
                reinterpret_cast<float*>(heap_.host_mut_at(blk.heap_offset + blk.prenorm_scale, norm_elems * sizeof(float))),
                norm_elems);
      read_into(st, bp + "postnorm.scale",
                reinterpret_cast<float*>(heap_.host_mut_at(blk.heap_offset + blk.postnorm_scale, norm_elems * sizeof(float))),
                norm_elems);
      read_into(st, bp + "attn.qknorm.qnorm.scale",
                reinterpret_cast<float*>(heap_.host_mut_at(blk.heap_offset + blk.qnorm_scale, qk_elems * sizeof(float))),
                qk_elems);
      read_into(st, bp + "attn.qknorm.knorm.scale",
                reinterpret_cast<float*>(heap_.host_mut_at(blk.heap_offset + blk.knorm_scale, qk_elems * sizeof(float))),
                qk_elems);
      for (int m = 0; m < 4; ++m) {
        block_matrix_parts(arch_, bp, m, stems, part_rows, lkey);
        const LinearSlot& slot = block_slot_by_idx(blk, m);
        const std::size_t w_elem = (slot.format == linear::Format::int8) ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
        std::size_t r_off = 0;
        for (std::size_t p = 0; p < stems.size(); ++p) {
          quant::populate_matrix_unmapped(st_owner, stems[p], part_rows[p], slot.cols, slot.format, heap_,
                                          blk.heap_offset, slot.codes_off + r_off * std::size_t(slot.cols) * w_elem,
                                          slot.scale_off + r_off * sizeof(float), blk.f16_ranges, "krea2 dit");
          r_off += static_cast<std::size_t>(part_rows[p]);
        }
      }
    }
  }

  {
    gpu::StreamSyncGuard sg(stream);
    if (any_otf) otf_stage.finish(stream);
  }

  if (resident_blocks_ < arch_.layers) {
    heap_.pin_host_tail(blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset);
    quant::build_block_ring_pieces(heap_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  }

  loaded_ = true;
  refresh_weights_hash();
  committed = true;
}

void Krea2Dit::set_resident(int new_resident, cudaStream_t stream, int ring_slots) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  const int target = std::clamp(new_resident, 0, arch_.layers);
  const std::size_t keep_bytes =
      (target >= arch_.layers) ? heap_.used() : blocks_[static_cast<std::size_t>(target)].heap_offset;
  heap_.set_resident(keep_bytes, stream, target < arch_.layers ? HostPin::tail : HostPin::unpinned);
  for (int i = 0; i < target; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      quant::cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset, stream);
      blk.f16_ranges.clear();
    }
  }
  resident_blocks_ = target;
  if (resident_blocks_ < arch_.layers) {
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

void Krea2Dit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  std::vector<std::size_t> blk_bytes_list(static_cast<std::size_t>(arch_.layers));
  std::size_t max_blk = 0;
  for (int i = 0; i < arch_.layers; ++i) {
    blk_bytes_list[static_cast<std::size_t>(i)] = blocks_[static_cast<std::size_t>(i)].bytes;
    max_blk = std::max(max_blk, blk_bytes_list[static_cast<std::size_t>(i)]);
  }
  const std::size_t usable = vram::usable_bytes(device_, heap_.mapped() + ring_arena_.capacity(),
                                                            vram_budget_bytes,
                                                            fixed_weight_bytes() + estimate_workspace_bytes(arch_));
  const vram::RingPlan rplan = vram::pick_ring_plan(usable, blk_bytes_list, max_blk, 24.0, 2.5);
  set_resident(rplan.resident_layers, stream, rplan.ring_slots);
}

}  // namespace tela::models::krea2
