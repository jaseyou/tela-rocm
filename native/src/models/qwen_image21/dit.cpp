#include "models/qwen_image21/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/attn_d128.h"
#include "models/qwen_image21/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tela::models::qwen_image21 {
namespace {

constexpr int k_int8_chunk_rows = 32768;
constexpr int k_bf16_chunk_rows = 8192;

int linear_chunk_rows(linear::Format fmt) noexcept {
  return (fmt == linear::Format::int8) ? k_int8_chunk_rows : k_bf16_chunk_rows;
}

nn::Linear bind_slot(const std::byte* base, const LinearSlot& slot, int chunk_rows) noexcept {
  nn::Linear l{};
  l.format = slot.format;
  l.w.codes = const_cast<std::byte*>(base + slot.codes_off);
  l.w.scale = (slot.format == linear::Format::int8)
                  ? const_cast<float*>(reinterpret_cast<const float*>(base + slot.scale_off))
                  : nullptr;
  l.w.bias = nullptr;
  l.w.rows = slot.rows;
  l.w.cols = slot.cols;
  l.branch = slot.branch;
  l.chunk_rows = chunk_rows;
  return l;
}

// 1:1 复刻 comfy.ldm.flux.layers.timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0)
void build_timestep_embedding_256(float t_val, __nv_bfloat16* out_256) {
  // pipeline rounds t*1000 and t to bf16: t = ((timesteps * 1000).to(bf16) / 1000).to(bf16)
  const float t_1000_bf16 = __bfloat162float(__float2bfloat16_rn(t_val * 1000.0f));
  const float t_rounded = __bfloat162float(__float2bfloat16_rn(t_1000_bf16 / 1000.0f));
  const float t_scaled = 1000.0f * t_rounded;
  constexpr int half = 128;
  const double log_max = std::log(10000.0);
  for (int k = 0; k < half; ++k) {
    const float freq = static_cast<float>(std::exp(-log_max * static_cast<double>(k) / static_cast<double>(half)));
    const float arg = t_scaled * freq;
    out_256[k] = __float2bfloat16_rn(std::cos(arg));
    out_256[half + k] = __float2bfloat16_rn(std::sin(arg));
  }
}

// 1:1 复刻 comfy.ldm.flux.layers.EmbedND(dim=128, theta=10000, axes_dim=[16, 56, 56])
void build_flux_rope_3d(const std::vector<std::array<float, 3>>& pos, std::vector<float>& cos_out,
                        std::vector<float>& sin_out) {
  constexpr int half = k_head_dim / 2;  // 64
  std::array<double, half> omega{};
  int cursor = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const int adim = k_axes_dims_rope[std::size_t(axis)];
    const int ahalf = adim / 2;
    for (int k = 0; k < ahalf; ++k) {
      const double scale = static_cast<double>(2 * k) / static_cast<double>(adim);
      omega[std::size_t(cursor++)] = 1.0 / std::pow(k_rope_theta, scale);
    }
  }

  const std::size_t n = pos.size();
  cos_out.resize(n * half);
  sin_out.resize(n * half);
  for (std::size_t i = 0; i < n; ++i) {
    float* c_row = cos_out.data() + i * half;
    float* s_row = sin_out.data() + i * half;
    int col = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const double p = static_cast<double>(pos[i][std::size_t(axis)]);
      const int ahalf = k_axes_dims_rope[std::size_t(axis)] / 2;
      for (int k = 0; k < ahalf; ++k) {
        const double ang = p * omega[std::size_t(col)];
        c_row[col] = static_cast<float>(std::cos(ang));
        s_row[col] = static_cast<float>(std::sin(ang));
        ++col;
      }
    }
  }
}

}  // namespace

QwenImage21Dit::~QwenImage21Dit() noexcept { release_vram(); }

bool QwenImage21Dit::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  scratch_.release();
  ring_arena_.release();
  for (auto& cs : cond_slots_) {
    cs.arena.release();
    cs = {};
  }
  step_arena_.release();
  mod_all_dev_ = nullptr;
  final_scale_all_dev_ = nullptr;
  mod_t0_dev_ = nullptr;
  mod_slot_dev_ = nullptr;
  final_scale_slot_dev_ = nullptr;
  prepared_steps_ = 0;

  bool parked = false;
  if (loaded_ && !parked_) {
    if (!heap_.is_parked()) {
      heap_.park(stream, HostPin::unpinned);
      parked = true;
    }
    parked_ = true;
  }
  return parked;
}

void QwenImage21Dit::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  clear_graph_cache();
  scratch_.release();
  ring_arena_.release();
  for (auto& cs : cond_slots_) {
    cs.arena.release();
    cs = {};
  }
  step_arena_.release();
  fixed_arena_.release();
  branch_arena_.release();
  branch_tables_.clear();
  heap_.reset_nothrow();
  blocks_.clear();
  ring_pieces_ = {};
  fixed_ = {};
  mod_all_dev_ = nullptr;
  final_scale_all_dev_ = nullptr;
  mod_t0_dev_ = nullptr;
  mod_slot_dev_ = nullptr;
  final_scale_slot_dev_ = nullptr;
  prepared_steps_ = 0;
  resident_blocks_ = 0;
  ring_slots_ = 0;
  loaded_ = false;
  parked_ = false;
}

void QwenImage21Dit::ensure_restored(cudaStream_t stream) {
  TELA_CHECK(loaded_, "qwen_image21 dit: weights are not loaded");
  if (!parked_ && !heap_.is_parked()) return;
  clear_graph_cache();
  const bool all_res = (resident_blocks_ >= arch_.num_layers);
  const std::size_t keep_bytes =
      all_res ? heap_.used() : blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset;
  heap_.set_resident(keep_bytes, stream, all_res ? HostPin::unpinned : HostPin::tail);
  if (!all_res && resident_blocks_ == 0) heap_.pin_host_tail(0);
  for (int i = 0; i < resident_blocks_; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    if (!blk.f16_ranges.empty()) {
      quant::cast_f16_ranges(blk.f16_ranges, reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset, stream);
      blk.f16_ranges.clear();
    }
  }
  if (!all_res) {
    quant::build_block_ring_pieces(heap_, std::span<const BlockLayout>(blocks_), resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  }
  parked_ = false;
  refresh_weights_hash();
}

void QwenImage21Dit::prepare_timesteps(std::span<const float> sigmas_t, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  const int steps = static_cast<int>(sigmas_t.size());
  TELA_CHECK(steps > 0, "qwen_image21: empty timestep list");
  const int d = arch_.inner_dim;

  // 布局：[steps, 4*d] FP32 mod_all + [steps, d] BF16 final_scale_all + [4*d] FP32 mod_t0 + [4*d] mod_slot + [d] final_scale_slot
  Bump m{};
  (void)m.alloc<float>(std::size_t(steps) * 4u * d);
  (void)m.alloc<__nv_bfloat16>(std::size_t(steps) * d);
  (void)m.alloc<float>(4u * d);
  (void)m.alloc<float>(4u * d);
  (void)m.alloc<__nv_bfloat16>(d);

  const std::uintptr_t old_base = reinterpret_cast<std::uintptr_t>(step_arena_.at(0));
  if (m.bytes() > step_arena_.capacity()) step_arena_.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(step_arena_.at(0)) != old_base) clear_graph_cache();

  Bump b = Bump::over(step_arena_.at(0), step_arena_.capacity());
  mod_all_dev_ = b.alloc<float>(std::size_t(steps) * 4u * d);
  final_scale_all_dev_ = b.alloc<__nv_bfloat16>(std::size_t(steps) * d);
  mod_t0_dev_ = b.alloc<float>(4u * d);
  mod_slot_dev_ = b.alloc<float>(4u * d);
  final_scale_slot_dev_ = b.alloc<__nv_bfloat16>(d);
  prepared_steps_ = steps;

  // 在主机拼好所有 steps + 1（最后一行 t=0）的 256 维正弦时间嵌入
  const int n_rows = steps + 1;
  std::vector<__nv_bfloat16> host_emb(std::size_t(n_rows) * 256u);
  for (int s = 0; s < steps; ++s) {
    build_timestep_embedding_256(sigmas_t[std::size_t(s)], host_emb.data() + std::size_t(s) * 256u);
  }
  build_timestep_embedding_256(0.0f, host_emb.data() + std::size_t(steps) * 256u);

  auto run_ts = [&](nn::Ctx& c) {
    auto sc = c.scope();
    auto emb_in = c.alloc<__nv_bfloat16>(n_rows, 256);
    auto h1 = c.alloc<__nv_bfloat16>(n_rows, d);
    auto temb = c.alloc<__nv_bfloat16>(n_rows, d);
    auto silu_temb = c.alloc<__nv_bfloat16>(n_rows, d);
    auto mod_bf16 = c.alloc<__nv_bfloat16>(n_rows, 4 * d);

    if (!c.is_measuring()) {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(emb_in.data, host_emb.data(), host_emb.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
    }
    fixed_.time_l1.forward(c, emb_in, h1);
    if (!c.is_measuring()) kernels::silu_bf16(h1.data, h1.data, std::size_t(n_rows) * d, stream);
    fixed_.time_l2.forward(c, h1, temb);
    if (!c.is_measuring()) kernels::silu_bf16(temb.data, silu_temb.data, std::size_t(n_rows) * d, stream);
    fixed_.modulation.forward(c, silu_temb, mod_bf16);

    nn::Tensor<const __nv_bfloat16> silu_steps{silu_temb.data, steps, d};
    nn::Tensor<__nv_bfloat16> fin_out{final_scale_all_dev_, steps, d};
    fixed_.norm_out.forward(c, silu_steps, fin_out);

    if (!c.is_measuring()) {
      for (int s = 0; s < steps; ++s) {
        kernels::unpack_modulation(mod_bf16.data + std::size_t(s) * 4u * d,
                                   mod_all_dev_ + std::size_t(s) * 4u * d, d, stream);
      }
      kernels::unpack_modulation(mod_bf16.data + std::size_t(steps) * 4u * d, mod_t0_dev_, d, stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_ts(meas);
  if (meas.total_bytes() > scratch_.capacity()) scratch_.resize(meas.total_bytes());
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_ts(ctx);
}

void QwenImage21Dit::prepare_conditioning(int slot_idx, const CondSpec& spec, cudaStream_t stream) {
  TELA_CHECK(slot_idx >= 0 && slot_idx < 2, "qwen_image21: invalid cond slot");
  TELA_CHECK(spec.l_text > 0 && spec.text_hidden_host != nullptr, "qwen_image21: invalid text conditioning");
  TELA_CHECK(spec.target_h > 0 && spec.target_w > 0, "qwen_image21: invalid target latent shape");
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  TELA_CHECK(mod_t0_dev_ != nullptr, "qwen_image21: call prepare_timesteps before prepare_conditioning");

  const int d = arch_.inner_dim;
  const int l_text = spec.l_text;
  const int n_refs = static_cast<int>(spec.refs.size());
  const int target_h = spec.target_h;
  const int target_w = spec.target_w;
  const int target_len = target_h * target_w;

  // 1:1 复刻 ComfyUI QwenImage21Transformer2DModel::build_sequence
  // slots = (image_slots + [l_text] * n_refs)[:n_refs], bounds = [0] + slots + [l_text]
  std::vector<int> bounds;
  bounds.reserve(static_cast<std::size_t>(n_refs) + 2u);
  bounds.push_back(0);
  for (int i = 0; i < n_refs; ++i) {
    const int s = (i < static_cast<int>(spec.image_slots.size()))
                      ? std::clamp(spec.image_slots[std::size_t(i)], 0, l_text)
                      : l_text;
    bounds.push_back(s);
  }
  bounds.push_back(l_text);

  std::vector<std::array<float, 3>> prefix_pos;
  std::vector<SegmentSpec> prefix_segs;
  int pos_cursor = 0;
  int len_cursor = 0;
  for (int k = 0; k <= n_refs; ++k) {
    const int s_txt = bounds[std::size_t(k)];
    const int e_txt = bounds[std::size_t(k + 1)];
    const int n = e_txt - s_txt;
    if (n > 0) {
      for (int i = 0; i < n; ++i) {
        const float p = static_cast<float>(pos_cursor + i);
        prefix_pos.push_back({p, p, p});
      }
      prefix_segs.push_back({len_cursor, len_cursor + n, true});
      pos_cursor += n;
      len_cursor += n;
    }
    if (k < n_refs) {
      const int rh = spec.refs[std::size_t(k)].h;
      const int rw = spec.refs[std::size_t(k)].w;
      const float off_h = 0.5f * static_cast<float>((rh % 2) - (target_h % 2));
      const float off_w = 0.5f * static_cast<float>((rw % 2) - (target_w % 2));
      const float base_h = static_cast<float>(rh - rh / 2);
      const float base_w = static_cast<float>(rw - rw / 2);
      for (int r = 0; r < rh; ++r) {
        const float hh = static_cast<float>(r) - base_h + off_h;
        for (int c = 0; c < rw; ++c) {
          const float ww = static_cast<float>(c) - base_w + off_w;
          prefix_pos.push_back({static_cast<float>(pos_cursor), hh, ww});
        }
      }
      prefix_segs.push_back({len_cursor, len_cursor + rh * rw, false});
      pos_cursor += std::max(rh, rw);
      len_cursor += rh * rw;
    }
  }
  const int prefix_len = len_cursor;

  // 目标图像 RoPE 位置（排在所有 prefix 之后）
  std::vector<std::array<float, 3>> target_pos;
  target_pos.reserve(static_cast<std::size_t>(target_len));
  {
    const float base_h = static_cast<float>(target_h - target_h / 2);
    const float base_w = static_cast<float>(target_w - target_w / 2);
    for (int r = 0; r < target_h; ++r) {
      const float hh = static_cast<float>(r) - base_h;
      for (int c = 0; c < target_w; ++c) {
        const float ww = static_cast<float>(c) - base_w;
        target_pos.push_back({static_cast<float>(pos_cursor), hh, ww});
      }
    }
  }

  std::vector<float> prefix_cos_host, prefix_sin_host, target_cos_host, target_sin_host;
  build_flux_rope_3d(prefix_pos, prefix_cos_host, prefix_sin_host);
  build_flux_rope_3d(target_pos, target_cos_host, target_sin_host);

  CondSlotState& cs = cond_slots_[static_cast<std::size_t>(slot_idx)];
  const std::uintptr_t old_base = reinterpret_cast<std::uintptr_t>(cs.arena.at(0));

  constexpr int half = k_head_dim / 2;
  Bump m{};
  if (spec.use_prefix_cache) {
    (void)m.alloc<__nv_bfloat16>(std::size_t(arch_.num_layers) * 2u * std::size_t(prefix_len) * d);
  } else {
    (void)m.alloc<__nv_bfloat16>(std::size_t(prefix_len) * d);
  }
  (void)m.alloc<float>(std::size_t(prefix_len) * half);
  (void)m.alloc<float>(std::size_t(prefix_len) * half);
  (void)m.alloc<float>(std::size_t(target_len) * half);
  (void)m.alloc<float>(std::size_t(target_len) * half);

  cs.arena.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(cs.arena.at(0)) != old_base) clear_graph_cache();

  Bump b = Bump::over(cs.arena.at(0), cs.arena.capacity());
  if (spec.use_prefix_cache) {
    cs.prefix_kv_dev = b.alloc<__nv_bfloat16>(std::size_t(arch_.num_layers) * 2u * std::size_t(prefix_len) * d);
    cs.prefix_h_dev = nullptr;
  } else {
    cs.prefix_kv_dev = nullptr;
    cs.prefix_h_dev = b.alloc<__nv_bfloat16>(std::size_t(prefix_len) * d);
  }
  cs.prefix_cos_dev = b.alloc<float>(std::size_t(prefix_len) * half);
  cs.prefix_sin_dev = b.alloc<float>(std::size_t(prefix_len) * half);
  cs.target_cos_dev = b.alloc<float>(std::size_t(target_len) * half);
  cs.target_sin_dev = b.alloc<float>(std::size_t(target_len) * half);
  cs.prefix_segments = std::move(prefix_segs);
  cs.prefix_len = prefix_len;
  cs.target_h = target_h;
  cs.target_w = target_w;
  cs.use_prefix_cache = spec.use_prefix_cache;

  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(cs.prefix_cos_dev, prefix_cos_host.data(), prefix_cos_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cs.prefix_sin_dev, prefix_sin_host.data(), prefix_sin_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cs.target_cos_dev, target_cos_host.data(), target_cos_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cs.target_sin_dev, target_sin_host.data(), target_sin_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  }

  // 构建嵌入后的 prefix 序列（txt_in + ref_latents img_in），随后若开启前缀缓存则一次性填充 32 层 prefix KV
  const int chunk_rows = linear_chunk_rows(format_);
  const bool all_resident = (resident_blocks_ == arch_.num_layers);

  // 先把所有参考图潜空间拷到临时设备缓冲并投影，文本也投影
  Arena ref_host_tmp;
  std::vector<std::size_t> ref_dev_offs;
  if (n_refs > 0) {
    Bump rm{};
    for (int k = 0; k < n_refs; ++k) {
      const std::size_t elems = std::size_t(arch_.in_channels) * spec.refs[std::size_t(k)].h * spec.refs[std::size_t(k)].w;
      ref_dev_offs.push_back(rm.bytes());
      (void)rm.alloc<float>(elems);
    }
    ref_host_tmp.resize(rm.bytes());
    gpu::StreamSyncGuard sg(stream);
    for (int k = 0; k < n_refs; ++k) {
      const std::size_t elems = std::size_t(arch_.in_channels) * spec.refs[std::size_t(k)].h * spec.refs[std::size_t(k)].w;
      CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(ref_host_tmp.at(0)) + ref_dev_offs[std::size_t(k)],
                                 spec.refs[std::size_t(k)].latent_chw_host, elems * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  auto build_and_cache_prefix = [&](nn::Ctx& c) {
    auto sc = c.scope();
    auto pref_h = spec.use_prefix_cache ? c.alloc<__nv_bfloat16>(prefix_len, d)
                                        : nn::Tensor<__nv_bfloat16>{cs.prefix_h_dev, prefix_len, d};
    {
      auto emb_sc = c.scope();
      auto txt_raw = c.alloc<__nv_bfloat16>(l_text, arch_.context_in_dim);
      auto txt_normed = c.alloc<__nv_bfloat16>(l_text, arch_.context_in_dim);
      auto txt_mid = c.alloc<__nv_bfloat16>(l_text, d);
      auto txt_emb = c.alloc<__nv_bfloat16>(l_text, d);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(txt_raw.data, spec.text_hidden_host,
                                   std::size_t(l_text) * arch_.context_in_dim * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, stream));
        kernels::zero_centered_rms_norm(txt_raw.data, fixed_.txt_norm, txt_normed.data, l_text, arch_.context_in_dim,
                                        k_eps, stream);
      }
      fixed_.txt_in_1.forward(c, txt_normed, txt_mid);
      if (!c.is_measuring()) kernels::gelu_tanh_inplace(txt_mid.data, std::size_t(l_text) * d, stream);
      fixed_.txt_in_2.forward(c, txt_mid, txt_emb);

      // 按 bounds 与 refs 顺序拼装进 pref_h
      int dst_row = 0;
      for (int k = 0; k <= n_refs; ++k) {
        const int s_txt = bounds[std::size_t(k)];
        const int e_txt = bounds[std::size_t(k + 1)];
        const int n = e_txt - s_txt;
        if (n > 0) {
          if (!c.is_measuring()) {
            CUDA_CHECK(cudaMemcpyAsync(pref_h.data + std::size_t(dst_row) * d, txt_emb.data + std::size_t(s_txt) * d,
                                       std::size_t(n) * d * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
          }
          dst_row += n;
        }
        if (k < n_refs) {
          auto r_sc = c.scope();
          const int rh = spec.refs[std::size_t(k)].h;
          const int rw = spec.refs[std::size_t(k)].w;
          const int r_tok = rh * rw;
          auto r_in = c.alloc<__nv_bfloat16>(r_tok, arch_.in_channels);
          if (!c.is_measuring()) {
            const auto* r_chw = reinterpret_cast<const float*>(static_cast<const std::byte*>(ref_host_tmp.at(0)) +
                                                               ref_dev_offs[std::size_t(k)]);
            kernels::latent_chw_to_tokens_bf16(r_chw, r_in.data, arch_.in_channels, rh, rw, stream);
          }
          nn::Tensor<__nv_bfloat16> r_out{pref_h.data + std::size_t(dst_row) * d, r_tok, d};
          fixed_.img_in.forward(c, r_in, r_out);
          dst_row += r_tok;
        }
      }
    }

    if (!spec.use_prefix_cache) return;

    // 使用 t=0 的调制参数逐层计算 prefix 的块因果前向，并将每层的 K/V 落盘到 cs.prefix_kv_dev！
    const float* scale1 = mod_t0_dev_;
    const float* gate1 = mod_t0_dev_ + d;
    const float* scale2 = mod_t0_dev_ + 2 * d;
    const float* gate2 = mod_t0_dev_ + 3 * d;

    auto run_prefix_block = [&](int blk_idx, const std::byte* blk_base) {
      auto bsc = c.scope();
      const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
      const auto* norm_q = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_q);
      const auto* norm_k = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_k);

      const nn::Linear qkv_lin = bind_slot(blk_base, blk.qkv, chunk_rows);
      const nn::Linear o_lin = bind_slot(blk_base, blk.to_out, chunk_rows);
      const nn::Linear gu_lin = bind_slot(blk_base, blk.gate_up, chunk_rows);
      const nn::Linear mo_lin = bind_slot(blk_base, blk.mlp_out, chunk_rows);

      __nv_bfloat16* const layer_k =
          cs.prefix_kv_dev + (std::size_t(blk_idx) * 2u + 0u) * std::size_t(prefix_len) * d;
      __nv_bfloat16* const layer_v =
          cs.prefix_kv_dev + (std::size_t(blk_idx) * 2u + 1u) * std::size_t(prefix_len) * d;

      auto x_norm = c.alloc<__nv_bfloat16>(prefix_len, d);
      if (!c.is_measuring()) {
        kernels::layernorm_scale_bf16(pref_h.data, scale1, x_norm.data, prefix_len, d, k_eps, stream);
      }

      auto attn_out = c.alloc<__nv_bfloat16>(prefix_len, d);
      {
        auto qkv_sc = c.scope();
        auto qkv_buf = c.alloc<__nv_bfloat16>(prefix_len, 3 * d);
        auto q_buf = c.alloc<__nv_bfloat16>(prefix_len, d);
        qkv_lin.forward(c, x_norm, qkv_buf);
        if (!c.is_measuring()) {
          kernels::qk_norm_rope_split_d128(qkv_buf.data, q_buf.data, layer_k, layer_v, norm_q, norm_k,
                                           cs.prefix_cos_dev, cs.prefix_sin_dev, prefix_len, arch_.num_heads, k_eps,
                                           stream);
          for (const SegmentSpec& seg : cs.prefix_segments) {
            const int seg_len = seg.end - seg.start;
            common_attn::AttnD128Args aa{};
            aa.q = q_buf.data + std::size_t(seg.start) * d;
            aa.k_cur = layer_k;
            aa.v_cur = layer_v;
            aa.out = attn_out.data + std::size_t(seg.start) * d;
            aa.batch = 1;
            aa.l_q = seg_len;
            aa.l_pref = 0;
            aa.l_cur = seg.end;
            aa.q_heads = arch_.num_heads;
            aa.kv_heads = arch_.num_heads;
            aa.causal = seg.causal;
            aa.causal_offset = seg.start;
            common_attn::attn_d128(aa, stream);
          }
        }
      }

      // 最后一层 prefix 不需要再把隐状态传播到下一层，只要 K/V 缓存完毕即可退出！
      if (blk_idx + 1 == arch_.num_layers) return;

      auto proj_out = c.alloc<__nv_bfloat16>(prefix_len, d);
      o_lin.forward(c, attn_out, proj_out);
      if (!c.is_measuring()) {
        kernels::gated_residual_add(pref_h.data, proj_out.data, gate1, prefix_len, d, stream);
        kernels::layernorm_scale_bf16(pref_h.data, scale2, x_norm.data, prefix_len, d, k_eps, stream);
      }

      nn::Mlp mlp{};
      mlp.fc1 = gu_lin;
      mlp.fc2 = mo_lin;
      mlp.act = nn::Activation::swiglu;
      mlp.chunk_rows = chunk_rows;
      mlp.swiglu_quant = true;
      auto mlp_out = c.alloc<__nv_bfloat16>(prefix_len, d);
      mlp.forward(c, x_norm, mlp_out);
      if (!c.is_measuring()) {
        kernels::gated_residual_add(pref_h.data, mlp_out.data, gate2, prefix_len, d, stream);
      }
    };

    const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
    if (c.is_measuring() || all_resident) {
      for (int i = 0; i < arch_.num_layers; ++i) {
        if (!c.is_measuring()) throw_if_cancelled(cancel_flag_);
        run_prefix_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
      }
    } else {
      for (int i = 0; i < resident_blocks_; ++i) {
        throw_if_cancelled(cancel_flag_);
        run_prefix_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
      }
      Ring ring(ring_pieces_, ring_slots_, reinterpret_cast<std::byte*>(ring_arena_.at(0)), stream,
                heap_.stream_uploader());
      ring.prefetch();
      for (int i = resident_blocks_; i < arch_.num_layers; ++i) {
        throw_if_cancelled(cancel_flag_);
        auto guard = ring.lease(i - resident_blocks_);
        auto* blk_dev = const_cast<std::byte*>(guard.ptr);
        const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
        if (!blk.f16_ranges.empty()) quant::cast_f16_ranges(blk.f16_ranges, blk_dev, stream);
        run_prefix_block(i, blk_dev);
      }
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  build_and_cache_prefix(meas);
  if (meas.total_bytes() > scratch_.capacity()) {
    scratch_.resize(meas.total_bytes());
    clear_graph_cache();
  }
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  build_and_cache_prefix(ctx);
  cs.ready = true;
}

void QwenImage21Dit::run_target_cached_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev,
                                            float* v_chw_f32_dev, bool all_resident,
                                            void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  auto sc = c.scope();
  const int d = arch_.inner_dim;
  const int target_len = cs.target_h * cs.target_w;
  const int chunk_rows = linear_chunk_rows(format_);

  const float* const scale1 = mod_slot_dev_;
  const float* const gate1 = mod_slot_dev_ + d;
  const float* const scale2 = mod_slot_dev_ + 2 * d;
  const float* const gate2 = mod_slot_dev_ + 3 * d;

  auto h = c.alloc<__nv_bfloat16>(target_len, d);
  {
    auto in_sc = c.scope();
    auto z_tok = c.alloc<__nv_bfloat16>(target_len, arch_.in_channels);
    if (!c.is_measuring()) {
      kernels::latent_chw_to_tokens_bf16(z_chw_f32_dev, z_tok.data, arch_.in_channels, cs.target_h, cs.target_w,
                                         c.stream);
    }
    fixed_.img_in.forward(c, z_tok, h);
  }

  // 检查是否可走融合 LayerNorm + ConvRot-256 INT8 链式快路径
  const bool can_fuse_i8 =
      (format_ == linear::Format::int8) && (d % 256 == 0) && (arch_.mlp_hidden % 256 == 0) && (target_len <= chunk_rows);
  auto pre_qkv_ws = can_fuse_i8 ? c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, target_len, d))
                                : nn::Workspace{};
  bool has_pre_qkv = false;

  auto run_block = [&](int blk_idx, const std::byte* blk_base, bool has_next_fused) {
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
    const bool fused_i8 = can_fuse_i8 && (blk.qkv.format == linear::Format::int8) &&
                          (blk.to_out.format == linear::Format::int8) && (blk.gate_up.format == linear::Format::int8) &&
                          (blk.mlp_out.format == linear::Format::int8) && blk.qkv.branch.empty() &&
                          blk.to_out.branch.empty() && blk.gate_up.branch.empty() && blk.mlp_out.branch.empty();

    const auto* norm_q = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_q);
    const auto* norm_k = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_k);
    const __nv_bfloat16* const pref_k =
        cs.prefix_kv_dev + (std::size_t(blk_idx) * 2u + 0u) * std::size_t(cs.prefix_len) * d;
    const __nv_bfloat16* const pref_v =
        cs.prefix_kv_dev + (std::size_t(blk_idx) * 2u + 1u) * std::size_t(cs.prefix_len) * d;

    const nn::Linear qkv_lin = bind_slot(blk_base, blk.qkv, chunk_rows);
    const nn::Linear o_lin = bind_slot(blk_base, blk.to_out, chunk_rows);
    const nn::Linear gu_lin = bind_slot(blk_base, blk.gate_up, chunk_rows);
    const nn::Linear mo_lin = bind_slot(blk_base, blk.mlp_out, chunk_rows);

    if (fused_i8) {
      auto blk_sc = c.scope();
      auto mlp_in_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, target_len, d));
      {
        auto attn_sc = c.scope();
        const linear::int8::CodedBuf qkv_in = linear::int8::coded_at(pre_qkv_ws.data, target_len, d);
        if (!has_pre_qkv && !c.is_measuring()) {
          kernels::layernorm_scale_quant_int8(h.data, scale1, qkv_in.codes, qkv_in.scale, target_len, d, k_eps,
                                              c.stream);
        }
        auto attn_out = c.alloc<__nv_bfloat16>(target_len, d);
        {
          auto qkv_sc = c.scope();
          auto qkv_buf = c.alloc<__nv_bfloat16>(target_len, 3 * d);
          auto q_buf = c.alloc<__nv_bfloat16>(target_len, d);
          auto k_buf = c.alloc<__nv_bfloat16>(target_len, d);
          auto v_buf = c.alloc<__nv_bfloat16>(target_len, d);
          if (!c.is_measuring()) {
            linear::int8::multiply(qkv_in.view(), qkv_lin.w, qkv_buf.data, c.stream);
            kernels::qk_norm_rope_split_d128(qkv_buf.data, q_buf.data, k_buf.data, v_buf.data, norm_q, norm_k,
                                             cs.target_cos_dev, cs.target_sin_dev, target_len, arch_.num_heads, k_eps,
                                             c.stream);
            common_attn::AttnD128Args aa{};
            aa.q = q_buf.data;
            aa.k_pref = pref_k;
            aa.v_pref = pref_v;
            aa.k_cur = k_buf.data;
            aa.v_cur = v_buf.data;
            aa.out = attn_out.data;
            aa.batch = 1;
            aa.l_q = target_len;
            aa.l_pref = cs.prefix_len;
            aa.l_cur = target_len;
            aa.q_heads = arch_.num_heads;
            aa.kv_heads = arch_.num_heads;
            aa.causal = false;
            common_attn::attn_d128(aa, c.stream);
          }
        }
        auto proj_out = c.alloc<__nv_bfloat16>(target_len, d);
        o_lin.forward(c, attn_out, proj_out);
        if (!c.is_measuring()) {
          const linear::int8::CodedBuf mlp_in = linear::int8::coded_at(mlp_in_ws.data, target_len, d);
          kernels::gated_residual_add_ln_quant_int8(h.data, proj_out.data, gate1, scale2, mlp_in.codes, mlp_in.scale,
                                                    target_len, d, k_eps, c.stream);
        }
      }

      {
        auto mlp_sc = c.scope();
        auto mlp_out = c.alloc<__nv_bfloat16>(target_len, d);
        {
          auto fc_sc = c.scope();
          auto fc2_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, target_len, arch_.mlp_hidden));
          auto sq_ws = c.alloc_ws(linear::int8::swiglu_quant_scratch_bytes(target_len, arch_.mlp_hidden));
          if (!c.is_measuring()) {
            const linear::Coded mlp_in = linear::int8::coded_at(mlp_in_ws.data, target_len, d).view();
            const linear::Coded fc2_in =
                linear::int8::multiply_swiglu_quantize(mlp_in, gu_lin.w, fc2_ws.data, sq_ws.data, c.stream, nullptr);
            linear::int8::multiply(fc2_in, mo_lin.w, mlp_out.data, c.stream);
          }
        }
        if (has_next_fused) {
          if (!c.is_measuring()) {
            const linear::int8::CodedBuf next_qkv_in = linear::int8::coded_at(pre_qkv_ws.data, target_len, d);
            kernels::gated_residual_add_ln_quant_int8(h.data, mlp_out.data, gate2, scale1, next_qkv_in.codes,
                                                      next_qkv_in.scale, target_len, d, k_eps, c.stream);
          }
          has_pre_qkv = true;
        } else {
          if (!c.is_measuring()) {
            kernels::gated_residual_add(h.data, mlp_out.data, gate2, target_len, d, c.stream);
          }
          has_pre_qkv = false;
        }
      }
      return;
    }

    has_pre_qkv = false;
    auto blk_sc = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(target_len, d);
    {
      auto attn_sc = c.scope();
      if (!c.is_measuring()) {
        kernels::layernorm_scale_bf16(h.data, scale1, x_norm.data, target_len, d, k_eps, c.stream);
      }
      auto attn_out = c.alloc<__nv_bfloat16>(target_len, d);
      {
        auto qkv_sc = c.scope();
        auto qkv_buf = c.alloc<__nv_bfloat16>(target_len, 3 * d);
        auto q_buf = c.alloc<__nv_bfloat16>(target_len, d);
        auto k_buf = c.alloc<__nv_bfloat16>(target_len, d);
        auto v_buf = c.alloc<__nv_bfloat16>(target_len, d);
        qkv_lin.forward(c, x_norm, qkv_buf);
        if (!c.is_measuring()) {
          kernels::qk_norm_rope_split_d128(qkv_buf.data, q_buf.data, k_buf.data, v_buf.data, norm_q, norm_k,
                                           cs.target_cos_dev, cs.target_sin_dev, target_len, arch_.num_heads, k_eps,
                                           c.stream);
          common_attn::AttnD128Args aa{};
          aa.q = q_buf.data;
          aa.k_pref = pref_k;
          aa.v_pref = pref_v;
          aa.k_cur = k_buf.data;
          aa.v_cur = v_buf.data;
          aa.out = attn_out.data;
          aa.batch = 1;
          aa.l_q = target_len;
          aa.l_pref = cs.prefix_len;
          aa.l_cur = target_len;
          aa.q_heads = arch_.num_heads;
          aa.kv_heads = arch_.num_heads;
          aa.causal = false;
          common_attn::attn_d128(aa, c.stream);
        }
      }
      auto proj_out = c.alloc<__nv_bfloat16>(target_len, d);
      o_lin.forward(c, attn_out, proj_out);
      if (!c.is_measuring()) {
        kernels::gated_residual_add(h.data, proj_out.data, gate1, target_len, d, c.stream);
        kernels::layernorm_scale_bf16(h.data, scale2, x_norm.data, target_len, d, k_eps, c.stream);
      }
    }
    {
      auto mlp_sc = c.scope();
      nn::Mlp mlp{};
      mlp.fc1 = gu_lin;
      mlp.fc2 = mo_lin;
      mlp.act = nn::Activation::swiglu;
      mlp.chunk_rows = chunk_rows;
      mlp.swiglu_quant = true;
      auto mlp_out = c.alloc<__nv_bfloat16>(target_len, d);
      mlp.forward(c, x_norm, mlp_out);
      if (!c.is_measuring()) {
        kernels::gated_residual_add(h.data, mlp_out.data, gate2, target_len, d, c.stream);
      }
    }
  };

  auto next_is_fused = [&](int i) -> bool {
    if (!can_fuse_i8 || i + 1 >= arch_.num_layers) return false;
    const BlockLayout& nb = blocks_[static_cast<std::size_t>(i + 1)];
    return nb.qkv.format == linear::Format::int8 && nb.to_out.format == linear::Format::int8 &&
           nb.gate_up.format == linear::Format::int8 && nb.mlp_out.format == linear::Format::int8 &&
           nb.qkv.branch.empty() && nb.to_out.branch.empty() && nb.gate_up.branch.empty() && nb.mlp_out.branch.empty();
  };

  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  if (c.is_measuring() || all_resident) {
    for (int i = 0; i < arch_.num_layers; ++i) {
      if (!c.is_measuring() && on_block) {
        throw_if_cancelled(cancel_flag_);
        on_block(on_block_ctx, i, arch_.num_layers);
      }
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset, next_is_fused(i));
    }
  } else {
    for (int i = 0; i < resident_blocks_; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset,
                (i + 1 < resident_blocks_) && next_is_fused(i));
    }
    Ring ring(ring_pieces_, ring_slots_, reinterpret_cast<std::byte*>(ring_arena_.at(0)), c.stream,
              heap_.stream_uploader());
    ring.prefetch();
    for (int i = resident_blocks_; i < arch_.num_layers; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      auto guard = ring.lease(i - resident_blocks_);
      auto* blk_dev = const_cast<std::byte*>(guard.ptr);
      const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (!blk.f16_ranges.empty()) quant::cast_f16_ranges(blk.f16_ranges, blk_dev, c.stream);
      run_block(i, blk_dev, false);
    }
  }

  // Final norm_out + proj_out -> [out_channels, H, W] FP32
  {
    auto fin_sc = c.scope();
    auto x_fin = c.alloc<__nv_bfloat16>(target_len, d);
    auto v_tok = c.alloc<__nv_bfloat16>(target_len, arch_.out_channels);
    if (!c.is_measuring()) {
      kernels::layernorm_scale_bf16_s(h.data, final_scale_slot_dev_, x_fin.data, target_len, d, k_eps, c.stream);
    }
    fixed_.proj_out.forward(c, x_fin, v_tok);
    if (!c.is_measuring()) {
      kernels::tokens_bf16_to_latent_chw_f32(v_tok.data, v_chw_f32_dev, arch_.out_channels, cs.target_h, cs.target_w,
                                             c.stream);
    }
  }
}

void QwenImage21Dit::run_full_uncached_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev,
                                            float* v_chw_f32_dev, bool all_resident,
                                            void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  auto sc = c.scope();
  const int d = arch_.inner_dim;
  const int pref_len = cs.prefix_len;
  const int target_len = cs.target_h * cs.target_w;
  const int total_len = pref_len + target_len;
  const int chunk_rows = linear_chunk_rows(format_);

  const float* const s1_p = mod_t0_dev_;
  const float* const g1_p = mod_t0_dev_ + d;
  const float* const s2_p = mod_t0_dev_ + 2 * d;
  const float* const g2_p = mod_t0_dev_ + 3 * d;

  const float* const s1_t = mod_slot_dev_;
  const float* const g1_t = mod_slot_dev_ + d;
  const float* const s2_t = mod_slot_dev_ + 2 * d;
  const float* const g2_t = mod_slot_dev_ + 3 * d;

  auto h = c.alloc<__nv_bfloat16>(total_len, d);
  auto cos_all = c.alloc<float>(total_len, k_head_dim / 2);
  auto sin_all = c.alloc<float>(total_len, k_head_dim / 2);
  if (!c.is_measuring()) {
    CUDA_CHECK(cudaMemcpyAsync(h.data, cs.prefix_h_dev, std::size_t(pref_len) * d * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, c.stream));
    constexpr int half = k_head_dim / 2;
    CUDA_CHECK(cudaMemcpyAsync(cos_all.data, cs.prefix_cos_dev, std::size_t(pref_len) * half * sizeof(float),
                               cudaMemcpyDeviceToDevice, c.stream));
    CUDA_CHECK(cudaMemcpyAsync(cos_all.data + std::size_t(pref_len) * half, cs.target_cos_dev,
                               std::size_t(target_len) * half * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
    CUDA_CHECK(cudaMemcpyAsync(sin_all.data, cs.prefix_sin_dev, std::size_t(pref_len) * half * sizeof(float),
                               cudaMemcpyDeviceToDevice, c.stream));
    CUDA_CHECK(cudaMemcpyAsync(sin_all.data + std::size_t(pref_len) * half, cs.target_sin_dev,
                               std::size_t(target_len) * half * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
  }
  {
    auto in_sc = c.scope();
    auto z_tok = c.alloc<__nv_bfloat16>(target_len, arch_.in_channels);
    if (!c.is_measuring()) {
      kernels::latent_chw_to_tokens_bf16(z_chw_f32_dev, z_tok.data, arch_.in_channels, cs.target_h, cs.target_w,
                                         c.stream);
    }
    nn::Tensor<__nv_bfloat16> h_tgt{h.data + std::size_t(pref_len) * d, target_len, d};
    fixed_.img_in.forward(c, z_tok, h_tgt);
  }

  auto run_block = [&](int blk_idx, const std::byte* blk_base) {
    auto bsc = c.scope();
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
    const auto* norm_q = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_q);
    const auto* norm_k = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.norm_k);

    const nn::Linear qkv_lin = bind_slot(blk_base, blk.qkv, chunk_rows);
    const nn::Linear o_lin = bind_slot(blk_base, blk.to_out, chunk_rows);
    const nn::Linear gu_lin = bind_slot(blk_base, blk.gate_up, chunk_rows);
    const nn::Linear mo_lin = bind_slot(blk_base, blk.mlp_out, chunk_rows);

    auto x_norm = c.alloc<__nv_bfloat16>(total_len, d);
    if (!c.is_measuring()) {
      kernels::layernorm_scale_bf16(h.data, s1_p, x_norm.data, pref_len, d, k_eps, c.stream);
      kernels::layernorm_scale_bf16(h.data + std::size_t(pref_len) * d, s1_t, x_norm.data + std::size_t(pref_len) * d,
                                    target_len, d, k_eps, c.stream);
    }

    auto attn_out = c.alloc<__nv_bfloat16>(total_len, d);
    {
      auto qkv_sc = c.scope();
      auto qkv_buf = c.alloc<__nv_bfloat16>(total_len, 3 * d);
      auto q_buf = c.alloc<__nv_bfloat16>(total_len, d);
      auto k_buf = c.alloc<__nv_bfloat16>(total_len, d);
      auto v_buf = c.alloc<__nv_bfloat16>(total_len, d);
      qkv_lin.forward(c, x_norm, qkv_buf);
      if (!c.is_measuring()) {
        kernels::qk_norm_rope_split_d128(qkv_buf.data, q_buf.data, k_buf.data, v_buf.data, norm_q, norm_k, cos_all.data,
                                         sin_all.data, total_len, arch_.num_heads, k_eps, c.stream);
        for (const SegmentSpec& seg : cs.prefix_segments) {
          common_attn::AttnD128Args aa{};
          aa.q = q_buf.data + std::size_t(seg.start) * d;
          aa.k_cur = k_buf.data;
          aa.v_cur = v_buf.data;
          aa.out = attn_out.data + std::size_t(seg.start) * d;
          aa.batch = 1;
          aa.l_q = seg.end - seg.start;
          aa.l_pref = 0;
          aa.l_cur = seg.end;
          aa.q_heads = arch_.num_heads;
          aa.kv_heads = arch_.num_heads;
          aa.causal = seg.causal;
          aa.causal_offset = seg.start;
          common_attn::attn_d128(aa, c.stream);
        }
        common_attn::AttnD128Args ta{};
        ta.q = q_buf.data + std::size_t(pref_len) * d;
        ta.k_cur = k_buf.data;
        ta.v_cur = v_buf.data;
        ta.out = attn_out.data + std::size_t(pref_len) * d;
        ta.batch = 1;
        ta.l_q = target_len;
        ta.l_pref = 0;
        ta.l_cur = total_len;
        ta.q_heads = arch_.num_heads;
        ta.kv_heads = arch_.num_heads;
        ta.causal = false;
        common_attn::attn_d128(ta, c.stream);
      }
    }

    auto proj_out = c.alloc<__nv_bfloat16>(total_len, d);
    o_lin.forward(c, attn_out, proj_out);
    if (!c.is_measuring()) {
      kernels::gated_residual_add(h.data, proj_out.data, g1_p, pref_len, d, c.stream);
      kernels::gated_residual_add(h.data + std::size_t(pref_len) * d, proj_out.data + std::size_t(pref_len) * d, g1_t,
                                  target_len, d, c.stream);
      kernels::layernorm_scale_bf16(h.data, s2_p, x_norm.data, pref_len, d, k_eps, c.stream);
      kernels::layernorm_scale_bf16(h.data + std::size_t(pref_len) * d, s2_t, x_norm.data + std::size_t(pref_len) * d,
                                    target_len, d, k_eps, c.stream);
    }

    nn::Mlp mlp{};
    mlp.fc1 = gu_lin;
    mlp.fc2 = mo_lin;
    mlp.act = nn::Activation::swiglu;
    mlp.chunk_rows = chunk_rows;
    mlp.swiglu_quant = true;
    auto mlp_out = c.alloc<__nv_bfloat16>(total_len, d);
    mlp.forward(c, x_norm, mlp_out);
    if (!c.is_measuring()) {
      kernels::gated_residual_add(h.data, mlp_out.data, g2_p, pref_len, d, c.stream);
      kernels::gated_residual_add(h.data + std::size_t(pref_len) * d, mlp_out.data + std::size_t(pref_len) * d, g2_t,
                                  target_len, d, c.stream);
    }
  };

  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  if (c.is_measuring() || all_resident) {
    for (int i = 0; i < arch_.num_layers; ++i) {
      if (!c.is_measuring() && on_block) {
        throw_if_cancelled(cancel_flag_);
        on_block(on_block_ctx, i, arch_.num_layers);
      }
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
    }
  } else {
    for (int i = 0; i < resident_blocks_; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
    }
    Ring ring(ring_pieces_, ring_slots_, reinterpret_cast<std::byte*>(ring_arena_.at(0)), c.stream,
              heap_.stream_uploader());
    ring.prefetch();
    for (int i = resident_blocks_; i < arch_.num_layers; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.num_layers);
      auto guard = ring.lease(i - resident_blocks_);
      auto* blk_dev = const_cast<std::byte*>(guard.ptr);
      const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (!blk.f16_ranges.empty()) quant::cast_f16_ranges(blk.f16_ranges, blk_dev, c.stream);
      run_block(i, blk_dev);
    }
  }

  {
    auto fin_sc = c.scope();
    auto x_fin = c.alloc<__nv_bfloat16>(target_len, d);
    auto v_tok = c.alloc<__nv_bfloat16>(target_len, arch_.out_channels);
    if (!c.is_measuring()) {
      kernels::layernorm_scale_bf16_s(h.data + std::size_t(pref_len) * d, final_scale_slot_dev_, x_fin.data, target_len,
                                      d, k_eps, c.stream);
    }
    fixed_.proj_out.forward(c, x_fin, v_tok);
    if (!c.is_measuring()) {
      kernels::tokens_bf16_to_latent_chw_f32(v_tok.data, v_chw_f32_dev, arch_.out_channels, cs.target_h, cs.target_w,
                                             c.stream);
    }
  }
}

void QwenImage21Dit::evaluate_step(int slot_idx, int step_idx, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                                   plan::CudaGraph graph_mode, cudaStream_t stream,
                                   void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  TELA_CHECK(slot_idx >= 0 && slot_idx < 2, "qwen_image21: invalid cond slot");
  const CondSlotState& cs = cond_slots_[static_cast<std::size_t>(slot_idx)];
  TELA_CHECK(cs.ready, "qwen_image21: conditioning not prepared for slot");
  TELA_CHECK(step_idx >= 0 && step_idx < prepared_steps_, "qwen_image21: step_idx out of range");
  TELA_CHECK(z_chw_f32_dev != nullptr && v_chw_f32_dev != nullptr, "qwen_image21: null step buffers");

  const int d = arch_.inner_dim;
  CUDA_CHECK(cudaMemcpyAsync(mod_slot_dev_, mod_all_dev_ + std::size_t(step_idx) * 4u * d,
                             std::size_t(4) * d * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(final_scale_slot_dev_, final_scale_all_dev_ + std::size_t(step_idx) * d,
                             std::size_t(d) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

  const bool all_resident = (resident_blocks_ == arch_.num_layers);
  auto run_body = [&](nn::Ctx& c) {
    if (cs.use_prefix_cache) {
      run_target_cached_impl(c, cs, z_chw_f32_dev, v_chw_f32_dev, all_resident, on_block, on_block_ctx);
    } else {
      run_full_uncached_impl(c, cs, z_chw_f32_dev, v_chw_f32_dev, all_resident, on_block, on_block_ctx);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_body(meas);
  const std::uintptr_t old_scratch = reinterpret_cast<std::uintptr_t>(scratch_.at(0));
  if (meas.total_bytes() > scratch_.capacity()) scratch_.resize(meas.total_bytes());
  if (reinterpret_cast<std::uintptr_t>(scratch_.at(0)) != old_scratch) clear_graph_cache();

  auto exec_once = [&] {
    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    run_body(ctx);
  };

  const bool allow_graph =
      all_resident && cs.use_prefix_cache && graph_mode != plan::CudaGraph::off && stream != nullptr &&
      on_block == nullptr;
  if (!allow_graph) {
    if (on_block == nullptr) {
      if (graph_mode == plan::CudaGraph::off) perf::state().record_graph_off(perf::k_off_user);
      else if (stream == nullptr) perf::state().record_graph_off(perf::k_off_default_stream);
      else if (!all_resident) perf::state().record_graph_off(perf::k_off_streamed_blocks);
    }
    exec_once();
    return;
  }

  const WarmShapeKey warm{
      device_, cs.prefix_len, cs.target_h * cs.target_w, arch_.num_layers, arch_.inner_dim, arch_.num_heads,
      arch_.mlp_hidden, linear_chunk_rows(format_), format_, cs.use_prefix_cache,
  };
  if (!graph_cache_.is_warmed(warm)) {
    exec_once();
    graph_cache_.mark_warmed(warm);
    if (prepared_steps_ < 2) perf::state().record_graph_off(perf::k_off_single_step);
    return;
  }

  const GraphKey key{
      warm,
      weights_hash_,
      lora_generation_,
      reinterpret_cast<std::uintptr_t>(z_chw_f32_dev),
      reinterpret_cast<std::uintptr_t>(v_chw_f32_dev),
      reinterpret_cast<std::uintptr_t>(cs.prefix_kv_dev),
      reinterpret_cast<std::uintptr_t>(cs.target_cos_dev),
      reinterpret_cast<std::uintptr_t>(cs.target_sin_dev),
      reinterpret_cast<std::uintptr_t>(mod_slot_dev_),
      reinterpret_cast<std::uintptr_t>(final_scale_slot_dev_),
      reinterpret_cast<std::uintptr_t>(scratch_.at(0)),
      scratch_.capacity(),
      stream,
  };
  const model::GraphCaptureResult res = model::capture_or_replay(graph_cache_, key, stream, exec_once);
  if (res.status == model::GraphReplay::fallback) {
    if (res.error) perf::state().note("cuda_graph_error", res.error);
    exec_once();
  }
}

}  // namespace tela::models::qwen_image21
