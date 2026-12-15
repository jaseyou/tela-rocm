#include "models/krea2/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/attn_d128.h"
#include "models/krea2/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tela::models::krea2 {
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
  const float t_scaled = 1000.0f * t_val;
  constexpr int half = 128;
  const double log_max = std::log(10000.0);
  for (int k = 0; k < half; ++k) {
    const float freq = static_cast<float>(std::exp(-log_max * static_cast<double>(k) / static_cast<double>(half)));
    const float arg = t_scaled * freq;
    out_256[k] = __float2bfloat16_rn(std::cos(arg));
    out_256[half + k] = __float2bfloat16_rn(std::sin(arg));
  }
}

// 1:1 复刻 comfy.ldm.flux.layers.EmbedND(dim=128, theta=1000, axes_dim=[32, 48, 48])
void build_krea2_rope_3d(int l_text, int grid_h, int grid_w, std::vector<float>& cos_out, std::vector<float>& sin_out) {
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

  const int img_tokens = grid_h * grid_w;
  const int total = l_text + img_tokens;
  cos_out.resize(std::size_t(total) * half);
  sin_out.resize(std::size_t(total) * half);

  auto fill_row = [&](int row, float p0, float p1, float p2) {
    const std::array<double, 3> p = {p0, p1, p2};
    float* c_row = cos_out.data() + std::size_t(row) * half;
    float* s_row = sin_out.data() + std::size_t(row) * half;
    int col = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const int ahalf = k_axes_dims_rope[std::size_t(axis)] / 2;
      for (int k = 0; k < ahalf; ++k) {
        const double ang = p[std::size_t(axis)] * omega[std::size_t(col)];
        c_row[col] = static_cast<float>(std::cos(ang));
        s_row[col] = static_cast<float>(std::sin(ang));
        ++col;
      }
    }
  };

  // 文本位置恒为 (0, 0, 0)
  for (int i = 0; i < l_text; ++i) fill_row(i, 0.0f, 0.0f, 0.0f);
  // 图像位置为 (0, r, c)
  int idx = l_text;
  for (int r = 0; r < grid_h; ++r) {
    for (int c = 0; c < grid_w; ++c) {
      fill_row(idx++, 0.0f, static_cast<float>(r), static_cast<float>(c));
    }
  }
}

void run_txtfusion_block(nn::Ctx& c, const TextFusionBlockWeights& blk, const ArchConfig& arch,
                         nn::Tensor<__nv_bfloat16> x, int batch, int seq) {
  auto sc = c.scope();
  const int rows = batch * seq;
  const int td = arch.txtdim;
  const int heads = arch.txtheads;

  auto x_norm = c.alloc<__nv_bfloat16>(rows, td);
  if (!c.is_measuring()) {
    kernels::zero_rms_norm_f32w(x.data, blk.prenorm_scale, x_norm.data, rows, td, k_eps, c.stream);
  }

  auto attn_out = c.alloc<__nv_bfloat16>(rows, td);
  {
    auto qsc = c.scope();
    auto qkvg = c.alloc<__nv_bfloat16>(rows, 4 * td);
    auto q_buf = c.alloc<__nv_bfloat16>(rows, td);
    auto k_buf = c.alloc<__nv_bfloat16>(rows, td);
    auto v_buf = c.alloc<__nv_bfloat16>(rows, td);
    auto g_buf = c.alloc<__nv_bfloat16>(rows, td);
    blk.qkvg.forward(c, x_norm, qkvg);
    if (!c.is_measuring()) {
      kernels::split_qkvg_qknorm_rope_d128(qkvg.data, q_buf.data, k_buf.data, v_buf.data, g_buf.data, blk.qnorm_scale,
                                           blk.knorm_scale, nullptr, nullptr, rows, heads, heads, k_eps, c.stream);
      common_attn::AttnD128Args aa{};
      aa.q = q_buf.data;
      aa.k_cur = k_buf.data;
      aa.v_cur = v_buf.data;
      aa.out = attn_out.data;
      aa.batch = batch;
      aa.l_q = seq;
      aa.l_pref = 0;
      aa.l_cur = seq;
      aa.q_heads = heads;
      aa.kv_heads = heads;
      aa.causal = false;
      common_attn::attn_d128(aa, c.stream);
      kernels::mul_sigmoid_inplace(attn_out.data, g_buf.data, std::size_t(rows) * td, c.stream);
    }
  }

  auto proj_out = c.alloc<__nv_bfloat16>(rows, td);
  blk.wo.forward(c, attn_out, proj_out);
  if (!c.is_measuring()) {
    kernels::residual_add(x.data, proj_out.data, nullptr, rows, td, c.stream);
    kernels::zero_rms_norm_f32w(x.data, blk.postnorm_scale, x_norm.data, rows, td, k_eps, c.stream);
  }

  nn::Mlp mlp{};
  mlp.fc1 = blk.gate_up;
  mlp.fc2 = blk.down;
  mlp.act = nn::Activation::swiglu;
  mlp.chunk_rows = k_bf16_chunk_rows;
  mlp.swiglu_quant = false;
  auto mlp_out = c.alloc<__nv_bfloat16>(rows, td);
  mlp.forward(c, x_norm, mlp_out);
  if (!c.is_measuring()) {
    kernels::residual_add(x.data, mlp_out.data, nullptr, rows, td, c.stream);
  }
}

}  // namespace

Krea2Dit::~Krea2Dit() noexcept { release_vram(); }

bool Krea2Dit::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();
  scratch_.release();
  ring_arena_.release();
  for (auto& cs : cond_slots_) {
    cs.arena.release();
    cs = {};
  }
  step_arena_.release();
  t_all_dev_ = nullptr;
  tvec_all_dev_ = nullptr;
  t_slot_dev_ = nullptr;
  tvec_slot_dev_ = nullptr;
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

void Krea2Dit::release_vram() noexcept {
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
  t_all_dev_ = nullptr;
  tvec_all_dev_ = nullptr;
  t_slot_dev_ = nullptr;
  tvec_slot_dev_ = nullptr;
  prepared_steps_ = 0;
  resident_blocks_ = 0;
  ring_slots_ = 0;
  loaded_ = false;
  parked_ = false;
}

void Krea2Dit::ensure_restored(cudaStream_t stream) {
  TELA_CHECK(loaded_, "krea2 dit: weights are not loaded");
  if (!parked_ && !heap_.is_parked()) return;
  clear_graph_cache();
  const bool all_res = (resident_blocks_ >= arch_.layers);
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

void Krea2Dit::prepare_timesteps(std::span<const float> sigmas_t, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);
  const int steps = static_cast<int>(sigmas_t.size());
  TELA_CHECK(steps > 0, "krea2: empty timestep list");
  const int d = arch_.features;

  Bump m{};
  (void)m.alloc<__nv_bfloat16>(std::size_t(steps) * d);
  (void)m.alloc<__nv_bfloat16>(std::size_t(steps) * 6u * d);
  (void)m.alloc<__nv_bfloat16>(d);
  (void)m.alloc<__nv_bfloat16>(6u * d);

  const std::uintptr_t old_base = reinterpret_cast<std::uintptr_t>(step_arena_.at(0));
  if (m.bytes() > step_arena_.capacity()) step_arena_.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(step_arena_.at(0)) != old_base) clear_graph_cache();

  Bump b = Bump::over(step_arena_.at(0), step_arena_.capacity());
  t_all_dev_ = b.alloc<__nv_bfloat16>(std::size_t(steps) * d);
  tvec_all_dev_ = b.alloc<__nv_bfloat16>(std::size_t(steps) * 6u * d);
  t_slot_dev_ = b.alloc<__nv_bfloat16>(d);
  tvec_slot_dev_ = b.alloc<__nv_bfloat16>(6u * d);
  prepared_steps_ = steps;

  std::vector<__nv_bfloat16> host_emb(std::size_t(steps) * arch_.tdim);
  for (int s = 0; s < steps; ++s) {
    build_timestep_embedding_256(sigmas_t[std::size_t(s)], host_emb.data() + std::size_t(s) * arch_.tdim);
  }

  auto run_ts = [&](nn::Ctx& c) {
    auto sc = c.scope();
    auto emb_in = c.alloc<__nv_bfloat16>(steps, arch_.tdim);
    auto h1 = c.alloc<__nv_bfloat16>(steps, d);
    auto t_gelu = c.alloc<__nv_bfloat16>(steps, d);

    if (!c.is_measuring()) {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(emb_in.data, host_emb.data(), host_emb.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
    }
    fixed_.tmlp_0.forward(c, emb_in, h1);
    if (!c.is_measuring()) kernels::gelu_tanh_inplace(h1.data, std::size_t(steps) * d, stream);
    nn::Tensor<__nv_bfloat16> t_out{t_all_dev_, steps, d};
    fixed_.tmlp_2.forward(c, h1, t_out);
    if (!c.is_measuring()) {
      CUDA_CHECK(cudaMemcpyAsync(t_gelu.data, t_all_dev_, std::size_t(steps) * d * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      kernels::gelu_tanh_inplace(t_gelu.data, std::size_t(steps) * d, stream);
    }
    nn::Tensor<__nv_bfloat16> tvec_out{tvec_all_dev_, steps, 6 * d};
    fixed_.tproj_1.forward(c, t_gelu, tvec_out);
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_ts(meas);
  if (meas.total_bytes() > scratch_.capacity()) {
    scratch_.resize(meas.total_bytes());
    clear_graph_cache();
  }
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_ts(ctx);
}

void Krea2Dit::prepare_conditioning(int slot_idx, const CondSpec& spec, cudaStream_t stream) {
  TELA_CHECK(slot_idx >= 0 && slot_idx < 2, "krea2: invalid cond slot");
  TELA_CHECK(spec.l_text > 0 && spec.taps_host != nullptr, "krea2: invalid text taps conditioning");
  TELA_CHECK(spec.lat_h > 0 && spec.lat_w > 0 && (spec.lat_h % arch_.patch) == 0 && (spec.lat_w % arch_.patch) == 0,
             "krea2: invalid latent shape (must be divisible by patch=2)");
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);

  const int l_text = spec.l_text;
  const int grid_h = spec.lat_h / arch_.patch;
  const int grid_w = spec.lat_w / arch_.patch;
  const int img_tokens = grid_h * grid_w;
  const int total_tokens = l_text + img_tokens;
  const int d = arch_.features;
  const int td = arch_.txtdim;
  constexpr int half = k_head_dim / 2;

  std::vector<float> cos_host, sin_host;
  build_krea2_rope_3d(l_text, grid_h, grid_w, cos_host, sin_host);

  CondSlotState& cs = cond_slots_[static_cast<std::size_t>(slot_idx)];
  const std::uintptr_t old_base = reinterpret_cast<std::uintptr_t>(cs.arena.at(0));

  Bump m{};
  (void)m.alloc<__nv_bfloat16>(std::size_t(l_text) * d);
  (void)m.alloc<float>(std::size_t(total_tokens) * half);
  (void)m.alloc<float>(std::size_t(total_tokens) * half);

  cs.arena.resize(m.bytes());
  if (reinterpret_cast<std::uintptr_t>(cs.arena.at(0)) != old_base) clear_graph_cache();

  Bump b = Bump::over(cs.arena.at(0), cs.arena.capacity());
  cs.context_dev = b.alloc<__nv_bfloat16>(std::size_t(l_text) * d);
  cs.rope_cos_dev = b.alloc<float>(std::size_t(total_tokens) * half);
  cs.rope_sin_dev = b.alloc<float>(std::size_t(total_tokens) * half);
  cs.l_text = l_text;
  cs.lat_h = spec.lat_h;
  cs.lat_w = spec.lat_w;

  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(cs.rope_cos_dev, cos_host.data(), cos_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cs.rope_sin_dev, sin_host.data(), sin_host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  }

  // 一次性在采样前跑完 txtfusion (2× layerwise_blocks + 12-layer projector + 2× refiner_blocks) + txtmlp
  auto run_txtfusion = [&](nn::Ctx& c) {
    auto sc = c.scope();
    auto taps_buf = c.alloc<__nv_bfloat16>(l_text * arch_.txtlayers, td);
    if (!c.is_measuring()) {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(taps_buf.data, spec.taps_host,
                                 std::size_t(l_text) * arch_.txtlayers * td * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
    }
    for (int i = 0; i < 2; ++i) {
      run_txtfusion_block(c, fixed_.layerwise_blocks[static_cast<std::size_t>(i)], arch_, taps_buf, l_text,
                          arch_.txtlayers);
    }

    auto refined = c.alloc<__nv_bfloat16>(l_text, td);
    if (!c.is_measuring()) {
      kernels::project_12_layers(taps_buf.data, fixed_.projector_w, refined.data, l_text, td, stream);
    }
    for (int i = 0; i < 2; ++i) {
      run_txtfusion_block(c, fixed_.refiner_blocks[static_cast<std::size_t>(i)], arch_, refined, 1, l_text);
    }

    auto norm_txt = c.alloc<__nv_bfloat16>(l_text, td);
    auto mid_txt = c.alloc<__nv_bfloat16>(l_text, d);
    if (!c.is_measuring()) {
      kernels::zero_rms_norm_f32w(refined.data, fixed_.txtmlp_norm, norm_txt.data, l_text, td, k_eps, stream);
    }
    fixed_.txtmlp_1.forward(c, norm_txt, mid_txt);
    if (!c.is_measuring()) {
      kernels::gelu_tanh_inplace(mid_txt.data, std::size_t(l_text) * d, stream);
    }
    nn::Tensor<__nv_bfloat16> ctx_out{cs.context_dev, l_text, d};
    fixed_.txtmlp_3.forward(c, mid_txt, ctx_out);
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_txtfusion(meas);
  if (meas.total_bytes() > scratch_.capacity()) {
    scratch_.resize(meas.total_bytes());
    clear_graph_cache();
  }
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_txtfusion(ctx);
  cs.ready = true;
}

void Krea2Dit::run_step_impl(nn::Ctx& c, const CondSlotState& cs, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                             bool all_resident, void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  auto sc = c.scope();
  const int d = arch_.features;
  const int qd = arch_.q_dim();
  const int kvd = arch_.kv_dim();
  const int grid_h = cs.lat_h / arch_.patch;
  const int grid_w = cs.lat_w / arch_.patch;
  const int img_tokens = grid_h * grid_w;
  const int total_tokens = cs.l_text + img_tokens;
  const int chunk_rows = linear_chunk_rows(format_);

  // 1. 拼装 combined = [context (l_text, D); first(patchify(z)) (img_tokens, D)]
  auto h = c.alloc<__nv_bfloat16>(total_tokens, d);
  if (!c.is_measuring()) {
    CUDA_CHECK(cudaMemcpyAsync(h.data, cs.context_dev, std::size_t(cs.l_text) * d * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, c.stream));
  }
  {
    auto in_sc = c.scope();
    auto img_in = c.alloc<__nv_bfloat16>(img_tokens, arch_.patch_channels());
    if (!c.is_measuring()) {
      kernels::patchify_2x2_chw_to_tokens(z_chw_f32_dev, img_in.data, arch_.channels, cs.lat_h, cs.lat_w, c.stream);
    }
    nn::Tensor<__nv_bfloat16> img_dst{h.data + std::size_t(cs.l_text) * d, img_tokens, d};
    fixed_.first.forward(c, img_in, img_dst);
  }

  // 2. 28 层 SingleStreamBlock（支持融合 INT8 链式快路径与 BF16 / LoRA branch 通用路径）
  auto mod_f32 = c.alloc<float>(6, d);
  const bool can_fuse_i8 =
      (format_ == linear::Format::int8) && (d % 256 == 0) && (arch_.mlpdim % 256 == 0) && (total_tokens <= chunk_rows);

  auto run_block = [&](int blk_idx, const std::byte* blk_base) {
    const BlockLayout& blk = blocks_[static_cast<std::size_t>(blk_idx)];
    const bool fused_i8 = can_fuse_i8 && (blk.qkvg.format == linear::Format::int8) &&
                          (blk.wo.format == linear::Format::int8) && (blk.gate_up.format == linear::Format::int8) &&
                          (blk.down.format == linear::Format::int8) && blk.qkvg.branch.empty() &&
                          blk.wo.branch.empty() && blk.gate_up.branch.empty() && blk.down.branch.empty();

    const auto* mod_lin = reinterpret_cast<const __nv_bfloat16*>(blk_base + blk.mod_lin);
    const auto* prenorm = reinterpret_cast<const float*>(blk_base + blk.prenorm_scale);
    const auto* postnorm = reinterpret_cast<const float*>(blk_base + blk.postnorm_scale);
    const auto* qnorm = reinterpret_cast<const float*>(blk_base + blk.qnorm_scale);
    const auto* knorm = reinterpret_cast<const float*>(blk_base + blk.knorm_scale);

    const nn::Linear qkvg_lin = bind_slot(blk_base, blk.qkvg, chunk_rows);
    const nn::Linear wo_lin = bind_slot(blk_base, blk.wo, chunk_rows);
    const nn::Linear gu_lin = bind_slot(blk_base, blk.gate_up, chunk_rows);
    const nn::Linear down_lin = bind_slot(blk_base, blk.down, chunk_rows);

    const float* const prescale = mod_f32.data + std::size_t(0) * d;
    const float* const preshift = mod_f32.data + std::size_t(1) * d;
    const float* const pregate = mod_f32.data + std::size_t(2) * d;
    const float* const postscale = mod_f32.data + std::size_t(3) * d;
    const float* const postshift = mod_f32.data + std::size_t(4) * d;
    const float* const postgate = mod_f32.data + std::size_t(5) * d;

    if (!c.is_measuring()) {
      kernels::add_mod_bf16_to_f32(tvec_slot_dev_, mod_lin, mod_f32.data, 6 * d, c.stream);
    }

    if (fused_i8) {
      auto blk_sc = c.scope();
      auto mlp_in_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, total_tokens, d));
      {
        auto attn_sc = c.scope();
        auto attn_out = c.alloc<__nv_bfloat16>(total_tokens, d);
        auto g_buf = c.alloc<__nv_bfloat16>(total_tokens, d);
        {
          auto qkv_sc = c.scope();
          auto qkv_in_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, total_tokens, d));
          auto qkvg_buf = c.alloc<__nv_bfloat16>(total_tokens, arch_.qkvg_rows());
          auto q_buf = c.alloc<__nv_bfloat16>(total_tokens, qd);
          auto k_buf = c.alloc<__nv_bfloat16>(total_tokens, kvd);
          auto v_buf = c.alloc<__nv_bfloat16>(total_tokens, kvd);
          if (!c.is_measuring()) {
            const linear::int8::CodedBuf qkv_in = linear::int8::coded_at(qkv_in_ws.data, total_tokens, d);
            kernels::zero_rms_ada_quant_int8(h.data, nullptr, nullptr, prenorm, prescale, preshift, qkv_in.codes,
                                             qkv_in.scale, total_tokens, d, k_eps, c.stream);
            linear::int8::multiply(qkv_in.view(), qkvg_lin.w, qkvg_buf.data, c.stream);
            kernels::split_qkvg_qknorm_rope_d128(qkvg_buf.data, q_buf.data, k_buf.data, v_buf.data, g_buf.data, qnorm,
                                                 knorm, cs.rope_cos_dev, cs.rope_sin_dev, total_tokens, arch_.heads,
                                                 arch_.kvheads, k_eps, c.stream);
            common_attn::AttnD128Args aa{};
            aa.q = q_buf.data;
            aa.k_cur = k_buf.data;
            aa.v_cur = v_buf.data;
            aa.out = attn_out.data;
            aa.batch = 1;
            aa.l_q = total_tokens;
            aa.l_pref = 0;
            aa.l_cur = total_tokens;
            aa.q_heads = arch_.heads;
            aa.kv_heads = arch_.kvheads;
            aa.causal = false;
            common_attn::attn_d128(aa, c.stream);
            kernels::mul_sigmoid_inplace(attn_out.data, g_buf.data, std::size_t(total_tokens) * d, c.stream);
          }
        }
        auto proj_out = c.alloc<__nv_bfloat16>(total_tokens, d);
        wo_lin.forward(c, attn_out, proj_out);
        if (!c.is_measuring()) {
          const linear::int8::CodedBuf mlp_in = linear::int8::coded_at(mlp_in_ws.data, total_tokens, d);
          kernels::zero_rms_ada_quant_int8(h.data, proj_out.data, pregate, postnorm, postscale, postshift, mlp_in.codes,
                                           mlp_in.scale, total_tokens, d, k_eps, c.stream);
        }
      }
      {
        auto mlp_sc = c.scope();
        auto mlp_out = c.alloc<__nv_bfloat16>(total_tokens, d);
        {
          auto fc_sc = c.scope();
          auto fc2_ws = c.alloc_ws(linear::int8::coded_bytes(linear::Input::plain, total_tokens, arch_.mlpdim));
          auto sq_ws = c.alloc_ws(linear::int8::swiglu_quant_scratch_bytes(total_tokens, arch_.mlpdim));
          if (!c.is_measuring()) {
            const linear::Coded mlp_in = linear::int8::coded_at(mlp_in_ws.data, total_tokens, d).view();
            const linear::Coded fc2_in =
                linear::int8::multiply_swiglu_quantize(mlp_in, gu_lin.w, fc2_ws.data, sq_ws.data, c.stream, nullptr);
            linear::int8::multiply(fc2_in, down_lin.w, mlp_out.data, c.stream);
          }
        }
        if (!c.is_measuring()) {
          kernels::residual_add(h.data, mlp_out.data, postgate, total_tokens, d, c.stream);
        }
      }
      return;
    }

    auto blk_sc = c.scope();
    auto x_norm = c.alloc<__nv_bfloat16>(total_tokens, d);
    {
      auto attn_sc = c.scope();
      if (!c.is_measuring()) {
        kernels::zero_rms_ada_bf16(h.data, prenorm, prescale, preshift, x_norm.data, total_tokens, d, k_eps, c.stream);
      }
      auto attn_out = c.alloc<__nv_bfloat16>(total_tokens, d);
      auto g_buf = c.alloc<__nv_bfloat16>(total_tokens, d);
      {
        auto qkv_sc = c.scope();
        auto qkvg_buf = c.alloc<__nv_bfloat16>(total_tokens, arch_.qkvg_rows());
        auto q_buf = c.alloc<__nv_bfloat16>(total_tokens, qd);
        auto k_buf = c.alloc<__nv_bfloat16>(total_tokens, kvd);
        auto v_buf = c.alloc<__nv_bfloat16>(total_tokens, kvd);
        qkvg_lin.forward(c, x_norm, qkvg_buf);
        if (!c.is_measuring()) {
          kernels::split_qkvg_qknorm_rope_d128(qkvg_buf.data, q_buf.data, k_buf.data, v_buf.data, g_buf.data, qnorm,
                                               knorm, cs.rope_cos_dev, cs.rope_sin_dev, total_tokens, arch_.heads,
                                               arch_.kvheads, k_eps, c.stream);
          common_attn::AttnD128Args aa{};
          aa.q = q_buf.data;
          aa.k_cur = k_buf.data;
          aa.v_cur = v_buf.data;
          aa.out = attn_out.data;
          aa.batch = 1;
          aa.l_q = total_tokens;
          aa.l_pref = 0;
          aa.l_cur = total_tokens;
          aa.q_heads = arch_.heads;
          aa.kv_heads = arch_.kvheads;
          aa.causal = false;
          common_attn::attn_d128(aa, c.stream);
          kernels::mul_sigmoid_inplace(attn_out.data, g_buf.data, std::size_t(total_tokens) * d, c.stream);
        }
      }
      auto proj_out = c.alloc<__nv_bfloat16>(total_tokens, d);
      wo_lin.forward(c, attn_out, proj_out);
      if (!c.is_measuring()) {
        kernels::residual_add(h.data, proj_out.data, pregate, total_tokens, d, c.stream);
        kernels::zero_rms_ada_bf16(h.data, postnorm, postscale, postshift, x_norm.data, total_tokens, d, k_eps, c.stream);
      }
    }
    {
      auto mlp_sc = c.scope();
      nn::Mlp mlp{};
      mlp.fc1 = gu_lin;
      mlp.fc2 = down_lin;
      mlp.act = nn::Activation::swiglu;
      mlp.chunk_rows = chunk_rows;
      mlp.swiglu_quant = true;
      auto mlp_out = c.alloc<__nv_bfloat16>(total_tokens, d);
      mlp.forward(c, x_norm, mlp_out);
      if (!c.is_measuring()) {
        kernels::residual_add(h.data, mlp_out.data, postgate, total_tokens, d, c.stream);
      }
    }
  };

  const auto* hbase = reinterpret_cast<const std::byte*>(heap_.base());
  if (c.is_measuring() || all_resident) {
    for (int i = 0; i < arch_.layers; ++i) {
      if (!c.is_measuring() && on_block) {
        throw_if_cancelled(cancel_flag_);
        on_block(on_block_ctx, i, arch_.layers);
      }
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
    }
  } else {
    for (int i = 0; i < resident_blocks_; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.layers);
      run_block(i, hbase + blocks_[static_cast<std::size_t>(i)].heap_offset);
    }
    Ring ring(ring_pieces_, ring_slots_, reinterpret_cast<std::byte*>(ring_arena_.at(0)), c.stream,
              heap_.stream_uploader());
    ring.prefetch();
    for (int i = resident_blocks_; i < arch_.layers; ++i) {
      throw_if_cancelled(cancel_flag_);
      if (on_block) on_block(on_block_ctx, i, arch_.layers);
      auto guard = ring.lease(i - resident_blocks_);
      auto* blk_dev = const_cast<std::byte*>(guard.ptr);
      const BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (!blk.f16_ranges.empty()) quant::cast_f16_ranges(blk.f16_ranges, blk_dev, c.stream);
      run_block(i, blk_dev);
    }
  }

  // 3. LastLayer（仅对图像 token 切片 [l_text .. l_text + img_tokens) 计算）+ Unpatchify 2x2
  {
    auto out_sc = c.scope();
    auto last_scale = c.alloc<float>(1, d);
    auto last_shift = c.alloc<float>(1, d);
    auto img_norm = c.alloc<__nv_bfloat16>(img_tokens, d);
    auto out_tok = c.alloc<__nv_bfloat16>(img_tokens, arch_.patch_channels());
    if (!c.is_measuring()) {
      kernels::compute_last_mod_f32(t_slot_dev_, fixed_.last_mod_lin, last_scale.data, last_shift.data, d, c.stream);
      kernels::zero_rms_ada_bf16(h.data + std::size_t(cs.l_text) * d, fixed_.last_norm, last_scale.data, last_shift.data,
                                 img_norm.data, img_tokens, d, k_eps, c.stream);
    }
    fixed_.last_linear.forward(c, img_norm, out_tok);
    if (!c.is_measuring()) {
      kernels::unpatchify_2x2_tokens_to_chw(out_tok.data, v_chw_f32_dev, arch_.channels, cs.lat_h, cs.lat_w, c.stream);
    }
  }
}

void Krea2Dit::evaluate_step(int slot_idx, int step_idx, const float* z_chw_f32_dev, float* v_chw_f32_dev,
                             plan::CudaGraph graph_mode, cudaStream_t stream,
                             void (*on_block)(void* ctx, int block, int total), void* on_block_ctx) {
  TELA_CHECK(slot_idx >= 0 && slot_idx < 2 && cond_slots_[static_cast<std::size_t>(slot_idx)].ready,
             "krea2: conditioning slot not prepared");
  TELA_CHECK(step_idx >= 0 && step_idx < prepared_steps_, "krea2: step index out of range");
  gpu::DeviceGuard dg(device_);
  ensure_restored(stream);

  const CondSlotState& cs = cond_slots_[static_cast<std::size_t>(slot_idx)];
  const int d = arch_.features;
  const int img_tokens = (cs.lat_h / arch_.patch) * (cs.lat_w / arch_.patch);
  const bool all_resident = (resident_blocks_ == arch_.layers);

  CUDA_CHECK(cudaMemcpyAsync(t_slot_dev_, t_all_dev_ + std::size_t(step_idx) * d, std::size_t(d) * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(tvec_slot_dev_, tvec_all_dev_ + std::size_t(step_idx) * 6u * d,
                             std::size_t(6) * d * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

  nn::Ctx meas = nn::Ctx::measure();
  run_step_impl(meas, cs, z_chw_f32_dev, v_chw_f32_dev, all_resident, nullptr, nullptr);
  const std::uintptr_t old_scratch = reinterpret_cast<std::uintptr_t>(scratch_.at(0));
  if (meas.total_bytes() > scratch_.capacity()) scratch_.resize(meas.total_bytes());
  if (reinterpret_cast<std::uintptr_t>(scratch_.at(0)) != old_scratch) clear_graph_cache();

  auto exec_once = [&] {
    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    run_step_impl(ctx, cs, z_chw_f32_dev, v_chw_f32_dev, all_resident, on_block, on_block_ctx);
  };

  const bool allow_graph =
      all_resident && graph_mode != plan::CudaGraph::off && stream != nullptr && on_block == nullptr;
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
      device_, cs.l_text, img_tokens, arch_.layers, arch_.features, arch_.heads, arch_.kvheads, arch_.mlpdim,
      linear_chunk_rows(format_), format_,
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
      reinterpret_cast<std::uintptr_t>(cs.context_dev),
      reinterpret_cast<std::uintptr_t>(cs.rope_cos_dev),
      reinterpret_cast<std::uintptr_t>(cs.rope_sin_dev),
      reinterpret_cast<std::uintptr_t>(t_slot_dev_),
      reinterpret_cast<std::uintptr_t>(tvec_slot_dev_),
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

}  // namespace tela::models::krea2
