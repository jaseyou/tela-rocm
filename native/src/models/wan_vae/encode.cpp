#include "models/wan_vae/wan_vae.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>

namespace tela::wan_vae {
namespace {

constexpr int k_default_enc_tile_px = 512;
constexpr int k_enc_tile_overlap_px = 64;
constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

void run_downsample_time(nn::Ctx& c, const detail::ConvWeights& time_conv, const __nv_bfloat16* x, int frames, int h,
                         int w, __nv_bfloat16* out, CacheSlot* slot, bool run_time_conv, bool update_cache,
                         cudaStream_t stream) {
  const int hw = h * w;
  const std::size_t frame_elems = std::size_t(hw) * time_conv.c_in;
  if (!run_time_conv) {
    if (!c.is_measuring()) {
      if (out != x) {
        CUDA_CHECK(cudaMemcpyAsync(out, x, std::size_t(frames) * frame_elems * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
      if (update_cache && slot != nullptr) detail::update_causal_cache(*slot, x, frames, h, w, stream);
    }
    return;
  }

  TELA_CHECK(frames >= 2 && (frames % 2 == 0), "wan_vae::Encoder: temporal downsample requires even frames >= 2");
  auto sc = c.scope();
  const int t_out = frames / 2;
  auto y_f32 = c.alloc<float>(t_out * hw, time_conv.c_out);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;

  TELA_CHECK(slot != nullptr && slot->kind == CacheKind::frames && slot->frames >= 1,
             "wan_vae::Encoder: missing temporal cache in downsample3d");
  const std::size_t out_frame = std::size_t(hw) * time_conv.c_out;
  const std::size_t tap_stride = std::size_t(time_conv.c_out) * time_conv.c_in;
  for (int to = 0; to < t_out; ++to) {
    const __nv_bfloat16* src_frames[3] = {
        (to == 0) ? slot->data : (x + std::size_t(2 * to - 1) * frame_elems),
        x + std::size_t(2 * to) * frame_elems,
        x + std::size_t(2 * to + 1) * frame_elems,
    };
    for (int dt = 0; dt < 3; ++dt) {
      detail::run_bf16_gemm_f32(time_conv.w + std::size_t(dt) * tap_stride, src_frames[dt],
                                y_f32.data + std::size_t(to) * out_frame, hw, time_conv.c_out, time_conv.c_in,
                                (dt == 0) ? 0.0f : 1.0f, ws, stream);
    }
  }
  ops::f32_bias_to_bf16(y_f32.data, time_conv.b, nullptr, out, t_out * hw, time_conv.c_out, stream);
  if (update_cache) detail::update_causal_cache(*slot, x, frames, h, w, stream);
}

void run_down_stage(nn::Ctx& c, const detail::StageWeights& stage, const __nv_bfloat16* x_in, int t_in, int h_in,
                    int w_in, __nv_bfloat16* out, CacheSlot* slots, int& slot_idx, bool is_first_chunk,
                    bool update_cache, cudaStream_t stream) {
  auto sc = c.scope();
  const __nv_bfloat16* cur =
      detail::run_stage_blocks(c, stage, x_in, t_in, h_in, w_in, out, slots, slot_idx, update_cache, stream);

  const int h_out = stage.has_resample ? (h_in / 2) : h_in;
  const int w_out = stage.has_resample ? (w_in / 2) : w_in;
  if (stage.has_resample) {
    if (!stage.temporal) {
      detail::run_conv2d(c, stage.resample.spatial, cur, t_in, h_in, w_in, 2, 0, 0, out, stream);
    } else {
      auto sp = c.alloc<__nv_bfloat16>(t_in * h_out * w_out, stage.out_c);
      detail::run_conv2d(c, stage.resample.spatial, cur, t_in, h_in, w_in, 2, 0, 0, sp.data, stream);
      CacheSlot* ts = slots != nullptr ? &slots[slot_idx++] : nullptr;
      const bool run_time = !is_first_chunk && t_in >= 2;
      run_downsample_time(c, stage.resample.time_conv, sp.data, t_in, h_out, w_out, out, ts, run_time, update_cache,
                          stream);
    }
  }

  if (!c.is_measuring()) {
    const int factor_t = stage.temporal ? 2 : 1;
    const int factor_s = stage.has_resample ? 2 : 1;
    ops::avg_down_3d(x_in, out, t_in, h_in, w_in, stage.in_c, stage.out_c, factor_t, factor_s, true, stream);
  }
}

void run_encoder_chunk(nn::Ctx& c, const Config& cfg, const detail::EncoderWeights& w, const __nv_bfloat16* x_patch,
                       int t_chunk, int ph, int pw, float* mu_f32, CacheSlot* slots, bool is_first_chunk,
                       bool update_cache, cudaStream_t stream) {
  auto sc = c.scope();
  int slot_idx = 0;
  int t = t_chunk;
  int h = ph;
  int wd = pw;

  const int mid_c = cfg.enc_dim * cfg.dim_mult[3];
  const int head_c = cfg.z_dim * 2;
  std::size_t ping_elems = std::size_t(t) * h * wd * cfg.enc_dim;
  std::size_t pong_elems = 0;
  {
    int pt = t, phs = h, pws = wd;
    for (int s = 0; s < 4; ++s) {
      const detail::StageWeights& stg = w.stages[std::size_t(s)];
      if (stg.has_resample) {
        if (stg.temporal && !is_first_chunk) pt /= 2;
        phs /= 2;
        pws /= 2;
      }
      const std::size_t elems = std::size_t(pt) * phs * pws * stg.out_c;
      if ((s & 1) == 0) pong_elems = std::max(pong_elems, elems);
      else ping_elems = std::max(ping_elems, elems);
    }
    const std::size_t mid_elems = std::size_t(pt) * phs * pws * std::max(mid_c, head_c);
    ping_elems = std::max(ping_elems, mid_elems);
    pong_elems = std::max(pong_elems, mid_elems);
  }
  auto* ping = static_cast<__nv_bfloat16*>(c.alloc_ws(ping_elems * sizeof(__nv_bfloat16)).data);
  auto* pong = static_cast<__nv_bfloat16*>(c.alloc_ws(pong_elems * sizeof(__nv_bfloat16)).data);

  CacheSlot* s_in = slots != nullptr ? &slots[slot_idx++] : nullptr;
  detail::run_causal_conv3d(c, w.conv_in, x_patch, t, h, wd, ping, s_in, update_cache, false, stream);

  __nv_bfloat16* cur = ping;
  __nv_bfloat16* alt = pong;
  for (int s = 0; s < 4; ++s) {
    const detail::StageWeights& stg = w.stages[std::size_t(s)];
    const int t_next = (stg.has_resample && stg.temporal && !is_first_chunk) ? (t / 2) : t;
    const int h_next = stg.has_resample ? (h / 2) : h;
    const int w_next = stg.has_resample ? (wd / 2) : wd;
    run_down_stage(c, stg, cur, t, h, wd, alt, slots, slot_idx, is_first_chunk, update_cache, stream);
    std::swap(cur, alt);
    t = t_next;
    h = h_next;
    wd = w_next;
  }

  detail::run_res_block(c, w.mid0, cur, t, h, wd, alt, slots, slot_idx, update_cache, stream);
  std::swap(cur, alt);
  detail::run_attn_block(c, w.mid_attn, cur, t, h, wd, alt, stream);
  std::swap(cur, alt);
  detail::run_res_block(c, w.mid2, cur, t, h, wd, alt, slots, slot_idx, update_cache, stream);
  std::swap(cur, alt);

  if (!c.is_measuring()) ops::rms_norm_3d(cur, w.head_norm.gamma, alt, t * h * wd, mid_c, true, stream);
  std::swap(cur, alt);
  CacheSlot* s_head = slots != nullptr ? &slots[slot_idx++] : nullptr;
  detail::run_causal_conv3d(c, w.conv_head, cur, t, h, wd, alt, s_head, update_cache, false, stream);
  detail::run_conv1x1_f32(c, w.conv1, alt, t * h * wd, cfg.z_dim, mu_f32, stream);
}

void encode_impl(nn::Ctx& c, const Config& cfg, const detail::EncoderWeights& w, int device, const float* rgb_tchw,
                 int frames, int height, int width, float* latent_cthw, StreamState* state, bool stateless_frame,
                 int tile_px, cudaStream_t stream) {
  TELA_CHECK(frames > 0 && height > 0 && width > 0, "wan_vae::Encoder: invalid dimensions");
  TELA_CHECK(height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
             "wan_vae::Encoder: height and width must be multiples of 16");
  const bool fresh = stateless_frame || (state == nullptr) || !state->started();
  if (stateless_frame) {
    TELA_CHECK(frames == 1, "wan_vae::Encoder::encode_frame: expects 1 frame");
  } else if (fresh) {
    TELA_CHECK((frames - 1) % k_temporal_ratio == 0, "wan_vae::Encoder: fresh clip frames must satisfy (T-1)%4==0");
  } else {
    TELA_CHECK(frames % k_temporal_ratio == 0, "wan_vae::Encoder: continuation frames must be a multiple of 4");
  }
  if (!c.is_measuring()) {
    TELA_CHECK(rgb_tchw != nullptr && latent_cthw != nullptr, "wan_vae::Encoder: null I/O buffer");
  }

  const int eff_tile = tile_px > 0 ? tile_px : k_default_enc_tile_px;
  const detail::TileGrid grid = detail::build_tile_grid(height, width, eff_tile, k_enc_tile_overlap_px);
  const int lat_t = fresh ? (1 + (frames - 1) / k_temporal_ratio) : (frames / k_temporal_ratio);
  const int full_h_lat = height / k_spatial_ratio;
  const int full_w_lat = width / k_spatial_ratio;
  const int th_lat = grid.tile_h / k_spatial_ratio;
  const int tw_lat = grid.tile_w / k_spatial_ratio;
  const int ph = grid.tile_h / 2;
  const int pw = grid.tile_w / 2;

  if (!c.is_measuring() && state != nullptr) {
    state->ensure_configured(cfg, false, grid.ny * grid.nx, ph, pw, device, stream);
  }

  auto outer = c.scope();
  auto weight_acc = grid.tiled ? c.alloc<float>(full_h_lat, full_w_lat) : nn::Tensor<float>{};
  if (!c.is_measuring() && grid.tiled) {
    const std::size_t lat_bytes = std::size_t(cfg.z_dim) * lat_t * full_h_lat * full_w_lat * sizeof(float);
    CUDA_CHECK(cudaMemsetAsync(latent_cthw, 0, lat_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(weight_acc.data, 0, weight_acc.bytes(), stream));
  }

  std::vector<CacheSlot> temp_slots;
  if (!stateless_frame && state == nullptr) temp_slots = detail::carve_temp_slots(c, cfg, false, ph, pw);

  const int max_t_chunk = (fresh && frames == 1) ? 1 : k_temporal_ratio;
  auto x_patch = c.alloc<__nv_bfloat16>(max_t_chunk * ph * pw, k_patch_channels);
  auto mu_f32 = c.alloc<float>(th_lat * tw_lat, cfg.z_dim);

  const std::size_t rgb_frame_elems = std::size_t(3) * height * width;
  for (int iy = 0; iy < grid.ny; ++iy) {
    for (int ix = 0; ix < grid.nx; ++ix) {
      const int tile_idx = iy * grid.nx + ix;
      CacheSlot* slots = stateless_frame ? nullptr : detail::prepare_tile_slots(c, state, temp_slots, tile_idx);

      const int y0 = grid.ty.start[std::size_t(iy)];
      const int x0 = grid.tx.start[std::size_t(ix)];
      const ops::FeatherSpec feather = detail::feather_for_tile(grid, iy, ix, k_spatial_ratio);

      for (int ci = 0; ci < lat_t; ++ci) {
        const bool is_first = fresh && (ci == 0);
        const int f0 = fresh ? (ci == 0 ? 0 : 1 + (ci - 1) * k_temporal_ratio) : (ci * k_temporal_ratio);
        const int tc = is_first ? 1 : k_temporal_ratio;
        if (!c.is_measuring()) {
          ops::patchify2(rgb_tchw + std::size_t(f0) * rgb_frame_elems, x_patch.data, tc, height, width, y0, x0,
                         grid.tile_h, grid.tile_w, stream);
        }
        run_encoder_chunk(c, cfg, w, x_patch.data, tc, ph, pw, mu_f32.data, slots, is_first, !stateless_frame, stream);
        if (!c.is_measuring()) {
          float* w_ptr = (grid.tiled && ci == 0) ? weight_acc.data : nullptr;
          ops::normalize_latent(mu_f32.data, w.conv1.b, w.mean, w.std_dev, latent_cthw, w_ptr, ci, lat_t, full_h_lat,
                                full_w_lat, th_lat, tw_lat, cfg.z_dim, feather, grid.tiled, stream);
        }
      }
      if (c.is_measuring()) break;
    }
    if (c.is_measuring()) break;
  }

  if (!c.is_measuring() && grid.tiled) {
    ops::normalize_feathered(latent_cthw, weight_acc.data, cfg.z_dim, lat_t, full_h_lat, full_w_lat, stream);
  }
  if (!c.is_measuring() && !stateless_frame && state != nullptr) state->mark_started();
}

}

struct Encoder::Impl {
  Config cfg{};
  int device = -1;
  Arena weights_arena;
  detail::EncoderWeights w{};
  bool loaded = false;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weights_arena.release();
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Encoder::~Encoder() noexcept = default;

std::unique_ptr<Encoder> Encoder::load(const std::filesystem::path& path, cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard dg(dev);
  const Safetensors st(path);
  auto impl = std::make_unique<Impl>();
  impl->cfg = Config::load(st);
  impl->device = dev;
  detail::load_encoder_weights(st, impl->cfg, impl->weights_arena, impl->w, stream);
  impl->loaded = true;
  return std::unique_ptr<Encoder>(new Encoder(std::move(impl)));
}

void Encoder::free_vram(cudaStream_t stream) {
  if (!impl_ || !impl_->loaded) return;
  gpu::DeviceGuard dg(impl_->device);
  gpu::drain_teardown(stream);
  impl_->weights_arena.release();
  impl_->loaded = false;
}

bool Encoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const Config& Encoder::config() const noexcept { return impl_->cfg; }

std::size_t Encoder::scratch_bytes(int frames, int height, int width, bool has_external_state, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Encoder: weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  StreamState dummy;
  if (has_external_state && frames % k_temporal_ratio == 0) dummy.mark_started();
  encode_impl(m, impl_->cfg, impl_->w, impl_->device, nullptr, frames, height, width, nullptr,
              has_external_state ? &dummy : nullptr, false, tile_px, nullptr);
  return m.total_bytes();
}

std::size_t Encoder::frame_scratch_bytes(int height, int width, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Encoder: weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  encode_impl(m, impl_->cfg, impl_->w, impl_->device, nullptr, 1, height, width, nullptr, nullptr, true, tile_px,
              nullptr);
  return m.total_bytes();
}

void Encoder::encode(nn::Ctx& c, const float* rgb_tchw, int frames, int height, int width, float* latent_cthw,
                     StreamState* state, cudaStream_t stream, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Encoder: weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  encode_impl(c, impl_->cfg, impl_->w, impl_->device, rgb_tchw, frames, height, width, latent_cthw, state, false,
              tile_px, s);
}

void Encoder::encode_frame(nn::Ctx& c, const float* rgb_chw, int height, int width, float* latent_chw,
                           cudaStream_t stream, int tile_px) const {
  TELA_CHECK(is_loaded(), "wan_vae::Encoder: weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  encode_impl(c, impl_->cfg, impl_->w, impl_->device, rgb_chw, 1, height, width, latent_chw, nullptr, true, tile_px, s);
}

}
