#include "models/common/wan_image_vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/common/fit.h"
#include "core/capacity.h"
#include "gpu/memory_plan.h"
#include "models/common/codec_retain.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::wan_img_vae {
namespace {

namespace wv = tela::wan_vae;
namespace wvd = tela::wan_vae::detail;
namespace wvo = tela::wan_vae::ops;

constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;
constexpr int k_auto_tile_pixel_threshold = 2'500'000;  // 超过 2.5MP（如 2K）自动分块
constexpr int k_default_tile_px = 512;
constexpr int k_default_overlap_px = 64;

struct TileGrid2D {
  vae::Tiles ty;
  vae::Tiles tx;
  int ny = 1;
  int nx = 1;
  int tile_h = 0;
  int tile_w = 0;
  bool tiled = false;
};

TileGrid2D build_grid(int height, int width, int spatial_ratio, int tile_px, int overlap_px) {
  if (tile_px <= 0 || (height <= tile_px && width <= tile_px)) {
    return {
        .ty = {.start = {0}, .length = {height}, .overlap = {}},
        .tx = {.start = {0}, .length = {width}, .overlap = {}},
        .ny = 1,
        .nx = 1,
        .tile_h = height,
        .tile_w = width,
        .tiled = false,
    };
  }
  const int align = spatial_ratio;
  const int eff_tile = std::max(align * 4, (tile_px / align) * align);
  const int eff_ov = std::max(0, std::min((overlap_px / align) * align, eff_tile - align));
  TileGrid2D g{};
  g.ty = vae::split_tiles(height, eff_ov, eff_tile, align);
  g.tx = vae::split_tiles(width, eff_ov, eff_tile, align);
  g.ny = int(g.ty.start.size());
  g.nx = int(g.tx.start.size());
  g.tile_h = g.ty.length[0];
  g.tile_w = g.tx.length[0];
  g.tiled = (g.ny * g.nx > 1);
  return g;
}

wvo::FeatherSpec feather_for(const TileGrid2D& g, int iy, int ix, int scale_div) {
  return {
      .y0 = g.ty.start[std::size_t(iy)] / scale_div,
      .x0 = g.tx.start[std::size_t(ix)] / scale_div,
      .ov_top = iy > 0 ? g.ty.overlap[std::size_t(iy - 1)] / scale_div : 0,
      .ov_bottom = iy + 1 < g.ny ? g.ty.overlap[std::size_t(iy)] / scale_div : 0,
      .ov_left = ix > 0 ? g.tx.overlap[std::size_t(ix - 1)] / scale_div : 0,
      .ov_right = ix + 1 < g.nx ? g.tx.overlap[std::size_t(ix)] / scale_div : 0,
  };
}

// 2D 3x3 卷积（支持残差相加、步距 2 降采样和 2x 最近邻上采样）。
void run_conv2d_res(nn::Ctx& c, const wvd::ConvWeights& w, const __nv_bfloat16* x, int h_in, int w_in, int stride,
                    int pad_top, int pad_left, __nv_bfloat16* out, cudaStream_t stream,
                    const __nv_bfloat16* residual = nullptr, bool nearest_up_2x = false) {
  auto sc = c.scope();
  const int h_out = nearest_up_2x ? (h_in * 2) : (stride == 1 ? h_in : (h_in / stride));
  const int w_out = nearest_up_2x ? (w_in * 2) : (stride == 1 ? w_in : (w_in / stride));
  const bool up2_ok = !nearest_up_2x || (stride == 1 && pad_top == 1 && pad_left == 1);
  if (up2_ok && conv::supports_bf16_3d(w.c_in, w.c_out)) {
    if (c.is_measuring()) return;
    conv::conv3d_bf16(
        {.x = x,
         .weight = w.w,
         .bias = w.b,
         .residual = residual,
         .out = out,
         .frames = 1,
         .h_in = h_in,
         .w_in = w_in,
         .h_out = h_out,
         .w_out = w_out,
         .c_in = w.c_in,
         .c_out = w.c_out,
         .kt = 1,
         .stride = stride,
         .pad_top = pad_top,
         .pad_left = pad_left,
         .nearest_up_2x = nearest_up_2x},
        stream);
    return;
  }

  const __nv_bfloat16* src_x = x;
  int eff_h = h_in;
  int eff_w = w_in;
  nn::Tensor<__nv_bfloat16> sp_up{};
  if (nearest_up_2x) {
    eff_h = h_in * 2;
    eff_w = w_in * 2;
    sp_up = c.alloc<__nv_bfloat16>(eff_h * eff_w, w.c_in);
    if (!c.is_measuring()) wvo::nearest_up_2d(x, sp_up.data, 1, h_in, w_in, w.c_in, stream);
    src_x = sp_up.data;
  }
  const int m = h_out * w_out;
  const int k = 9 * w.c_in;
  auto col = c.alloc<__nv_bfloat16>(m, k);
  auto y_f32 = c.alloc<float>(m, w.c_out);
  auto ws = c.alloc_ws(k_blas_ws_bytes);
  if (c.is_measuring()) return;
  conv::im2col_2d(src_x, col.data, eff_h, eff_w, w.c_in, stride, pad_top, pad_left, h_out, w_out, stream);
  wvd::run_bf16_gemm_f32(w.w, col.data, y_f32.data, m, w.c_out, k, 0.0f, ws, stream);
  wvo::f32_bias_to_bf16(y_f32.data, w.b, residual, out, m, w.c_out, stream);
}

void run_res_block_2d(nn::Ctx& c, const wvd::ResBlockWeights& b, const __nv_bfloat16* x, int h, int w,
                      __nv_bfloat16* out, cudaStream_t stream) {
  auto sc = c.scope();
  const int hw = h * w;
  const int c_in = b.norm1.c;
  const int c_out = b.norm2.c;

  auto tmp1 = c.alloc<__nv_bfloat16>(hw, std::max(c_in, c_out));
  auto tmp2 = c.alloc<__nv_bfloat16>(hw, c_out);
  if (!c.is_measuring()) wvo::rms_norm_3d(x, b.norm1.gamma, tmp1.data, hw, c_in, true, stream);
  run_conv2d_res(c, b.conv1, tmp1.data, h, w, 1, 1, 1, tmp2.data, stream);

  // rms_norm_3d 禁止原地覆写，写回 tmp1（不与 tmp2 重叠）
  if (!c.is_measuring()) wvo::rms_norm_3d(tmp2.data, b.norm2.gamma, tmp1.data, hw, c_out, true, stream);
  const __nv_bfloat16* skip = x;
  nn::Tensor<__nv_bfloat16> skip_buf{};
  if (b.shortcut.w != nullptr) {
    skip_buf = c.alloc<__nv_bfloat16>(hw, c_out);
    wvd::run_conv1x1(c, b.shortcut, x, hw, skip_buf.data, nullptr, stream);
    skip = skip_buf.data;
  }
  run_conv2d_res(c, b.conv2, tmp1.data, h, w, 1, 1, 1, out, stream, skip);
}

// 打包权重到一块设备 Arena，并将所有 3D kT=3 因果卷积（T=1 有效切片为最后切片 dt=kT-1）直接压成 2D 卷积权重。
struct Packer2D {
  const Safetensors* st = nullptr;
  Bump bump{};
  std::byte* host_base = nullptr;
  std::vector<float> tmp{};

  template <class T>
  T* host_ptr(const T* dev_ptr) const noexcept {
    if (!host_base || !dev_ptr) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev_ptr) - bump.base);
    return reinterpret_cast<T*>(host_base + off);
  }

  void norm(const std::string& key, int c, bool is_3d, wvd::NormWeights& out) {
    out.c = c;
    const float* dev = bump.alloc<float>(std::size_t(c));
    out.gamma = dev;
    if (!host_base) return;
    if (is_3d) expect_float(*st, key, {c, 1, 1, 1});
    else expect_float(*st, key, {c, 1, 1});
    read_into(*st, key, host_ptr(dev), std::size_t(c));
  }

  // 加载 2D 3x3 / 3D (kT x 3 x 3) / 1x1 卷积，单帧时只提取最后一个时间片 dt = kt - 1 存入 [c_out, kh, kw, c_in]。
  void conv2d_from_any(const std::string& prefix, int c_out, int c_in, int kt, int kh, int kw, bool is_3d,
                       wvd::ConvWeights& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.kt = 1;
    out.kh = kh;
    out.kw = kw;
    const std::size_t dst_elems = std::size_t(c_out) * c_in * kh * kw;
    const __nv_bfloat16* dev_w = bump.alloc<__nv_bfloat16>(dst_elems);
    const float* dev_b = bump.alloc<float>(std::size_t(c_out));
    out.w = dev_w;
    out.b = dev_b;
    if (!host_base) return;

    const std::string w_name = prefix + ".weight";
    const std::string b_name = prefix + ".bias";
    if (is_3d) expect_float(*st, w_name, {c_out, c_in, kt, kh, kw});
    else expect_float(*st, w_name, {c_out, c_in, kh, kw});
    expect_float(*st, b_name, {c_out});

    const std::size_t src_elems = std::size_t(c_out) * c_in * kt * kh * kw;
    tmp.resize(src_elems);
    read_into(*st, w_name, tmp.data(), src_elems);
    __nv_bfloat16* dst = host_ptr(dev_w);
    const int dt_last = kt - 1;
    if (kh == 1 && kw == 1) {
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          const std::size_t src_i = (std::size_t(co) * c_in + ci) * kt + dt_last;
          dst[std::size_t(co) * c_in + ci] = __float2bfloat16_rn(tmp[src_i]);
        }
      }
    } else {
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          for (int dh = 0; dh < kh; ++dh) {
            for (int dw = 0; dw < kw; ++dw) {
              const std::size_t src_i =
                  (((std::size_t(co) * c_in + ci) * kt + dt_last) * kh + dh) * kw + dw;
              const std::size_t dst_i = ((std::size_t(co) * kh + dh) * kw + dw) * c_in + ci;
              dst[dst_i] = __float2bfloat16_rn(tmp[src_i]);
            }
          }
        }
      }
    }
    read_into(*st, b_name, host_ptr(dev_b), std::size_t(c_out));
  }

  void res_block(const std::string& prefix, int in_c, int out_c, int kt, wvd::ResBlockWeights& out) {
    norm(prefix + ".residual.0.gamma", in_c, true, out.norm1);
    conv2d_from_any(prefix + ".residual.2", out_c, in_c, kt, 3, 3, true, out.conv1);
    norm(prefix + ".residual.3.gamma", out_c, true, out.norm2);
    conv2d_from_any(prefix + ".residual.6", out_c, out_c, kt, 3, 3, true, out.conv2);
    if (in_c != out_c) conv2d_from_any(prefix + ".shortcut", out_c, in_c, 1, 1, 1, true, out.shortcut);
  }

  void attn_block(const std::string& prefix, int c, wvd::AttnWeights& out) {
    norm(prefix + ".norm.gamma", c, false, out.norm);
    conv2d_from_any(prefix + ".to_qkv", c * 3, c, 1, 1, 1, false, out.to_qkv);
    conv2d_from_any(prefix + ".proj", c, c, 1, 1, 1, false, out.proj);
  }

  void latent_stats(const Config& cfg, const float*& mean_out, const float*& std_out) {
    const float* dev_m = bump.alloc<float>(std::size_t(cfg.z_dim));
    const float* dev_s = bump.alloc<float>(std::size_t(cfg.z_dim));
    mean_out = dev_m;
    std_out = dev_s;
    if (!host_base) return;
    float* hm = host_ptr(dev_m);
    float* hs = host_ptr(dev_s);
    if (cfg.kind == Kind::qwen21_wan22) {
      std::memcpy(hm, k_qwen21_latent_mean.data(), sizeof(float) * 64);
      std::memcpy(hs, k_qwen21_latent_std.data(), sizeof(float) * 64);
    } else {
      std::memcpy(hm, k_wan21_latent_mean.data(), sizeof(float) * 16);
      std::memcpy(hs, k_wan21_latent_std.data(), sizeof(float) * 16);
    }
  }
};

template <class WalkFn>
void upload_packed(const Safetensors& st, Arena& arena, cudaStream_t stream, WalkFn&& walk) {
  Packer2D meas{.st = &st, .bump = Bump::measure(), .host_base = nullptr};
  walk(meas);
  const std::size_t total_bytes = meas.bump.bytes();
  arena.resize(total_bytes);

  std::vector<std::byte> host_buf(total_bytes, std::byte{0});
  Packer2D fill{.st = &st, .bump = Bump::over(arena.at(0), arena.capacity()), .host_base = host_buf.data()};
  walk(fill);
  gpu::StreamSyncGuard sg(stream);
  CUDA_CHECK(cudaMemcpyAsync(arena.at(0), host_buf.data(), total_bytes, cudaMemcpyHostToDevice, stream));
}

int pick_tile_px(int full_h, int full_w, int spatial_ratio, std::size_t vram_budget_bytes, int device,
                 int force_tile_px) {
  if (force_tile_px > 0) return force_tile_px;
  if (std::int64_t(full_h) * std::int64_t(full_w) > k_auto_tile_pixel_threshold) return k_default_tile_px;
  // 粗略估算单帧解码峰值工作区，若剩余可用显存紧绷则自动分块。
  const std::size_t est_bytes = std::size_t(full_h) * std::size_t(full_w) * 144u * 6u;
  const std::size_t avail = vram::usable_bytes(device, 0, vram_budget_bytes);
  if (avail > 0 && est_bytes > avail / 2) return k_default_tile_px;
  (void)spatial_ratio;
  return 0;
}

}  // namespace

std::optional<Config> Config::probe(const Safetensors& st) {
  if (!st.has("conv1.weight") || !st.has("conv2.weight")) return std::nullopt;
  const TensorView& c1 = st.at("conv1.weight");
  const TensorView& c2 = st.at("conv2.weight");
  if (c1.shape.size() != 5 || c2.shape.size() != 5) return std::nullopt;

  Config cfg{};
  cfg.z_dim = int(c2.shape[0]);
  cfg.has_encoder = st.has("encoder.conv1.weight");
  cfg.has_decoder = st.has("decoder.conv1.weight");
  if (!cfg.has_encoder && !cfg.has_decoder) return std::nullopt;

  if (cfg.z_dim == 64 && st.has("decoder.upsamples.0.upsamples.0.residual.0.gamma")) {
    cfg.kind = Kind::qwen21_wan22;
    cfg.image_channels = cfg.has_encoder ? int(st.at("encoder.conv1.weight").shape[1]) : 4;
    cfg.spatial_ratio = 16;
    cfg.enc_dim = cfg.has_encoder ? int(st.at("encoder.conv1.weight").shape[0]) : 96;
    cfg.dec_dim = cfg.has_decoder ? int(st.at("decoder.head.2.weight").shape[1]) : 144;
    cfg.enc_res_blocks = 2;
    cfg.dec_res_blocks = 3;
    cfg.num_stages = 5;
    cfg.temporal_kernel = cfg.has_decoder ? int(st.at("decoder.conv1.weight").shape[2]) : 1;
    cfg.dim_mult = {1, 2, 4, 8, 8};
    cfg.temporal_downsample = {false, true, true, true};
    cfg.temporal_upsample = {true, true, true, false};
    return cfg;
  }

  if (cfg.z_dim == 16 && st.has("decoder.upsamples.0.residual.0.gamma")) {
    cfg.kind = Kind::wan21_16ch;
    cfg.image_channels = cfg.has_encoder ? int(st.at("encoder.conv1.weight").shape[1]) : 3;
    cfg.spatial_ratio = 8;
    cfg.enc_dim = cfg.has_encoder ? int(st.at("encoder.conv1.weight").shape[0]) : 96;
    cfg.dec_dim = cfg.has_decoder ? int(st.at("decoder.head.2.weight").shape[1]) : 96;
    cfg.enc_res_blocks = 2;
    cfg.dec_res_blocks = 3;
    cfg.num_stages = 4;
    cfg.temporal_kernel = cfg.has_decoder ? int(st.at("decoder.conv1.weight").shape[2]) : 3;
    cfg.dim_mult = {1, 2, 4, 4, 0};
    cfg.temporal_downsample = {false, true, true, false};
    cfg.temporal_upsample = {true, true, false, false};
    return cfg;
  }

  return std::nullopt;
}

WanImageVae::~WanImageVae() noexcept { release_vram(); }

void WanImageVae::release_encoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  enc_ = {};
  enc_loaded_ = false;
  if (!dec_loaded_) scratch_.release();
}

void WanImageVae::release_decoder() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  dec_arena_.release();
  dec_ = {};
  dec_loaded_ = false;
  if (!enc_loaded_) scratch_.release();
}

void WanImageVae::release_vram() noexcept {
  gpu::NothrowDeviceGuard dg(device_);
  enc_arena_.release();
  dec_arena_.release();
  scratch_.release();
  enc_ = {};
  dec_ = {};
  enc_loaded_ = false;
  dec_loaded_ = false;
}

void WanImageVae::load_encoder(const Safetensors& st, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  const auto probed = Config::probe(st);
  TELA_CHECK(probed && probed->has_encoder, "WanImageVae: checkpoint is not a supported Wan 2D VAE encoder");
  cfg_ = *probed;
  enc_ = {};

  upload_packed(st, enc_arena_, stream, [&](Packer2D& p) {
    const int kt = cfg_.temporal_kernel;
    p.conv2d_from_any("encoder.conv1", cfg_.enc_dim, cfg_.image_channels, kt, 3, 3, true, enc_.conv_in);
    enc_.stages.resize(std::size_t(cfg_.num_stages));

    if (cfg_.kind == Kind::qwen21_wan22) {
      int in_c = cfg_.enc_dim;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        const int out_c = cfg_.enc_dim * cfg_.dim_mult[std::size_t(s)];
        Stage2D& stg = enc_.stages[std::size_t(s)];
        stg.in_c = in_c;
        stg.out_c = out_c;
        stg.has_resample = (s < cfg_.num_stages - 1);
        stg.temporal = (s < cfg_.num_stages - 1) ? cfg_.temporal_downsample[std::size_t(s)] : false;
        stg.has_stage_shortcut = true;  // Down_ResidualBlock 始终有 avg_shortcut（含 stage 4）
        stg.blocks.resize(std::size_t(cfg_.enc_res_blocks));
        const std::string sp = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
        for (int r = 0; r < cfg_.enc_res_blocks; ++r) {
          p.res_block(sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, kt, stg.blocks[std::size_t(r)]);
        }
        if (stg.has_resample) {
          p.conv2d_from_any(sp + std::to_string(cfg_.enc_res_blocks) + ".resample.1", out_c, out_c, 1, 3, 3, false,
                            stg.resample);
        }
        in_c = out_c;
      }
      const int mid_c = cfg_.enc_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1)];
      p.res_block("encoder.middle.0", mid_c, mid_c, kt, enc_.mid0);
      p.attn_block("encoder.middle.1", mid_c, enc_.mid_attn);
      p.res_block("encoder.middle.2", mid_c, mid_c, kt, enc_.mid2);
      p.norm("encoder.head.0.gamma", mid_c, true, enc_.head_norm);
      p.conv2d_from_any("encoder.head.2", cfg_.z_dim * 2, mid_c, kt, 3, 3, true, enc_.conv_head);
    } else {
      // WanVAE 2.1 扁平下标：每个 stage 2 个 res + 1 个 downsample（末 stage 无 downsample）
      int flat_idx = 0;
      int in_c = cfg_.enc_dim;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        const int out_c = cfg_.enc_dim * cfg_.dim_mult[std::size_t(s)];
        Stage2D& stg = enc_.stages[std::size_t(s)];
        stg.in_c = in_c;
        stg.out_c = out_c;
        stg.has_resample = (s < cfg_.num_stages - 1);
        stg.temporal = false;
        stg.has_stage_shortcut = false;
        stg.blocks.resize(std::size_t(cfg_.enc_res_blocks));
        for (int r = 0; r < cfg_.enc_res_blocks; ++r) {
          p.res_block("encoder.downsamples." + std::to_string(flat_idx++), r == 0 ? in_c : out_c, out_c, kt,
                      stg.blocks[std::size_t(r)]);
        }
        if (stg.has_resample) {
          p.conv2d_from_any("encoder.downsamples." + std::to_string(flat_idx++) + ".resample.1", out_c, out_c, 1, 3, 3,
                            false, stg.resample);
        }
        in_c = out_c;
      }
      const int mid_c = cfg_.enc_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1)];
      p.res_block("encoder.middle.0", mid_c, mid_c, kt, enc_.mid0);
      p.attn_block("encoder.middle.1", mid_c, enc_.mid_attn);
      p.res_block("encoder.middle.2", mid_c, mid_c, kt, enc_.mid2);
      p.norm("encoder.head.0.gamma", mid_c, true, enc_.head_norm);
      p.conv2d_from_any("encoder.head.2", cfg_.z_dim * 2, mid_c, kt, 3, 3, true, enc_.conv_head);
    }
    p.conv2d_from_any("conv1", cfg_.z_dim * 2, cfg_.z_dim * 2, 1, 1, 1, true, enc_.conv1);
    p.latent_stats(cfg_, enc_.mean, enc_.std_dev);
  });
  enc_loaded_ = true;
}

void WanImageVae::load_decoder(const Safetensors& st, cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  const auto probed = Config::probe(st);
  TELA_CHECK(probed && probed->has_decoder, "WanImageVae: checkpoint is not a supported Wan 2D VAE decoder");
  cfg_ = *probed;
  dec_ = {};

  upload_packed(st, dec_arena_, stream, [&](Packer2D& p) {
    const int kt = cfg_.temporal_kernel;
    const int mid_c = cfg_.dec_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1)];
    p.conv2d_from_any("conv2", cfg_.z_dim, cfg_.z_dim, 1, 1, 1, true, dec_.conv2);
    p.conv2d_from_any("decoder.conv1", mid_c, cfg_.z_dim, kt, 3, 3, true, dec_.conv_in);
    p.res_block("decoder.middle.0", mid_c, mid_c, kt, dec_.mid0);
    p.attn_block("decoder.middle.1", mid_c, dec_.mid_attn);
    p.res_block("decoder.middle.2", mid_c, mid_c, kt, dec_.mid2);

    dec_.stages.resize(std::size_t(cfg_.num_stages));
    if (cfg_.kind == Kind::qwen21_wan22) {
      int in_c = mid_c;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        const int out_c = cfg_.dec_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1 - s)];
        Stage2D& stg = dec_.stages[std::size_t(s)];
        stg.in_c = in_c;
        stg.out_c = out_c;
        stg.has_resample = (s < cfg_.num_stages - 1);
        stg.temporal = (s < cfg_.num_stages - 1) ? cfg_.temporal_upsample[std::size_t(s)] : false;
        stg.has_stage_shortcut = stg.has_resample;  // Up_ResidualBlock 仅 up_flag==true 时有 DupUp3D
        stg.blocks.resize(std::size_t(cfg_.dec_res_blocks));
        const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
        for (int r = 0; r < cfg_.dec_res_blocks; ++r) {
          p.res_block(sp + std::to_string(r), r == 0 ? in_c : out_c, out_c, kt, stg.blocks[std::size_t(r)]);
        }
        if (stg.has_resample) {
          p.conv2d_from_any(sp + std::to_string(cfg_.dec_res_blocks) + ".resample.1", out_c, out_c, 1, 3, 3, false,
                            stg.resample);
        }
        in_c = out_c;
      }
    } else {
      // WanVAE 2.1 扁平下标：upsample 通道折半（out_c / 2），下一 stage 第 0 个 res 块再通过 shortcut 变回目标 out_c！
      int flat_idx = 0;
      int cur_c = mid_c;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        const int stage_c = cfg_.dec_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1 - s)];
        Stage2D& stg = dec_.stages[std::size_t(s)];
        stg.in_c = cur_c;
        stg.has_resample = (s < cfg_.num_stages - 1);
        stg.temporal = false;
        stg.has_stage_shortcut = false;
        stg.blocks.resize(std::size_t(cfg_.dec_res_blocks));
        for (int r = 0; r < cfg_.dec_res_blocks; ++r) {
          p.res_block("decoder.upsamples." + std::to_string(flat_idx++), r == 0 ? cur_c : stage_c, stage_c, kt,
                      stg.blocks[std::size_t(r)]);
        }
        if (stg.has_resample) {
          const int up_out_c = stage_c / 2;
          p.conv2d_from_any("decoder.upsamples." + std::to_string(flat_idx++) + ".resample.1", up_out_c, stage_c, 1, 3,
                            3, false, stg.resample);
          stg.out_c = up_out_c;
          cur_c = up_out_c;
        } else {
          stg.out_c = stage_c;
          cur_c = stage_c;
        }
      }
    }
    const int head_c = cfg_.dec_dim * cfg_.dim_mult[0];
    p.norm("decoder.head.0.gamma", head_c, true, dec_.head_norm);
    p.conv2d_from_any("decoder.head.2", cfg_.image_channels, head_c, kt, 3, 3, true, dec_.conv_head);
    p.latent_stats(cfg_, dec_.mean, dec_.std_dev);
  });
  dec_loaded_ = true;
}

std::vector<float> WanImageVae::encode_rgb_u8(const std::uint8_t* rgb_u8, int h, int w, std::size_t vram_budget_bytes,
                                              cudaStream_t stream, int force_tile_px) {
  TELA_CHECK(enc_loaded_, "WanImageVae::encode_rgb_u8: encoder not loaded");
  TELA_CHECK(rgb_u8 != nullptr && h > 0 && w > 0, "WanImageVae::encode_rgb_u8: invalid input");
  TELA_CHECK((h % cfg_.spatial_ratio) == 0 && (w % cfg_.spatial_ratio) == 0,
             "WanImageVae::encode_rgb_u8: dimensions must be divisible by spatial_ratio");
  gpu::DeviceGuard dg(device_);

  const int lat_h = h / cfg_.spatial_ratio;
  const int lat_w = w / cfg_.spatial_ratio;
  const int eff_tile = pick_tile_px(h, w, cfg_.spatial_ratio, vram_budget_bytes, device_, force_tile_px);
  const TileGrid2D grid = build_grid(h, w, cfg_.spatial_ratio, eff_tile, k_default_overlap_px);

  Arena img_dev;
  const std::size_t img_bytes = std::size_t(h) * w * 3;
  img_dev.resize(img_bytes);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(img_dev.at(0), rgb_u8, img_bytes, cudaMemcpyHostToDevice, stream));
  }

  Arena out_dev;
  const std::size_t lat_elems = std::size_t(cfg_.z_dim) * lat_h * lat_w;
  out_dev.resize(lat_elems * sizeof(float));
  auto* latent_chw = reinterpret_cast<float*>(out_dev.at(0));

  auto run_enc_tile = [&](nn::Ctx& c, int y0, int x0, int th, int tw, const wvo::FeatherSpec& feather,
                          float* weight_acc) {
    auto sc = c.scope();
    const int th_lat = th / cfg_.spatial_ratio;
    const int tw_lat = tw / cfg_.spatial_ratio;

    std::size_t max_elems = std::size_t(th) * tw * cfg_.enc_dim;
    {
      int ch_h = th, ch_w = tw;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        max_elems = std::max(max_elems, std::size_t(ch_h) * ch_w * enc_.stages[std::size_t(s)].out_c);
        if (enc_.stages[std::size_t(s)].has_resample) {
          ch_h /= 2;
          ch_w /= 2;
        }
      }
      max_elems = std::max(max_elems, std::size_t(th_lat) * tw_lat * (cfg_.z_dim * 2));
    }

    auto x_in = c.alloc<__nv_bfloat16>(th * tw, cfg_.image_channels);
    auto* ping = static_cast<__nv_bfloat16*>(c.alloc_ws(max_elems * sizeof(__nv_bfloat16)).data);
    auto* pong = static_cast<__nv_bfloat16*>(c.alloc_ws(max_elems * sizeof(__nv_bfloat16)).data);

    if (!c.is_measuring()) {
      ops::image_u8_to_hwc_bf16(reinterpret_cast<const std::uint8_t*>(img_dev.at(0)), x_in.data, h, w, 3, y0, x0, th,
                                tw, cfg_.image_channels, stream);
    }
    run_conv2d_res(c, enc_.conv_in, x_in.data, th, tw, 1, 1, 1, ping, stream);

    __nv_bfloat16* cur = ping;
    __nv_bfloat16* alt = pong;
    int ch = th, cw = tw;
    for (int s = 0; s < cfg_.num_stages; ++s) {
      const Stage2D& stg = enc_.stages[std::size_t(s)];
      auto stg_sc = c.scope();
      // 保留 stage 输入供 AvgDown3D 快捷分支使用（不能被中间 res 块覆写！）
      __nv_bfloat16* stage_in = cur;
      __nv_bfloat16* r_in = cur;
      nn::Tensor<__nv_bfloat16> stage_copy{};
      if (stg.has_stage_shortcut) {
        stage_copy = c.alloc<__nv_bfloat16>(ch * cw, stg.in_c);
        if (!c.is_measuring()) {
          CUDA_CHECK(cudaMemcpyAsync(stage_copy.data, cur, std::size_t(ch) * cw * stg.in_c * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream));
        }
        stage_in = stage_copy.data;
      }
      for (std::size_t r = 0; r < stg.blocks.size(); ++r) {
        run_res_block_2d(c, stg.blocks[r], r_in, ch, cw, alt, stream);
        std::swap(r_in, alt);
      }
      if (stg.has_resample) {
        run_conv2d_res(c, stg.resample, r_in, ch, cw, 2, 0, 0, alt, stream);
        if (stg.has_stage_shortcut && !c.is_measuring()) {
          wvo::avg_down_3d(stage_in, alt, 1, ch, cw, stg.in_c, stg.out_c, stg.temporal ? 2 : 1, 2, true, stream);
        }
        ch /= 2;
        cw /= 2;
        cur = alt;
        alt = r_in;
      } else {
        if (stg.has_stage_shortcut && !c.is_measuring()) {
          wvo::avg_down_3d(stage_in, r_in, 1, ch, cw, stg.in_c, stg.out_c, 1, 1, true, stream);
        }
        cur = r_in;
      }
    }

    run_res_block_2d(c, enc_.mid0, cur, ch, cw, alt, stream);
    wvd::run_attn_block(c, enc_.mid_attn, alt, 1, ch, cw, cur, stream);
    run_res_block_2d(c, enc_.mid2, cur, ch, cw, alt, stream);

    const int mid_c = enc_.head_norm.c;
    if (!c.is_measuring()) wvo::rms_norm_3d(alt, enc_.head_norm.gamma, cur, ch * cw, mid_c, true, stream);
    run_conv2d_res(c, enc_.conv_head, cur, ch, cw, 1, 1, 1, alt, stream);

    auto mu_f32 = c.alloc<float>(ch * cw, cfg_.z_dim);
    wvd::run_conv1x1_f32(c, enc_.conv1, alt, ch * cw, cfg_.z_dim, mu_f32.data, stream);
    if (!c.is_measuring()) {
      ops::norm_latent_2d(mu_f32.data, enc_.conv1.b, enc_.mean, enc_.std_dev, latent_chw, weight_acc, lat_h, lat_w, ch,
                          cw, cfg_.z_dim, feather, grid.tiled, stream);
    }
  };

  auto run_all = [&](nn::Ctx& c) {
    auto outer = c.scope();
    auto weight_acc = grid.tiled ? c.alloc<float>(lat_h, lat_w) : nn::Tensor<float>{};
    if (!c.is_measuring() && grid.tiled) {
      CUDA_CHECK(cudaMemsetAsync(latent_chw, 0, lat_elems * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(weight_acc.data, 0, weight_acc.bytes(), stream));
    }
    for (int iy = 0; iy < grid.ny; ++iy) {
      for (int ix = 0; ix < grid.nx; ++ix) {
        if (!c.is_measuring()) throw_if_cancelled(cancel_flag_);
        const int y0 = grid.ty.start[std::size_t(iy)];
        const int x0 = grid.tx.start[std::size_t(ix)];
        const int th = grid.ty.length[std::size_t(iy)];
        const int tw = grid.tx.length[std::size_t(ix)];
        const wvo::FeatherSpec f = feather_for(grid, iy, ix, cfg_.spatial_ratio);
        run_enc_tile(c, y0, x0, th, tw, f, grid.tiled ? weight_acc.data : nullptr);
        if (c.is_measuring()) return;
      }
    }
    if (!c.is_measuring() && grid.tiled) {
      wvo::normalize_feathered(latent_chw, weight_acc.data, cfg_.z_dim, 1, lat_h, lat_w, stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_all(meas);
  if (meas.total_bytes() > scratch_.capacity()) scratch_.resize(meas.total_bytes());
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_all(ctx);

  std::vector<float> out_host(lat_elems);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), latent_chw, lat_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }
  return out_host;
}

std::vector<float> WanImageVae::decode_device_f32(const float* latent_chw_dev, int lat_h, int lat_w,
                                                  std::size_t vram_budget_bytes, cudaStream_t stream,
                                                  int force_tile_px) {
  TELA_CHECK(dec_loaded_, "WanImageVae::decode_device: decoder not loaded");
  TELA_CHECK(latent_chw_dev != nullptr && lat_h > 0 && lat_w > 0, "WanImageVae::decode_device: invalid input");
  gpu::DeviceGuard dg(device_);

  const int full_h = lat_h * cfg_.spatial_ratio;
  const int full_w = lat_w * cfg_.spatial_ratio;
  const int eff_tile = pick_tile_px(full_h, full_w, cfg_.spatial_ratio, vram_budget_bytes, device_, force_tile_px);
  const TileGrid2D grid = build_grid(full_h, full_w, cfg_.spatial_ratio, eff_tile, k_default_overlap_px);

  const std::size_t rgb_elems = std::size_t(3) * full_h * full_w;
  Arena rgb_dev;
  rgb_dev.resize(rgb_elems * sizeof(float));
  auto* rgb_chw = reinterpret_cast<float*>(rgb_dev.at(0));

  auto run_dec_tile = [&](nn::Ctx& c, int y0_px, int x0_px, int th_px, int tw_px, const wvo::FeatherSpec& feather,
                          float* weight_acc) {
    auto sc = c.scope();
    const int th_lat = th_px / cfg_.spatial_ratio;
    const int tw_lat = tw_px / cfg_.spatial_ratio;
    const int y0_lat = y0_px / cfg_.spatial_ratio;
    const int x0_lat = x0_px / cfg_.spatial_ratio;

    const int mid_c = cfg_.dec_dim * cfg_.dim_mult[std::size_t(cfg_.num_stages - 1)];
    std::size_t max_elems = std::size_t(th_lat) * tw_lat * mid_c;
    {
      int ch_h = th_lat, ch_w = tw_lat;
      for (int s = 0; s < cfg_.num_stages; ++s) {
        const Stage2D& stg = dec_.stages[std::size_t(s)];
        const int blk_c = stg.blocks[0].norm2.c;
        max_elems = std::max(max_elems, std::size_t(ch_h) * ch_w * blk_c);
        if (stg.has_resample) {
          ch_h *= 2;
          ch_w *= 2;
          max_elems = std::max(max_elems, std::size_t(ch_h) * ch_w * stg.out_c);
        }
      }
      max_elems = std::max(max_elems, std::size_t(th_px) * tw_px * dec_.head_norm.c);
    }

    auto z_tile = c.alloc<__nv_bfloat16>(th_lat * tw_lat, cfg_.z_dim);
    auto z_c2 = c.alloc<__nv_bfloat16>(th_lat * tw_lat, cfg_.z_dim);
    if (!c.is_measuring()) {
      ops::denorm_latent_2d(latent_chw_dev, dec_.mean, dec_.std_dev, z_tile.data, lat_h, lat_w, y0_lat, x0_lat, th_lat,
                            tw_lat, cfg_.z_dim, stream);
    }
    wvd::run_conv1x1(c, dec_.conv2, z_tile.data, th_lat * tw_lat, z_c2.data, nullptr, stream);

    auto* ping = static_cast<__nv_bfloat16*>(c.alloc_ws(max_elems * sizeof(__nv_bfloat16)).data);
    auto* pong = static_cast<__nv_bfloat16*>(c.alloc_ws(max_elems * sizeof(__nv_bfloat16)).data);

    run_conv2d_res(c, dec_.conv_in, z_c2.data, th_lat, tw_lat, 1, 1, 1, ping, stream);
    run_res_block_2d(c, dec_.mid0, ping, th_lat, tw_lat, pong, stream);
    wvd::run_attn_block(c, dec_.mid_attn, pong, 1, th_lat, tw_lat, ping, stream);
    run_res_block_2d(c, dec_.mid2, ping, th_lat, tw_lat, pong, stream);

    __nv_bfloat16* cur = pong;
    __nv_bfloat16* alt = ping;
    int ch = th_lat, cw = tw_lat;
    for (int s = 0; s < cfg_.num_stages; ++s) {
      const Stage2D& stg = dec_.stages[std::size_t(s)];
      auto stg_sc = c.scope();
      __nv_bfloat16* stage_in = cur;
      nn::Tensor<__nv_bfloat16> stage_copy{};
      if (stg.has_stage_shortcut) {
        stage_copy = c.alloc<__nv_bfloat16>(ch * cw, stg.in_c);
        if (!c.is_measuring()) {
          CUDA_CHECK(cudaMemcpyAsync(stage_copy.data, cur, std::size_t(ch) * cw * stg.in_c * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream));
        }
        stage_in = stage_copy.data;
      }
      __nv_bfloat16* r_in = cur;
      for (std::size_t r = 0; r < stg.blocks.size(); ++r) {
        run_res_block_2d(c, stg.blocks[r], r_in, ch, cw, alt, stream);
        std::swap(r_in, alt);
      }
      if (stg.has_resample) {
        run_conv2d_res(c, stg.resample, r_in, ch, cw, 1, 1, 1, alt, stream, nullptr, true);
        if (stg.has_stage_shortcut && !c.is_measuring()) {
          wvo::dup_up_3d(stage_in, alt, 1, ch, cw, stg.in_c, stg.out_c, stg.temporal ? 2 : 1, 2, true, true, stream);
        }
        ch *= 2;
        cw *= 2;
        cur = alt;
        alt = r_in;
      } else {
        cur = r_in;
      }
    }

    const int head_c = dec_.head_norm.c;
    if (!c.is_measuring()) wvo::rms_norm_3d(cur, dec_.head_norm.gamma, alt, ch * cw, head_c, true, stream);
    auto out_hwc = c.alloc<__nv_bfloat16>(ch * cw, cfg_.image_channels);
    run_conv2d_res(c, dec_.conv_head, alt, ch, cw, 1, 1, 1, out_hwc.data, stream);
    if (!c.is_measuring()) {
      ops::hwc_bf16_to_rgb_f32(out_hwc.data, rgb_chw, weight_acc, full_h, full_w, ch, cw, cfg_.image_channels, feather,
                               grid.tiled, stream);
    }
  };

  auto run_all = [&](nn::Ctx& c) {
    auto outer = c.scope();
    auto weight_acc = grid.tiled ? c.alloc<float>(full_h, full_w) : nn::Tensor<float>{};
    if (!c.is_measuring() && grid.tiled) {
      CUDA_CHECK(cudaMemsetAsync(rgb_chw, 0, rgb_elems * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(weight_acc.data, 0, weight_acc.bytes(), stream));
    }
    for (int iy = 0; iy < grid.ny; ++iy) {
      for (int ix = 0; ix < grid.nx; ++ix) {
        if (!c.is_measuring()) throw_if_cancelled(cancel_flag_);
        const int y0 = grid.ty.start[std::size_t(iy)];
        const int x0 = grid.tx.start[std::size_t(ix)];
        const int th = grid.ty.length[std::size_t(iy)];
        const int tw = grid.tx.length[std::size_t(ix)];
        const wvo::FeatherSpec f = feather_for(grid, iy, ix, 1);
        run_dec_tile(c, y0, x0, th, tw, f, grid.tiled ? weight_acc.data : nullptr);
        if (c.is_measuring()) return;
      }
    }
    if (!c.is_measuring() && grid.tiled) {
      wvo::normalize_feathered(rgb_chw, weight_acc.data, 1, 3, full_h, full_w, stream);
    }
  };

  nn::Ctx meas = nn::Ctx::measure();
  run_all(meas);
  if (meas.total_bytes() > scratch_.capacity()) scratch_.resize(meas.total_bytes());
  nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
  run_all(ctx);

  std::vector<float> out_host(rgb_elems);
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), rgb_chw, rgb_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }
  return out_host;
}

std::vector<std::uint8_t> WanImageVae::decode_device(const float* latent_chw_dev, int lat_h, int lat_w,
                                                     std::size_t vram_budget_bytes, cudaStream_t stream,
                                                     int force_tile_px) {
  const std::vector<float> rgb_f32 =
      decode_device_f32(latent_chw_dev, lat_h, lat_w, vram_budget_bytes, stream, force_tile_px);
  const int full_h = lat_h * cfg_.spatial_ratio;
  const int full_w = lat_w * cfg_.spatial_ratio;
  const std::size_t hw = std::size_t(full_h) * full_w;
  std::vector<std::uint8_t> out(hw * 3);
  for (std::size_t i = 0; i < hw; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float v = rgb_f32[std::size_t(c) * hw + i];
      const float f = std::clamp((v + 1.0f) * 0.5f, 0.0f, 1.0f) * 255.0f;
      out[i * 3 + std::size_t(c)] = static_cast<std::uint8_t>(std::clamp(int(f + 0.5f), 0, 255));
    }
  }
  return out;
}

}  // namespace tela::models::wan_img_vae
