#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/common/fit.h"
#include "models/wan_vae/kernels/ops.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace tela::wan_vae {

inline constexpr int k_cache_t = 2;
inline constexpr int k_spatial_ratio = 16;
inline constexpr int k_temporal_ratio = 4;
inline constexpr int k_patch_channels = 12;
inline constexpr int k_default_z_dim = 48;

inline constexpr std::array<float, 48> k_latent_mean = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f,  0.0174f,  0.1838f,  0.1557f,
    -0.1382f,  0.0542f,  0.2813f,  0.0891f,  0.1570f, -0.0098f,  0.0375f, -0.1825f,
    -0.2246f, -0.1207f, -0.0698f,  0.5109f,  0.2665f, -0.2108f, -0.2158f,  0.2502f,
    -0.2055f, -0.0322f,  0.1109f,  0.1567f, -0.0729f,  0.0899f, -0.2799f, -0.1230f,
    -0.0313f, -0.1649f,  0.0117f,  0.0723f, -0.2839f, -0.2083f, -0.0520f,  0.3748f,
     0.0152f,  0.1957f,  0.1433f, -0.2944f,  0.3573f, -0.0548f, -0.1681f, -0.0667f,
};

inline constexpr std::array<float, 48> k_latent_std = {
     0.4765f,  1.0364f,  0.4514f,  1.1677f,  0.5313f,  0.4990f,  0.4818f,  0.5013f,
     0.8158f,  1.0344f,  0.5894f,  1.0901f,  0.6885f,  0.6165f,  0.8454f,  0.4978f,
     0.5759f,  0.3523f,  0.7135f,  0.6804f,  0.5833f,  1.4146f,  0.8986f,  0.5659f,
     0.7069f,  0.5338f,  0.4889f,  0.4917f,  0.4069f,  0.4999f,  0.6866f,  0.4093f,
     0.5709f,  0.6065f,  0.6415f,  0.4944f,  0.5726f,  1.2042f,  0.5458f,  1.6887f,
     0.3971f,  1.0600f,  0.3943f,  0.5537f,  0.5444f,  0.4089f,  0.7468f,  0.7744f,
};

struct Config {
  int z_dim = k_default_z_dim;
  int enc_dim = 160;
  int dec_dim = 64;
  int enc_res_blocks = 2;
  int dec_res_blocks = 3;
  std::array<int, 4> dim_mult = {1, 2, 4, 4};
  std::array<bool, 3> temporal_downsample = {false, true, true};
  std::array<bool, 3> temporal_upsample = {true, true, false};
  bool use_ema = false;
  bool is_student = false;
  bool has_encoder = false;
  bool has_decoder = false;

  static Config load(const Safetensors& st);
};

static_assert(std::is_trivially_copyable_v<Config>);

enum class CacheKind : std::uint8_t { empty, rep, frames };

struct CacheSlot {
  __nv_bfloat16* data = nullptr;
  int h = 0;
  int w = 0;
  int c = 0;
  int max_frames = k_cache_t;
  int frames = 0;
  CacheKind kind = CacheKind::empty;
};

class StreamState {
 public:
  StreamState() = default;
  ~StreamState() noexcept;
  StreamState(const StreamState&) = delete;
  StreamState& operator=(const StreamState&) = delete;
  StreamState(StreamState&& other) noexcept;
  StreamState& operator=(StreamState&& other) noexcept;

  void reset(cudaStream_t stream);
  void release(cudaStream_t stream = nullptr) noexcept;

  bool started() const noexcept { return started_; }
  std::size_t arena_bytes() const noexcept { return arena_.capacity(); }
  std::uintptr_t arena_address() const noexcept { return reinterpret_cast<std::uintptr_t>(arena_.at(0)); }

  void ensure_configured(const Config& cfg, bool is_decoder, int num_tiles, int tile_h, int tile_w, int device,
                         cudaStream_t stream);
  std::span<CacheSlot> tile_slots(int tile_idx);
  void mark_started() noexcept { started_ = true; }

 private:
  struct Key {
    int device = -1;
    int num_tiles = 0;
    int tile_h = 0;
    int tile_w = 0;
    int z_dim = 0;
    int base_dim = 0;
    int res_blocks = 0;
    std::array<int, 4> dim_mult = {};
    std::array<bool, 3> temporal = {};
    bool is_decoder = false;

    bool operator==(const Key&) const = default;
  };

  Arena arena_;
  std::vector<CacheSlot> slots_;
  Key key_{};
  int slots_per_tile_ = 0;
  bool configured_ = false;
  bool started_ = false;
};

namespace detail {

struct ConvWeights {
  const __nv_bfloat16* w = nullptr;
  const float* b = nullptr;
  int c_out = 0;
  int c_in = 0;
  int kt = 1;
  int kh = 1;
  int kw = 1;
};

struct NormWeights {
  const float* gamma = nullptr;
  int c = 0;
};

struct ResBlockWeights {
  NormWeights norm1{};
  NormWeights norm2{};
  ConvWeights conv1{};
  ConvWeights conv2{};
  ConvWeights shortcut{};
};

struct AttnWeights {
  NormWeights norm{};
  ConvWeights to_qkv{};
  ConvWeights proj{};
};

struct ResampleWeights {
  ConvWeights spatial{};
  ConvWeights time_conv{};
  bool has_time = false;
};

struct StageWeights {
  std::vector<ResBlockWeights> blocks;
  ResampleWeights resample{};
  int in_c = 0;
  int out_c = 0;
  bool has_resample = false;
  bool temporal = false;
};

struct EncoderWeights {
  ConvWeights conv_in{};
  ConvWeights conv_head{};
  ConvWeights conv1{};
  std::array<StageWeights, 4> stages;
  ResBlockWeights mid0{};
  ResBlockWeights mid2{};
  AttnWeights mid_attn{};
  NormWeights head_norm{};
  const float* mean = nullptr;
  const float* std_dev = nullptr;
};

struct DecoderWeights {
  ConvWeights conv2{};
  ConvWeights conv_in{};
  ConvWeights conv_head{};
  ResBlockWeights mid0{};
  ResBlockWeights mid2{};
  AttnWeights mid_attn{};
  std::array<StageWeights, 4> stages;
  NormWeights head_norm{};
  const float* mean = nullptr;
  const float* std_dev = nullptr;
};

struct TileGrid {
  vae::Tiles ty;
  vae::Tiles tx;
  int ny = 1;
  int nx = 1;
  int tile_h = 0;
  int tile_w = 0;
  bool tiled = false;
};

void load_encoder_weights(const Safetensors& st, const Config& cfg, Arena& arena, EncoderWeights& out,
                          cudaStream_t stream);
void load_decoder_weights(const Safetensors& st, const Config& cfg, Arena& arena, DecoderWeights& out,
                          cudaStream_t stream);

TileGrid build_tile_grid(int height, int width, int tile_px, int overlap_px);
ops::FeatherSpec feather_for_tile(const TileGrid& grid, int iy, int ix, int scale_div);

std::vector<CacheSlot> carve_temp_slots(nn::Ctx& c, const Config& cfg, bool is_decoder, int tile_h, int tile_w);
CacheSlot* prepare_tile_slots(const nn::Ctx& c, StreamState* state, std::vector<CacheSlot>& temp_slots, int tile_idx);

void update_causal_cache(CacheSlot& slot, const __nv_bfloat16* x, int frames, int h, int w, cudaStream_t stream);

void run_bf16_gemm_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int m, int n, int k, float beta,
                       nn::Workspace ws, cudaStream_t stream);

void run_conv1x1(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int rows, __nv_bfloat16* out,
                 const __nv_bfloat16* residual, cudaStream_t stream);

void run_conv1x1_f32(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int rows, int c_out_limit,
                     float* out_f32, cudaStream_t stream);

void run_conv2d(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int frames, int h_in, int w_in, int stride,
                int pad_top, int pad_left, __nv_bfloat16* out, cudaStream_t stream, bool nearest_up_2x = false);

void run_causal_conv3d(nn::Ctx& c, const ConvWeights& w, const __nv_bfloat16* x, int frames, int h, int w_dim,
                       __nv_bfloat16* out, CacheSlot* slot, bool update_cache, bool interleave_t2,
                       cudaStream_t stream, const __nv_bfloat16* residual = nullptr);

void run_res_block(nn::Ctx& c, const ResBlockWeights& b, const __nv_bfloat16* x, int frames, int h, int w,
                   __nv_bfloat16* out, CacheSlot* slots, int& slot_idx, bool update_cache, cudaStream_t stream);

const __nv_bfloat16* run_stage_blocks(nn::Ctx& c, const StageWeights& stage, const __nv_bfloat16* x_in, int t_in,
                                      int h_in, int w_in, __nv_bfloat16* out, CacheSlot* slots, int& slot_idx,
                                      bool update_cache, cudaStream_t stream);

void run_attn_block(nn::Ctx& c, const AttnWeights& a, const __nv_bfloat16* x, int frames, int h, int w,
                    __nv_bfloat16* out, cudaStream_t stream);

}

class Encoder {
 public:
  static std::unique_ptr<Encoder> load(const std::filesystem::path& path, cudaStream_t stream);
  ~Encoder() noexcept;
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  const Config& config() const noexcept;

  std::size_t scratch_bytes(int frames, int height, int width, bool has_external_state = false, int tile_px = 0) const;
  std::size_t frame_scratch_bytes(int height, int width, int tile_px = 0) const;

  void encode(nn::Ctx& c, const float* rgb_tchw, int frames, int height, int width, float* latent_cthw,
              StreamState* state, cudaStream_t stream, int tile_px = 0) const;

  void encode_frame(nn::Ctx& c, const float* rgb_chw, int height, int width, float* latent_chw, cudaStream_t stream,
                    int tile_px = 0) const;

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

class Decoder {
 public:
  static std::unique_ptr<Decoder> load(const std::filesystem::path& path, cudaStream_t stream);
  ~Decoder() noexcept;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  void free_vram(cudaStream_t stream);
  bool is_loaded() const noexcept;
  const Config& config() const noexcept;

  static int output_frames(int lat_t, const StreamState* state = nullptr) noexcept;
  std::size_t scratch_bytes(int lat_t, int lat_h, int lat_w, bool has_external_state = false, int tile_px = 0) const;

  void decode(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
              StreamState* state, cudaStream_t stream, int tile_px = 0) const;

 private:
  struct Impl;
  explicit Decoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}
