#pragma once

#include "core/arena.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace tela::model {

enum class UpscalerBlockKind : std::uint8_t { res_block, temporal_conv };

struct LatentUpscalerConfig {
  int in_channels = 0;
  int channels = 0;
  int emb_channels = 0;
  int temporal_kernel = 0;
  int groups = 32;
  float gn_eps = 1e-5f;
  bool has_spatial_residual = false;
  std::vector<UpscalerBlockKind> in_blocks;
  std::vector<UpscalerBlockKind> out_blocks;
  std::size_t resident_weight_bytes = 0;
  std::size_t max_raw_conv_bytes = 0;
  std::size_t stream_weight_bytes = 0;
  std::size_t checkpoint_bytes = 0;

  int total_res_blocks() const noexcept {
    int n = 0;
    for (UpscalerBlockKind k : in_blocks) n += (k == UpscalerBlockKind::res_block) ? 1 : 0;
    for (UpscalerBlockKind k : out_blocks) n += (k == UpscalerBlockKind::res_block) ? 1 : 0;
    return n;
  }
};

struct SlabBounds {
  int t0 = 0;
  int t1 = 0;
  int a = 0;
  int b = 0;
  int pad_t = 0;
  int pad_t_back = 0;
  int t_offset = 0;
};

SlabBounds upscaler_slab_bounds(int t0, int slab, int total_t, int radius) noexcept;

struct UpscalerMemPlan {
  enum class Tier : std::uint8_t { resident_no_evict, stream_no_evict, stream_after_park, tight_slab1_fallback };
  Tier tier = Tier::resident_no_evict;
  bool resident = true;
  bool needs_park = false;
  int slab = 16;
  std::size_t activation_bytes = 0;
  std::size_t weight_bytes = 0;
  std::size_t total_vram_bytes = 0;
};

std::size_t upscaler_activation_bytes(const LatentUpscalerConfig& cfg, int t, int h1, int w1, int h2, int w2,
                                      int slab);

UpscalerMemPlan plan_upscaler_memory(const LatentUpscalerConfig& cfg, int t, int h1, int w1, int h2, int w2,
                                     std::size_t avail_no_evict_bytes, std::size_t avail_after_park_bytes);

struct UpscaleExecOpts {
  int device = 0;
  Arena* arena = nullptr;
  std::optional<std::size_t> avail_no_evict_bytes;
  std::optional<std::size_t> avail_after_park_bytes;
  std::size_t vram_budget_bytes = 0;
  std::function<void(std::size_t need_bytes)> on_need_park;
  std::function<void()> on_release_peer_pins;
  const std::atomic<bool>* cancel_flag = nullptr;
  int force_slab = 0;
  std::optional<bool> force_resident;
  std::optional<os::HostTier> force_host_tier;
  std::filesystem::path vae_checkpoint;
};

inline constexpr int k_refvsr_ref_short_edge = 768;
inline constexpr float k_refvsr_visual_aug = 0.999f;

std::vector<float> refvsr_sigma_schedule(float sigma, int steps, float shift = 12.0f);

class LatentUpscaler {
 public:
  static bool has_spatial_residual(const Safetensors& st) noexcept;
  static LatentUpscalerConfig probe(const Safetensors& st);
  static LatentUpscalerConfig probe(const std::filesystem::path& path);

  static std::vector<float> upscale(const std::filesystem::path& checkpoint, std::span<const float> video_latent,
                                    int t, int h1, int w1, int h2, int w2, const UpscaleExecOpts& opts,
                                    cudaStream_t stream);
};

}
