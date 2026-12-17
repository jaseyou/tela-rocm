#pragma once

#include "core/bump.h"
#include "models/common/fit.h"

#include <cuda_fp16.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::vae {

inline constexpr int k_clip_length = 17;
inline constexpr int k_token_drop = 3;
inline constexpr int k_vae_ratio = 16;
inline constexpr int k_vae_ratio_t = 4;
inline constexpr int k_tile_size = 256;
inline constexpr int k_latent_channels = 24;
inline constexpr int k_ring_slots = 2;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

inline constexpr float k_imagenet_mean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float k_imagenet_std[3] = {0.229f, 0.224f, 0.225f};

inline constexpr std::array<float, k_latent_channels> k_default_latents_mean = {
    0.858090341091156f,   -0.9606591463088989f, 1.0661640167236328f,  -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

inline constexpr std::array<float, k_latent_channels> k_default_latents_std = {
    1.2223774194717407f,  1.2767263650894165f,  1.68317747116088865f, 1.7549455165863037f,
    1.5636216402053833f,  2.194143533706665f,   0.96531379222869875f, 1.05698859691619875f,
    0.841948926448822f,   0.7729952931404114f,  1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f,  0.44988900423049925f, 0.7197399735450745f,  0.69362932443618775f,
    2.961095094680786f,   2.7694199085235595f,  3.0496184825897215f,  2.1088054180145265f,
    3.276226282119751f,   3.1627357006073f,     2.28168129920959475f, 2.6127843856811525f,
};

inline bool aligned16(const void* p) noexcept {
  return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

struct VitFp16Layer {
  __half *qkv_w = nullptr, *qkv_b = nullptr, *out_w = nullptr, *out_b = nullptr;
  __half *w1_w = nullptr, *w1_b = nullptr, *w2_w = nullptr, *w2_b = nullptr;

  static VitFp16Layer carve(Bump& b, int dim, int ff_dim) {
    const int qkv_dim = dim * 3, ff_w1_dim = ff_dim * 2;
    return {
        .qkv_w = b.alloc<__half>(std::size_t(qkv_dim) * dim, 128),
        .qkv_b = b.alloc<__half>(qkv_dim, 128),
        .out_w = b.alloc<__half>(std::size_t(dim) * dim, 128),
        .out_b = b.alloc<__half>(dim, 128),
        .w1_w = b.alloc<__half>(std::size_t(ff_w1_dim) * dim, 128),
        .w1_b = b.alloc<__half>(ff_w1_dim, 128),
        .w2_w = b.alloc<__half>(std::size_t(dim) * ff_dim, 128),
        .w2_b = b.alloc<__half>(dim, 128),
    };
  }
};

struct VitStaticDims {
  int layers = 0, dim = 0, reg_tokens = 0, proj_out_dim = 0;
  std::size_t align_f32 = 256, align_f16 = 256;
};

template <class StaticT>
inline void carve_vit_static(Bump& b, StaticT& s, const VitStaticDims& d) {
  const std::size_t vec_l = std::size_t(d.layers) * d.dim;
  using ProjBiasT = std::remove_pointer_t<decltype(s.proj_out_b)>;
  const std::size_t bias_align = std::is_same_v<ProjBiasT, __half> ? d.align_f16 : d.align_f32;
  s.post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels, d.align_f32);
  s.post_q_b = b.alloc<float>(k_latent_channels, d.align_f32);
  s.x_emb_w = b.alloc<float>(std::size_t(d.dim) * k_latent_channels, d.align_f32);
  s.x_emb_b = b.alloc<float>(d.dim, d.align_f32);
  s.reg_tokens = b.alloc<float>(std::size_t(d.reg_tokens) * d.dim, d.align_f32);
  s.norm1 = b.alloc<float>(vec_l, d.align_f32);
  s.scale1 = b.alloc<float>(vec_l, d.align_f32);
  s.norm2 = b.alloc<float>(vec_l, d.align_f32);
  s.scale2 = b.alloc<float>(vec_l, d.align_f32);
  s.norm_out_w = b.alloc<float>(d.dim, d.align_f32);
  s.norm_out_b = b.alloc<float>(d.dim, d.align_f32);
  s.proj_out_w = b.alloc<__half>(std::size_t(d.proj_out_dim) * d.dim, d.align_f16);
  s.proj_out_b = b.alloc<ProjBiasT>(d.proj_out_dim, bias_align);
}

}
