#pragma once

#include "kernels/common/convert.cuh"
#include "models/common/liteca.h"

#include <cstddef>
#include <cstdint>

namespace tela::liteca::detail {

inline constexpr int k_vec = 8;

inline bool is_aligned16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

__device__ __forceinline__ int modality_of_row(const ModalityLayout& ml, int r) {
  int mod = ml.slices[0].mod;
#pragma unroll
  for (int s = 1; s < k_max_modalities; ++s) {
    if (s < ml.count && r >= ml.slices[s].begin && r < ml.slices[s].end) mod = ml.slices[s].mod;
  }
  return mod;
}

__device__ __forceinline__ void accum_vec8_banks(const float (&yv)[k_vec], const uint4* __restrict__ w_mod,
                                                 float4* __restrict__ accum_banks, std::size_t tok_idx,
                                                 std::size_t total_vecs, int v, int mod, int num_modalities,
                                                 int vecs_per_row, int k_rank) {
  for (int k = 0; k < k_rank; ++k) {
    float wv[k_vec];
    kernels::unpack_bf16x8(w_mod[std::size_t((k * num_modalities + mod) * vecs_per_row + v)], wv);
    const std::size_t base = (std::size_t(k) * total_vecs + tok_idx) * 2;
    float4 a0 = accum_banks[base];
    float4 a1 = accum_banks[base + 1];
    a0.x = fmaf(yv[0], wv[0], a0.x);
    a0.y = fmaf(yv[1], wv[1], a0.y);
    a0.z = fmaf(yv[2], wv[2], a0.z);
    a0.w = fmaf(yv[3], wv[3], a0.w);
    a1.x = fmaf(yv[4], wv[4], a1.x);
    a1.y = fmaf(yv[5], wv[5], a1.y);
    a1.z = fmaf(yv[6], wv[6], a1.z);
    a1.w = fmaf(yv[7], wv[7], a1.w);
    accum_banks[base] = a0;
    accum_banks[base + 1] = a1;
  }
}

}
