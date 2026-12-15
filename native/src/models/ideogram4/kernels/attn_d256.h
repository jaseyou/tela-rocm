#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::ideogram4::kernels {

inline constexpr float k_attn_d256_scale_log2 = 0.0625f * 1.4426950408889634074f;

void qk_norm_rope_d256_to_f16(const __nv_bfloat16* qkv_bf16, __half* qkv_f16, const __nv_bfloat16* norm_q_w,
                              const __nv_bfloat16* norm_k_w, const float* cos_tbl, const float* sin_tbl, int tokens,
                              int heads, float eps, cudaStream_t stream);

void attn_d256(const __half* qkv_f16, __nv_bfloat16* out, int tokens, int heads, cudaStream_t stream);

bool fp8_attn_supported() noexcept;

std::size_t fp8_attn_workspace_bytes(int tokens, int heads) noexcept;

void attn_d256_fp8(const __half* qkv_f16, __nv_bfloat16* out, void* workspace, std::size_t workspace_bytes,
                   int tokens, int heads, cudaStream_t stream);

}
