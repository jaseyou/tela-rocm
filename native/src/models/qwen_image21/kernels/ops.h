#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::qwen_image21::kernels {

// ZeroCenteredRMSNorm: rms_norm(x.float(), w.float() + 1.0, eps).to(bf16)
void zero_centered_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int cols,
                            float eps, cudaStream_t stream);

// 原地 GELU(approximate="tanh")
void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);

// BF16 SiLU
void silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);

// 从 modulation.1(SiLU(temb)) [4*d] BF16 解包到 FP32：
// scale1 = v[0..d), gate1 = tanh(v[d..2d)), scale2 = v[2d..3d), gate2 = tanh(v[3d..4d))
void unpack_modulation(const __nv_bfloat16* mod_bf16, float* mod_f32, int d, cudaStream_t stream);

// 无仿射 LayerNorm(x, eps) * (1 + scale_f32) -> BF16
void layernorm_scale_bf16(const __nv_bfloat16* x, const float* scale_f32, __nv_bfloat16* out, int rows, int cols,
                          float eps, cudaStream_t stream);

// 无仿射 LayerNorm(x, eps) * (1 + scale_bf16) -> BF16（用于 norm_out 最终层）
void layernorm_scale_bf16_s(const __nv_bfloat16* x, const __nv_bfloat16* scale_bf16, __nv_bfloat16* out, int rows,
                            int cols, float eps, cudaStream_t stream);

// 融合：无仿射 LayerNorm(x, eps) * (1 + scale_f32) + ConvRot-256 INT8 行量化（零中间 BF16 往返）
void layernorm_scale_quant_int8(const __nv_bfloat16* x, const float* scale_f32, std::int8_t* codes, float* row_scale,
                                int rows, int cols, float eps, cudaStream_t stream);

// 门控残差相加：h += gate_f32 * y
void gated_residual_add(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32, int rows, int cols,
                        cudaStream_t stream);

// 融合：h += gate_f32 * y，同时对更新后的 h 做无仿射 LayerNorm * (1 + next_scale_f32) + ConvRot-256 INT8 量化
void gated_residual_add_ln_quant_int8(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32,
                                      const float* next_scale_f32, std::int8_t* codes, float* row_scale, int rows,
                                      int cols, float eps, cudaStream_t stream);

// 从融合 QKV [rows, 3*d] 中拆出 Q, K, V [rows, d]，并对 Q/K 做逐头 RMSNorm(128, eps) + Flux 成对 3D RoPE。
// cos_table / sin_table 形状为 [rows, 64] FP32（每 2 通道共享 1 个角度）。
void qk_norm_rope_split_d128(const __nv_bfloat16* qkv, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                             const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k, const float* cos_table,
                             const float* sin_table, int rows, int num_heads, float eps, cudaStream_t stream);

// [C, H, W] FP32 -> [H*W, C] BF16（无 patchify）
void latent_chw_to_tokens_bf16(const float* chw, __nv_bfloat16* tokens, int c, int h, int w, cudaStream_t stream);

// [H*W, C] BF16 -> [C, H, W] FP32（无 patchify）
void tokens_bf16_to_latent_chw_f32(const __nv_bfloat16* tokens, float* chw, int c, int h, int w, cudaStream_t stream);

// 采样辅助：Philox 正态噪声填充、CFG 合成、Euler 一步更新
void fill_normal_philox(float* dst, std::size_t count, std::uint64_t seed, cudaStream_t stream);
void cfg_combine_f32(const float* v_cond, const float* v_uncond, float cfg_scale, float* v_out, std::size_t count,
                     cudaStream_t stream);
void euler_step_f32(float* z, const float* v, float dt, std::size_t count, cudaStream_t stream);

}  // namespace tela::models::qwen_image21::kernels
