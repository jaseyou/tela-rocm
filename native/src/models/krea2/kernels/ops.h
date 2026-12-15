#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::krea2::kernels {

// ZeroCenteredRMSNorm（FP32 scale 权重 + 1.0，eps = 1e-5）：y = rms_norm(x.float(), scale + 1.0, eps).to(bf16)
void zero_rms_norm_f32w(const __nv_bfloat16* x, const float* scale_f32, __nv_bfloat16* out, int rows, int cols,
                        float eps, cudaStream_t stream);

// 调制版 ZeroCenteredRMSNorm：y = (1 + mod_scale) * rms_norm(x, scale_w + 1, eps) + mod_shift
void zero_rms_ada_bf16(const __nv_bfloat16* x, const float* scale_w, const float* mod_scale, const float* mod_shift,
                       __nv_bfloat16* out, int rows, int cols, float eps, cudaStream_t stream);

// 融合：可选 (h += prev_gate * y) + (1 + mod_scale) * ZeroCenteredRMSNorm(h) + mod_shift + ConvRot-256 INT8 量化
void zero_rms_ada_quant_int8(__nv_bfloat16* h, const __nv_bfloat16* y, const float* prev_gate, const float* scale_w,
                             const float* mod_scale, const float* mod_shift, std::int8_t* codes, float* row_scale,
                             int rows, int cols, float eps, cudaStream_t stream);

// 融合：tvec [6*D] BF16 + blk_lin [6*D] BF16 -> mod_f32 [6*D] FP32
void add_mod_bf16_to_f32(const __nv_bfloat16* tvec, const __nv_bfloat16* blk_lin, float* out_f32, int elems,
                         cudaStream_t stream);

// LastLayer 调制：scale = t + lin[0..D), shift = t + lin[D..2D)
void compute_last_mod_f32(const __nv_bfloat16* t, const __nv_bfloat16* last_lin_2d, float* scale_out, float* shift_out,
                          int d, cudaStream_t stream);

// 原地 GELU(approximate="tanh")
void gelu_tanh_inplace(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);

// 门控残差相加：h += gate_f32 * y（或无门控 h += y 当 gate_f32 == nullptr）
void residual_add(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate_f32, int rows, int cols,
                  cudaStream_t stream);

// 从四合一融合输出 qkvg [rows, q_dim + 2*kv_dim + q_dim] 中拆分出 Q [rows, qh, 128]、K [rows, kvh, 128]、
// V [rows, kvh, 128]、Gate [rows, q_dim]，对 Q/K 执行 ZeroCenteredRMSNorm(128, 1e-5)，
// 若 cos_table/sin_table 非空则同时施加 Flux 成对 3D RoPE。
void split_qkvg_qknorm_rope_d128(const __nv_bfloat16* qkvg, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                                 __nv_bfloat16* v_out, __nv_bfloat16* gate_out, const float* qnorm_scale,
                                 const float* knorm_scale, const float* cos_table, const float* sin_table, int rows,
                                 int q_heads, int kv_heads, float eps, cudaStream_t stream);

// 原地 Sigmoid 门控：out *= sigmoid(gate)
void mul_sigmoid_inplace(__nv_bfloat16* out, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream);

// txtfusion.projector：沿 12 层加权求和 [L_txt, 12, D] * w[12] -> [L_txt, D]
void project_12_layers(const __nv_bfloat16* x, const __nv_bfloat16* w12, __nv_bfloat16* out, int l_txt, int d,
                       cudaStream_t stream);

// 2x2 Patchify & Unpatchify：[C=16, H_lat, W_lat] FP32 <-> [(H_lat/2)*(W_lat/2), 64] BF16
void patchify_2x2_chw_to_tokens(const float* chw, __nv_bfloat16* tokens, int c, int h_lat, int w_lat,
                                cudaStream_t stream);
void unpatchify_2x2_tokens_to_chw(const __nv_bfloat16* tokens, float* chw, int c, int h_lat, int w_lat,
                                  cudaStream_t stream);

// 采样辅助
void fill_normal_philox(float* dst, std::size_t count, std::uint64_t seed, cudaStream_t stream);
void cfg_combine_f32(const float* v_cond, const float* v_uncond, float cfg_scale, float* v_out, std::size_t count,
                     cudaStream_t stream);
void euler_step_f32(float* z, const float* v, float dt, std::size_t count, cudaStream_t stream);

}  // namespace tela::models::krea2::kernels
