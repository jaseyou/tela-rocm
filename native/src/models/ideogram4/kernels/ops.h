#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::models::ideogram4::kernels {

void prepare_adaln_mod(const __nv_bfloat16* mod_bf16, float* mod_f32, int d, cudaStream_t stream);

void rms_norm_gate_add(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* norm_w, const float* tanh_gate,
                       int rows, int cols, float eps, cudaStream_t stream);

void rms_ada_quantize_int8(const __nv_bfloat16* h, const __nv_bfloat16* norm_w, const float* scale_p1,
                           std::int8_t* codes, float* row_scale, int rows, int cols, float eps, cudaStream_t stream);

void rms_norm_gate_add_and_rms_ada_quantize_int8(__nv_bfloat16* h, const __nv_bfloat16* y,
                                                 const __nv_bfloat16* norm2_w, const float* tanh_gate,
                                                 const __nv_bfloat16* next_norm1_w, const float* next_scale_p1,
                                                 std::int8_t* codes, float* row_scale, int rows, int cols, float eps,
                                                 cudaStream_t stream);

void rms_norm_gate_add_and_rms_ada_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* norm2_w,
                                        const float* tanh_gate, const __nv_bfloat16* next_norm1_w,
                                        const float* next_scale_p1, __nv_bfloat16* out_norm, int rows, int cols,
                                        float eps, cudaStream_t stream);

void pack_conv_oihw_to_ohwi_bf16(const void* src, int src_dtype, __nv_bfloat16* dst, int c_out, int c_in, int k,
                                 cudaStream_t stream);

void add_indicator_pair(__nv_bfloat16* h, const __nv_bfloat16* ind_a, const __nv_bfloat16* ind_b, int rows, int cols,
                        cudaStream_t stream);

void euler_step_f32(float* z, const __nv_bfloat16* v, float delta, std::size_t count, cudaStream_t stream);

void ref_latent_norm_patchify(const float* z_chw, const float* shift_128, const float* scale_128,
                              __nv_bfloat16* out_tokens, int latent_h, int latent_w, int ae_ch, cudaStream_t stream);

void denorm_unpatchify_2x2(const float* z_tokens, const float* shift_128, const float* scale_128, float* out_chw,
                           int grid_h, int grid_w, int ae_ch, cudaStream_t stream);

void rgb_u8_to_nhwc_bf16(const std::uint8_t* rgb_u8, __nv_bfloat16* out_nhwc, int h, int w, cudaStream_t stream);

void nhwc_bf16_to_rgb_u8(const __nv_bfloat16* in_nhwc, std::uint8_t* rgb_u8, int h, int w, cudaStream_t stream);

void nhwc_bf16_to_nchw_f32_slice(const __nv_bfloat16* in_nhwc, float* out_nchw, int h, int w, int in_c, int out_c,
                                 cudaStream_t stream);

void nchw_f32_to_nhwc_bf16(const float* in_nchw, __nv_bfloat16* out_nhwc, int c, int h, int w, cudaStream_t stream);

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);

}
