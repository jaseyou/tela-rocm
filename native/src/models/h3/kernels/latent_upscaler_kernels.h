#pragma once

#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace tela::model::latent_upscaler {

void renorm_video_to_ndhwc_bf16(const float* src_cthw, const float* mean, const float* std_dev,
                                __nv_bfloat16* dst_ndhwc, int t, int h, int w, int c_in, int c_padded,
                                cudaStream_t stream);

void unrenorm_ndhwc_bf16_to_video(const __nv_bfloat16* src_ndhwc, const float* mean, const float* std_dev,
                                  float* dst_cthw, int t, int h, int w, int c_out, cudaStream_t stream);

void temporal_dwconv_ndhwc_bf16(const __nv_bfloat16* src, const float* weight, const float* bias, __nv_bfloat16* dst,
                                int frames_in, int frames_out, int t_offset, int hw, int channels, int kt,
                                cudaStream_t stream);

void spatial_dwconv3x3_silu_ndhwc_bf16(const __nv_bfloat16* src, const float* weight, const float* bias,
                                       __nv_bfloat16* dst, int frames, int h, int w, int channels,
                                       cudaStream_t stream);

void resize_bilinear_ndhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int frames, int h_in, int w_in, int h_out,
                                int w_out, int channels, cudaStream_t stream);

void transpose_conv3d_weight_to_bf16(const void* src, Dtype src_dtype, __nv_bfloat16* dst, int c_out, int c_in,
                                     int c_in_padded, int kt, cudaStream_t stream);

}
