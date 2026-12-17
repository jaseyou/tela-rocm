#pragma once

#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::text_encoder::vision_ops {

void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, int patch_size, int temporal_patch, int spatial_merge, float* out, cudaStream_t stream);
void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, int vision_head_dim,
                int spatial_merge, float2* rope, cudaStream_t stream);
void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs, const int2* grids,
                   int span_count, int patches, int vision_hidden, int pos_grid, int spatial_merge, float* x,
                   cudaStream_t stream);
void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream);
void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);

}
