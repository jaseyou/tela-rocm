#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tela::attn {

void online_softmax_block_f32_to_bf16(const float* scores, __nv_bfloat16* probs, float* row_max, float* row_sum,
                                      float* row_alpha, int rows, int cols, float scale, bool first_block,
                                      bool single_block, cudaStream_t stream);

void online_attn_accum_f32(float* acc, const float* pv_tile, const float* row_alpha, int rows, int cols,
                           bool first_block, cudaStream_t stream);

void online_attn_finalize_bf16(const float* acc, const float* row_sum, __nv_bfloat16* out, int rows, int cols,
                               cudaStream_t stream);

}
