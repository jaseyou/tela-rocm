#pragma once

#include "kernels/norm/norm.h"
#include "models/common/liteca.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::model {

void gate_add_accum_f32(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate, int gate_stride,
                        const norm::Range* ranges, int range_count, const std::int32_t* row_mod, int total_rows,
                        const __nv_bfloat16* w_mod, float* accum_banks, int token_begin, int m_tokens,
                        const liteca::ModalityLayout& mod_layout, int hidden, int k_rank, cudaStream_t stream);

}
