#include "models/h3/kernels/liteca_gate.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "models/common/liteca_device.cuh"

#include <algorithm>
#include <cstdint>

namespace tela::model {
namespace {

constexpr int k_block = 256;
constexpr int k_vec = liteca::detail::k_vec;

__device__ __forceinline__ void apply_gate_and_accum_vec8(uint4 h_raw, uint4 y_raw, uint4* dst_h,
                                                          const float* __restrict__ row_gate,
                                                          const uint4* __restrict__ w_mod,
                                                          float4* __restrict__ accum_banks, int row, int v,
                                                          int token_begin, int m_tokens,
                                                          const liteca::ModalityLayout& mod_layout, int vecs_per_row,
                                                          int k_rank, bool stream_store, std::uint64_t pol) {
  float hv[k_vec], yv[k_vec];
  kernels::unpack_bf16x8(h_raw, hv);
  kernels::unpack_bf16x8(y_raw, yv);

  const float4 g0 = reinterpret_cast<const float4*>(row_gate + std::size_t(v) * k_vec)[0];
  const float4 g1 = reinterpret_cast<const float4*>(row_gate + std::size_t(v) * k_vec)[1];
  hv[0] = fmaf(yv[0], g0.x, hv[0]);
  hv[1] = fmaf(yv[1], g0.y, hv[1]);
  hv[2] = fmaf(yv[2], g0.z, hv[2]);
  hv[3] = fmaf(yv[3], g0.w, hv[3]);
  hv[4] = fmaf(yv[4], g1.x, hv[4]);
  hv[5] = fmaf(yv[5], g1.y, hv[5]);
  hv[6] = fmaf(yv[6], g1.z, hv[6]);
  hv[7] = fmaf(yv[7], g1.w, hv[7]);

  const uint4 h_out = kernels::pack_bf16x8(hv);
  if (stream_store) l2::st16<l2::Evict::first>(dst_h, h_out, pol);
  else *dst_h = h_out;

  const int tok_r = row - token_begin;
  if (tok_r < 0 || tok_r >= m_tokens) return;
  const int mod = liteca::detail::modality_of_row(mod_layout, tok_r);
  const std::size_t total_vecs = std::size_t(m_tokens) * std::size_t(vecs_per_row);
  const std::size_t tok_idx = std::size_t(tok_r) * std::size_t(vecs_per_row) + std::size_t(v);
  liteca::detail::accum_vec8_banks(yv, w_mod, accum_banks, tok_idx, total_vecs, v, mod, mod_layout.num_modalities,
                                   vecs_per_row, k_rank);
}

__global__ void __launch_bounds__(k_block)
    gate_add_accum_ranged_vec_kernel(uint4* __restrict__ h, const uint4* __restrict__ y, const float* __restrict__ gate,
                                     int gate_stride, const norm::Range* __restrict__ ranges, int range_count,
                                     const uint4* __restrict__ w_mod, float4* __restrict__ accum_banks, int token_begin,
                                     int m_tokens, liteca::ModalityLayout mod_layout, int vecs_per_row, int k_rank) {
  const std::size_t thread = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t threads = std::size_t(gridDim.x) * k_block;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  for (int r = 0; r < range_count; ++r) {
    const norm::Range range = ranges[r];
    const float* row_gate = gate + std::size_t(range.mod) * std::size_t(gate_stride);
    const std::size_t i_begin = std::size_t(range.begin) * std::size_t(vecs_per_row);
    const std::size_t i_end = std::size_t(range.end) * std::size_t(vecs_per_row);
    for (std::size_t i = i_begin + thread; i < i_end; i += threads) {
      apply_gate_and_accum_vec8(l2::ld_kv<l2::Evict::first>(h + i, pol), l2::ld_stream<l2::Evict::first>(y + i, pol),
                                h + i, row_gate, w_mod, accum_banks, int(i / std::size_t(vecs_per_row)),
                                int(i % std::size_t(vecs_per_row)), token_begin, m_tokens, mod_layout, vecs_per_row,
                                k_rank, true, pol);
    }
  }
}

__global__ void __launch_bounds__(k_block)
    gate_add_accum_flat_vec_kernel(uint4* __restrict__ h, const uint4* __restrict__ y, const float* __restrict__ gate,
                                   int gate_stride, const std::int32_t* __restrict__ row_mod, int total_rows,
                                   const uint4* __restrict__ w_mod, float4* __restrict__ accum_banks, int token_begin,
                                   int m_tokens, liteca::ModalityLayout mod_layout, int vecs_per_row, int k_rank) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(total_rows) * std::size_t(vecs_per_row);
  if (idx >= total) return;

  const int row = int(idx / std::size_t(vecs_per_row));
  const int v = int(idx % std::size_t(vecs_per_row));
  const float* row_gate = gate + (row_mod ? std::size_t(row_mod[row]) * std::size_t(gate_stride) : 0);
  apply_gate_and_accum_vec8(h[idx], y[idx], h + idx, row_gate, w_mod, accum_banks, row, v, token_begin, m_tokens,
                            mod_layout, vecs_per_row, k_rank, false, 0);
}

}

void gate_add_accum_f32(__nv_bfloat16* h, const __nv_bfloat16* y, const float* gate, int gate_stride,
                        const norm::Range* ranges, int range_count, const std::int32_t* row_mod, int total_rows,
                        const __nv_bfloat16* w_mod, float* accum_banks, int token_begin, int m_tokens,
                        const liteca::ModalityLayout& mod_layout, int hidden, int k_rank, cudaStream_t stream) {
  if (total_rows == 0 || hidden == 0) return;
  TELA_CHECK(total_rows > 0 && hidden > 0 && token_begin >= 0 && m_tokens >= 0 && token_begin + m_tokens <= total_rows,
             "liteca::gate_add_accum_f32: invalid row bounds");
  TELA_CHECK(k_rank > 0 && k_rank <= liteca::k_max_rank && mod_layout.count >= 1 &&
                 mod_layout.count <= liteca::k_max_modalities && mod_layout.num_modalities >= 1,
             "liteca::gate_add_accum_f32: invalid rank or modalities");
  TELA_CHECK(h != nullptr && y != nullptr && gate != nullptr && w_mod != nullptr && accum_banks != nullptr,
             "liteca::gate_add_accum_f32: null pointer");

  const bool can_vec = (hidden % k_vec) == 0 && liteca::detail::is_aligned16(h) && liteca::detail::is_aligned16(y) &&
                       liteca::detail::is_aligned16(gate) && (gate_stride % k_vec) == 0 &&
                       liteca::detail::is_aligned16(w_mod) && liteca::detail::is_aligned16(accum_banks);
  if (can_vec && ranges != nullptr && range_count > 0 && row_mod == nullptr) {
    const int vecs_per_row = hidden / k_vec;
    const std::size_t total_vecs = std::size_t(total_rows) * std::size_t(vecs_per_row);
    const unsigned grid = std::min<unsigned>(blocks_for(total_vecs, std::size_t(k_block)), 4096u);
    gate_add_accum_ranged_vec_kernel<<<grid, k_block, 0, stream>>>(
        reinterpret_cast<uint4*>(h), reinterpret_cast<const uint4*>(y), gate, gate_stride, ranges, range_count,
        reinterpret_cast<const uint4*>(w_mod), reinterpret_cast<float4*>(accum_banks), token_begin, m_tokens,
        mod_layout, vecs_per_row, k_rank);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (can_vec && (row_mod != nullptr || ranges == nullptr || range_count == 0)) {
    const int vecs_per_row = hidden / k_vec;
    const std::size_t total_vecs = std::size_t(total_rows) * std::size_t(vecs_per_row);
    gate_add_accum_flat_vec_kernel<<<blocks_for(total_vecs, std::size_t(k_block)), k_block, 0, stream>>>(
        reinterpret_cast<uint4*>(h), reinterpret_cast<const uint4*>(y), gate, gate_stride, row_mod, total_rows,
        reinterpret_cast<const uint4*>(w_mod), reinterpret_cast<float4*>(accum_banks), token_begin, m_tokens,
        mod_layout, vecs_per_row, k_rank);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  norm::gate_broadcast(h, y, gate, total_rows, hidden, stream, gate_stride, ranges, range_count, 0, row_mod);
  liteca::accum_banks_f32(y + std::size_t(token_begin) * std::size_t(hidden), w_mod, accum_banks, m_tokens, mod_layout,
                          hidden, k_rank, stream);
}

}
