#include "models/common/tile.h"

#include "kernels/attn/online_softmax.h"
#include "kernels/linear/blas.h"
#include "models/common/fit.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace tela::vae {
namespace {

constexpr std::size_t k_mid_attn_blas_ws_bytes = std::size_t(4) << 20;

}

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px, int spatial_ratio) {
  if (spatial_ratio <= 0 || tile_px <= 0 || tile_overlap_min < 0 || tile_overlap_min >= tile_px ||
      tile_px % spatial_ratio != 0 || tile_overlap_min % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: invalid tile_px=" + std::to_string(tile_px) +
                                " overlap=" + std::to_string(tile_overlap_min) +
                                " spatial_ratio=" + std::to_string(spatial_ratio));
  if (input_len <= 0 || input_len % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: input_len " + std::to_string(input_len) +
                                " must be positive and a multiple of " + std::to_string(spatial_ratio));
  if (tile_px >= input_len) return {.start = {0}, .length = {input_len}, .overlap = {}};

  int n = (input_len + tile_px - 1) / tile_px;
  std::vector<int> overlaps;
  int remaining = 0;
  for (;;) {
    overlaps.assign(std::size_t(n - 1), tile_overlap_min);
    remaining = tile_px * n - (n - 1) * tile_overlap_min - input_len;
    if (remaining < 0)
      ++n;
    else
      break;
  }
  const int remaining_units = remaining / spatial_ratio;
  for (int i = 0; i < remaining_units; ++i) overlaps[std::size_t(i % (n - 1))] += spatial_ratio;

  std::vector<int> starts(std::size_t(n), 0);
  for (int i = 0; i < n - 1; ++i)
    starts[std::size_t(i + 1)] = starts[std::size_t(i)] + tile_px - overlaps[std::size_t(i)];
  return {.start = std::move(starts),
          .length = std::vector<int>(std::size_t(n), tile_px),
          .overlap = std::move(overlaps)};
}

std::vector<Tile1D> split_1d(int total, int tile, int overlap, int align) {
  if (total <= tile) return {{0, total}};
  std::vector<Tile1D> out;
  const int step = std::max(align, tile - overlap);
  for (int pos = 0; pos < total;) {
    const int end = std::min(total, pos + tile);
    const int start = (end == total) ? std::max(0, ((total - tile) / align) * align) : pos;
    out.push_back({start, end - start});
    if (end >= total) break;
    pos += step;
  }
  return out;
}

std::vector<float> ramp_weights(int len, bool fade_lo, bool fade_hi, int overlap) {
  std::vector<float> w(static_cast<std::size_t>(len), 1.0f);
  if (overlap <= 0) return w;
  const int ov = std::min(overlap, len / 2);
  if (fade_lo) {
    for (int i = 0; i < ov; ++i) w[static_cast<std::size_t>(i)] = float(i + 1) / float(ov + 1);
  }
  if (fade_hi) {
    for (int i = 0; i < ov; ++i) w[static_cast<std::size_t>(len - 1 - i)] = float(i + 1) / float(ov + 1);
  }
  return w;
}

void run_mid_attn_core(nn::Ctx& c, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       __nv_bfloat16* ctx_out, int hw, int ch, int max_q_chunk, int max_k_chunk) {
  auto sc = c.scope();
  const int q_chunk = std::min(hw, max_q_chunk);
  const int k_chunk = std::min(hw, max_k_chunk);
  const bool multi_k = (hw > k_chunk);
  auto scores = c.alloc<float>(q_chunk, k_chunk);
  auto probs = c.alloc<__nv_bfloat16>(q_chunk, k_chunk);
  nn::Tensor<float> acc_f32{}, pv_f32{}, row_max{}, row_sum{}, row_alpha{};
  if (multi_k) {
    acc_f32 = c.alloc<float>(q_chunk, ch);
    pv_f32 = c.alloc<float>(q_chunk, ch);
    row_max = c.alloc<float>(q_chunk, 1);
    row_sum = c.alloc<float>(q_chunk, 1);
    row_alpha = c.alloc<float>(q_chunk, 1);
  }
  auto ws = c.alloc_ws(k_mid_attn_blas_ws_bytes);
  if (c.is_measuring()) return;

  const float scale = 1.0f / std::sqrt(float(ch));
  for (int q0 = 0; q0 < hw; q0 += q_chunk) {
    const int qn = std::min(q_chunk, hw - q0);
    for (int k0 = 0; k0 < hw; k0 += k_chunk) {
      const int kn = std::min(k_chunk, hw - k0);
      const bool first_k = (k0 == 0);
      linear::DenseGemm qk{};
      qk.w = k + std::size_t(k0) * ch;
      qk.x = q + std::size_t(q0) * ch;
      qk.y = scores.data;
      qk.m = qn;
      qk.n = kn;
      qk.k = ch;
      qk.ab_type = CUDA_R_16BF;
      qk.cd_type = CUDA_R_32F;
      qk.compute = CUBLAS_COMPUTE_32F;
      qk.trans_w = true;
      qk.trans_x = false;
      qk.workspace = ws.data;
      qk.workspace_bytes = ws.bytes;
      linear::dense_gemm(qk, c.stream);

      attn::online_softmax_block_f32_to_bf16(
          scores.data, probs.data, multi_k ? row_max.data : nullptr, multi_k ? row_sum.data : nullptr,
          multi_k ? row_alpha.data : nullptr, qn, kn, scale, first_k, !multi_k, c.stream);

      linear::DenseGemm pv{};
      pv.w = v + std::size_t(k0) * ch;
      pv.x = probs.data;
      pv.y = multi_k ? static_cast<void*>(pv_f32.data) : static_cast<void*>(ctx_out + std::size_t(q0) * ch);
      pv.m = qn;
      pv.n = ch;
      pv.k = kn;
      pv.ab_type = CUDA_R_16BF;
      pv.cd_type = multi_k ? CUDA_R_32F : CUDA_R_16BF;
      pv.compute = CUBLAS_COMPUTE_32F;
      pv.trans_w = false;
      pv.trans_x = false;
      pv.workspace = ws.data;
      pv.workspace_bytes = ws.bytes;
      linear::dense_gemm(pv, c.stream);

      if (multi_k) {
        attn::online_attn_accum_f32(acc_f32.data, pv_f32.data, row_alpha.data, qn, ch, first_k, c.stream);
      }
    }
    if (multi_k) {
      attn::online_attn_finalize_bf16(acc_f32.data, row_sum.data, ctx_out + std::size_t(q0) * ch, qn, ch, c.stream);
    }
  }
}

}
