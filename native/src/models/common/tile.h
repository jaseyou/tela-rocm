#pragma once

#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <vector>

namespace tela::vae {

struct Tile1D {
  int start = 0;
  int len = 0;
};

std::vector<Tile1D> split_1d(int total, int tile, int overlap, int align);

std::vector<float> ramp_weights(int len, bool fade_lo, bool fade_hi, int overlap);

void run_mid_attn_core(nn::Ctx& c, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       __nv_bfloat16* ctx_out, int hw, int ch, int max_q_chunk = 2048, int max_k_chunk = 4096);

}
