#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::flash {

enum class Mask : std::uint8_t {
  causal,
  full,
};

enum class Norm : std::uint8_t {
  none,
  rms,
  rms_weight,
};

enum class Dtype : std::uint8_t {
  bf16,
  fp16,
};

struct Args {
  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  int rows = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
  Norm norm = Norm::none;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  float eps = 0;
  const float2* rope = nullptr;
  int rope_pairs = 0;
  Mask mask = Mask::causal;
  Dtype dtype = Dtype::bf16;

  const std::int32_t* segments = nullptr;
  int segment_count = 1;
  const __nv_bfloat16* prefix = nullptr;
  int prefix_rows = 0;
  int prefix_stride = 0;  // rows per head in the prefix buffer; 0 means exactly `prefix_rows`
  const float* key_bias = nullptr;  // one ln(w) per key, prefix rows then segment; null for none
  int bias_row0 = 0, bias_row1 = 0;
  __nv_bfloat16* kv_out = nullptr;
  bool prepare_only = false;

  __nv_bfloat16* out = nullptr;
  int kv_rows = 0;
  long long kv_row_stride = 0, kv_head_stride = 0;

  Args& causal() noexcept {
    mask = Mask::causal;
    return *this;
  }
  Args& full() noexcept {
    mask = Mask::full;
    return *this;
  }
  Args& as_fp16() noexcept {
    dtype = Dtype::fp16;
    return *this;
  }
  Args& qk_norm(const __nv_bfloat16* qw, const __nv_bfloat16* kw, float e) noexcept {
    norm = Norm::rms_weight;
    q_norm = qw;
    k_norm = kw;
    eps = e;
    return *this;
  }
  Args& qk_rms(float e) noexcept {
    norm = Norm::rms;
    q_norm = nullptr;
    k_norm = nullptr;
    eps = e;
    return *this;
  }
  Args& with_segments(const std::int32_t* segs, int count) noexcept {
    segments = segs;
    segment_count = count;
    return *this;
  }
  Args& prefix_kv(const __nv_bfloat16* p, int r, int stride = 0) noexcept {
    prefix = p;
    prefix_rows = r;
    prefix_stride = stride;
    return *this;
  }
  Args& logit_bias(const float* bias_rows, int r0, int r1) noexcept {
    key_bias = bias_rows;
    bias_row0 = r0;
    bias_row1 = r1;
    return *this;
  }
  Args& write_kv(__nv_bfloat16* dst) noexcept {
    kv_out = dst;
    return *this;
  }
};

void attend(const Args& args, cudaStream_t stream);

}
