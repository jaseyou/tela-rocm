#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::common_attn {

// 统一的 head_dim=128 BF16 FlashAttention 接口（支持 MHA/GQA、批量、可选双段零拷贝前缀 KV 与块因果掩码）。
struct AttnD128Args {
  // Q: [batch, l_q, q_heads, 128]，跨行步长为 q_row_stride（默认 0 表示紧凑 q_heads * 128）。
  const __nv_bfloat16* q = nullptr;
  // 可选前缀 KV 段（长度 l_pref，可为 0）：[batch, l_pref, kv_heads, 128]，步长 kv_pref_row_stride（默认 kv_heads * 128）。
  const __nv_bfloat16* k_pref = nullptr;
  const __nv_bfloat16* v_pref = nullptr;
  // 当前 KV 段（长度 l_cur）：[batch, l_cur, kv_heads, 128]，步长 kv_cur_row_stride（默认 kv_heads * 128）。
  const __nv_bfloat16* k_cur = nullptr;
  const __nv_bfloat16* v_cur = nullptr;
  // 输出：[batch, l_q, q_heads, 128]，步长 out_row_stride（默认 q_heads * 128）。
  __nv_bfloat16* out = nullptr;

  int batch = 1;
  int l_q = 0;
  int l_pref = 0;
  int l_cur = 0;
  int q_heads = 0;
  int kv_heads = 0;

  // 若为 0 则按紧密布局自动推导。
  std::size_t q_row_stride = 0;
  std::size_t kv_pref_row_stride = 0;
  std::size_t kv_cur_row_stride = 0;
  std::size_t out_row_stride = 0;

  // 若为 0 则自动使用 1 / sqrt(128)。
  float scale = 0.0f;

  // 若 causal=true，则查询位置 i（0 <= i < l_q）只能看到键位置 j <= causal_offset + i。
  bool causal = false;
  int causal_offset = 0;
};

void attn_d128(const AttnD128Args& args, cudaStream_t stream);

}  // namespace tela::models::common_attn
