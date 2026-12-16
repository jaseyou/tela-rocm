#pragma once

#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cstdint>
#include <type_traits>

namespace tela::nn {

enum class Activation : std::uint8_t { swiglu, gelu_tanh, gelu_exact, silu };

struct MlpHooks {
  int tap_fc1_slot = 0;
  PostChunkFn post_fc1_pre_act = nullptr;
  PostChunkFn post_fc2 = nullptr;
  void* post_ctx = nullptr;
  int post_begin = 0;
  int post_end = 0;
  bool post_fc1_needs_input = false;
  // TP=2 分块异步推送钩子：每块 fc2 写完 y_out 后触发，保持 swiglu_quant 融合开启
  ChunkReadyFn on_y_chunk = nullptr;
  void* on_y_chunk_ctx = nullptr;
};

struct Mlp {
  Linear fc1{};
  Linear fc2{};
  Activation act = Activation::swiglu;
  int chunk_rows = 4096;
  int fused_chunk_rows = 0;
  bool swiglu_quant = true;

  Tensor<__nv_bfloat16> operator()(Ctx& c, Tensor<const __nv_bfloat16> x,
                                   const MlpHooks& hooks = {}) const {
    auto y = c.alloc<__nv_bfloat16>(x.rows, fc2.out_features());
    forward(c, x, y, hooks);
    return y;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
               const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h,
              const MlpHooks& hooks = {}) const;

  void add_to(Ctx& c, const AdaNorm& norm, const Gate& gate,
              const MlpHooks& hooks = {}) const;
};

static_assert(std::is_trivially_copyable_v<Mlp>);

}
