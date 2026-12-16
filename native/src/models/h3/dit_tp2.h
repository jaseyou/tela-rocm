#pragma once

#include "models/h3/dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace tela {
class Safetensors;
}

namespace tela::model {

struct Tp2State;

// 仅在环境变量 TELA_TP=2 且可见 GPU 数量 >= 2 时返回 true
bool tp2_requested();

// 安全销毁 Tp2State（停止 GPU 1 工作线程并释放全部设备资源）
void tp2_destroy(Tp2State* state);

// 按 TP=2 切分加载 50 个 DiT 块（rank 0 -> dev0，rank 1 -> dev1）
// 返回 true 表示双卡加载成功；返回 false 自动回退单卡加载
bool tp2_load_blocks(Model& model, const Safetensors& file, const std::string& root, cudaStream_t stream);

// 按当前请求与评估次数在 GPU 1 准备激活缓冲、静态表与注意力计划
void tp2_prepare(Model& model, const Request& request, const plan::Settings& attention, int eval_count,
                 cudaStream_t stream);

// 双卡并行执行 50 个 DiT 块（兼容 CFG 分支切换、keyframe_until 动态布局与 SLG 层跳过）
void tp2_run_blocks(Model& model, const Request& request, int eval_idx, int eval_count, float sigma,
                    const Modulation& mod, const plan::Settings& attention, bool allow_block_progress,
                    cudaStream_t stream, std::uint64_t skip_block_mask = 0);

// 块内双卡零 NCCL 融合归约：h_local += gate * (y_local + y_peer)
void tp2_allreduce_add_gated(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local,
                             const float* gate_table, int gate_stride, const norm::Range* ranges,
                             int range_count, const std::int32_t* row_mod, __nv_bfloat16* h_local,
                             int rows, int cols, cudaStream_t stream);

}  // namespace tela::model
