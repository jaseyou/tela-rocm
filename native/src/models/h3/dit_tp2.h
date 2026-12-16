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

// 按 TP=2 切分加载 50 个 DiT 块（多线程单遍切片 + 双卡并发 H2D 异步加载）
// 返回 true 表示双卡加载成功；返回 false 自动回退单卡加载
bool tp2_load_blocks(Model& model, const Safetensors& file, const std::string& root, cudaStream_t stream);

// 按当前请求与评估次数在 GPU 1 准备激活缓冲、双分支静态表、P2P 乒乓槽与注意力计划
void tp2_prepare(Model& model, const Request& request, const plan::Settings& attention, int eval_count,
                 cudaStream_t stream);

// 双卡并行执行 50 个 DiT 块（支持双卡独立 HIP Graph、副卡双 plan CFG 缓存、SLG 与动态布局）
void tp2_run_blocks(Model& model, const Request& request, int eval_idx, int eval_count, float sigma,
                    const Modulation& mod, const plan::Settings& attention, bool allow_block_progress,
                    cudaStream_t stream, std::uint64_t skip_block_mask = 0);

// 查询当前 TP=2 传输模式是否启用分块 SDMA 计算/通信重叠
bool tp2_uses_sdma_overlap(const Tp2State& tp2) noexcept;

// 分块 SDMA 上下文：传给 LinearHooks::on_y_chunk / MlpHooks::on_y_chunk
struct Tp2ChunkCtx {
  Tp2State* tp2 = nullptr;
  int rank = 0;
  int phase = 0;
  const __nv_bfloat16* y_local = nullptr;
  int cols = 0;
};

// 在 out_proj / mlp 分块执行前开启本阶段 SDMA 重叠状态
void tp2_sdma_chunk_begin(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local, int cols) noexcept;

// 每个 4096 行分块写完 y_local 后立即在独立复制流上发起 SDMA P2P 推送
void tp2_sdma_on_chunk(void* raw_ctx, int row_begin, int rows, cudaStream_t stream);

// 块内双卡零 NCCL 融合归约：h_local += gate * (y_local + y_peer)
// 支持 push_bf16 / push_q8 / sdma_overlap / pull_bf16 四种模式与纯 GPU 旗标同步
void tp2_allreduce_add_gated(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local,
                             const float* gate_table, int gate_stride, const norm::Range* ranges,
                             int range_count, const std::int32_t* row_mod, __nv_bfloat16* h_local,
                             int rows, int cols, cudaStream_t stream);

// 剖析标记辅助（仅在 TELA_TP_PROFILE=1 且 rank==0 时记录事件，平时零开销）
void tp2_profile_mark(Tp2State& tp2, int rank, int block, int slot, cudaStream_t stream);

}  // namespace tela::model
