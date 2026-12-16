#include "models/h3/dit_tp2.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/attn/chunked.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/find_mod.cuh"
#include "models/h3/controlnet.h"
#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_weights_internal.h"
#include "plan/plan.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::model {

namespace {

constexpr int kTpHeads = heads / 2;            // 28 头/卡
constexpr int kTpInner = kTpHeads * head_dim;  // 3584
constexpr int kTpFfn = ffn / 2;                // 7168
constexpr int kAdalnRows = 6 * modalities * hidden;

// 零 NCCL 单发射 128-bit 向量化融合归约：一次读取本卡与对端局部输出并直接带门控残差回写
__global__ void tp2_allreduce_add_gated_vec4_kernel(const __nv_bfloat16* __restrict__ y_local,
                                                    const __nv_bfloat16* __restrict__ y_peer,
                                                    const float* __restrict__ gate_table,
                                                    int gate_stride,
                                                    const norm::Range* __restrict__ ranges,
                                                    int range_count,
                                                    const std::int32_t* __restrict__ row_mod,
                                                    __nv_bfloat16* __restrict__ h_local,
                                                    int rows, int cols) {
  const int row = static_cast<int>(blockIdx.y);
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int col = col4 << 2;
  if (row >= rows || col >= cols) return;
  const int mod = norm::find_mod(ranges, range_count, row_mod, row);
  const float4 g = *reinterpret_cast<const float4*>(gate_table + std::size_t(mod) * gate_stride + col);
  const std::size_t off = std::size_t(row) * cols + col;
  const uint2 yl = *reinterpret_cast<const uint2*>(y_local + off);
  const uint2 yp = *reinterpret_cast<const uint2*>(y_peer + off);
  const uint2 hl = *reinterpret_cast<const uint2*>(h_local + off);
  const float2 yl01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl.x));
  const float2 yl23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yl.y));
  const float2 yp01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yp.x));
  const float2 yp23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yp.y));
  const float2 h01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl.x));
  const float2 h23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hl.y));
  uint2 out;
  *reinterpret_cast<__nv_bfloat162*>(&out.x) =
      __floats2bfloat162_rn(fmaf(g.x, yl01.x + yp01.x, h01.x), fmaf(g.y, yl01.y + yp01.y, h01.y));
  *reinterpret_cast<__nv_bfloat162*>(&out.y) =
      __floats2bfloat162_rn(fmaf(g.z, yl23.x + yp23.x, h23.x), fmaf(g.w, yl23.y + yp23.y, h23.y));
  *reinterpret_cast<uint2*>(h_local + off) = out;
}

// 宿主端按列切片拷贝：[rows, full_cols] -> [rows, col_len]
void copy_cols_slice(const std::byte* src, std::byte* dst, int rows, int full_cols, int col_off, int col_len,
                     std::size_t elem_bytes) {
  const std::size_t src_stride = std::size_t(full_cols) * elem_bytes;
  const std::size_t dst_stride = std::size_t(col_len) * elem_bytes;
  const std::size_t off_bytes = std::size_t(col_off) * elem_bytes;
  for (int r = 0; r < rows; ++r) {
    std::memcpy(dst + std::size_t(r) * dst_stride, src + std::size_t(r) * src_stride + off_bytes, dst_stride);
  }
}

bool parse_tp_device_pair(int count, int current_dev, int& dev0, int& dev1) {
  dev0 = current_dev;
  dev1 = (dev0 == 0) ? 1 : 0;
  const char* raw = std::getenv("TELA_TP_DEVICES");
  if (!raw || !*raw) return dev0 >= 0 && dev0 < count && dev1 >= 0 && dev1 < count && dev0 != dev1;
  int a = -1, b = -1;
  if (std::sscanf(raw, "%d,%d", &a, &b) == 2 && a >= 0 && a < count && b >= 0 && b < count && a != b) {
    dev0 = a;
    dev1 = b;
    return true;
  }
  return false;
}

#if defined(TELA_ROCM)
// 在双卡并发启动前，串行预热当前设备上的 rocBLAS / hipBLASLt INT8 与 BF16 Tensile 模块，避免并发首次加载竞态
void warmup_rocm_blas_on_device(cudaStream_t stream) {
  constexpr int m = 64, n = 64, k = 64;
  void* d_buf = nullptr;
  const std::size_t bytes = 64 * 1024;
  CUDA_CHECK(cudaMalloc(&d_buf, bytes));
  CUDA_CHECK(cudaMemsetAsync(d_buf, 0, bytes, stream));
  auto* base = static_cast<std::uint8_t*>(d_buf);
  void* w_ptr = base;
  void* x_ptr = base + 16384;
  void* y_ptr = base + 32768;
  try {
    linear::dense_gemm(linear::DenseGemm{.w = w_ptr,
                                         .x = x_ptr,
                                         .y = y_ptr,
                                         .m = m,
                                         .n = n,
                                         .k = k,
                                         .ab_type = CUDA_R_8I,
                                         .cd_type = CUDA_R_32I,
                                         .compute = CUBLAS_COMPUTE_32I,
                                         .alpha = 1.f,
                                         .beta = 0.f,
                                         .trans_w = true,
                                         .trans_x = false},
                       stream);
    linear::dense_gemm(linear::DenseGemm{.w = w_ptr,
                                         .x = x_ptr,
                                         .y = y_ptr,
                                         .m = 16,
                                         .n = n,
                                         .k = k,
                                         .ab_type = CUDA_R_16BF,
                                         .cd_type = CUDA_R_32F,
                                         .compute = CUBLAS_COMPUTE_32F,
                                         .alpha = 1.f,
                                         .beta = 0.f,
                                         .trans_w = true,
                                         .trans_x = false},
                       stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (...) {
    (void)cudaFree(d_buf);
    throw;
  }
  CUDA_CHECK(cudaFree(d_buf));
}
#endif

}  // namespace

struct Tp2State {
  int dev0 = 0;
  int dev1 = 1;
  bool p2p_enabled = false;
  cudaStream_t stream1 = nullptr;

  // GPU 1 专属模型实例（持有分片权重、显存池、激活区与注意力计划）
  std::unique_ptr<Model> rank1;

  // 跨卡同步事件（每块 2 阶段：0=注意力输出，1=MLP 输出）
  cudaEvent_t ev_ready[2][2]{};
  cudaEvent_t ev_done[2][2]{};
  cudaEvent_t ev_h_bcast = nullptr;

  // 双线程轻量自旋栅栏：保证双方均已 record 事件后再调用 cudaStreamWaitEvent
  std::atomic<int> phase_arrive[2]{0, 0};
  std::atomic<int> phase_gen[2]{0, 0};
  std::atomic<int> done_arrive[2]{0, 0};
  std::atomic<int> done_gen[2]{0, 0};

  // 常驻 GPU 1 工作线程
  std::thread worker;
  std::mutex mu;
  std::condition_variable cv_job;
  std::condition_variable cv_done;
  std::function<void()> job;
  std::exception_ptr job_err;
  bool has_job = false;
  bool stop = false;

  // 双卡局部输出指针（P2P 直读）与无 P2P 中转接收缓冲
  const __nv_bfloat16* y_ptr[2]{nullptr, nullptr};
  __nv_bfloat16* peer_y_buf[2]{nullptr, nullptr};
  std::size_t peer_y_cap = 0;

  // 跟踪已同步至 GPU 1 的静态表签名（自动适配 CFG 分支切换与动态无关键帧布局）
  std::int32_t* rank1_row_mod_base = nullptr;
  int prepared_eval_count = 0;
  int prepared_max_rows = 0;
  const __nv_bfloat16* synced_rope = nullptr;
  const float* synced_curve = nullptr;
  const norm::Range* synced_ranges = nullptr;
  const std::int32_t* synced_row_mod = nullptr;
  int synced_layout_rows = 0;
  int synced_range_count = 0;
  int synced_row_mod_stride = 0;
  int synced_qkv_branch = 0;

  void start_worker() {
    worker = std::thread([this] {
      CUDA_CHECK(cudaSetDevice(dev1));
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));
      for (int p = 0; p < 2; ++p) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready[1][p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_done[1][p], cudaEventDisableTiming));
      }
      for (;;) {
        std::function<void()> fn;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_job.wait(lk, [&] { return has_job || stop; });
          if (stop && !has_job) break;
          fn = std::move(job);
        }
        std::exception_ptr err;
        try {
          fn();
        } catch (...) {
          err = std::current_exception();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          job_err = err;
          has_job = false;
        }
        cv_done.notify_one();
      }
      rank1.reset();
      if (peer_y_buf[1]) {
        (void)cudaFree(peer_y_buf[1]);
        peer_y_buf[1] = nullptr;
      }
      for (int p = 0; p < 2; ++p) {
        if (ev_ready[1][p]) (void)cudaEventDestroy(ev_ready[1][p]);
        if (ev_done[1][p]) (void)cudaEventDestroy(ev_done[1][p]);
      }
      if (stream1) (void)cudaStreamDestroy(stream1);
    });
  }

  void run_on_rank1_sync(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = std::move(fn);
      job_err = nullptr;
      has_job = true;
    }
    cv_job.notify_one();
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return !has_job; });
    if (job_err) std::rethrow_exception(job_err);
  }

  void launch_on_rank1(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = std::move(fn);
      job_err = nullptr;
      has_job = true;
    }
    cv_job.notify_one();
  }

  void wait_rank1() {
    std::unique_lock<std::mutex> lk(mu);
    cv_done.wait(lk, [&] { return !has_job; });
    if (job_err) std::rethrow_exception(job_err);
  }

  void barrier_two(std::atomic<int>& arrive, std::atomic<int>& gen) {
    const int g = gen.load(std::memory_order_acquire);
    if (arrive.fetch_add(1, std::memory_order_acq_rel) == 1) {
      arrive.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) {
      }
    }
  }

  ~Tp2State() {
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_job.notify_one();
      worker.join();
    }
    (void)cudaSetDevice(dev0);
    if (peer_y_buf[0]) {
      (void)cudaFree(peer_y_buf[0]);
      peer_y_buf[0] = nullptr;
    }
    for (int p = 0; p < 2; ++p) {
      if (ev_ready[0][p]) (void)cudaEventDestroy(ev_ready[0][p]);
      if (ev_done[0][p]) (void)cudaEventDestroy(ev_done[0][p]);
    }
    if (ev_h_bcast) (void)cudaEventDestroy(ev_h_bcast);
  }
};

bool tp2_requested() {
  const char* env = std::getenv("TELA_TP");
  if (!env || std::strcmp(env, "2") != 0) return false;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return false;
  return true;
}

void tp2_destroy(Tp2State* state) { delete state; }

bool tp2_load_blocks(Model& model, const Safetensors& file, const std::string& root, cudaStream_t stream) {
  if (!tp2_requested()) return false;
  if (model.profile.precision.weights != linear::Format::int8) {
    log("tp2", "TELA_TP=2 requires INT8 DiT weights; falling back to single-GPU load");
    return false;
  }

  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  int cur_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cur_dev));
  int dev0 = 0, dev1 = 1;
  if (!parse_tp_device_pair(count, cur_dev, dev0, dev1)) {
    log("tp2", "invalid TELA_TP_DEVICES or insufficient GPUs; falling back to single-GPU load");
    return false;
  }
  if (dev0 != cur_dev) {
    log("tp2", std::format("TELA_TP_DEVICES first GPU ({}) != active device ({}); use HIP_VISIBLE_DEVICES to bind pair",
                           dev0, cur_dev));
    return false;
  }

  int can01 = 0, can10 = 0;
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
  const bool p2p_ok = (can01 && can10);
  if (!p2p_ok) {
    log("tp2", std::format("GPU {} <-> GPU {} 无直接 P2P，启用宿主中转 TP=2 回退路径", dev0, dev1));
  } else {
    cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
    if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e0);
    (void)cudaGetLastError();
    CUDA_CHECK(cudaSetDevice(dev1));
    cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
    if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) CUDA_CHECK(e1);
    (void)cudaGetLastError();
    CUDA_CHECK(cudaSetDevice(dev0));
  }

  std::unique_ptr<Tp2State, Tp2Deleter> tp2(new Tp2State());
  tp2->dev0 = dev0;
  tp2->dev1 = dev1;
  tp2->p2p_enabled = p2p_ok;
  for (int p = 0; p < 2; ++p) {
    CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_ready[0][p], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_done[0][p], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&tp2->ev_h_bcast, cudaEventDisableTiming));
  tp2->start_worker();

  const gpu::Profile prof0 = model.profile;
  const bool has_audio = model.weights.has_audio;
  const bool adaln_unpruned = model.weights.adaln_unpruned;
  tp2->run_on_rank1_sync([&] {
    tp2->rank1 = std::make_unique<Model>();
    tp2->rank1->profile = prof0;
    tp2->rank1->profile.facts = gpu::read(dev1);
    tp2->rank1->weights.has_audio = has_audio;
    tp2->rank1->weights.adaln_unpruned = adaln_unpruned;
    tp2->rank1->tp_size = 2;
    tp2->rank1->tp_rank = 1;
    tp2->rank1->resident_blocks = block_count;
  });

  model.tp_size = 2;
  model.tp_rank = 0;
  model.resident_blocks = block_count;

  std::vector<std::byte> host0, host1;
  std::vector<float> scale0, scale1;
  std::vector<__nv_bfloat16> bias0, bias1;

  auto upload_dev0 = [&](void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
  };

  auto load_replicated_bf16 = [&](const std::string& name, std::size_t elem_count, const __nv_bfloat16*& p0,
                                  const __nv_bfloat16*& p1) {
    std::vector<__nv_bfloat16> buf(elem_count);
    read_into(file, root + name, buf.data(), elem_count);
    void* d0 = model.heap.alloc(elem_count * sizeof(__nv_bfloat16));
    upload_dev0(d0, buf.data(), elem_count * sizeof(__nv_bfloat16));
    p0 = static_cast<const __nv_bfloat16*>(d0);
    void* d1 = nullptr;
    tp2->run_on_rank1_sync([&] {
      d1 = tp2->rank1->heap.alloc(elem_count * sizeof(__nv_bfloat16));
      CUDA_CHECK(cudaMemcpyAsync(d1, buf.data(), elem_count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
    });
    p1 = static_cast<const __nv_bfloat16*>(d1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  auto load_replicated_f32_bias = [&](const std::string& name, std::size_t elem_count, const float*& p0,
                                      const float*& p1) {
    std::vector<float> buf(elem_count, 0.f);
    if (file.has(root + name)) read_into(file, root + name, buf.data(), elem_count);
    void* d0 = model.heap.alloc(elem_count * sizeof(float));
    upload_dev0(d0, buf.data(), elem_count * sizeof(float));
    p0 = static_cast<const float*>(d0);
    void* d1 = nullptr;
    tp2->run_on_rank1_sync([&] {
      d1 = tp2->rank1->heap.alloc(elem_count * sizeof(float));
      CUDA_CHECK(cudaMemcpyAsync(d1, buf.data(), elem_count * sizeof(float), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
    });
    p1 = static_cast<const float*>(d1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  auto alloc_int8_weight = [&](Heap& heap, int rows, int cols) -> linear::Weight {
    void* raw = heap.alloc(linear::weight_bytes(linear::Format::int8, rows, cols));
    auto* base = static_cast<std::byte*>(raw);
    const std::size_t code_b = round_up(std::size_t(rows) * cols, std::size_t(256));
    return linear::Weight{.codes = base,
                          .scale = reinterpret_cast<float*>(base + code_b),
                          .bias = nullptr,
                          .rows = rows,
                          .cols = cols};
  };

  // 按行分片（QKV：3 组各 7168 行 -> 每卡 3×3584；FC1：2 组各 14336 行 -> 每卡 2×7168）
  auto load_row_sharded_int8 = [&](const std::string& base_name, int n_parts, int part_rows, int cols,
                                   linear::Weight& w0, linear::Weight& w1) {
    const int half_part = part_rows / 2;
    const int shard_rows = n_parts * half_part;
    const TensorView& tv_w = file.at(root + base_name + ".weight");
    const auto* src_w = static_cast<const std::byte*>(tv_w.data);
    std::vector<float> src_s(std::size_t(n_parts) * part_rows);
    read_into(file, root + base_name + ".weight_scale", src_s.data(), src_s.size());

    host0.resize(std::size_t(shard_rows) * cols);
    host1.resize(std::size_t(shard_rows) * cols);
    scale0.resize(shard_rows);
    scale1.resize(shard_rows);
    for (int p = 0; p < n_parts; ++p) {
      const std::size_t src_r0 = std::size_t(p) * part_rows;
      const std::size_t src_r1 = src_r0 + half_part;
      const std::size_t dst_r = std::size_t(p) * half_part;
      std::memcpy(host0.data() + dst_r * cols, src_w + src_r0 * cols, std::size_t(half_part) * cols);
      std::memcpy(host1.data() + dst_r * cols, src_w + src_r1 * cols, std::size_t(half_part) * cols);
      std::memcpy(scale0.data() + dst_r, src_s.data() + src_r0, std::size_t(half_part) * sizeof(float));
      std::memcpy(scale1.data() + dst_r, src_s.data() + src_r1, std::size_t(half_part) * sizeof(float));
    }

    w0 = alloc_int8_weight(model.heap, shard_rows, cols);
    upload_dev0(w0.codes, host0.data(), host0.size());
    upload_dev0(w0.scale, scale0.data(), scale0.size() * sizeof(float));

    tp2->run_on_rank1_sync([&] {
      w1 = alloc_int8_weight(tp2->rank1->heap, shard_rows, cols);
      CUDA_CHECK(cudaMemcpyAsync(w1.codes, host1.data(), host1.size(), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaMemcpyAsync(w1.scale, scale1.data(), scale1.size() * sizeof(float), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
    });

    if (file.has(root + base_name + ".bias")) {
      std::vector<__nv_bfloat16> src_b(std::size_t(n_parts) * part_rows);
      read_into(file, root + base_name + ".bias", src_b.data(), src_b.size());
      bias0.resize(shard_rows);
      bias1.resize(shard_rows);
      for (int p = 0; p < n_parts; ++p) {
        const std::size_t src_r0 = std::size_t(p) * part_rows;
        const std::size_t src_r1 = src_r0 + half_part;
        const std::size_t dst_r = std::size_t(p) * half_part;
        std::memcpy(bias0.data() + dst_r, src_b.data() + src_r0, std::size_t(half_part) * sizeof(__nv_bfloat16));
        std::memcpy(bias1.data() + dst_r, src_b.data() + src_r1, std::size_t(half_part) * sizeof(__nv_bfloat16));
      }
      void* db0 = model.heap.alloc(bias0.size() * sizeof(__nv_bfloat16));
      upload_dev0(db0, bias0.data(), bias0.size() * sizeof(__nv_bfloat16));
      w0.bias = static_cast<const __nv_bfloat16*>(db0);
      tp2->run_on_rank1_sync([&] {
        void* db1 = tp2->rank1->heap.alloc(bias1.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpyAsync(db1, bias1.data(), bias1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, tp2->stream1));
        CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
        w1.bias = static_cast<const __nv_bfloat16*>(db1);
      });
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  // 按列分片（out_proj: [5376, 7168] -> [5376, 3584]；fc2: [5376, 14336] -> [5376, 7168]）
  // 偏置只保留在 rank 0，避免双卡 AllReduce 求和时重复叠加
  auto load_col_sharded_int8 = [&](const std::string& base_name, int rows, int full_cols,
                                   linear::Weight& w0, linear::Weight& w1) {
    const int half_cols = full_cols / 2;
    const TensorView& tv_w = file.at(root + base_name + ".weight");
    const auto* src_w = static_cast<const std::byte*>(tv_w.data);
    std::vector<float> src_s(rows);
    read_into(file, root + base_name + ".weight_scale", src_s.data(), src_s.size());

    host0.resize(std::size_t(rows) * half_cols);
    host1.resize(std::size_t(rows) * half_cols);
    copy_cols_slice(src_w, host0.data(), rows, full_cols, 0, half_cols, 1);
    copy_cols_slice(src_w, host1.data(), rows, full_cols, half_cols, half_cols, 1);

    w0 = alloc_int8_weight(model.heap, rows, half_cols);
    upload_dev0(w0.codes, host0.data(), host0.size());
    upload_dev0(w0.scale, src_s.data(), src_s.size() * sizeof(float));

    tp2->run_on_rank1_sync([&] {
      w1 = alloc_int8_weight(tp2->rank1->heap, rows, half_cols);
      CUDA_CHECK(cudaMemcpyAsync(w1.codes, host1.data(), host1.size(), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaMemcpyAsync(w1.scale, src_s.data(), src_s.size() * sizeof(float), cudaMemcpyHostToDevice, tp2->stream1));
      CUDA_CHECK(cudaStreamSynchronize(tp2->stream1));
    });

    if (file.has(root + base_name + ".bias")) {
      bias0.resize(rows);
      read_into(file, root + base_name + ".bias", bias0.data(), bias0.size());
      void* db0 = model.heap.alloc(bias0.size() * sizeof(__nv_bfloat16));
      upload_dev0(db0, bias0.data(), bias0.size() * sizeof(__nv_bfloat16));
      w0.bias = static_cast<const __nv_bfloat16*>(db0);
      w1.bias = nullptr;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };

  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    Block& b0 = model.weights.blocks[i];
    Block& b1 = tp2->rank1->weights.blocks[i];
    model.weights.block_offset[i] = model.heap.used();

    load_replicated_bf16(at + "norm1.weight", hidden, b0.norm1, b1.norm1);
    load_replicated_bf16(at + "norm2.weight", hidden, b0.norm2, b1.norm2);
    load_replicated_bf16(at + "attn.q_norm.weight", head_dim, b0.q_norm, b1.q_norm);
    load_replicated_bf16(at + "attn.k_norm.weight", head_dim, b0.k_norm, b1.k_norm);
    load_replicated_bf16(at + "adaln_proj.linear.weight", std::size_t(kAdalnRows) * curve_dim, b0.adaln, b1.adaln);
    load_replicated_f32_bias(at + "adaln_proj.linear.bias", kAdalnRows, b0.adaln_bias, b1.adaln_bias);

    load_row_sharded_int8(at + "attn.qkv_proj", 3, heads * head_dim, hidden, b0.qkv, b1.qkv);
    load_col_sharded_int8(at + "attn.out_proj", hidden, heads * head_dim, b0.out, b1.out);
    load_row_sharded_int8(at + "mlp.fc1", 2, ffn, hidden, b0.fc1, b1.fc1);
    load_col_sharded_int8(at + "mlp.fc2", hidden, ffn, b0.fc2, b1.fc2);

    b1.base_adaln = b1.adaln;
    b1.base_adaln_bias = b1.adaln_bias;
    model.weights.block_bytes[i] = model.heap.used() - model.weights.block_offset[i];
  }

#if defined(TELA_ROCM)
  warmup_rocm_blas_on_device(stream);
  tp2->run_on_rank1_sync([&] { warmup_rocm_blas_on_device(tp2->stream1); });
#endif

  tp2->rank1->tp2_ref = tp2.get();
  model.tp2_ref = tp2.get();
  model.tp2 = std::move(tp2);

  log("tp2", std::format("loaded 50 DiT blocks in TP=2 across GPU {} ({:.2f} GB) and GPU {} ({:.2f} GB) | heads={}/gpu | p2p={}",
                         dev0, double(model.heap.used()) / 1e9, dev1,
                         double(model.tp2->rank1->heap.used()) / 1e9, kTpHeads, p2p_ok ? "on" : "host_staged"));
  return true;
}

void tp2_prepare(Model& model, const Request& request, const plan::Settings& attention, int eval_count,
                 cudaStream_t stream) {
  if (!model.tp2) return;
  Tp2State& tp2 = *model.tp2;
  const Buffers& b0 = model.buffers;
  const layout::Layout& layout = request.layout;
  int rows = std::max(layout.rows, request.layout_no_kf.rows);
  if (request.layout_uncond.rows > 0) rows = std::max(rows, request.layout_uncond.rows);
  if (request.layout_uncond_no_kf.rows > 0) rows = std::max(rows, request.layout_uncond_no_kf.rows);
  for (const layout::Layout& extra : request.extra_layouts) rows = std::max(rows, extra.rows);
  const int steps = std::max(1, eval_count);

  // 确保 GPU 0 静态表构建完毕后再跨卡拷贝至 GPU 1
  CUDA_CHECK(cudaStreamSynchronize(stream));

  tp2.run_on_rank1_sync([&] {
    Model& m1 = *tp2.rank1;
    Buffers& b1 = m1.buffers;
    b1 = {};
    b1.timesteps = b0.timesteps;
    b1.range_count = b0.range_count;
    b1.step_ranges_cap = b0.step_ranges_cap;
    b1.row_mod_stride = b0.row_mod_stride;
    b1.qkv_chunk = b0.qkv_chunk;
    b1.head_groups = b0.head_groups;
    b1.swiglu_chunk = b0.swiglu_chunk;
    b1.swiglu_quant = b0.swiglu_quant;
    b1.skip_reuse = b0.skip_reuse;
    b1.qkv_cfg_branch = b0.qkv_cfg_branch;
    b1.attn_ws_bytes = b0.attn_ws_bytes;
    b1.attn_scratch_bytes = b0.attn_scratch_bytes;
    b1.out_scratch_bytes = b0.out_scratch_bytes;
    b1.mlp_scratch_bytes = b0.mlp_scratch_bytes;
    b1.use_step_staging = false;

    const plan::ModelDims tp_plan_dims{block_count, kTpHeads, head_dim, hidden};
    auto max_plan_state = [&](const layout::Layout& l) -> std::size_t {
      return l.rows > 0 ? plan::state_bytes(attention, l.plan, tp_plan_dims) : 0;
    };
    auto max_plan_scratch = [&](const layout::Layout& l) -> std::size_t {
      return l.rows > 0 ? plan::scratch_bytes(attention, l.plan, kTpHeads) : 0;
    };
    std::size_t plan_state_n = std::max({max_plan_state(layout), max_plan_state(request.layout_no_kf),
                                         max_plan_state(request.layout_uncond), max_plan_state(request.layout_uncond_no_kf)});
    std::size_t plan_scratch_n = std::max({max_plan_scratch(layout), max_plan_scratch(request.layout_no_kf),
                                           max_plan_scratch(request.layout_uncond), max_plan_scratch(request.layout_uncond_no_kf)});
    for (const layout::Layout& extra : request.extra_layouts) {
      plan_state_n = std::max(plan_state_n, max_plan_state(extra));
      plan_scratch_n = std::max(plan_scratch_n, max_plan_scratch(extra));
    }

    const int range_cap = std::max(b1.range_count, b1.step_ranges_cap);
    const int row_mod_cap = std::max(b1.row_mod_stride, rows);
    std::size_t total = 0;
    auto measure = [&](std::size_t bytes) {
      const std::size_t off = round_up(total, std::size_t(256));
      total = off + bytes;
      return off;
    };
    const std::size_t off_h = measure(std::size_t(rows) * hidden * sizeof(__nv_bfloat16));
    const std::size_t off_y = measure(std::size_t(rows) * hidden * sizeof(__nv_bfloat16));
    const std::size_t off_attn = measure(std::size_t(rows) * kTpInner * sizeof(__nv_bfloat16));
    const std::size_t off_adaln = measure(std::size_t(b1.timesteps) * modalities * 6 * hidden * sizeof(float));
    const std::size_t off_rope = measure(std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16));
    const std::size_t off_curve = measure(std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float));
    const std::size_t off_ranges = measure(std::size_t(steps) * range_cap * sizeof(norm::Range));
    const std::size_t off_row_mod = measure(std::size_t(steps) * row_mod_cap * sizeof(std::int32_t));
    const std::size_t off_plan_state = measure(plan_state_n);
    const std::size_t off_plan_scratch = measure(plan_scratch_n);
    const std::size_t off_attn_sc = measure(std::max<std::size_t>(b1.attn_scratch_bytes, 256));
    const std::size_t off_out_sc = measure(std::max<std::size_t>(b1.out_scratch_bytes, 256));
    const std::size_t off_mlp_sc = measure(std::max<std::size_t>(b1.mlp_scratch_bytes, 256));
    const std::size_t off_qkv_stats =
        b1.qkv_chunk > 0
            ? measure(std::size_t(block_count * k_qkv_branches) * attn::chunked::stats_floats_per_slot(kTpHeads) * sizeof(float))
            : 0;
    const std::size_t off_qkv_vpeak =
        b1.qkv_chunk > 0 ? measure(std::size_t(kTpHeads) * attn::head_dim * sizeof(float)) : 0;

    m1.arena.resize(total);
    auto at_off = [&](std::size_t off) -> void* { return m1.arena.at(off); };

    b1.h = static_cast<__nv_bfloat16*>(at_off(off_h));
    b1.y = static_cast<__nv_bfloat16*>(at_off(off_y));
    b1.attn = static_cast<__nv_bfloat16*>(at_off(off_attn));
    b1.adaln = static_cast<float*>(at_off(off_adaln));
    b1.rope = static_cast<__nv_bfloat16*>(at_off(off_rope));
    b1.curve = static_cast<float*>(at_off(off_curve));
    b1.ranges = static_cast<norm::Range*>(at_off(off_ranges));
    tp2.rank1_row_mod_base = static_cast<std::int32_t*>(at_off(off_row_mod));
    b1.row_mod = b1.row_mod_stride > 0 ? tp2.rank1_row_mod_base : nullptr;
    b1.plan_state = at_off(off_plan_state);
    b1.plan_scratch = at_off(off_plan_scratch);
    b1.attn_scratch = at_off(off_attn_sc);
    b1.out_scratch = at_off(off_out_sc);
    b1.mlp_scratch = at_off(off_mlp_sc);
    b1.qkv_stats = b1.qkv_chunk > 0 ? static_cast<float*>(at_off(off_qkv_stats)) : nullptr;
    b1.qkv_v_peak_next = b1.qkv_chunk > 0 ? static_cast<float*>(at_off(off_qkv_vpeak)) : nullptr;
    b1.qkv_stats_valid.fill(false);

    // 跨卡同步初始静态请求表（GPU 0 -> GPU 1）
    const int init_rows = layout.rows;
    CUDA_CHECK(cudaMemcpyPeerAsync(b1.rope, tp2.dev1, b0.rope, tp2.dev0,
                                   std::size_t(init_rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16), tp2.stream1));
    CUDA_CHECK(cudaMemcpyPeerAsync(b1.curve, tp2.dev1, b0.curve, tp2.dev0,
                                   std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float), tp2.stream1));
    CUDA_CHECK(cudaMemcpyPeerAsync(b1.ranges, tp2.dev1, b0.ranges, tp2.dev0,
                                   std::size_t(steps) * b1.range_count * sizeof(norm::Range), tp2.stream1));
    if (b1.row_mod && b0.row_mod) {
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.row_mod, tp2.dev1, b0.row_mod, tp2.dev0,
                                     std::size_t(steps) * b1.row_mod_stride * sizeof(std::int32_t), tp2.stream1));
    }

    m1.plan = plan::open(attention);
    plan::begin(attention, layout.plan, tp_plan_dims, m1.plan, b1.plan_state, tp2.stream1);
    CUDA_CHECK(cudaStreamSynchronize(tp2.stream1));
  });

  tp2.prepared_eval_count = steps;
  tp2.prepared_max_rows = rows;
  tp2.synced_rope = b0.rope;
  tp2.synced_curve = b0.curve;
  tp2.synced_ranges = b0.ranges;
  tp2.synced_row_mod = b0.row_mod;
  tp2.synced_layout_rows = layout.rows;
  tp2.synced_range_count = b0.range_count;
  tp2.synced_row_mod_stride = b0.row_mod_stride;
  tp2.synced_qkv_branch = b0.qkv_cfg_branch;

  tp2.y_ptr[0] = b0.y;
  tp2.y_ptr[1] = tp2.rank1->buffers.y;

  if (!tp2.p2p_enabled) {
    const std::size_t need = std::size_t(rows) * hidden * sizeof(__nv_bfloat16);
    if (tp2.peer_y_cap < need) {
      if (tp2.peer_y_buf[0]) {
        (void)cudaFree(tp2.peer_y_buf[0]);
        tp2.peer_y_buf[0] = nullptr;
      }
      CUDA_CHECK(cudaMalloc(&tp2.peer_y_buf[0], need));
      tp2.run_on_rank1_sync([&] {
        if (tp2.peer_y_buf[1]) {
          (void)cudaFree(tp2.peer_y_buf[1]);
          tp2.peer_y_buf[1] = nullptr;
        }
        CUDA_CHECK(cudaMalloc(&tp2.peer_y_buf[1], need));
      });
      tp2.peer_y_cap = need;
    }
  }
}

void tp2_allreduce_add_gated(Tp2State& tp2, int rank, int phase, const __nv_bfloat16* y_local,
                             const float* gate_table, int gate_stride, const norm::Range* ranges,
                             int range_count, const std::int32_t* row_mod, __nv_bfloat16* h_local,
                             int rows, int cols, cudaStream_t stream) {
  const int peer = rank ^ 1;
  // 1. 标记本卡 y_local 就绪，双线程栅栏确保对端已 record 事件
  CUDA_CHECK(cudaEventRecord(tp2.ev_ready[rank][phase], stream));
  tp2.barrier_two(tp2.phase_arrive[phase], tp2.phase_gen[phase]);

  // 2. 等待对端 y_local 就绪，融合 P2P 直读（或无 P2P 拷贝）+ 求和 + 门控残差回写
  CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_ready[peer][phase], 0));
  const __nv_bfloat16* peer_ptr = tp2.y_ptr[peer];
  if (!tp2.p2p_enabled) {
    const int my_dev = (rank == 0) ? tp2.dev0 : tp2.dev1;
    const int peer_dev = (peer == 0) ? tp2.dev0 : tp2.dev1;
    CUDA_CHECK(cudaMemcpyPeerAsync(tp2.peer_y_buf[rank], my_dev, tp2.y_ptr[peer], peer_dev,
                                   std::size_t(rows) * cols * sizeof(__nv_bfloat16), stream));
    peer_ptr = tp2.peer_y_buf[rank];
  }
  const dim3 grid(((cols >> 2) + 255) / 256, rows);
  tp2_allreduce_add_gated_vec4_kernel<<<grid, 256, 0, stream>>>(
      y_local, peer_ptr, gate_table, gate_stride, ranges, range_count, row_mod, h_local, rows, cols);
  CUDA_CHECK(cudaGetLastError());

  // 3. 标记本卡已读完对端 y_local，防对端下一块覆写
  CUDA_CHECK(cudaEventRecord(tp2.ev_done[rank][phase], stream));
  tp2.barrier_two(tp2.done_arrive[phase], tp2.done_gen[phase]);
  CUDA_CHECK(cudaStreamWaitEvent(stream, tp2.ev_done[peer][phase], 0));
}

void tp2_run_blocks(Model& model, const Request& request, int eval_idx, int eval_count, float sigma,
                    const Modulation& mod, const plan::Settings& attention, bool allow_block_progress,
                    cudaStream_t stream, std::uint64_t skip_block_mask) {
  if (controlnet::is_on(request, sigma)) {
    throw std::runtime_error("tp2: ControlNet is not supported under TELA_TP=2 yet (unset TELA_TP for ControlNet)");
  }
  Tp2State& tp2 = *model.tp2;
  Model& m1 = *tp2.rank1;
  const Buffers& b0 = model.buffers;
  const layout::Layout& layout = request.active_layout(sigma);
  const int rows = layout.rows;

  // 若发生 CFG 分支切换或 keyframe_until 动态切表，将当前活动静态表实时同步到 GPU 1
  const bool table_changed = (b0.rope != tp2.synced_rope) || (b0.curve != tp2.synced_curve) ||
                             (b0.ranges != tp2.synced_ranges) || (b0.row_mod != tp2.synced_row_mod) ||
                             (rows != tp2.synced_layout_rows) || (b0.range_count != tp2.synced_range_count) ||
                             (b0.row_mod_stride != tp2.synced_row_mod_stride);
  if (table_changed) {
    const int steps = std::max(1, std::min(tp2.prepared_eval_count, eval_count));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    tp2.run_on_rank1_sync([&] {
      Buffers& b1 = m1.buffers;
      b1.range_count = b0.range_count;
      b1.row_mod_stride = b0.row_mod_stride;
      b1.row_mod = (b0.row_mod && b0.row_mod_stride > 0) ? tp2.rank1_row_mod_base : nullptr;
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.rope, tp2.dev1, b0.rope, tp2.dev0,
                                     std::size_t(rows) * 3 * rope_freqs * 4 * sizeof(__nv_bfloat16), tp2.stream1));
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.curve, tp2.dev1, b0.curve, tp2.dev0,
                                     std::size_t(steps) * b1.timesteps * curve_dim * sizeof(float), tp2.stream1));
      CUDA_CHECK(cudaMemcpyPeerAsync(b1.ranges, tp2.dev1, b0.ranges, tp2.dev0,
                                     std::size_t(steps) * b1.range_count * sizeof(norm::Range), tp2.stream1));
      if (b0.row_mod && b1.row_mod) {
        CUDA_CHECK(cudaMemcpyPeerAsync(b1.row_mod, tp2.dev1, b0.row_mod, tp2.dev0,
                                       std::size_t(steps) * b1.row_mod_stride * sizeof(std::int32_t), tp2.stream1));
      }
      const plan::ModelDims tp_plan_dims{block_count, kTpHeads, head_dim, hidden};
      plan::release_caches(m1.plan);
      plan::begin(attention, layout.plan, tp_plan_dims, m1.plan, b1.plan_state, tp2.stream1);
      CUDA_CHECK(cudaStreamSynchronize(tp2.stream1));
    });
    tp2.synced_rope = b0.rope;
    tp2.synced_curve = b0.curve;
    tp2.synced_ranges = b0.ranges;
    tp2.synced_row_mod = b0.row_mod;
    tp2.synced_layout_rows = rows;
    tp2.synced_range_count = b0.range_count;
    tp2.synced_row_mod_stride = b0.row_mod_stride;
  }

  m1.buffers.qkv_cfg_branch = b0.qkv_cfg_branch;
  tp2.synced_qkv_branch = b0.qkv_cfg_branch;
  tp2.y_ptr[0] = b0.y;
  tp2.y_ptr[1] = m1.buffers.y;

  // 将本步输入隐状态 b.h 从 GPU 0 广播至 GPU 1
  CUDA_CHECK(cudaEventRecord(tp2.ev_h_bcast, stream));
  tp2.launch_on_rank1([&] {
    CUDA_CHECK(cudaStreamWaitEvent(tp2.stream1, tp2.ev_h_bcast, 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(m1.buffers.h, tp2.dev1, model.buffers.h, tp2.dev0,
                                   std::size_t(rows) * hidden * sizeof(__nv_bfloat16), tp2.stream1));
    for (int block = 0; block < block_count; ++block) {
      if (block < 64 && ((skip_block_mask >> block) & 1ULL) != 0) continue;
      const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
      run_block(m1, m1.weights.blocks[block], at, mod, attention, m1.buffers.h, tp2.stream1, &layout);
    }
  });

  // Rank 0 在 GPU 0 上并行跑 50 个块
  for (int block = 0; block < block_count; ++block) {
    if (block < 64 && ((skip_block_mask >> block) & 1ULL) != 0) continue;
    const plan::Position at{.step = eval_idx, .steps = eval_count, .block = block, .blocks = block_count, .layout = &layout.plan};
    run_block(model, model.weights.blocks[block], at, mod, attention, model.buffers.h, stream, &layout);
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, eval_idx, eval_count, block + 1, block_count, stream);
    }
  }

  tp2.wait_rank1();
}

}  // namespace tela::model
