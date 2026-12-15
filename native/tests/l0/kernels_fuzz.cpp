#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "nvfp4_oracle.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr std::uint64_t k_default_fuzz_seed = 0x7E1AF02201ULL;
constexpr std::size_t k_blas_ws_bytes = std::size_t{16} << 20;

std::uint64_t resolve_fuzz_seed() {
  const std::string env = os::env_var("TELA_FUZZ_SEED");
  if (env.empty()) return k_default_fuzz_seed;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env.c_str(), &end, 0);
  if (end == env.c_str() || *end != '\0' || parsed == 0) return k_default_fuzz_seed;
  return static_cast<std::uint64_t>(parsed);
}

enum class FuzzKind : std::uint8_t { bf16, int8, w4a8, int4, fp8, nvfp4, nvfp4a8 };

const char* kind_name(FuzzKind k) {
  switch (k) {
    case FuzzKind::bf16: return "bf16";
    case FuzzKind::int8: return "int8";
    case FuzzKind::w4a8: return "w4a8";
    case FuzzKind::int4: return "int4";
    case FuzzKind::fp8: return "fp8";
    case FuzzKind::nvfp4: return "nvfp4";
    case FuzzKind::nvfp4a8: return "nvfp4a8";
  }
  return "unknown";
}

std::vector<__nv_bfloat16> make_snapped_sparse_bf16(Rng& rng, int m, int cols) {
  std::vector<__nv_bfloat16> x(sz(m, cols), __float2bfloat16_rn(0.0f));
  for (__nv_bfloat16& v : x) {
    if ((rng.next() % 4u) == 0u) {
      const int q = static_cast<int>(rng.next() % 17u) - 8;
      v = __float2bfloat16_rn(static_cast<float>(q) * 0.25f);
    }
  }
  return x;
}

void check_out(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, double rel_bar, double abs_bar,
               const std::string& label) {
  const double mabs = test_gpu::max_abs(got, ref);
  const double rl2 = test_gpu::rel_l2(got, ref, true);
  require(std::isfinite(mabs) && std::isfinite(rl2), label + ": non-finite output");
  require(rl2 <= rel_bar || mabs <= abs_bar,
          label + ": rel_l2=" + std::to_string(rl2) + " max_abs=" + std::to_string(mabs));
}

void fuzz_bf16_case(Rng& rng, int m, int n, int k, cudaStream_t stream, const std::string& label) {
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  const auto w_h = make_snapped_sparse_bf16(rng, n, k);
  const auto ref = test_gpu::gemm_ref_f64(x_h.data(), w_h.data(), m, n, k);
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h), w_d(w_h);
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  y_d.poison_nan(stream);
  const linear::Weight w{.codes = w_d.ptr, .rows = n, .cols = k};
  const linear::Coded c = linear::bf16::quantize(linear::Input::plain, x_d.ptr, m, k, nullptr, stream);
  linear::bf16::multiply(c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.015, 0.015, label);
}

void fuzz_int8_case(Rng& rng, int m, int n, int k, cudaStream_t stream, const std::string& label) {
  std::vector<std::int8_t> codes(sz(n, k), 0);
  std::vector<float> row_scales(sz(n), 0.0f);
  for (int r = 0; r < n; ++r) {
    row_scales[sz(r)] = static_cast<float>(0.015625 * (1 + static_cast<int>(rng.next() % 4u)));
    for (int col = 0; col < k; ++col) {
      if ((rng.next() % 5u) == 0u) {
        codes[sz(r, k) + sz(col)] = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
      }
    }
  }
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    const auto x_rot = oracle::rotate(test_gpu::to_f64(x_h.data() + sz(mi, k), sz(k)));
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      const std::int8_t* wrow = codes.data() + sz(ni, k);
      for (int col = 0; col < k; ++col) acc += x_rot[sz(col)] * static_cast<double>(wrow[col]);
      ref[sz(mi, n) + sz(ni)] = acc * static_cast<double>(row_scales[sz(ni)]);
    }
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<std::int8_t> w_codes(codes);
  const DeviceBuf<float> w_scales(row_scales);
  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(linear::int8::coded_bytes(linear::Input::plain, m, k));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Weight w{.codes = w_codes.ptr, .scale = w_scales.ptr, .rows = n, .cols = k};
  const linear::Coded c = linear::int8::quantize(linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream);
  linear::int8::multiply(c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.025, 0.02, label);
}

void fuzz_int4_case(Rng& rng, linear::Path path, int m, int n, int k, int trial, cudaStream_t stream,
                    const std::string& label) {
  constexpr std::array<int, 3> k_grps = {64, 128, 256};
  const int grp = k_grps[static_cast<std::size_t>(trial) % k_grps.size()];
  const int rank = (trial & 1) ? 32 : 0;
  const bool with_bias = (trial & 2) != 0;

  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, rank, grp, with_bias, false, 0.02, 0.04, 0.08, 0.25);
  const Int4DeviceWeight dw(hw);
  const auto x_h = make_snapped_sparse_bf16(rng, m, k);

  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    const auto row_ref = test_gpu::oracle_row_int4(x_h.data() + sz(mi, k), hw, path);
    std::copy(row_ref.begin(), row_ref.end(), ref.begin() + static_cast<std::ptrdiff_t>(sz(mi, n)));
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(test_gpu::int4_coded_bytes(path, m, k, rank, grp));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Coded c =
      linear::quantize(linear::Format::int4, path, linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream, &dw.view);
  linear::multiply(linear::Format::int4, path, c, dw.view, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.015, 0.02, label);
}

void fuzz_fp8_case(Rng& rng, int m, int n, int k, DeviceBuf<std::uint8_t>& ws, cudaStream_t stream,
                   const std::string& label) {
  std::vector<std::uint8_t> x_h(sz(m, k), 0u);
  std::vector<std::uint8_t> w_h(sz(n, k), 0u);
  for (std::uint8_t& c : x_h) {
    if ((rng.next() % 4u) == 0u) {
      const float v = static_cast<float>(static_cast<int>(rng.next() % 11u) - 5) * 0.5f;
      c = linear::nvfp4::encode_e4m3(v);
    }
  }
  for (std::uint8_t& c : w_h) {
    if ((rng.next() % 5u) == 0u) {
      const float v = static_cast<float>(static_cast<int>(rng.next() % 9u) - 4) * 0.5f;
      c = linear::nvfp4::encode_e4m3(v);
    }
  }
  std::vector<double> ref(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      const std::size_t xo = sz(mi, k), wo = sz(ni, k);
      for (int col = 0; col < k; ++col) {
        acc += static_cast<double>(linear::nvfp4::decode_e4m3(x_h[xo + sz(col)])) *
               static_cast<double>(linear::nvfp4::decode_e4m3(w_h[wo + sz(col)]));
      }
      ref[sz(mi, n) + sz(ni)] = acc;
    }
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<std::uint8_t> x_d(x_h), w_d(w_h);
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  ws.poison(0xFF, stream);
  y_d.poison_nan(stream);
  const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_d.ptr,
                                                           .x = x_d.ptr,
                                                           .y = y_d.ptr,
                                                           .m = m,
                                                           .n = n,
                                                           .k = k,
                                                           .ab_type = CUDA_R_8F_E4M3,
                                                           .cd_type = CUDA_R_16BF,
                                                           .compute = CUBLAS_COMPUTE_32F,
                                                           .min_align = 16,
                                                           .workspace = ws.ptr,
                                                           .workspace_bytes = ws.bytes()},
                                         stream);
  require(ok, label + ": cuBLASLt FP8 found no algorithm");
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.03, 0.03, label);
}

void fuzz_nvfp4_case(Rng& rng, linear::Path path, int m, int n, int k, int trial, cudaStream_t stream,
                     const std::string& label) {
  const int hadamard = (trial & 1) ? 16 : 0;
  std::vector<float> w_f32(sz(n, k), 0.0f);
  for (float& v : w_f32) {
    if ((rng.next() % 4u) == 0u) v = static_cast<float>(static_cast<int>(rng.next() % 13u) - 6) * 0.125f;
  }
  std::vector<std::uint8_t> qw(sz(n, k / 2)), sw(sz(n, k / 16));
  float sw2 = 1.0f;
  linear::nvfp4::quantize_host(w_f32.data(), n, k, qw.data(), sw.data(), &sw2, hadamard == 16, true);

  DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
  const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, n, k, hadamard);
  const DeviceBuf<float> w_f32_d(w_f32);
  linear::nvfp4::quantize_weight(w_f32_d.ptr, w, stream, true);

  const auto x_h = make_snapped_sparse_bf16(rng, m, k);
  const auto x_f32 = test_gpu::to_f32(x_h);
  std::vector<double> ref(sz(m, n), 0.0);
  if (path == linear::Path::w4a8) {
    std::vector<std::uint8_t> qx(sz(m, k)), sx(sz(m, k / 32));
    linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), hadamard == 16);
    linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), qw.data(), sw.data(), sw2, m, n, k, ref.data());
  } else {
    std::vector<std::uint8_t> qx(sz(m, k / 2)), sx(sz(m, k / 16));
    std::vector<float> sx2(sz(m));
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), sx2.data(), hadamard == 16, true);
    linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, m, n, k,
                                       ref.data());
  }
  require(test_gpu::rms(ref) > 0.05, label + ": degenerate reference rms");

  const DeviceBuf<__nv_bfloat16> x_d(x_h);
  DeviceBuf<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
  DeviceBuf<__nv_bfloat16> y_d(sz(m, n));
  coded_mem.poison(0xFF, stream);
  y_d.poison_nan(stream);

  const linear::Coded c =
      linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_d.ptr, m, k, coded_mem.ptr, stream, &w);
  linear::multiply(linear::Format::nvfp4, path, c, w, y_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check_out(y_d.download(stream), ref, 0.03, 0.03, label);
}

void run_quant_fuzz(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr std::array<int, 12> k_m_pool = {1, 2, 3, 7, 8, 9, 15, 16, 31, 33, 65, 129};
  constexpr std::array<int, 6> k_n_pool = {16, 48, 80, 128, 192, 320};
  constexpr std::array<int, 4> k_k_pool = {256, 512, 768, 1024};

  std::vector<FuzzKind> kinds = {FuzzKind::bf16, FuzzKind::int8, FuzzKind::w4a8};
  if (facts.cc < 90) kinds.push_back(FuzzKind::int4);
  if (facts.has_fp8) kinds.push_back(FuzzKind::fp8);
  if (facts.has_fp4) {
    kinds.push_back(FuzzKind::nvfp4);
    kinds.push_back(FuzzKind::nvfp4a8);
  }

  DeviceBuf<std::uint8_t> fp8_ws(facts.has_fp8 ? k_blas_ws_bytes : 256);
  constexpr int k_trials = 40;
  for (int trial = 0; trial < k_trials; ++trial) {
    const FuzzKind kind = kinds[static_cast<std::size_t>(trial) % kinds.size()];
    const int m = k_m_pool[static_cast<std::size_t>(rng.next()) % k_m_pool.size()];
    const int n = k_n_pool[static_cast<std::size_t>(rng.next()) % k_n_pool.size()];
    const int k = k_k_pool[static_cast<std::size_t>(rng.next()) % k_k_pool.size()];
    const std::string label = std::string(kind_name(kind)) + " t=" + std::to_string(trial) +
                              " (" + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k) + ")";
    switch (kind) {
      case FuzzKind::bf16: fuzz_bf16_case(rng, m, n, k, stream, label); break;
      case FuzzKind::int8: fuzz_int8_case(rng, m, n, k, stream, label); break;
      case FuzzKind::w4a8: fuzz_int4_case(rng, linear::Path::w4a8, m, n, k, trial, stream, label); break;
      case FuzzKind::int4: fuzz_int4_case(rng, linear::Path::base, m, n, k, trial, stream, label); break;
      case FuzzKind::fp8: fuzz_fp8_case(rng, m, n, k, fp8_ws, stream, label); break;
      case FuzzKind::nvfp4: fuzz_nvfp4_case(rng, linear::Path::base, m, n, k, trial, stream, label); break;
      case FuzzKind::nvfp4a8: fuzz_nvfp4_case(rng, linear::Path::w4a8, m, n, k, trial, stream, label); break;
    }
  }
  std::printf("PASS kernels_fuzz part A: %d snapped-grid sparse quant cases verified (paths=%zu, sm_%d)\n", k_trials,
              kinds.size(), facts.cc);
}

struct GemmShape {
  const char* tag;
  int m;
  int n;
  int k;
  bool y_f32;
  bool with_bias;
};

void run_cublaslt_sweep(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr std::array<GemmShape, 16> k_bf16_shapes = {{
      {"odd_m7_wide", 7, 4096, 2048, true, false},
      {"odd_m15_wide", 15, 4096, 2048, true, false},
      {"odd_m1_bias", 1, 5376, 5120, false, true},
      {"odd_m17_qkv", 17, 6144, 2304, false, false},
      {"tile_m33_fc", 33, 5376, 2048, false, true},
      {"dit_qkv_m64", 64, 5376, 5376, false, false},
      {"dit_out_m128", 128, 5376, 7168, false, false},
      {"dit_fc1_m64", 64, 14336, 5376, false, false},
      {"dit_fc2_m32", 32, 5376, 14336, false, false},
      {"cond_proj_m8", 8, 5376, 5120, false, true},
      {"vision_qkv_m196", 196, 3456, 1152, false, false},
      {"vision_mlp_m256", 256, 4304, 1152, false, false},
      {"router_m256_f32", 256, 128, 2304, true, false},
      {"skinny_m256_n256", 256, 256, 8192, false, false},
      {"tall_m256_k256", 256, 8192, 256, false, false},
      {"vae_proj_m128_f32", 128, 2048, 4096, true, false},
  }};

  DeviceBuf<std::uint8_t> ws(k_blas_ws_bytes);
  std::size_t max_x = 0, max_w = 0, max_y = 0, max_n = 0;
  for (const GemmShape& s : k_bf16_shapes) {
    max_x = std::max(max_x, sz(s.m, s.k));
    max_w = std::max(max_w, sz(s.n, s.k));
    max_y = std::max(max_y, sz(s.m, s.n));
    max_n = std::max(max_n, sz(s.n));
  }

  const auto x_bf16_h = test_gpu::rand_bf16_g4(rng, max_x, 0.25);
  const auto w_bf16_h = test_gpu::rand_bf16_g4(rng, max_w, 0.125);
  const auto bias_bf16_h = test_gpu::rand_bf16_g4(rng, max_n, 0.2);
  const DeviceBuf<__nv_bfloat16> x_bf16(x_bf16_h), w_bf16(w_bf16_h), bias_bf16(bias_bf16_h);
  DeviceBuf<__nv_bfloat16> y_bf16(max_y);
  DeviceBuf<float> y_f32(max_y);

  auto read_y_elem = [&](bool is_f32, std::size_t idx) -> float {
    if (is_f32) {
      float v = 0.0f;
      CUDA_CHECK(cudaMemcpy(&v, y_f32.ptr + idx, sizeof(float), cudaMemcpyDeviceToHost));
      return v;
    }
    __nv_bfloat16 u{};
    CUDA_CHECK(cudaMemcpy(&u, y_bf16.ptr + idx, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    return __bfloat162float(u);
  };

  perf::state().reset();
  for (const GemmShape& s : k_bf16_shapes) {
    if (s.y_f32) y_f32.poison_nan(stream);
    else y_bf16.poison_nan(stream);
    const linear::DenseGemm g{.w = w_bf16.ptr,
                              .x = x_bf16.ptr,
                              .y = s.y_f32 ? static_cast<void*>(y_f32.ptr) : static_cast<void*>(y_bf16.ptr),
                              .bias = (!s.y_f32 && s.with_bias) ? static_cast<const void*>(bias_bf16.ptr) : nullptr,
                              .m = s.m,
                              .n = s.n,
                              .k = s.k,
                              .ab_type = CUDA_R_16BF,
                              .cd_type = s.y_f32 ? CUDA_R_32F : CUDA_R_16BF,
                              .compute = CUBLAS_COMPUTE_32F,
                              .min_align = 16,
                              .workspace = ws.ptr,
                              .workspace_bytes = ws.bytes()};
    linear::dense_gemm(g, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double tol = s.y_f32 ? 0.02 : 0.03;
    for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
      const float got_v = read_y_elem(s.y_f32, sz(pos.first, s.n) + sz(pos.second));
      double ref_v = (!s.y_f32 && s.with_bias) ? check::scalar_f64(bias_bf16_h[sz(pos.second)]) : 0.0;
      const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
      for (int c = 0; c < s.k; ++c) {
        ref_v += check::scalar_f64(x_bf16_h[xo + sz(c)]) * check::scalar_f64(w_bf16_h[wo + sz(c)]);
      }
      require(std::isfinite(got_v), std::string(s.tag) + ": non-finite BF16 cuBLASLt output");
      require(std::fabs(static_cast<double>(got_v) - ref_v) <= tol * std::fabs(ref_v) + tol,
              std::string(s.tag) + ": BF16 cuBLASLt mismatch");
    }
  }

  constexpr std::array<GemmShape, 4> k_quant_shapes = {{
      {"q_256x2048x2048", 256, 2048, 2048, false, false},
      {"q_128x4096x2048", 128, 4096, 2048, false, false},
      {"q_64x2304x2304", 64, 2304, 2304, false, false},
      {"q_256x256x4096", 256, 256, 4096, false, false},
  }};
  std::size_t max_qx = 0, max_qw = 0, max_qy = 0;
  for (const GemmShape& s : k_quant_shapes) {
    max_qx = std::max(max_qx, sz(s.m, s.k));
    max_qw = std::max(max_qw, sz(s.n, s.k));
    max_qy = std::max(max_qy, sz(s.m, s.n));
  }

  int fp8_checked = 0;
  if (facts.has_fp8) {
    std::vector<std::uint8_t> x_fp8_h(max_qx), w_fp8_h(max_qw);
    for (std::uint8_t& c : x_fp8_h) c = linear::nvfp4::encode_e4m3(static_cast<float>(2.0 * rng.uniform() - 1.0));
    for (std::uint8_t& c : w_fp8_h) c = linear::nvfp4::encode_e4m3(static_cast<float>(rng.uniform() - 0.5));
    const DeviceBuf<std::uint8_t> x_fp8(x_fp8_h), w_fp8(w_fp8_h);
    for (const GemmShape& s : k_quant_shapes) {
      y_bf16.poison_nan(stream);
      const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_fp8.ptr,
                                                               .x = x_fp8.ptr,
                                                               .y = y_bf16.ptr,
                                                               .m = s.m,
                                                               .n = s.n,
                                                               .k = s.k,
                                                               .ab_type = CUDA_R_8F_E4M3,
                                                               .cd_type = CUDA_R_16BF,
                                                               .compute = CUBLAS_COMPUTE_32F,
                                                               .min_align = 16,
                                                               .workspace = ws.ptr,
                                                               .workspace_bytes = ws.bytes()},
                                             stream);
      require(ok, std::string(s.tag) + ": cuBLASLt FP8 returned false");
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        const float got_v = read_y_elem(false, sz(pos.first, s.n) + sz(pos.second));
        double ref_v = 0.0;
        const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
        for (int c = 0; c < s.k; ++c) {
          ref_v += static_cast<double>(linear::nvfp4::decode_e4m3(x_fp8_h[xo + sz(c)])) *
                   static_cast<double>(linear::nvfp4::decode_e4m3(w_fp8_h[wo + sz(c)]));
        }
        require(std::isfinite(got_v), std::string(s.tag) + ": non-finite FP8 cuBLASLt output");
        require(std::fabs(static_cast<double>(got_v) - ref_v) <= 0.04 * std::fabs(ref_v) + 0.25,
                std::string(s.tag) + ": FP8 cuBLASLt mismatch");
      }
      ++fp8_checked;
    }
  }

  int int8_checked = 0;
  {
    std::vector<std::int8_t> x_i8_h(max_qx), w_i8_h(max_qw);
    for (std::int8_t& c : x_i8_h) c = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
    for (std::int8_t& c : w_i8_h) c = static_cast<std::int8_t>(static_cast<int>(rng.next() % 17u) - 8);
    const DeviceBuf<std::int8_t> x_i8(x_i8_h), w_i8(w_i8_h);
    DeviceBuf<std::int32_t> y_i32(max_qy);
    for (const GemmShape& s : k_quant_shapes) {
      y_i32.poison(0xFF, stream);
      const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = w_i8.ptr,
                                                               .x = x_i8.ptr,
                                                               .y = y_i32.ptr,
                                                               .m = s.m,
                                                               .n = s.n,
                                                               .k = s.k,
                                                               .ab_type = CUDA_R_8I,
                                                               .cd_type = CUDA_R_32I,
                                                               .compute = CUBLAS_COMPUTE_32I,
                                                               .min_align = 16,
                                                               .workspace = ws.ptr,
                                                               .workspace_bytes = ws.bytes()},
                                             stream);
      require(ok, std::string(s.tag) + ": cuBLASLt INT8 returned false");
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        std::int32_t got_v = 0;
        const std::size_t idx = sz(pos.first, s.n) + sz(pos.second);
        CUDA_CHECK(cudaMemcpy(&got_v, y_i32.ptr + idx, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        std::int32_t ref_v = 0;
        const std::size_t xo = sz(pos.first, s.k), wo = sz(pos.second, s.k);
        for (int c = 0; c < s.k; ++c) ref_v += static_cast<std::int32_t>(x_i8_h[xo + sz(c)]) * w_i8_h[wo + sz(c)];
        require(got_v == ref_v, std::string(s.tag) + ": INT8 cuBLASLt exact mismatch");
      }
      ++int8_checked;
    }
  }

  const std::size_t note_count = perf::state().snapshot().notes.size();
  const std::string warns = perf::state().format_warnings();
  require(note_count == 0 && warns.empty(), "unexpected cuBLASLt fallback warnings: " + warns);
  std::printf("PASS kernels_fuzz part B: cuBLASLt sweep (bf16=%zu, fp8=%d, int8=%d, sm_%d)\n", k_bf16_shapes.size(),
              fp8_checked, int8_checked, facts.cc);
}

}  // namespace

int main() {
  const std::uint64_t seed = resolve_fuzz_seed();
  std::printf("INFO kernels_fuzz: seed=0x%016llx (override with TELA_FUZZ_SEED)\n",
              static_cast<unsigned long long>(seed));
  return test_gpu::run("kernels_fuzz", [seed] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create();
    Rng rng{seed};
    run_quant_fuzz(facts, stream.get(), rng);
    run_cublaslt_sweep(facts, stream.get(), rng);
  });
}
