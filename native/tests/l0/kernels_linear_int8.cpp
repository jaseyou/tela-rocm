#include "check.h"
#include "core/check.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Fnv1a64;
using test_gpu::Rng;
using test_gpu::sz;

struct Shape {
  const char* name;
  int n, k;
  bool is_swiglu;
};

constexpr Shape k_shapes[] = {{"qkv", 21504, 5376, false}, {"out", 5376, 7168, false},
                              {"fc1", 28672, 5376, false}, {"fc2", 5376, 14336, true}};
constexpr int k_row_counts[] = {1, 64, 4096};
constexpr double k_floor_margin = 1.02;
constexpr int k_checked_rows = 8;
#if defined(TELA_ROCM)
constexpr std::uint64_t k_locked_hash = 0x7fd7eec7a5b27e28ull;
#else
constexpr std::uint64_t k_locked_hash = 0xd330409edd5e6473ull;
#endif

struct Weights {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
  DeviceBuf<std::int8_t> device_codes;
  DeviceBuf<float> device_scale;
  int rows, cols;

  Weights(Rng& rng, int rows_, int cols_) : codes(sz(rows_, cols_)), scale(sz(rows_)), rows(rows_), cols(cols_) {
    for (std::int8_t& c : codes) c = static_cast<std::int8_t>(std::lround(std::clamp(30.0 * test_gpu::gaussian4(rng), -127.0, 127.0)));
    for (float& s : scale) s = static_cast<float>((0.5 + rng.uniform()) * 1e-3);
    device_codes = DeviceBuf<std::int8_t>(codes);
    device_scale = DeviceBuf<float>(scale);
  }
  linear::Weight view(const __nv_bfloat16* bias = nullptr) const {
    return {.codes = device_codes.ptr, .scale = device_scale.ptr, .bias = bias, .rows = rows, .cols = cols};
  }
};

struct Errors {
  double ours, floor;
};

Errors score(const Weights& weights, const Shape& shape, int m, Rng& rng, const std::vector<__nv_bfloat16>& bias_host,
             const std::string& label) {
  const int cols_in = shape.is_swiglu ? 2 * shape.k : shape.k;
  const linear::Input input = shape.is_swiglu ? linear::Input::swiglu : linear::Input::plain;
  const auto x = test_gpu::rand_outlier_rows(rng, m, cols_in, 1.0, m > 1 ? 0 : -1, true);
  const DeviceBuf<__nv_bfloat16> device_x(x), device_bias(bias_host);
  DeviceBuf<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, shape.k));
  DeviceBuf<__nv_bfloat16> y(sz(m, shape.n));
  const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.ptr, m, shape.k, memory.ptr, 0);
  linear::multiply(linear::Format::int8, linear::Path::base, coded, weights.view(bias_host.empty() ? nullptr : device_bias.ptr), y.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const int count = std::min(m, k_checked_rows);
  std::vector<std::vector<double>> rows;
  std::vector<double> got;
  for (int i = 0; i < count; ++i) {
    const int r = static_cast<int>(std::int64_t(i) * m / count);
    auto row = test_gpu::to_f64(x.data() + sz(r, cols_in), sz(cols_in));
    rows.push_back(shape.is_swiglu ? oracle::swiglu(row) : std::move(row));
    const auto out = test_gpu::download_vec<__nv_bfloat16>(y.ptr + sz(r, shape.n), sz(shape.n));
    for (const __nv_bfloat16& v : out) got.push_back(test_gpu::scalar_f64(v));
    if (m > 1 && r == 0 && bias_host.empty())
      require(std::all_of(out.begin(), out.end(), [](const __nv_bfloat16& v) { return __bfloat162float(v) == 0.f; }),
              label + ": the all-zero row did not give zeros");
  }
  const auto reference = oracle::products(rows, weights.codes.data(), weights.scale.data(), shape.n, shape.k,
                                          test_gpu::to_f64(bias_host.data(), bias_host.size()));
  const Errors errors{check::rel_l2(got, reference.exact), check::rel_l2(reference.floor, reference.exact)};
  std::printf("  %-8s m=%-5d  ours %.4e  floor %.4e  ratio %.4f  (ours vs floor %.2e)\n", label.c_str(), m,
              errors.ours, errors.floor, errors.ours / errors.floor, check::rel_l2(got, reference.floor));
  return errors;
}

void test_bias(Rng& rng) {
  const Shape narrow{"bias", 1024, 5376, false};
  const Weights weights(rng, narrow.n, narrow.k);
  const Errors errors = score(weights, narrow, 100, rng, test_gpu::rand_bf16_g4(rng, sz(narrow.n), 5.0), "bias");
  require(errors.ours <= k_floor_margin * errors.floor, "bias: error above the INT8 floor");
}

void test_linear(Rng& rng) {
  for (const Shape& shape : k_shapes) {
    const Weights weights(rng, shape.n, shape.k);
    for (int m : k_row_counts) {
      const Errors errors = score(weights, shape, m, rng, {}, shape.name);
      require(errors.ours <= k_floor_margin * errors.floor,
              std::string(shape.name) + " m=" + std::to_string(m) + ": error above the INT8 floor");
    }
  }
}

struct Round {
  std::vector<std::int8_t> codes;
  std::vector<float> scale;
};

Round code_weights(const DeviceBuf<float>& w, std::optional<std::uint64_t> seed, int rows, int cols,
                   DeviceBuf<std::int8_t>& codes, DeviceBuf<float>& scale) {
  linear::quantize_weight(linear::Format::int8, w.ptr, seed, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols}, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return {codes.download(), scale.download()};
}

void test_weight_round_trip(Rng& rng) {
  for (int cols : {5376, 14336}) {
    const int rows = cols == 5376 ? 96 : 24;
    std::vector<float> w(sz(rows, cols));
    for (std::size_t i = 0; i < w.size(); ++i)
      w[i] = static_cast<float>(0.02 * test_gpu::gaussian4(rng) * ((i % sz(cols)) % 61u == 3u ? 8.0 : 1.0));
    const DeviceBuf<float> device_w(w);
    DeviceBuf<std::int8_t> codes(w.size());
    DeviceBuf<float> scale(sz(rows));
    const std::string tag = "cols=" + std::to_string(cols) + " ";

    const Round nearest = code_weights(device_w, std::nullopt, rows, cols, codes, scale);
    const Round seeded = code_weights(device_w, 77, rows, cols, codes, scale);
    require(code_weights(device_w, 77, rows, cols, codes, scale).codes == seeded.codes, tag + "the same seed gave different codes");
    require(code_weights(device_w, 78, rows, cols, codes, scale).codes != seeded.codes, tag + "another seed gave the same codes");

    for (const Round* round : {&nearest, &seeded}) {
      const bool is_seeded = round == &seeded;
      double largest = 0, sum = 0;
      for (int r = 0; r < rows; ++r) {
        const std::size_t off = sz(r, cols);
        const auto rotated = oracle::rotate(std::vector<double>(w.begin() + static_cast<std::ptrdiff_t>(off),
                                                                w.begin() + static_cast<std::ptrdiff_t>(off + sz(cols))));
        double peak = 0;
        for (double v : rotated) peak = std::max(peak, std::fabs(v));
        const double step = peak / 127.0;
        require(std::fabs(static_cast<double>(round->scale[sz(r)]) - step) <= 1e-6 * step,
                tag + "row scale is not largest rotated magnitude / 127");
        for (int c = 0; c < cols; ++c) {
          const double off_c = static_cast<double>(round->codes[off + sz(c)]) - rotated[sz(c)] / step;
          largest = std::max(largest, std::fabs(off_c));
          sum += off_c;
        }
      }
      const double count = static_cast<double>(rows) * static_cast<double>(cols);
      std::printf("  weights %s%s  largest code error %.4f step, mean %.2e step\n", tag.c_str(),
                  is_seeded ? "seeded " : "nearest", largest, sum / count);
      require(largest <= (is_seeded ? 1.0 : 0.5) + 2e-3, tag + "a code is farther than the rounding allows from the rotated weight");
      if (is_seeded) require(std::fabs(sum / count) <= 5.0 * 0.5 / std::sqrt(count), tag + "stochastic rounding is biased");
    }
    require(test_gpu::count_diffs(nearest.codes, seeded.codes) > w.size() / 10u,
            tag + "seeded codes barely differ from nearest: no noise was added");

    for (const Round* round : {&nearest, &seeded}) {
      codes.upload(round->codes);
      scale.upload(round->scale);
      DeviceBuf<float> back(w.size());
      linear::dequantize_weight(linear::Format::int8, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols}, back.ptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto got = back.download();
      for (int r = 0; r < rows; ++r) {
        const std::size_t off = sz(r, cols);
        std::vector<double> coded(sz(cols));
        for (int c = 0; c < cols; ++c) coded[sz(c)] = static_cast<double>(round->codes[off + sz(c)]) * round->scale[sz(r)];
        const auto want = oracle::rotate(coded);
        double widest = 0, error = 0;
        for (double v : want) widest = std::max(widest, std::fabs(v));
        for (int c = 0; c < cols; ++c) {
          const double g = static_cast<double>(got[off + sz(c)]), d = g - static_cast<double>(w[off + sz(c)]);
          require(std::fabs(g - want[sz(c)]) <= 1e-5 * widest, tag + "dequantize differs from the oracle's un-rotation");
          error += d * d;
        }
        require(std::sqrt(error / static_cast<double>(cols)) <= static_cast<double>(round->scale[sz(r)]),
                tag + "the round trip moved a row by more than one INT8 step (rms)");
      }
    }
  }
}

std::uint64_t lock_case() {
  Rng rng(20261127);
  Fnv1a64 hash;
  auto run = [&](linear::Input input, int m, int n, int k, std::optional<std::uint64_t> seed) {
    const std::size_t w_elems = sz(n, k);
    const DeviceBuf<float> device_w(test_gpu::rand_f32_g4(rng, w_elems, 0.02));
    DeviceBuf<std::int8_t> codes(w_elems);
    DeviceBuf<float> scale(sz(n)), back(w_elems);
    const linear::Weight w_view{.codes = codes.ptr, .scale = scale.ptr, .rows = n, .cols = k};
    linear::quantize_weight(linear::Format::int8, device_w.ptr, seed, w_view, 0);
    linear::dequantize_weight(linear::Format::int8, w_view, back.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    hash.add(codes.download());
    hash.add(scale.download());
    hash.add(back.download());

    const DeviceBuf<__nv_bfloat16> device_x(
        test_gpu::rand_outlier_rows(rng, m, input == linear::Input::swiglu ? 2 * k : k, 1.0, 0, true));
    DeviceBuf<std::uint8_t> memory(linear::coded_bytes(linear::Format::int8, input, m, k));
    DeviceBuf<__nv_bfloat16> y(sz(m, n));
    const linear::Coded coded = linear::quantize(linear::Format::int8, linear::Path::base, input, device_x.ptr, m, k, memory.ptr, 0);
    linear::multiply(linear::Format::int8, linear::Path::base, coded, w_view, y.ptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    hash.add(test_gpu::download_vec<std::int8_t>(coded.codes, sz(m, k)));
    hash.add(test_gpu::download_vec<float>(coded.scale, sz(m)));
    hash.add(y.download());
  };
  run(linear::Input::plain, 100, 1000, 5376, std::nullopt);
  run(linear::Input::swiglu, 70, 512, 14336, 12345);
  return hash.value;
}

void test_fast_shapes(Rng& rng) {
  const Shape fast_shapes[] = {
      {"fast_plain", 256, 512, false},
      {"fast_swiglu", 256, 512, true},
      {"fast_m1_plain", 384, 768, false},
      {"fast_m1_swiglu", 384, 768, true},
  };
  for (const Shape& shape : fast_shapes) {
    const Weights weights(rng, shape.n, shape.k);
    const int m = (shape.n == 256) ? 33 : 1;
    const auto bias = (shape.n == 256 && !shape.is_swiglu) ? test_gpu::rand_bf16_g4(rng, sz(shape.n), 5.0)
                                                           : std::vector<__nv_bfloat16>{};
    const Errors errors = score(weights, shape, m, rng, bias, shape.name);
    require(errors.ours <= k_floor_margin * errors.floor,
            std::string(shape.name) + ": fast error above the INT8 floor");
  }

  constexpr int rows = 32, cols = 512;
  const auto w = test_gpu::rand_f32_g4(rng, sz(rows, cols), 0.02);
  const DeviceBuf<float> device_w(w);
  DeviceBuf<std::int8_t> codes(w.size());
  DeviceBuf<float> scale(sz(rows)), back(w.size());
  const Round nearest = code_weights(device_w, std::nullopt, rows, cols, codes, scale);
  const Round seeded = code_weights(device_w, 77, rows, cols, codes, scale);
  require(nearest.codes != seeded.codes, "fast seeded codes must differ from nearest");
  codes.upload(nearest.codes);
  scale.upload(nearest.scale);
  linear::dequantize_weight(linear::Format::int8, {.codes = codes.ptr, .scale = scale.ptr, .rows = rows, .cols = cols},
                            back.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = back.download();
  const auto p = test_gpu::compare_parity(got.data(), w.data(), w.size(), true);
  require(p.rel_l2 < 5e-2 && p.rms_ratio >= 0.95 && p.rms_ratio <= 1.05,
          "fast int8 weight round-trip drifted vs input");
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_linear_int8", [fast] {
    Rng rng(20261127);
    if (fast) {
      test_fast_shapes(rng);
      return;
    }
    test_weight_round_trip(rng);
    test_bias(rng);
    const std::uint64_t hash = lock_case();
    std::printf("  bit-lock %016llx\n", static_cast<unsigned long long>(hash));
    require(hash == k_locked_hash, "bit-lock: this build's outputs differ from the locked ones");
    test_linear(rng);
  });
}
