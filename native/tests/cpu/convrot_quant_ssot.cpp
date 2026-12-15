#include "check.h"

#include "core/safetensors.h"
#include "models/common/quantize.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_test_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_pack(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  for (const TensorBuf& b : bufs)
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  write_safetensors(path, views);
}

TensorBuf u8_buf(std::string name, std::string_view s) {
  std::vector<std::byte> b(s.size());
  std::memcpy(b.data(), s.data(), s.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(b)};
}

TensorBuf f32_buf(std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
  std::vector<std::byte> b(vals.size() * sizeof(float));
  std::memcpy(b.data(), vals.data(), b.size());
  return {std::move(name), Dtype::f32, std::move(shape), std::move(b)};
}

void test_convrot_ssot() {
  TempDir td("convrot_ssot");

  {
    const fs::path p = td.dir / "valid_reordered.safetensors";
    write_pack(p, {
                      u8_buf("layer.comfy_quant",
                             R"({"convrot_groupsize": 256, "convrot": true, "format": "int8_tensorwise"})"),
                  });
    const Safetensors st(p);
    quant::verify_convrot_256(st, "layer", 2560);
    require(quant::read_int8_convrot_groupsize(st, "layer", 2560) == 256, "groupsize=256 must return 256");
    require(!error_of([&] { quant::verify_convrot_256(st, "layer", 300); }).empty(), "cols % 256 != 0 must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "layer", 2688); }).empty(),
            "groupsize=256 on cols=2688 must fail");
  }

  {
    const fs::path p = td.dir / "groupsize_variants.safetensors";
    write_pack(
        p,
        {
            u8_buf("gs64.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})"),
            u8_buf("gs16.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":16})"),
            u8_buf("no_rot.comfy_quant", R"({"format":"int8_tensorwise","convrot":false})"),
            u8_buf("omit_rot.comfy_quant", R"({"format":"int8_tensorwise"})"),
            u8_buf("bad_gs128.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"),
            u8_buf("neg_gs.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":-64})"),
            u8_buf("u64max_gs.comfy_quant",
                   R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":18446744073709551615})"),
            u8_buf("u64hi_gs.comfy_quant",
                   R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":9223372036854775872})"),
        });
    const Safetensors st(p);
    require(quant::read_int8_convrot_groupsize(st, "gs64", 2688) == 64, "groupsize=64 on 2688");
    require(quant::read_int8_convrot_groupsize(st, "gs16", 2688) == 16, "groupsize=16 on 2688");
    require(quant::read_int8_convrot_groupsize(st, "no_rot", 2688) == 0, "convrot=false returns 0");
    require(quant::read_int8_convrot_groupsize(st, "omit_rot", 2688) == 0, "omitted convrot returns 0");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "bad_gs128", 256); }).empty(),
            "non-power-of-4 groupsize=128 must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "neg_gs", 2688); }).empty(),
            "negative groupsize must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "u64max_gs", 2688); }).empty(),
            "UINT64_MAX groupsize must fail");
    require(!error_of([&] { (void)quant::read_int8_convrot_groupsize(st, "u64hi_gs", 2688); }).empty(),
            "2^63+64 groupsize must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "gs64", 256); }).empty(),
            "verify_convrot_256 must reject groupsize=64");
  }

  {
    constexpr int k_cols = 2688;
    std::vector<float> x(k_cols), y(k_cols);
    for (int i = 0; i < k_cols; ++i) {
      x[static_cast<std::size_t>(i)] = std::sin(0.13f * float(i) + 0.2f);
      y[static_cast<std::size_t>(i)] = std::cos(0.07f * float(i) - 0.5f);
    }
    double dot_orig = 0.0;
    for (int i = 0; i < k_cols; ++i) dot_orig += double(x[static_cast<std::size_t>(i)]) * double(y[static_cast<std::size_t>(i)]);

    std::vector<float> rx = x, ry = y;
    quant::convrot_inplace(rx.data(), k_cols, 64);
    quant::convrot_inplace(ry.data(), k_cols, 64);
    double dot_rot = 0.0;
    for (int i = 0; i < k_cols; ++i) dot_rot += double(rx[static_cast<std::size_t>(i)]) * double(ry[static_cast<std::size_t>(i)]);
    require(std::fabs(dot_rot - dot_orig) < 1e-3, "H64 must preserve inner product");

    quant::convrot_inplace(rx.data(), k_cols, 64);
    float max_inv_err = 0.0f;
    for (int i = 0; i < k_cols; ++i) max_inv_err = std::max(max_inv_err, std::fabs(rx[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i)]));
    require(max_inv_err < 1e-5f, "H64 must be an involution");

    require(!error_of([&] { quant::convrot_inplace(nullptr, 64, 64); }).empty(), "null x must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 64, 8); }).empty(), "group_size=8 must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 256, 128); }).empty(), "group_size=128 must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 100, 64); }).empty(), "indivisible cols must throw");
    require(!error_of([&] { quant::convrot_inplace(rx.data(), 0, 64); }).empty(), "zero cols must throw");
  }

  {
    const fs::path p = td.dir / "bad_variants.safetensors";
    write_pack(
        p,
        {
            u8_buf("w4a8.comfy_quant", R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256})"),
            u8_buf("no_rot.comfy_quant", R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})"),
            u8_buf("bad_gs.comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"),
            u8_buf("bad_json.comfy_quant", "{not json"),
            u8_buf("huge.comfy_quant", std::string(5000, ' ')),
        });
    const Safetensors st(p);
    const std::string w4a8_err = error_of([&] { quant::verify_convrot_256(st, "w4a8", 256); });
    require(w4a8_err.find("asym_w4a8_int8") != std::string::npos, "asym_w4a8_int8 must produce explicit error");
    require(!error_of([&] { quant::verify_convrot_256(st, "no_rot", 256); }).empty(), "convrot=false must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_gs", 256); }).empty(), "groupsize=128 must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "bad_json", 256); }).empty(), "invalid JSON must fail");
    require(!error_of([&] { quant::verify_convrot_256(st, "huge", 256); }).empty(), ">4096 bytes must fail");
  }

  {
    const fs::path p = td.dir / "scales.safetensors";
    constexpr int k_d = 4;
    write_pack(
        p, {
               f32_buf("s0.weight_scale", {}, {0.25f}),
               f32_buf("s1.weight_scale", {1}, {0.5f}),
               f32_buf("s11.weight_scale", {1, 1}, {0.75f}),
               f32_buf("r1d.weight_scale", {k_d}, {0.1f, 0.2f, 0.3f, 0.4f}),
               f32_buf("r2d.weight_scale", {k_d, 1}, {1.1f, 1.2f, 1.3f, 1.4f}),
               f32_buf("bad_zero.weight_scale", {1}, {0.0f}),
               f32_buf("bad_neg.weight_scale", {k_d, 1}, {1.0f, -0.5f, 1.0f, 1.0f}),
               f32_buf("bad_nan.weight_scale", {1}, {std::numeric_limits<float>::quiet_NaN()}),
               f32_buf("bad_inf.weight_scale", {1}, {std::numeric_limits<float>::infinity()}),
           });
    const Safetensors st(p);

    std::vector<float> fused(3 * k_d, 0.0f);
    quant::read_int8_row_scales(st, "s0", k_d, fused.data());
    quant::read_int8_row_scales(st, "s1", k_d, fused.data() + k_d);
    quant::read_int8_row_scales(st, "r2d", k_d, fused.data() + 2 * k_d);
    for (int i = 0; i < k_d; ++i) {
      require(std::abs(fused[static_cast<std::size_t>(i)] - 0.25f) < 1e-7f, "scalar 0D expansion");
      require(std::abs(fused[static_cast<std::size_t>(k_d + i)] - 0.5f) < 1e-7f, "scalar {1} expansion");
      require(std::abs(fused[static_cast<std::size_t>(2 * k_d + i)] - (1.1f + 0.1f * float(i))) < 1e-6f,
              "rowwise {D,1} read");
    }

    std::vector<float> tmp(k_d, 0.0f);
    quant::read_int8_row_scales(st, "s11", k_d, tmp.data());
    for (float v : tmp) require(std::abs(v - 0.75f) < 1e-7f, "scalar {1,1} expansion");
    quant::read_int8_row_scales(st, "r1d", k_d, tmp.data());
    for (int i = 0; i < k_d; ++i) require(std::abs(tmp[static_cast<std::size_t>(i)] - 0.1f * float(i + 1)) < 1e-6f,
                                          "rowwise {D} read");

    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_zero", k_d, tmp.data()); }).empty(), "0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_neg", k_d, tmp.data()); }).empty(), "<0 scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_nan", k_d, tmp.data()); }).empty(), "NaN scale fails");
    require(!error_of([&] { quant::read_int8_row_scales(st, "bad_inf", k_d, tmp.data()); }).empty(), "Inf scale fails");
  }
}

}

int main() {
  return check::run("convrot_quant_ssot", [] { test_convrot_ssot(); });
}
