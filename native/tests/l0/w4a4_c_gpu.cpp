#include "tela/w4a4_c.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

void cuda_ok(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

struct StreamGuard {
  cudaStream_t s = nullptr;
  StreamGuard() { cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
  ~StreamGuard() noexcept {
    if (s) (void)cudaStreamDestroy(s);
  }
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;
};

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit DevBuf(std::size_t n) : count(n) {
    if (n > 0) cuda_ok(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
  }
  explicit DevBuf(const std::vector<T>& host, cudaStream_t s) : DevBuf(host.size()) {
    if (!host.empty()) cuda_ok(cudaMemcpyAsync(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, s), "H2D");
  }
  ~DevBuf() noexcept {
    if (ptr) (void)cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  std::vector<T> download(cudaStream_t s) const {
    std::vector<T> out(count);
    if (count > 0) {
      cuda_ok(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s), "D2H");
      cuda_ok(cudaStreamSynchronize(s), "cudaStreamSynchronize");
    }
    return out;
  }
  std::size_t bytes() const noexcept { return count * sizeof(T); }
};

struct Rng {
  std::uint64_t state;
  std::uint32_t next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(state >> 32);
  }
  double uniform() { return double(next()) / double(0x100000000ULL); }
};

void hadamard_host(std::vector<double>& v, int offset, int g) {
  for (int step = 1; step < g; step <<= 1) {
    for (int i = 0; i < g; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const double a = v[std::size_t(offset + i + j)];
        const double b = v[std::size_t(offset + i + j + step)];
        v[std::size_t(offset + i + j)] = a + b;
        v[std::size_t(offset + i + j + step)] = a - b;
      }
    }
  }
  const double norm = 1.0 / std::sqrt(double(g));
  for (int i = 0; i < g; ++i) v[std::size_t(offset + i)] *= norm;
}

std::vector<double> reference_w4(const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& smooth,
                                 const std::vector<__nv_bfloat16>& lora_down_eff, const std::vector<std::uint8_t>& w_u8,
                                 const std::vector<__half>& w_scale_gn, const std::vector<__nv_bfloat16>& lora_up,
                                 const std::vector<__nv_bfloat16>& bias, int m, int n, int k, int rank, int grp,
                                 bool is_w4a8) {
  const int groups = k / grp;
  std::vector<double> out(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi) {
    std::vector<double> x_rot(static_cast<std::size_t>(k), 0.0);
    for (int c = 0; c < k; ++c) {
      const double xv = double(__bfloat162float(x[std::size_t(mi) * k + c]));
      const double sv = smooth.empty() ? 1.0 : double(__bfloat162float(smooth[std::size_t(c)]));
      x_rot[std::size_t(c)] = xv / sv;
    }
    for (int g = 0; g < groups; ++g) hadamard_host(x_rot, g * grp, grp);

    std::vector<double> x_deq(static_cast<std::size_t>(k), 0.0);
    const double q_lo = is_w4a8 ? -127.0 : -8.0;
    const double q_hi = is_w4a8 ? 127.0 : 7.0;
    for (int g = 0; g < groups; ++g) {
      double pmax = 0.0, nmax = 0.0;
      for (int j = 0; j < grp; ++j) {
        const double v = x_rot[std::size_t(g * grp + j)];
        pmax = std::max(pmax, v);
        nmax = std::max(nmax, -v);
      }
      const double s_f = std::clamp(is_w4a8 ? (std::max(pmax, nmax) / 127.0) : std::max(pmax / 7.0, nmax / 8.0), 1e-7, 65504.0);
      const double s = double(__half2float(__float2half_rn(float(s_f))));
      for (int j = 0; j < grp; ++j) {
        const double q = std::clamp(std::rint(x_rot[std::size_t(g * grp + j)] / s), q_lo, q_hi);
        x_deq[std::size_t(g * grp + j)] = q * s;
      }
    }

    std::vector<double> t(std::size_t(rank), 0.0);
    for (int r = 0; r < rank; ++r) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c)
        acc += double(__bfloat162float(x[std::size_t(mi) * k + c])) *
               double(__bfloat162float(lora_down_eff[std::size_t(r) * k + c]));
      t[std::size_t(r)] = double(__bfloat162float(__float2bfloat16_rn(float(acc))));
    }

    for (int ni = 0; ni < n; ++ni) {
      double acc = bias.empty() ? 0.0 : double(__bfloat162float(bias[std::size_t(ni)]));
      for (int g = 0; g < groups; ++g) {
        const double ws = double(__half2float(w_scale_gn[std::size_t(g) * n + ni]));
        for (int j = 0; j < grp; ++j) {
          const int c = g * grp + j;
          const std::uint8_t byte = w_u8[std::size_t(ni) * (k / 2) + (c >> 1)];
          const int nib = (c & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
          const int signed_q = (nib >= 8) ? (nib - 16) : nib;
          acc += x_deq[std::size_t(c)] * (double(signed_q) * ws);
        }
      }
      for (int r = 0; r < rank; ++r) acc += t[std::size_t(r)] * double(__bfloat162float(lora_up[std::size_t(ni) * rank + r]));
      out[std::size_t(mi) * n + ni] = acc;
    }
  }
  return out;
}

void check_close(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, const std::string& tag) {
  require(got.size() == ref.size(), tag + ": size mismatch");
  double num = 0.0, den = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = double(__bfloat162float(got[i]));
    require(std::isfinite(g), tag + ": non-finite output");
    const double d = g - ref[i];
    worst = std::max(worst, std::abs(d));
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double rl2 = den > 0.0 ? std::sqrt(num / den) : worst;
  require(rl2 <= 0.025 || worst <= 0.025,
          tag + ": rel_l2=" + std::to_string(rl2) + " max_abs=" + std::to_string(worst));
}

}  // namespace

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
      std::printf("SKIP w4a4_c_gpu: no CUDA device\n");
      std::exit(77);
    }
    int major = 0, minor = 0;
    cuda_ok(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "cc_major");
    cuda_ok(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), "cc_minor");
    const int cc = major * 10 + minor;

    StreamGuard stream;
    struct Case { int m, n, k, rank, grp; bool bias; };
    const Case cases[] = {
        {1, 16, 256, 32, 256, true},
        {7, 48, 256, 0, 256, false},
        {17, 64, 256, 32, 128, true},
        {33, 64, 256, 32, 64, false},
    };

    auto run_cases = [&](bool verify) {
      Rng rng{0x5734413443415049ULL};
      for (const Case& c : cases) {
        const int groups = c.k / c.grp;
        std::vector<__nv_bfloat16> x_h(std::size_t(c.m) * c.k);
        std::vector<__nv_bfloat16> smooth_h(std::size_t(c.k));
        std::vector<__nv_bfloat16> ldn_h(std::size_t(c.rank) * c.k);
        std::vector<__nv_bfloat16> lup_h(std::size_t(c.n) * c.rank);
        std::vector<__nv_bfloat16> bias_h(c.bias ? std::size_t(c.n) : std::size_t(0));
        std::vector<std::uint8_t> w_u8_h(std::size_t(c.n) * (c.k / 2));
        std::vector<__half> w_sc_h(std::size_t(groups) * c.n);

        for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(float(int(rng.next() % 9u) - 4) * 0.25f);
        for (__nv_bfloat16& v : smooth_h) v = __float2bfloat16_rn(float(0.75 + 0.5 * rng.uniform()));
        for (__nv_bfloat16& v : ldn_h) v = __float2bfloat16_rn(float(rng.uniform() * 0.08 - 0.04));
        for (__nv_bfloat16& v : lup_h) v = __float2bfloat16_rn(float(rng.uniform() * 0.08 - 0.04));
        for (__nv_bfloat16& v : bias_h) v = __float2bfloat16_rn(float(rng.uniform() * 0.4 - 0.2));
        for (std::uint8_t& b : w_u8_h) {
          const int lo = int(rng.next() % 15u) - 7;
          const int hi = int(rng.next() % 15u) - 7;
          b = static_cast<std::uint8_t>(((hi & 0xF) << 4) | (lo & 0xF));
        }
        for (__half& s : w_sc_h) s = __float2half_rn(float(0.01 + 0.03 * rng.uniform()));

        const DevBuf<__nv_bfloat16> x_d(x_h, stream.s), sm_d(smooth_h, stream.s), ldn_d(ldn_h, stream.s),
            lup_d(lup_h, stream.s), b_d(bias_h, stream.s);
        const DevBuf<std::uint8_t> wu_d(w_u8_h, stream.s);
        const DevBuf<__half> ws_d(w_sc_h, stream.s);
        DevBuf<__nv_bfloat16> out_d(std::size_t(c.m) * c.n);

        {
          const std::size_t sb = tela_w4a8_scratch_bytes(c.m, c.k, c.rank, c.grp);
          require(sb > 0 && std::strlen(tela_w4a4_last_error()) == 0, "tela_w4a8_scratch_bytes failed");
          DevBuf<std::uint8_t> scratch(sb);
          const int rc = tela_w4a8_linear(x_d.ptr, sm_d.ptr, ldn_d.ptr, wu_d.ptr, ws_d.ptr, lup_d.ptr,
                                          c.bias ? b_d.ptr : nullptr, out_d.ptr, scratch.ptr, sb, c.m, c.n, c.k, c.rank,
                                          c.grp, stream.s);
          require(rc == 0 && std::strlen(tela_w4a4_last_error()) == 0,
                  std::string("tela_w4a8_linear failed: ") + tela_w4a4_last_error());
          if (verify) {
            const auto ref =
                reference_w4(x_h, smooth_h, ldn_h, w_u8_h, w_sc_h, lup_h, bias_h, c.m, c.n, c.k, c.rank, c.grp, true);
            check_close(out_d.download(stream.s), ref, "w4a8_c_linear g=" + std::to_string(c.grp));
          }
        }

        if (cc < 90) {
          const std::size_t sb = tela_w4a4_scratch_bytes(c.m, c.k, c.rank, c.grp);
          require(sb > 0, "tela_w4a4_scratch_bytes failed");
          DevBuf<std::uint8_t> scratch(sb);
          int rc = tela_w4a4_linear(x_d.ptr, sm_d.ptr, ldn_d.ptr, wu_d.ptr, ws_d.ptr, lup_d.ptr,
                                    c.bias ? b_d.ptr : nullptr, out_d.ptr, scratch.ptr, sb, c.m, c.n, c.k, c.rank,
                                    c.grp, stream.s);
          require(rc == 0 && std::strlen(tela_w4a4_last_error()) == 0,
                  std::string("tela_w4a4_linear failed: ") + tela_w4a4_last_error());
          std::vector<double> ref;
          if (verify) {
            ref = reference_w4(x_h, smooth_h, ldn_h, w_u8_h, w_sc_h, lup_h, bias_h, c.m, c.n, c.k, c.rank, c.grp, false);
            check_close(out_d.download(stream.s), ref, "w4a4_c_linear g=" + std::to_string(c.grp));
          }

          const int stride = ((c.m + 31) / 32) * 32;
          DevBuf<std::uint8_t> q_sep(std::size_t(c.m) * (c.k / 2));
          DevBuf<__half> xs_sep(std::size_t(groups) * stride);
          DevBuf<__nv_bfloat16> lt_sep(std::size_t(c.m) * c.rank);
          rc = tela_w4a4_quantize_down(x_d.ptr, sm_d.ptr, ldn_d.ptr, q_sep.ptr, xs_sep.ptr, lt_sep.ptr, c.m, c.k, c.rank,
                                       c.grp, stream.s);
          require(rc == 0, std::string("tela_w4a4_quantize_down failed: ") + tela_w4a4_last_error());
          rc = tela_w4a4_gemm(q_sep.ptr, xs_sep.ptr, lt_sep.ptr, wu_d.ptr, ws_d.ptr, lup_d.ptr,
                              c.bias ? b_d.ptr : nullptr, out_d.ptr, c.m, c.n, c.k, c.rank, c.grp, stream.s);
          require(rc == 0, std::string("tela_w4a4_gemm failed: ") + tela_w4a4_last_error());
          if (verify) check_close(out_d.download(stream.s), ref, "w4a4_c_split g=" + std::to_string(c.grp));
        }
      }
      cuda_ok(cudaStreamSynchronize(stream.s), "stream sync");
    };

    // Warm up CUDA context and cuBLASLt handle/workspace before measuring steady-state VRAM delta.
    run_cases(true);
    std::size_t free_before = 0, total = 0;
    cuda_ok(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo before");
    run_cases(false);
    std::size_t free_after = 0;
    cuda_ok(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo after");
    require(free_after + (std::size_t(1) << 20) >= free_before,
            "w4a4_c_gpu leaked VRAM: before=" + std::to_string(free_before) + " after=" + std::to_string(free_after));
    std::printf("PASS w4a4_c_gpu: libtela_w4a4.so GPU C ABI verified (sm_%d)\n", cc);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL w4a4_c_gpu: %s\n", e.what());
    return 1;
  }
}
