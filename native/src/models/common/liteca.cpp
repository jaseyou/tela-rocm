#include "models/common/liteca.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

namespace tela::liteca {
namespace {

constexpr int k_jacobi_max_sweeps = 100;
constexpr int k_pdas_max_iter = 32;

bool cholesky_solve_small(const double* a, const double* b, double* x, int n) noexcept {
  double l[k_max_rank * k_max_rank]{};
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = a[i * n + j];
      for (int k = 0; k < j; ++k) sum -= l[i * n + k] * l[j * n + k];
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) return false;
        l[i * n + j] = std::sqrt(sum);
      } else {
        l[i * n + j] = sum / l[j * n + j];
      }
    }
  }
  double y[k_max_rank]{};
  for (int i = 0; i < n; ++i) {
    double sum = b[i];
    for (int k = 0; k < i; ++k) sum -= l[i * n + k] * y[k];
    y[i] = sum / l[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < n; ++k) sum -= l[k * n + i] * x[k];
    x[i] = sum / l[i * n + i];
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

double box_kkt_residual(const double* h, const double* rhs, const double* c, int k_rank, double lo,
                        double hi) noexcept {
  double max_res = 0.0;
  for (int i = 0; i < k_rank; ++i) {
    double g = -rhs[i];
    for (int j = 0; j < k_rank; ++j) g += h[i * k_rank + j] * c[j];
    double r = g;
    if (c[i] <= lo + 1e-15) r = std::min(0.0, g);
    else if (c[i] >= hi - 1e-15) r = std::max(0.0, g);
    max_res = std::max(max_res, std::fabs(r));
  }
  return max_res;
}

bool solve_pdas(const double* h, const double* rhs, int k_rank, const BoxRidgeOptions& opts,
                std::array<double, k_max_rank>& c, double& kkt_out, int& iters_out) noexcept {
  int active[k_max_rank]{};
  for (int iter = 0; iter < k_pdas_max_iter; ++iter) {
    int free_idx[k_max_rank]{};
    int n_free = 0;
    for (int i = 0; i < k_rank; ++i) {
      if (active[i] == -1) c[std::size_t(i)] = opts.lo;
      else if (active[i] == 1) c[std::size_t(i)] = opts.hi;
      else free_idx[n_free++] = i;
    }
    if (n_free > 0) {
      double sub_a[k_max_rank * k_max_rank]{};
      double sub_b[k_max_rank]{};
      double sub_x[k_max_rank]{};
      for (int r = 0; r < n_free; ++r) {
        const int ri = free_idx[r];
        double bi = rhs[ri];
        for (int j = 0; j < k_rank; ++j) {
          if (active[j] != 0) bi -= h[ri * k_rank + j] * c[std::size_t(j)];
        }
        sub_b[r] = bi;
        for (int col = 0; col < n_free; ++col) sub_a[r * n_free + col] = h[ri * k_rank + free_idx[col]];
      }
      if (!cholesky_solve_small(sub_a, sub_b, sub_x, n_free)) return false;
      for (int r = 0; r < n_free; ++r) c[std::size_t(free_idx[r])] = sub_x[r];
    }
    int next_active[k_max_rank]{};
    bool changed = false;
    for (int i = 0; i < k_rank; ++i) {
      double g = -rhs[i];
      for (int j = 0; j < k_rank; ++j) g += h[i * k_rank + j] * c[std::size_t(j)];
      if (c[std::size_t(i)] < opts.lo || (active[i] == -1 && g > 0.0)) next_active[i] = -1;
      else if (c[std::size_t(i)] > opts.hi || (active[i] == 1 && g < 0.0)) next_active[i] = 1;
      else next_active[i] = 0;
      if (next_active[i] != active[i]) changed = true;
    }
    for (int i = 0; i < k_rank; ++i) c[std::size_t(i)] = std::clamp(c[std::size_t(i)], opts.lo, opts.hi);
    kkt_out = box_kkt_residual(h, rhs, c.data(), k_rank, opts.lo, opts.hi);
    iters_out = iter + 1;
    if (!changed && kkt_out <= opts.tol) return true;
    std::memcpy(active, next_active, sizeof(active));
  }
  return kkt_out <= opts.tol;
}

struct ArenaViews {
  __nv_bfloat16* w_dev = nullptr;
  float* accum_f32 = nullptr;
  __nv_bfloat16* h_in = nullptr;
  float* ttc_h_s = nullptr;
  float* ttc_v_s = nullptr;
  float* ttc_jvp = nullptr;
  std::int32_t* ttc_idx = nullptr;
  double* ttc_gram = nullptr;
  double* ttc_rhs = nullptr;
  std::array<std::array<__nv_bfloat16*, k_max_history>, 2> hist_res{};
  std::array<std::array<__nv_bfloat16*, k_max_history>, 2> hist_banks{};
};

ArenaViews carve_cache_arena(Bump& b, const Config& cfg, int m_tokens, bool include_history,
                             Footprint* fp_out = nullptr) noexcept {
  ArenaViews v{};
  const int k_rank = cfg.schedule.k_rank;
  const int branches = std::clamp(cfg.branches, 1, 2);
  const std::size_t elems = std::size_t(m_tokens) * std::size_t(cfg.hidden);
  const std::size_t w_elems =
      std::size_t(cfg.num_modules) * std::size_t(k_rank) * std::size_t(cfg.num_modalities) * std::size_t(cfg.hidden);

  v.w_dev = b.alloc<__nv_bfloat16>(w_elems, 256);
  const std::size_t after_basis = b.bytes();

  v.accum_f32 = b.alloc<float>(std::size_t(k_rank) * elems, 256);
  v.h_in = b.alloc<__nv_bfloat16>(elems, 256);
  const std::size_t after_active = b.bytes();

  if (cfg.max_out_dim > 0) {
    const int max_s = k_max_ttc_rows_per_mod;
    v.ttc_h_s = b.alloc<float>(std::size_t(max_s) * std::size_t(cfg.hidden), 256);
    v.ttc_v_s = b.alloc<float>(std::size_t(max_s) * std::size_t(cfg.hidden), 256);
    v.ttc_jvp = b.alloc<float>(std::size_t(k_rank + 1) * std::size_t(max_s) * std::size_t(cfg.max_out_dim), 256);
    v.ttc_idx = b.alloc<std::int32_t>(std::size_t(max_s), 256);
    v.ttc_gram = b.alloc<double>(std::size_t(k_rank * (k_rank + 1) / 2), 256);
    v.ttc_rhs = b.alloc<double>(std::size_t(k_rank), 256);
  }
  const std::size_t after_ttc = b.bytes();

  if (include_history) {
    for (int br = 0; br < branches; ++br) {
      for (int s = 0; s < k_max_history; ++s) {
        v.hist_res[std::size_t(br)][std::size_t(s)] = b.alloc<__nv_bfloat16>(elems, 256);
        v.hist_banks[std::size_t(br)][std::size_t(s)] = b.alloc<__nv_bfloat16>(std::size_t(k_rank) * elems, 256);
      }
    }
  }
  if (fp_out) {
    fp_out->basis_bytes = after_basis;
    fp_out->active_bytes = after_active - after_basis;
    fp_out->ttc_bytes = after_ttc - after_active;
    fp_out->history_bytes = b.bytes() - after_ttc;
    fp_out->host_history = cfg.host_history;
  }
  return v;
}

std::uint64_t hash_cache_graph(const Config& cfg, int m_tokens, const ModalityLayout& ml,
                               std::span<const std::uint8_t> active_modules) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  mix(std::uint64_t(cfg.num_modules));
  mix(std::uint64_t(cfg.num_modalities));
  mix(std::uint64_t(cfg.hidden));
  mix(std::uint64_t(cfg.schedule.k_rank));
  mix(std::uint64_t(m_tokens));
  mix(std::uint64_t(ml.count));
  for (int i = 0; i < ml.count; ++i) {
    mix(std::uint64_t(ml.slices[std::size_t(i)].begin));
    mix(std::uint64_t(ml.slices[std::size_t(i)].end));
    mix(std::uint64_t(ml.slices[std::size_t(i)].mod));
  }
  for (std::uint8_t a : active_modules) mix(std::uint64_t(a));
  return h;
}

double canonical_sign(std::span<const double> vec, int stride, int col, int steps) noexcept {
  int pivot = 0;
  double best = std::fabs(vec[std::size_t(col)]);
  for (int t = 1; t < steps; ++t) {
    const double mag = std::fabs(vec[std::size_t(t) * stride + col]);
    if (mag > best) {
      best = mag;
      pivot = t;
    }
  }
  return vec[std::size_t(pivot) * stride + col] < 0.0 ? -1.0 : 1.0;
}

}

Schedule default_schedule(int steps) noexcept {
  if (steps >= 20) return {.warmup = 8, .refresh = 5, .k_rank = k_default_rank};
  return {.warmup = 4, .refresh = 3, .k_rank = k_default_rank};
}

bool is_anchor_step(int step, int steps, const Schedule& sched) noexcept {
  if (step < 0 || steps <= 0 || step >= steps) return true;
  if (step < sched.warmup || step == steps - 1) return true;
  return ((step - sched.warmup) % std::max(1, sched.refresh)) == 0;
}

SymmetricEigen jacobi_eigen_symmetric(std::vector<double> a, int n) {
  TELA_CHECK(n >= 1 && a.size() == std::size_t(n) * std::size_t(n), "liteca::jacobi_eigen_symmetric: invalid matrix");
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double sym = 0.5 * (a[std::size_t(i) * n + j] + a[std::size_t(j) * n + i]);
      a[std::size_t(i) * n + j] = sym;
      a[std::size_t(j) * n + i] = sym;
    }
  }
  std::vector<double> v(std::size_t(n) * std::size_t(n), 0.0);
  for (int i = 0; i < n; ++i) v[std::size_t(i) * n + i] = 1.0;

  for (int sweep = 0; sweep < k_jacobi_max_sweeps; ++sweep) {
    double diag_max = 0.0;
    double off_max = 0.0;
    for (int i = 0; i < n; ++i) {
      diag_max = std::max(diag_max, std::fabs(a[std::size_t(i) * n + i]));
      for (int j = i + 1; j < n; ++j) off_max = std::max(off_max, std::fabs(a[std::size_t(i) * n + j]));
    }
    const double tol = 1e-15 * std::max(1.0, diag_max);
    if (off_max <= tol) break;

    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[std::size_t(p) * n + q];
        if (std::fabs(apq) <= tol) continue;
        const double app = a[std::size_t(p) * n + p];
        const double aqq = a[std::size_t(q) * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = tau >= 0.0 ? 1.0 / (tau + std::hypot(1.0, tau)) : -1.0 / (-tau + std::hypot(1.0, tau));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;

        a[std::size_t(p) * n + p] = app - t * apq;
        a[std::size_t(q) * n + q] = aqq + t * apq;
        a[std::size_t(p) * n + q] = 0.0;
        a[std::size_t(q) * n + p] = 0.0;

        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = a[std::size_t(r) * n + p];
          const double arq = a[std::size_t(r) * n + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          a[std::size_t(r) * n + p] = nrp;
          a[std::size_t(p) * n + r] = nrp;
          a[std::size_t(r) * n + q] = nrq;
          a[std::size_t(q) * n + r] = nrq;
        }
        for (int r = 0; r < n; ++r) {
          const double vrp = v[std::size_t(r) * n + p];
          const double vrq = v[std::size_t(r) * n + q];
          v[std::size_t(r) * n + p] = c * vrp - s * vrq;
          v[std::size_t(r) * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  std::vector<int> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int lhs, int rhs) {
    return a[std::size_t(lhs) * n + lhs] > a[std::size_t(rhs) * n + rhs];
  });

  SymmetricEigen out;
  out.values.resize(std::size_t(n));
  out.vectors.resize(std::size_t(n) * std::size_t(n));
  for (int col = 0; col < n; ++col) {
    const int src = order[std::size_t(col)];
    out.values[std::size_t(col)] = a[std::size_t(src) * n + src];
    for (int row = 0; row < n; ++row) out.vectors[std::size_t(row) * n + col] = v[std::size_t(row) * n + src];
  }
  return out;
}

GramFactor factor_gram_basis(std::vector<double> gram, int steps, int k_rank) {
  TELA_CHECK(steps >= 1 && k_rank >= 1 && k_rank <= k_max_rank, "liteca::factor_gram_basis: invalid dims");
  const SymmetricEigen eig = jacobi_eigen_symmetric(std::move(gram), steps);
  const double lambda_max = std::max(0.0, eig.values[0]);
  const double tol = std::numeric_limits<double>::epsilon() * double(steps) * lambda_max;

  GramFactor out;
  out.steps = steps;
  out.k_rank = k_rank;
  out.alpha.assign(std::size_t(steps) * std::size_t(k_rank), 0.0);
  out.proj.assign(std::size_t(k_rank) * std::size_t(steps), 0.0);

  const int max_k = std::min(k_rank, steps);
  for (int k = 0; k < max_k; ++k) {
    const double lam = eig.values[std::size_t(k)];
    if (!(lam > tol) || lambda_max <= 0.0) break;
    const double sign = canonical_sign(eig.vectors, steps, k, steps);
    const double s_k = std::sqrt(lam);
    const double inv_s = sign / s_k;
    for (int t = 0; t < steps; ++t) {
      const double vt = eig.vectors[std::size_t(t) * steps + k];
      out.alpha[std::size_t(t) * k_rank + k] = (sign * vt) * s_k;
      out.proj[std::size_t(k) * steps + t] = vt * inv_s;
    }
    ++out.live_rank;
  }
  return out;
}

Basis build_basis(std::span<const float> gates, int steps, int feature_dim, int k_rank, int num_modules,
                  float active_tol) {
  TELA_CHECK(steps >= 1 && feature_dim >= 1 && k_rank >= 1 && k_rank <= k_max_rank, "liteca::build_basis: invalid dims");
  TELA_CHECK(gates.size() == std::size_t(steps) * std::size_t(feature_dim), "liteca::build_basis: gates size mismatch");

  std::vector<double> mean(std::size_t(feature_dim), 0.0);
  for (int t = 0; t < steps; ++t) {
    const float* row = gates.data() + std::size_t(t) * std::size_t(feature_dim);
    for (int d = 0; d < feature_dim; ++d) mean[std::size_t(d)] += double(row[d]);
  }
  const double inv_t = 1.0 / double(steps);
  for (double& m : mean) m *= inv_t;

  std::vector<double> gram(std::size_t(steps) * std::size_t(steps), 0.0);
  std::vector<double> col_x(std::size_t(steps), 0.0);
  for (int d = 0; d < feature_dim; ++d) {
    const double md = mean[std::size_t(d)];
    for (int t = 0; t < steps; ++t) col_x[std::size_t(t)] = double(gates[std::size_t(t) * feature_dim + d]) - md;
    for (int t1 = 0; t1 < steps; ++t1) {
      const double x1 = col_x[std::size_t(t1)];
      for (int t2 = t1; t2 < steps; ++t2) gram[std::size_t(t1) * steps + t2] += x1 * col_x[std::size_t(t2)];
    }
  }
  for (int t1 = 0; t1 < steps; ++t1)
    for (int t2 = t1 + 1; t2 < steps; ++t2) gram[std::size_t(t2) * steps + t1] = gram[std::size_t(t1) * steps + t2];

  GramFactor gf = factor_gram_basis(std::move(gram), steps, k_rank);

  Basis out;
  out.steps = steps;
  out.feature_dim = feature_dim;
  out.k_rank = k_rank;
  out.live_rank = gf.live_rank;
  out.alpha = std::move(gf.alpha);
  out.weights.assign(std::size_t(k_rank) * std::size_t(feature_dim), 0.f);

  for (int k = 0; k < out.live_rank; ++k) {
    const double* pk = gf.proj.data() + std::size_t(k) * std::size_t(steps);
    float* wk = out.weights.data() + std::size_t(k) * std::size_t(feature_dim);
    for (int d = 0; d < feature_dim; ++d) {
      const double md = mean[std::size_t(d)];
      double acc = 0.0;
      for (int t = 0; t < steps; ++t) acc += pk[t] * (double(gates[std::size_t(t) * feature_dim + d]) - md);
      wk[d] = float(acc);
    }
  }

  if (num_modules > 0 && (feature_dim % num_modules) == 0) {
    const int mod_stride = feature_dim / num_modules;
    out.active_modules.assign(std::size_t(num_modules), 0);
    for (int m = 0; m < num_modules; ++m) {
      float max_abs = 0.f;
      for (int k = 0; k < out.live_rank; ++k) {
        const float* src = out.weights.data() + std::size_t(k) * feature_dim + std::size_t(m) * mod_stride;
        for (int d = 0; d < mod_stride; ++d) max_abs = std::max(max_abs, std::fabs(src[d]));
      }
      out.active_modules[std::size_t(m)] = max_abs >= active_tol ? 1 : 0;
    }
  }
  return out;
}

std::vector<std::uint8_t> compute_active_modules(std::span<const __nv_bfloat16> weights_bf16, int num_modules,
                                                 int k_rank, int num_modalities, int hidden, float active_tol) {
  TELA_CHECK(num_modules > 0 && k_rank > 0 && num_modalities > 0 && hidden > 0,
             "liteca::compute_active_modules: invalid dims");
  const std::size_t per_mod = std::size_t(k_rank) * std::size_t(num_modalities) * std::size_t(hidden);
  TELA_CHECK(weights_bf16.size() == std::size_t(num_modules) * per_mod,
             "liteca::compute_active_modules: weight size mismatch");
  std::vector<std::uint8_t> out(static_cast<std::size_t>(num_modules), 0);
  for (int m = 0; m < num_modules; ++m) {
    const __nv_bfloat16* p = weights_bf16.data() + std::size_t(m) * per_mod;
    float max_abs = 0.f;
    for (std::size_t i = 0; i < per_mod; ++i) {
      const float v = std::fabs(__bfloat162float(p[i]));
      if (v > max_abs) max_abs = v;
    }
    out[std::size_t(m)] = max_abs >= active_tol ? 1 : 0;
  }
  return out;
}

std::vector<double> unpack_upper_gram(std::span<const double> upper, int k_rank) {
  TELA_CHECK(k_rank >= 1 && k_rank <= k_max_rank, "liteca::unpack_upper_gram: invalid k_rank");
  const std::size_t expected = std::size_t(k_rank * (k_rank + 1) / 2);
  TELA_CHECK(upper.size() == expected, "liteca::unpack_upper_gram: size mismatch");
  std::vector<double> full(std::size_t(k_rank) * std::size_t(k_rank), 0.0);
  std::size_t idx = 0;
  for (int i = 0; i < k_rank; ++i) {
    for (int j = i; j < k_rank; ++j) {
      const double val = upper[idx++];
      full[std::size_t(i) * k_rank + j] = val;
      full[std::size_t(j) * k_rank + i] = val;
    }
  }
  return full;
}

BoxRidgeResult solve_box_ridge(std::span<const double> gram, std::span<const double> rhs, int k_rank,
                               const BoxRidgeOptions& opts) {
  TELA_CHECK(k_rank >= 1 && k_rank <= k_max_rank, "liteca::solve_box_ridge: invalid k_rank");
  TELA_CHECK(gram.size() == std::size_t(k_rank) * std::size_t(k_rank) && rhs.size() == std::size_t(k_rank),
             "liteca::solve_box_ridge: shape mismatch");
  TELA_CHECK(opts.lo <= opts.hi && opts.ridge >= 0.0 && opts.max_iter >= 1 && opts.tol > 0.0,
             "liteca::solve_box_ridge: invalid options");

  BoxRidgeResult res{};
  res.k_rank = k_rank;
  double h[k_max_rank * k_max_rank]{};
  double b[k_max_rank]{};
  for (int i = 0; i < k_rank; ++i) {
    if (!std::isfinite(rhs[std::size_t(i)])) return res;
    b[i] = rhs[std::size_t(i)];
    for (int j = 0; j < k_rank; ++j) {
      const double gij = 0.5 * (gram[std::size_t(i) * k_rank + j] + gram[std::size_t(j) * k_rank + i]);
      if (!std::isfinite(gij)) return res;
      h[i * k_rank + j] = gij + (i == j ? opts.ridge : 0.0);
    }
  }

  std::array<double, k_max_rank> c{};
  double kkt = std::numeric_limits<double>::infinity();
  int iters = 0;
  if (solve_pdas(h, b, k_rank, opts, c, kkt, iters)) {
    res.coeffs = c;
    res.kkt_residual = kkt;
    res.iterations = iters;
    res.converged = true;
    return res;
  }

  c.fill(std::clamp(0.0, opts.lo, opts.hi));
  for (int iter = 0; iter < opts.max_iter; ++iter) {
    for (int i = 0; i < k_rank; ++i) {
      const double diag = h[i * k_rank + i];
      if (!(diag > 0.0)) continue;
      double dot = 0.0;
      for (int j = 0; j < k_rank; ++j) {
        if (j != i) dot += h[i * k_rank + j] * c[std::size_t(j)];
      }
      c[std::size_t(i)] = std::clamp((b[i] - dot) / diag, opts.lo, opts.hi);
    }
    kkt = box_kkt_residual(h, b, c.data(), k_rank, opts.lo, opts.hi);
    iters = iter + 1;
    if (kkt <= opts.tol) {
      res.coeffs = c;
      res.kkt_residual = kkt;
      res.iterations = iters;
      res.converged = true;
      return res;
    }
  }
  res.coeffs = c;
  res.kkt_residual = kkt;
  res.iterations = iters;
  res.converged = false;
  return res;
}

std::array<double, k_max_history> forecast_weights(std::span<const int> anchor_steps, int query_step) {
  TELA_CHECK(!anchor_steps.empty() && anchor_steps.size() <= std::size_t(k_max_history),
             "liteca::forecast_weights: anchor count must be 1 or 2");
  if (anchor_steps.size() == 1) return {1.0, 0.0};
  const int s0 = anchor_steps[0];
  const int s1 = anchor_steps[1];
  TELA_CHECK(s1 > s0, "liteca::forecast_weights: anchor steps must be strictly increasing");
  const double r = double(query_step - s1) / double(s1 - s0);
  return {-r, 1.0 + r};
}

ForecastScalars forecast_scalars(std::span<const int> anchor_steps, int query_step, std::span<const double> alpha,
                                 int k_rank, std::span<const double> coeffs) {
  TELA_CHECK(k_rank >= 0 && k_rank <= k_max_rank, "liteca::forecast_scalars: invalid k_rank");
  TELA_CHECK(coeffs.size() >= std::size_t(k_rank), "liteca::forecast_scalars: coeffs too small");
  const int steps = k_rank > 0 ? int(alpha.size() / std::size_t(k_rank)) : 0;
  if (k_rank > 0) {
    TELA_CHECK(alpha.size() == std::size_t(steps) * std::size_t(k_rank), "liteca::forecast_scalars: alpha size mismatch");
    TELA_CHECK(query_step >= 0 && query_step < steps, "liteca::forecast_scalars: query_step out of range");
  }
  const auto w = forecast_weights(anchor_steps, query_step);
  ForecastScalars out{};
  out.history = int(anchor_steps.size());
  out.k_rank = k_rank;
  for (int i = 0; i < out.history; ++i) {
    const int si = anchor_steps[std::size_t(i)];
    out.a[std::size_t(i)] = float(w[std::size_t(i)]);
    if (k_rank > 0) {
      TELA_CHECK(si >= 0 && si < steps, "liteca::forecast_scalars: anchor step out of range");
      for (int k = 0; k < k_rank; ++k) {
        const double da = alpha[std::size_t(query_step) * k_rank + k] - alpha[std::size_t(si) * k_rank + k];
        out.b[std::size_t(i)][std::size_t(k)] = float(coeffs[std::size_t(k)] * w[std::size_t(i)] * da);
      }
    }
  }
  return out;
}

Footprint measure_footprint(const Config& cfg, int m_tokens) noexcept {
  Footprint fp{};
  fp.host_history = cfg.host_history;
  if (cfg.num_modules <= 0 || m_tokens <= 0 || cfg.hidden <= 0 || cfg.schedule.k_rank <= 0 || cfg.branches <= 0 ||
      cfg.num_modalities <= 0)
    return fp;
  Bump b = Bump::measure();
  (void)carve_cache_arena(b, cfg, m_tokens, true, &fp);
  return fp;
}

std::vector<std::int32_t> sample_even_rows(int begin, int count, int max_samples) {
  if (count <= 0 || max_samples <= 0) return {};
  const int n = std::min(count, max_samples);
  std::vector<std::int32_t> out(static_cast<std::size_t>(n));
  if (n == count) {
    for (int i = 0; i < n; ++i) out[std::size_t(i)] = std::int32_t(begin + i);
  } else if (n == 1) {
    out[0] = std::int32_t(begin + count / 2);
  } else {
    for (int i = 0; i < n; ++i) {
      const std::int64_t off = (std::int64_t(i) * std::int64_t(count - 1)) / std::int64_t(n - 1);
      out[std::size_t(i)] = std::int32_t(begin + int(off));
    }
  }
  return out;
}

void Cache::drain_host() noexcept {
  if (!host_history_pinned_) return;
  gpu::NothrowDeviceGuard dg(device_);
  if (host_read_busy_ && host_read_ev_) gpu::drain_teardown(host_read_ev_);
  host_read_busy_ = false;
  for (BranchState& br : branches_) {
    for (HistorySlot& slot : br.slots) {
      if (slot.copy_busy && slot.copy_done) gpu::drain_teardown(slot.copy_done);
      slot.copy_busy = false;
    }
  }
}

Cache::~Cache() noexcept { drain_host(); }

void Cache::init(const Config& cfg, int m_tokens, const ModalityLayout& mod_layout, int live_rank,
                 std::vector<double> alpha, std::span<const __nv_bfloat16> weights_bf16,
                 std::vector<std::uint8_t> active_modules, int device, cudaStream_t stream) {
  TELA_CHECK(cfg.num_modules > 0 && cfg.num_modalities >= 1 && cfg.hidden > 0 && cfg.steps >= k_min_steps && m_tokens > 0,
             "liteca::Cache::init: invalid config");
  TELA_CHECK(cfg.schedule.k_rank >= 1 && cfg.schedule.k_rank <= k_max_rank, "liteca::Cache::init: invalid k_rank");
  TELA_CHECK(cfg.branches >= 1 && cfg.branches <= 2, "liteca::Cache::init: branches must be 1 or 2");
  TELA_CHECK(mod_layout.count >= 1 && mod_layout.count <= k_max_modalities &&
                 mod_layout.num_modalities == cfg.num_modalities,
             "liteca::Cache::init: invalid modality layout");
  for (int i = 0; i < mod_layout.count; ++i) {
    const ModalitySlice& sl = mod_layout.slices[std::size_t(i)];
    TELA_CHECK(sl.mod >= 0 && sl.mod < cfg.num_modalities && sl.begin >= 0 && sl.begin <= sl.end && sl.end <= m_tokens,
               "liteca::Cache::init: invalid modality slice bounds");
  }
  const std::size_t expected_w = std::size_t(cfg.num_modules) * std::size_t(cfg.schedule.k_rank) *
                                 std::size_t(cfg.num_modalities) * std::size_t(cfg.hidden);
  TELA_CHECK(weights_bf16.size() == expected_w, "liteca::Cache::init: basis weight size mismatch");

  drain_host();
  active_ = false;

  device_ = device;
  if (device_ < 0) CUDA_CHECK(cudaGetDevice(&device_));
  gpu::DeviceGuard dg(device_);
  cfg_ = cfg;
  m_tokens_ = m_tokens;
  mod_layout_ = mod_layout;
  live_rank_ = live_rank;
  alpha_ = std::move(alpha);
  active_modules_ = active_modules.empty()
                        ? compute_active_modules(weights_bf16, cfg.num_modules, cfg.schedule.k_rank,
                                                 cfg.num_modalities, cfg.hidden)
                        : std::move(active_modules);
  TELA_CHECK(int(active_modules_.size()) == cfg.num_modules, "liteca::Cache::init: active_modules size mismatch");
  const int active_mods = int(std::count(active_modules_.begin(), active_modules_.end(), std::uint8_t(1)));
  graph_hash_ = hash_cache_graph(cfg_, m_tokens_, mod_layout_, active_modules_);

  const Footprint fp = measure_footprint(cfg_, m_tokens_);
  arena_.resize(fp.vram_bytes());
  Bump b = Bump::over(arena_.at(0), arena_.capacity());
  const ArenaViews av = carve_cache_arena(b, cfg_, m_tokens_, !cfg_.host_history);
  w_dev_ = av.w_dev;
  accum_f32_ = av.accum_f32;
  h_in_ = av.h_in;
  ttc_h_s_ = av.ttc_h_s;
  ttc_v_s_ = av.ttc_v_s;
  ttc_jvp_ = av.ttc_jvp;
  ttc_idx_dev_ = av.ttc_idx;
  ttc_gram_dev_ = av.ttc_gram;
  ttc_rhs_dev_ = av.ttc_rhs;

  const std::size_t elems = std::size_t(m_tokens_) * std::size_t(cfg_.hidden);
  if (cfg_.host_history) {
    if (!host_history_pinned_ || host_history_pinned_->size() != fp.host_bytes()) {
      host_history_pinned_.reset();
      host_history_pinned_ = try_pin(fp.host_bytes(), os::host_pin_headroom_bytes());
    }
    if (!host_history_pinned_ || !host_history_pinned_->data()) {
      arena_.release();
      TELA_CHECK(false, "liteca::Cache::init: failed to allocate host-tiered history buffer");
    }
    if (!host_read_ev_) host_read_ev_ = gpu::Event::create();
    Bump hb = Bump::over(host_history_pinned_->data(), host_history_pinned_->size());
    for (int br = 0; br < cfg_.branches; ++br) {
      for (int s = 0; s < k_max_history; ++s) {
        HistorySlot& slot = branches_[std::size_t(br)].slots[std::size_t(s)];
        slot.res = hb.alloc<__nv_bfloat16>(elems, 256);
        slot.banks = hb.alloc<__nv_bfloat16>(std::size_t(cfg_.schedule.k_rank) * elems, 256);
        if (!slot.copy_done) slot.copy_done = gpu::Event::create();
        slot.copy_busy = false;
        slot.step = -1;
      }
    }
    perf::state().note("liteca_history", host_history_pinned_->is_pinned() ? "host_pinned" : "host_pageable");
  } else {
    host_history_pinned_.reset();
    for (int br = 0; br < cfg_.branches; ++br) {
      for (int s = 0; s < k_max_history; ++s) {
        HistorySlot& slot = branches_[std::size_t(br)].slots[std::size_t(s)];
        slot.res = av.hist_res[std::size_t(br)][std::size_t(s)];
        slot.banks = av.hist_banks[std::size_t(br)][std::size_t(s)];
        slot.copy_busy = false;
        slot.step = -1;
      }
    }
  }

  for (int br = 0; br < cfg_.branches; ++br) {
    branches_[std::size_t(br)].count = 0;
    branches_[std::size_t(br)].next = 0;
    branches_[std::size_t(br)].coeffs.fill(0.0);
    for (int k = 0; k < live_rank_; ++k) branches_[std::size_t(br)].coeffs[std::size_t(k)] = 1.0;
  }

  CUDA_CHECK(cudaMemcpyAsync(w_dev_, weights_bf16.data(), weights_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  active_ = true;
  log("step_cache",
      std::format("mode=liteca init steps={} warmup={} refresh={} k={}/{} active_mods={}/{} m_tokens={} history={} vram_mib={:.1f}",
                  cfg_.steps, cfg_.schedule.warmup, cfg_.schedule.refresh, live_rank_, cfg_.schedule.k_rank,
                  active_mods, cfg_.num_modules, m_tokens_, cfg_.host_history ? "host" : "vram",
                  double(fp.vram_bytes()) / (1024.0 * 1024.0)));
}

bool Cache::is_module_active(int module_idx) const noexcept {
  return active_ && module_idx >= 0 && module_idx < cfg_.num_modules && active_modules_[std::size_t(module_idx)] != 0;
}

bool Cache::is_skip_step(int branch, int step) const noexcept {
  return active_ && branch >= 0 && branch < cfg_.branches &&
         !is_anchor_step(step, cfg_.steps, cfg_.schedule) && branches_[std::size_t(branch)].count > 0;
}

const __nv_bfloat16* Cache::module_weights_dev(int module_idx) const noexcept {
  const std::size_t w_stride =
      std::size_t(cfg_.schedule.k_rank) * std::size_t(cfg_.num_modalities) * std::size_t(cfg_.hidden);
  return w_dev_ + std::size_t(module_idx) * w_stride;
}

void Cache::begin_anchor(const __nv_bfloat16* h_tokens, cudaStream_t stream) {
  const std::size_t elems = std::size_t(m_tokens_) * std::size_t(cfg_.hidden);
  CUDA_CHECK(cudaMemcpyAsync(h_in_, h_tokens, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(accum_f32_, 0, std::size_t(cfg_.schedule.k_rank) * elems * sizeof(float), stream));
}

void Cache::record_module(int module_idx, const __nv_bfloat16* y_tokens, cudaStream_t stream) {
  if (!is_module_active(module_idx)) return;
  accum_banks_f32(y_tokens, module_weights_dev(module_idx), accum_f32_, m_tokens_, mod_layout_, cfg_.hidden,
                  cfg_.schedule.k_rank, stream);
}

Cache::OrderedHistory Cache::ordered_history(int branch) noexcept {
  BranchState& br = branches_[std::size_t(branch)];
  OrderedHistory oh{};
  oh.count = br.count;
  if (br.count == 1) {
    oh.slots[0] = &br.slots[0];
    oh.steps[0] = oh.slots[0]->step;
  } else if (br.count >= 2) {
    const int oldest = br.next;
    const int newest = br.next ^ 1;
    oh.slots[0] = &br.slots[std::size_t(oldest)];
    oh.slots[1] = &br.slots[std::size_t(newest)];
    oh.steps[0] = oh.slots[0]->step;
    oh.steps[1] = oh.slots[1]->step;
  }
  return oh;
}

void Cache::gather_host_weighted_rows(const __nv_bfloat16* const* srcs, const float* weights, int n_srcs,
                                      std::span<const std::int32_t> rows, float* dev_dst, cudaStream_t stream) {
  const std::size_t n_rows = rows.size();
  const int hidden = cfg_.hidden;
  ttc_host_stage_.assign(n_rows * std::size_t(hidden), 0.f);
  for (std::size_t r = 0; r < n_rows; ++r) {
    const std::size_t src_row = std::size_t(rows[r]) * std::size_t(hidden);
    float* dst_row = ttc_host_stage_.data() + r * std::size_t(hidden);
    for (int s = 0; s < n_srcs; ++s) {
      const float ws = weights[s];
      if (ws == 0.f) continue;
      const __nv_bfloat16* src = srcs[s] + src_row;
      for (int d = 0; d < hidden; ++d) dst_row[d] += ws * __bfloat162float(src[d]);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(dev_dst, ttc_host_stage_.data(), ttc_host_stage_.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
}

bool Cache::update_ttc(int branch, int step, const __nv_bfloat16* h_out_tokens, std::span<const HeadSpec> heads,
                       cudaStream_t stream) {
  if (!active_ || cfg_.max_out_dim <= 0 || live_rank_ <= 0 || step < cfg_.schedule.warmup || heads.empty())
    return false;
  OrderedHistory oh = ordered_history(branch);
  if (oh.count <= 0 || step - oh.steps[std::size_t(oh.count - 1)] < 1) return false;

  if (cfg_.host_history) {
    for (int i = 0; i < oh.count; ++i) {
      if (oh.slots[std::size_t(i)]->copy_busy) {
        gpu::sync_stage(oh.slots[std::size_t(i)]->copy_done);
        oh.slots[std::size_t(i)]->copy_busy = false;
      }
    }
  }

  const int hidden = cfg_.hidden;
  const int k_rank = cfg_.schedule.k_rank;
  const int g_len = k_rank * (k_rank + 1) / 2;
  const std::size_t elems = std::size_t(m_tokens_) * std::size_t(hidden);
  const auto w_f = forecast_weights(std::span<const int>(oh.steps.data(), std::size_t(oh.count)), step);

  CUDA_CHECK(cudaMemsetAsync(ttc_gram_dev_, 0, std::size_t(g_len) * sizeof(double), stream));
  CUDA_CHECK(cudaMemsetAsync(ttc_rhs_dev_, 0, std::size_t(k_rank) * sizeof(double), stream));

  std::vector<std::vector<std::int32_t>> head_indices;
  head_indices.reserve(heads.size());
  bool any_head = false;

  for (const HeadSpec& head : heads) {
    if (head.row_count <= 0 || !head.head_w || head.out_dim <= 0) continue;
    TELA_CHECK(head.out_dim <= cfg_.max_out_dim, "liteca::Cache::update_ttc: head out_dim exceeds max_out_dim");
    head_indices.push_back(sample_even_rows(head.row_begin, head.row_count, k_max_ttc_rows_per_mod));
    const std::vector<std::int32_t>& h_idx = head_indices.back();
    const int n_rows = int(h_idx.size());
    if (n_rows == 0) continue;
    any_head = true;
    const int n_elems = n_rows * head.out_dim;

    CUDA_CHECK(cudaMemcpyAsync(ttc_idx_dev_, h_idx.data(), h_idx.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    gather_rows_bf16_to_f32(h_out_tokens, ttc_idx_dev_, ttc_h_s_, n_rows, hidden, stream);

    for (int k = 0; k < k_rank; ++k) {
      const __nv_bfloat16* srcs[k_max_history]{};
      float wts[k_max_history]{};
      for (int i = 0; i < oh.count; ++i) {
        srcs[i] = oh.slots[std::size_t(i)]->banks + std::size_t(k) * elems;
        const double da =
            alpha_[std::size_t(step) * k_rank + k] - alpha_[std::size_t(oh.steps[std::size_t(i)]) * k_rank + k];
        wts[i] = float(w_f[std::size_t(i)] * da);
      }
      if (cfg_.host_history) {
        gather_host_weighted_rows(srcs, wts, oh.count, h_idx, ttc_v_s_, stream);
      } else {
        gather_linear_bf16_to_f32(srcs, wts, oh.count, ttc_idx_dev_, ttc_v_s_, n_rows, hidden, stream);
      }
      norm_adaln_jvp_f32(head.norm, ttc_h_s_, ttc_v_s_, head.norm_w, head.scale, head.eps, n_rows, hidden, stream);
      project_jvp_f32(ttc_v_s_, head.head_w, ttc_jvp_ + std::size_t(k) * std::size_t(n_elems), n_rows, hidden,
                      head.out_dim, stream);
    }

    if (cfg_.host_history) {
      const __nv_bfloat16* res_srcs[k_max_history]{};
      float res_w[k_max_history]{};
      for (int i = 0; i < oh.count; ++i) {
        res_srcs[i] = oh.slots[std::size_t(i)]->res;
        res_w[i] = float(w_f[std::size_t(i)]);
      }
      gather_host_weighted_rows(res_srcs, res_w, oh.count, h_idx, ttc_v_s_, stream);
      combine_host_target_f32(ttc_h_s_, h_in_, ttc_idx_dev_, ttc_v_s_, n_rows, hidden, stream);
    } else {
      const __nv_bfloat16* t_srcs[4]{h_out_tokens, h_in_, nullptr, nullptr};
      float t_w[4]{1.f, -1.f, 0.f, 0.f};
      for (int i = 0; i < oh.count; ++i) {
        t_srcs[2 + i] = oh.slots[std::size_t(i)]->res;
        t_w[2 + i] = float(-w_f[std::size_t(i)]);
      }
      gather_linear_bf16_to_f32(t_srcs, t_w, 2 + oh.count, ttc_idx_dev_, ttc_v_s_, n_rows, hidden, stream);
    }
    norm_adaln_jvp_f32(head.norm, ttc_h_s_, ttc_v_s_, head.norm_w, head.scale, head.eps, n_rows, hidden, stream);
    project_jvp_f32(ttc_v_s_, head.head_w, ttc_jvp_ + std::size_t(k_rank) * std::size_t(n_elems), n_rows, hidden,
                    head.out_dim, stream);
    accum_jvp_gram_f64(ttc_jvp_, n_elems, k_rank, ttc_gram_dev_, ttc_rhs_dev_, stream);
  }
  if (!any_head) return false;

  std::array<double, k_max_rank * (k_max_rank + 1) / 2> h_gram_upper{};
  std::array<double, k_max_rank> h_rhs{};
  CUDA_CHECK(cudaMemcpyAsync(h_gram_upper.data(), ttc_gram_dev_, std::size_t(g_len) * sizeof(double),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_rhs.data(), ttc_rhs_dev_, std::size_t(k_rank) * sizeof(double),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const std::vector<double> gram_full =
      unpack_upper_gram(std::span<const double>(h_gram_upper.data(), std::size_t(g_len)), k_rank);
  const BoxRidgeResult sol = solve_box_ridge(gram_full, std::span<const double>(h_rhs.data(), std::size_t(k_rank)), k_rank);
  if (sol.converged) branches_[std::size_t(branch)].coeffs = sol.coeffs;
  return sol.converged;
}

void Cache::commit_anchor(int branch, int step, const __nv_bfloat16* h_out_tokens, cudaStream_t stream) {
  BranchState& br = branches_[std::size_t(branch)];
  const std::size_t elems = std::size_t(m_tokens_) * std::size_t(cfg_.hidden);
  const std::size_t tensor_bytes = elems * sizeof(__nv_bfloat16);
  const int slot_idx = br.next;
  HistorySlot& slot = br.slots[std::size_t(slot_idx)];

  if (cfg_.host_history) {
    if (slot.copy_busy) {
      gpu::sync_stage(slot.copy_done);
      slot.copy_busy = false;
    }
    if (host_read_busy_) {
      gpu::sync_stage(host_read_ev_);
      host_read_busy_ = false;
    }
    residual_diff_bf16(h_out_tokens, h_in_, h_in_, elems, stream);
    CUDA_CHECK(cudaMemcpyAsync(slot.res, h_in_, tensor_bytes, cudaMemcpyDeviceToHost, stream));
    for (int k = 0; k < cfg_.schedule.k_rank; ++k) {
      norm::f32_to_bf16(accum_f32_ + std::size_t(k) * elems, h_in_, elems, stream);
      CUDA_CHECK(cudaMemcpyAsync(slot.banks + std::size_t(k) * elems, h_in_, tensor_bytes,
                                 cudaMemcpyDeviceToHost, stream));
    }
    slot.copy_done.record(stream);
    slot.copy_busy = true;
  } else {
    residual_diff_bf16(h_out_tokens, h_in_, slot.res, elems, stream);
    norm::f32_to_bf16(accum_f32_, slot.banks, std::size_t(cfg_.schedule.k_rank) * elems, stream);
  }

  slot.step = step;
  br.count = std::min(br.count + 1, k_max_history);
  br.next = (slot_idx + 1) % k_max_history;
}

void Cache::reconstruct_skip(int branch, int step, __nv_bfloat16* h_tokens, cudaStream_t stream) {
  const OrderedHistory oh = ordered_history(branch);
  TELA_CHECK(oh.count > 0, "liteca::Cache::reconstruct_skip: empty history");
  const BranchState& br = branches_[std::size_t(branch)];
  const ForecastScalars fs =
      forecast_scalars(std::span<const int>(oh.steps.data(), std::size_t(oh.count)), step, alpha_, cfg_.schedule.k_rank,
                       std::span<const double>(br.coeffs.data(), std::size_t(cfg_.schedule.k_rank)));
  const std::size_t elems = std::size_t(m_tokens_) * std::size_t(cfg_.hidden);

  if (!cfg_.host_history) {
    SkipArgs args{};
    args.history = fs.history;
    args.k_rank = fs.k_rank;
    for (int i = 0; i < fs.history; ++i) {
      args.res[i] = oh.slots[std::size_t(i)]->res;
      args.banks[i] = oh.slots[std::size_t(i)]->banks;
      args.a[i] = fs.a[std::size_t(i)];
      for (int k = 0; k < fs.k_rank; ++k) args.b[i][k] = fs.b[std::size_t(i)][std::size_t(k)];
    }
    reconstruct_skip_bf16(h_tokens, args, h_tokens, elems, stream);
    return;
  }

  const std::size_t tensor_bytes = elems * sizeof(__nv_bfloat16);
  CUDA_CHECK(cudaMemsetAsync(accum_f32_, 0, elems * sizeof(float), stream));
  for (int i = 0; i < fs.history; ++i) {
    if (fs.a[std::size_t(i)] != 0.f) {
      CUDA_CHECK(cudaMemcpyAsync(h_in_, oh.slots[std::size_t(i)]->res, tensor_bytes, cudaMemcpyHostToDevice, stream));
      axpy_bf16_to_f32(h_in_, fs.a[std::size_t(i)], accum_f32_, elems, stream);
    }
    for (int k = 0; k < fs.k_rank; ++k) {
      const float bik = fs.b[std::size_t(i)][std::size_t(k)];
      if (bik == 0.f) continue;
      CUDA_CHECK(cudaMemcpyAsync(h_in_, oh.slots[std::size_t(i)]->banks + std::size_t(k) * elems, tensor_bytes,
                                 cudaMemcpyHostToDevice, stream));
      axpy_bf16_to_f32(h_in_, bik, accum_f32_, elems, stream);
    }
  }
  norm::add_f32_to_bf16(h_tokens, accum_f32_, elems, stream);
  host_read_ev_.record(stream);
  host_read_busy_ = true;
}

void Cache::log_step(int step, double ms) const {
  if (!active_) return;
  const bool skip = !is_anchor_step(step, cfg_.steps, cfg_.schedule);
  const auto& c = branches_[0].coeffs;
  std::string cs;
  for (int k = 0; k < cfg_.schedule.k_rank; ++k) {
    if (k > 0) cs += ',';
    cs += std::format("{:.3f}", c[std::size_t(k)]);
  }
  log("step_cache",
      std::format("step={}/{} mode=liteca action={} c=[{}] ms={:.1f}", step, cfg_.steps,
                  skip ? "skip" : "anchor", cs, ms));
}

}
