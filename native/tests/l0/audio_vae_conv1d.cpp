#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/conv/conv1d.h"
#include "models/h3/kernels/audio_vae_kernels.cuh"
#include "test_gpu_utils.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

void check_f32_close(const std::vector<float>& got, const std::vector<double>& ref, double tol, const std::string& tag) {
  require(got.size() == ref.size(), tag + ": size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    require(std::isfinite(got[i]), tag + ": non-finite output");
    worst = std::max(worst, std::abs(double(got[i]) - ref[i]));
  }
  require(worst <= tol, tag + ": max_abs=" + std::to_string(worst) + " > " + std::to_string(tol));
}

void test_stem_gate_latent_unnorm_post(Rng& rng, cudaStream_t stream) {
  constexpr int length = 37, cols = 32, pad = 4;
  std::vector<float> wave(sz(audio_vae::k_streams, length)), weight(sz(7, cols)), bias(sz(cols));
  for (float& v : wave) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : weight) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  for (float& v : bias) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);

  const DeviceBuf<float> wave_d(wave), weight_d(weight), bias_d(bias);
  audio_vae::Act y_act{nullptr, length, cols, pad};
  DeviceBuf<float> y_d(y_act.floats());
  CUDA_CHECK(cudaMemsetAsync(y_d.ptr, 0, y_d.bytes(), stream));
  y_act.data = y_d.ptr;
  audio_vae::launch_stem(wave_d.ptr, length, weight_d.ptr, bias_d.ptr, y_act, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto y_h = y_d.download(stream);
  audio_vae::Act y_host{const_cast<float*>(y_h.data()), length, cols, pad};
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int t = 0; t < length; ++t) {
      for (int o = 0; o < cols; ++o) {
        double ref = double(bias[sz(o)]);
        for (int j = 0; j < 7; ++j) {
          const int at = t + j - 3;
          if (at >= 0 && at < length) ref += double(weight[sz(j, cols) + sz(o)]) * double(wave[sz(s, length) + sz(at)]);
        }
        require(std::abs(double(y_host.at(s, t)[o]) - ref) < 1e-4, "audio_vae launch_stem mismatch");
      }
    }
  }

  constexpr int gate_rows = 13;
  std::vector<float> gu(sz(gate_rows, 4 * audio_vae::k_channels));
  for (float& v : gu) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  const DeviceBuf<float> gu_d(gu);
  DeviceBuf<float> gy_d(sz(gate_rows, 2 * audio_vae::k_channels));
  audio_vae::launch_gate(gu_d.ptr, gy_d.ptr, gy_d.count, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> gy_ref(gy_d.count);
  for (int r = 0; r < gate_rows; ++r) {
    for (int c = 0; c < 2 * audio_vae::k_channels; ++c) {
      const double g = double(gu[sz(r, 4 * audio_vae::k_channels) + sz(c)]);
      const double u = double(gu[sz(r, 4 * audio_vae::k_channels) + sz(2 * audio_vae::k_channels + c)]);
      gy_ref[sz(r, 2 * audio_vae::k_channels) + sz(c)] =
          0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    }
  }
  check_f32_close(gy_d.download(stream), gy_ref, 1e-4, "audio_vae launch_gate");

  constexpr int steps = 17;
  std::vector<float> z(sz(audio_vae::k_streams * steps, audio_vae::k_channels)), mean(audio_vae::k_channels),
      stdv(audio_vae::k_channels);
  for (float& v : z) v = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : mean) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  for (float& v : stdv) v = static_cast<float>(0.5 + rng.uniform());
  const DeviceBuf<float> z_d(z), mean_d(mean), stdv_d(stdv);
  DeviceBuf<float> lat_d(z.size()), round_d(z.size());
  audio_vae::launch_latent(z_d.ptr, mean_d.ptr, stdv_d.ptr, lat_d.ptr, steps, stream);
  audio_vae::launch_unnorm(lat_d.ptr, mean_d.ptr, stdv_d.ptr, round_d.ptr, steps, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> z_ref(z.begin(), z.end());
  check_f32_close(round_d.download(stream), z_ref, 1e-5, "audio_vae latent/unnorm round-trip");

  constexpr int post_rows = 41, post_pad = 4;
  audio_vae::Act post_act{nullptr, post_rows, 8, post_pad};
  std::vector<float> post_x(post_act.floats(), 0.0f), post_w(sz(8, 7));
  audio_vae::Act post_x_h{post_x.data(), post_rows, 8, post_pad};
  for (int s = 0; s < audio_vae::k_streams; ++s)
    for (int t = 0; t < post_rows; ++t)
      for (int c = 0; c < 8; ++c) post_x_h.at(s, t)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : post_w) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  const DeviceBuf<float> px_d(post_x), pw_d(post_w);
  DeviceBuf<float> pcm_d(sz(post_rows, audio_vae::k_streams));
  post_act.data = const_cast<float*>(px_d.ptr);
  audio_vae::launch_conv_post(post_act, pw_d.ptr, pcm_d.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<double> pcm_ref(sz(post_rows, audio_vae::k_streams));
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int t = 0; t < post_rows; ++t) {
      double acc = 0.0;
      for (int c = 0; c < 8; ++c)
        for (int tap = 0; tap < 7; ++tap) acc += double(post_x_h.at(s, t + tap - 3)[c]) * double(post_w[sz(c, 7) + sz(tap)]);
      pcm_ref[sz(t, audio_vae::k_streams) + sz(s)] = std::clamp(acc, -1.0, 1.0);
    }
  }
  check_f32_close(pcm_d.download(stream), pcm_ref, 1e-4, "audio_vae launch_conv_post");
}

void test_attention(Rng& rng, cudaStream_t stream) {
  constexpr int steps = 9;
  std::vector<float> qkv(sz(audio_vae::k_streams * steps, 3 * audio_vae::k_width));
  for (float& v : qkv) v = static_cast<float>(rng.uniform() * 0.5 - 0.25);
  const DeviceBuf<float> qkv_d(qkv);
  DeviceBuf<float> pooled_d(sz(audio_vae::k_streams * steps, audio_vae::k_channels));
  pooled_d.poison_nan(stream);
  audio_vae::launch_attention(qkv_d.ptr, pooled_d.ptr, steps, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<double> ref(pooled_d.count, 0.0);
  for (int s = 0; s < audio_vae::k_streams; ++s) {
    for (int n = 0; n < steps; ++n) {
      std::vector<double> total(audio_vae::k_head_dim, 0.0);
      const float* q_row = qkv.data() + (sz(s, steps) + sz(n)) * sz(3 * audio_vae::k_width);
      for (int h = 0; h < audio_vae::k_heads; ++h) {
        std::vector<double> sc(sz(n + 1), 0.0);
        double mx = -1e30;
        for (int j = 0; j <= n; ++j) {
          const float* k_row =
              qkv.data() + (sz(s, steps) + sz(j)) * sz(3 * audio_vae::k_width) + audio_vae::k_width + h * audio_vae::k_head_dim;
          double dot = 0.0;
          for (int e = 0; e < audio_vae::k_head_dim; ++e) dot += double(q_row[h * audio_vae::k_head_dim + e]) * double(k_row[e]);
          sc[sz(j)] = dot * 0.0625;
          mx = std::max(mx, sc[sz(j)]);
        }
        double denom = 0.0;
        for (int j = 0; j <= n; ++j) {
          sc[sz(j)] = std::exp(sc[sz(j)] - mx);
          denom += sc[sz(j)];
        }
        for (int d = 0; d < audio_vae::k_head_dim; ++d) {
          double out = 0.0;
          for (int j = 0; j <= n; ++j) {
            const float* v_row = qkv.data() + (sz(s, steps) + sz(j)) * sz(3 * audio_vae::k_width) +
                                 2 * audio_vae::k_width + h * audio_vae::k_head_dim;
            out += sc[sz(j)] * double(v_row[d]);
          }
          total[sz(d)] += out / denom;
        }
      }
      for (int c = 0; c < audio_vae::k_channels; ++c) {
        double sum8 = 0.0;
        for (int i = 0; i < 8; ++i) sum8 += total[sz(c * 8 + i)];
        ref[(sz(s, steps) + sz(n)) * sz(audio_vae::k_channels) + sz(c)] = sum8 / double(audio_vae::k_heads * 8);
      }
    }
  }
  check_f32_close(pooled_d.download(stream), ref, 1e-4, "audio_vae launch_attention");

  const std::string smem_err = check::error_of([&] { audio_vae::launch_attention(qkv_d.ptr, pooled_d.ptr, 1000000, stream); });
  require(!smem_err.empty(), "launch_attention must reject steps exceeding dynamic SMEM");
}

void test_alias_free_snake_and_combine(Rng& rng, cudaStream_t stream) {
  std::vector<float> uf(12), df(12);
  for (float& v : uf) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : df) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  const DeviceBuf<float> uf_d(uf), df_d(df);

  for (int cols : {4, 8, 16, 32}) {
    constexpr int rows = 37, pad = 4;
    audio_vae::Act x_act{nullptr, rows, cols, pad};
    std::vector<float> x_h(x_act.floats(), 0.0f), alpha(sz(cols)), inv_beta(sz(cols));
    audio_vae::Act x_view{x_h.data(), rows, cols, pad};
    for (int s = 0; s < audio_vae::k_streams; ++s)
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) x_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
    for (float& v : alpha) v = static_cast<float>(0.5 + rng.uniform());
    for (float& v : inv_beta) v = static_cast<float>(0.25 + rng.uniform());

    const DeviceBuf<float> x_d(x_h), a_d(alpha), ib_d(inv_beta);
    DeviceBuf<float> y_d(x_act.floats());
    CUDA_CHECK(cudaMemsetAsync(y_d.ptr, 0, y_d.bytes(), stream));
    x_act.data = const_cast<float*>(x_d.ptr);
    audio_vae::Act y_act{y_d.ptr, rows, cols, pad};

    audio_vae::launch_alias_free_snake(x_act, uf_d.ptr, df_d.ptr, a_d.ptr, ib_d.ptr, y_act, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto y_h = y_d.download(stream);
    audio_vae::Act y_view{const_cast<float*>(y_h.data()), rows, cols, pad};

    const int up_rows = rows * 2;
    for (int s = 0; s < audio_vae::k_streams; ++s) {
      for (int c = 0; c < cols; ++c) {
        std::vector<double> up(sz(up_rows), 0.0);
        for (int u = 0; u < up_rows; ++u) {
          const int q = u >> 1;
          double sum = 0.0;
          if ((u & 1) == 0) {
            for (int idx = 0; idx < 6; ++idx) {
              const int f = 2 * idx + 1;
              const int row = std::clamp(q + (5 - f) / 2, 0, rows - 1);
              sum += double(x_view.at(s, row)[c]) * double(uf[sz(f)]);
            }
          } else {
            for (int idx = 0; idx < 6; ++idx) {
              const int row = std::clamp(q + 3 - idx, 0, rows - 1);
              sum += double(x_view.at(s, row)[c]) * double(uf[sz(2 * idx)]);
            }
          }
          const double val = sum * 2.0;
          const double sn = std::sin(double(alpha[sz(c)]) * val);
          up[sz(u)] = val + sn * sn * double(inv_beta[sz(c)]);
        }
        for (int r = 0; r < rows; ++r) {
          double out = 0.0;
          for (int f = 0; f < 12; ++f) {
            const int u = std::clamp(2 * r - 5 + f, 0, up_rows - 1);
            out += up[sz(u)] * double(df[sz(f)]);
          }
          require(std::abs(double(y_view.at(s, r)[c]) - out) < 2e-4,
                  "alias_free_snake mismatch cols=" + std::to_string(cols));
        }
      }
    }

    // Aliasing guard
    const std::string alias_err =
        check::error_of([&] { audio_vae::launch_alias_free_snake(x_act, uf_d.ptr, df_d.ptr, a_d.ptr, ib_d.ptr, x_act, stream); });
    require(!alias_err.empty(), "alias_free_snake must reject x.data == y.data");

    if (cols == 32) {
      DeviceBuf<float> z_d(x_act.floats());
      audio_vae::Act z_act{z_d.ptr, rows, cols, pad};
      audio_vae::launch_scale_act(x_act, 0.5f, z_act, stream);
      audio_vae::launch_add_act(x_act, z_act, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto z_h = z_d.download(stream);
      audio_vae::Act z_view{const_cast<float*>(z_h.data()), rows, cols, pad};
      for (int s = 0; s < audio_vae::k_streams; ++s)
        for (int r = 0; r < rows; ++r)
          for (int c = 0; c < cols; ++c)
            require(std::abs(double(z_view.at(s, r)[c]) - 1.5 * double(x_view.at(s, r)[c])) < 1e-5,
                    "audio_vae scale/add_act mismatch");
    }
  }
}

void test_conv1d_and_transpose1d(Rng& rng, cudaStream_t stream) {
  constexpr int in_rows = 29, in_ch = 16, out_ch = 24, taps = 7, dilation = 3, stride = 1, pad = 9, halo = 16;
  const kernels::Conv1dParams p{
      .in_ch = in_ch, .out_ch = out_ch, .taps = taps, .stride = stride, .dilation = dilation, .pad = pad};
  const int out_rows = p.out_rows(in_rows);
  require(out_rows == in_rows, "expected same-length dilated conv1d");

  kernels::Seq1d x_seq{nullptr, in_rows, in_ch, halo, 2};
  kernels::Seq1d y_seq{nullptr, out_rows, out_ch, halo, 2};
  std::vector<float> x_h(x_seq.floats(), 0.0f);
  kernels::Seq1d x_view{x_h.data(), in_rows, in_ch, halo, 2};
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < in_rows; ++r)
      for (int c = 0; c < in_ch; ++c) x_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);

  std::vector<float> w_raw(sz(out_ch * in_ch, taps)), w_packed(sz(out_ch * in_ch, taps)), bias(sz(out_ch));
  for (float& v : w_raw) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : bias) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  kernels::pack_conv1d_weight(w_raw.data(), w_packed.data(), out_ch, in_ch, taps, false);

  const DeviceBuf<float> x_d(x_h), w_d(w_packed), b_d(bias);
  DeviceBuf<float> y_d(y_seq.floats());
  DeviceBuf<std::uint8_t> ws_d(std::size_t(4) << 20);
  x_seq.data = const_cast<float*>(x_d.ptr);
  y_seq.data = y_d.ptr;
  kernels::zero_seq1d_halos(x_seq, stream);
  kernels::zero_seq1d_halos(y_seq, stream);
  kernels::conv1d(x_seq, w_d.ptr, b_d.ptr, p, y_seq, ws_d.ptr, ws_d.bytes(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto y_h = y_d.download(stream);
  kernels::Seq1d y_view{const_cast<float*>(y_h.data()), out_rows, out_ch, halo, 2};
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < out_rows; ++t) {
      for (int oc = 0; oc < out_ch; ++oc) {
        double acc = double(bias[sz(oc)]);
        for (int k = 0; k < taps; ++k) {
          const int ti = t * stride - pad + k * dilation;
          if (ti >= 0 && ti < in_rows) {
            for (int ic = 0; ic < in_ch; ++ic)
              acc += double(x_view.at(s, ti)[ic]) * double(w_raw[(sz(oc, in_ch) + sz(ic)) * sz(taps) + sz(k)]);
          }
        }
        require(std::abs(double(y_view.at(s, t)[oc]) - acc) < 2e-4, "kernels::conv1d dilated mismatch");
      }
    }
  }

  // conv_transpose1d stride=4
  constexpr int tr_in = 7, tr_ic = 16, tr_oc = 8, tr_taps = 8, tr_stride = 4, tr_pad = 2;
  const kernels::Conv1dParams tp{.in_ch = tr_ic, .out_ch = tr_oc, .taps = tr_taps, .stride = tr_stride, .pad = tr_pad};
  const int tr_out = tp.transpose_out_rows(tr_in);
  kernels::Seq1d tx_seq{nullptr, tr_in, tr_ic, halo, 2};
  kernels::Seq1d ty_seq{nullptr, tr_out, tr_oc, halo, 2};
  std::vector<float> tx_h(tx_seq.floats(), 0.0f), tw_raw(sz(tr_ic * tr_oc, tr_taps)), tw_packed(sz(tr_ic * tr_oc, tr_taps)),
      tb_h(sz(tr_oc));
  kernels::Seq1d tx_view{tx_h.data(), tr_in, tr_ic, halo, 2};
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < tr_in; ++r)
      for (int c = 0; c < tr_ic; ++c) tx_view.at(s, r)[c] = static_cast<float>(rng.uniform() * 2.0 - 1.0);
  for (float& v : tw_raw) v = static_cast<float>(rng.uniform() * 0.4 - 0.2);
  for (float& v : tb_h) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);
  kernels::pack_conv1d_weight(tw_raw.data(), tw_packed.data(), tr_oc, tr_ic, tr_taps, true);
  const DeviceBuf<float> tx_d(tx_h), tw_d(tw_packed), tb_d(tb_h);
  DeviceBuf<float> ty_d(ty_seq.floats());
  tx_seq.data = const_cast<float*>(tx_d.ptr);
  ty_seq.data = ty_d.ptr;
  kernels::zero_seq1d_halos(tx_seq, stream);
  kernels::zero_seq1d_halos(ty_seq, stream);
  kernels::conv_transpose1d(tx_seq, tw_d.ptr, tb_d.ptr, tp, ty_seq, ws_d.ptr, ws_d.bytes(), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto ty_h = ty_d.download(stream);
  kernels::Seq1d ty_view{const_cast<float*>(ty_h.data()), tr_out, tr_oc, halo, 2};
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < tr_out; ++t) {
      for (int oc = 0; oc < tr_oc; ++oc) {
        double acc = double(tb_h[sz(oc)]);
        for (int k = 0; k < tr_taps; ++k) {
          const int num = t + tr_pad - k;
          if (num >= 0 && (num % tr_stride) == 0) {
            const int ti = num / tr_stride;
            if (ti < tr_in) {
              for (int ic = 0; ic < tr_ic; ++ic)
                acc += double(tx_view.at(s, ti)[ic]) * double(tw_raw[(sz(ic, tr_oc) + sz(oc)) * sz(tr_taps) + sz(k)]);
            }
          }
        }
        require(std::abs(double(ty_view.at(s, t)[oc]) - acc) < 2e-4, "kernels::conv_transpose1d mismatch");
      }
    }
  }
}

}  // namespace

int main() {
  return test_gpu::run("audio_vae_conv1d", [] {
    test_gpu::VramScope vram;
    const gpu::Stream stream = gpu::Stream::create(true);
    Rng rng{0x415544494F3144ULL};
    test_stem_gate_latent_unnorm_post(rng, stream.get());
    test_attention(rng, stream.get());
    test_alias_free_snake_and_combine(rng, stream.get());
    test_conv1d_and_transpose1d(rng, stream.get());
    vram.check_clean("audio_vae_conv1d");
    std::printf("PASS audio_vae_conv1d: all H3 audio VAE + conv1d GPU kernels verified against FP64 oracle\n");
  });
}
