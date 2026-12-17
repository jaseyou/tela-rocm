#include "models/h3/audio_vae.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "kernels/conv/conv1d.h"
#include "models/h3/kernels/audio_vae_kernels.cuh"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace tela::audio_vae {

namespace {

constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
constexpr std::size_t k_weights_align_bytes = 256;
constexpr std::uint32_t k_gemm_align_bytes = 16;

constexpr int k_stage_count = 6;
constexpr int k_stage_divisor[k_stage_count] = {1, 2, 8, 32, 160, k_step_samples};
constexpr int k_chunk_core_steps = 200;
constexpr int k_chunk_halo_steps = 12;
constexpr int k_max_conv_steps = k_chunk_core_steps + 2 * k_chunk_halo_steps;
constexpr float k_layer_norm_eps = 1e-5f;

constexpr int k_dec_chunk_core_steps = 256;
constexpr int k_dec_chunk_halo_steps = 32;
constexpr int k_max_dec_chunk_steps = k_dec_chunk_core_steps + 2 * k_dec_chunk_halo_steps;

const float* at(const float* base, Offset off) noexcept { return base ? base + off : nullptr; }

float* alloc_floats(nn::Ctx& c, std::size_t count) {
  return static_cast<float*>(c.alloc_ws(count * sizeof(float)).data);
}

kernels::Seq1d as_seq(const Act& a) noexcept { return {a.data, a.rows, a.cols, a.pad, k_streams}; }

void zero_halos(const Act& a, cudaStream_t stream) { kernels::zero_seq1d_halos(as_seq(a), stream); }

void zero_act(const Act& a, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(a.data, 0, a.floats() * sizeof(float), stream));
}

void gemm_f32(nn::Ctx& c, Math math, const nn::Workspace& ws, linear::DenseGemm g) {
  g.compute = math == Math::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  g.min_align = k_gemm_align_bytes;
  g.workspace = ws.data;
  g.workspace_bytes = ws.bytes;
  nn::dense_gemm(c, g);
}

void convolve(nn::Ctx& c, const float* device, Math math, const nn::Workspace& ws, const Layer& layer, const Act& x,
              int stride, int dilation, int pad, const Act& y, bool accumulate) {
  if (c.is_measuring()) return;
  const kernels::Conv1dParams p{layer.in, layer.out, layer.taps, stride, dilation, pad, 1, accumulate, math == Math::tf32};
  kernels::conv1d(as_seq(x), device + layer.weight, device + layer.bias, p, as_seq(y), ws.data, ws.bytes, c.stream);
}

void convolve_transpose(nn::Ctx& c, const float* device, Math math, const nn::Workspace& ws, const Layer& layer,
                        int stride, const Act& x, const Act& y) {
  if (c.is_measuring()) return;
  const kernels::Conv1dParams p{layer.in, layer.out, layer.taps, stride, 1, (layer.taps - stride) / 2, 1, false,
                                math == Math::tf32};
  kernels::conv_transpose1d(as_seq(x), device + layer.weight, device + layer.bias, p, as_seq(y), ws.data, ws.bytes,
                            c.stream);
}

void linear_f32(nn::Ctx& c, const float* device, Math math, const nn::Workspace& ws, const Layer& layer, const float* x,
                float* y, int rows, bool accumulate) {
  if (c.is_measuring()) return;
  gemm_f32(c, math, ws, {.w = device + layer.weight, .x = x, .y = y, .bias = device + layer.bias,
                         .m = rows, .n = layer.out, .k = layer.in, .beta = accumulate ? 1.f : 0.f});
}

void record_stage(std::vector<Stage>* stages, const char* name, const Act& act, cudaStream_t stream) {
  if (!stages) return;
  Stage stage{name, act.rows, act.cols, std::vector<float>(std::size_t(k_streams) * act.rows * act.cols)};
  for (int s = 0; s < k_streams; ++s) {
    CUDA_CHECK(cudaMemcpyAsync(&stage.values[std::size_t(s) * act.rows * act.cols], act.at(s),
                               std::size_t(act.rows) * act.cols * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }
  gpu::sync_diagnostic(stream);
  stages->push_back(std::move(stage));
}

std::size_t max_enc_stage_floats(int conv_steps) {
  const int length = conv_steps * k_step_samples;
  std::size_t best = 0;
  for (int s = 0; s < k_stage_count; ++s) best = std::max(best, Act{nullptr, length / k_stage_divisor[s], 64 << s, k_halo}.floats());
  return best;
}

void run_conv_chunk(nn::Ctx& c, const Layout& model, const float* device, const nn::Workspace& ws, const Wave& wave,
                    Crop crop, int s0, int s1, bool single_chunk, float* buf_a, float* buf_b, float* buf_c,
                    float* dev_wave, const Act& enc, std::vector<float>& samples, std::vector<Stage>* stages) {
  if (s0 > 0) gpu::sync_download(c.stream);
  const int lo = single_chunk ? 0 : std::max(0, s0 - k_chunk_halo_steps);
  const int hi = single_chunk ? crop.steps : std::min(crop.steps, s1 + k_chunk_halo_steps);
  const int c_steps = hi - lo, c_len = c_steps * k_step_samples, sample_base = crop.first_sample + lo * k_step_samples;

  std::fill(samples.begin(), samples.begin() + std::size_t(k_streams) * c_len, 0.f);
  for (int s = 0; s < k_streams; ++s) {
    for (int i = 0; i < c_len && sample_base + i < wave.count; ++i)
      samples[std::size_t(s) * c_len + i] = wave.samples[std::size_t(s) * wave.count + sample_base + i];
  }
  CUDA_CHECK(cudaMemcpyAsync(dev_wave, samples.data(), std::size_t(k_streams) * c_len * sizeof(float),
                             cudaMemcpyHostToDevice, c.stream));

  float *p_x = buf_a, *p_h = buf_b, *p_g = buf_c;
  Act x{p_x, c_len, 64, 0};
  launch_stem(dev_wave, c_len, device + model.stem.weight, device + model.stem.bias, x, c.stream);
  if (single_chunk) record_stage(stages, "stem", x, c.stream);

  for (int i = 0; i < 5; ++i) {
    const Block& blk = model.blocks[i];
    const int cur_rows = c_len / k_stage_divisor[i], cur_cols = 64 << i;
    Act h{p_h, cur_rows, cur_cols, k_halo}, g{p_g, cur_rows, cur_cols, 0};
    zero_halos(h, c.stream);
    for (const Unit& unit : blk.units) {
      kernels::snake1d(as_seq(x), device + unit.alpha_a, as_seq(h), c.stream);
      convolve(c, device, model.math, ws, unit.wide, h, 1, unit.dilation, 3 * unit.dilation, g, false);
      kernels::snake1d(as_seq(g), device + unit.alpha_b, as_seq(h), c.stream);
      convolve(c, device, model.math, ws, unit.narrow, h, 1, 1, 0, x, true);
    }
    kernels::snake1d(as_seq(x), device + blk.alpha, as_seq(h), c.stream);
    Act x_next{p_g, c_len / k_stage_divisor[i + 1], 64 << (i + 1), 0};
    convolve(c, device, model.math, ws, blk.down, h, blk.stride, 1, (blk.stride + 1) / 2, x_next, false);
    std::swap(p_x, p_g);
    x = x_next;
    if (single_chunk) record_stage(stages, ("b" + std::to_string(i + 1)).c_str(), x, c.stream);
  }

  Act h5{p_h, c_steps, k_width, k_halo};
  zero_halos(h5, c.stream);
  kernels::snake1d(as_seq(x), device + model.alpha, as_seq(h5), c.stream);
  if (single_chunk) {
    convolve(c, device, model.math, ws, model.last, h5, 1, 1, 1, enc, false);
  } else {
    Act chunk_enc{p_g, c_steps, k_width, 0};
    convolve(c, device, model.math, ws, model.last, h5, 1, 1, 1, chunk_enc, false);
    const std::size_t copy_bytes = std::size_t(s1 - s0) * k_width * sizeof(float);
    for (int s = 0; s < k_streams; ++s)
      CUDA_CHECK(cudaMemcpyAsync(enc.at(s, s0), chunk_enc.at(s, s0 - lo), copy_bytes, cudaMemcpyDeviceToDevice, c.stream));
  }
}

void run_encode(nn::Ctx& c, const Layout& model, const float* device, const Wave* wave, Crop crop,
                std::vector<float>* samples_host, std::vector<float>* latent_out, std::vector<Stage>* stages) {
  const int steps = crop.steps, rows = k_streams * steps, conv_steps_max = std::min(steps, k_max_conv_steps);
  auto enc_t = c.alloc<float>(rows, k_width);
  const Act enc{enc_t.data, steps, k_width, 0};
  const nn::Workspace ws = c.alloc_ws(k_workspace_bytes);

  {
    auto conv_scope = c.scope();
    const std::size_t stage_floats = max_enc_stage_floats(conv_steps_max);
    float* buf_a = alloc_floats(c, stage_floats);
    float* buf_b = alloc_floats(c, stage_floats);
    float* buf_c = alloc_floats(c, stage_floats);
    float* dev_wave = alloc_floats(c, std::size_t(k_streams) * conv_steps_max * k_step_samples);
    if (!c.is_measuring()) {
      const bool single_chunk = (steps <= k_max_conv_steps);
      const int step_stride = single_chunk ? steps : k_chunk_core_steps;
      for (int s0 = 0; s0 < steps; s0 += step_stride) {
        run_conv_chunk(c, model, device, ws, *wave, crop, s0, std::min(s0 + step_stride, steps), single_chunk, buf_a,
                       buf_b, buf_c, dev_wave, enc, *samples_host, stages);
      }
      record_stage(stages, "enc", enc, c.stream);
    }
  }

  auto head_scope = c.scope();
  auto ln = [&](const Norm& n) { return nn::LayerNorm<float>{at(device, n.gamma), at(device, n.beta), k_layer_norm_eps}; };
  auto n3 = ln(model.norm3)(c, enc_t);
  auto pooled = c.alloc<float>(rows, k_channels);
  {
    auto s = c.scope();
    auto n1 = ln(model.norm1)(c, enc_t);
    auto qkv = c.alloc<float>(rows, 3 * k_width);
    linear_f32(c, device, model.math, ws, model.qkv, n1.data, qkv.data, rows, false);
    if (!c.is_measuring()) launch_attention(qkv.data, pooled.data, steps, c.stream);
  }

  auto mixed = c.alloc<float>(rows, k_channels);
  linear_f32(c, device, model.math, ws, model.proj, n3.data, mixed.data, rows, false);
  linear_f32(c, device, model.math, ws, model.attn_proj, pooled.data, mixed.data, rows, true);

  {
    auto s = c.scope();
    auto norm_b = ln(model.norm_mlp)(c, ln(model.norm2)(c, mixed));
    auto gate = c.alloc<float>(rows, 4 * k_channels);
    linear_f32(c, device, model.math, ws, model.gate_up, norm_b.data, gate.data, rows, false);
    auto act = c.alloc<float>(rows, 2 * k_channels);
    if (!c.is_measuring()) launch_gate(gate.data, act.data, std::size_t(rows) * 2 * k_channels, c.stream);
    linear_f32(c, device, model.math, ws, model.down, act.data, mixed.data, rows, true);
  }
  if (!c.is_measuring()) record_stage(stages, "attn", Act{mixed.data, steps, k_channels, 0}, c.stream);

  auto s = c.scope();
  auto z = c.alloc<float>(rows, k_channels);
  linear_f32(c, device, model.math, ws, model.mean_proj, mixed.data, z.data, rows, false);
  auto latent = c.alloc<float>(k_channels, rows);
  if (!c.is_measuring()) {
    launch_latent(z.data, at(device, model.latents_mean), at(device, model.latents_std), latent.data, steps, c.stream);
    CUDA_CHECK(cudaMemcpyAsync(latent_out->data(), latent.data, latent.bytes(), cudaMemcpyDeviceToHost, c.stream));
  }
}

std::vector<float> encode_with_ctx(nn::Ctx& c, const Layout& model, const float* device, const Wave& wave, Crop crop,
                                   std::vector<Stage>* stages) {
  if (crop.steps < 1 || crop.first_sample < 0)
    throw std::invalid_argument("audio_vae::encode: crop must be valid");
  std::vector<float> samples(std::size_t(k_streams) * std::min(crop.steps, k_max_conv_steps) * k_step_samples);
  std::vector<float> latent(std::size_t(k_channels) * k_streams * crop.steps);
  gpu::StreamSyncGuard sync_guard(c.stream);
  run_encode(c, model, device, &wave, crop, &samples, &latent, stages);
  gpu::sync_download(c.stream);
  sync_guard.dismiss();
  return latent;
}

const float* upload_host_weights(nn::Ctx& c, const HostModel& model) {
  const nn::Workspace w = c.alloc_ws(model.weight_bytes, k_weights_align_bytes);
  CUDA_CHECK(cudaMemcpyAsync(w.data, model.pinned->data(), model.weight_bytes, cudaMemcpyHostToDevice, c.stream));
  return static_cast<const float*>(w.data);
}

std::size_t max_dec_act_floats(const DecoderLayout& model, int steps) {
  auto size_of = [](int rows, int cols) { return (std::size_t(k_streams) * rows + 3 * std::size_t(k_halo)) * cols; };
  std::size_t best = std::max(size_of(steps, 2048), size_of(steps, 1024));
  int rows = steps, cols = 1024;
  for (int i = 0; i < 7; ++i) {
    rows *= model.stages[i].stride;
    cols /= 2;
    best = std::max(best, size_of(rows, cols));
  }
  return best;
}

void run_anti_alias_act(const float* device, const AntiAliasAct& act, const Act& x, const Act& y, cudaStream_t stream) {
  launch_alias_free_snake(x, device + act.up_filter, device + act.down_filter, device + act.alpha,
                          device + act.inv_beta, y, stream);
}

void run_decode_chunk(nn::Ctx& c, const DecoderLayout& model, const float* device, const nn::Workspace& ws,
                      const float* src_lat, int chunk_steps, int trim_steps, int keep_steps, float* pcm_dst) {
  auto chunk_scope = c.scope();
  const std::size_t act_floats = max_dec_act_floats(model, chunk_steps);
  float* buf_a = alloc_floats(c, act_floats);
  float* buf_b = alloc_floats(c, act_floats);

  Act cur{buf_a, chunk_steps, 2048, k_halo};
  {
    auto s = c.scope();
    auto dev_lat = c.alloc<float>(k_channels * k_streams, chunk_steps);
    auto z_unnorm = c.alloc<float>(k_streams * chunk_steps, k_channels);
    if (!c.is_measuring()) {
      CUDA_CHECK(cudaMemcpyAsync(dev_lat.data, src_lat, dev_lat.bytes(), cudaMemcpyHostToDevice, c.stream));
      launch_unnorm(dev_lat.data, device + model.latents_mean, device + model.latents_std, z_unnorm.data, chunk_steps,
                    c.stream);
      zero_act(cur, c.stream);
    }
    gemm_f32(c, model.math, ws,
             {.w = at(device, model.dec_in_proj.weight), .x = z_unnorm.data, .y = cur.at(0),
              .bias = at(device, model.dec_in_proj.bias), .m = chunk_steps, .n = 2048, .k = k_channels,
              .ldx = k_channels, .stride_x = std::int64_t(chunk_steps) * k_channels,
              .ldy = 2048, .stride_y = std::int64_t(cur.stride()), .batches = k_streams, .beta = 0.f});
  }

  Act next{buf_b, chunk_steps, 1024, k_halo};
  if (!c.is_measuring()) zero_act(next, c.stream);
  convolve(c, device, model.math, ws, model.conv_pre, cur, 1, 1, 3, next, false);
  cur = next;

  constexpr int k_dilations[3] = {1, 3, 5};
  for (int i = 0; i < 7; ++i) {
    auto stage_scope = c.scope();
    const UpStage& st = model.stages[i];
    const int next_rows = cur.rows * st.stride, next_cols = cur.cols / 2;
    float* up_ptr = (cur.data == buf_a) ? buf_b : buf_a;
    float* rb_ptr = (up_ptr == buf_a) ? buf_b : buf_a;
    Act up_out{up_ptr, next_rows, next_cols, k_halo}, rb_x{rb_ptr, next_rows, next_cols, k_halo};
    const std::size_t stage_floats = up_out.floats();
    Act acc{alloc_floats(c, stage_floats), next_rows, next_cols, k_halo};
    Act tmp1{alloc_floats(c, stage_floats), next_rows, next_cols, k_halo};
    Act tmp2{alloc_floats(c, stage_floats), next_rows, next_cols, k_halo};

    if (!c.is_measuring()) {
      zero_act(up_out, c.stream);
      convolve_transpose(c, device, model.math, ws, st.up, st.stride, cur, up_out);
      zero_act(acc, c.stream);
      zero_act(tmp1, c.stream);
      zero_act(tmp2, c.stream);
      for (int j = 0; j < 3; ++j) {
        const AmpBlock& blk = st.resblocks[j];
        CUDA_CHECK(cudaMemcpyAsync(rb_x.data, up_out.data, stage_floats * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
        for (int m = 0; m < 3; ++m) {
          const int d = k_dilations[m];
          run_anti_alias_act(device, blk.acts[2 * m], rb_x, tmp1, c.stream);
          convolve(c, device, model.math, ws, blk.convs1[m], tmp1, 1, d, (blk.kernel * d - d) / 2, tmp2, false);
          run_anti_alias_act(device, blk.acts[2 * m + 1], tmp2, tmp1, c.stream);
          convolve(c, device, model.math, ws, blk.convs2[m], tmp1, 1, 1, (blk.kernel - 1) / 2, rb_x, true);
        }
        if (j == 0) CUDA_CHECK(cudaMemcpyAsync(acc.data, rb_x.data, stage_floats * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
        else launch_add_act(rb_x, acc, c.stream);
      }
      launch_scale_act(acc, 1.f / 3.f, up_out, c.stream);
    }
    cur = up_out;
  }

  auto post_scope = c.scope();
  Act post{alloc_floats(c, cur.floats()), cur.rows, cur.cols, k_halo};
  auto dev_pcm = c.alloc<float>(cur.rows, k_streams);
  if (!c.is_measuring()) {
    zero_act(post, c.stream);
    run_anti_alias_act(device, model.act_post, cur, post, c.stream);
    launch_conv_post(post, device + model.conv_post_weight, dev_pcm.data, c.stream);
    const std::size_t src_off = std::size_t(trim_steps) * k_step_samples * k_streams;
    const std::size_t keep_floats = std::size_t(keep_steps) * k_step_samples * k_streams;
    CUDA_CHECK(cudaMemcpyAsync(pcm_dst, dev_pcm.data + src_off, keep_floats * sizeof(float), cudaMemcpyDeviceToHost, c.stream));
    gpu::sync_download(c.stream);
  }
}

void run_decode(nn::Ctx& c, const DecoderLayout& model, const std::byte* host_weights, PinnedUploader* uploader,
                const float* latent, int steps, std::vector<float>* chunk_lat_host, std::vector<float>* pcm_out) {
  const nn::Workspace w = c.alloc_ws(model.weight_bytes, k_weights_align_bytes);
  const nn::Workspace ws = c.alloc_ws(k_workspace_bytes);
  const auto* device = static_cast<const float*>(w.data);
  if (!c.is_measuring()) {
    if (uploader) uploader->upload(w.data, host_weights, model.weight_bytes, c.stream);
    else CUDA_CHECK(cudaMemcpyAsync(w.data, host_weights, model.weight_bytes, cudaMemcpyHostToDevice, c.stream));
  }

  const int chunk_steps_max = std::min(steps, k_max_dec_chunk_steps);
  if (c.is_measuring()) {
    run_decode_chunk(c, model, nullptr, ws, nullptr, chunk_steps_max, 0, chunk_steps_max, nullptr);
    return;
  }

  const bool single_chunk = (steps <= k_max_dec_chunk_steps);
  const int step_stride = single_chunk ? steps : k_dec_chunk_core_steps;
  for (int s0 = 0; s0 < steps; s0 += step_stride) {
    const int s1 = std::min(s0 + step_stride, steps);
    const int lo = single_chunk ? 0 : std::max(0, s0 - k_dec_chunk_halo_steps);
    const int hi = single_chunk ? steps : std::min(steps, s1 + k_dec_chunk_halo_steps);
    const int chunk_steps = hi - lo;

    const float* src_lat = latent;
    if (!single_chunk) {
      for (int ch = 0; ch < k_channels; ++ch)
        for (int s = 0; s < k_streams; ++s)
          std::copy_n(latent + (std::size_t(ch) * k_streams + s) * steps + lo, chunk_steps,
                      chunk_lat_host->data() + (std::size_t(ch) * k_streams + s) * chunk_steps);
      src_lat = chunk_lat_host->data();
    }
    run_decode_chunk(c, model, device, ws, src_lat, chunk_steps, s0 - lo, s1 - s0,
                     pcm_out->data() + std::size_t(s0) * k_step_samples * k_streams);
  }
}

}

std::size_t scratch_bytes(int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::scratch_bytes: steps must be positive");
  nn::Ctx m = nn::Ctx::measure();
  const Layout dummy{};
  run_encode(m, dummy, nullptr, nullptr, {0, steps}, nullptr, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t scratch_bytes(const HostModel& model, int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::scratch_bytes: steps must be positive");
  nn::Ctx m = nn::Ctx::measure();
  (void)m.alloc_ws(model.weight_bytes, k_weights_align_bytes);
  run_encode(m, model, nullptr, nullptr, {0, steps}, nullptr, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t decode_scratch_bytes(int steps) {
  if (steps < 1) throw std::invalid_argument("audio_vae::decode_scratch_bytes: steps must be positive");
  const DecoderLayout layout = measure_decoder_layout();
  nn::Ctx m = nn::Ctx::measure();
  run_decode(m, layout, nullptr, nullptr, nullptr, steps, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t decode_scratch_bytes(const DecoderHostModel&, int steps) { return decode_scratch_bytes(steps); }

std::vector<float> encode(const Model& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {
  if (!scratch || crop.steps < 1 || crop.first_sample < 0)
    throw std::invalid_argument("audio_vae::encode: crop and scratch must be valid");
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes(crop.steps), stream);
  return encode_with_ctx(c, model, model.device_data(), wave, crop, stages);
}

std::vector<float> encode(const HostModel& model, const Wave& wave, Crop crop, void* scratch, cudaStream_t stream,
                          std::vector<Stage>* stages) {
  if (!scratch || crop.steps < 1 || crop.first_sample < 0)
    throw std::invalid_argument("audio_vae::encode: crop and scratch must be valid");
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes(model, crop.steps), stream);
  return encode_with_ctx(c, model, upload_host_weights(c, model), wave, crop, stages);
}

std::vector<std::vector<float>> encode(const HostModel& model, const Wave& wave, const std::vector<Crop>& crops,
                                       void* scratch, cudaStream_t stream) {
  if (!scratch || crops.empty()) throw std::invalid_argument("audio_vae::encode: crops and scratch must be valid");
  int max_steps = 0;
  for (const Crop& crop : crops) {
    if (crop.steps < 1 || crop.first_sample < 0) throw std::invalid_argument("audio_vae::encode: crop must be valid");
    max_steps = std::max(max_steps, crop.steps);
  }
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes(model, max_steps), stream);
  const float* device = upload_host_weights(c, model);
  std::vector<std::vector<float>> out;
  out.reserve(crops.size());
  for (const Crop& crop : crops) {
    auto s = c.scope();
    out.push_back(encode_with_ctx(c, model, device, wave, crop, nullptr));
  }
  return out;
}

std::vector<float> decode(const DecoderHostModel& model, const float* latent, int steps, void* scratch,
                          cudaStream_t stream) {
  if (steps < 1 || !latent || !scratch)
    throw std::invalid_argument("audio_vae::decode: steps, latent, and scratch must be valid");
  const int chunk_steps_max = std::min(steps, k_max_dec_chunk_steps);
  std::vector<float> pcm(std::size_t(k_streams) * steps * k_step_samples);
  std::vector<float> chunk_lat(steps <= k_max_dec_chunk_steps ? 0 : std::size_t(k_channels) * k_streams * chunk_steps_max);
  PinnedUploader::DrainGuard drain_guard(model.uploader);
  gpu::StreamSyncGuard sync_guard(stream);
  nn::Ctx c = nn::Ctx::over(scratch, decode_scratch_bytes(model, steps), stream);
  run_decode(c, model, model.pinned->data(), &model.uploader, latent, steps, &chunk_lat, &pcm);
  model.uploader.drain();
  sync_guard.dismiss();
  return pcm;
}

}
