#include "models/h3/audio_vae.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tela::audio_vae {

namespace {

constexpr std::size_t k_align_elems = 64;
constexpr int k_up_rates[7] = {5, 5, 2, 2, 2, 2, 2};
constexpr int k_up_kernels[7] = {9, 9, 4, 4, 4, 4, 4};
constexpr int k_res_kernels[3] = {3, 7, 11};

void transpose_conv_3d(const float* src, float* dst, int out, int in, int taps, bool transposed) noexcept {
  for (int o = 0; o < out; ++o)
    for (int i = 0; i < in; ++i)
      for (int t = 0; t < taps; ++t) {
        const std::size_t src_idx =
            transposed ? ((static_cast<std::size_t>(i) * static_cast<std::size_t>(out) + static_cast<std::size_t>(o)) *
                              static_cast<std::size_t>(taps) +
                          static_cast<std::size_t>(t))
                       : ((static_cast<std::size_t>(o) * static_cast<std::size_t>(in) + static_cast<std::size_t>(i)) *
                              static_cast<std::size_t>(taps) +
                          static_cast<std::size_t>(t));
        dst[(static_cast<std::size_t>(t) * static_cast<std::size_t>(out) + static_cast<std::size_t>(o)) *
                static_cast<std::size_t>(in) +
            static_cast<std::size_t>(i)] = src[src_idx];
      }
}

void transform_anti_alias_act(float* dst_f32, Offset alpha, Offset inv_beta, int ch) noexcept {
  for (int c = 0; c < ch; ++c) {
    dst_f32[alpha + static_cast<std::size_t>(c)] = std::exp(dst_f32[alpha + static_cast<std::size_t>(c)]);
    dst_f32[inv_beta + static_cast<std::size_t>(c)] =
        1.f / (std::exp(dst_f32[inv_beta + static_cast<std::size_t>(c)]) + 1e-9f);
  }
}

class Packer {
 public:
  explicit Packer(const std::filesystem::path& file) : file_(file) {}

  const std::vector<float>& host() const { return host_; }
  std::vector<float> take() { return std::move(host_); }

  void read_float(const std::string& name, std::span<const std::int64_t> shape, float* dst) {
    const TensorView& v = expect_float(file_, name, shape);
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
    read_into(file_, name, dst, count);
  }
  void read_float(const std::string& name, std::initializer_list<std::int64_t> shape, float* dst) {
    read_float(name, std::span<const std::int64_t>(shape.begin(), shape.size()), dst);
  }

  Offset tensor(const std::string& name, std::initializer_list<std::int64_t> shape) {
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    const Offset offset = reserve(count);
    read_float(name, shape, &host_[offset]);
    return offset;
  }

  Offset weight_3d(const std::string& name, int out, int in, int taps, bool transposed) {
    const std::size_t count = static_cast<std::size_t>(out) * static_cast<std::size_t>(in) * static_cast<std::size_t>(taps);
    const Offset offset = reserve(count);
    const std::int64_t shape[3] = {transposed ? in : out, transposed ? out : in, taps};
    if (!transposed && taps == 1) {
      read_float(name, shape, &host_[offset]);
      return offset;
    }
    std::vector<float> src(count);
    read_float(name, shape, src.data());
    transpose_conv_3d(src.data(), &host_[offset], out, in, taps, transposed);
    return offset;
  }

  Layer layer_conv(const std::string& prefix, int out, int in, int taps, bool transposed = false) {
    return {weight_3d(prefix + ".weight", out, in, taps, transposed), tensor(prefix + ".bias", {out}), out, in, taps};
  }

  Layer layer_linear(const std::string& prefix, int out, int in) {
    return {tensor(prefix + ".weight", {out, in}), tensor(prefix + ".bias", {out}), out, in, 1};
  }

  Norm norm(const std::string& prefix, int width) {
    return {tensor(prefix + ".weight", {width}), tensor(prefix + ".bias", {width})};
  }

  Layer stack(const std::string& first, const std::string& second, int out, int in) {
    const std::size_t wcount = static_cast<std::size_t>(out) * static_cast<std::size_t>(in);
    Layer both{reserve(2 * wcount), reserve(static_cast<std::size_t>(2) * static_cast<std::size_t>(out)), 2 * out, in, 1};
    read_float(first + ".weight", {out, in}, &host_[both.weight]);
    read_float(second + ".weight", {out, in}, &host_[both.weight + wcount]);
    read_float(first + ".bias", {out}, &host_[both.bias]);
    read_float(second + ".bias", {out}, &host_[both.bias + static_cast<std::size_t>(out)]);
    return both;
  }

  Layer qkv(const std::string& prefix, int width) {
    Layer l{tensor(prefix + ".qkv.weight", {3 * width, width}),
            reserve(static_cast<std::size_t>(3) * static_cast<std::size_t>(width)), 3 * width, width, 1};
    const char* parts[3] = {".q_bias", ".zero_k_bias", ".v_bias"};
    for (int p = 0; p < 3; ++p)
      read_float(prefix + parts[p], {width}, &host_[l.bias + static_cast<std::size_t>(p) * static_cast<std::size_t>(width)]);
    return l;
  }

 private:
  Offset reserve(std::size_t count) {
    const Offset offset = host_.size();
    host_.resize(offset + round_up(count, k_align_elems));
    return offset;
  }

  Safetensors file_;
  std::vector<float> host_;
};

std::vector<float> pack_layout(const std::filesystem::path& checkpoint, Layout& out, Math math) {
  out.math = math;
  Packer pack(checkpoint);
  out.stem = pack.layer_conv("encoder.block.0", 64, 1, 7);
  int width = 64;
  constexpr int k_strides[5] = {2, 4, 4, 5, 5}, k_dilations[3] = {1, 3, 9};
  for (int b = 0; b < 5; ++b) {
    const std::string block = "encoder.block." + std::to_string(b + 1) + ".block.";
    out.blocks[b].stride = k_strides[b];
    for (int u = 0; u < 3; ++u) {
      const std::string unit = block + std::to_string(u) + ".block.";
      out.blocks[b].units[u] = {pack.tensor(unit + "0.alpha", {1, width, 1}),
                                pack.tensor(unit + "2.alpha", {1, width, 1}),
                                pack.layer_conv(unit + "1", width, width, 7),
                                pack.layer_conv(unit + "3", width, width, 1), k_dilations[u]};
    }
    out.blocks[b].alpha = pack.tensor(block + "3.alpha", {1, width, 1});
    out.blocks[b].down = pack.layer_conv(block + "4", 2 * width, width, 2 * k_strides[b]);
    width *= 2;
  }
  out.alpha = pack.tensor("encoder.block.6.alpha", {1, width, 1});
  out.last = pack.layer_conv("encoder.block.7", width, width, 3);
  out.norm1 = pack.norm("pre_block.norm1", width);
  out.norm3 = pack.norm("pre_block.norm3", width);
  out.qkv = pack.qkv("pre_block.attn", width);
  out.proj = pack.layer_linear("pre_block.proj", k_channels, width);
  out.attn_proj = pack.layer_linear("pre_block.attn.proj", k_channels, k_channels);
  out.norm2 = pack.norm("pre_block.norm2", k_channels);
  out.norm_mlp = pack.norm("pre_block.mlp.norm", k_channels);
  out.gate_up = pack.stack("pre_block.mlp.w0", "pre_block.mlp.w1", 2 * k_channels, k_channels);
  out.down = pack.layer_linear("pre_block.mlp.w2", k_channels, 2 * k_channels);
  out.mean_proj = pack.layer_conv("mean_proj", k_channels, k_channels, 1);
  out.latents_mean = pack.tensor("latents_mean", {k_channels});
  out.latents_std = pack.tensor("latents_std", {k_channels});
  out.weight_bytes = pack.host().size() * sizeof(float);
  return pack.take();
}

struct TransposeJob {
  std::size_t raw_off = 0;
  Offset dst_off = 0;
  int out = 0, in = 0, taps = 0;
  bool transposed = false;
};

struct ActTransform {
  Offset alpha = 0, inv_beta = 0;
  int ch = 0;
};

bool is_cancelled(const std::atomic<bool>* cancel) noexcept {
  return cancel && cancel->load(std::memory_order_acquire);
}

bool load_decoder_host_into(DecoderHostModel& out, const std::filesystem::path& checkpoint, Math math,
                            const std::atomic<bool>* cancel) {
  if (is_cancelled(cancel)) return false;
  static_cast<DecoderLayout&>(out) = measure_decoder_layout(math);
  out.pinned = Pinned::unpinned(out.weight_bytes);
  float* const dst_f32 = reinterpret_cast<float*>(out.pinned->data());

  const Safetensors st(checkpoint);

  struct RawCopy { std::size_t raw_off; ByteSource src; };
  std::vector<HostCopy> batch;
  std::vector<RawCopy> raw_batch;
  std::vector<float> raw_3d;
  std::vector<TransposeJob> transposes;
  std::vector<ActTransform> acts;

  auto flush = [&]() -> bool {
    if (is_cancelled(cancel)) return false;
    for (const RawCopy& r : raw_batch) batch.push_back({raw_3d.data() + r.raw_off, r.src});
    raw_batch.clear();
    if (!batch.empty()) {
      out.uploader.read_host_batch(batch);
      batch.clear();
    }
    for (const TransposeJob& j : transposes) {
      transpose_conv_3d(raw_3d.data() + j.raw_off, dst_f32 + j.dst_off, j.out, j.in, j.taps, j.transposed);
    }
    for (const ActTransform& a : acts) transform_anti_alias_act(dst_f32, a.alpha, a.inv_beta, a.ch);
    raw_3d.clear();
    transposes.clear();
    acts.clear();
    return !is_cancelled(cancel);
  };

  auto queue_conv = [&](const std::string& prefix, const Layer& layer, bool transposed) {
    const std::int64_t w_shape[3] = {transposed ? layer.in : layer.out, transposed ? layer.out : layer.in, layer.taps};
    if (!transposed && layer.taps == 1) {
      queue_or_convert(st, prefix + ".weight", w_shape, dst_f32 + layer.weight, batch);
    } else {
      const TensorView& v = expect_float(st, prefix + ".weight", w_shape);
      const std::size_t count = static_cast<std::size_t>(layer.out) * static_cast<std::size_t>(layer.in) *
                                static_cast<std::size_t>(layer.taps);
      const std::size_t off = raw_3d.size();
      raw_3d.resize(off + count);
      if (v.dtype == Dtype::f32) raw_batch.push_back({off, st.slice(v)});
      else read_into(st, prefix + ".weight", raw_3d.data() + off, count);
      transposes.push_back({off, layer.weight, layer.out, layer.in, layer.taps, transposed});
    }
    queue_or_convert(st, prefix + ".bias", {layer.out}, dst_f32 + layer.bias, batch);
  };

  auto queue_act = [&](const std::string& prefix, const AntiAliasAct& a, int ch) {
    queue_or_convert(st, prefix + ".act.alpha", {ch}, dst_f32 + a.alpha, batch);
    queue_or_convert(st, prefix + ".act.beta", {ch}, dst_f32 + a.inv_beta, batch);
    queue_or_convert(st, prefix + ".upsample.filter", {1, 1, 12}, dst_f32 + a.up_filter, batch);
    queue_or_convert(st, prefix + ".downsample.lowpass.filter", {1, 1, 12}, dst_f32 + a.down_filter, batch);
    acts.push_back({a.alpha, a.inv_beta, ch});
  };

  raw_3d.reserve(static_cast<std::size_t>(1024) * 2048 * 7);
  queue_conv("dec_in_proj", out.dec_in_proj, false);
  queue_conv("decoder.conv_pre", out.conv_pre, false);
  if (!flush()) return false;

  int ch = 1024;
  for (int i = 0; i < 7; ++i) {
    const int next_ch = ch / 2;
    std::size_t stage_3d_elems =
        static_cast<std::size_t>(next_ch) * static_cast<std::size_t>(ch) * static_cast<std::size_t>(k_up_kernels[i]);
    for (int j = 0; j < 3; ++j)
      stage_3d_elems += static_cast<std::size_t>(6) * static_cast<std::size_t>(next_ch) *
                        static_cast<std::size_t>(next_ch) * static_cast<std::size_t>(k_res_kernels[j]);
    raw_3d.reserve(stage_3d_elems);

    queue_conv("decoder.ups." + std::to_string(i) + ".0", out.stages[i].up, true);
    for (int j = 0; j < 3; ++j) {
      const std::string rb = "decoder.resblocks." + std::to_string(i * 3 + j);
      const AmpBlock& blk = out.stages[i].resblocks[j];
      for (int a = 0; a < 6; ++a) queue_act(rb + ".activations." + std::to_string(a), blk.acts[a], next_ch);
      for (int m = 0; m < 3; ++m) {
        queue_conv(rb + ".convs1." + std::to_string(m), blk.convs1[m], false);
        queue_conv(rb + ".convs2." + std::to_string(m), blk.convs2[m], false);
      }
    }
    if (!flush()) return false;
    ch = next_ch;
  }

  queue_act("decoder.activation_post", out.act_post, ch);
  queue_or_convert(st, "decoder.conv_post.weight", {1, ch, 7}, dst_f32 + out.conv_post_weight, batch);
  queue_or_convert(st, "latents_mean", {k_channels}, dst_f32 + out.latents_mean, batch);
  queue_or_convert(st, "latents_std", {k_channels}, dst_f32 + out.latents_std, batch);
  return flush();
}

std::unique_ptr<Pinned> pin_weights(const std::vector<float>& host, std::size_t bytes) {
  auto pinned = try_pin(bytes, os::host_pin_headroom_bytes());
  std::memcpy(pinned->data(), host.data(), bytes);
  return pinned;
}

}

DecoderLayout measure_decoder_layout(Math math) noexcept {
  DecoderLayout out{};
  out.math = math;
  std::size_t elems = 0;
  auto reserve = [&](std::size_t count) -> Offset {
    const Offset offset = elems;
    elems += round_up(count, k_align_elems);
    return offset;
  };
  auto conv = [&](int o, int i, int taps) -> Layer {
    const Offset w = reserve(static_cast<std::size_t>(o) * static_cast<std::size_t>(i) * static_cast<std::size_t>(taps));
    const Offset b = reserve(static_cast<std::size_t>(o));
    return {w, b, o, i, taps};
  };
  auto act = [&](int ch) -> AntiAliasAct {
    return {reserve(static_cast<std::size_t>(ch)), reserve(static_cast<std::size_t>(ch)), reserve(12), reserve(12)};
  };

  out.dec_in_proj = conv(2048, k_channels, 1);
  out.conv_pre = conv(1024, 2048, 7);
  int ch = 1024;
  for (int i = 0; i < 7; ++i) {
    const int next_ch = ch / 2;
    out.stages[i].stride = k_up_rates[i];
    out.stages[i].up = conv(next_ch, ch, k_up_kernels[i]);
    for (int j = 0; j < 3; ++j) {
      AmpBlock& blk = out.stages[i].resblocks[j];
      blk.kernel = k_res_kernels[j];
      for (int a = 0; a < 6; ++a) blk.acts[a] = act(next_ch);
      for (int m = 0; m < 3; ++m) {
        blk.convs1[m] = conv(next_ch, next_ch, k_res_kernels[j]);
        blk.convs2[m] = conv(next_ch, next_ch, k_res_kernels[j]);
      }
    }
    ch = next_ch;
  }
  out.act_post = act(ch);
  out.conv_post_weight = reserve(static_cast<std::size_t>(ch) * 7);
  out.latents_mean = reserve(static_cast<std::size_t>(k_channels));
  out.latents_std = reserve(static_cast<std::size_t>(k_channels));
  out.weight_bytes = elems * sizeof(float);
  return out;
}

std::size_t decode_weight_bytes() noexcept { return measure_decoder_layout().weight_bytes; }

Model::Model(const std::filesystem::path& checkpoint, Math math_mode) {
  const std::vector<float> host = pack_layout(checkpoint, *this, math_mode);
  device_arena_.resize(weight_bytes);
  gpu::Stream stream = gpu::Stream::create(true);
  CUDA_CHECK(cudaMemcpyAsync(device_arena_.at(0), host.data(), weight_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
}

std::unique_ptr<Model> Model::load(const std::filesystem::path& checkpoint, Math math_mode) {
  return std::unique_ptr<Model>(new Model(checkpoint, math_mode));
}

HostModel::HostModel(const std::filesystem::path& checkpoint, Math math_mode) {
  const std::vector<float> host = pack_layout(checkpoint, *this, math_mode);
  pinned = pin_weights(host, weight_bytes);
}

std::unique_ptr<HostModel> HostModel::load(const std::filesystem::path& checkpoint, Math math_mode) {
  return std::unique_ptr<HostModel>(new HostModel(checkpoint, math_mode));
}

std::unique_ptr<DecoderHostModel> DecoderHostModel::load(const std::filesystem::path& checkpoint, Math math_mode,
                                                         int threads, const std::atomic<bool>* cancel) {
  auto model =
      std::unique_ptr<DecoderHostModel>(new DecoderHostModel(threads > 0 ? threads : PinnedUploader::k_default_threads));
  if (!load_decoder_host_into(*model, checkpoint, math_mode, cancel)) return nullptr;
  return model;
}

}
