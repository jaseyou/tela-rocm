#include "models/h3/controlnet.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/perf.h"
#include "models/common/sampler.h"
#include "models/h3/dit_weights_internal.h"
#include "models/h3/kernels/dit_embed.h"
#include "nn/ctx.h"
#include "nn/linear.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::model {
namespace {

using bf16 = __nv_bfloat16;

constexpr std::string_view k_root = "control_";
constexpr int k_adaln_rows = 6 * modalities * hidden;
constexpr float k_sigma_slack = 1e-5f;

constexpr std::string_view k_required[] = {
    "control_proj_in.weight",           "control_blocks.0.adaln_proj.linear.weight",
    "control_blocks.0.after_proj.weight", "control_blocks.0.before_proj.weight",
    "control_blocks.0.attn.qkv_proj.weight", "control_blocks.0.attn.q_norm.weight",
    "control_blocks.0.mlp.fc1.weight",
};

struct LinearShape {
  std::string_view suffix;
  int rows, cols;
};
constexpr LinearShape k_block_linears[4] = {
    {"attn.qkv_proj", 3 * heads * head_dim, hidden},
    {"attn.out_proj", hidden, heads * head_dim},
    {"mlp.fc1", 2 * ffn, hidden},
    {"mlp.fc2", hidden, ffn},
};

std::string at_block(int n) { return "blocks." + std::to_string(n) + "."; }

std::string metadata_of(const Safetensors& file, const std::string& key) {
  const auto it = file.metadata().find(key);
  return it == file.metadata().end() ? std::string{} : it->second;
}

[[noreturn]] void reject(const std::filesystem::path& path, const std::string& why) {
  throw std::runtime_error("controlnet: " + parse::utf8_from_path(path) + ": " + why);
}

std::vector<int> read_layers(const Safetensors& file, const std::filesystem::path& path, int blocks) {
  std::vector<int> layers;
  const std::string places = metadata_of(file, "control_blocks_places");
  if (places.empty()) {
    for (int n = 0; n < blocks; ++n) layers.push_back(n * (block_count / blocks));
  } else {
    const nlohmann::json parsed = nlohmann::json::parse(places, nullptr, false);
    if (!parsed.is_array()) reject(path, "control_blocks_places is not a JSON array");
    for (const nlohmann::json& v : parsed) {
      if (!v.is_number_integer()) reject(path, "control_blocks_places holds a non-integer");
      const std::int64_t layer = v.get<std::int64_t>();
      if (layer < 0 || layer >= block_count)
        reject(path, std::format("control_blocks_places entry {} is outside [0, {})", layer, block_count));
      layers.push_back(static_cast<int>(layer));
    }
  }
  if (int(layers.size()) != blocks)
    reject(path, std::format("{} control blocks but {} injection layers", blocks, layers.size()));
  if (layers.front() != 0 || layers.back() >= block_count || std::adjacent_find(layers.begin(), layers.end(),
                                                                                  std::greater_equal<int>()) != layers.end())
    reject(path, std::format("injection layers must start at 0, strictly increase and stay below {}", block_count));
  return layers;
}

nn::Linear dense(const Model& model, const linear::Weight& w) {
  return {.w = w, .format = linear::Format::bf16, .path = model.profile.precision.linear};
}

const bf16* load_proj_in(const detail::Load& l, int in_channels) {
  const std::string name = std::string(k_root) + "proj_in.weight";
  const int cols = in_channels * patch * patch;
  std::vector<float> full(std::size_t(hidden) * cols);
  read_into(l.file, name, full.data(), full.size());
  std::vector<bf16> latent_cols(std::size_t(hidden) * video_in);
  for (int r = 0; r < hidden; ++r)
    for (int c = 0; c < video_in; ++c)
      latent_cols[std::size_t(r) * video_in + c] = __float2bfloat16(full[std::size_t(r) * cols + c]);
  void* to = l.alloc(latent_cols.size() * sizeof(bf16));
  detail::upload(l, to, latent_cols.data(), latent_cols.size() * sizeof(bf16));
  return static_cast<const bf16*>(to);
}

struct ConversionBytes {
  std::size_t stage = 0, values = 0;
};

ConversionBytes conversion_bytes(const detail::Load& l, linear::Format format, int blocks) {
  ConversionBytes out;
  for (int n = 0; n < blocks; ++n) {
    for (const LinearShape& s : k_block_linears) {
      const linear::Format stored =
          detail::check_linear(l, {"diffusion_model." + at_block(n) + std::string(s.suffix), s.rows, s.cols});
      if (stored == format) continue;
      out.stage = std::max(out.stage, linear::weight_bytes(stored, s.rows, s.cols));
      out.values = std::max(out.values, std::size_t(s.rows) * s.cols * sizeof(float));
    }
  }
  return out;
}

ControlBlock load_block(const detail::Load& l, linear::Format format, int n, int layer) {
  ControlBlock cb;
  cb.inject_layer = layer;
  detail::load_block_header(l, n, cb.base);
  linear::Weight* slots[4] = {&cb.base.qkv, &cb.base.out, &cb.base.fc1, &cb.base.fc2};
  for (int j = 0; j < 4; ++j) {
    const LinearShape& s = k_block_linears[j];
    *slots[j] = detail::load_linear(l, {"diffusion_model." + at_block(n) + std::string(s.suffix), s.rows, s.cols}, format);
  }
  cb.after_proj = detail::load_linear(l, {"diffusion_model." + at_block(n) + "after_proj", hidden, hidden},
                                      linear::Format::bf16);
  cb.after_bias = detail::upload<float>(l, at_block(n) + "after_proj.bias", {hidden});
  return cb;
}

}

namespace controlnet {

ControlHeader probe(const Safetensors& file, const std::filesystem::path& path) {
  for (const std::string_view key : k_required)
    if (!file.has(key)) reject(path, "not a MiniMax-H3 Fun ControlNet-Union checkpoint (missing " + std::string(key) + ")");
  ControlHeader header;
  while (file.has(std::format("control_blocks.{}.after_proj.weight", header.blocks))) ++header.blocks;
  if (header.blocks > max_control_blocks)
    reject(path, std::format("{} control blocks, at most {} are supported", header.blocks, max_control_blocks));
  header.injection_layers = read_layers(file, path, header.blocks);

  const TensorView& proj = file.at("control_proj_in.weight");
  if (proj.shape.size() != 2 || proj.shape[0] != hidden || proj.shape[1] % (patch * patch) != 0 ||
      proj.shape[1] / (patch * patch) < latent_channels)
    reject(path, std::format("control_proj_in.weight must be [{}, channels * 4] with channels >= {}", hidden,
                             latent_channels));
  header.in_channels = int(proj.shape[1] / (patch * patch));

  const TensorView& adaln = file.at("control_blocks.0.adaln_proj.linear.weight");
  const std::string adaln_form = metadata_of(file, "minimax_h3_fun_controlnet");
  if (adaln.shape.size() != 2 || adaln.shape[0] != k_adaln_rows || adaln.shape[1] != curve_dim ||
      (!adaln_form.empty() && adaln_form != "adaln_basis"))
    reject(path, std::format("control AdaLN is [{}, {}] ({}); tela runs the pruned adaln_basis form [{}, {}] that "
                             "pairs with the DiT's adaln_t_table. Use the Comfy-Org *_pruned_* ControlNet files.",
                             adaln.shape.empty() ? 0 : adaln.shape[0], adaln.shape.size() < 2 ? 0 : adaln.shape[1],
                             adaln_form.empty() ? "no metadata" : adaln_form, k_adaln_rows, curve_dim));
  header.inpaint_post_norm = metadata_of(file, "inpaint_masked_pixel_mode") == "post_norm";
  return header;
}

std::size_t estimate_bytes(const std::filesystem::path& path, linear::Format format) {
  const Safetensors file(path);
  const ControlHeader header = probe(file, path);
  std::size_t per_block = detail::block_header_bytes() +
                          round_up(linear::weight_bytes(linear::Format::bf16, hidden, hidden), std::size_t(256)) +
                          round_up(std::size_t(hidden) * sizeof(float), std::size_t(256));
  for (const LinearShape& s : k_block_linears)
    per_block += round_up(linear::weight_bytes(format, s.rows, s.cols), std::size_t(256));
  const std::size_t shared =
      round_up(linear::weight_bytes(linear::Format::bf16, hidden, hidden), std::size_t(256)) +
      round_up(std::size_t(hidden) * video_in * sizeof(bf16), std::size_t(256)) +
      2 * round_up(std::size_t(hidden) * sizeof(float), std::size_t(256));
  return std::size_t(header.blocks) * per_block + shared;
}

bool needs_conversion(const std::filesystem::path& path, linear::Format format) {
  const Safetensors file(path);
  const linear::Format stored =
      file.at("control_blocks.0.mlp.fc1.weight").dtype == Dtype::i8 ? linear::Format::int8 : linear::Format::bf16;
  return stored != format;
}

std::unique_ptr<ControlNet> load(const std::filesystem::path& path, linear::Format format, cudaStream_t stream,
                                 const std::filesystem::path& spill_dir) {
  if (format != linear::Format::int8 && format != linear::Format::bf16)
    throw std::runtime_error("controlnet: control blocks run --quant dit=int8 or dit=bf16; the DiT runs another format");
  const Safetensors file(path);
  auto net = std::make_unique<ControlNet>();
  net->heap.set_spill_dir(spill_dir);
  net->path = path, net->format = format, net->header = probe(file, path);
  net->block_at_layer.fill(-1);

  const lora::Stack stack;
  std::optional<Safetensors> overlay;
  detail::Load l = detail::make_load(path, file, stack, net->heap, stream, {}, overlay);
  l.root = k_root;
  Heap scratch;
  if (const ConversionBytes bytes = conversion_bytes(l, format, net->header.blocks); bytes.values > 0) {
    l.stage = scratch.alloc(bytes.stage);
    l.values = static_cast<float*>(scratch.alloc(bytes.values));
  }
  for (int n = 0; n < net->header.blocks; ++n) {
    net->blocks.push_back(load_block(l, format, n, net->header.injection_layers[std::size_t(n)]));
    net->block_at_layer[std::size_t(net->blocks.back().inject_layer)] = n;
  }
  net->before_proj = detail::load_linear(l, {"diffusion_model." + at_block(0) + "before_proj", hidden, hidden},
                                         linear::Format::bf16);
  net->before_bias = detail::upload<float>(l, at_block(0) + "before_proj.bias", {hidden});
  l.root = "";
  net->proj_in = load_proj_in(l, net->header.in_channels);
  net->proj_in_bias = detail::upload<float>(l, std::string(k_root) + "proj_in.bias", {hidden});
  gpu::sync_setup(stream);
  log("controlnet", std::format("loaded {} blocks={} in_channels={} post_norm={} format={} vram_mib={:.0f}",
                                parse::utf8_from_path(path.filename()), net->header.blocks, net->header.in_channels,
                                net->header.inpaint_post_norm ? "on" : "off",
                                format == linear::Format::int8 ? "int8" : "bf16",
                                double(net->heap.mapped()) / (1024.0 * 1024.0)));
  return net;
}

bool is_on(const Request& request, float sigma) noexcept {
  if (request.control_latent.empty() || request.control.strength == 0.f) return false;
  const float hi = shift_sigma(1.f - request.control.start, 1.f, request.shift_video);
  const float lo = shift_sigma(1.f - request.control.end, 1.f, request.shift_video);
  return sigma >= lo - k_sigma_slack && sigma <= hi + k_sigma_slack;
}

bool receives_skip(layout::Kind kind) noexcept {
  return kind != layout::Kind::audio && kind != layout::Kind::cond_audio && kind != layout::Kind::ref_audio;
}

std::size_t scratch_bytes(const Model& model, int rows) {
  nn::Ctx c = nn::Ctx::measure();
  const linear::Weight w{.rows = hidden, .cols = hidden};
  dense(model, w).forward(c, {nullptr, rows, hidden}, {nullptr, rows, hidden});
  return c.total_bytes();
}

std::size_t mapped_bytes(const Model& model) noexcept { return model.controlnet ? model.controlnet->heap.mapped() : 0; }

std::size_t used_bytes(const Model& model) noexcept { return model.controlnet ? model.controlnet->heap.used() : 0; }

std::size_t buffer_bytes(int rows, std::size_t video_floats) noexcept {
  return std::size_t(rows) * hidden * sizeof(bf16) + video_floats * sizeof(float);
}

void prepare(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  if (request.control_latent.empty()) return;
  if (!model.controlnet) throw std::runtime_error("controlnet: the request carries a control latent but no --controlnet is loaded");
  if (!model.weights.has_audio)
    throw std::runtime_error("controlnet: Fun ControlNet-Union is a video model; the loaded checkpoint is image-only");
  if (model.weights.adaln_unpruned)
    throw std::runtime_error(
        "controlnet: --controlnet requires a pruned H3 checkpoint whose adaln_t_table matches the ControlNet's "
        "adaln_basis; use a pruned checkpoint or convert via `tela quantize`");
  if (request.control_latent.size() != request.video.size())
    throw std::runtime_error(std::format("controlnet: control latent has {} values, the video latent {}",
                                         request.control_latent.size(), request.video.size()));
  engine::validate_control_schedule(request.control);
  const bool any_cache = attention.step_cache != plan::StepCache::off || attention.reuse_blocks > 0 ||
                         plan::ref_cache_active(attention, request.layout.plan);
  if (any_cache)
    throw std::runtime_error("controlnet: step caches, block reuse and --ref-cache are not supported with a ControlNet; "
                             "pass --step-cache off --reuse off --ref-cache off");
  if (model.ref_lora) throw std::runtime_error("controlnet: the CodecOPSD :ref LoRA is not supported with a ControlNet");
  if (model.hessian_capture) throw std::runtime_error("controlnet: --capture-hessians is not supported with a ControlNet");
  if (attention.variant == plan::Variant::spark)
    perf::state().note("controlnet_dense_attention", "spark_plan_keyed_per_dit_block: control blocks run dense");
  if (model.controlnet->heap.is_parked()) model.controlnet->heap.restore(stream);
}

void begin(Model& model, const Request& request, const layout::Layout& layout, cudaStream_t stream) {
  const ControlNet& net = *model.controlnet;
  Buffers& b = model.buffers;
  const int rows = layout.rows;
  CUDA_CHECK(cudaMemcpyAsync(b.control_c, b.h, std::size_t(rows) * hidden * sizeof(bf16), cudaMemcpyDeviceToDevice,
                             stream));
  embed::patchify(b.control_latent, request.video_t, request.video_h, request.video_w, b.video_rows, stream);
  for (const layout::Segment& s : layout.segments) {
    bf16* to = b.control_c + std::size_t(layout.engine_row[std::size_t(s.begin)]) * hidden;
    if (s.kind == layout::Kind::video)
      embed::project(b.video_rows, s.end - s.begin, video_in, net.proj_in, net.proj_in_bias, to, stream);
    else if (s.kind == layout::Kind::cond || s.kind == layout::Kind::ref_img)
      embed::broadcast(net.proj_in_bias, s.end - s.begin, to, stream);
  }
  nn::Ctx c = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream);
  dense(model, net.before_proj).forward(c, {b.control_c, rows, hidden}, {b.attn, rows, hidden});
  embed::add_control_skip(b.attn, net.before_bias, 1.f, b.h, rows, b.control_c, stream);
}

void inject(Model& model, const Request& request, int block, const plan::Position& at, const Modulation& mod,
            const layout::Layout& layout, cudaStream_t stream) {
  const ControlNet& net = *model.controlnet;
  const int n = net.block_at_layer[std::size_t(block)];
  if (n < 0) return;
  Buffers& b = model.buffers;
  const ControlBlock& cb = net.blocks[std::size_t(n)];
  const plan::Position control_at{.step = at.step, .steps = at.steps, .block = block_count + n, .blocks = block_count,
                                  .layout = at.layout};
  run_block(model, cb.base, control_at, mod, plan::Settings{}, b.control_c, stream, &layout);
  nn::Ctx c = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream);
  dense(model, cb.after_proj).forward(c, {b.control_c, layout.rows, hidden}, {b.attn, layout.rows, hidden});
  for (const layout::Segment& s : layout.segments) {
    if (!receives_skip(s.kind)) continue;
    const std::size_t offset = std::size_t(layout.engine_row[std::size_t(s.begin)]) * hidden;
    embed::add_control_skip(b.attn + offset, cb.after_bias, request.control.strength, b.h + offset, s.end - s.begin,
                            b.h + offset, stream);
  }
}

}

}
