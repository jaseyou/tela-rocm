#include "check.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/common/quantize.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/lora_policy.h"
#include "models/ideogram4/options.h"
#include "models/ideogram4/pipeline.h"
#include "models/ideogram4/snapback.h"
#include "models/qwen3vl/qwen3vl.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::models::ideogram4;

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
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs) {
    views.emplace_back(b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()});
  }
  write_safetensors(path, views);
}

TensorBuf dummy(std::string name, Dtype dt, std::vector<std::int64_t> shape) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  const std::size_t esz = (dt == Dtype::f32) ? 4 : ((dt == Dtype::f16 || dt == Dtype::bf16) ? 2 : 1);
  return {std::move(name), dt, std::move(shape), std::vector<std::byte>(n * esz, std::byte{0})};
}

TensorBuf u8_str(std::string name, std::string_view s) {
  std::vector<std::byte> b(s.size());
  std::memcpy(b.data(), s.data(), s.size());
  return {std::move(name), Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(b)};
}

std::vector<TensorBuf> make_synthetic_ideogram4(const std::string& pfx, int num_layers, int emb_dim, int head_dim,
                                                int intermediate, int adaln_dim, int llm_dim, bool is_i8,
                                                bool diffusers_attn, bool has_ref) {
  std::vector<TensorBuf> t;
  const std::string cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
  auto add_bf16_lin = [&](const std::string& stem, int r, int c) {
    t.push_back(dummy(stem + ".weight", Dtype::bf16, {r, c}));
    t.push_back(dummy(stem + ".bias", Dtype::bf16, {r}));
  };
  auto add_blk_lin = [&](const std::string& stem, int r, int c, bool bias) {
    if (is_i8) {
      t.push_back(dummy(stem + ".weight", Dtype::i8, {r, c}));
      t.push_back(dummy(stem + ".weight_scale", Dtype::f32, {r, 1}));
      t.push_back(u8_str(stem + ".comfy_quant", cq));
    } else {
      t.push_back(dummy(stem + ".weight", Dtype::bf16, {r, c}));
    }
    if (bias) t.push_back(dummy(stem + ".bias", Dtype::bf16, {r}));
  };

  t.push_back(dummy(pfx + "embed_image_indicator.weight", Dtype::bf16, {2, emb_dim}));
  t.push_back(dummy(pfx + "reference_latent_indicator.weight", Dtype::bf16, {2, emb_dim}));
  t.push_back(dummy(pfx + "llm_cond_norm.weight", Dtype::bf16, {llm_dim}));
  add_bf16_lin(pfx + "input_proj", emb_dim, 128);
  if (has_ref) add_bf16_lin(pfx + "ref_latent_proj", emb_dim, 512);
  add_bf16_lin(pfx + "llm_cond_proj", emb_dim, llm_dim);
  add_bf16_lin(pfx + "t_embedding.mlp_in", emb_dim, emb_dim);
  add_bf16_lin(pfx + "t_embedding.mlp_out", emb_dim, emb_dim);
  add_bf16_lin(pfx + "adaln_proj", adaln_dim, emb_dim);
  add_bf16_lin(pfx + "final_layer.adaln_modulation", emb_dim, adaln_dim);
  add_bf16_lin(pfx + "final_layer.linear", 128, emb_dim);

  for (int i = 0; i < num_layers; ++i) {
    const std::string bp = pfx + "layers." + std::to_string(i) + ".";
    t.push_back(dummy(bp + "attention_norm1.weight", Dtype::bf16, {emb_dim}));
    t.push_back(dummy(bp + "attention_norm2.weight", Dtype::bf16, {emb_dim}));
    t.push_back(dummy(bp + "ffn_norm1.weight", Dtype::bf16, {emb_dim}));
    t.push_back(dummy(bp + "ffn_norm2.weight", Dtype::bf16, {emb_dim}));
    t.push_back(dummy(bp + "attention.norm_q.weight", Dtype::bf16, {head_dim}));
    t.push_back(dummy(bp + "attention.norm_k.weight", Dtype::bf16, {head_dim}));
    add_blk_lin(bp + "adaln_modulation", 4 * emb_dim, adaln_dim, true);
    if (diffusers_attn) {
      add_blk_lin(bp + "attention.to_q", emb_dim, emb_dim, false);
      add_blk_lin(bp + "attention.to_k", emb_dim, emb_dim, false);
      add_blk_lin(bp + "attention.to_v", emb_dim, emb_dim, false);
      add_blk_lin(bp + "attention.to_out.0", emb_dim, emb_dim, false);
    } else {
      add_blk_lin(bp + "attention.qkv", 3 * emb_dim, emb_dim, false);
      add_blk_lin(bp + "attention.o", emb_dim, emb_dim, false);
    }
    add_blk_lin(bp + "feed_forward.w1", intermediate, emb_dim, false);
    add_blk_lin(bp + "feed_forward.w2", emb_dim, intermediate, false);
    add_blk_lin(bp + "feed_forward.w3", intermediate, emb_dim, false);
  }
  return t;
}

void test_probe_and_options() {
  TempDir td("ideogram4_probe");

  {
    const fs::path p = td.dir / "comfy_i8.safetensors";
    write_pack(p, make_synthetic_ideogram4("", 2, 512, 256, 768, 256, 512, true, false, true));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "comfy i8 should probe");
    require(arch->num_layers == 2 && arch->emb_dim == 512 && arch->num_heads == 2, "arch dims");
    require(arch->intermediate_size == 768 && arch->adaln_dim == 256, "mlp/adaln dims");
    require(arch->ckpt_format == linear::Format::int8, "int8 detected");
    require(!arch->split_qkv && arch->has_ref_cond, "fused + ref");

    const auto ms = probe_model_spec(st);
    require(ms.has_value(), "model spec");
    require(std::string_view(ms->family) == "ideogram4", "family name");
    require(ms->spatial_multiple == 16 && ms->latent_channels == 32 && ms->supports_image && !ms->supports_video,
            "model spec fields");
  }

  {
    const fs::path p = td.dir / "diffusers_bf16.safetensors";
    write_pack(p, make_synthetic_ideogram4("model.diffusion_model.", 3, 512, 256, 512, 256, 512, false, true, false));
    const Safetensors st(p);
    const auto arch = probe_arch(st);
    require(arch.has_value(), "diffusers bf16 should probe");
    require(arch->prefix == "model.diffusion_model.", "prefix");
    require(arch->num_layers == 3 && arch->split_qkv && !arch->has_ref_cond, "diffusers no-ref");
    require(arch->ckpt_format == linear::Format::bf16, "bf16 detected");
  }

  {
    const fs::path p = td.dir / "non_ideogram.safetensors";
    write_pack(p, {dummy("some_other.weight", Dtype::bf16, {16, 16})});
    const Safetensors st(p);
    require(!probe_arch(st).has_value(), "non-ideogram must not probe");
  }

  const auto defs = option_defs();
  bool saw_vae = false, saw_snapback = false;
  for (const auto& d : defs) {
    if (d.key == "vae") {
      saw_vae = true;
      require(d.http == engine::HttpPolicy::deny && d.kind == engine::OptionKind::model_asset, "vae policy");
    } else if (d.key == "snapback") {
      saw_snapback = true;
      require(d.http == engine::HttpPolicy::allow && d.kind == engine::OptionKind::flag, "snapback policy");
    }
  }
  require(saw_vae && saw_snapback, "option defs present");

  {
    engine::Options o{};
    o.has_explicit_cfg = true;
    o.cfg_scale = 4.0f;
    require(!error_of([&] { validate(o); }).empty(), "cfg > 1 must reject");
  }
  {
    engine::Options o{};
    o.prompt_neg = "blurry";
    require(!error_of([&] { validate(o); }).empty(), "prompt-neg must reject");
  }
  {
    engine::Options o{};
    o.has_explicit_sampler = true;
    o.sampler_name = "dpmpp_2m";
    require(!error_of([&] { validate(o); }).empty(), "non-euler sampler must reject");
  }
  {
    engine::Options o{};
    o.overrides.weights = linear::Format::int4;
    require(!error_of([&] { validate(o); }).empty(), "dit=int4 must reject in phase 1");
  }
}

void test_schedule_and_sinusoidal() {
  require(std::isfinite(ndtri(0.5)) && std::abs(ndtri(0.5)) < 1e-12, "ndtri(0.5) == 0");
  require(std::abs(ndtri(0.8413447460685429) - 1.0) < 1e-9, "ndtri(Phi(1)) == 1");
  require(std::abs(ndtri(0.15865525393145707) + 1.0) < 1e-9, "ndtri(Phi(-1)) == -1");
  require(std::abs(ndtri(1e-6) + 4.753424308822899) < 1e-6, "ndtri tail");

  const auto ts = logit_normal_schedule(1024, 1024, 12);
  require(ts.size() == 13, "12 steps -> 13 timestamps");
  const float t_max_exp = static_cast<float>(1.0 / (1.0 + std::exp(-7.5)));
  const float t_min_exp = static_cast<float>(1.0 / (1.0 + std::exp(9.0)));
  require(std::abs(ts.front() - t_max_exp) < 1e-6f, "ts[0] == t_max");
  require(std::abs(ts.back() - t_min_exp) < 1e-6f, "ts[12] == t_min");
  for (std::size_t i = 0; i + 1 < ts.size(); ++i) {
    require(ts[i] > ts[i + 1], "strictly decreasing schedule");
  }

  const float t_sample[2] = {0.123456789f, 0.87654321f};
  const auto emb = build_sinusoidal_embeddings(t_sample, 64);
  require(emb.size() == 128, "sinusoidal shape");
  const float t0_bf16 = bf16_round_f32(t_sample[0]);
  require(std::abs(__bfloat162float(emb[0]) - std::sin(1e4f * t0_bf16)) < 2e-2f, "bf16 t rounding sin");
  require(std::abs(__bfloat162float(emb[32]) - std::cos(1e4f * t0_bf16)) < 2e-2f, "bf16 t rounding cos");

  const std::string t2i = format_prompt("hello", false);
  const std::string i2i = format_prompt("hello", true);
  require(t2i.find("<|im_start|>assistant\n") != std::string::npos, "t2i generation prompt");
  require(i2i.find("<|im_start|>assistant\n") == std::string::npos, "i2i omits generation prompt");
}

void test_lora_policy() {
  ArchConfig arch{};
  arch.emb_dim = 2048;
  arch.intermediate_size = 6144;
  const lora::KeyPolicy pol = lora_policy(arch);

  const auto q = pol.alias(pol.ctx, "transformer.layers.5.attention.to_q");
  const auto k = pol.alias(pol.ctx, "lora_unet_layers_5_attention_to_k");
  const auto v = pol.alias(pol.ctx, "lycoris_layers_5_attention_to_v");
  const auto o = pol.alias(pol.ctx, "layers.5.attention.to_out.0");
  const auto w1 = pol.alias(pol.ctx, "layers.5.feed_forward.w1");
  const auto w3 = pol.alias(pol.ctx, "layers.5.feed_forward.w3");

  require(q && q->target_key == "layers.5.attention.qkv" && q->row_offset == 0, "to_q alias");
  require(k && k->target_key == "layers.5.attention.qkv" && k->row_offset == 2048, "to_k dynamic offset");
  require(v && v->target_key == "layers.5.attention.qkv" && v->row_offset == 4096, "to_v dynamic offset");
  require(o && o->target_key == "layers.5.attention.o" && o->row_offset == 0, "to_out.0 alias");
  require(w1 && w1->target_key == "layers.5.feed_forward.w13" && w1->row_offset == 0, "w1 alias");
  require(w3 && w3->target_key == "layers.5.feed_forward.w13" && w3->row_offset == 6144, "w3 dynamic offset");

  const auto qs = pol.alias(pol.ctx, "transformer.layers.18.attention.qkv.q_slice");
  const auto ks = pol.alias(pol.ctx, "lycoris_layers_18_attention_qkv_k_slice");
  const auto vs = pol.alias(pol.ctx, "transformer.layers.18.attention.qkv.v_slice");
  const auto vsu = pol.alias(pol.ctx, "lora_unet_layers_18_attention_qkv_v_slice");
  require(qs && qs->target_key == "layers.18.attention.qkv" && qs->row_offset == 0, "qkv.q_slice alias");
  require(ks && ks->target_key == "layers.18.attention.qkv" && ks->row_offset == 2048, "qkv.k_slice dynamic offset");
  require(vs && vs->target_key == "layers.18.attention.qkv" && vs->row_offset == 4096, "qkv.v_slice dynamic offset");
  require(vsu && vsu->target_key == "layers.18.attention.qkv" && vsu->row_offset == 4096, "underscore qkv_v_slice alias");
}

void test_lora_preciselock_layout() {
  TempDir td("ideogram4_preciselock");
  const fs::path lp = td.dir / "preciselock_skillbank.safetensors";
  write_pack(lp, {
      dummy("transformer.layers.18.attention.qkv.v_slice.lora_A", Dtype::bf16, {16, 256}),
      dummy("transformer.layers.18.attention.qkv.v_slice.lora_B", Dtype::bf16, {256, 16}),
      dummy("transformer.layers.20.attention.o.lora_A", Dtype::bf16, {8, 256}),
      dummy("transformer.layers.20.attention.o.lora_B", Dtype::bf16, {256, 8}),
      dummy("transformer.layers.20.feed_forward.w2.lora_A", Dtype::bf16, {8, 512}),
      dummy("transformer.layers.20.feed_forward.w2.lora_B", Dtype::bf16, {256, 8}),
  });
  ArchConfig small{};
  small.emb_dim = 256;
  small.intermediate_size = 512;
  const std::vector<lora::Linear> lins = {
      {"layers.18.attention.qkv", 3 * 256, 256, 3 * 256, lora::BranchKind::kernel, false},
      {"layers.20.attention.o", 256, 256, 256, lora::BranchKind::kernel, false},
      {"layers.20.feed_forward.w2", 256, 512, 256, lora::BranchKind::kernel, false},
  };
  for (lora::Apply apply : {lora::Apply::fold, lora::Apply::branch}) {
    const lora::Stack stack = lora::open(std::array{lora::File{lp, 0.75f, apply}}, lins, lora_policy(small));
    require(stack.stats.size() == 1 && stack.stats[0].matched_adapters == 3 && stack.stats[0].skipped_tensors == 0,
            "preciselock skillbank matches 3/3 with 0 skipped");
    const auto qkv = lora::read_host(stack, apply, "layers.18.attention.qkv");
    const auto ao = lora::read_host(stack, apply, "layers.20.attention.o");
    const auto w2 = lora::read_host(stack, apply, "layers.20.feed_forward.w2");
    require(qkv.items.size() == 1 && qkv.items[0].row_offset == 512 && qkv.items[0].out_rows == 256 &&
                qkv.items[0].lora.rank == 16 && std::abs(qkv.items[0].scale - 0.75f) < 1e-6f,
            "v_slice row_offset and default alpha=rank");
    require(ao.items.size() == 1 && ao.items[0].row_offset == 0 && ao.items[0].lora.rank == 8 &&
                std::abs(ao.items[0].scale - 0.75f) < 1e-6f,
            "attention.o bare lora_A/B");
    require(w2.items.size() == 1 && w2.items[0].row_offset == 0 && w2.items[0].lora.rank == 8 &&
                std::abs(w2.items[0].scale - 0.75f) < 1e-6f,
            "feed_forward.w2 bare lora_A/B");
  }
}

void test_snapback_and_bicubic() {
  constexpr int W = 96;
  constexpr int H = 96;
  std::vector<std::uint8_t> ref(static_cast<std::size_t>(W) * H * 3u);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 3u;
      ref[idx + 0] = static_cast<std::uint8_t>(40 + (x * 160) / W);
      ref[idx + 1] = static_cast<std::uint8_t>(60 + (y * 140) / H);
      ref[idx + 2] = 120;
    }
  }

  std::vector<std::uint8_t> tiny_diff = ref;
  for (std::size_t i = 0; i < tiny_diff.size(); i += 3) {
    tiny_diff[i] = static_cast<std::uint8_t>(std::min(255, int(tiny_diff[i]) + 2));
  }
  const auto unchanged = apply_snapback(tiny_diff.data(), ref.data(), W, H);
  require(unchanged == ref, "all-false core must short-circuit to ref verbatim");

  std::vector<std::uint8_t> edited = ref;
  for (int y = 36; y < 60; ++y) {
    for (int x = 36; x < 60; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 3u;
      edited[idx + 0] = 240;
      edited[idx + 1] = 30;
      edited[idx + 2] = 30;
    }
  }
  const auto snapped = apply_snapback(edited.data(), ref.data(), W, H);
  require(snapped[0] == ref[0] && snapped[1] == ref[1] && snapped[2] == ref[2], "far corner restored from ref");
  const std::size_t center = (static_cast<std::size_t>(48) * W + 48) * 3u;
  require(snapped[center + 0] > 180 && snapped[center + 1] < 80, "edited center preserved");

  const auto same = resize_rgb_bicubic(ref.data(), W, H, W, H);
  require(same == ref, "bicubic identity copy");
  const auto down = resize_rgb_bicubic(ref.data(), W, H, 48, 48);
  require(down.size() == 48u * 48u * 3u, "bicubic downsize");

  SnapbackParams zero_feather{};
  zero_feather.feather = 0.0f;
  zero_feather.shade_match = true;
  const auto snapped_zf = apply_snapback(edited.data(), ref.data(), W, H, zero_feather);
  require(snapped_zf[0] == ref[0] && snapped_zf[center + 0] > 180, "zero-feather shade_match preserves edit and bg");

  const auto [sw, sh] = snap_reference_size(6000, 4000);
  require(sw % k_ref_spatial_multiple == 0 && sh % k_ref_spatial_multiple == 0, "oversized ref snaps to multiple of 32");
  require(std::int64_t(sw) * sh <= k_max_image_pixels, "oversized >16.7MP ref auto-downscales within pixel cap");

  ArchConfig bad_adaln{};
  bad_adaln.adaln_dim = 384;
  Options int8_opts{};
  int8_opts.dit_quant = linear::Format::int8;
  bool threw_adaln = false;
  try {
    (void)resolve_weight_format(bad_adaln, int8_opts);
  } catch (const parse::ValidationError&) {
    threw_adaln = true;
  }
  require(threw_adaln, "INT8 rejects adaln_dim not divisible by 256");
}

void test_convrot_and_embed_dequant() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  constexpr int N = 512;
  std::vector<float> orig(N);
  for (float& v : orig) v = dist(rng);

  std::vector<float> rot = orig;
  quant::convrot_256_inplace(rot.data(), N);
  bool changed = false;
  for (int i = 0; i < N; ++i) {
    if (std::abs(rot[static_cast<std::size_t>(i)] - orig[static_cast<std::size_t>(i)]) > 0.1f) changed = true;
  }
  require(changed, "convrot_256_inplace must transform vector");

  std::vector<float> inv = rot;
  quant::convrot_256_inplace(inv.data(), N);
  float max_err = 0.0f;
  for (int i = 0; i < N; ++i) {
    max_err = std::max(max_err, std::abs(inv[static_cast<std::size_t>(i)] - orig[static_cast<std::size_t>(i)]));
  }
  require(max_err < 1e-5f, "convrot_256_inplace must be exact self-inverse");

  float amax = 0.0f;
  for (float v : rot) amax = std::max(amax, std::abs(v));
  const float scale = amax / 127.0f;
  std::vector<std::int8_t> codes(N);
  for (int i = 0; i < N; ++i) {
    const int q = static_cast<int>(std::lrint(rot[static_cast<std::size_t>(i)] / scale));
    codes[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(std::clamp(q, -127, 127));
  }
  std::vector<__nv_bfloat16> decoded(N);
  text_encoder::detail::dequant_embed_int8(codes.data(), scale, decoded.data(), N, true);
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (int i = 0; i < N; ++i) {
    const double a = orig[static_cast<std::size_t>(i)];
    const double b = __bfloat162float(decoded[static_cast<std::size_t>(i)]);
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  require(cos_sim > 0.999, "convrot embed_tokens dequant round-trip cosine > 0.999");
}

}

int main() {
  test_probe_and_options();
  test_schedule_and_sinusoidal();
  test_lora_policy();
  test_lora_preciselock_layout();
  test_snapback_and_bicubic();
  test_convrot_and_embed_dequant();
  return 0;
}
