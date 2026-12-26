#include "common/test_support.h"

#include "models/qwen_image21/config.h"
#include "models/qwen_image21/lora_policy.h"
#include "models/qwen_image21/options.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

using check::require;
using namespace tela::models::qwen_image21;

void test_schedules() {
  // 1. Turbo 8 步固定时间表
  const auto turbo = build_sigmas(8, 1024, 1024, true);
  require(turbo.size() == 9, "turbo 8-step sigma count");
  require(std::fabs(turbo[0] - 1.0f) < 1e-6f, "turbo sigma[0]");
  require(std::fabs(turbo[1] - 0.978453f) < 1e-6f, "turbo sigma[1]");
  require(std::fabs(turbo[7] - 0.414568f) < 1e-6f, "turbo sigma[7]");
  require(turbo[8] == 0.0f, "turbo sigma[8]");

  // 2. Base 40 步 1024x1024 动态 Flux shift
  const auto base = build_sigmas(40, 1024, 1024, false);
  require(base.size() == 41, "base 40-step sigma count");
  require(std::fabs(base[0] - 1.0f) < 1e-5f, "base sigma[0] == 1.0");
  require(base[40] == 0.0f, "base sigma[40] == 0.0");
  for (std::size_t i = 0; i + 1 < base.size(); ++i) {
    require(base[i] > base[i + 1], "base sigmas strictly decreasing");
  }
  // 2048x2048 比 1024x1024 有更大 shift，中间 sigma 应更高
  const auto base_2k = build_sigmas(40, 2048, 2048, false);
  require(base_2k[20] > base[20], "2k dynamic shift > 1k shift");
}

void test_lora_aliases() {
  ArchConfig arch{};
  arch.inner_dim = 4096;
  arch.mlp_hidden = 12288;

  const auto q = lora_alias(arch, "transformer.transformer_blocks.3.attn.to_q");
  require(q.has_value() && q->target_key == "transformer_blocks.3.attn.qkv" && q->row_offset == 0, "to_q alias");

  const auto k = lora_alias(arch, "transformer.transformer_blocks.3.attn.to_k");
  require(k.has_value() && k->target_key == "transformer_blocks.3.attn.qkv" && k->row_offset == 4096, "to_k alias");

  const auto v = lora_alias(arch, "transformer.transformer_blocks.3.attn.to_v");
  require(v.has_value() && v->target_key == "transformer_blocks.3.attn.qkv" && v->row_offset == 8192, "to_v alias");

  const auto o = lora_alias(arch, "transformer.transformer_blocks.3.attn.to_out.0");
  require(o.has_value() && o->target_key == "transformer_blocks.3.attn.to_out.0" && o->row_offset == 0, "to_out alias");

  const auto gl = lora_alias(arch, "transformer_blocks.0.img_mlp.gate_layer");
  require(gl.has_value() && gl->target_key == "transformer_blocks.0.img_mlp.gate_up" && gl->row_offset == 0,
          "gate_layer alias");

  const auto pr = lora_alias(arch, "transformer_blocks.0.img_mlp.proj");
  require(pr.has_value() && pr->target_key == "transformer_blocks.0.img_mlp.gate_up" && pr->row_offset == 12288,
          "proj alias");
}

void test_ref_resize() {
  const auto [w1, h1] = compute_ref_size(1920, 1080, 1024);
  require((w1 % 32) == 0 && (h1 % 32) == 0 && w1 > h1, "16:9 ref size multiple of 32");
  std::vector<std::uint8_t> src(64u * 64u * 3u, 128u);
  const auto dst = resize_rgb_lanczos(src.data(), 64, 64, 32, 32);
  require(dst.size() == 32u * 32u * 3u, "lanczos output size");
  for (std::uint8_t b : dst) require(std::abs(int(b) - 128) <= 1, "lanczos constant image");
}

}  // namespace

int main() {
  test_schedules();
  test_lora_aliases();
  test_ref_resize();
  std::cout << "qwen_image21_cpu: PASS\n";
  return 0;
}
