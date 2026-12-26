#include "common/test_support.h"

#include "models/krea2/config.h"
#include "models/krea2/lora_policy.h"
#include "models/krea2/options.h"

#include <cmath>
#include <iostream>
#include <vector>

namespace {

using check::require;
using namespace tela::models::krea2;

void test_schedule() {
  const auto sigmas = build_sigmas(8, 1.15f);
  require(sigmas.size() == 9, "krea2 8-step sigma count");
  require(std::fabs(sigmas[0] - 1.0f) < 1e-6f, "krea2 sigma[0] == 1.0");
  require(sigmas[8] == 0.0f, "krea2 sigma[8] == 0.0");
  for (std::size_t i = 0; i + 1 < sigmas.size(); ++i) {
    require(sigmas[i] > sigmas[i + 1], "krea2 sigmas strictly decreasing");
  }
  // 验证 ModelSamplingFlux(shift=1.15) 中间点显著大于线性 0.5（exp(1.15)/(exp(1.15)+1) ≈ 0.7595）
  require(std::fabs(sigmas[4] - 0.7595f) < 0.01f, "krea2 shift=1.15 midpoint");
}

void test_lora_aliases() {
  ArchConfig arch{};  // 6144, heads=48, kvheads=12, mlpdim=16384, txtdim=2560, txtmlpdim=6912

  // 1. Diffusers 风格（krea2_retroanime / krea2_softwatercolor）
  auto check_map = [&](std::string_view raw, std::string_view expected_target, int expected_off) {
    const auto got = lora_alias(arch, raw);
    require(got.has_value(), std::string("missing alias for ") + std::string(raw));
    require(got->target_key == expected_target && got->row_offset == expected_off,
            "alias mismatch for " + std::string(raw) + ": got " + got->target_key + " off=" +
                std::to_string(got->row_offset));
  };

  check_map("transformer.transformer_blocks.5.attn.to_q", "blocks.5.attn.qkvg", 0);
  check_map("transformer.transformer_blocks.5.attn.to_k", "blocks.5.attn.qkvg", 6144);
  check_map("transformer.transformer_blocks.5.attn.to_v", "blocks.5.attn.qkvg", 6144 + 1536);
  check_map("transformer.transformer_blocks.5.attn.to_gate", "blocks.5.attn.qkvg", 6144 + 3072);
  check_map("transformer.transformer_blocks.5.attn.to_out.0", "blocks.5.attn.wo", 0);
  check_map("transformer.transformer_blocks.5.ff.gate", "blocks.5.mlp.gate_up", 0);
  check_map("transformer.transformer_blocks.5.ff.up", "blocks.5.mlp.gate_up", 16384);
  check_map("transformer.transformer_blocks.5.ff.down", "blocks.5.mlp.down", 0);

  check_map("transformer.text_fusion.layerwise_blocks.1.attn.to_q", "txtfusion.layerwise_blocks.1.attn.qkvg", 0);
  check_map("transformer.text_fusion.layerwise_blocks.1.attn.to_gate", "txtfusion.layerwise_blocks.1.attn.qkvg",
            3 * 2560);
  check_map("transformer.text_fusion.refiner_blocks.0.ff.up", "txtfusion.refiner_blocks.0.mlp.gate_up", 6912);
  check_map("transformer.text_fusion.projector", "txtfusion.projector", 0);
  check_map("transformer.img_in", "first", 0);
  check_map("transformer.final_layer.linear", "last.linear", 0);
  check_map("transformer.time_embed.linear_1", "tmlp.0", 0);
  check_map("transformer.time_embed.linear_2", "tmlp.2", 0);
  check_map("transformer.time_mod_proj", "tproj.1", 0);
  check_map("transformer.txt_in.linear_1", "txtmlp.1", 0);
  check_map("transformer.txt_in.linear_2", "txtmlp.3", 0);

  // 2. 原生风格（krea2_style_reference）
  check_map("diffusion_model.blocks.0.attn.wq", "blocks.0.attn.qkvg", 0);
  check_map("diffusion_model.blocks.0.attn.wk", "blocks.0.attn.qkvg", 6144);
  check_map("diffusion_model.blocks.0.attn.wv", "blocks.0.attn.qkvg", 6144 + 1536);
  check_map("diffusion_model.blocks.0.attn.gate", "blocks.0.attn.qkvg", 6144 + 3072);
  check_map("diffusion_model.blocks.0.attn.wo", "blocks.0.attn.wo", 0);
  check_map("diffusion_model.blocks.0.mlp.gate", "blocks.0.mlp.gate_up", 0);
  check_map("diffusion_model.blocks.0.mlp.up", "blocks.0.mlp.gate_up", 16384);
  check_map("diffusion_model.blocks.0.mlp.down", "blocks.0.mlp.down", 0);
}

}  // namespace

int main() {
  test_schedule();
  test_lora_aliases();
  std::cout << "krea2_cpu: PASS\n";
  return 0;
}
