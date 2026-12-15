#include "models/krea2/lora_policy.h"

#include <string>

namespace tela::models::krea2 {
namespace {

std::optional<lora::Alias> policy_alias(const void* ctx, std::string_view raw_key) {
  if (!ctx) return std::nullopt;
  return lora_alias(*static_cast<const ArchConfig*>(ctx), raw_key);
}

}  // namespace

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key) {
  std::string_view bare = lora::strip_prefixes(raw_key);
  bool under = false;
  for (std::string_view pfx : {"lora_unet_", "lycoris_", "lora_transformer_"}) {
    if (bare.starts_with(pfx)) {
      bare.remove_prefix(pfx.size());
      under = true;
      break;
    }
  }

  // 顶层模块映射（同时支持 Diffusers 名称与 Krea2 原生名称）
  struct TopMap {
    std::string_view src;
    std::string_view dst;
  };
  static constexpr TopMap k_tops[] = {
      {"first", "first"},
      {"img_in", "first"},
      {"last.linear", "last.linear"},
      {"final_layer.linear", "last.linear"},
      {"tmlp.0", "tmlp.0"},
      {"time_embed.linear_1", "tmlp.0"},
      {"tmlp.2", "tmlp.2"},
      {"time_embed.linear_2", "tmlp.2"},
      {"tproj.1", "tproj.1"},
      {"time_mod_proj", "tproj.1"},
      {"txtmlp.1", "txtmlp.1"},
      {"txt_in.linear_1", "txtmlp.1"},
      {"txtmlp.3", "txtmlp.3"},
      {"txt_in.linear_2", "txtmlp.3"},
      {"txtfusion.projector", "txtfusion.projector"},
      {"text_fusion.projector", "txtfusion.projector"},
  };
  for (const TopMap& tm : k_tops) {
    if (lora::eq_sep(bare, tm.src, under)) return lora::Alias{std::string(tm.dst), 0, false};
  }

  const char sep = under ? '_' : '.';

  // 1. txtfusion.layerwise_blocks / refiner_blocks（原生前缀 txtfusion. 或 Diffusers 前缀 text_fusion.）
  auto try_txtfusion = [&](std::string_view pfx_src, std::string_view dst_sub) -> std::optional<lora::Alias> {
    if (!bare.starts_with(pfx_src)) return std::nullopt;
    const std::string_view rest = bare.substr(pfx_src.size());
    const std::size_t dot = rest.find(sep);
    if (dot == std::string_view::npos || dot == 0) return std::nullopt;
    const std::string_view idx = rest.substr(0, dot);
    const std::string_view tail = rest.substr(dot);

    struct TailMap {
      std::string_view src;
      std::string_view dst;
      int row_offset;
    };
    const int td = arch.txtdim;
    const TailMap k_tf_tails[] = {
        {".attn.qkvg", ".attn.qkvg", 0},
        {".attn.wq", ".attn.qkvg", 0},
        {".attn.to_q", ".attn.qkvg", 0},
        {".attn.wk", ".attn.qkvg", td},
        {".attn.to_k", ".attn.qkvg", td},
        {".attn.wv", ".attn.qkvg", 2 * td},
        {".attn.to_v", ".attn.qkvg", 2 * td},
        {".attn.gate", ".attn.qkvg", 3 * td},
        {".attn.to_gate", ".attn.qkvg", 3 * td},
        {".attn.wo", ".attn.wo", 0},
        {".attn.to_out.0", ".attn.wo", 0},
        {".mlp.gate_up", ".mlp.gate_up", 0},
        {".mlp.gate", ".mlp.gate_up", 0},
        {".ff.gate", ".mlp.gate_up", 0},
        {".mlp.up", ".mlp.gate_up", arch.txtmlpdim},
        {".ff.up", ".mlp.gate_up", arch.txtmlpdim},
        {".mlp.down", ".mlp.down", 0},
        {".ff.down", ".mlp.down", 0},
    };
    for (const TailMap& m : k_tf_tails) {
      if (!lora::eq_sep(tail, m.src, under)) continue;
      std::string target = "txtfusion.";
      target.append(dst_sub).append(".").append(idx).append(m.dst);
      return lora::Alias{std::move(target), m.row_offset, false};
    }
    return std::nullopt;
  };

  if (auto r = try_txtfusion(under ? "txtfusion_layerwise_blocks_" : "txtfusion.layerwise_blocks.", "layerwise_blocks"))
    return r;
  if (auto r = try_txtfusion(under ? "text_fusion_layerwise_blocks_" : "text_fusion.layerwise_blocks.", "layerwise_blocks"))
    return r;
  if (auto r = try_txtfusion(under ? "txtfusion_refiner_blocks_" : "txtfusion.refiner_blocks.", "refiner_blocks"))
    return r;
  if (auto r = try_txtfusion(under ? "text_fusion_refiner_blocks_" : "text_fusion.refiner_blocks.", "refiner_blocks"))
    return r;

  // 2. 主干单流层：blocks.<i> 或 transformer_blocks.<i>
  std::string_view rest;
  const std::string_view p1 = under ? "blocks_" : "blocks.";
  const std::string_view p2 = under ? "transformer_blocks_" : "transformer_blocks.";
  if (bare.starts_with(p1)) rest = bare.substr(p1.size());
  else if (bare.starts_with(p2)) rest = bare.substr(p2.size());
  else return std::nullopt;

  const std::size_t dot = rest.find(sep);
  if (dot == std::string_view::npos || dot == 0) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);

  struct TailMap {
    std::string_view src;
    std::string_view dst;
    int row_offset;
  };
  const int qd = arch.q_dim();
  const int kvd = arch.kv_dim();
  const TailMap k_tails[] = {
      {".attn.qkvg", ".attn.qkvg", 0},
      {".attn.wq", ".attn.qkvg", 0},
      {".attn.to_q", ".attn.qkvg", 0},
      {".attn.wk", ".attn.qkvg", qd},
      {".attn.to_k", ".attn.qkvg", qd},
      {".attn.wv", ".attn.qkvg", qd + kvd},
      {".attn.to_v", ".attn.qkvg", qd + kvd},
      {".attn.gate", ".attn.qkvg", qd + 2 * kvd},
      {".attn.to_gate", ".attn.qkvg", qd + 2 * kvd},
      {".attn.wo", ".attn.wo", 0},
      {".attn.to_out.0", ".attn.wo", 0},
      {".mlp.gate_up", ".mlp.gate_up", 0},
      {".mlp.gate", ".mlp.gate_up", 0},
      {".ff.gate", ".mlp.gate_up", 0},
      {".mlp.up", ".mlp.gate_up", arch.mlpdim},
      {".ff.up", ".mlp.gate_up", arch.mlpdim},
      {".mlp.down", ".mlp.down", 0},
      {".ff.down", ".mlp.down", 0},
  };
  for (const TailMap& m : k_tails) {
    if (!lora::eq_sep(tail, m.src, under)) continue;
    std::string target = "blocks.";
    target.append(idx).append(m.dst);
    return lora::Alias{std::move(target), m.row_offset, false};
  }
  return std::nullopt;
}

lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept {
  return {&arch, &policy_alias, nullptr, nullptr, nullptr};
}

}  // namespace tela::models::krea2
