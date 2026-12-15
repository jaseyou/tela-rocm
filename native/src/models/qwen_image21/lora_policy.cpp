#include "models/qwen_image21/lora_policy.h"

#include <string>

namespace tela::models::qwen_image21 {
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

  static constexpr std::string_view k_top_keys[] = {
      "txt_in.in_layer",
      "txt_in.out_layer",
      "img_in",
      "time_text_embed.timestep_embedder.linear_1",
      "time_text_embed.timestep_embedder.linear_2",
      "modulation.1",
      "norm_out.linear",
      "proj_out",
  };
  for (std::string_view k : k_top_keys) {
    if (lora::eq_sep(bare, k, under)) return lora::Alias{std::string(k), 0, false};
  }

  const char sep = under ? '_' : '.';
  const std::string_view blk_pfx = under ? "transformer_blocks_" : "transformer_blocks.";
  if (!bare.starts_with(blk_pfx)) return std::nullopt;

  const std::string_view rest = bare.substr(blk_pfx.size());
  const std::size_t dot = rest.find(sep);
  if (dot == std::string_view::npos || dot == 0) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);

  struct TailMap {
    std::string_view src;
    std::string_view dst;
    int row_offset;
  };
  const TailMap k_tails[] = {
      {".attn.qkv", ".attn.qkv", 0},
      {".attn.to_q", ".attn.qkv", 0},
      {".attn.to_k", ".attn.qkv", arch.inner_dim},
      {".attn.to_v", ".attn.qkv", 2 * arch.inner_dim},
      {".attn.to_out.0", ".attn.to_out.0", 0},
      {".img_mlp.gate_up", ".img_mlp.gate_up", 0},
      {".img_mlp.gate_layer", ".img_mlp.gate_up", 0},
      {".img_mlp.proj", ".img_mlp.gate_up", arch.mlp_hidden},
      {".img_mlp.out", ".img_mlp.out", 0},
  };
  for (const TailMap& m : k_tails) {
    if (!lora::eq_sep(tail, m.src, under)) continue;
    std::string target;
    target.reserve(19 + idx.size() + m.dst.size());
    target.append("transformer_blocks.").append(idx).append(m.dst);
    return lora::Alias{std::move(target), m.row_offset, false};
  }
  return std::nullopt;
}

lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept {
  return {&arch, &policy_alias, nullptr, nullptr, nullptr};
}

}  // namespace tela::models::qwen_image21
