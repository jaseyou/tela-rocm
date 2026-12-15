#pragma once

#include "lora/lora.h"
#include "models/krea2/config.h"

#include <optional>
#include <string_view>

namespace tela::models::krea2 {

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key);
lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept;

}  // namespace tela::models::krea2
