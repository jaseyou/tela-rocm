#pragma once

#include "lora/lora.h"
#include "models/qwen_image21/config.h"

#include <optional>
#include <string_view>

namespace tela::models::qwen_image21 {

std::optional<lora::Alias> lora_alias(const ArchConfig& arch, std::string_view raw_key);
lora::KeyPolicy lora_policy(const ArchConfig& arch) noexcept;

}  // namespace tela::models::qwen_image21
