#pragma once

#include "core/os.h"
#include "models/common/vram.h"

#include <cstddef>
#include <cstdint>

namespace tela::vram {

enum class CodecRetain : std::uint8_t { keep, host_ram_insufficient, vram_tight, oneshot };

inline CodecRetain eval_codec_retention(std::size_t extra_ram_bytes, const os::HostBudget& host_budget,
                                        std::size_t usable_vram_bytes, bool preload_requested,
                                        bool is_oneshot = false) noexcept {
  if (is_oneshot) return CodecRetain::oneshot;
  if (os::plan_host_tier(extra_ram_bytes, 0, host_budget) == os::HostTier::disk)
    return CodecRetain::host_ram_insufficient;
  if (preload_requested) return CodecRetain::keep;
  if (usable_vram_bytes < sat_add(k_max_safety_bytes, k_max_safety_bytes)) return CodecRetain::vram_tight;
  return CodecRetain::keep;
}

}
