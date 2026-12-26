#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace tela::lora {
namespace {

template <class T>
const T* shift_ptr(const T* p, std::intptr_t d) noexcept {
  return p ? reinterpret_cast<const T*>(reinterpret_cast<std::uintptr_t>(p) + d) : nullptr;
}

}

namespace detail {

std::optional<double> metadata_alpha(const Safetensors& map, const std::filesystem::path& path) {
  const auto it = map.metadata().find("lora_alpha");
  if (it == map.metadata().end() || it->second.empty()) return std::nullopt;
  try {
    std::size_t end = 0;
    const double v = std::stod(it->second, &end);
    if (end != it->second.size() || !std::isfinite(v)) throw std::invalid_argument("invalid");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid __metadata__.lora_alpha '" + it->second + "'");
  }
}

double read_alpha_checked(const Safetensors& map, const std::filesystem::path& path, std::string_view name) {
  const double v = read_scalar_f64(map, name);
  if (!std::isfinite(v))
    throw std::runtime_error(path.string() + ": non-finite LoRA alpha in '" + std::string(name) + "'");
  return v;
}

}

std::string_view strip_prefixes(std::string_view sv) noexcept {
  static constexpr std::string_view k_prefixes[] = {
      "base_model.", "model.", "diffusion_model.", "transformer.", "unet.",
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view pfx : k_prefixes) {
      if (sv.starts_with(pfx)) {
        sv.remove_prefix(pfx.size());
        changed = true;
      }
    }
  }
  return sv;
}

std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept {
  struct SuffixRule {
    std::string_view suffix;
    KeyRole role;
  };
  static constexpr SuffixRule k_suffixes[] = {
      {".lora_linear_layer.down.weight", KeyRole::lora_down},
      {".lora_linear_layer.up.weight", KeyRole::lora_up},
      {".lora_down.weight", KeyRole::lora_down},
      {".lora_up.weight", KeyRole::lora_up},
      {".lora_mid.weight", KeyRole::lora_mid},
      {".lora_A.weight", KeyRole::lora_down},
      {".lora_B.weight", KeyRole::lora_up},
      {".lora_a.weight", KeyRole::lora_down},
      {".lora_b.weight", KeyRole::lora_up},
      {".lora.down.weight", KeyRole::lora_down},
      {".lora.up.weight", KeyRole::lora_up},
      {"_lora.down.weight", KeyRole::lora_down},
      {"_lora.up.weight", KeyRole::lora_up},
      {".lora_A", KeyRole::lora_down},
      {".lora_B", KeyRole::lora_up},
      {".lora_a", KeyRole::lora_down},
      {".lora_b", KeyRole::lora_up},
      {".lokr_w1_a", KeyRole::lokr_w1_a},
      {".lokr_w1_b", KeyRole::lokr_w1_b},
      {".lokr_w2_a", KeyRole::lokr_w2_a},
      {".lokr_w2_b", KeyRole::lokr_w2_b},
      {".lokr_t2", KeyRole::lokr_t2},
      {".lokr_w1", KeyRole::lokr_w1},
      {".lokr_w2", KeyRole::lokr_w2},
      {".hada_w1_a", KeyRole::hada_w1_a},
      {".hada_w1_b", KeyRole::hada_w1_b},
      {".hada_w2_a", KeyRole::hada_w2_a},
      {".hada_w2_b", KeyRole::hada_w2_b},
      {".hada_t1", KeyRole::hada_t1},
      {".hada_t2", KeyRole::hada_t2},
      {".diff_b", KeyRole::diff_b},
      {".diff", KeyRole::diff},
      {".dora_scale", KeyRole::dora_scale},
      {".alpha", KeyRole::alpha},
  };
  for (const SuffixRule& r : k_suffixes) {
    if (name.ends_with(r.suffix) && name.size() > r.suffix.size())
      return ParsedKey{name.substr(0, name.size() - r.suffix.size()), {}, r.role};
  }
  constexpr std::string_view k_w = ".weight";
  if (name.ends_with(k_w)) {
    const std::string_view no_w = name.substr(0, name.size() - k_w.size());
    static constexpr SuffixRule k_infixes[] = {
        {".lora_A.", KeyRole::lora_down},
        {".lora_B.", KeyRole::lora_up},
        {".lora_a.", KeyRole::lora_down},
        {".lora_b.", KeyRole::lora_up},
        {".lora_down.", KeyRole::lora_down},
        {".lora_up.", KeyRole::lora_up},
        {".lora_mid.", KeyRole::lora_mid},
    };
    for (const SuffixRule& r : k_infixes) {
      const std::size_t pos = no_w.rfind(r.suffix);
      if (pos == std::string_view::npos || pos == 0) continue;
      const std::string_view adapter = no_w.substr(pos + r.suffix.size());
      if (!adapter.empty() && adapter.find('.') == std::string_view::npos)
        return ParsedKey{no_w.substr(0, pos), adapter, r.role};
    }
  }
  return std::nullopt;
}

float resolve_scale(const Safetensors& map, const std::filesystem::path& path, std::string_view stem,
                    std::string_view adapter_name, int rank, float strength) {
  if (rank <= 0) throw std::runtime_error(path.string() + ": LoRA rank must be positive for '" + std::string(stem) + "'");
  if (!std::isfinite(strength)) throw std::runtime_error(path.string() + ": non-finite LoRA strength");
  double alpha = double(rank);
  const std::string peft_alpha =
      adapter_name.empty() ? std::string{} : (std::string(stem) + "." + std::string(adapter_name) + ".alpha");
  const std::string plain_alpha = std::string(stem) + ".alpha";
  if (!peft_alpha.empty() && map.has(peft_alpha)) alpha = detail::read_alpha_checked(map, path, peft_alpha);
  else if (map.has(plain_alpha)) alpha = detail::read_alpha_checked(map, path, plain_alpha);
  else if (const auto meta = detail::metadata_alpha(map, path)) alpha = *meta;
  return float(double(strength) * (alpha / double(rank)));
}

Factors rebase(Factors f, std::uintptr_t old_base, std::uintptr_t new_base) noexcept {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  f.dora_scale = shift_ptr(f.dora_scale, d);
  switch (f.kind) {
    case AdapterKind::lora:
      f.lora.a = shift_ptr(f.lora.a, d);
      f.lora.b = shift_ptr(f.lora.b, d);
      break;
    case AdapterKind::kron:
      f.kron.w1 = shift_ptr(f.kron.w1, d);
      f.kron.w2 = shift_ptr(f.kron.w2, d);
      break;
    case AdapterKind::loha:
      f.loha.w1_a = shift_ptr(f.loha.w1_a, d);
      f.loha.w1_b = shift_ptr(f.loha.w1_b, d);
      f.loha.w2_a = shift_ptr(f.loha.w2_a, d);
      f.loha.w2_b = shift_ptr(f.loha.w2_b, d);
      break;
    case AdapterKind::diff:
      f.diff.delta = shift_ptr(f.diff.delta, d);
      break;
  }
  return f;
}

std::uint64_t hash(const Factors& f) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  auto mix_ptr = [&](const void* p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };
  mix(static_cast<std::uint64_t>(f.kind));
  mix((std::uint64_t(std::uint32_t(f.out_rows)) << 32) | std::uint64_t(std::uint32_t(f.row_offset)));
  mix((std::uint64_t(std::bit_cast<std::uint32_t>(f.scale)) << 32) |
      std::uint64_t(std::bit_cast<std::uint32_t>(f.alpha_scale)));
  mix((std::uint64_t(std::bit_cast<std::uint32_t>(f.strength)) << 1) | std::uint64_t(f.dora_input_axis));
  mix_ptr(f.dora_scale);
  switch (f.kind) {
    case AdapterKind::lora:
      mix_ptr(f.lora.a);
      mix_ptr(f.lora.b);
      mix(std::uint64_t(f.lora.rank));
      break;
    case AdapterKind::kron:
      mix_ptr(f.kron.w1);
      mix_ptr(f.kron.w2);
      mix((std::uint64_t(f.kron.r1) << 32) | std::uint64_t(f.kron.c1));
      mix((std::uint64_t(f.kron.r2) << 32) | std::uint64_t(f.kron.c2));
      mix(std::uint64_t(f.kron.swap_halves));
      break;
    case AdapterKind::loha:
      mix_ptr(f.loha.w1_a);
      mix_ptr(f.loha.w1_b);
      mix_ptr(f.loha.w2_a);
      mix_ptr(f.loha.w2_b);
      mix((std::uint64_t(f.loha.r1) << 32) | std::uint64_t(f.loha.r2));
      break;
    case AdapterKind::diff:
      mix_ptr(f.diff.delta);
      break;
  }
  return h;
}

bool try_slice_factors(std::span<const Factors> src, int row_begin, int count, std::vector<Factors>& dst) {
  dst.clear();
  if (count <= 0) return true;
  for (const Factors& f : src) {
    if (f.strength == 0.f || (f.dora_scale == nullptr && f.scale == 0.f)) continue;
    if (f.dora_scale != nullptr || (f.kind != AdapterKind::lora && f.kind != AdapterKind::kron)) {
      dst.clear();
      return false;
    }
    const int lo = std::max(row_begin, f.row_offset), hi = std::min(row_begin + count, f.row_offset + f.out_rows);
    if (lo >= hi) continue;
    const int rel_lo = lo - f.row_offset, rel_len = hi - lo;
    Factors sf = f;
    sf.out_rows = rel_len;
    sf.row_offset = lo - row_begin;
    if (f.kind == AdapterKind::kron) {
      if (f.kron.swap_halves || f.kron.r2 <= 0 || (rel_lo % f.kron.r2) != 0 || (rel_len % f.kron.r2) != 0) {
        dst.clear();
        return false;
      }
      sf.kron.w1 = f.kron.w1 + std::size_t(rel_lo / f.kron.r2) * std::size_t(f.kron.c1);
      sf.kron.r1 = rel_len / f.kron.r2;
    } else {
      if (f.lora.rank <= 0 || !f.lora.a || !f.lora.b) continue;
      sf.lora.b = f.lora.b + std::size_t(rel_lo) * std::size_t(f.lora.rank);
    }
    dst.push_back(sf);
  }
  return true;
}

}
