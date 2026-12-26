#include "pull.h"

#include "cli.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/options.h"
#include "gpu/profile.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::pull {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* k_pull_usage =
    "usage: tela pull <recipe> [--models <dir>] [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>] [--yes]\n"
    "                 [--offline]\n"
    "       tela pull --list\n"
    "       Recipes live in presets/recipes.json. Each entry names a Hugging Face repo, a file, the dest under the\n"
    "       models root, the upstream LFS sha256 and the byte count. --quant picks an alternate weight file for one\n"
    "       component (dit, text, vae-video, vae-audio); --models overrides the write root; --offline verifies what\n"
    "       is on disk without touching the network; --yes skips the confirmation prompt (required when not a TTY).\n"
    "       --gpu auto takes the recipe's per-architecture pack that matches the local card (off, the default, keeps\n"
    "       the recipe default; sm_<n> pins a class, e.g. sm_89, when fetching for another box); --quant still wins.\n"
    "env:   HF_TOKEN (optional bearer token), HF_ENDPOINT (default https://huggingface.co, e.g. https://hf-mirror.com),\n"
    "       TELA_RECIPES (override the recipes.json path)\n";

constexpr const char* k_hf_default = "https://huggingface.co";

[[noreturn]] void bad(const std::string& problem) { throw std::runtime_error(problem + "\n" + k_pull_usage); }

std::string need_string(const json& obj, const char* key, const std::string& where) {
  if (!obj.contains(key) || !obj[key].is_string() || obj[key].get<std::string>().empty())
    throw std::runtime_error("pull: " + where + "." + key + " must be a non-empty string");
  return obj[key].get<std::string>();
}

bool is_sha256_hex(const std::string& value) {
  if (value.size() != 64) return false;
  for (const char c : value)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

constexpr std::string_view k_arch_classes[] = {"turing", "ampere", "ada", "blackwell"};

bool is_name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
         c == '-' || c == '+' || c == '~';
}

bool is_path_segment(std::string_view segment) {
  if (segment.empty() || segment == "." || segment == "..") return false;
  for (const char c : segment)
    if (!is_name_char(c)) return false;
  return true;
}

void require_repo(std::string_view repo, const std::string& where) {
  const auto parts = parse::split(repo, '/');
  if (parts.size() != 2 || !is_path_segment(parts[0]) || !is_path_segment(parts[1]))
    throw std::runtime_error("pull: " + where + ".repo must be 'owner/name' with [A-Za-z0-9._+-] segments, got '" +
                             std::string(repo) + "'");
}

void require_remote_path(std::string_view path, const std::string& where) {
  const auto parts = parse::split(path, '/');
  bool ok = !parts.empty();
  for (const std::string_view segment : parts) ok = ok && is_path_segment(segment);
  if (!ok)
    throw std::runtime_error("pull: " + where + ".path must be '/'-separated [A-Za-z0-9._+-] segments, got '" +
                             std::string(path) + "'");
}

Variant parse_variant(const json& obj, const std::string& where) {
  if (!obj.is_object()) throw std::runtime_error("pull: " + where + " must be an object");
  Variant v;
  v.format = need_string(obj, "format", where);
  v.repo = need_string(obj, "repo", where);
  require_repo(v.repo, where);
  if (obj.contains("rev")) {
    v.rev = need_string(obj, "rev", where);
    if (!is_path_segment(v.rev))
      throw std::runtime_error("pull: " + where + ".rev must be a single commit/tag name of [A-Za-z0-9._+-], got '" +
                               v.rev + "'");
  }
  v.path = need_string(obj, "path", where);
  require_remote_path(v.path, where);
  v.dest = need_string(obj, "dest", where);
  if (v.dest.find('\\') != std::string::npos)
    throw std::runtime_error("pull: " + where + ".dest must use '/' separators, not '\\'");
  v.sha256 = need_string(obj, "sha256", where);
  if (!is_sha256_hex(v.sha256)) throw std::runtime_error("pull: " + where + ".sha256 must be 64 lowercase hex digits");
  if (!obj.contains("bytes") || !obj["bytes"].is_number_unsigned() || obj["bytes"] == 0)
    throw std::runtime_error("pull: " + where + ".bytes must be a positive integer");
  v.bytes = obj["bytes"].get<std::uint64_t>();
  return v;
}

Component parse_component(const json& obj, const std::string& where) {
  if (!obj.is_object()) throw std::runtime_error("pull: " + where + " must be an object");
  Component c;
  c.name = need_string(obj, "name", where);
  c.default_format = need_string(obj, "default", where);
  if (!obj.contains("variants") || !obj["variants"].is_array() || obj["variants"].empty())
    throw std::runtime_error("pull: " + where + ".variants must be a non-empty array");
  for (const json& raw : obj["variants"])
    c.variants.push_back(parse_variant(raw, where + ".variants[" + std::to_string(c.variants.size()) + "]"));
  for (std::size_t i = 0; i < c.variants.size(); ++i)
    for (std::size_t j = i + 1; j < c.variants.size(); ++j)
      if (c.variants[i].format == c.variants[j].format)
        throw std::runtime_error("pull: " + where + " repeats format '" + c.variants[i].format + "'");
  bool has_default = false;
  for (const Variant& v : c.variants) has_default = has_default || v.format == c.default_format;
  if (!has_default) throw std::runtime_error("pull: " + where + ".default '" + c.default_format + "' is not a variant");
  if (obj.contains("auto")) {
    if (!obj["auto"].is_object())
      throw std::runtime_error("pull: " + where + ".auto must map an architecture class to a format");
    for (auto it = obj["auto"].begin(); it != obj["auto"].end(); ++it) {
      const std::string at = where + ".auto." + it.key();
      if (std::find(std::begin(k_arch_classes), std::end(k_arch_classes), it.key()) == std::end(k_arch_classes))
        throw std::runtime_error("pull: " + at + " names an unknown architecture (turing, ampere, ada, blackwell)");
      if (!it.value().is_string() || it.value().get<std::string>().empty())
        throw std::runtime_error("pull: " + at + " must be a format name");
      const std::string format = it.value().get<std::string>();
      bool known = false;
      for (const Variant& v : c.variants) known = known || v.format == format;
      if (!known) throw std::runtime_error("pull: " + at + " '" + format + "' is not a variant");
      c.auto_pack.push_back({it.key(), format});
    }
  }
  return c;
}

Recipe parse_recipe(const json& obj, const std::string& name) {
  if (!obj.is_object()) throw std::runtime_error("pull: recipes." + name + " must be an object");
  Recipe r;
  r.name = name;
  if (obj.contains("description") && obj["description"].is_string()) r.description = obj["description"].get<std::string>();
  if (!obj.contains("license") || !obj["license"].is_object())
    throw std::runtime_error("pull: recipes." + name + ".license must be an object with name and url");
  r.license_name = need_string(obj["license"], "name", "recipes." + name + ".license");
  r.license_url = need_string(obj["license"], "url", "recipes." + name + ".license");
  if (!obj.contains("components") || !obj["components"].is_array() || obj["components"].empty())
    throw std::runtime_error("pull: recipes." + name + ".components must be a non-empty array");
  for (const json& raw : obj["components"])
    r.components.push_back(parse_component(raw, "recipes." + name + ".components[" + std::to_string(r.components.size()) + "]"));
  for (std::size_t i = 0; i < r.components.size(); ++i)
    for (std::size_t j = i + 1; j < r.components.size(); ++j)
      if (r.components[i].name == r.components[j].name)
        throw std::runtime_error("pull: recipes." + name + " repeats component '" + r.components[i].name + "'");
  std::vector<std::string> dests;
  for (const Component& c : r.components)
    for (const Variant& v : c.variants) {
      for (const std::string& seen : dests)
        if (seen == v.dest) throw std::runtime_error("pull: recipes." + name + " writes " + v.dest + " twice");
      dests.push_back(v.dest);
    }
  return r;
}

std::string read_text(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot read " + parse::utf8_from_path(file));
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (in.bad()) throw std::runtime_error("pull: read error on " + parse::utf8_from_path(file));
  return text;
}

fs::path part_path(const fs::path& dest) {
  fs::path part = dest;
  part += ".part";
  return part;
}

bool is_inside(const fs::path& base, const fs::path& target) {
  const fs::path relative = target.lexically_relative(base);
  if (relative.empty() || relative == ".") return false;
  for (const fs::path& part : relative)
    if (part == "..") return false;
  return true;
}

bool confirm(std::uint64_t missing_bytes) {
  if (!os::is_tty(0)) return false;
  std::printf("pull: download %s now? [y/N] ", human_bytes(missing_bytes).c_str());
  std::fflush(stdout);
  char buf[64];
  if (!std::fgets(buf, sizeof buf, stdin)) return false;
  const std::string answer = parse::ascii_lower(std::string(parse::trim(buf)));
  return answer == "y" || answer == "yes";
}

struct Plan {
  Item item;
  fs::path dest;
  bool present = false;
};

enum class GpuMode { off, auto_detect, pinned };

struct GpuSpec {
  GpuMode mode = GpuMode::off;
  int cc = 0;
};

struct PullCli {
  std::vector<std::pair<std::string, std::string>> quant;
  fs::path models;
  std::string recipe;
  GpuSpec gpu;
  bool list = false;
  bool yes = false;
  bool offline = false;
};

GpuSpec parse_gpu(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  const std::string low = parse::ascii_lower(trimmed);
  if (low == "off") return {GpuMode::off, 0};
  if (low == "auto") return {GpuMode::auto_detect, 0};
  if (low.starts_with("sm_") && low.size() > 3) {
    const std::string_view digits = std::string_view(low).substr(3);
    bool all_digits = true;
    for (const char c : digits) all_digits = all_digits && (c >= '0' && c <= '9');
    int cc = 0;
    const auto [stop, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), cc);
    if (all_digits && ec == std::errc{} && stop == digits.data() + digits.size() && cc > 0)
      return {GpuMode::pinned, cc};
  }
  bad("pull: --gpu wanted auto, off or sm_<n>, got '" + std::string(trimmed) + "'");
}

void require_no_value(const std::string& key, const std::optional<std::string>& eq) {
  if (eq) bad("pull: --" + key + " takes no value, got --" + key + "=" + *eq);
}

PullCli parse_args(const std::vector<std::string>& args) {
  PullCli cli;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    if (cur.peek()) {
      const std::string next = cur.args[cur.i++];
      if (!cli.recipe.empty()) bad("pull: expected one recipe, got '" + cli.recipe + "' and '" + next + "'");
      cli.recipe = next;
      continue;
    }
    auto [key, eq] = cur.next();
    if (key == "list") {
      require_no_value(key, eq);
      cli.list = true;
    } else if (key == "yes") {
      require_no_value(key, eq);
      cli.yes = true;
    } else if (key == "offline") {
      require_no_value(key, eq);
      cli.offline = true;
    } else if (key == "models") {
      const std::string value = cur.need(key, eq);
      if (parse::trim(value).empty()) bad("pull: --models needs a directory, got an empty value");
      cli.models = parse::path_from_utf8(value);
    } else if (key == "gpu") {
      cli.gpu = parse_gpu(cur.need(key, eq));
    } else if (key == "quant") {
      const std::string spec = cur.need(key, eq);
      const std::size_t at = spec.find('=');
      if (at == std::string::npos || at == 0 || at + 1 == spec.size())
        bad("pull: --quant wanted <component>=<format>, got '" + spec + "'");
      cli.quant.emplace_back(spec.substr(0, at), spec.substr(at + 1));
    } else bad("pull: unknown flag --" + key);
  }
  return cli;
}

void print_list(const std::vector<Recipe>& recipes) {
  for (const Recipe& r : recipes) {
    std::printf("%s\n", r.name.c_str());
    if (!r.description.empty()) std::printf("  %s\n", r.description.c_str());
    std::printf("  license: %s (%s)\n", r.license_name.c_str(), r.license_url.c_str());
    for (const Component& c : r.components) {
      for (const Variant& v : c.variants)
        std::printf("  %-10s %-8s %10s  %s%s\n", c.name.c_str(), v.format.c_str(), human_bytes(v.bytes).c_str(),
                    v.dest.c_str(), v.format == c.default_format ? "  (default)" : "");
      std::string pack;
      for (const ArchPick& pick : c.auto_pack) pack += (pack.empty() ? "" : ", ") + pick.arch + "=" + pick.format;
      if (!pack.empty()) std::printf("  %-10s auto: %s\n", c.name.c_str(), pack.c_str());
    }
  }
  std::printf("\nfetch with: tela pull <recipe> [--quant <component>=<format> ...] [--gpu auto|off|sm_<n>]\n");
}

std::vector<Plan> build_plan(const Recipe& recipe, const PullCli& cli, const fs::path& root, std::string_view arch,
                             std::uint64_t& missing) {
  std::vector<Plan> plan;
  for (const Component& c : recipe.components) {
    std::string format;
    for (const auto& [name, fmt] : cli.quant)
      if (name == c.name) format = fmt;
    Plan entry;
    entry.item = select(recipe, c, resolve_format(c, format, arch));
    entry.dest = child_path(root, entry.item.variant->dest);
    entry.present = existing_matches(*entry.item.variant, entry.dest);
    if (!entry.present) missing += entry.item.variant->bytes;
    const bool packed = format.empty() && !arch.empty() && entry.item.variant->format != c.default_format;
    std::printf("  %-10s %-8s %10s  %s%s%s\n", c.name.c_str(), entry.item.variant->format.c_str(),
                human_bytes(entry.item.variant->bytes).c_str(), entry.item.variant->dest.c_str(),
                entry.present ? "  [ok]" : "  [fetch]",
                packed ? ("  (auto " + std::string(arch) + ")").c_str() : "");
    plan.push_back(std::move(entry));
  }
  return plan;
}

std::string detect_arch(const GpuSpec& gpu) {
  switch (gpu.mode) {
    case GpuMode::off: return {};
    case GpuMode::pinned: return arch_name(gpu.cc);
    case GpuMode::auto_detect:
      try {
        return arch_name(gpu::read(0).cc);
      } catch (const std::exception&) {
        std::printf("pull: no CUDA device on this host, keeping the recipe defaults\n");
        return {};
      }
  }
  return {};
}

void download(const Variant& variant, const fs::path& dest) {
  const fs::path part = part_path(dest);
  std::error_code ec;
  const auto status = fs::symlink_status(part, ec);
  if (!ec && status.type() != fs::file_type::not_found && !fs::is_regular_file(status))
    throw std::runtime_error("pull: " + parse::utf8_from_path(part) +
                             " exists but is not a regular file; remove it to re-download");
  const std::string url = variant_url(os::env_var("HF_ENDPOINT"), variant);
  fetch::download_to_part(url, variant.repo + "/" + variant.path, fetch::ParsedUrl::Host::huggingface, part);
}

void execute_plan(const std::vector<Plan>& plan, const fs::path& root, std::uint64_t missing_bytes) {
  for (const Plan& entry : plan) {
    if (entry.present) continue;
    const Variant& variant = *entry.item.variant;
    std::printf("pull: %s <- %s/%s\n", parse::utf8_from_path(entry.dest).c_str(), variant.repo.c_str(), variant.path.c_str());
    std::fflush(stdout);
    std::error_code ec;
    fs::create_directories(entry.dest.parent_path(), ec);
    if (ec)
      throw std::runtime_error("pull: cannot create " + parse::utf8_from_path(entry.dest.parent_path()) + ": " + ec.message());
    download(variant, entry.dest);
    const fs::path part = part_path(entry.dest);
    verify_part(variant, part);
    os::atomic_replace(part, entry.dest);
  }
  std::printf("pull: done, %s installed under %s\n", human_bytes(missing_bytes).c_str(),
              parse::utf8_from_path(root).c_str());
}

}  // namespace

std::vector<Recipe> parse_recipes(std::string_view json_text) {
  json doc;
  try {
    doc = json::parse(json_text);
  } catch (const json::exception& error) {
    throw std::runtime_error(std::string("pull: recipes.json is not valid JSON: ") + error.what());
  }
  if (!doc.is_object() || !doc.contains("recipes") || !doc["recipes"].is_object())
    throw std::runtime_error("pull: recipes.json wanted an object with a \"recipes\" map");
  std::vector<Recipe> recipes;
  for (auto it = doc["recipes"].begin(); it != doc["recipes"].end(); ++it) recipes.push_back(parse_recipe(it.value(), it.key()));
  if (recipes.empty()) throw std::runtime_error("pull: recipes.json declares no recipes");
  return recipes;
}

const Recipe& find_recipe(const std::vector<Recipe>& recipes, std::string_view name) {
  for (const Recipe& r : recipes)
    if (r.name == name) return r;
  std::string known;
  for (const Recipe& r : recipes) known += (known.empty() ? "" : ", ") + r.name;
  throw std::runtime_error("pull: no recipe named '" + std::string(name) + "' (known: " + known + ")");
}

Item select(const Recipe& recipe, const Component& component, std::string_view format) {
  const std::string want = format.empty() ? component.default_format : std::string(format);
  for (const Variant& v : component.variants)
    if (v.format == want) return {&component, &v};
  std::string available;
  for (const Variant& v : component.variants) available += (available.empty() ? "" : "|") + v.format;
  throw std::runtime_error("pull: recipe " + recipe.name + " has no " + component.name + " format '" + want +
                           "' (available: " + available + ")");
}

std::string arch_name(int cc) {
  if (cc == 120 || cc == 121) return "blackwell";
  if (cc == 89) return "ada";
  if (cc == 86) return "ampere";
  if (cc == 75) return "turing";
  return {};
}

std::string resolve_format(const Component& component, std::string_view explicit_format, std::string_view arch) {
  if (!explicit_format.empty()) return std::string(explicit_format);
  for (const ArchPick& pick : component.auto_pack)
    if (pick.arch == arch && !arch.empty()) return pick.format;
  return component.default_format;
}

std::string endpoint(std::string_view raw) {
  std::string value(parse::trim(raw));
  if (value.empty()) return k_hf_default;
  while (value.size() > 1 && value.back() == '/') value.pop_back();
  if (value.find_first_of(" \t?#") != std::string::npos)
    throw std::runtime_error("pull: HF_ENDPOINT must not contain whitespace, '?' or '#', got '" + value + "'");
  if (!fetch::is_https_url(value))
    throw std::runtime_error("pull: HF_ENDPOINT must be a plain https:// URL without credentials or control characters, got '" +
                             value + "'");
  return value;
}

std::string variant_url(std::string_view endpoint_root, const Variant& v) {
  return endpoint(endpoint_root) + "/" + v.repo + "/resolve/" + v.rev + "/" + v.path + "?download=true";
}

std::filesystem::path child_path(const std::filesystem::path& root, std::string_view dest) {
  if (dest.empty()) throw std::runtime_error("pull: a recipe entry has an empty dest");
  if (dest.find('\\') != std::string::npos)
    throw std::runtime_error("pull: dest '" + std::string(dest) + "' must use '/' separators, not '\\'");
  const std::string_view spec = parse::trim(dest);
  if (parse::has_drive_prefix(spec) || spec.starts_with("//"))
    throw std::runtime_error("pull: dest '" + std::string(dest) + "' must be relative to the models root");
  const fs::path relative = parse::path_from_utf8(spec);
  if (relative.empty()) throw std::runtime_error("pull: a recipe entry has an empty dest");
  if (relative.is_absolute() || relative.has_root_name() || relative.has_root_directory())
    throw std::runtime_error("pull: dest '" + std::string(dest) + "' must be relative to the models root");
  for (const fs::path& part : relative)
    if (part == ".." || part == ".")
      throw std::runtime_error("pull: dest '" + std::string(dest) + "' must not contain '..' or '.'");
  if (root.empty()) return relative;
  const fs::path out = root / relative;
  std::error_code ec;
  const fs::path base = fs::weakly_canonical(root, ec);
  if (ec) throw std::runtime_error("pull: cannot resolve the models root " + parse::utf8_from_path(root) + ": " + ec.message());
  const fs::path target = fs::weakly_canonical(out, ec);
  if (ec) throw std::runtime_error("pull: cannot resolve dest '" + std::string(dest) + "': " + ec.message());
  if (!is_inside(base, target))
    throw std::runtime_error("pull: dest '" + std::string(dest) + "' escapes " + parse::utf8_from_path(root));
  return out;
}

std::string human_bytes(std::uint64_t bytes) {
  char out[32];
  if (bytes >= 1000000000ull) std::snprintf(out, sizeof out, "%.2f GB", double(bytes) / 1e9);
  else if (bytes >= 1000000ull) std::snprintf(out, sizeof out, "%.1f MB", double(bytes) / 1e6);
  else std::snprintf(out, sizeof out, "%.0f kB", double(bytes) / 1e3);
  return out;
}

std::filesystem::path recipes_path() {
  if (const std::string env(parse::trim(os::env_var("TELA_RECIPES"))); !env.empty()) return parse::path_from_utf8(env);
  const fs::path found = engine::find_data_file("recipes.json", os::executable_dir());
  if (found.empty())
    throw std::runtime_error("pull: recipes.json was not found next to the binary (presets/) or under TELA_ASSETS_DIR; "
                             "set TELA_RECIPES to point at it explicitly");
  return found;
}

bool existing_matches(const Variant& variant, const std::filesystem::path& dest) {
  std::error_code ec;
  const auto status = fs::symlink_status(dest, ec);
  if (ec || status.type() == fs::file_type::not_found) return false;
  if (!fs::is_regular_file(status))
    throw std::runtime_error("pull: " + parse::utf8_from_path(dest) +
                             " exists but is not a regular file; remove it to re-download");
  const auto size = fs::file_size(dest, ec);
  if (ec) throw std::runtime_error("pull: cannot size " + parse::utf8_from_path(dest) + ": " + ec.message());
  const std::uint64_t present = static_cast<std::uint64_t>(size);
  if (present == 0)
    throw std::runtime_error("pull: " + parse::utf8_from_path(dest) + " exists but is empty; remove it to re-download");
  if (present != variant.bytes)
    throw std::runtime_error("pull: " + parse::utf8_from_path(dest) + " is " + std::to_string(present) + " bytes, expected " +
                             std::to_string(variant.bytes) + "; remove it to re-download");
  const std::string actual = fetch::sha256_file(dest);
  if (actual != variant.sha256)
    throw std::runtime_error("pull: " + parse::utf8_from_path(dest) +
                             " has a different sha256 than the recipe; remove it to re-download");
  return true;
}

void verify_part(const Variant& variant, const std::filesystem::path& part) {
  std::error_code ec;
  const auto status = fs::symlink_status(part, ec);
  if (ec || !fs::is_regular_file(status))
    throw std::runtime_error("pull: the download did not produce a regular file at " + parse::utf8_from_path(part));
  const auto size = fs::file_size(part, ec);
  if (ec) throw std::runtime_error("pull: cannot size " + parse::utf8_from_path(part) + ": " + ec.message());
  const std::uint64_t present = static_cast<std::uint64_t>(size);
  if (present != variant.bytes) {
    fs::remove(part, ec);
    throw std::runtime_error("pull: " + parse::utf8_from_path(part) + " is " + std::to_string(present) + " bytes after the download, expected " +
                             std::to_string(variant.bytes) + "; the partial file was removed");
  }
  const std::string actual = fetch::sha256_file(part);
  if (actual != variant.sha256) {
    fs::remove(part, ec);
    throw std::runtime_error("pull: sha256 mismatch for " + parse::utf8_from_path(part) + "\n  expected " + variant.sha256 +
                             "\n  actual   " + actual + "\n  the partial file was removed");
  }
}

int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args)
    if (arg == "--help" || arg == "-h") {
      std::fputs(k_pull_usage, stdout);
      return 0;
    }
  const PullCli cli = parse_args(args);
  const std::vector<Recipe> recipes = parse_recipes(read_text(recipes_path()));
  if (cli.list) {
    if (!cli.recipe.empty()) bad("pull: --list takes no recipe");
    print_list(recipes);
    return 0;
  }
  if (cli.recipe.empty()) bad("pull: name a recipe (see tela pull --list)");
  const Recipe& recipe = find_recipe(recipes, cli.recipe);
  for (const auto& quant : cli.quant) {
    bool known = false;
    for (const Component& c : recipe.components) known = known || c.name == quant.first;
    if (!known)
      throw std::runtime_error("pull: recipe " + recipe.name + " has no component '" + quant.first + "' (--quant " +
                               quant.first + "=" + quant.second + ")");
  }
  const fs::path root = parse::writable_models_dir(cli.models);
  if (root.empty()) throw std::runtime_error("pull: cannot resolve a models root; pass --models <dir>");
  const std::string arch = detect_arch(cli.gpu);
  std::printf("pull: recipe %s into %s (%s)\n", recipe.name.c_str(), parse::utf8_from_path(root).c_str(),
              endpoint(os::env_var("HF_ENDPOINT")).c_str());
  if (cli.gpu.mode != GpuMode::off)
    std::printf("  gpu        %s%s\n", arch.empty() ? "no class" : arch.c_str(),
                arch.empty() ? ", keeping the recipe defaults" : " class, so its auto entries win over the defaults");
  std::uint64_t missing = 0;
  const std::vector<Plan> plan = build_plan(recipe, cli, root, arch, missing);
  if (missing == 0) {
    std::printf("pull: all %zu files already present, nothing to fetch\n  license: %s (%s)\n", plan.size(),
                recipe.license_name.c_str(), recipe.license_url.c_str());
    return 0;
  }
  std::printf("  to fetch: %s\n  license: %s (%s)\n", human_bytes(missing).c_str(), recipe.license_name.c_str(),
              recipe.license_url.c_str());
  if (cli.offline || fetch::is_offline())
    throw std::runtime_error("pull: --offline, but " + human_bytes(missing) + " of weights are missing");
  if (!cli.yes && !confirm(missing))
    throw std::runtime_error("pull: nothing downloaded; pass --yes to fetch without a prompt");
  execute_plan(plan, root, missing);
  return 0;
}

}  // namespace tela::cli::pull
