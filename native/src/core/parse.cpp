#include "core/parse.h"

#include <algorithm>
#include <fstream>
#include <utility>

namespace tela::parse {
namespace {

namespace fs = std::filesystem;

bool has_hf_comfy_layout(const fs::path& p) {
  std::error_code ec;
  if (fs::is_regular_file(p / "model_index.json", ec) && !ec) return false;
  for (const char* sub : {"diffusion_models", "text_encoders", "loras", "upscale_models", "refmods", "plato_keys"})
    if (fs::is_directory(p / sub, ec) && !ec) return true;
  for (const char* sub : {"vae", "controlnet"})
    if (fs::is_directory(p / sub, ec) && !ec && !(fs::is_regular_file(p / sub / "config.json", ec) && !ec))
      return true;
  return false;
}

std::string read_ref_token(const fs::path& ref_file) {
  std::ifstream in(ref_file, std::ios::binary);
  if (!in) return {};
  char buf[256]{};
  in.read(buf, sizeof(buf));
  std::string_view sv(buf, static_cast<std::size_t>(in.gcount()));
  if (const std::size_t nl = sv.find_first_of("\r\n"); nl != std::string_view::npos) sv = sv.substr(0, nl);
  return std::string(trim(sv));
}

fetch::HfHubRef hf_hub_ref(std::string_view spec) {
  if (spec.empty()) return {};
  std::string norm(spec);
  std::replace(norm.begin(), norm.end(), '\\', '/');
  const std::size_t s1 = norm.find('/');
  if (s1 == std::string::npos || s1 == 0 || s1 + 1 >= norm.size()) return {};
  const std::size_t s2 = norm.find('/', s1 + 1);
  const std::string_view org(norm.data(), s1);
  const std::string_view repo_rev =
      (s2 == std::string::npos) ? std::string_view(norm).substr(s1 + 1) : std::string_view(norm).substr(s1 + 1, s2 - s1 - 1);
  std::string_view subpath = (s2 == std::string_view::npos) ? std::string_view{} : std::string_view(norm).substr(s2 + 1);
  while (!subpath.empty() && subpath.back() == '/') subpath.remove_suffix(1);
  std::string_view repo = repo_rev, rev = "main";
  bool explicit_rev = false;
  if (const std::size_t at = repo_rev.find('@'); at != std::string_view::npos) {
    repo = repo_rev.substr(0, at);
    rev = repo_rev.substr(at + 1);
    explicit_rev = true;
  }
  if (!is_safe_hf_id(org) || !is_safe_hf_id(repo) || !is_safe_hf_id(rev)) return {};
  if (!subpath.empty()) {
    for (std::string_view seg : split(subpath, '/'))
      if (!is_safe_path_component(seg)) return {};
  }
  return {std::string(org), std::string(repo), std::string(rev), std::string(subpath), explicit_rev};
}

}  // namespace

std::filesystem::path hf_hub_cache_root() {
  auto from_env = [](const char* name) -> std::optional<fs::path> {
    const std::string raw = os::env_var(name);
    const std::string_view sv = trim_env_value(raw);
    if (sv.empty()) return std::nullopt;
    const std::string low = ascii_lower(sv);
    if (low == "off" || low == "none") return fs::path{};
    return expand_trimmed_env_path(sv);
  };
  if (const auto hub = from_env("HF_HUB_CACHE")) return *hub;
  if (const auto hf = from_env("HF_HOME")) return hf->empty() ? fs::path{} : (*hf / "hub");
  if (const fs::path xdg = expand_env_path(os::env_var("XDG_CACHE_HOME")); !xdg.empty())
    return xdg / "huggingface" / "hub";
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "huggingface" / "hub";
  return {};
}

std::filesystem::path resolve_hf_snapshot_dir(const std::filesystem::path& repo_dir, std::string_view rev,
                                              bool allow_latest_fallback) {
  if (repo_dir.empty() || !is_safe_hf_id(rev)) return {};
  std::error_code ec;
  const fs::path snaps = repo_dir / "snapshots";
  if (!fs::is_directory(snaps, ec) || ec) return {};
  if (const fs::path direct = snaps / path_from_utf8(rev); fs::is_directory(direct, ec) && !ec) return direct;
  if (const fs::path ref_file = repo_dir / "refs" / path_from_utf8(rev); fs::is_regular_file(ref_file, ec) && !ec) {
    const std::string sha = read_ref_token(ref_file);
    if (is_safe_hf_id(sha)) {
      if (const fs::path cand = snaps / path_from_utf8(sha); fs::is_directory(cand, ec) && !ec) return cand;
    }
  }
  if (!allow_latest_fallback) return {};
  fs::path best;
  std::string best_name;
  fs::file_time_type best_time{};
  bool have_best = false, best_has_time = false;
  for (fs::directory_iterator it(snaps, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code d_ec;
    if (!it->is_directory(d_ec) || d_ec) continue;
    const auto wt = it->last_write_time(d_ec);
    const bool has_time = !d_ec;
    const std::string name = utf8_from_path(it->path().filename());
    const bool better =
        !have_best || (has_time && !best_has_time) ||
        (has_time && best_has_time && (wt > best_time || (wt == best_time && name > best_name))) ||
        (!has_time && !best_has_time && name > best_name);
    if (better) {
      best = it->path();
      best_name = name;
      best_has_time = has_time;
      if (has_time) best_time = wt;
      have_best = true;
    }
  }
  return best;
}

std::filesystem::path resolve_hf_hub_entry(const std::filesystem::path& hub_root, const fetch::HfHubRef& ref) {
  if (hub_root.empty() || ref.empty()) return {};
  if (!is_safe_hf_id(ref.org) || !is_safe_hf_id(ref.repo) || !is_safe_hf_id(ref.rev)) return {};
  std::error_code ec;
  const fs::path repo_dir = hub_root / path_from_utf8("models--" + ref.org + "--" + ref.repo);
  if (!fs::is_directory(repo_dir, ec) || ec) return {};
  const fs::path snap = resolve_hf_snapshot_dir(repo_dir, ref.rev, !ref.explicit_rev);
  if (snap.empty()) return {};
  if (ref.subpath.empty()) return snap;
  fs::path target = snap;
  for (std::string_view seg : split(ref.subpath, '/')) {
    if (!is_safe_path_component(seg)) return {};
    target /= path_from_utf8(seg);
  }
  return (fs::exists(target, ec) && !ec) ? target : fs::path{};
}

std::filesystem::path resolve_hf_hub_entry(const std::filesystem::path& hub_root, std::string_view spec) {
  return resolve_hf_hub_entry(hub_root, hf_hub_ref(spec));
}

std::vector<std::filesystem::path> hf_hub_snapshot_roots(const std::filesystem::path& hub_root, bool comfy_layout_only) {
  std::vector<fs::path> out;
  std::error_code ec;
  if (hub_root.empty() || !fs::is_directory(hub_root, ec) || ec) return out;
  std::vector<std::pair<std::string, fs::path>> repos;
  for (fs::directory_iterator it(hub_root, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code d_ec;
    if (!it->is_directory(d_ec) || d_ec) continue;
    const std::string name = utf8_from_path(it->path().filename());
    if (name.starts_with("models--")) repos.emplace_back(name, it->path());
  }
  std::sort(repos.begin(), repos.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& [_, repo_dir] : repos) {
    if (fs::path snap = resolve_hf_snapshot_dir(repo_dir);
        !snap.empty() && (!comfy_layout_only || has_hf_comfy_layout(snap)))
      out.push_back(std::move(snap));
  }
  return out;
}

}  // namespace tela::parse
