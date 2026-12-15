#pragma once

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace tela::cli::output_name {

namespace fs = std::filesystem;

inline constexpr std::string_view k_default_template = "%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%";
inline constexpr int k_default_counter_width = 5;
inline constexpr int k_default_prompt_max = 32;
inline constexpr int k_max_reserve_attempts = 10000;

struct Fields {
  std::string prompt, guide, ref, model, quant;
  std::uint64_t seed = 0;
  int width = 0, height = 0, frames = 0;
  std::optional<std::tm> local_time;
};

struct Spec {
  fs::path output;
  std::string name_template;
  fs::path default_dir_override;
  bool is_batch = false;
  bool overwrite = false;
};

class ReservedPath {
 public:
  ReservedPath() = default;
  ReservedPath(fs::path path, bool owned) noexcept : path_(std::move(path)), owned_(owned) {}
  ~ReservedPath() noexcept { cleanup(); }
  ReservedPath(ReservedPath&& o) noexcept : path_(std::move(o.path_)), owned_(std::exchange(o.owned_, false)) {}
  ReservedPath& operator=(ReservedPath&& o) noexcept {
    if (this != &o) { cleanup(); path_ = std::move(o.path_); owned_ = std::exchange(o.owned_, false); }
    return *this;
  }
  ReservedPath(const ReservedPath&) = delete;
  ReservedPath& operator=(const ReservedPath&) = delete;

  const fs::path& path() const noexcept { return path_; }
  void commit() noexcept { owned_ = false; }

 private:
  void cleanup() noexcept {
    if (!owned_ || path_.empty()) return;
    std::error_code ec;
    if (const auto sz = fs::file_size(path_, ec); !ec && sz == 0) fs::remove(path_, ec);
    owned_ = false;
  }

  fs::path path_;
  bool owned_ = false;
};

inline fs::path default_dir() {
  if (const std::string env = os::env_var("TELA_OUTPUT_DIR"); !env.empty()) return parse::path_from_utf8(env);
  const fs::path home = os::home_dir();
  return home.empty() ? fs::path("tela-output") : (home / "tela-output");
}

inline std::string default_template() {
  const std::string env = os::env_var("TELA_OUTPUT_NAME");
  return env.empty() ? std::string(k_default_template) : env;
}

inline bool overwrite_enabled() { return parse::bool_env("TELA_OVERWRITE").value_or(false); }
inline bool has_tokens(std::string_view text) { return text.find('%') != std::string_view::npos; }

inline std::tm now_local_time() {
  const std::time_t now = std::time(nullptr);
  std::tm out{};
#ifdef _WIN32
  localtime_s(&out, &now);
#else
  localtime_r(&now, &out);
#endif
  return out;
}

inline std::string format_date(std::string_view fmt, const std::tm& tm) {
  const int year = tm.tm_year + 1900, hour12 = (tm.tm_hour % 12) == 0 ? 12 : (tm.tm_hour % 12);
  const std::array<std::pair<std::string_view, int>, 8> table{{
      {"yyyy", year}, {"yy", year % 100}, {"MM", tm.tm_mon + 1}, {"dd", tm.tm_mday},
      {"HH", tm.tm_hour}, {"hh", hour12}, {"mm", tm.tm_min}, {"ss", tm.tm_sec},
  }};
  std::string out;
  out.reserve(fmt.size() + 8);
  for (std::size_t i = 0; i < fmt.size();) {
    bool matched = false;
    for (const auto& [tok, val] : table) {
      if (!fmt.substr(i).starts_with(tok)) continue;
      char buf[16]{};
      std::snprintf(buf, sizeof(buf), "%0*d", int(tok.size()), val);
      out += buf;
      i += tok.size();
      matched = true;
      break;
    }
    if (!matched) out.push_back(fmt[i++]);
  }
  return out;
}

inline std::string prompt_slug(std::string_view prompt, int max_chars = k_default_prompt_max) {
  std::string out;
  out.reserve(std::min<std::size_t>(prompt.size(), std::size_t(std::max(1, max_chars)) + 16));
  bool prev_sep = true;
  for (std::size_t i = 0; i < prompt.size();) {
    if (prompt[i] == '<' && i + 1 < prompt.size()) {
      const unsigned char nxt = static_cast<unsigned char>(prompt[i + 1]);
      if (std::isalpha(nxt) || nxt == '/' || nxt == '|') {
        if (const std::size_t close = prompt.find('>', i + 1); close != std::string_view::npos) {
          i = close + 1;
          if (!out.empty() && !prev_sep) { out.push_back('_'); prev_sep = true; }
          continue;
        }
      }
    }
    const unsigned char ch = static_cast<unsigned char>(prompt[i++]);
    if (std::isalnum(ch)) { out.push_back(static_cast<char>(std::tolower(ch))); prev_sep = false; }
    else if (!out.empty() && !prev_sep) { out.push_back('_'); prev_sep = true; }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  const std::size_t limit = std::size_t(std::max(1, max_chars));
  if (out.size() > limit) {
    if (out[limit] == '_') out.resize(limit);
    else if (const std::size_t cut = out.rfind('_', limit); cut != std::string::npos && cut > 0) out.resize(cut);
    else out.resize(limit);
  }
  return out;
}

inline std::string sanitize_stem(std::string_view raw, std::size_t max_chars = 80) {
  std::string out;
  out.reserve(std::min(raw.size(), max_chars));
  for (std::size_t i = 0; i < raw.size() && out.size() < max_chars; ++i) {
    const unsigned char ch = static_cast<unsigned char>(raw[i]);
    if (std::isalnum(ch) || ch == '-' || ch == '.') {
      if (ch == '.' && !out.empty() && out.back() == '.') { out.back() = '_'; continue; }
      out.push_back(static_cast<char>(ch));
    } else if (!out.empty() && out.back() != '_') out.push_back('_');
  }
  while (!out.empty() && (out.front() == '_' || out.front() == '.')) out.erase(out.begin());
  while (!out.empty() && (out.back() == '_' || out.back() == '.')) out.pop_back();
  return out;
}

namespace detail {

inline bool is_sep(char c) { return c == '_' || c == '-'; }
inline bool is_slash(char c) { return c == '/' || c == '\\'; }
inline bool is_image_ext(std::string_view ext) {
  const std::string l = parse::ascii_lower(ext);
  return l == ".png" || l == ".jpg" || l == ".jpeg" || l == ".webp";
}
inline bool is_media_ext(std::string_view ext) {
  const std::string l = parse::ascii_lower(ext);
  return is_image_ext(l) || l == ".mp4" || l == ".mov" || l == ".mkv" || l == ".webm" || l == ".avi" ||
         l == ".wav" || l == ".flac" || l == ".mp3" || l == ".aac" || l == ".m4a" || l == ".ogg" ||
         l == ".safetensors";
}
inline std::pair<std::string_view, std::string_view> split_media_ext(std::string_view comp) {
  const std::size_t dot = comp.rfind('.');
  if (dot != std::string_view::npos && dot > 0 && is_media_ext(comp.substr(dot))) return {comp.substr(0, dot), comp.substr(dot)};
  return {comp, {}};
}

inline void check_no_traversal(std::string_view path, bool allow_trailing_slash = false) {
  if (!path.empty() && (is_slash(path.front()) || (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':')))
    throw std::runtime_error("output name template must be relative: '" + std::string(path) + "'");
  if (!allow_trailing_slash && !path.empty() && is_slash(path.back()))
    throw std::runtime_error("output name template must not end with a separator: '" + std::string(path) + "'");
  for (std::size_t pos = 0; pos <= path.size();) {
    const std::size_t next = path.find_first_of("/\\", pos);
    const std::string_view seg = next == std::string_view::npos ? path.substr(pos) : path.substr(pos, next - pos);
    if (seg == "..") throw std::runtime_error("output name template must not contain '..': '" + std::string(path) + "'");
    if (next == std::string_view::npos) break;
    pos = next + 1;
  }
}

struct ParsedToken { std::string_view key, arg; int int_arg = 0; };

inline int parse_uint(std::string_view s, std::string_view token) {
  int val = 0;
  const bool ok = !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
  const auto [stop, ec] = ok ? std::from_chars(s.data(), s.data() + s.size(), val) : std::from_chars_result{nullptr, std::errc::invalid_argument};
  if (!ok || ec != std::errc{} || stop != s.data() + s.size())
    throw std::runtime_error("invalid argument in output token '%" + std::string(token) + "%'");
  return val;
}

inline ParsedToken parse_token(std::string_view body) {
  const std::size_t colon = body.find(':');
  const std::string_view key = colon == std::string_view::npos ? body : body.substr(0, colon);
  const bool has_arg = colon != std::string_view::npos;
  const std::string_view arg = has_arg ? body.substr(colon + 1) : std::string_view{};
  if (key == "date" || key == "time") {
    if (has_arg && arg.empty()) throw std::runtime_error("empty format in output token '%" + std::string(body) + "%'");
    const std::string_view fmt = has_arg ? arg : (key == "date" ? std::string_view("yyyy-MM-dd") : std::string_view("HHmmss"));
    check_no_traversal(fmt);
    return {key, fmt, 0};
  }
  if (key == "counter") {
    if (!has_arg) return {key, {}, k_default_counter_width};
    std::string_view num = arg;
    if (!num.empty() && (num.back() == 'd' || num.back() == 'u')) num.remove_suffix(1);
    return {key, arg, std::clamp(parse_uint(num, body), 1, 9)};
  }
  if (key == "prompt") {
    if (!has_arg) return {key, {}, k_default_prompt_max};
    const int n = parse_uint(arg, body);
    if (n <= 0) throw std::runtime_error("%prompt% length must be positive in '%" + std::string(body) + "%'");
    return {key, arg, std::clamp(n, 1, 200)};
  }
  if (!has_arg && (key == "guide" || key == "ref" || key == "seed" || key == "model" || key == "quant" ||
                   key == "w" || key == "h" || key == "frames"))
    return {key, {}, 0};
  throw std::runtime_error("unknown output name token '%" + std::string(body) + "%'");
}

inline void validate_tokens(std::string_view tmpl, bool allow_trailing_slash = false) {
  if (tmpl.empty()) throw std::runtime_error("output name template must not be empty");
  for (char c : tmpl)
    if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) throw std::runtime_error("output name template contains control characters");
  check_no_traversal(tmpl, allow_trailing_slash);
  bool saw_counter = false;
  for (std::size_t i = 0; i < tmpl.size();) {
    if (tmpl[i] != '%') {
      if (saw_counter && is_slash(tmpl[i])) throw std::runtime_error("%counter% is only allowed in the filename");
      ++i;
      continue;
    }
    if (i + 1 < tmpl.size() && tmpl[i + 1] == '%') { i += 2; continue; }
    const std::size_t end = tmpl.find('%', i + 1);
    if (end == std::string_view::npos) throw std::runtime_error("unclosed '%' in output name template '" + std::string(tmpl) + "'");
    if (parse_token(tmpl.substr(i + 1, end - i - 1)).key == "counter") saw_counter = true;
    i = end + 1;
  }
}

inline std::pair<fs::path, std::string_view> split_tokenized_output(std::string_view raw) {
  const std::size_t slash = raw.find_last_of("/\\", raw.find('%'));
  if (slash == std::string_view::npos) return {{}, raw};
  return {parse::path_from_utf8(raw.substr(0, slash == 0 ? 1 : slash)), raw.substr(slash + 1)};
}

inline std::vector<std::string_view> split_components(std::string_view tmpl) {
  std::vector<std::string_view> comps;
  std::size_t start = 0;
  bool in_tok = false;
  for (std::size_t i = 0; i < tmpl.size(); ++i) {
    if (tmpl[i] == '%') {
      if (!in_tok && i + 1 < tmpl.size() && tmpl[i + 1] == '%') { ++i; continue; }
      in_tok = !in_tok;
    } else if (!in_tok && is_slash(tmpl[i])) { comps.push_back(tmpl.substr(start, i - start)); start = i + 1; }
  }
  comps.push_back(tmpl.substr(start));
  return comps;
}

inline std::string expand_component(std::string_view comp, const Fields& f, const std::tm& tm,
                                    int& counter_width, bool& has_counter) {
  std::string out;
  bool dropped_empty = false;
  auto append_lit = [&](std::string_view lit) {
    if (lit.empty()) return;
    if (dropped_empty) {
      if (out.empty() || is_sep(out.back())) {
        while (!lit.empty() && is_sep(lit.front())) lit.remove_prefix(1);
        while (out.size() >= 2 && is_sep(out.back()) && is_sep(out[out.size() - 2])) out.pop_back();
      }
      if (lit.empty()) return;
      dropped_empty = false;
    }
    out.append(lit);
  };
  std::size_t lit_start = 0;
  for (std::size_t i = 0; i < comp.size();) {
    if (comp[i] != '%') { ++i; continue; }
    append_lit(comp.substr(lit_start, i - lit_start));
    if (i + 1 < comp.size() && comp[i + 1] == '%') { append_lit("%"); i += 2; lit_start = i; continue; }
    const std::size_t end = comp.find('%', i + 1);
    if (end == std::string_view::npos) throw std::runtime_error("unclosed '%' in output name template");
    const ParsedToken tok = parse_token(comp.substr(i + 1, end - i - 1));
    std::string val;
    if (tok.key == "date" || tok.key == "time") val = format_date(tok.arg, tm);
    else if (tok.key == "counter") { if (!has_counter) counter_width = tok.int_arg; has_counter = true; val = "\x01"; }
    else if (tok.key == "prompt") val = prompt_slug(f.prompt, tok.int_arg);
    else if (tok.key == "guide") val = sanitize_stem(f.guide);
    else if (tok.key == "ref") val = sanitize_stem(f.ref);
    else if (tok.key == "seed") val = std::to_string(f.seed);
    else if (tok.key == "model") { val = sanitize_stem(f.model); if (val.empty()) val = "tela"; }
    else if (tok.key == "quant") { val = sanitize_stem(parse::ascii_lower(f.quant)); if (val.empty()) val = "int8"; }
    else if (tok.key == "w") val = std::to_string(f.width);
    else if (tok.key == "h") val = std::to_string(f.height);
    else if (tok.key == "frames") val = std::to_string(f.frames);
    if (val.empty()) dropped_empty = true;
    else { out.append(val); dropped_empty = false; }
    i = lit_start = end + 1;
  }
  append_lit(comp.substr(lit_start));
  if (dropped_empty) while (!out.empty() && is_sep(out.back())) out.pop_back();
  return out;
}

inline void append_expanded_dirs(fs::path& dir, const std::vector<std::string_view>& comps, std::size_t count,
                                 const Fields& f, const std::tm& tm) {
  for (std::size_t ci = 0; ci < count; ++ci) {
    int cw = k_default_counter_width;
    bool hc = false;
    const std::string sub = expand_component(comps[ci], f, tm, cw, hc);
    if (hc) throw std::runtime_error("%counter% is only allowed in the filename");
    if (!sub.empty()) { check_no_traversal(sub); dir /= parse::path_from_utf8(sub); }
  }
}

struct ExpandedPattern {
  fs::path dir;
  std::string file_pattern, ext;
  int counter_width = k_default_counter_width;
  bool has_counter = false;
};

inline ExpandedPattern expand_in(const fs::path& base_dir, std::string_view tmpl, const Fields& f) {
  validate_tokens(tmpl);
  const std::tm tm = f.local_time.value_or(now_local_time());
  const std::vector<std::string_view> comps = split_components(tmpl);
  ExpandedPattern pat{base_dir, {}, {}, k_default_counter_width, false};
  append_expanded_dirs(pat.dir, comps, comps.size() - 1, f, tm);
  const auto [stem_tmpl, explicit_ext] = split_media_ext(comps.back());
  std::string file_stem = expand_component(stem_tmpl, f, tm, pat.counter_width, pat.has_counter);
  if (const std::size_t s = file_stem.find_last_of("/\\"); s != std::string::npos) {
    const std::string sub = file_stem.substr(0, s);
    if (sub.find('\x01') != std::string::npos) throw std::runtime_error("%counter% is only allowed in the filename");
    check_no_traversal(sub);
    pat.dir /= parse::path_from_utf8(sub);
    file_stem.erase(0, s + 1);
  }
  if (file_stem.empty()) file_stem = "tela";
  pat.ext = explicit_ext.empty() ? (f.frames == 1 ? ".png" : ".mp4") : std::string(explicit_ext);
  pat.file_pattern = file_stem + pat.ext;
  return pat;
}

inline ExpandedPattern plan_pattern(const Spec& spec, const Fields& f) {
  const fs::path def_dir = spec.default_dir_override.empty() ? default_dir() : spec.default_dir_override;
  const std::string eff_tmpl = spec.name_template.empty() ? default_template() : spec.name_template;
  if (spec.output.empty()) return expand_in(def_dir, eff_tmpl, f);
  const std::string raw = parse::utf8_from_path(spec.output);
  const bool trailing_sep = !raw.empty() && is_slash(raw.back());
  if (has_tokens(raw)) {
    auto [dir, tail] = split_tokenized_output(raw);
    if (!trailing_sep) return expand_in(dir, tail, f);
    while (!tail.empty() && is_slash(tail.back())) tail.remove_suffix(1);
    validate_tokens(tail, false);
    const std::vector<std::string_view> comps = split_components(tail);
    append_expanded_dirs(dir, comps, comps.size(), f, f.local_time.value_or(now_local_time()));
    return expand_in(dir, eff_tmpl, f);
  }
  std::error_code ec;
  if (trailing_sep || fs::is_directory(spec.output, ec) || (spec.is_batch && !spec.output.has_extension())) {
    std::string dir_str = raw;
    while (dir_str.size() > 1 && is_slash(dir_str.back())) dir_str.pop_back();
    return expand_in(parse::path_from_utf8(dir_str), eff_tmpl, f);
  }
  if (!spec.output.has_extension()) {
    const std::string pfx = parse::utf8_from_path(spec.output.filename()), ext = (f.frames == 1) ? ".png" : ".mp4";
    return {spec.output.parent_path(), pfx + ((!pfx.empty() && is_sep(pfx.back())) ? "" : "_") + "\x01" + ext, ext, k_default_counter_width, true};
  }
  return {spec.output.parent_path(), parse::utf8_from_path(spec.output.filename()),
          parse::utf8_from_path(spec.output.extension()), k_default_counter_width, false};
}

inline std::string format_counter(std::uint64_t n, int width) {
  char buf[32]{};
  std::snprintf(buf, sizeof(buf), "%0*llu", width, static_cast<unsigned long long>(n));
  return std::string(buf);
}

inline std::string apply_counter(std::string_view pat, std::uint64_t n, int width) {
  const std::string num = format_counter(n, width);
  std::string out;
  out.reserve(pat.size() + num.size());
  for (char c : pat) { if (c == '\x01') out += num; else out.push_back(c); }
  return out;
}

inline std::uint64_t scan_next_counter(const fs::path& dir, std::string_view prefix,
                                       std::string_view exact_ext = {}, char next_hint = '\0') {
  std::error_code ec;
  const fs::path scan = dir.empty() ? fs::path(".") : dir;
  if (!fs::is_directory(scan, ec) || ec) return 1;
  std::uint64_t max_val = 0;
  const std::string want_ext = parse::ascii_lower(exact_ext);
  for (const auto& entry : fs::directory_iterator(scan, ec)) {
    if (ec) break;
    const std::string name = parse::utf8_from_path(entry.path().filename());
    if (name.size() <= prefix.size() || !std::string_view(name).starts_with(prefix)) continue;
    std::size_t pos = prefix.size();
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') ++pos;
    if (pos == prefix.size()) continue;
    const std::string_view rest = std::string_view(name).substr(pos);
    if (!want_ext.empty()) { if (parse::ascii_lower(rest) != want_ext) continue; }
    else if (!rest.empty() && rest.front() != '_' && rest.front() != '.' && (next_hint == '\0' || rest.front() != next_hint)) continue;
    std::uint64_t val = 0;
    const auto [stop, err] = std::from_chars(name.data() + prefix.size(), name.data() + pos, val);
    if (err == std::errc{} && stop == name.data() + pos && val > max_val) max_val = val;
  }
  return max_val + 1;
}

inline std::uint64_t next_counter_for(const ExpandedPattern& pat) {
  const std::size_t mark = pat.file_pattern.find('\x01');
  const char hint = mark + 1 < pat.file_pattern.size() ? pat.file_pattern[mark + 1] : '\0';
  return scan_next_counter(pat.dir, std::string_view(pat.file_pattern).substr(0, mark), {}, hint);
}

enum class CreateStatus : std::uint8_t { created, exists, error };

inline CreateStatus try_create_exclusive(const fs::path& path) {
#ifdef _WIN32
  HANDLE h = ::CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h != INVALID_HANDLE_VALUE) { ::CloseHandle(h); return CreateStatus::created; }
  const DWORD err = ::GetLastError();
  return (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) ? CreateStatus::exists : CreateStatus::error;
#else
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
  if (fd >= 0) { ::close(fd); return CreateStatus::created; }
  return errno == EEXIST ? CreateStatus::exists : CreateStatus::error;
#endif
}

template <class MakeName>
inline ReservedPath reserve_loop(const fs::path& dir, std::uint64_t start_n, MakeName&& make_name) {
  for (int i = 0; i < k_max_reserve_attempts; ++i) {
    fs::path cand = dir / parse::path_from_utf8(make_name(start_n + std::uint64_t(i)));
    const CreateStatus st = try_create_exclusive(cand);
    if (st == CreateStatus::created) return ReservedPath{std::move(cand), true};
    if (st == CreateStatus::error)
      throw std::runtime_error("cannot create output file " + parse::utf8_from_path(cand));
  }
  throw std::runtime_error("exhausted output reservation retries in " + parse::utf8_from_path(dir));
}

}

inline void validate_template(std::string_view tmpl) { detail::validate_tokens(tmpl, false); }

inline void validate_output_spec(const fs::path& output, std::string_view name_template) {
  if (!name_template.empty()) detail::validate_tokens(name_template, false);
  const std::string raw = parse::utf8_from_path(output);
  if (!raw.empty() && has_tokens(raw)) detail::validate_tokens(detail::split_tokenized_output(raw).second, true);
}

inline bool has_explicit_image_ext(const fs::path& output, std::string_view name_template, bool is_batch = false) {
  const std::string eff = name_template.empty() ? default_template() : std::string(name_template);
  if (output.empty()) return detail::is_image_ext(detail::split_media_ext(eff).second);
  const std::string raw = parse::utf8_from_path(output);
  const bool trailing_sep = !raw.empty() && detail::is_slash(raw.back());
  if (has_tokens(raw)) return detail::is_image_ext(detail::split_media_ext(trailing_sep ? std::string_view(eff) : std::string_view(raw)).second);
  std::error_code ec;
  if (trailing_sep || fs::is_directory(output, ec) || (is_batch && !output.has_extension()))
    return detail::is_image_ext(detail::split_media_ext(eff).second);
  return output.has_extension() && detail::is_image_ext(parse::utf8_from_path(output.extension()));
}

inline fs::path preview(const Spec& spec, const Fields& fields) {
  const detail::ExpandedPattern pat = detail::plan_pattern(spec, fields);
  if (pat.has_counter)
    return pat.dir / parse::path_from_utf8(detail::apply_counter(pat.file_pattern, detail::next_counter_for(pat), pat.counter_width));
  const fs::path exact = pat.dir / parse::path_from_utf8(pat.file_pattern);
  std::error_code ec;
  if (spec.overwrite || !fs::exists(exact, ec)) return exact;
  const std::string stem = pat.file_pattern.substr(0, pat.file_pattern.size() - pat.ext.size());
  const std::uint64_t n = detail::scan_next_counter(pat.dir, stem + "_", pat.ext);
  return pat.dir / parse::path_from_utf8(stem + "_" + detail::format_counter(n, k_default_counter_width) + pat.ext);
}

inline ReservedPath reserve(const Spec& spec, const Fields& fields) {
  const detail::ExpandedPattern pat = detail::plan_pattern(spec, fields);
  if (!pat.dir.empty()) fs::create_directories(pat.dir);
  if (pat.has_counter) {
    const std::uint64_t n = detail::next_counter_for(pat);
    if (spec.overwrite)
      return ReservedPath{pat.dir / parse::path_from_utf8(detail::apply_counter(pat.file_pattern, n, pat.counter_width)), false};
    return detail::reserve_loop(pat.dir, n, [&](std::uint64_t k) { return detail::apply_counter(pat.file_pattern, k, pat.counter_width); });
  }
  fs::path exact = pat.dir / parse::path_from_utf8(pat.file_pattern);
  if (spec.overwrite) return ReservedPath{std::move(exact), false};
  const detail::CreateStatus first = detail::try_create_exclusive(exact);
  if (first == detail::CreateStatus::created) return ReservedPath{std::move(exact), true};
  if (first == detail::CreateStatus::error)
    throw std::runtime_error("cannot create output file " + parse::utf8_from_path(exact));
  const std::string stem = pat.file_pattern.substr(0, pat.file_pattern.size() - pat.ext.size());
  return detail::reserve_loop(pat.dir, detail::scan_next_counter(pat.dir, stem + "_", pat.ext), [&](std::uint64_t k) {
    return stem + "_" + detail::format_counter(k, k_default_counter_width) + pat.ext;
  });
}

}
