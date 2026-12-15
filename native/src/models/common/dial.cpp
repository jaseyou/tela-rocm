#include "models/common/dial.h"

#include "core/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <utility>

namespace tela::dial {
namespace {

std::string norm_family(std::string_view s) {
  std::string out = parse::ascii_lower(parse::trim(s));
  for (char& c : out) if (c == '-' || c == '_') c = ' ';
  return out;
}

std::string_view find_tensor(const Safetensors& file, std::span<const std::string_view> names) {
  for (const std::string_view want : names) if (file.has(want)) return want;
  return {};
}

std::vector<float> read_vector(const Safetensors& file, std::string_view name, int dim) {
  const TensorView& v = file.at(name);
  if (v.dtype != Dtype::bf16) throw std::runtime_error("dial: '" + std::string(name) + "' must be BF16, got " + dtype_name(v.dtype));
  const auto d = std::int64_t(dim);
  if (!((v.shape.size() == 1 && v.shape[0] == d) ||
        (v.shape.size() == 2 && ((v.shape[0] == 1 && v.shape[1] == d) || (v.shape[0] == d && v.shape[1] == 1)))))
    throw std::runtime_error("dial: '" + std::string(name) + "' shape " + format_shape(v.shape) + " != [" + std::to_string(dim) + "]");
  std::vector<float> out(static_cast<std::size_t>(dim), 0.f);
  read_into(file, name, out.data(), out.size());
  if (!std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("dial: '" + std::string(name) + "' has a non-finite value");
  return out;
}

void project_out(std::vector<double>& v, const std::vector<std::vector<double>>& basis) {
  for (const std::vector<double>& axis : basis) {
    double dot = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) dot += v[i] * axis[i];
    for (std::size_t i = 0; i < v.size(); ++i) v[i] -= dot * axis[i];
  }
}

std::vector<float> narrow_finite(const std::vector<double>& src, const char* label) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i)
    if (!std::isfinite(out[i] = float(src[i]))) throw std::runtime_error(std::string("dial: combined ") + label + " is non-finite");
  return out;
}

std::string stamp_of(const std::filesystem::path& path) {
  std::error_code ec;
  const std::uint64_t bytes = std::filesystem::file_size(path, ec);
  if (ec) return "0@0";
  const auto ticks = std::filesystem::last_write_time(path, ec);
  return std::to_string(bytes) + "@" + (ec ? "0" : std::to_string(std::int64_t(ticks.time_since_epoch().count())));
}

}

Spec parse_spec(std::string_view raw, std::string_view key) {
  const std::string_view text = parse::trim(raw);
  const std::string low = parse::ascii_lower(text);
  if (low.empty() || low == "off" || low == "none" || low == "0" || low == "false") return {.clear = true};
  const std::size_t start = parse::path_modifier_start(text, true);
  const std::size_t colon = text.find(':', start);
  const std::string_view path_sv = colon == std::string_view::npos ? text : text.substr(0, colon);
  if (path_sv.empty()) parse::fail(key, raw, "wanted <name|path>[:strength[:hold]]");
  Spec spec{.path = parse::path_from_utf8(path_sv)};
  if (colon == std::string_view::npos) return spec;
  const std::vector<std::string_view> tail = parse::split(text.substr(colon + 1), ':');
  if (tail.empty() || tail.size() > 2) parse::fail(key, raw, "wanted <name|path>[:strength[:hold]]");
  if (!tail[0].empty()) spec.strength = parse::number<double>(key, raw, tail[0]);
  if (tail.size() == 2 && !tail[1].empty()) {
    const std::string h = parse::ascii_lower(parse::trim(tail[1]));
    if (h != "hold" && h != "on" && h != "true" && h != "1") parse::fail(key, raw, "the third field must be hold");
    spec.hold = true;
  }
  return spec;
}

std::filesystem::path resolve_path(const std::filesystem::path& spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  namespace fs = std::filesystem;
  if (spec.empty()) return spec;
  const std::string raw = parse::utf8_from_path(spec);
  if (fetch::is_url(raw)) return fetch::resolve_url(raw, "dials", roots, "dial", emit_log);
  if (!parse::is_bare_filename(spec)) {
    if (emit_log) log("model", "dial=" + raw + " [path]");
    return spec;
  }
  std::string tried;
  fs::path with_ext = spec;
  with_ext += ".safetensors";
  for (const parse::ModelRoot& root : roots)
    for (const char* folder : {"dials", "loras/dials"})
      for (const fs::path& name : {spec, with_ext}) {
        const fs::path cand = root.dir / parse::path_from_utf8(folder) / name;
        std::error_code ec;
        if (fs::is_regular_file(cand, ec) && !ec) {
          if (emit_log) log("model", "dial=" + parse::utf8_from_path(cand) + " [" + root.source + "]");
          return cand;
        }
        tried += (tried.empty() ? "" : ", ") + parse::utf8_from_path(cand) + " [" + root.source + "]";
      }
  throw std::runtime_error("dial '" + parse::utf8_from_path(spec) + "' not found (searched: " + tried + "; set TELA_MODELS or pass --models)");
}

Data load(const std::filesystem::path& path, const Schema& schema) {
  if (schema.hidden <= 0) throw std::runtime_error("dial: invalid schema hidden size");
  const Safetensors file(path);
  if (!schema.model_family.empty()) {
    const auto& meta = file.metadata();
    auto it = meta.find("model_family");
    if (it == meta.end()) it = meta.find("__metadata__.model_family");
    if (it != meta.end() && norm_family(it->second) != norm_family(schema.model_family))
      throw std::runtime_error("dial: '" + path.string() + "' declares model_family '" + it->second + "', expected '" + std::string(schema.model_family) + "'");
  }
  const std::string_view shift_k = find_tensor(file, schema.shift_names), bias_k = find_tensor(file, schema.bias_names);
  if (shift_k.empty() && bias_k.empty()) throw std::runtime_error("dial: '" + path.string() + "' has no recognized dial tensors");
  Data out{shift_k.empty() ? std::vector<float>(static_cast<std::size_t>(schema.hidden), 0.f) : read_vector(file, shift_k, schema.hidden), {}};
  if (!bias_k.empty()) out.condition_bias = read_vector(file, bias_k, schema.hidden);
  return out;
}

Result build(std::span<const Spec> specs, std::span<const parse::ModelRoot> roots, const Schema& schema, bool emit_log) {
  Result out;
  if (specs.empty()) return out;
  if (schema.hidden <= 0) throw std::runtime_error("dial: invalid schema hidden size");
  const auto dim = static_cast<std::size_t>(schema.hidden);
  std::vector<Spec> resolved(specs.begin(), specs.end());
  std::vector<Data> loaded;
  for (Spec& spec : resolved) { spec.path = resolve_path(spec.path, roots, emit_log); loaded.push_back(load(spec.path, schema)); }
  std::vector<std::vector<double>> basis;
  for (std::size_t i = 0; i < resolved.size(); ++i) {
    if (!resolved[i].hold) continue;
    std::vector<double> v(loaded[i].shift.begin(), loaded[i].shift.end());
    project_out(v, basis);
    double norm = 0.0;
    for (double x : v) norm += x * x;
    if (!(norm > 1e-24)) throw std::runtime_error("dial: held direction " + resolved[i].path.string() + " is dependent");
    for (double& x : v) x /= std::sqrt(norm);
    basis.push_back(std::move(v));
  }
  std::vector<double> shift(dim, 0.0), bias(dim, 0.0), contrib(dim);
  bool has_bias = false;
  for (std::size_t i = 0; i < resolved.size(); ++i) {
    const double s = resolved[i].strength;
    if (s == 0.0) continue;
    for (std::size_t j = 0; j < dim; ++j) contrib[j] = s * double(loaded[i].shift[j]);
    if (!resolved[i].hold) project_out(contrib, basis);
    for (std::size_t j = 0; j < dim; ++j) shift[j] += contrib[j];
    if (loaded[i].condition_bias.empty()) continue;
    has_bias = true;
    for (std::size_t j = 0; j < dim; ++j) bias[j] += s * double(loaded[i].condition_bias[j]);
    out.bias_key += parse::utf8_from_path(resolved[i].path) + ";" + std::format("{:.17g}", s) + ";" +
                    (resolved[i].hold ? "hold" : "free") + ";" + stamp_of(resolved[i].path) + "|";
  }
  out.shift = narrow_finite(shift, "shift");
  if (has_bias) out.condition_bias = narrow_finite(bias, "condition_bias");
  return out;
}

}
