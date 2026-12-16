#include "serve/internal.h"

#include "core/fetch.h"
#include "engine/pipeline.h"
#include "serve/auth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli {

namespace serve_detail {

nlohmann::json openai_error(int status, const std::string& message, std::optional<std::string> param,
                            std::optional<std::string> code) {
  const char* type = status == 401 ? "authentication_error" : status == 429 ? "rate_limit_error"
                     : status == 503 ? "service_unavailable_error" : status >= 500 ? "server_error" : "invalid_request_error";
  const char* def_code = status == 401 ? "invalid_api_key" : status == 404 ? "not_found" : status == 405 ? "method_not_allowed"
                         : status == 409 ? "conflict" : status == 413 ? "payload_too_large" : status == 429 ? "rate_limit_exceeded"
                         : status == 503 ? "service_unavailable" : status >= 500 ? "server_error" : "invalid_request";
  return {{"error", {{"message", message}, {"type", type},
                     {"param", param ? nlohmann::json(*param) : nlohmann::json(nullptr)},
                     {"code", code ? nlohmann::json(*code) : nlohmann::json(def_code)}}}};
}

void send_json(httplib::Response& res, int status, const nlohmann::json& body) {
  res.status = status;
  res.set_content(body.dump(), "application/json");
}

}

namespace {

namespace fs = std::filesystem;
using serve_detail::ArtifactFile;
using serve_detail::Clock;
using serve_detail::VideoRecord;
using serve_detail::openai_error;
using serve_detail::send_json;
using serve_detail::since_ms;

constexpr std::size_t k_stream_chunk_bytes = 64u << 10;

nlohmann::json parse_json_object(std::string_view body) {
  nlohmann::json j;
  try { j = nlohmann::json::parse(body); }
  catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw BadRequest("JSON body must be an object");
  return j;
}

void stream_artifact(httplib::Response& res, std::shared_ptr<ArtifactFile> file, const std::string& content_type,
                     const std::string& disposition_name = {}) {
  auto stream = std::make_shared<std::ifstream>(file->path, std::ios::binary);
  if (!*stream) { send_json(res, 404, openai_error(404, "artifact file missing")); return; }
  stream->seekg(0, std::ios::end);
  const auto end_pos = stream->tellg();
  if (end_pos < 0) { send_json(res, 404, openai_error(404, "artifact file unreadable")); return; }
  stream->seekg(0, std::ios::beg);
  if (!disposition_name.empty() && !has_header_crlf(disposition_name) &&
      disposition_name.find('"') == std::string::npos && disposition_name.find('\\') == std::string::npos)
    res.set_header("Content-Disposition", "inline; filename=\"" + disposition_name + "\"");
  res.status = 200;
  res.set_content_provider(
      static_cast<std::size_t>(end_pos), content_type,
      [file = std::move(file), stream = std::move(stream)](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
        (void)file;
        std::vector<char> buf(std::min<std::size_t>(length, k_stream_chunk_bytes));
        stream->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        for (std::size_t rem = length; rem > 0;) {
          stream->read(buf.data(), static_cast<std::streamsize>(std::min<std::size_t>(rem, buf.size())));
          const std::size_t got = static_cast<std::size_t>(stream->gcount());
          if (got == 0 || !sink.write(buf.data(), got)) return false;
          rem -= got;
        }
        return true;
      });
}

constexpr const char* k_openai_ignored_image_keys[] = {
    "quality", "background", "style", "user", "partial_images", "input_fidelity", "moderation",
};

bool is_openai_ignored_image_key(std::string_view key) noexcept {
  for (const char* k : k_openai_ignored_image_keys) {
    if (key == k) return true;
  }
  return false;
}

std::string safe_url_base(const httplib::Request& req) {
  std::string proto = ascii_lower(parse::trim(req.get_header_value("X-Forwarded-Proto")));
  if (const std::size_t comma = proto.find(','); comma != std::string::npos) proto.erase(comma);
  if (has_header_crlf(proto)) throw BadRequest("invalid X-Forwarded-Proto header", "X-Forwarded-Proto");
  if (proto != "http" && proto != "https") proto = "http";
  std::string host = std::string(parse::trim(req.get_header_value("Host")));
  if (has_header_crlf(host)) throw BadRequest("invalid Host header", "Host");
  return proto + "://" + (host.empty() ? std::string("127.0.0.1") : host);
}

std::string read_file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read generated output: " + path.string());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<parse::ModelRoot> active_roots(const serve_detail::ServerCore& s) {
  if (!s.backend.model_roots.empty()) return s.backend.model_roots;
  if (s.backend.models_dir.empty()) return {};
  return {parse::ModelRoot{s.backend.models_dir, "explicit"}};
}

std::string next_id(serve_detail::ServerCore& s, const char* prefix) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%s_%08llu_%08x", prefix,
                static_cast<unsigned long long>(s.seq.fetch_add(1, std::memory_order_relaxed) + 1),
                static_cast<unsigned>(random_seed()));
  return buf;
}

void apply_cors(const serve_detail::ServerCore& s, httplib::Response& res) {
  if (s.backend.cors_origin.empty()) return;
  res.set_header("Access-Control-Allow-Origin", s.backend.cors_origin);
  res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
  res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Request-Id");
  res.set_header("Access-Control-Max-Age", "86400");
}

bool attach_request_id(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, std::string& req_id) {
  const std::string incoming = req.get_header_value("X-Request-Id");
  if (!incoming.empty() && has_header_crlf(incoming)) {
    send_json(res, 400, openai_error(400, "invalid X-Request-Id header", "X-Request-Id"));
    return false;
  }
  req_id = incoming.empty() ? next_id(s, "req") : incoming;
  res.set_header("X-Request-Id", req_id);
  return true;
}

bool authorize(const serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, std::string_view path) {
  if (s.backend.api_key.empty() || !auth::route_needs_key(path)) return true;
  if (auth::keys_match(auth::presented_key(req.get_header_value("x-api-key"), req.get_header_value("Authorization")),
                       s.backend.api_key))
    return true;
  res.set_header("WWW-Authenticate", "Bearer");
  send_json(res, 401, openai_error(401, "missing or invalid API key", std::nullopt, "invalid_api_key"));
  return false;
}

const engine::Family* resolve_family_for(const serve_detail::ServerCore& s, std::string_view model) {
  if (s.backend.resolve_family)
    if (const engine::Family* f = s.backend.resolve_family(model)) return f;
  if (const engine::Family* f = probe_family_in_roots(model, active_roots(s))) return f;
  const auto fams = engine::families();
  return fams.empty() ? nullptr : &fams[0];
}

std::string resolve_verified_model(const serve_detail::ServerCore& s, std::string_view requested,
                                   const engine::Family** out_family = nullptr,
                                   std::optional<engine::ModelSpec>* out_spec = nullptr) {
  const auto roots = active_roots(s);
  const std::string def_model = s.current_default_model();
  if (requested.empty()) {
    if (out_family) *out_family = resolve_family_for(s, def_model);
    if (out_spec && s.backend.resolve_spec) *out_spec = s.backend.resolve_spec({});
    return {};
  }
  validate_model_id(requested);
  const std::string low = ascii_lower(requested);
  if (low == "default" || low == "tela" || requested == def_model ||
      (std::string(requested) + ".safetensors") == def_model) {
    if (out_family) *out_family = resolve_family_for(s, def_model);
    if (out_spec && s.backend.resolve_spec) *out_spec = s.backend.resolve_spec(def_model);
    return def_model;
  }
  const nlohmann::json catalog = s.backend.list_models ? s.backend.list_models() : scan_diffusion_models(roots, def_model);
  const auto hit = find_model_entry(catalog, requested);
  if (!hit) throw BadRequest("model not found: " + std::string(requested), "model", 404, "model_not_found");
  const std::string id = (*hit)["id"].get<std::string>();
  const std::optional<engine::ModelSpec> sp =
      s.backend.resolve_spec ? s.backend.resolve_spec(id) : probe_model_in_roots(id, roots);
  if (sp && sp->is_upscaler)
    throw BadRequest("'" + id + "' is an upscaler — pass it via 'upscaler' instead of 'model'", "model", 400,
                     "invalid_value");
  if (out_family) *out_family = resolve_family_for(s, id);
  if (out_spec) *out_spec = sp;
  return id;
}

std::optional<engine::ModelSpec> probe_upscaler_opt_spec(const serve_detail::ServerCore& s,
                                                         std::span<const std::string> opts) {
  const std::string raw = find_option_value(opts, "upscaler");
  const std::string low = ascii_lower(raw);
  if (raw.empty() || low == "off" || low == "none") return std::nullopt;
  try {
    const engine::UpscalerSpec us = engine::parse_upscaler_spec("upscaler", raw);
    const fs::path ckpt = engine::resolve_upscaler_path(us.checkpoint, active_roots(s), false);
    if (const auto p = probe_cached(ckpt)) return p->spec;
  } catch (...) {}
  return std::nullopt;
}

bool validate_http_upscaler_and_prompt(const serve_detail::ServerCore& s, const RenderSpec& spec,
                                       const std::optional<engine::ModelSpec>& mspec, const engine::Family* family,
                                       bool has_prompt, bool is_video, bool is_json) {
  const auto up_spec = probe_upscaler_opt_spec(s, spec.options);
  const bool standalone_up = spec.model.empty() && up_spec.has_value();
  const bool require_prompt = standalone_up ? up_spec->requires_prompt : (mspec ? mspec->requires_prompt : true);
  if (require_prompt && !has_prompt && !has_prompt_source(spec.options, family)) {
    throw BadRequest(is_json ? "missing required string field 'prompt'" : "missing required field 'prompt'", "prompt");
  }
  if (up_spec) {
    if (is_video && !up_spec->supports_video)
      throw BadRequest("upscaler does not support multi-frame video output", "upscaler");
    if (!is_video && !up_spec->supports_image)
      throw BadRequest("upscaler does not support single-frame image output", "upscaler");
  }
  return standalone_up;
}

std::string take_json_geometry_dim(nlohmann::json& j, const char* key) {
  const auto& v = j[key];
  std::string out;
  if (v.is_string()) out = v.get<std::string>();
  else if (v.is_number_integer()) out = std::to_string(v.get<std::int64_t>());
  else if (v.is_number_unsigned()) out = std::to_string(v.get<std::uint64_t>());
  else throw BadRequest("'" + std::string(key) + "' must be a positive integer", key);
  j.erase(key);
  return out;
}

void apply_http_geometry(RenderSpec& spec, const std::optional<std::string>& size_val,
                         const std::optional<std::string>& width_val,
                         const std::optional<std::string>& height_val, const engine::Family* family,
                         const MediaResolver& resolver) {
  if (size_val) apply_spec_field(spec, "size", *size_val, SpecPolicy::http_upload, family, &resolver);
  if (width_val.has_value() != height_val.has_value()) {
    const char* param = width_val ? "width" : "height";
    const char* missing = width_val ? "height" : "width";
    throw BadRequest("'" + std::string(param) + "' requires '" + missing + "'", param);
  }
  if (width_val && height_val) {
    apply_spec_field(spec, "width", *width_val, SpecPolicy::http_upload, family, &resolver);
    apply_spec_field(spec, "height", *height_val, SpecPolicy::http_upload, family, &resolver);
    spec.size = std::to_string(spec.width) + "x" + std::to_string(spec.height);
    spec.options.erase(std::remove_if(spec.options.begin(), spec.options.end(), [](const std::string& o) {
                         return parse::split_pair(o, true).key == "megapixels";
                       }),
                       spec.options.end());
  }
}

void extract_json_geometry(nlohmann::json& j, std::optional<std::string>& size_val,
                           std::optional<std::string>& width_val, std::optional<std::string>& height_val) {
  if (j.contains("size") && !j["size"].is_null()) {
    if (!j["size"].is_string()) throw BadRequest("'size' must be a string", "size");
    size_val = j["size"].get<std::string>();
    j.erase("size");
  }
  if (j.contains("width") && !j["width"].is_null()) width_val = take_json_geometry_dim(j, "width");
  if (j.contains("height") && !j["height"].is_null()) height_val = take_json_geometry_dim(j, "height");
}

void apply_multipart_options(RenderSpec& spec, std::string_view raw, const engine::Family* family,
                             const MediaResolver& resolver) {
  const std::string_view trimmed = parse::trim(raw);
  auto push_pair = [&](std::string_view pair) {
    const auto [k, v, has_eq] = parse::split_pair(pair, true);
    if (k.empty() || !has_eq) throw BadRequest("option entry must have key=value form", "options");
    apply_spec_field(spec, k, v, SpecPolicy::http_upload, family, &resolver, false, "options");
  };
  if (trimmed.starts_with("[")) {
    nlohmann::json arr;
    try { arr = nlohmann::json::parse(trimmed); }
    catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options"); }
    if (!arr.is_array()) throw BadRequest("'options' must be an array of strings", "options");
    for (const auto& item : arr) {
      if (!item.is_string()) throw BadRequest("'options' entries must be strings", "options");
      push_pair(item.get<std::string>());
    }
    return;
  }
  push_pair(trimmed);
}

void wire_mask(serve_detail::ServerCore& s, RenderSpec& spec, std::string mask_path, ScopedTempFiles& temps,
               const engine::Family* family, std::string_view mask_suffix = {}, bool promote_first_ref = false) {
  if (mask_path.empty()) return;
  const fs::path converted = s.work_dir / ("mask_alpha_" + std::to_string(s.seq.fetch_add(1, std::memory_order_relaxed) + 1) +
                                           "_" + std::to_string(random_seed()) + ".png");
  if (engine::convert_openai_rgba_mask(mask_path, converted)) {
    temps.paths.push_back(converted);
    mask_path = parse::utf8_from_path(converted);
  }
  const engine::OptionDef* canvas_def = find_known_role(engine::OptionRole::edit_canvas, family);
  const engine::OptionDef* mask_def = find_known_role(engine::OptionRole::edit_mask, family);
  if (!mask_def || (promote_first_ref && !canvas_def))
    throw BadRequest("edit mask unsupported by active model family", "mask");
  if (promote_first_ref && !has_option_key(spec.options, canvas_def->key) && !spec.refs.empty()) {
    spec.options.push_back(std::string(canvas_def->key) + "=" + parse::utf8_from_path(parse_ref_spec(spec.refs.front()).path));
    spec.refs.erase(spec.refs.begin());
  }
  spec.options.push_back(std::string(mask_def->key) + "=" + mask_path + std::string(mask_suffix));
}

MediaResolver make_resolver(serve_detail::ServerCore& s, ScopedTempFiles& temps, bool force_local = false) {
  return {force_local ? SpecPolicy::local_fs : SpecPolicy::http_upload, s.work_dir, &temps, &s.seq,
          force_local || s.backend.allow_local_paths};
}

void check_serving_ready(const serve_detail::ServerCore& s) {
  if (s.draining.load(std::memory_order_acquire))
    throw BadRequest("server is shutting down", std::nullopt, 503, "service_unavailable");
  if (!s.ready.load(std::memory_order_acquire))
    throw BadRequest("server is still loading weights", std::nullopt, 503, "service_unavailable");
}

void handle_readyz(const serve_detail::ServerCore& s, httplib::Response& res) {
  const bool ok = s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire);
  if (!ok) res.set_header("Retry-After", "2");
  send_json(res, ok ? 200 : 503,
            {{"status", ok ? "ok" : (s.draining.load(std::memory_order_acquire) ? "draining" : "loading")}, {"ready", ok}});
}

void handle_health(serve_detail::ServerCore& s, httplib::Response& res) {
  const auto [free_mb, total_mb] = s.backend.vram_mb ? s.backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
  const auto [queued, running] = s.count_active_jobs();
  const bool is_r = s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire);
  const bool has_live = static_cast<bool>(s.backend.residency_status);
  const engine::ResidencyStatus rs = has_live ? s.backend.residency_status() : engine::ResidencyStatus{};
  const bool eff_preload = has_live ? (rs.has_aux_stages ? rs.aux_resident : false) : s.backend.preload_codecs;
  send_json(res, 200,
            {{"status", is_r ? "ok" : (s.draining.load(std::memory_order_acquire) ? "draining" : "loading")},
             {"ok", true}, {"ready", is_r}, {"version", TELA_VERSION}, {"abi_version", tela_abi_version()},
             {"gpu", s.backend.gpu_name}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb},
             {"preload_codecs", eff_preload}, {"renders", s.renders.load(std::memory_order_relaxed)},
             {"jobs_queued", queued}, {"jobs_in_progress", running},
             {"residency",
              {{"has_aux_stages", rs.has_aux_stages},
               {"preload_requested", has_live ? rs.preload_requested : s.backend.preload_codecs},
               {"aux_resident", rs.aux_resident},
               {"aux_tier", os::tier_name(rs.aux_tier)},
               {"host_resident_bytes", rs.host_resident_bytes},
               {"spill_bytes", rs.spill_bytes},
               {"aux_evictions", rs.aux_evictions},
               {"heap_parks", rs.heap_parks},
               {"degraded_reason", rs.degraded_reason ? rs.degraded_reason : ""}}}});
}

void handle_metrics(serve_detail::ServerCore& s, httplib::Response& res) {
  const auto [free_mb, total_mb] = s.backend.vram_mb ? s.backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
  (void)total_mb;
  const auto [queued, active] = s.count_active_jobs();
  const int r = (s.ready.load(std::memory_order_acquire) && !s.draining.load(std::memory_order_acquire)) ? 1 : 0;
  res.status = 200;
  res.set_content(std::format(
                      "# TYPE tela_ready gauge\ntela_ready {}\n# TYPE tela_jobs_queued gauge\ntela_jobs_queued {}\n"
                      "# TYPE tela_jobs_active gauge\ntela_jobs_active {}\n# TYPE tela_requests_total counter\ntela_requests_total {}\n"
                      "# TYPE tela_renders_total counter\ntela_renders_total {}\n# TYPE tela_vram_free_bytes gauge\ntela_vram_free_bytes {}\n",
                      r, queued, active, s.requests_total.load(std::memory_order_relaxed),
                      s.renders.load(std::memory_order_relaxed), free_mb << 20),
                  "text/plain; version=0.0.4; charset=utf-8");
}

void handle_models(const serve_detail::ServerCore& s, httplib::Response& res, std::string_view id_suffix) {
  const nlohmann::json list = s.backend.list_models ? s.backend.list_models() : scan_diffusion_models(active_roots(s), s.current_default_model());
  if (id_suffix.empty()) { send_json(res, 200, list); return; }
  if (const auto hit = find_model_entry(list, id_suffix)) { send_json(res, 200, *hit); return; }
  send_json(res, 404, openai_error(404, "model not found: " + std::string(id_suffix), "model", "model_not_found"));
}

void handle_refmods(const serve_detail::ServerCore& s, httplib::Response& res) {
  struct RefmodEntry {
    std::string id;
    std::uint64_t bytes = 0;
  };
  std::vector<RefmodEntry> entries;
  std::set<std::string> seen;
  for (const parse::ModelRoot& root : active_roots(s)) {
    if (root.dir.empty()) continue;
    const fs::path dir = root.dir / "refmods";
    std::error_code dir_ec;
    if (!fs::is_directory(dir, dir_ec) || dir_ec) continue;
    for (const auto& entry : fs::directory_iterator(dir, dir_ec)) {
      if (dir_ec) break;
      std::error_code f_ec;
      if (entry.is_symlink(f_ec) || f_ec) continue;
      if (!entry.is_regular_file(f_ec) || f_ec) continue;
      if (ascii_lower(parse::utf8_from_path(entry.path().extension())) != ".safetensors") continue;
      const std::string id = parse::utf8_from_path(entry.path().stem());
      if (id.empty() || id.find_first_of("/\\:") != std::string::npos || id == "." || id == "..") continue;
      if (!seen.insert(id).second) continue;
      std::error_code sz_ec;
      const std::uint64_t bytes = entry.file_size(sz_ec);
      entries.push_back({id, sz_ec ? 0 : bytes});
    }
  }
  std::sort(entries.begin(), entries.end(), [](const RefmodEntry& a, const RefmodEntry& b) { return a.id < b.id; });
  nlohmann::json data = nlohmann::json::array();
  for (const RefmodEntry& e : entries) data.push_back({{"id", e.id}, {"object", "refmod"}, {"bytes", e.bytes}});
  send_json(res, 200, {{"object", "list"}, {"data", std::move(data)}});
}

bool has_forbidden_modifier_char(std::string_view text) noexcept {
  for (unsigned char ch : text)
    if (ch < 0x20 || ch == 0x7F || ch == ':' || ch == '/' || ch == '\\') return true;
  return false;
}

std::string resolve_ref_json_item(const nlohmann::json& item, const char* field, const MediaResolver& resolver,
                                  const char* default_ext) {
  if (item.is_string()) return resolver.resolve_media(field, item.get<std::string>(), default_ext);
  if (!item.is_object()) throw BadRequest("'" + std::string(field) + "' entries must be strings or objects", field);
  if (!item.contains("data") || !item["data"].is_string())
    throw BadRequest("'" + std::string(field) + "' object requires string 'data'", field);
  std::string out = resolver.resolve_media(field, item["data"].get<std::string>(), default_ext);
  if (item.contains("size") && !item["size"].is_null()) {
    if (!item["size"].is_string()) throw BadRequest("'size' in ref object must be a string", field);
    const std::string sz = std::string(parse::trim(item["size"].get<std::string>()));
    if (!sz.empty()) {
      if (has_forbidden_modifier_char(sz)) throw BadRequest("invalid 'size' modifier in ref object", field);
      const std::string low = ascii_lower(sz);
      if (low != "match" && low != "max" && !parse_size(sz))
        throw BadRequest("invalid 'size' modifier '" + sz + "' in ref object", field);
      out += ":" + sz;
    }
  }
  if (item.contains("window") && !item["window"].is_null()) {
    if (!item["window"].is_string()) throw BadRequest("'window' in ref object must be a string", field);
    std::string w = std::string(parse::trim(item["window"].get<std::string>()));
    if (!w.empty()) {
      if (has_forbidden_modifier_char(w)) throw BadRequest("invalid 'window' modifier in ref object", field);
      if (w.front() == 'w' || w.front() == 'W') w.erase(0, 1);
      for (std::size_t pos = 0; (pos = w.find("..", pos)) != std::string::npos;) w.replace(pos, 2, "-");
      if (w.empty() || w.find_first_not_of("0123456789,-") != std::string::npos)
        throw BadRequest("invalid 'window' modifier in ref object", field);
      out += ":w" + w;
    }
  }
  if (item.contains("prompt_only") && !item["prompt_only"].is_null()) {
    if (!item["prompt_only"].is_boolean()) throw BadRequest("'prompt_only' in ref object must be boolean", field);
    if (item["prompt_only"].get<bool>()) out += ":prompt";
  }
  return out;
}

void extract_typed_refs_and_inpaint_mask(nlohmann::json& j, RenderSpec& spec, const MediaResolver& resolver,
                                         std::string& mask_path_out, std::string& mask_suffix_out) {
  const std::pair<const char*, const char*> ref_fields[] = {
      {"refs", ".png"}, {"images", ".png"}, {"videos", ".mp4"}, {"audios", ".wav"}};
  for (const auto& [field, ext] : ref_fields) {
    if (!j.contains(field) || j[field].is_null()) continue;
    const auto& v = j[field];
    if (v.is_array()) {
      for (const auto& item : v) spec.refs.push_back(resolve_ref_json_item(item, field, resolver, ext));
    } else if (v.is_string() || v.is_object()) {
      spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ext));
    } else {
      throw BadRequest("'" + std::string(field) + "' must be a string, object, or array", field);
    }
    j.erase(field);
  }
  if (j.contains("mask") && !j["mask"].is_null()) {
    if (!j["mask"].is_string()) throw BadRequest("'mask' must be a string", "mask");
    mask_path_out = resolver.resolve_media("mask", j["mask"].get<std::string>(), ".png");
    j.erase("mask");
  }
  bool mask_invert = false;
  std::int64_t mask_grow = 0, mask_feather = 0;
  constexpr std::int64_t k_max_mask_px = 256;
  const auto parse_mask_px = [&](const char* key) -> std::int64_t {
    if (!j.contains(key) || j[key].is_null()) return 0;
    const auto& v = j[key];
    if (!v.is_number_integer() || v.is_boolean())
      throw BadRequest("'" + std::string(key) + "' must be an integer in [0, 256]", key);
    if (v.is_number_unsigned() && v.get<std::uint64_t>() > std::uint64_t(k_max_mask_px))
      throw BadRequest("'" + std::string(key) + "' must be in [0, 256]", key);
    const std::int64_t px = v.get<std::int64_t>();
    if (px < 0 || px > k_max_mask_px)
      throw BadRequest("'" + std::string(key) + "' must be in [0, 256]", key);
    j.erase(key);
    return px;
  };
  if (j.contains("mask_invert") && !j["mask_invert"].is_null()) {
    if (!j["mask_invert"].is_boolean()) throw BadRequest("'mask_invert' must be boolean", "mask_invert");
    mask_invert = j["mask_invert"].get<bool>();
    j.erase("mask_invert");
  }
  mask_grow = parse_mask_px("mask_grow");
  mask_feather = parse_mask_px("mask_feather");
  std::string mask_suffix;
  if (mask_invert) mask_suffix += ":invert";
  if (mask_grow > 0) mask_suffix += ":grow=" + std::to_string(mask_grow);
  if (mask_feather > 0) mask_suffix += ":feather=" + std::to_string(mask_feather);

  const bool has_inpaint_mask = j.contains("inpaint_mask") && !j["inpaint_mask"].is_null();
  const bool has_existing_mask = !mask_path_out.empty();
  if (has_inpaint_mask && has_existing_mask)
    throw BadRequest("cannot pass both 'mask' and 'inpaint_mask'", "inpaint_mask");
  if (!mask_suffix.empty() && !has_inpaint_mask && !has_existing_mask)
    throw BadRequest("mask_invert/mask_grow/mask_feather require 'mask' or 'inpaint_mask'", "inpaint_mask");

  if (has_inpaint_mask) {
    if (!j["inpaint_mask"].is_string()) throw BadRequest("'inpaint_mask' must be a string", "inpaint_mask");
    mask_path_out = resolver.resolve_media("inpaint_mask", j["inpaint_mask"].get<std::string>(), ".png");
    j.erase("inpaint_mask");
  }
  if (!mask_suffix.empty()) mask_suffix_out = std::move(mask_suffix);
}

void handle_image(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, bool is_edit) {
  check_serving_ready(s);
  ScopedTempFiles temps;
  const MediaResolver resolver = make_resolver(s, temps);
  RenderSpec spec;
  std::string response_format = "b64_json", output_format = "png", mask_path, mask_suffix;
  const engine::Family* family = nullptr;
  std::optional<engine::ModelSpec> mspec;

  std::optional<std::string> size_val, width_val, height_val;
  if (req.is_multipart_form_data()) {
    if (!is_edit) throw BadRequest("multipart/form-data is only supported on /v1/images/edits");
    if (req.form.has_field("model")) spec.model = resolve_verified_model(s, req.form.get_field("model"), &family, &mspec);
    else { family = resolve_family_for(s, s.current_default_model()); if (s.backend.resolve_spec) mspec = s.backend.resolve_spec({}); }
    bool has_prompt = false;
    for (const auto& [k, field] : req.form.fields) {
      const std::string norm = ascii_lower(k);
      if (norm == "model" || is_openai_ignored_image_key(norm)) continue;
      if (norm == "prompt") { apply_spec_field(spec, "prompt", field.content, SpecPolicy::http_upload, family, &resolver); has_prompt = true; }
      else if (norm == "size") size_val = field.content;
      else if (norm == "width") width_val = field.content;
      else if (norm == "height") height_val = field.content;
      else if (norm == "n") { int n = 0; if (!read_integer(field.content, n) || n != 1) throw BadRequest("only n=1 is supported", "n"); }
      else if (norm == "response_format") response_format = ascii_lower(field.content);
      else if (norm == "output_format") output_format = ascii_lower(field.content);
      else if (norm == "output_compression") { int c = 0; if (!read_integer(field.content, c) || c < 0 || c > 100) throw BadRequest("'output_compression' must be in 0..100", "output_compression"); }
      else if (norm == "stream") { if (parse::toggle("stream", ascii_lower(field.content))) throw BadRequest("stream=true is not supported", "stream"); }
      else if (norm == "image" || norm == "image[]" || norm == "images") spec.refs.push_back(resolver.resolve_media("image", field.content, ".png"));
      else if (norm == "mask") mask_path = resolver.resolve_media("mask", field.content, ".png");
      else if (norm == "options" || norm == "options[]") apply_multipart_options(spec, field.content, family, resolver);
      else apply_spec_field(spec, k, field.content, SpecPolicy::http_upload, family, &resolver);
    }
    (void)validate_http_upscaler_and_prompt(s, spec, mspec, family, has_prompt, false, false);
    apply_http_geometry(spec, size_val, width_val, height_val, family, resolver);
    for (const auto& [k, f] : req.form.files) {
      const std::string norm = ascii_lower(k);
      const std::string saved = resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png");
      if (norm == "image" || norm == "image[]" || norm == "images" || norm == "ref" || norm == "refs") spec.refs.push_back(saved);
      else if (norm == "mask") mask_path = saved;
      else apply_spec_field(spec, k, saved, SpecPolicy::http_upload, family, &resolver, true);
    }
    if (spec.refs.empty()) throw BadRequest("missing required 'image' file upload", "image");
  } else {
    nlohmann::json j = parse_json_object(req.body);
    if (j.contains("model") && !j["model"].is_null()) {
      if (!j["model"].is_string()) throw BadRequest("'model' must be a string", "model");
      spec.model = resolve_verified_model(s, j["model"].get<std::string>(), &family, &mspec);
      j.erase("model");
    } else { family = resolve_family_for(s, s.current_default_model()); if (s.backend.resolve_spec) mspec = s.backend.resolve_spec({}); }

    auto take_str = [&](const char* k, std::string& dst) {
      if (!j.contains(k) || j[k].is_null()) return;
      if (!j[k].is_string()) throw BadRequest("'" + std::string(k) + "' must be a string", k);
      dst = ascii_lower(j[k].get<std::string>());
      j.erase(k);
    };
    if (j.contains("n") && !j["n"].is_null()) {
      if (!j["n"].is_number_integer() || j["n"].get<int>() != 1) throw BadRequest("only n=1 is supported", "n");
      j.erase("n");
    }
    if (j.contains("stream") && !j["stream"].is_null()) {
      if (!j["stream"].is_boolean() || j["stream"].get<bool>()) throw BadRequest("stream=true is not supported", "stream");
      j.erase("stream");
    }
    if (j.contains("output_compression") && !j["output_compression"].is_null()) {
      if (!j["output_compression"].is_number_integer() || j["output_compression"].get<int>() < 0 || j["output_compression"].get<int>() > 100)
        throw BadRequest("'output_compression' must be in 0..100", "output_compression");
      j.erase("output_compression");
    }
    take_str("response_format", response_format);
    take_str("output_format", output_format);
    for (const char* k : k_openai_ignored_image_keys) j.erase(k);
    if (is_edit) {
      for (const char* field : {"image", "images"}) {
        if (!j.contains(field) || j[field].is_null()) continue;
        const auto& v = j[field];
        if (v.is_string() || v.is_object()) spec.refs.push_back(resolve_ref_json_item(v, field, resolver, ".png"));
        else if (v.is_array()) {
          for (const auto& item : v) spec.refs.push_back(resolve_ref_json_item(item, field, resolver, ".png"));
        } else throw BadRequest("'" + std::string(field) + "' must be a string, object, or array", field);
        j.erase(field);
      }
    }
    extract_typed_refs_and_inpaint_mask(j, spec, resolver, mask_path, mask_suffix);
    extract_json_geometry(j, size_val, width_val, height_val);
    parse_spec_json(j, spec, SpecPolicy::http_upload, family, &resolver, false);
    (void)validate_http_upscaler_and_prompt(s, spec, mspec, family, !spec.prompt.empty(), false, true);
    apply_http_geometry(spec, size_val, width_val, height_val, family, resolver);
    const engine::OptionDef* edit_canvas_def = find_known_role(engine::OptionRole::edit_canvas, family);
    const bool has_edit_canvas = edit_canvas_def && has_option_key(spec.options, edit_canvas_def->key);
    if (is_edit && spec.refs.empty() && !has_edit_canvas)
      throw BadRequest("missing required 'image' input", "image");
  }

  if (response_format != "b64_json" && response_format != "url")
    throw BadRequest("'response_format' must be b64_json or url", "response_format");
  if (output_format == "jpg") output_format = "jpeg";
  if (output_format != "png" && output_format != "jpeg" && output_format != "webp")
    throw BadRequest("'output_format' must be png, jpeg, or webp", "output_format");

  if (!dub_source_video(spec.options).empty())
    throw BadRequest("--dub requires a video endpoint", "dub");
  wire_mask(s, spec, mask_path, temps, family, mask_suffix, is_edit);
  spec.frames = 1;
  validate_spec_geometry(spec);
  if (const RefBundle parsed_refs = parse_refs(spec.refs); parsed_refs.has_prompt_refs()) {
    std::vector<std::string> check_opts = spec.options;
    check_opts.push_back("prompt-refs=" + prompt_refs_value(parsed_refs));
    preflight_validate_options(check_opts, family, mspec ? &*mspec : nullptr);
  } else {
    preflight_validate_options(spec.options, family, mspec ? &*mspec : nullptr);
  }

  const std::string img_id = next_id(s, "img");
  const std::string ext = (output_format == "jpeg") ? ".jpg" : (output_format == "webp" ? ".webp" : ".png");
  const std::string ctype = (output_format == "jpeg") ? "image/jpeg" : (output_format == "webp" ? "image/webp" : "image/png");
  const fs::path out_path = s.work_dir / (img_id + ext);
  spec.out = out_path.string();
  auto out_art = std::make_shared<ArtifactFile>(out_path);
  if (!s.backend.render) throw std::runtime_error("render backend not configured");
  const RenderResult rr = s.backend.render(spec, {});
  s.renders.fetch_add(1, std::memory_order_relaxed);
  std::error_code sz_ec;
  out_art->bytes = fs::file_size(out_path, sz_ec);

  nlohmann::json item;
  if (response_format == "url") {
    const std::string base = safe_url_base(req);
    s.store_image_artifact(img_id, std::move(out_art), ctype);
    item = {{"url", base + "/v1/images/" + img_id + "/content"}};
  } else item = {{"b64_json", base64::encode(read_file_bytes(out_path))}};

  send_json(res, 200, {{"created", unix_now()}, {"data", nlohmann::json::array({std::move(item)})},
                       {"output_format", output_format}, {"size", std::to_string(rr.width) + "x" + std::to_string(rr.height)}});
}

void handle_video_create(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  check_serving_ready(s);
  auto rec = std::make_shared<VideoRecord>();
  const MediaResolver resolver = make_resolver(s, rec->temp_inputs);
  const engine::Family* family = nullptr;
  std::optional<engine::ModelSpec> mspec;

  std::optional<std::string> size_val, width_val, height_val;
  std::string video_mask_path, video_mask_suffix, response_format = "mp4";
  bool standalone_up_vid = false;
  if (req.is_multipart_form_data()) {
    if (req.form.has_field("model")) rec->spec.model = resolve_verified_model(s, req.form.get_field("model"), &family, &mspec);
    else { family = resolve_family_for(s, s.current_default_model()); if (s.backend.resolve_spec) mspec = s.backend.resolve_spec({}); }
    bool has_prompt = false;
    for (const auto& [k, field] : req.form.fields) {
      const std::string norm = ascii_lower(k);
      if (norm == "model") continue;
      if (norm == "response_format") { response_format = ascii_lower(parse::trim(field.content)); continue; }
      if (norm == "prompt") { apply_spec_field(rec->spec, "prompt", field.content, SpecPolicy::http_upload, family, &resolver); has_prompt = true; }
      else if (norm == "size") size_val = field.content;
      else if (norm == "width") width_val = field.content;
      else if (norm == "height") height_val = field.content;
      else if (norm == "input_reference") rec->spec.refs.push_back(resolver.resolve_media("input_reference", field.content, ".png"));
      else if (norm == "options" || norm == "options[]") apply_multipart_options(rec->spec, field.content, family, resolver);
      else apply_spec_field(rec->spec, k, field.content, SpecPolicy::http_upload, family, &resolver);
    }
    standalone_up_vid = validate_http_upscaler_and_prompt(s, rec->spec, mspec, family, has_prompt, true, false);
    apply_http_geometry(rec->spec, size_val, width_val, height_val, family, resolver);
    for (const auto& [k, f] : req.form.files) {
      const std::string norm = ascii_lower(k);
      const std::string saved = resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png");
      if (norm == "input_reference" || norm == "ref" || norm == "refs") rec->spec.refs.push_back(saved);
      else apply_spec_field(rec->spec, k, saved, SpecPolicy::http_upload, family, &resolver, true);
    }
  } else {
    nlohmann::json j = parse_json_object(req.body);
    if (j.contains("model") && !j["model"].is_null()) {
      if (!j["model"].is_string()) throw BadRequest("'model' must be a string", "model");
      rec->spec.model = resolve_verified_model(s, j["model"].get<std::string>(), &family, &mspec);
      j.erase("model");
    } else { family = resolve_family_for(s, s.current_default_model()); if (s.backend.resolve_spec) mspec = s.backend.resolve_spec({}); }
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_string()) throw BadRequest("'response_format' must be a string", "response_format");
      response_format = ascii_lower(parse::trim(j["response_format"].get<std::string>()));
      j.erase("response_format");
    }
    if (j.contains("input_reference") && !j["input_reference"].is_null()) {
      if (!j["input_reference"].is_string()) throw BadRequest("'input_reference' must be a string", "input_reference");
      rec->spec.refs.push_back(resolver.resolve_media("input_reference", j["input_reference"].get<std::string>(), ".png"));
      j.erase("input_reference");
    }
    extract_typed_refs_and_inpaint_mask(j, rec->spec, resolver, video_mask_path, video_mask_suffix);
    extract_json_geometry(j, size_val, width_val, height_val);
    parse_spec_json(j, rec->spec, SpecPolicy::http_upload, family, &resolver, false);
    standalone_up_vid = validate_http_upscaler_and_prompt(s, rec->spec, mspec, family, !rec->spec.prompt.empty(), true, true);
    apply_http_geometry(rec->spec, size_val, width_val, height_val, family, resolver);
    wire_mask(s, rec->spec, video_mask_path, rec->temp_inputs, family, video_mask_suffix, false);
  }

  const std::string def_model = s.current_default_model();
  if (!standalone_up_vid && mspec && !mspec->supports_video)
    throw BadRequest("model '" + (rec->spec.model.empty() ? def_model : rec->spec.model) + "' does not support video", "model");
  const double fps = (mspec && mspec->default_fps > 0.f) ? double(mspec->default_fps) : double(k_default_video_fps);
  if (rec->spec.frames == 0 && rec->spec.seconds) rec->spec.frames = std::max(1, int(std::nearbyint(*rec->spec.seconds * fps)));
  validate_spec_geometry(rec->spec);
  if (const RefBundle parsed_refs = parse_refs(rec->spec.refs); parsed_refs.has_prompt_refs()) {
    std::vector<std::string> check_opts = rec->spec.options;
    check_opts.push_back("prompt-refs=" + prompt_refs_value(parsed_refs));
    preflight_validate_options(check_opts, family, mspec ? &*mspec : nullptr);
  } else {
    preflight_validate_options(rec->spec.options, family, mspec ? &*mspec : nullptr);
  }

  if (response_format != "mp4" && response_format != "latent" && response_format != "safetensors")
    throw BadRequest("'response_format' must be mp4 or latent", "response_format");
  const bool want_latent = (response_format == "latent" || response_format == "safetensors") ||
                           (ascii_lower(find_option_value(rec->spec.options, "decode")) == "off");
  if (want_latent && !has_option_key(rec->spec.options, "decode")) rec->spec.options.push_back("decode=off");

  rec->id = next_id(s, "vid");
  rec->model = rec->spec.model.empty() ? def_model : rec->spec.model;
  rec->size_label = !rec->spec.size.empty() ? rec->spec.size
                                            : (rec->spec.width > 0 ? std::to_string(rec->spec.width) + "x" + std::to_string(rec->spec.height) : std::string{});
  rec->created_at = unix_now();
  rec->output_path = s.work_dir / (rec->id + (want_latent ? ".safetensors" : ".mp4"));
  rec->spec.out = rec->output_path.string();

  const auto reply = s.enqueue_video(rec);
  if (!reply) {
    res.set_header("Retry-After", "5");
    throw BadRequest("video job queue is full", std::nullopt, 503, "service_unavailable");
  }
  send_json(res, 202, *reply);
}

void handle_video_list(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  int limit = 20;
  if (req.has_param("limit") && (!read_integer(req.get_param_value("limit"), limit) || limit < 1 || limit > 100))
    throw BadRequest("'limit' must be an integer in 1..100", "limit");
  const std::string after = req.has_param("after") ? req.get_param_value("after") : std::string{};
  const std::string order = req.has_param("order") ? ascii_lower(req.get_param_value("order")) : std::string("desc");
  if (order != "asc" && order != "desc") throw BadRequest("'order' must be asc or desc", "order");

  std::vector<nlohmann::json> ordered = s.list_videos(order == "asc");
  std::size_t start = after.empty() ? 0 : ordered.size();
  for (std::size_t i = 0; !after.empty() && i < ordered.size(); ++i)
    if (ordered[i]["id"].get_ref<const std::string&>() == after) { start = i + 1; break; }
  nlohmann::json data = nlohmann::json::array();
  const std::size_t end = std::min<std::size_t>(ordered.size(), start + static_cast<std::size_t>(limit));
  for (std::size_t i = start; i < end; ++i) data.push_back(std::move(ordered[i]));
  send_json(res, 200, {{"object", "list"}, {"data", data},
                       {"first_id", data.empty() ? nlohmann::json(nullptr) : data.front()["id"]},
                       {"last_id", data.empty() ? nlohmann::json(nullptr) : data.back()["id"]},
                       {"has_more", end < ordered.size()}});
}

void handle_legacy_render(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res) {
  if (!s.backend.allow_legacy_render) {
    send_json(res, 404, openai_error(404, "legacy POST /render is disabled (pass --allow-legacy-render to enable)"));
    return;
  }
  check_serving_ready(s);
  warn("serve", "POST /render is deprecated; use /v1/videos or /v1/images/generations");
  res.set_header("Deprecation", "true");
  try {
    RenderSpec spec;
    ScopedTempFiles temps;
    const MediaResolver resolver = make_resolver(s, temps, true);
    parse_spec_json(parse_json_object(req.body), spec, SpecPolicy::local_fs, nullptr, &resolver, true);
    if (spec.out.empty()) throw BadRequest("missing required string field 'out'", "out");
    validate_spec_geometry(spec);
    if (!s.backend.render) throw std::runtime_error("render backend not configured");
    const RenderResult rr = s.backend.render(spec, {});
    s.renders.fetch_add(1, std::memory_order_relaxed);
    send_json(res, 200, {{"ok", true}, {"out", rr.out}, {"frames", rr.frames}, {"width", rr.width}, {"height", rr.height},
                         {"wall_ms", rr.wall_ms}, {"dit_ms", rr.dit_ms}, {"encode_ms", rr.encode_ms},
                         {"decode_ms", rr.decode_ms}, {"io_ms", rr.io_ms}, {"cache_hit", rr.cache_hit}});
  } catch (const BadRequest& e) {
    send_json(res, e.status, {{"ok", false}, {"error", e.what()}});
  } catch (const std::exception& e) {
    send_json(res, 500, {{"ok", false}, {"error", e.what()}});
  }
}

std::optional<std::string> allowed_methods_for(const serve_detail::ServerCore& s, std::string_view p) {
  if (p == "/livez" || p == "/readyz" || p == "/health" || p == "/metrics" || p == "/v1/models" ||
      p == "/v1/refmods" || p.starts_with("/v1/models/") || (p.starts_with("/v1/images/") && p.ends_with("/content")) ||
      (p.starts_with("/v1/videos/") && (p.ends_with("/content") || p.ends_with("/events"))))
    return "GET";
  if (p == "/free" || (p == "/render" && s.backend.allow_legacy_render) || p == "/v1/images/generations" || p == "/v1/images/edits")
    return "POST";
  if (p == "/v1/videos") return "GET, POST";
  if (p.starts_with("/v1/videos/")) return "GET, DELETE";
  return std::nullopt;
}

template <class Fn>
void dispatch_guarded(serve_detail::ServerCore& s, const httplib::Request& req, httplib::Response& res, Fn&& fn) {
  const fetch::ScopedOffline no_fetch;
  const auto t0 = Clock::now();
  s.requests_total.fetch_add(1, std::memory_order_relaxed);
  apply_cors(s, res);
  std::string req_id;
  if (attach_request_id(s, req, res, req_id) && authorize(s, req, res, req.path)) {
    try { fn(); }
    catch (const BadRequest& e) { send_json(res, e.status, openai_error(e.status, e.what(), e.param, e.code)); }
    catch (const engine::ValidationError& e) {
      send_json(res, 400, openai_error(400, e.what(), e.param.empty() ? std::nullopt : std::optional<std::string>(e.param)));
    } catch (const std::exception& e) { send_json(res, 500, openai_error(500, e.what())); }
  }
  if (s.backend.log_format == "json") {
    const std::string line = nlohmann::json{{"ts", unix_now()}, {"req_id", req_id}, {"method", req.method},
                                            {"path", req.path}, {"status", res.status},
                                            {"wall_ms", std::round(since_ms(t0) * 100.0) / 100.0}}
                                 .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                             "\n";
    write_stderr_locked(line);
  }
}

void send_not_found_or_405(const serve_detail::ServerCore& s, httplib::Response& res, std::string_view method, std::string_view p) {
  if (const auto allow = allowed_methods_for(s, p)) {
    res.set_header("Allow", *allow);
    send_json(res, 405, openai_error(405, "method " + std::string(method) + " not allowed for " + std::string(p)));
    return;
  }
  send_json(res, 404, openai_error(404, "no route for " + std::string(method) + " " + std::string(p)));
}

}

void serve_detail::ServerCore::register_routes() {
  http.set_error_handler([this](const httplib::Request&, httplib::Response& res) {
    apply_cors(*this, res);
    if (res.body.empty()) send_json(res, res.status, openai_error(res.status, res.status == 413 ? "request payload too large" : "http error"));
  });
  http.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    apply_cors(*this, res);
    std::string req_id;
    if (attach_request_id(*this, req, res, req_id)) res.status = 204;
  });
  http.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] {
      const std::string& p = req.path;
      if (p == "/livez") { send_json(res, 200, {{"status", "ok"}, {"alive", true}}); return; }
      if (p == "/readyz") { handle_readyz(*this, res); return; }
      if (p == "/health") { handle_health(*this, res); return; }
      if (p == "/metrics") { handle_metrics(*this, res); return; }
      if (p == "/v1/models") { handle_models(*this, res, {}); return; }
      if (p.starts_with("/v1/models/")) { handle_models(*this, res, std::string_view(p).substr(11)); return; }
      if (p == "/v1/refmods") { handle_refmods(*this, res); return; }
      if (p.size() > 19 && p.starts_with("/v1/images/") && p.ends_with("/content")) {
        const std::string id(std::string_view(p).substr(11, p.size() - 19));
        const auto art = find_image_artifact(id);
        if (!art || !art->file) send_json(res, 404, openai_error(404, "image artifact not found: " + id, "id"));
        else {
          const std::string name = art->file->path.filename().string();
          stream_artifact(res, art->file, art->content_type, name);
        }
        return;
      }
      if (p == "/v1/videos") { handle_video_list(*this, req, res); return; }
      if (p.size() > 19 && p.starts_with("/v1/videos/") && p.ends_with("/content")) {
        if (req.has_param("variant")) {
          const std::string v = ascii_lower(req.get_param_value("variant"));
          if (!v.empty() && v != "video") throw BadRequest("unsupported variant '" + v + "'", "variant");
        }
        const std::string id(std::string_view(p).substr(11, p.size() - 19));
        auto lookup = get_video_artifact(id);
        switch (lookup.status) {
          case ArtifactLookup::Status::ok: {
            const bool is_lat = ascii_lower(lookup.file->path.extension().string()) == ".safetensors";
            stream_artifact(res, std::move(lookup.file),
                            is_lat ? "application/octet-stream" : "video/mp4",
                            id + (is_lat ? ".safetensors" : ".mp4"));
            break;
          }
          case ArtifactLookup::Status::not_found: send_json(res, 404, openai_error(404, "video job not found: " + id, "id")); break;
          case ArtifactLookup::Status::not_ready: send_json(res, 409, openai_error(409, "video job is not completed yet", "id")); break;
        }
        return;
      }
      if (p.size() > 18 && p.starts_with("/v1/videos/") && p.ends_with("/events")) {
        handle_video_events(res, std::string_view(p).substr(11, p.size() - 18));
        return;
      }
      if (p.starts_with("/v1/videos/")) {
        const std::string id(std::string_view(p).substr(11));
        if (const auto body = get_video_json(id)) send_json(res, 200, *body);
        else send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
        return;
      }
      send_not_found_or_405(*this, res, "GET", p);
    });
  });
  http.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] {
      const std::string& p = req.path;
      if (p == "/free") {
        if (!backend.free_vram) { send_json(res, 500, openai_error(500, "free_vram unavailable")); return; }
        const auto [free_mb, total_mb] = backend.free_vram();
        send_json(res, 200, {{"ok", true}, {"status", "ok"}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}});
        return;
      }
      if (p == "/v1/images/generations") { handle_image(*this, req, res, false); return; }
      if (p == "/v1/images/edits") { handle_image(*this, req, res, true); return; }
      if (p == "/v1/videos") { handle_video_create(*this, req, res); return; }
      if (p == "/render") { handle_legacy_render(*this, req, res); return; }
      send_not_found_or_405(*this, res, "POST", p);
    });
  });
  http.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
    dispatch_guarded(*this, req, res, [&] {
      const std::string& p = req.path;
      if (p.starts_with("/v1/videos/") && !p.ends_with("/content") && !p.ends_with("/events")) {
        const std::string id(std::string_view(p).substr(11));
        switch (delete_video(id)) {
          case DeleteResult::ok:        send_json(res, 200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}}); break;
          case DeleteResult::not_found: send_json(res, 404, openai_error(404, "video job not found: " + id, "id")); break;
          case DeleteResult::conflict:  send_json(res, 409, openai_error(409, "cannot delete a video job while in_progress", "id")); break;
        }
        return;
      }
      send_not_found_or_405(*this, res, "DELETE", p);
    });
  });
}

}
