#pragma once

#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace check {

struct Skip {
  std::string reason;
};

inline void require(bool is_ok, const std::string& message) {
  if (!is_ok) throw std::runtime_error(message);
}

inline std::string error_of(auto&& call) {
  try {
    call();
  } catch (const std::exception& error) {
    return error.what();
  }
  return "";
}

class EnvGuard {
 public:
  explicit EnvGuard(const char* name, std::string value = "") : name_(name) {
    prev_ = tela::os::env_var(name);
    had_prev_ = !prev_.empty();
    if (value.empty()) tela::os::unset_env(name);
    else tela::os::set_env(name, value.c_str());
  }
  ~EnvGuard() {
    if (had_prev_) tela::os::set_env(name_.c_str(), prev_.c_str());
    else tela::os::unset_env(name_.c_str());
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

inline std::filesystem::path data_root() {
  const std::string root = tela::os::env_var("H3_DATA");
  return root.empty() ? std::filesystem::path{} : std::filesystem::path(root);
}

inline std::filesystem::path data(const std::filesystem::path& relative) {
  const std::filesystem::path root = data_root();
  if (root.empty()) throw Skip{"H3_DATA is not set (needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

inline std::filesystem::path repo(const std::filesystem::path& relative) {
  return std::filesystem::weakly_canonical(std::filesystem::path(__FILE__)).parent_path().parent_path().parent_path() /
         relative;
}

inline std::filesystem::path models_dir() {
  if (const std::string env = tela::os::env_var("TELA_MODELS"); !env.empty()) return std::filesystem::path(env);
  if (const std::string env = tela::os::env_var("H3_MODELS"); !env.empty()) return std::filesystem::path(env);
  return tela::parse::resolve_models_dir();
}

inline std::filesystem::path model(const std::filesystem::path& relative) {
  const std::filesystem::path root = models_dir();
  if (root.empty()) throw Skip{"models dir not found (set TELA_MODELS / H3_MODELS or populate ~/.tela/models; needed " + relative.string() + ")"};
  const std::filesystem::path path = root / relative;
  if (!std::filesystem::exists(path)) throw Skip{"missing " + path.string()};
  return path;
}

template <class T>
inline double scalar_f64(const T& v) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return static_cast<double>(__bfloat162float(v));
  else if constexpr (std::is_same_v<T, __half>) return static_cast<double>(__half2float(v));
  else return static_cast<double>(v);
}

template <class A, class B>
inline double rel_l2(const A* got, const B* want, std::size_t n) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = scalar_f64(got[i]), b = scalar_f64(want[i]), d = a - b;
    diff += d * d;
    norm += b * b;
  }
  return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);
}

template <class A, class B>
inline double rel_l2(const std::vector<A>& got, const std::vector<B>& want) {
  require(got.size() == want.size(), "rel_l2: size mismatch");
  return rel_l2(got.data(), want.data(), want.size());
}

template <class T>
std::vector<T> read(const tela::Safetensors& file, const std::string& name) {
  using tela::Dtype;
  constexpr Dtype dtype = std::is_same_v<T, float> ? Dtype::f32 : std::is_same_v<T, double> ? Dtype::f64
                        : std::is_same_v<T, __nv_bfloat16> ? Dtype::bf16 : std::is_same_v<T, __half> ? Dtype::f16
                        : std::is_same_v<T, std::int8_t> ? Dtype::i8 : std::is_same_v<T, std::int32_t> ? Dtype::i32 : std::is_same_v<T, std::int64_t> ? Dtype::i64 : Dtype::u8;
  const tela::TensorView& view = file.at(name);
  require(view.dtype == dtype, name + ": not the dtype the test reads it as");
  std::vector<T> out(view.bytes / sizeof(T));
  std::memcpy(out.data(), view.data, view.bytes);
  return out;
}

inline void write_text(const std::filesystem::path& path, std::string_view content) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  std::FILE* fp = tela::os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed: " + path.string());
  require(content.empty() || std::fwrite(content.data(), 1, content.size(), fp) == content.size(),
          "fwrite failed: " + path.string());
  require(std::fclose(fp) == 0, "fclose failed: " + path.string());
}

template <class Fn>
inline std::string capture_stderr(const std::filesystem::path& log_file, Fn&& fn) {
  if (!log_file.parent_path().empty()) std::filesystem::create_directories(log_file.parent_path());
#ifdef _WIN32
  auto fd_dup = _dup;
  auto fd_dup2 = _dup2;
  auto fd_close = _close;
  auto fd_fileno = _fileno;
#else
  auto fd_dup = ::dup;
  auto fd_dup2 = ::dup2;
  auto fd_close = ::close;
  auto fd_fileno = ::fileno;
#endif
  const tela::ScopeGuard remove_file{[&] {
    std::error_code ec;
    std::filesystem::remove(log_file, ec);
  }};
  {
    std::fflush(stderr);
    const int saved = fd_dup(2);
    require(saved >= 0, "stderr dup(2) failed");
    const tela::ScopeGuard close_saved{[&] { fd_close(saved); }};
    std::FILE* out = tela::os::open_file_write(log_file);
    require(out != nullptr, "stderr capture open: " + log_file.string());
    const tela::ScopeGuard close_out{[&] { std::fclose(out); }};
    require(fd_dup2(fd_fileno(out), 2) >= 0, "stderr dup2 failed");
    const tela::ScopeGuard restore_fd{[&] {
      std::fflush(stderr);
      fd_dup2(saved, 2);
    }};
    fn();
  }
  std::ifstream in(log_file, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

inline std::filesystem::path scratch(const std::string& name) {
  const std::filesystem::path root = data_root();
  const std::filesystem::path dir = root.empty() ? (std::filesystem::temp_directory_path() / "tela-test") : (root / "tmp");
  std::filesystem::create_directories(dir);
  return dir / (std::to_string(tela::os::process_id()) + "-" + name);
}

inline std::filesystem::path disk_scratch(const std::string& name) {
  std::error_code ec;
  if (std::filesystem::is_directory("/var/tmp", ec)) {
    const std::filesystem::path dir = std::filesystem::path("/var/tmp/tela-test");
    std::filesystem::create_directories(dir, ec);
    if (!ec) return dir / (std::to_string(tela::os::process_id()) + "-" + name);
  }
  return scratch(name);
}

class ScratchDir {
 public:
  std::filesystem::path dir;

  explicit ScratchDir(const std::string& suffix) : dir(scratch(suffix)) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
  }
  ~ScratchDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  ScratchDir(const ScratchDir&) = delete;
  ScratchDir& operator=(const ScratchDir&) = delete;
};

inline std::filesystem::path checkpoint() {
  if (const std::string env = tela::os::env_var("H3_CHECKPOINT"); !env.empty()) {
    const std::filesystem::path file(env);
    if (!std::filesystem::exists(file)) throw Skip{"no checkpoint at " + file.string()};
    return file;
  }
  return model("diffusion_models/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors");
}

template <class Body>
int run(const char* name, Body&& body) {
  try {
    body();
    std::printf("%s ok\n", name);
    return 0;
  } catch (const Skip& skip) {
    std::printf("%s skipped: %s\n", name, skip.reason.c_str());
    return 77;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s FAILED: %s\n", name, error.what());
    return 1;
  }
}

}  // namespace check
