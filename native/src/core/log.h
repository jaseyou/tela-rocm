#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>

namespace tela {

enum class LogLevel : std::uint8_t {
  info,
  notice,
  warn,
};

using LogSinkFn = std::function<void(LogLevel level, std::string_view tag, std::string_view message)>;

class ScopedLogSink {
 public:
  explicit ScopedLogSink(LogSinkFn fn);
  ~ScopedLogSink() noexcept;
  ScopedLogSink(const ScopedLogSink&) = delete;
  ScopedLogSink& operator=(const ScopedLogSink&) = delete;

 private:
  static void dispatch(LogLevel level, std::string_view tag, std::string_view message);
  friend void log(std::string_view word, std::string_view fields);
  friend void notice(std::string_view text);
  friend void warn(std::string_view tag, std::string_view message);

  LogSinkFn fn_;
  ScopedLogSink* prev_ = nullptr;
  ScopedLogSink* next_ = nullptr;
  std::condition_variable cv_;
  std::size_t in_flight_ = 0;
  bool active_ = false;
};

void log(std::string_view word, std::string_view fields);
void notice(std::string_view text);
void warn(std::string_view tag, std::string_view message);
void write_stderr_locked(std::string_view bytes);

}
