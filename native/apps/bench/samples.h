#pragma once

#include <algorithm>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace tela::bench {

struct Sample {
  double seconds;
  unsigned sm_mhz;
  double watts;
  unsigned celsius;
  std::optional<unsigned> used_mib;
};

struct Trace {
  std::vector<Sample> samples;
  double joules;
};

struct Stats {
  double max_watts = 0, mean_mhz = 0;
  unsigned min_mhz = ~0u, max_celsius = 0;
  std::optional<unsigned> peak_mib;
};

inline Stats stats_of(const Trace& trace) {
  Stats stats;
  for (const Sample& s : trace.samples) {
    stats.max_watts = std::max(stats.max_watts, s.watts);
    stats.mean_mhz += s.sm_mhz;
    stats.min_mhz = std::min(stats.min_mhz, s.sm_mhz);
    stats.max_celsius = std::max(stats.max_celsius, s.celsius);
    if (s.used_mib) stats.peak_mib = std::max(stats.peak_mib.value_or(0), *s.used_mib);
  }
  stats.mean_mhz = trace.samples.empty() ? std::numeric_limits<double>::quiet_NaN()
                                         : stats.mean_mhz / double(trace.samples.size());
  return stats;
}

template <class T>
std::string json_number(const std::optional<T>& value) {
  return value ? std::format("{:.0f}", double(*value)) : "null";
}

}
