#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::kernels {

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__ bool is_aligned8(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

struct FastDiv {
  std::uint32_t d = 1;
  std::uint32_t mul = 0;
  std::uint32_t shift = 0;

  static FastDiv make(std::uint32_t divisor) noexcept {
    FastDiv fd{};
    fd.d = divisor;
    if (divisor <= 1u) return fd;
    std::uint32_t l = 0;
    std::uint32_t v = divisor - 1u;
    while (v > 0u) {
      v >>= 1;
      ++l;
    }
    fd.shift = l;
    const std::uint64_t pow2 = std::uint64_t{1} << (32 + l);
    fd.mul = static_cast<std::uint32_t>((pow2 + divisor - 1u) / divisor - (std::uint64_t{1} << 32));
    return fd;
  }

  __device__ __forceinline__ std::uint32_t div(std::uint32_t n) const {
    if (d == 1u) return n;
    const std::uint32_t t = __umulhi(mul, n);
    return (t + ((n - t) >> 1)) >> (shift - 1u);
  }

  __device__ __forceinline__ void divmod(std::uint32_t n, std::uint32_t& q, std::uint32_t& r) const {
    q = div(n);
    r = n - q * d;
  }
};
#endif

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
  if (flag) fn(std::true_type{});
  else fn(std::false_type{});
}

template <auto Kernel, bool MaxCarveout = false>
inline int configure_smem(int dyn_bytes) {
  static std::array<std::atomic<int>, 64> configured_bytes{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int target = dyn_bytes > 0 ? dyn_bytes : 1;
  if (dev < 0 || dev >= 64 || configured_bytes[dev].load(std::memory_order_acquire) < target) {
    if constexpr (MaxCarveout) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
    }
    if (dyn_bytes > 0) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes));
    }
    if (dev >= 0 && dev < 64) {
      int prev = configured_bytes[dev].load(std::memory_order_relaxed);
      while (prev < target && !configured_bytes[dev].compare_exchange_weak(prev, target, std::memory_order_release)) {}
    }
  }
  return dev;
}

template <cudaDeviceAttr Attr>
inline int device_attr(int dev = -1) {
  static std::array<std::atomic<int>, 64> cache{};
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  if (dev >= 0 && dev < 64) {
    if (const int hit = cache[dev].load(std::memory_order_acquire)) return hit - 1;
  }
  int val = 0;
  if (cudaDeviceGetAttribute(&val, Attr, dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  if (dev >= 0 && dev < 64) cache[dev].store(val + 1, std::memory_order_release);
  return val;
}

inline int device_sm_count(int dev = -1) { return device_attr<cudaDevAttrMultiProcessorCount>(dev); }

inline int device_smem_per_sm(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerMultiprocessor>(dev); }

inline int device_smem_per_block_optin(int dev = -1) { return device_attr<cudaDevAttrMaxSharedMemoryPerBlockOptin>(dev); }

inline std::size_t device_l2_bytes(int dev = -1) {
  const int bytes = device_attr<cudaDevAttrL2CacheSize>(dev);
  return bytes > 0 ? std::size_t(bytes) : 0;
}

inline int device_cc(int dev = -1) {
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  const int major = device_attr<cudaDevAttrComputeCapabilityMajor>(dev);
  if (major <= 0) return 0;
  return major * 10 + device_attr<cudaDevAttrComputeCapabilityMinor>(dev);
}

inline bool device_has_fp8(int dev = -1) {
#if defined(TELA_ROCM)
  (void)dev;
  return false;
#else
  return device_cc(dev) >= 89;
#endif
}

inline bool device_has_fp4(int dev = -1) {
#if defined(TELA_ROCM)
  (void)dev;
  return false;
#else
  const int cc = device_cc(dev);
  return cc == 120 || cc == 121;
#endif
}

inline bool device_supports_pdl(int dev = -1) {
#if defined(TELA_ROCM)
  (void)dev;
  return false;
#else
  return device_attr<cudaDevAttrComputeCapabilityMajor>(dev) >= 9;
#endif
}

}
