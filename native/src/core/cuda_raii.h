#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace tela::gpu {

class Stream {
 public:
  Stream() = default;
  explicit Stream(bool non_blocking, bool drain_on_destroy = false, bool high_priority = false)
      : drain_(drain_on_destroy) {
    if (high_priority) {
      int least = 0;
      int greatest = 0;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
      const unsigned flags = non_blocking ? cudaStreamNonBlocking : cudaStreamDefault;
      CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, flags, greatest));
    } else if (non_blocking) {
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    } else {
      CUDA_CHECK(cudaStreamCreate(&stream_));
    }
  }
  ~Stream() noexcept { reset(); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& o) noexcept : stream_(std::exchange(o.stream_, nullptr)), drain_(std::exchange(o.drain_, false)) {}
  Stream& operator=(Stream&& o) noexcept {
    if (this != &o) {
      reset();
      stream_ = std::exchange(o.stream_, nullptr);
      drain_ = std::exchange(o.drain_, false);
    }
    return *this;
  }

  static Stream create(bool non_blocking = true, bool drain_on_destroy = false, bool high_priority = false) {
    return Stream(non_blocking, drain_on_destroy, high_priority);
  }

  void reset() noexcept {
    if (stream_) {
      if (drain_) drain_teardown(stream_);
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    drain_ = false;
  }

  cudaStream_t get() const noexcept { return stream_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }
  operator cudaStream_t() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool drain_ = false;
};

class Event {
 public:
  Event() = default;
  explicit Event(unsigned flags) { CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags)); }
  ~Event() noexcept { reset(); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&& o) noexcept : event_(std::exchange(o.event_, nullptr)) {}
  Event& operator=(Event&& o) noexcept {
    if (this != &o) {
      reset();
      event_ = std::exchange(o.event_, nullptr);
    }
    return *this;
  }

  static Event create(unsigned flags = cudaEventDisableTiming) { return Event(flags); }

  void reset() noexcept {
    if (event_) {
      cudaEventDestroy(event_);
      event_ = nullptr;
    }
  }

  void record(cudaStream_t s) const {
    if (!event_) throw std::logic_error("gpu::Event::record: empty event");
    CUDA_CHECK(cudaEventRecord(event_, s));
  }
  void wait_on(cudaStream_t s) const {
    if (!event_) throw std::logic_error("gpu::Event::wait_on: empty event");
    CUDA_CHECK(cudaStreamWaitEvent(s, event_));
  }
  void sync() const {
    if (!event_) throw std::logic_error("gpu::Event::sync: empty event");
    CUDA_CHECK(cudaEventSynchronize(event_));
  }
  void sync_nothrow() const noexcept {
    if (event_) cudaEventSynchronize(event_);
  }
  bool query() const {
    if (!event_) throw std::logic_error("gpu::Event::query: empty event");
    const cudaError_t status = cudaEventQuery(event_);
    if (status == cudaSuccess) return true;
    if (status == cudaErrorNotReady) return false;
    CUDA_CHECK(status);
    return false;
  }

  cudaEvent_t get() const noexcept { return event_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }
  operator cudaEvent_t() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

inline void sync_download(const Event& ev) { ev.sync(); }
inline void sync_stage(const Event& ev) { ev.sync(); }
inline void sync_setup(const Event& ev) { ev.sync(); }
inline void sync_diagnostic(const Event& ev) { ev.sync(); }
inline void drain_teardown(const Event& ev) noexcept { ev.sync_nothrow(); }

class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(cudaStream_t s) noexcept : stream_(s) {}
  ~StreamSyncGuard() noexcept { sync(); }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;

  void dismiss() noexcept { synced_ = true; }
  void sync() noexcept {
    if (synced_) return;
    synced_ = true;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream_, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone)
      drain_teardown(stream_);
  }

 private:
  cudaStream_t stream_ = nullptr;
  bool synced_ = false;
};

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    if (device < 0) return;
    CUDA_CHECK(cudaGetDevice(&prev_));
    if (prev_ != device) { CUDA_CHECK(cudaSetDevice(device)); switched_ = true; }
  }
  ~DeviceGuard() noexcept { if (switched_) (void)cudaSetDevice(prev_); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
 private:
  int prev_ = -1;
  bool switched_ = false;
};

struct NothrowDeviceGuard {
  explicit NothrowDeviceGuard(int device) noexcept {
    if (device < 0) return;
    if (cudaGetDevice(&prev_) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (prev_ != device) {
      if (cudaSetDevice(device) == cudaSuccess) switched_ = true;
      else (void)cudaGetLastError();
    }
  }
  ~NothrowDeviceGuard() noexcept {
    if (switched_) (void)cudaSetDevice(prev_);
  }
  NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
  NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

 private:
  int prev_ = -1;
  bool switched_ = false;
};

inline void copy_d2d(void* dst, const void* src, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
}

}
