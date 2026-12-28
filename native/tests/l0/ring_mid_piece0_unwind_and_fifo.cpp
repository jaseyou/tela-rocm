#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using check::require;
using tela::Arena;
using tela::Copy;
using tela::Pieces;
using tela::Pinned;
using tela::Ring;

constexpr std::size_t k_slot_bytes = std::size_t(1) << 20;

void test_non_feeder_mid_piece0_unwind_drains_copy_stream() {
  auto stream = tela::gpu::Stream::create(false, true);
  {
    Pinned host(k_slot_bytes);
    std::memset(host.data(), 0xA5, k_slot_bytes);

    Arena dev;
    dev.resize(2 * k_slot_bytes);
    auto* dev_ptr = static_cast<std::byte*>(dev.at(0));

    Pieces pieces;
    pieces.slot_bytes = k_slot_bytes;
    pieces.copies.push_back({
        Copy{host.data(), 0, k_slot_bytes / 2},
        Copy{nullptr, k_slot_bytes / 2, 64},
    });

    Ring ring(pieces, 2, dev_ptr, stream);
    bool threw = false;
    try {
      (void)ring.acquire(0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "copy 1 with null host ptr must throw mid-upload_piece(0)");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void test_out_of_order_release_nothrow_fifo_drain() {
  constexpr int k_pieces = 6;
  Pinned host(std::size_t(k_pieces) * k_slot_bytes);
  for (int p = 0; p < k_pieces; ++p) {
    std::memset(host.data() + std::size_t(p) * k_slot_bytes, 0x10 + p, k_slot_bytes);
  }
  Pieces pieces = Pieces::uniform(host.data(), k_slot_bytes, k_pieces);

  Arena dev;
  dev.resize(2 * k_slot_bytes);
  auto* dev_ptr = static_cast<std::byte*>(dev.at(0));
  auto stream = tela::gpu::Stream::create(false, true);
  Pinned verify_a(k_slot_bytes);
  Pinned verify_b(k_slot_bytes);

  {
    Ring ring(pieces, 2, dev_ptr, stream);
    const std::byte* p0 = ring.acquire(0);
    const std::byte* p1 = ring.acquire(1);
    require(p0 != nullptr && p1 != nullptr && p0 != p1, "acquired pieces 0 and 1");

    ring.release_nothrow(1);
    bool blocked_before_p0 = false;
    try {
      (void)ring.acquire(2);
    } catch (const std::logic_error&) {
      blocked_before_p0 = true;
    }
    require(blocked_before_p0, "piece 2 must remain blocked while piece 0 is still unreleased");

    ring.release_nothrow(0);

    const std::byte* p2 = ring.acquire(2);
    const std::byte* p3 = ring.acquire(3);
    CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), p2, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(verify_b.data(), p3, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(verify_a.data(), pieces.copies[2][0].host, k_slot_bytes) == 0, "piece 2 payload mismatch");
    require(std::memcmp(verify_b.data(), pieces.copies[3][0].host, k_slot_bytes) == 0, "piece 3 payload mismatch");

    ring.release_nothrow(3);
    ring.release(2);

    const std::byte* p4 = ring.acquire(4);
    const std::byte* p5 = ring.acquire(5);
    CUDA_CHECK(cudaMemcpyAsync(verify_a.data(), p4, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(verify_b.data(), p5, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(verify_a.data(), pieces.copies[4][0].host, k_slot_bytes) == 0, "piece 4 payload mismatch");
    require(std::memcmp(verify_b.data(), pieces.copies[5][0].host, k_slot_bytes) == 0, "piece 5 payload mismatch");

    ring.release_nothrow(5);
    ring.release_nothrow(4);
  }

  {
    Ring ring(pieces, 2, dev_ptr, stream);
    (void)ring.acquire(0);
    (void)ring.acquire(1);
    bool threw_ooo = false;
    try {
      ring.release(1);
    } catch (const std::logic_error&) {
      threw_ooo = true;
    }
    require(threw_ooo, "throwing Ring::release(1) out-of-order must still enforce check_release");
    ring.release(0);
    ring.release(1);
  }
}

void test_pageable_staged_ring_and_heap_fallback() {
  auto stream = tela::gpu::Stream::create(false, true);
  check::EnvGuard pin_limit("TELA_HOST_PIN_LIMIT_MB");

  // 1. Multi-copy null host ptr must throw std::invalid_argument under staged Ring (both pinned & pin-failed modes).
  for (const char* limit_mb : {"64", "0"}) {
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", limit_mb);
    auto host = Pinned::unpinned(k_slot_bytes);
    std::memset(host->data(), 0x5A, k_slot_bytes);
    Arena dev;
    dev.resize(2 * k_slot_bytes);
    auto* dev_ptr = static_cast<std::byte*>(dev.at(0));

    Pieces bad_pieces;
    bad_pieces.slot_bytes = k_slot_bytes;
    bad_pieces.copies.push_back({
        Copy{host->data(), 0, k_slot_bytes / 2},
        Copy{nullptr, k_slot_bytes / 2, 64},
    });
    tela::PinnedUploader uploader("test_stage_null", k_slot_bytes, 2, true);
    Ring ring(bad_pieces, 2, dev_ptr, stream, &uploader, true);
    bool threw = false;
    try {
      (void)ring.acquire(0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, std::string("staged multi-copy null host ptr must throw (limit=") + limit_mb + ")");
  }

  // 2. Single-copy & multi-copy pageable Ring roundtrip + early-exit unwind.
  for (const char* limit_mb : {"64", "0"}) {
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", limit_mb);
    constexpr int k_pieces = 4;
    auto host = Pinned::unpinned(std::size_t(k_pieces) * k_slot_bytes);
    for (int p = 0; p < k_pieces; ++p)
      std::memset(host->data() + std::size_t(p) * k_slot_bytes, 0x30 + p, k_slot_bytes);

    Pieces pieces;
    pieces.slot_bytes = k_slot_bytes;
    for (int p = 0; p < k_pieces; ++p) {
      const std::byte* base = host->data() + std::size_t(p) * k_slot_bytes;
      if ((p & 1) == 0) {
        pieces.copies.push_back({Copy{base, 0, k_slot_bytes}});
      } else {
        pieces.copies.push_back({Copy{base, 0, k_slot_bytes / 2}, Copy{base + k_slot_bytes / 2, k_slot_bytes / 2, k_slot_bytes / 2}});
      }
    }

    Arena dev;
    dev.resize(2 * k_slot_bytes);
    auto* dev_ptr = static_cast<std::byte*>(dev.at(0));
    tela::PinnedUploader uploader("test_stage_rt", k_slot_bytes, 2, true);
    std::vector<std::byte> back(k_slot_bytes);
    {
      Ring ring(pieces, 2, dev_ptr, stream, &uploader, true);
      ring.prefetch();
      for (int p = 0; p < k_pieces; ++p) {
        auto g = ring.lease(p);
        CUDA_CHECK(cudaMemcpyAsync(back.data(), g.ptr, k_slot_bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::memcmp(back.data(), host->data() + std::size_t(p) * k_slot_bytes, k_slot_bytes) == 0,
                "staged pageable Ring payload mismatch");
      }
    }
    {
      // Early unwind after prefetch without consuming all pieces.
      Ring ring(pieces, 2, dev_ptr, stream, &uploader, true);
      ring.prefetch();
      auto g0 = ring.lease(0);
      require(g0.ptr != nullptr, "early unwind piece 0");
    }
  }

  // 3. PinnedUploader step-down (32 -> 16 -> 8 MiB) & release_staging restores requested slot size.
  {
    constexpr std::size_t k_mib = std::size_t(1) << 20;
    const std::size_t baseline = Pinned::total_pinned_bytes();
    const std::size_t align_pad = 2 * tela::PinnedUploader::k_direct_align_bytes;
    Arena dev;
    dev.resize(k_mib);
    std::vector<std::byte> src(k_mib, std::byte{0x42});
    tela::PinnedUploader up("test_stepdown", 32 * k_mib, 2, true);

    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "40");  // < 2*32 MiB, >= 2*16 MiB
    up.upload(dev.at(0), src.data(), src.size(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(up.ready(), "stepdown uploader must succeed at 2x16 MiB under 40 MiB pin cap");
    require(Pinned::total_pinned_bytes() == baseline + 2 * (16 * k_mib + align_pad),
            "stepdown uploader should select 2x16 MiB under 40 MiB pin cap");
    up.release_staging();
    require(Pinned::total_pinned_bytes() == baseline, "release_staging must free stepped-down 16 MiB slots");

    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "20");  // < 2*16 MiB, >= 2*8 MiB
    up.upload(dev.at(0), src.data(), src.size(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(up.ready(), "stepdown uploader must succeed at 2x8 MiB under 20 MiB pin cap");
    require(Pinned::total_pinned_bytes() == baseline + 2 * (8 * k_mib + align_pad),
            "stepdown uploader should select 2x8 MiB under 20 MiB pin cap");
    up.release_staging();
    require(Pinned::total_pinned_bytes() == baseline, "release_staging must free stepped-down 8 MiB slots");

    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "128");  // >= 2*32 MiB
    up.upload(dev.at(0), src.data(), src.size(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(up.ready(), "release_staging must allow re-acquiring full 2x32 MiB slots");
    require(Pinned::total_pinned_bytes() == baseline + 2 * (32 * k_mib + align_pad),
            "release_staging must restore requested 2x32 MiB slot size");
    up.release_staging();
    require(Pinned::total_pinned_bytes() == baseline, "final release_staging must return to baseline");
  }

  // 4. Heap partial-pin expansion failure must drop stale partial pin, expose staging_uploader() only,
  //    and recover full-tail pin when budget permits (including move semantics).
  {
    constexpr std::size_t k_mib = std::size_t(1) << 20;
    tela::Heap heap;
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "24");
    heap.reserve_host(32 * k_mib, 16 * k_mib);  // 16 MiB tail fits under 24 MiB cap
    require(heap.host_is_pinned() && heap.host_pinned_offset() == 16 * k_mib, "initial 16 MiB tail pin should succeed");
    require(heap.stream_uploader() == nullptr && heap.staging_uploader() == nullptr, "pinned tail needs no uploader");

    // Expand tail to 32 MiB under 24 MiB cap -> must fail, drop stale 16 MiB pin, and create fallback staging uploader.
    heap.pin_host_tail(0);
    require(!heap.host_is_pinned() && heap.host_pinned_bytes() == 0,
            "failed tail pin expansion must not retain stale partial pin");
    require(heap.stream_uploader() == nullptr, "pageable fallback must not leak through stream_uploader()");
    require(heap.staging_uploader() != nullptr, "pageable fallback must be exposed via staging_uploader()");

    // Move preserves fallback state cleanly.
    tela::Heap moved(std::move(heap));
    require(moved.stream_uploader() == nullptr && moved.staging_uploader() != nullptr, "moved heap preserves fallback");

    // Increasing pin limit allows full-tail repin and cleans up the fallback uploader.
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "64");
    moved.pin_host_tail(0);
    require(moved.host_is_pinned() && moved.host_pinned_offset() == 0 && moved.host_pinned_bytes() >= 32 * k_mib,
            "full-tail repin should succeed once pin limit allows");
    require(moved.staging_uploader() == nullptr, "successful full-tail repin must destroy fallback uploader");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

int main() {
  return test_gpu::run("ring_mid_piece0_unwind_and_fifo", [] {
    test_gpu::VramScope vram;
    test_non_feeder_mid_piece0_unwind_drains_copy_stream();
    test_out_of_order_release_nothrow_fifo_drain();
    test_pageable_staged_ring_and_heap_fallback();
    vram.check_clean("ring_mid_piece0_unwind_and_fifo");
  });
}
