#pragma once

#ifndef TELA_W4A4_BUILDING_SHARED
#include "core/perf.h"
#endif

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace tela::kernels {

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Opaque zero trip bound prevents ptxas from sinking independent weight LDGs past griddepcontrol.wait.
__device__ __forceinline__ void pdl_wait_fenced(std::uint32_t zero_opaque) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#pragma unroll 1
  for (std::uint32_t i = 0; i <= zero_opaque; ++i) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#else
  (void)zero_opaque;
#endif
}

__device__ __forceinline__ int fetch_next_tile(std::uint32_t* tile_counter, int total_tiles, int* next_tile_s,
                                               int tid) {
  if (tid == 0) *next_tile_s = tile_counter ? int(atomicAdd(tile_counter, 1u) + gridDim.x) : total_tiles;
  __syncthreads();
  return *next_tile_s;
}

template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem_bytes,
                       cudaStream_t stream, bool enable_pdl, Args&&... args) {
#if !defined(TELA_ROCM) && CUDART_VERSION >= 12040
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1]{};
#ifndef TELA_W4A4_BUILDING_SHARED
  const bool run_pdl = enable_pdl && !perf::state().pdl.force_off.load(std::memory_order_relaxed);
#else
  const bool run_pdl = enable_pdl;
#endif
  if (run_pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#ifndef TELA_W4A4_BUILDING_SHARED
  if (run_pdl && err == cudaSuccess) perf::state().pdl.record_launch();
#endif
  return err;
#else
  (void)enable_pdl;
  kernel<<<grid, block, smem_bytes, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
#endif
}

}
