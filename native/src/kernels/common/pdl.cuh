#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace tela::kernels {

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() { pdl_launch_dependents(); }

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Opaque zero trip bound prevents ptxas from sinking independent weight LDGs past griddepcontrol.wait.
__device__ __forceinline__ void pdl_wait_fenced(std::uint32_t zero_opaque) {
#if __CUDA_ARCH__ >= 900
#pragma unroll 1
  for (std::uint32_t i = 0; i <= zero_opaque; ++i) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#else
  (void)zero_opaque;
#endif
}

// Volatile memory-clobber loads prevent ptxas from hoisting dependent activation/state reads above pdl_wait.
__device__ __forceinline__ uint4 pdl_load_dep_u4(const void* ptr) {
#if defined(__CUDA_ARCH__)
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
#else
  return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ int pdl_load_dep_i32(const int* ptr) {
#if defined(__CUDA_ARCH__)
  int v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ std::int64_t pdl_load_dep_i64(const std::int64_t* ptr) {
#if defined(__CUDA_ARCH__)
  long long v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return static_cast<std::int64_t>(v);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ std::uint32_t atomic_add_acq_rel(std::uint32_t* addr, std::uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  std::uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
#else
  return atomicAdd(addr, val);
#endif
}

template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem_bytes,
                       cudaStream_t stream, bool enable_pdl, Args&&... args) {
#if defined(TELA_ROCM)
  (void)enable_pdl;
  kernel<<<grid, block, smem_bytes, stream>>>(std::forward<Args>(args)...);
  return cudaGetLastError();
#else
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1]{};
  if (enable_pdl) {
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#endif
}

}
