#include "kernels/common/l2.h"
#include "core/check.h"
#include "core/os.h"
#include "kernels/common/l2.cuh"
#include "tela_cuda_archs.h"

#ifndef TELA_CUDA_ARCHITECTURES_STR
#define TELA_CUDA_ARCHITECTURES_STR ""
#endif

namespace tela::l2 {
namespace {

__global__ void kernel_image_probe() {}

}

bool hints_enabled() {
  return TELA_L2_HINTS != 0;
}

int cuda_toolkit_version() {
#if defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__)
  return __CUDACC_VER_MAJOR__ * 1000 + __CUDACC_VER_MINOR__ * 10;
#else
  return CUDART_VERSION;
#endif
}

std::string_view compiled_cuda_architectures() noexcept {
  return TELA_CUDA_ARCHITECTURES_STR;
}

KernelProbe probe_kernel_image(int device) noexcept {
  if (!os::has_cuda_driver()) {
    return KernelProbe{.ok = false,
                       .error_code = int(cudaErrorInsufficientDriver),
                       .error_name = "cudaErrorInsufficientDriver"};
  }

  auto fail = [](cudaError_t err, bool missing = false) noexcept {
    (void)cudaGetLastError();
    const char* name = cudaGetErrorName(err);
    return KernelProbe{.ok = false, .error_code = int(err), .error_name = name ? name : "cuda_error", .missing_image = missing};
  };

  if (device < 0) return fail(cudaErrorInvalidDevice);
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err == cudaSuccess && count <= 0) err = cudaErrorNoDevice;
  if (err == cudaSuccess && device >= count) err = cudaErrorInvalidDevice;
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return fail(err);
  }

  int prev = -1;
  const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
  if (!have_prev) (void)cudaGetLastError();
  const ScopeGuard restore([&] {
    if (have_prev && cudaSetDevice(prev) != cudaSuccess) (void)cudaGetLastError();
  });

  if (const cudaError_t set_err = cudaSetDevice(device); set_err != cudaSuccess) {
    (void)cudaGetLastError();
    return fail(set_err);
  }

  cudaFuncAttributes attr{};
  err = cudaFuncGetAttributes(&attr, kernel_image_probe);
  if (err == cudaSuccess) return {.ok = true};
  const bool missing = err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidPtx ||
                       err == cudaErrorUnsupportedPtxVersion;
  return fail(err, missing);
}

}
