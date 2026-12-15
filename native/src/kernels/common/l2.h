#pragma once

#include <string_view>

namespace tela::l2 {

struct KernelProbe {
  bool ok = false;
  int error_code = 0;
  const char* error_name = nullptr;
  bool missing_image = false;
};

bool hints_enabled();
int cuda_toolkit_version();
std::string_view compiled_cuda_architectures() noexcept;
KernelProbe probe_kernel_image(int device) noexcept;

}
