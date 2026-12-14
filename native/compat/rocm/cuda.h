#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

using CUresult = hipError_t;
using CUdeviceptr = hipDeviceptr_t;
using CUmemGenericAllocationHandle = hipMemGenericAllocationHandle_t;
#define CUDA_SUCCESS hipSuccess
