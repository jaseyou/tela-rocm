#pragma once

#ifndef TELA_ROCM
#define TELA_ROCM 1
#endif

#include <hip/hip_runtime.h>

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#endif

// Error types & codes
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInvalidDevicePointer hipErrorInvalidDevicePointer
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorInsufficientDriver hipErrorInsufficientDriver
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorStreamCaptureImplicit hipErrorStreamCaptureImplicit
#define cudaErrorCapturedEvent hipErrorCapturedEvent
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorInvalidPtx hipErrorInvalidImage
#define cudaErrorUnsupportedPtxVersion hipErrorInvalidImage

#define cudaGetErrorString hipGetErrorString
#define cudaGetErrorName hipGetErrorName
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError

// Streams
#define cudaStream_t hipStream_t
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamQuery hipStreamQuery
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated hipStreamCaptureStatusInvalidated
#define cudaStreamCaptureMode hipStreamCaptureMode
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamGetCaptureInfo hipStreamGetCaptureInfo

// Events
#define cudaEvent_t hipEvent_t
#define cudaEventDefault hipEventDefault
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery

// Graphs
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphNode_t hipGraphNode_t
#define cudaGraphExecUpdateResult hipGraphExecUpdateResult
#define cudaGraphExecUpdateSuccess hipGraphExecUpdateSuccess
#ifdef __cplusplus
inline hipError_t tela_cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
  return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t tela_cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, hipGraphNode_t* err_node,
                                            char* log_buf, std::size_t buf_size) {
  return hipGraphInstantiate(exec, graph, err_node, log_buf, buf_size);
}
#define cudaGraphInstantiate tela_cudaGraphInstantiate
#else
#define cudaGraphInstantiate hipGraphInstantiate
#endif
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExecUpdate hipGraphExecUpdate
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaDeviceGraphMemTrim hipDeviceGraphMemTrim
#define cudaErrorUnknown hipErrorUnknown

// Memory management
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocWriteCombined hipHostMallocWriteCombined
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyKind hipMemcpyKind
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemGetInfo hipMemGetInfo
#define cudaPointerAttributes hipPointerAttribute_t
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeUnregistered hipMemoryTypeUnregistered

// Device & properties
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceReset hipDeviceReset
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceAttribute_t hipDeviceAttribute_t
#define cudaDeviceAttr hipDeviceAttribute_t
#define CUDART_VERSION 0
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMaxThreadsPerBlock hipDeviceAttributeMaxThreadsPerBlock
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaDevAttrPersistingL2CacheMaxSize hipDeviceAttributeL2CacheSize
#define cudaFuncAttributes hipFuncAttributes
#ifdef __cplusplus
template <typename T>
inline hipError_t tela_cudaFuncSetAttribute(T* func, hipFuncAttribute attr, int value) {
  return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename T>
inline hipError_t tela_cudaFuncGetAttributes(hipFuncAttributes* attr, T* func) {
  return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}
#define cudaFuncSetAttribute tela_cudaFuncSetAttribute
#define cudaFuncGetAttributes tela_cudaFuncGetAttributes
#else
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncGetAttributes hipFuncGetAttributes
#endif
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutDefault 0
#define cudaSharedmemCarveoutMaxShared 100
#define cudaSharedmemCarveoutMaxL1 0
#ifndef __trap
#define __trap() __builtin_trap()
#endif
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess

// Device-side helpers missing or differently named in HIP
#if defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
  return *ptr;
}
template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
  return *ptr;
}
template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T val) {
  *ptr = val;
}
template <typename T>
__device__ __forceinline__ void __stcg(T* ptr, T val) {
  *ptr = val;
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
  int acc = c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int va = static_cast<signed char>((static_cast<unsigned int>(a) >> (8 * i)) & 0xFFu);
    const int vb = static_cast<signed char>((static_cast<unsigned int>(b) >> (8 * i)) & 0xFFu);
    acc += va * vb;
  }
  return acc;
}
__device__ __forceinline__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
  unsigned int acc = c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned int va = (a >> (8 * i)) & 0xFFu;
    const unsigned int vb = (b >> (8 * i)) & 0xFFu;
    acc += va * vb;
  }
  return acc;
}
__device__ __forceinline__ int __dp4a(char4 a, char4 b, int c) {
  return c + int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);
}
__device__ __forceinline__ unsigned int __dp4a(uchar4 a, uchar4 b, unsigned int c) {
  return c + unsigned(a.x) * unsigned(b.x) + unsigned(a.y) * unsigned(b.y) +
         unsigned(a.z) * unsigned(b.z) + unsigned(a.w) * unsigned(b.w);
}

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned int /*mask*/, T var, int srcLane, int width = 32) {
  return __shfl(var, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int /*mask*/, T var, int laneMask, int width = 32) {
  return __shfl_xor(var, laneMask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int /*mask*/, T var, unsigned int delta, int width = 32) {
  return __shfl_down(var, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int /*mask*/, T var, unsigned int delta, int width = 32) {
  return __shfl_up(var, delta, width);
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int pred) {
  return static_cast<unsigned int>(__ballot(pred)) & mask;
}
__device__ __forceinline__ int __any_sync(unsigned int mask, int pred) {
  return (static_cast<unsigned int>(__ballot(pred)) & mask) != 0u;
}
__device__ __forceinline__ int __all_sync(unsigned int mask, int pred) {
  return (static_cast<unsigned int>(__ballot(pred)) & mask) == mask;
}
__device__ __forceinline__ void __syncwarp(unsigned int /*mask*/) {
  __syncwarp();
}
#endif
