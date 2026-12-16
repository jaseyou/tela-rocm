#include "models/h3/anti_burn.h"

#include "core/check.h"

#include <algorithm>

namespace tela::model {
namespace {

__global__ void damp_context_hf_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                       int span, int hp, int wp, int hidden_dim, float strength) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int spatial_idx = blockIdx.y;
  const int ti = blockIdx.z;
  if (d >= hidden_dim || spatial_idx >= hp * wp || ti >= span) return;

  const int y = spatial_idx / wp;
  const int x = spatial_idx % wp;
  const int y0 = y > 0 ? y - 1 : 0;
  const int y2 = y + 1 < hp ? y + 1 : hp - 1;
  const int x0 = x > 0 ? x - 1 : 0;
  const int x2 = x + 1 < wp ? x + 1 : wp - 1;

  const std::size_t frame_stride = std::size_t(hp) * wp * hidden_dim;
  const __nv_bfloat16* frame = src + std::size_t(ti) * frame_stride;

  auto at = [&](int yy, int xx) -> float {
    return __bfloat162float(frame[(std::size_t(yy) * wp + xx) * hidden_dim + d]);
  };

  const float center = at(y, x);
  const float smooth = (at(y0, x0) + at(y0, x) + at(y0, x2) +
                        at(y, x0) + center + at(y, x2) +
                        at(y2, x0) + at(y2, x) + at(y2, x2)) *
                       (1.0f / 9.0f);
  const float fine = center - smooth;

  // 从最旧前缀步 (1.0x) 线性衰减至贴近切缝步 (0.35x)，8 层中后块复合总阻尼安全受控
  const float taper = (span <= 1) ? 0.5f : (1.0f - 0.65f * (float(ti) / float(span - 1)));
  float hf_retain = 1.0f - (0.045f * strength) * taper;
  if (hf_retain < 0.85f) hf_retain = 0.85f;
  if (hf_retain > 1.0f) hf_retain = 1.0f;

  const float updated = smooth + fine * hf_retain;
  dst[(std::size_t(ti) * hp * wp + spatial_idx) * hidden_dim + d] = __float2bfloat16(updated);
}

}  // namespace

void damp_context_tokens_hf_gpu(__nv_bfloat16* video_h, __nv_bfloat16* scratch_buf, int video_t, int hp, int wp,
                                int hidden_dim, int prefix_t, float strength, bool skip_first, cudaStream_t stream) {
  if (!video_h || !scratch_buf || strength <= 0.f || prefix_t <= 0 || hp < 2 || wp < 2 || hidden_dim <= 0) return;
  const int start_step = (skip_first && prefix_t > 1) ? 1 : 0;
  const int end_step = std::min(prefix_t, video_t);
  const int span = end_step - start_step;
  if (span <= 0) return;

  const std::size_t frame_elems = std::size_t(hp) * wp * hidden_dim;
  __nv_bfloat16* target = video_h + std::size_t(start_step) * frame_elems;
  const std::size_t span_bytes = std::size_t(span) * frame_elems * sizeof(__nv_bfloat16);

  const dim3 block(256, 1, 1);
  const dim3 grid((hidden_dim + 255) / 256, hp * wp, span);
  damp_context_hf_kernel<<<grid, block, 0, stream>>>(target, scratch_buf, span, hp, wp, hidden_dim,
                                                     std::clamp(strength, 0.f, 1.f));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(target, scratch_buf, span_bytes, cudaMemcpyDeviceToDevice, stream));
}

}  // namespace tela::model
