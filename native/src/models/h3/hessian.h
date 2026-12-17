#pragma once

#include "models/h3/layout.h"
#include "models/common/hessian.h"
#include "models/h3/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace tela::model::hessian {

enum class Modality : std::uint8_t { video = 0, audio = 1 };

inline bool is_audio_kind(layout::Kind kind) {
  return kind == layout::Kind::audio || kind == layout::Kind::cond_audio || kind == layout::Kind::ref_audio;
}

inline std::vector<std::string> av_group_names() { return {"video", "audio"}; }

inline void record_layout(Capture& cap, int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                          const layout::Layout& layout, cudaStream_t stream) {
  std::vector<GroupSpan> spans;
  spans.reserve(layout.segments.size());
  for (const auto& seg : layout.segments) {
    const int sb = seg.begin < int(layout.engine_row.size()) ? layout.engine_row[seg.begin] : seg.begin;
    const int se = sb + (seg.end - seg.begin);
    spans.push_back({sb, se, is_audio_kind(seg.kind) ? int(Modality::audio) : int(Modality::video)});
  }
  cap.record_spans(layer_idx, x_dev, rows, row_offset, spans, stream);
}

}
