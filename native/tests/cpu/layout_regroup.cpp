#include "check.h"
#include "models/h3/layout.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace tela;
using layout::Kind;
using layout::Segment;

namespace {

struct Input {
  std::vector<Segment> segments;
  std::vector<double> positions;
  std::vector<std::uint8_t> tags;
};

struct Spec {
  Kind kind;
  int rows, t = 0, h = 0, w = 0;
};

Input make(const std::vector<Spec>& specs) {
  Input in;
  int row = 0;
  for (const Spec& s : specs) {
    in.segments.push_back({row, row + s.rows, s.kind, s.t, s.h, s.w});
    row += s.rows;
  }
  for (int r = 0; r < row; ++r) in.positions.insert(in.positions.end(), {double(r), 2.0 * r, -double(r)});
  in.tags.assign(in.segments.front().end, 1);
  return in;
}

layout::Layout regroup(const Input& in) { return layout::regroup(in.segments, in.positions, in.tags); }

int rank_of(const Segment& s) {
  switch (s.kind) {
    case Kind::text: return 0;
    case Kind::audio: return 1;
    case Kind::video: return 2;
    case Kind::cond: return 3;
    case Kind::cond_audio: return 4;
    case Kind::ref_img: return s.t > 1 ? 5 : 6;
    case Kind::ref_audio: return 7;
  }
  return -1;
}

void check_regroup(const Input& in, const layout::Layout& out) {
  const auto& segments = in.segments;
  std::vector<int> order(segments.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank_of(segments[a]) < rank_of(segments[b]); });
  check::require(out.rows == segments.back().end && int(out.engine_row.size()) == out.rows, "rows");
  int offset = 0, reusable = out.rows;
  for (int i : order) {
    if (rank_of(segments[i]) >= 6) reusable = std::min(reusable, offset);
    for (int r = segments[i].begin; r < segments[i].end; ++r, ++offset)
      check::require(out.engine_row[r] == offset, "segment " + std::to_string(i) + " row " + std::to_string(r) + " goes to engine row " + std::to_string(out.engine_row[r]) + ", expected " + std::to_string(offset));
  }
  check::require(out.reusable_begin == reusable, "reusable_begin " + std::to_string(out.reusable_begin) + ", expected " + std::to_string(reusable));
  for (int r = 0; r < out.rows; ++r)
    check::require(std::memcmp(&out.positions[std::size_t(out.engine_row[r]) * 3], &in.positions[std::size_t(r) * 3], 3 * sizeof(double)) == 0,
                   "the position of row " + std::to_string(r) + " moves with it");
  check::require(out.tags == in.tags && out.segments.size() == segments.size() && out.segments[1].begin == segments[1].begin, "tags and segments are kept as given");
}

void expect_throw(const char* what, const Input& in, const std::string& part) {
  const std::string message = check::error_of([&] { regroup(in); });
  check::require(message.find(part) != std::string::npos, std::string(what) + ": expected a throw naming \"" + part + "\", got \"" + message + "\"");
}

}  // namespace

int main() {
  return check::run("layout_regroup", [] {
    {
      for (int mask = 0; mask < 32; ++mask) {
        std::vector<Spec> specs = {{Kind::text, 6}};
        if (mask & 1) specs.push_back({Kind::cond, 8, 2, 2, 2});
        if (mask & 2) specs.push_back({Kind::cond_audio, 4});
        if (mask & 4) specs.push_back({Kind::ref_img, 6, 1, 2, 3});
        if (mask & 8) specs.push_back({Kind::ref_img, 12, 3, 2, 2});
        if (mask & 16) specs.push_back({Kind::ref_audio, 2});
        specs.push_back({Kind::audio, 4});
        specs.push_back({Kind::video, 12, 3, 2, 2});
        const Input in_m = make(specs);
        const layout::Layout out_m = regroup(in_m);
        check_regroup(in_m, out_m);
        check::require(0 <= out_m.ref_video_begin && out_m.ref_video_begin <= out_m.ref_video_end &&
                           out_m.ref_video_end <= out_m.rows,
                       "mask=" + std::to_string(mask) + " ref_video bounds");
        for (const Segment& s : out_m.segments)
          for (int r = s.begin; r < s.end; ++r) {
            const int e = out_m.engine_row[r];
            check::require((e >= out_m.ref_video_begin && e < out_m.ref_video_end) == (s.kind == Kind::ref_img),
                           "mask=" + std::to_string(mask) + " ref_video must match ref_img rows exactly");
          }
      }
      Input pcrg = make({{Kind::text, 6}, {Kind::cond, 6, 2, 2, 2}, {Kind::ref_img, 6, 1, 2, 3},
                         {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
      pcrg.segments[1].is_sparse = true;
      const layout::Layout pcrg_out = regroup(pcrg);
      check::require(pcrg_out.ref_video_end - pcrg_out.ref_video_begin == 12,
                     "PCRG sparse cond + sheet covers cond + sheet contiguously");
      Input pcrg_g = make({{Kind::text, 6}, {Kind::cond, 6, 2, 2, 2}, {Kind::ref_img, 12, 3, 2, 2},
                           {Kind::ref_img, 6, 1, 2, 3}, {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
      pcrg_g.segments[1].is_sparse = true;
      const layout::Layout pcrg_g_out = regroup(pcrg_g);
      check::require(pcrg_g_out.ref_video_end - pcrg_g_out.ref_video_begin == 24,
                     "PCRG sparse cond + guide + sheet covers all three contiguously");
    }
    const Input all = make({{Kind::text, 6}, {Kind::cond, 8, 2, 2, 2}, {Kind::cond_audio, 4}, {Kind::ref_img, 6, 1, 2, 3},
                            {Kind::ref_audio, 2}, {Kind::ref_img, 12, 3, 2, 2}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::ref_img, 4, 2, 1, 2},
                            {Kind::audio, 4}, {Kind::video, 12, 3, 2, 2}});
    check_regroup(all, regroup(all));

    const std::vector<Spec> valid = {{Kind::text, 4}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::ref_audio, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}};
    check_regroup(make(valid), regroup(make(valid)));
    Input in = make(valid);
    in.segments[2].begin -= 1;
    expect_throw("overlap", in, "does not continue");
    in = make(valid);
    in.segments[2].begin += 1;
    expect_throw("gap", in, "does not continue");
    expect_throw("empty segment", make({{Kind::text, 4}, {Kind::ref_audio, 0}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "is empty");
    expect_throw("two texts", make({{Kind::text, 4}, {Kind::text, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "exactly one");
    {
      const Input t2i = make({{Kind::text, 4}, {Kind::video, 8, 1, 2, 4}});
      const layout::Layout t2i_l = layout::regroup(t2i.segments, t2i.positions, t2i.tags);
      check::require(t2i_l.rows == 12, "T2I no-audio layout rows mismatch");
    }
    expect_throw("two audios", make({{Kind::text, 4}, {Kind::audio, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "at most one");
    expect_throw("no video", make({{Kind::text, 4}, {Kind::audio, 2}}), "exactly one");
    expect_throw("video before audio", make({{Kind::text, 4}, {Kind::video, 8, 2, 2, 2}, {Kind::audio, 2}}), "out of the required segment kind order");
    expect_throw("reference after the video", make({{Kind::text, 4}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}, {Kind::ref_audio, 2}}), "out of the required segment kind order");
    expect_throw("keyframe after a reference", make({{Kind::text, 4}, {Kind::ref_img, 4, 1, 2, 2}, {Kind::cond, 4, 1, 2, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "out of the required segment kind order");
    expect_throw("odd audio rows", make({{Kind::text, 4}, {Kind::ref_audio, 3}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "odd");
    expect_throw("grid and rows disagree", make({{Kind::text, 4}, {Kind::ref_img, 5, 1, 2, 2}, {Kind::audio, 2}, {Kind::video, 8, 2, 2, 2}}), "has the grid");
    expect_throw("grid on an audio segment", make({{Kind::text, 4}, {Kind::audio, 2, 1, 1, 2}, {Kind::video, 8, 2, 2, 2}}), "has the grid");
    in = make(valid);
    in.positions.pop_back();
    expect_throw("positions", in, "positions");
    in = make(valid);
    in.tags.pop_back();
    expect_throw("tags count", in, "one tag per text row");
    in = make(valid);
    in.tags[1] = 2;
    expect_throw("tag value", in, "text tag");
  });
}
