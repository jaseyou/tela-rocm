#include "check.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "tela/engine.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/latent_upscaler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/pipeline.h"
#include "models/h3/pipeline/internal.h"
#include "models/h3/stages.h"
#include "output_name.h"
#include "render_spec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() /
          (std::string("tela_lu_cpu_") + name + "_" +
           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_synthetic_upscaler(const fs::path& path, Dtype dt, int c = 64, int emb = 16, int kt = 5,
                              bool corrupt_missing = false) {
  std::vector<std::vector<std::byte>> backing;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t esz = (dt == Dtype::f32) ? 4u : 2u;
    backing.emplace_back(elems * esz, std::byte{0});
    tensors.emplace_back(std::move(name), TensorView{dt, std::move(shape), backing.back().data(), backing.back().size()});
  };
  constexpr int k_ci = model::latent_channels;
  add("conv_in.weight", {c, k_ci, 3, 3, 3});
  add("conv_in.bias", {c});
  add("embed.0.weight", {emb, 1});
  add("embed.0.bias", {emb});
  add("embed.2.weight", {emb, emb});
  add("embed.2.bias", {emb});
  if (!corrupt_missing) {
    add("norm_out.weight", {c});
    add("norm_out.bias", {c});
  }
  add("conv_out.weight", {k_ci, c, 3, 3, 3});
  add("conv_out.bias", {k_ci});
  for (const char* stage : {"in_blocks", "out_blocks"}) {
    const std::string p0 = std::string(stage) + ".0.";
    add(p0 + "in_layers.0.weight", {c});
    add(p0 + "in_layers.0.bias", {c});
    add(p0 + "in_layers.2.weight", {c, c, 3, 3, 3});
    add(p0 + "in_layers.2.bias", {c});
    add(p0 + "emb_layers.1.weight", {c * 2, emb});
    add(p0 + "emb_layers.1.bias", {c * 2});
    add(p0 + "out_norm.weight", {c});
    add(p0 + "out_norm.bias", {c});
    add(p0 + "out_layers.2.weight", {c, c, 3, 3, 3});
    add(p0 + "out_layers.2.bias", {c});
    const std::string p1 = std::string(stage) + ".1.";
    add(p1 + "norm.weight", {c});
    add(p1 + "norm.bias", {c});
    add(p1 + "dwconv.weight", {c, 1, kt, 1, 1});
    add(p1 + "dwconv.bias", {c});
    add(p1 + "pwconv.weight", {c, c, 1, 1, 1});
    add(p1 + "pwconv.bias", {c});
  }
  write_safetensors(path, tensors);
}

void test_option_grammar_and_colon_splitter() {
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:2+1:split=0.72");
    require(s.checkpoint == fs::path("up.safetensors"), "ckpt");
    require(s.mode == model::LatentUpscaleMode::split, "mode split");
    require(s.stage1_steps == 2 && s.stage2_steps == 1, "2+1");
    require(std::abs(s.split_sigma - 0.72f) < 1e-6f, "split 0.72");
    require(std::abs(s.scale - 2.0f) < 1e-6f && s.width == 0 && s.height == 0, "default x2");
  }
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:3+1:x1.5");
    require(s.mode == model::LatentUpscaleMode::split && s.stage1_steps == 3 && s.stage2_steps == 1, "3+1");
    require(std::abs(s.scale - 1.5f) < 1e-6f, "x1.5");
  }
  {
    const auto s =
        model::parse_latent_upscaler_spec("latent-upscaler", R"(C:\models\up.safetensors:size=2560x1440:denoise=0.45)");
    require(s.checkpoint.string() == R"(C:\models\up.safetensors)", "win drive letter preserved");
    require(s.mode == model::LatentUpscaleMode::refine, "mode refine");
    require(s.width == 2560 && s.height == 1440, "explicit size");
    require(std::abs(s.denoise - 0.45f) < 1e-6f, "denoise");
  }
  {
    const auto s = model::parse_latent_upscaler_spec("latent-upscaler", "up.safetensors:x2");
    require(s.mode == model::LatentUpscaleMode::upscale_only, "upscale_only");
    require(std::abs(s.scale - 2.0f) < 1e-6f, "x2");
  }
  const auto toks = parse::split_colon_modifiers(R"(C:\dir\a.safetensors:vae=D:\dir\b.safetensors:x2)");
  require(toks.size() == 3 && toks[0] == R"(C:\dir\a.safetensors)" && toks[1] == R"(vae=D:\dir\b.safetensors)" &&
              toks[2] == "x2",
          "split_colon_modifiers drive letters");

  for (std::string_view bad : {
           "up.safetensors:2+1:denoise=0.5",
           "up.safetensors:split=0.72",
           "up.safetensors:2+1:split=1.0",
           "up.safetensors:2+1:split=0.0",
           "up.safetensors:denoise=0.0",
           "up.safetensors:denoise=1.5",
           "up.safetensors:size=1000x500",
           "up.safetensors:x0",
           "up.safetensors:x2:size=1024x1024",
           "up.safetensors:0+2",
       }) {
    require(!error_of([&] { (void)model::parse_latent_upscaler_spec("latent-upscaler", bad); }).empty(),
            std::string("rejected bad spec: ") + std::string(bad));
  }

  cli::output_name::Spec ospec{};
  ospec.output = "pass1_%seed%.safetensors";
  cli::output_name::Fields f{};
  f.seed = 42;
  f.frames = 73;
  const fs::path p = cli::output_name::preview(ospec, f);
  require(p.filename().string() == "pass1_42.safetensors", "output_name preserves .safetensors");
}

void test_validation_guards_and_http_policy() {
  const auto* stop_def = engine::find_option("stop-after-step", &models::h3::family());
  require(stop_def != nullptr && stop_def->http == engine::HttpPolicy::deny &&
              stop_def->role == engine::OptionRole::latent_only,
          "stop-after-step policy and role");
  const auto* dec_def = engine::find_option("decode");
  require(dec_def != nullptr && dec_def->http == engine::HttpPolicy::deny, "decode HttpPolicy::deny");
  const auto* lu_def = engine::find_option("latent-upscaler", &models::h3::family());
  require(lu_def != nullptr && lu_def->http == engine::HttpPolicy::bare_model_id && lu_def->allow_colon_suffix,
          "latent-upscaler bare_model_id + colon suffix");
  const auto* res_def = engine::find_option("resume-step", &models::h3::family());
  require(res_def != nullptr && res_def->http == engine::HttpPolicy::allow, "resume-step HttpPolicy::allow");

  auto check_err = [](std::initializer_list<std::string_view> pairs, const char* label) {
    const std::vector<std::string_view> v(pairs);
    const engine::Options common = engine::parse(v);
    require(!error_of([&] { models::h3::family().validate(common); }).empty(), label);
  };
  check_err({"latent-upscaler=up.safetensors:2+1", "upscaler=relayvsr:x2"}, "lu + upscaler");
  check_err({"stop-after-step=2", "upscaler=relayvsr:x2"}, "stop + upscaler");
  check_err({"latent-upscaler=up.safetensors:x2", "dwd-adapter=dwd.safetensors"}, "upscale_only + dwd");
  check_err({"latent-upscaler=up.safetensors:2+1", "stop-after-step=1"}, "lu + stop");
  check_err({"latent-upscaler=up.safetensors:2+1", "resume-step=1", "canvas=x.safetensors"}, "lu + resume");
  check_err({"latent-upscaler=up.safetensors:2+1", "remake=on"}, "lu + remake");
  check_err({"latent-upscaler=up.safetensors:2+1", "audio=forced:0.5s-2.0s"}, "lu + audio window");
  check_err({"latent-upscaler=up.safetensors:2+1", "steps=6"}, "lu steps mismatch");
  check_err({"latent-upscaler=up.safetensors:2+1", "denoise=0.7"}, "lu split + denoise < 1");
  check_err({"resume-step=2"}, "resume without canvas");
  check_err({"resume-step=2", "canvas=foo.mp4"}, "resume with non-latent canvas");
  check_err({"resume-step=2", "canvas=foo.safetensors", "denoise=0.5"}, "resume with denoise < 1");
  check_err({"steps=4", "stop-after-step=4"}, "stop == steps");
  check_err({"steps=4", "resume-step=4", "canvas=foo.safetensors"}, "resume == steps");

  auto check_ok = [](std::initializer_list<std::string_view> pairs, const char* label) {
    const std::vector<std::string_view> v(pairs);
    const engine::Options common = engine::parse(v);
    require(error_of([&] { models::h3::family().validate(common); }).empty(), label);
  };
  check_ok({"latent-upscaler=up.safetensors:2+1", "steps=3"}, "lu 2+1 with matching --steps 3");
  check_ok({"latent-upscaler=up.safetensors:2+1:split=0.72", "steps=3"},
           "lu 2+1:split=0.72 with matching --steps 3 (empty pack.knots)");
  check_ok({"latent-upscaler=up.safetensors:6+2", "steps=8"}, "lu 6+2 with matching --steps 8");
  {
    const std::vector<std::string_view> v = {"latent-upscaler=up.safetensors:6+2", "steps=8"};
    const engine::Options common = engine::parse(v);
    const model::Options mo = model::parse(common);
    const model::StepHead head{};
    const auto plan62 = models::h3::plan_two_stage_schedule(mo, head);
    require(plan62.active && plan62.stage1_stop_after_step == 6 && plan62.stage1_knots.size() == 9 &&
                plan62.stage2_knots.size() == 3,
            "6+2 with --steps 8 plans 6+2 schedule cleanly");
  }
  {
    const std::vector<std::string_view> v = {"latent-upscaler=up.safetensors:2+1:split=0.72", "steps=3"};
    const engine::Options common = engine::parse(v);
    const model::Options mo = model::parse(common);
    const model::StepHead head{};
    const auto plan21s = models::h3::plan_two_stage_schedule(mo, head);
    require(plan21s.active && plan21s.stage1_stop_after_step == 2 && std::abs(plan21s.split_sigma - 0.72f) < 1e-6f &&
                plan21s.stage2_knots.size() == 2,
            "2+1:split=0.72 with --steps 3 plans cleanly");
  }
}

void test_probe_slab_schedule_and_audio_math() {
  TempDir td("probe");
  for (Dtype dt : {Dtype::bf16, Dtype::f16, Dtype::f32}) {
    const fs::path p = td.dir / (std::string("ok_") + dtype_name(dt) + ".safetensors");
    write_synthetic_upscaler(p, dt, 64, 16, 5, false);
    const model::LatentUpscalerConfig cfg = model::LatentUpscaler::probe(p);
    require(cfg.in_channels == model::latent_channels && cfg.channels == 64 && cfg.emb_channels == 16 &&
                cfg.temporal_kernel == 5,
            "probed dims");
    require(cfg.in_blocks.size() == 2 && cfg.out_blocks.size() == 2 && cfg.total_res_blocks() == 2, "probed blocks");
    require(cfg.resident_weight_bytes > cfg.stream_weight_bytes || cfg.channels <= 64, "weight accounting");
  }
  const fs::path bad = td.dir / "corrupt.safetensors";
  write_synthetic_upscaler(bad, Dtype::bf16, 64, 16, 5, true);
  require(!error_of([&] { (void)model::LatentUpscaler::probe(bad); }).empty(), "corrupt checkpoint rejected");

  for (int total_t : {1, 2, 3, 5, 16, 17, 22, 32, 33, 37, 67}) {
    for (int slab : {1, 2, 4, 8, 16}) {
      for (int radius : {1, 2}) {
        int covered = 0;
        for (int t0 = 0; t0 < total_t; t0 += slab) {
          const model::SlabBounds sb = model::upscaler_slab_bounds(t0, slab, total_t, radius);
          require(sb.t0 == t0 && sb.t1 > sb.t0 && sb.t1 <= total_t, "slab t range");
          require(sb.a >= 0 && sb.a <= sb.t0 && sb.b >= sb.t1 && sb.b <= total_t, "halo range");
          require(sb.t_offset == sb.t0 - sb.a && sb.t_offset + (sb.t1 - sb.t0) <= sb.b - sb.a, "t_offset");
          if (radius == 1) {
            const int n_out = sb.t1 - sb.t0;
            const int n_in = sb.b - sb.a;
            require((n_out - 1) - sb.pad_t + 2 < n_in + sb.pad_t_back, "conv3d temporal bound");
          }
          covered += (sb.t1 - sb.t0);
        }
        require(covered == total_t, "full slab coverage");
      }
    }
  }

  model::StepHead plain_head{};
  {
    const std::string_view p21[] = {"latent-upscaler=up.safetensors:2+1"};
    const model::Options o = model::parse(p21);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(plan.stage1_knots.size() == 4 && plan.stage1_stop_after_step == 2, "2+1 knots");
    require(std::abs(plan.split_sigma - 0.75f) < 1e-4f, "2+1 default split 0.75");
    require(plan.stage2_knots.size() == 2 && std::abs(plan.stage2_knots[0] - 0.75f) < 1e-4f &&
                plan.stage2_knots[1] == 0.f,
            "2+1 stage2");
  }
  {
    const std::string_view p31[] = {"latent-upscaler=up.safetensors:3+1"};
    const model::Options o = model::parse(p31);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(plan.stage1_knots.size() == 5 && plan.stage1_stop_after_step == 3, "3+1 knots");
    require(std::abs(plan.split_sigma - 0.6666667f) < 1e-4f, "3+1 default split 0.6667");
  }
  {
    const std::string_view p21s[] = {"latent-upscaler=up.safetensors:2+1:split=0.72"};
    const model::Options o = model::parse(p21s);
    const auto plan = models::h3::plan_two_stage_schedule(o, plain_head);
    require(std::abs(plan.split_sigma - 0.72f) < 1e-6f && plan.stage2_knots.size() == 2 &&
                std::abs(plan.stage2_knots[0] - 0.72f) < 1e-6f,
            "custom split=0.72");
  }
  {
    const float alpha = model::shift_video / model::shift_audio;
    for (float sv : {0.9f, 0.75f, 0.72f, 0.6667f, 0.5f, 0.25f}) {
      const float sa = model::shift_sigma(sv, model::shift_video, model::shift_audio);
      const float lhs = (sa / sv) * (1.f - sv) * alpha;
      const float rhs = 1.f - sa;
      require(std::abs(lhs - rhs) < 1e-6f, "audio carry algebraic identity");
    }
  }
  require(engine::needs_audio_decode(engine::AudioMode::locked_latent, {}), "locked_latent decodes audio");
}

void test_stage2_geometry_sheet_mp_and_audio_resolve() {
  std::vector<std::uint8_t> dummy_sheet(std::size_t(2048) * 2048 * 3, 128);
  tela_inputs in1{};
  in1.width = 736;
  in1.height = 1312;
  in1.frames = 73;
  in1.sheet = dummy_sheet.data();
  in1.sheet_width = 2048;
  in1.sheet_height = 2048;
  engine::PackSettings p1{};
  const engine::Geometry g1 = engine::geometry(in1, p1);

  tela_inputs in2 = in1;
  in2.width = 1472;
  in2.height = 2624;
  engine::PackSettings p2 = p1;
  p2.sheet_megapixels = double(g1.width) * double(g1.height) / (1024.0 * 1024.0);
  const engine::Geometry g2 = engine::geometry(in2, p2);
  require(g2.sheet_width == g1.sheet_width && g2.sheet_height == g1.sheet_height,
          "stage2 preserves stage1 sheet dimensions");

  tela_inputs ea{};
  engine::PackSettings pa{};
  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 3;
  std::vector<float> abuf;
  engine::inpaint::CanvasMedia cm{};
  engine::resolve_render_audio(ea, pa, false, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::generate,
          "resume_step>0 + audio latent defaults to generate");

  pa.audio_mode = engine::AudioMode::generate;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::generate, "explicit generate + resume_step>0 stays generate");

  pa.audio_mode = engine::AudioMode::none;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::none, "explicit none + resume_step>0 stays none");

  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 0;
  engine::resolve_render_audio(ea, pa, false, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::locked_latent, "resume_step==0 + audio latent defaults to locked_latent");

  pa.audio_mode = engine::AudioMode::forced;
  pa.resume_step = 3;
  engine::resolve_render_audio(ea, pa, true, abuf, cm, 73, true);
  require(pa.audio_mode == engine::AudioMode::locked_latent, "explicit forced + audio latent locks audio");

  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::refine, engine::AudioMode::generate, true) ==
              engine::AudioMode::locked_latent,
          "refine stage2 locks finished stage1 generated audio");
  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::split, engine::AudioMode::generate, true) ==
              engine::AudioMode::generate,
          "split stage2 continues generated audio along stage1 trajectory");
  for (model::LatentUpscaleMode mode : {model::LatentUpscaleMode::split, model::LatentUpscaleMode::refine}) {
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::generate, false) == engine::AudioMode::generate,
            "stage2 keeps generate when stage1 produced no audio latent");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::forced, true) == engine::AudioMode::forced,
            "stage2 preserves forced audio");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::none, true) == engine::AudioMode::none,
            "stage2 preserves none audio");
    require(models::h3::stage2_audio_mode(mode, engine::AudioMode::locked_latent, true) ==
                engine::AudioMode::locked_latent,
            "stage2 preserves locked_latent audio");
  }
  require(models::h3::stage2_audio_mode(model::LatentUpscaleMode::upscale_only, engine::AudioMode::generate, true) ==
              engine::AudioMode::generate,
          "upscale_only leaves audio mode unchanged");

  {
    const std::vector<std::string_view> v62 = {"latent-upscaler=up.safetensors:6+2", "steps=8"};
    const auto mo62 = model::parse(engine::parse(v62));
    const model::StepHead head{};
    const auto plan62 = models::h3::plan_two_stage_schedule(mo62, head);
    require(plan62.stage1_stop_after_step == 6 && plan62.stage2_knots.size() == 3, "6+2 stage2 has 2 steps");

    constexpr int k_w = 128, k_h = 128, k_frames = 73, k_text = 8;
    tela_inputs s1_in{};
    s1_in.width = k_w;
    s1_in.height = k_h;
    s1_in.frames = k_frames;
    s1_in.seed = 42;
    s1_in.prompt = "split stage2 audio carry";

    engine::PackSettings s1_pack{};
    s1_pack.knots = plan62.stage1_knots;
    s1_pack.sampler = model::Sampler::lcm;
    s1_pack.audio_mode = engine::AudioMode::generate;

    const engine::Geometry g_s1 = engine::geometry(s1_in, s1_pack);
    const std::size_t v_floats =
        std::size_t(model::latent_channels) * g_s1.video_t * (g_s1.height / 16) * (g_s1.width / 16);
    const std::size_t a_floats = std::size_t(model::audio_in) * model::audio_streams * g_s1.audio_t;

    engine::Encoded enc_s1{};
    enc_s1.prompt.tags.assign(k_text, 1);
    enc_s1.prompt.states.resize(std::size_t(k_text) * model::text_dim);
    const model::Request s1_req = engine::pack(enc_s1, s1_in, s1_pack);
    require(s1_req.step_noise_audio.size() == 7, "8-step lcm stage1 has 7 step_noise_audio buffers");

    std::vector<float> s1_audio_state(a_floats);
    for (std::size_t i = 0; i < a_floats; ++i) s1_audio_state[i] = float(int(i % 23) - 11) * 0.125f;

    tela_inputs s2_in = s1_in;
    s2_in.seed = s1_in.seed + 1;
    engine::PackSettings s2_pack{};
    s2_pack.knots = plan62.stage2_knots;
    s2_pack.sampler = model::Sampler::lcm;
    s2_pack.denoise = 1.0f;
    s2_pack.resume_step = 0;
    s2_pack.audio_mode = models::h3::stage2_audio_mode(mo62.latent_upscaler.mode, engine::AudioMode::generate, true);
    require(s2_pack.audio_mode == engine::AudioMode::generate, "6+2 stage2 keeps generate audio mode");

    engine::Encoded enc_s2 = enc_s1;
    enc_s2.canvas.t = g_s1.video_t;
    enc_s2.canvas.h = g_s1.height / 16;
    enc_s2.canvas.w = g_s1.width / 16;
    enc_s2.canvas.latent.assign(v_floats, 0.25f);

    model::Request req = engine::pack(enc_s2, s2_in, s2_pack);
    require(req.mask_audio.empty(), "split stage2 leaves mask_audio empty for continuous denoising");
    require(req.audio != s1_audio_state, "packed stage2 audio starts from fresh seed+1 before carry");
    require(req.step_noise_audio.size() == 1 && req.step_noise_audio[0] != s1_req.step_noise_audio[6],
            "packed stage2 step_noise_audio starts from seed+1 before carry");

    std::vector<float> state_copy = s1_audio_state;
    std::vector<std::vector<float>> noise_copy = s1_req.step_noise_audio;
    models::h3::apply_split_audio_carry(mo62.latent_upscaler.mode, s2_pack.audio_mode, plan62.stage1_stop_after_step,
                                        state_copy, noise_copy, req);
    require(req.audio == s1_audio_state, "split stage2 carries exact stage1 audio_state without re-noising");
    require(req.step_noise_audio[0] == s1_req.step_noise_audio[6],
            "split stage2 slices exact stage1 step_noise_audio[s1_stop..]");
    const model::Modulation mod = model::assign_modulation(req, req.sigmas.front());
    require(mod.timesteps[std::size_t(mod.audio_t)] < 0.99f,
            "split stage2 keeps active audio modulation timestep t_a < 1.0");

    const engine::WindowPlan wplan = engine::plan_windows(g_s1.video_t, g_s1.audio_t, 0, 39, 17);
    require(wplan.is_windowed(), "multi-window plan active for stage2 audio carry check");
    engine::WindowPackContext wp = engine::pack_windows(enc_s2, s2_in, s2_pack, wplan, true);
    state_copy = s1_audio_state;
    noise_copy = s1_req.step_noise_audio;
    models::h3::apply_split_audio_carry(mo62.latent_upscaler.mode, s2_pack.audio_mode, plan62.stage1_stop_after_step,
                                        state_copy, noise_copy, wp.base_request);
    require(wp.base_request.audio == s1_audio_state, "windowed split stage2 carries exact stage1 audio_state");
    require(wp.base_request.step_noise_audio[0] == s1_req.step_noise_audio[6],
            "windowed split stage2 carries exact stage1 step_noise_audio");

    model::Request short_noise_req = engine::pack(enc_s2, s2_in, s2_pack);
    const std::vector<float> orig_step_noise = short_noise_req.step_noise_audio[0];
    state_copy = s1_audio_state;
    std::vector<std::vector<float>> short_noise(2, std::vector<float>(a_floats, 0.5f));
    models::h3::apply_split_audio_carry(model::LatentUpscaleMode::split, engine::AudioMode::generate, 6, state_copy,
                                        short_noise, short_noise_req);
    require(short_noise_req.audio == s1_audio_state && short_noise_req.step_noise_audio[0] == orig_step_noise,
            "short stage1 step_noise_audio still carries audio_state without out-of-bounds");

    for (const auto& [m, am] : std::initializer_list<std::pair<model::LatentUpscaleMode, engine::AudioMode>>{
             {model::LatentUpscaleMode::refine, engine::AudioMode::generate},
             {model::LatentUpscaleMode::upscale_only, engine::AudioMode::generate},
             {model::LatentUpscaleMode::split, engine::AudioMode::forced},
             {model::LatentUpscaleMode::split, engine::AudioMode::none},
             {model::LatentUpscaleMode::split, engine::AudioMode::locked_latent},
         }) {
      model::Request untouched = engine::pack(enc_s2, s2_in, s2_pack);
      const std::vector<float> before_a = untouched.audio;
      state_copy = s1_audio_state;
      noise_copy = s1_req.step_noise_audio;
      models::h3::apply_split_audio_carry(m, am, 6, state_copy, noise_copy, untouched);
      require(untouched.audio == before_a, "non-split/non-generate modes do not overwrite stage2 audio");
    }

    engine::Encoded enc_ref = enc_s2;
    enc_ref.canvas.audio_t = g_s1.audio_t;
    enc_ref.canvas.audio_latent.assign(a_floats, 0.3f);
    engine::PackSettings ref_pack = s2_pack;
    ref_pack.audio_mode =
        models::h3::stage2_audio_mode(model::LatentUpscaleMode::refine, engine::AudioMode::generate, true);
    require(ref_pack.audio_mode == engine::AudioMode::locked_latent, "refine stage2 locks finished audio");
    const model::Request ref_req = engine::pack(enc_ref, s2_in, ref_pack);
    require(ref_req.mask_audio.size() == a_floats &&
                std::all_of(ref_req.mask_audio.begin(), ref_req.mask_audio.end(), [](float m) { return m == 0.f; }),
            "refine stage2 pins all audio floats with mask_audio == 0");
    const model::Modulation ref_mod = model::assign_modulation(ref_req, ref_req.sigmas.front());
    require(std::abs(ref_mod.timesteps[std::size_t(ref_mod.audio_t)] - 1.0f) < 1e-6f,
            "refine stage2 pins audio modulation timestep to t_a == 1.0");

    std::vector<float> forced_pcm(std::size_t(48000) * 4 * 2, 0.05f);
    tela_inputs forced_in = s2_in;
    forced_in.audio = forced_pcm.data();
    forced_in.audio_samples = 48000 * 4;
    forced_in.audio_rate = 48000;
    forced_in.audio_channels = 2;
    engine::PackSettings forced_pack = s2_pack;
    forced_pack.audio_mode = models::h3::stage2_audio_mode(mo62.latent_upscaler.mode, engine::AudioMode::forced, true);
    require(forced_pack.audio_mode == engine::AudioMode::forced, "6+2 stage2 preserves forced audio");
    const engine::Geometry g_forced = engine::geometry(forced_in, forced_pack);
    engine::Encoded enc_forced = enc_s2;
    enc_forced.sound.standalone_refs.push_back(
        {std::vector<float>(std::size_t(model::audio_in) * model::audio_streams *
                                g_forced.standalone_audios[0].reference_t,
                            0.2f),
         g_forced.standalone_audios[0].reference_t});
    enc_forced.sound.target = {std::vector<float>(a_floats, 0.75f), g_forced.audio_t};
    const model::Request forced_req = engine::pack(enc_forced, forced_in, forced_pack);
    require(forced_req.mask_audio.size() == a_floats &&
                std::all_of(forced_req.mask_audio.begin(), forced_req.mask_audio.end(), [](float m) { return m == 0.f; }),
            "forced split stage2 pins all audio floats with mask_audio == 0");
    require(std::abs(forced_req.clean_audio.front() - 0.75f * forced_req.audio_scale) < 1e-5f,
            "forced split stage2 uses soundtrack target latent");
  }
}

void test_vram_planner_and_c_api_null_guards() {
  model::LatentUpscalerConfig cfg{};
  cfg.in_channels = 24;
  cfg.channels = 512;
  cfg.emb_channels = 64;
  cfg.temporal_kernel = 5;
  cfg.groups = 32;
  cfg.in_blocks.assign(18, model::UpscalerBlockKind::res_block);
  cfg.out_blocks.assign(18, model::UpscalerBlockKind::res_block);
  cfg.max_raw_conv_bytes = std::size_t(3) * 512 * 9 * 512 * 2;
  cfg.resident_weight_bytes = std::size_t(657) << 20;
  cfg.stream_weight_bytes = std::size_t(48) << 20;

  constexpr std::size_t k_gib = std::size_t(1) << 30;
  const std::size_t avail_no_evict_13_5 =
      vram::usable_from_free(std::size_t(16) * k_gib, std::size_t(16) * k_gib, true, 12 * k_gib,
                             std::size_t(13.5 * double(k_gib)), 12 * k_gib);
  const std::size_t avail_after_park_13_5 =
      vram::usable_from_free(std::size_t(16) * k_gib, std::size_t(16) * k_gib, true, 12 * k_gib,
                             std::size_t(13.5 * double(k_gib)), 0);
  const auto plan_13_5 = model::plan_upscaler_memory(cfg, 37, 45, 80, 90, 160, avail_no_evict_13_5, avail_after_park_13_5);
  require(plan_13_5.tier == model::UpscalerMemPlan::Tier::stream_after_park && plan_13_5.needs_park,
          "13.5 GiB cap + 12 GiB mapped picks Tier 3");

  const auto plan_zero_no_evict = model::plan_upscaler_memory(cfg, 22, 46, 82, 92, 164, 0, 12 * k_gib);
  require(plan_zero_no_evict.tier == model::UpscalerMemPlan::Tier::stream_after_park && plan_zero_no_evict.needs_park,
          "avail_no_evict_bytes == 0 must select needs_park == true");
  model::UpscaleExecOpts zero_opts{};
  zero_opts.avail_no_evict_bytes = std::size_t{0};
  require(zero_opts.avail_no_evict_bytes.has_value() && *zero_opts.avail_no_evict_bytes == 0,
          "UpscaleExecOpts preserves explicit 0 availability");

  const std::size_t avail_3gb = vram::usable_from_free(3 * k_gib, 3 * k_gib, true, 0, 3 * k_gib, 0);
  const auto plan_4k_3gb = model::plan_upscaler_memory(cfg, 37, 68, 120, 135, 240, avail_3gb, avail_3gb);
  require(plan_4k_3gb.tier == model::UpscalerMemPlan::Tier::tight_slab1_fallback && plan_4k_3gb.slab == 1,
          "3 GiB + 4K 5s triggers tight_slab1_fallback");

  const float* data = nullptr;
  std::size_t floats = 99;
  int shape[4] = {1, 2, 3, 4};
  int ndim = 9;
  require(tela_get_audio_latent(nullptr, &data, &floats, shape, &ndim) == 1, "null engine returns 1");
  require(std::string_view(tela_error(nullptr)).find("tela_get_audio_latent") != std::string_view::npos,
          "tela_error populated on null engine");

  tela_engine eng;
  eng.family = &models::h3::family();
  eng.pipeline = eng.family->create();
  require(tela_get_audio_latent(&eng, nullptr, &floats, shape, &ndim) == 1, "valid engine + null data returns 1");
  require(std::string_view(tela_error(nullptr)).find("tela_get_audio_latent") != std::string_view::npos,
          "tela_error(NULL) populated on null data");
  require(tela_get_audio_latent(&eng, &data, &floats, shape, &ndim) == 0 && data == nullptr && floats == 0 && ndim == 0,
          "valid engine empty audio returns 0 with null/zero");

  eng.last_result.audio_latent.assign(64, 0.5f);
  eng.last_result.audio_latent_shape = {32, 2, 1, 0};
  eng.last_result.audio_latent_ndim = 3;
  require(tela_get_audio_latent(&eng, &data, &floats, shape, &ndim) == 0 && data == eng.last_result.audio_latent.data() &&
              floats == 64 && ndim == 3 && shape[0] == 32 && shape[1] == 2 && shape[2] == 1,
          "valid engine populated audio returns pointer and shape");

  TempDir td("corrupt_set");
  const fs::path bad_up = td.dir / "corrupt_up.safetensors";
  {
    std::ofstream ofs(bad_up, std::ios::binary);
    ofs << "not a safetensors file";
  }
  const std::string opt_up = "latent-upscaler=" + bad_up.string() + ":2+1";
  const char* raw_opts[] = {opt_up.c_str()};
  eng.options.steps = 6;
  require(tela_set(&eng, raw_opts, 1) == 1, "tela_set with corrupt upscaler returns error");
  require(!std::string_view(tela_error(&eng)).empty(), "tela_set populates tela_error");
  require(eng.options.steps == 6 && eng.options.extra.empty(), "tela_set leaves prior engine options intact on failure");
}

}

int main() {
  test_option_grammar_and_colon_splitter();
  test_validation_guards_and_http_policy();
  test_probe_slab_schedule_and_audio_math();
  test_stage2_geometry_sheet_mp_and_audio_resolve();
  test_vram_planner_and_c_api_null_guards();
  return 0;
}
