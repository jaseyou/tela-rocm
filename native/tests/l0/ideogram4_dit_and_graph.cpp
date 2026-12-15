#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/pipeline.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/dit.h"
#include "models/ideogram4/options.h"
#include "models/ideogram4/pipeline.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::ideogram4;
namespace fs = std::filesystem;

void build_synthetic_dit(const fs::path& path, bool diffusers_attn, bool fp16_weights = false) {
  constexpr int D = 512;
  constexpr int H_DIM = 256;
  constexpr int MLP = 512;
  constexpr int ADALN = 256;
  constexpr int LLM = 512;
  constexpr int LAYERS = 2;

  std::mt19937 rng(diffusers_attn ? 888 : 444);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);

  std::vector<std::vector<std::uint16_t>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string name, std::vector<std::int64_t> shape, float val = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::uint16_t> buf(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float fv = (val != 999.0f) ? val : dist(rng);
      if (fp16_weights) {
        const __half h = __float2half_rn(fv);
        buf[i] = *reinterpret_cast<const std::uint16_t*>(&h);
      } else {
        const __nv_bfloat16 b = __float2bfloat16_rn(fv);
        buf[i] = *reinterpret_cast<const std::uint16_t*>(&b);
      }
    }
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name),
                         TensorView{fp16_weights ? Dtype::f16 : Dtype::bf16, std::move(shape),
                                    reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(std::uint16_t)});
  };
  auto add_lin = [&](const std::string& stem, int r, int c, bool bias) {
    add(stem + ".weight", {r, c});
    if (bias) add(stem + ".bias", {r}, 0.0f);
  };

  add("embed_image_indicator.weight", {2, D});
  add("reference_latent_indicator.weight", {2, D});
  add("llm_cond_norm.weight", {LLM}, 1.0f);
  add_lin("input_proj", D, 128, true);
  add_lin("ref_latent_proj", D, 512, true);
  add_lin("llm_cond_proj", D, LLM, true);
  add_lin("t_embedding.mlp_in", D, D, true);
  add_lin("t_embedding.mlp_out", D, D, true);
  add_lin("adaln_proj", ADALN, D, true);
  add_lin("final_layer.adaln_modulation", D, ADALN, true);
  add_lin("final_layer.linear", 128, D, true);

  for (int i = 0; i < LAYERS; ++i) {
    const std::string bp = "layers." + std::to_string(i) + ".";
    add(bp + "attention_norm1.weight", {D}, 1.0f);
    add(bp + "attention_norm2.weight", {D}, 1.0f);
    add(bp + "ffn_norm1.weight", {D}, 1.0f);
    add(bp + "ffn_norm2.weight", {D}, 1.0f);
    add(bp + "attention.norm_q.weight", {H_DIM}, 1.0f);
    add(bp + "attention.norm_k.weight", {H_DIM}, 1.0f);
    add_lin(bp + "adaln_modulation", 4 * D, ADALN, true);
    if (diffusers_attn) {
      add_lin(bp + "attention.to_q", D, D, false);
      add_lin(bp + "attention.to_k", D, D, false);
      add_lin(bp + "attention.to_v", D, D, false);
      add_lin(bp + "attention.to_out.0", D, D, false);
    } else {
      add_lin(bp + "attention.qkv", 3 * D, D, false);
      add_lin(bp + "attention.o", D, D, false);
    }
    add_lin(bp + "feed_forward.w1", MLP, D, false);
    add_lin(bp + "feed_forward.w2", D, MLP, false);
    add_lin(bp + "feed_forward.w3", MLP, D, false);
  }
  write_safetensors(path, entries);
}

void build_synthetic_lora(const fs::path& path, int D) {
  constexpr int R = 4;
  std::mt19937 rng(321);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  std::vector<std::vector<__nv_bfloat16>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__nv_bfloat16> buf(n);
    for (auto& x : buf) x = __float2bfloat16_rn(dist(rng));
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(__nv_bfloat16)});
  };
  add("layers.0.attention.to_q.lora_down.weight", {R, D});
  add("layers.0.attention.to_q.lora_up.weight", {D, R});
  add("layers.1.feed_forward.w1.lora_down.weight", {R, D});
  add("layers.1.feed_forward.w1.lora_up.weight", {D, R});
  write_safetensors(path, entries);
}

double cosine_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
    dot += fa * fb;
    na += fa * fa;
    nb += fb * fb;
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

void test_dit_graph_streaming_and_lora() {
  const fs::path dir = fs::temp_directory_path() /
                       ("tela_test_ideogram4_dit_" +
                        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(dir);
  ScopeGuard cleanup([&] {
    std::error_code ec;
    fs::remove_all(dir, ec);
  });

  const fs::path ckpt_p = dir / "mini_dit.safetensors";
  const fs::path lora_p = dir / "mini_lora.safetensors";
  build_synthetic_dit(ckpt_p, false);
  build_synthetic_lora(lora_p, 512);

  auto st_owner = std::make_shared<const Safetensors>(ckpt_p);
  const auto arch_opt = probe_arch(*st_owner);
  require(arch_opt.has_value(), "probe synthetic dit");
  const ArchConfig arch = *arch_opt;

  gpu::Stream st = gpu::Stream::create();
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<__nv_bfloat16> llm_h(static_cast<std::size_t>(12) * arch.llm_features_dim);
  for (auto& v : llm_h) v = __float2bfloat16_rn(dist(rng));
  std::vector<__nv_bfloat16> ref_h(static_cast<std::size_t>(4) * arch.ref_in_channels);
  for (auto& v : ref_h) v = __float2bfloat16_rn(dist(rng));
  std::vector<float> z_h(static_cast<std::size_t>(16) * arch.in_channels);
  for (float& v : z_h) v = dist(rng);

  Arena d_ref, d_z, d_v;
  d_ref.resize(ref_h.size() * sizeof(__nv_bfloat16));
  d_z.resize(z_h.size() * sizeof(float));
  d_v.resize(z_h.size() * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_ref.at(0), ref_h.data(), ref_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st.get()));
  CUDA_CHECK(cudaMemcpyAsync(d_z.at(0), z_h.data(), z_h.size() * sizeof(float), cudaMemcpyHostToDevice, st.get()));

  const std::vector<std::pair<int, int>> ref_grids = {{2, 2}};
  const float ts[3] = {0.1f, 0.5f, 0.9f};

  for (linear::Format fmt : {linear::Format::bf16, linear::Format::int8}) {
    Ideogram4Dit dit;
    dit.load(st_owner, arch, fmt, {}, 0, dir, st.get());
    require(dit.resident_blocks() == 2, "all resident");

    CondSpec cond{llm_h.data(), 12, reinterpret_cast<const __nv_bfloat16*>(d_ref.at(0)), 4, ref_grids, 4, 4};
    dit.prepare_conditioning(cond, st.get());
    dit.prepare_timesteps(ts, st.get());

    dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> eager_s0(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(eager_s0.data(), d_v.at(0), eager_s0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));

    dit.evaluate_step(1, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> eager_s1(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(eager_s1.data(), d_v.at(0), eager_s1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));

    perf::state().reset();
    dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::auto_, st.get());
    dit.evaluate_step(1, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::auto_, st.get());
    require(dit.graph_cache_size() == 1, "graph captured on step 1");
    {
      const std::string cg = perf::state().cuda_graph_summary();
      require(cg.rfind("ON(", 0) == 0 && cg.find(",replays=1)") != std::string::npos,
              "2-step Ideogram4 capture must report ON(nodes=...,replays=1), got " + cg);
      require(!perf::state().snapshot().fusion("qkv_chunk").seen, "Ideogram4 must not emit bogus qkv_chunk fusion");
    }
    std::vector<__nv_bfloat16> graph_s1(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(graph_s1.data(), d_v.at(0), graph_s1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(eager_s1, graph_s1) > 0.99999, "graph replay matches eager");

    dit.evaluate_step(2, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::auto_, st.get());
    require(dit.graph_cache_size() == 1, "graph reused across varying t");

    dit.set_resident(1, st.get());
    require(dit.resident_blocks() == 1 && dit.graph_cache_size() == 0, "set_resident clears graph cache");
    dit.evaluate_step(1, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::auto_, st.get());
    std::vector<__nv_bfloat16> stream_s1(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(stream_s1.data(), d_v.at(0), stream_s1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(eager_s1, stream_s1) > 0.99999, "streaming matches resident");

    perf::state().reset();
    require(dit.free_vram(st.get()), "free_vram parks DiT heap once");
    require(!dit.free_vram(st.get()), "second free_vram is a no-op");
    require(perf::state().snapshot().heap_parks == 0, "standalone free_vram does not mutate heap_parks");
    require(dit.host_shadow_bytes() > 0, "free_vram retains host shadow for warm restore");
    dit.prepare_conditioning(cond, st.get());
    dit.prepare_timesteps(ts, st.get());
    dit.evaluate_step(1, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> restored_s1(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(restored_s1.data(), d_v.at(0), restored_s1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(eager_s1, restored_s1) > 0.99999, "restore after free_vram matches");

    perf::state().reset();
    dit.release_vram();
    require(dit.vram_mapped_bytes() == 0, "release_vram leaves 0 mapped bytes");
    require(dit.host_shadow_bytes() == 0, "release_vram drops host shadow without parking");
    require(perf::state().snapshot().heap_parks == 0, "release_vram performs 0 heap parks");
  }

  {
    std::size_t free_before = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));
    {
      Ideogram4Dit dit_rel;
      dit_rel.load(st_owner, arch, linear::Format::int8, {}, 0, dir, st.get());
      require(dit_rel.vram_mapped_bytes() > 0, "loaded DiT maps VRAM");
      perf::state().reset();
      dit_rel.release_vram();
      require(perf::state().snapshot().heap_parks == 0, "direct release_vram performs 0 heap parks");
      require(dit_rel.host_shadow_bytes() == 0, "direct release_vram leaves 0 host shadow bytes");
      require(dit_rel.vram_mapped_bytes() == 0, "direct release_vram leaves 0 mapped bytes");
    }
    {
      std::unique_ptr<engine::Pipeline> pipe = family().create();
      require(pipe != nullptr, "ideogram4 family creates pipeline");
      perf::state().reset();
      pipe->release_vram(st.get());
      require(perf::state().snapshot().heap_parks == 0, "Ideogram4Pipeline::release_vram performs 0 heap parks");
      require(pipe->vram_mapped_bytes() == 0, "Ideogram4Pipeline::release_vram leaves 0 mapped bytes");
    }
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
    const std::size_t leak_bytes = (free_before > free_after) ? (free_before - free_after) : 0;
    require(leak_bytes <= (std::size_t(4) << 20), "release_vram leaves 0 MiB VRAM leak");
  }

  {
    const lora::File f_fold{lora_p, 1.0f, lora::Apply::fold};
    const lora::File f_branch{lora_p, 1.0f, lora::Apply::branch};
    Ideogram4Dit d_fold, d_branch;
    d_fold.load(st_owner, arch, linear::Format::bf16, std::span<const lora::File>(&f_fold, 1), 0, dir, st.get());
    d_branch.load(st_owner, arch, linear::Format::bf16, std::span<const lora::File>(&f_branch, 1), 0, dir, st.get());
    CondSpec cond{llm_h.data(), 12, nullptr, 0, {}, 4, 4};
    d_fold.prepare_conditioning(cond, st.get());
    d_fold.prepare_timesteps(ts, st.get());
    d_branch.prepare_conditioning(cond, st.get());
    d_branch.prepare_timesteps(ts, st.get());
    d_fold.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                         plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> out_fold(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(out_fold.data(), d_v.at(0), out_fold.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    d_branch.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                           plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> out_branch(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(out_branch.data(), d_v.at(0), out_branch.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(out_fold, out_branch) > 0.9995, "LoRA fold vs branch parity");
  }

  {
    const fs::path fp16_p = dir / "mini_dit_fp16.safetensors";
    build_synthetic_dit(fp16_p, false, true);
    auto fp16_owner = std::make_shared<const Safetensors>(fp16_p);
    const auto fp16_arch = probe_arch(*fp16_owner);
    require(fp16_arch.has_value(), "probe synthetic fp16 dit");

    Ideogram4Dit dit;
    dit.load(fp16_owner, *fp16_arch, linear::Format::bf16, {}, 0, dir, st.get());
    CondSpec cond{llm_h.data(), 12, nullptr, 0, {}, 4, 4};
    dit.prepare_conditioning(cond, st.get());
    dit.prepare_timesteps(ts, st.get());
    dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> ref_f16(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(ref_f16.data(), d_v.at(0), ref_f16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));

    dit.free_vram(st.get());
    dit.set_resident(1, st.get());
    dit.prepare_conditioning(cond, st.get());
    dit.prepare_timesteps(ts, st.get());
    dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> after_demote(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(after_demote.data(), d_v.at(0), after_demote.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(ref_f16, after_demote) > 0.99999, "FP16 park + set_resident(1) parity");

    dit.free_vram(st.get());
    dit.set_resident(2, st.get());
    dit.prepare_conditioning(cond, st.get());
    dit.prepare_timesteps(ts, st.get());
    dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                      plan::CudaGraph::off, st.get());
    std::vector<__nv_bfloat16> after_promote(z_h.size());
    CUDA_CHECK(cudaMemcpyAsync(after_promote.data(), d_v.at(0), after_promote.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st.get()));
    CUDA_CHECK(cudaStreamSynchronize(st.get()));
    require(cosine_bf16(ref_f16, after_promote) > 0.99999, "FP16 park + set_resident(2) parity");
  }

  {
    const fs::path i8_p = dir / "mini_dit_int8.safetensors";
    constexpr int D = 512, H_DIM = 256, MLP = 512, ADALN = 256, LLM = 512, LAYERS = 4;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-0.04f, 0.04f);
    std::uniform_int_distribution<int> idist(-120, 120);
    std::uniform_real_distribution<float> sdist(0.001f, 0.004f);
    std::vector<std::vector<std::byte>> store;
    std::vector<std::pair<std::string, TensorView>> entries;
    auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float val = 999.0f) {
      std::size_t n = 1;
      for (std::int64_t dim : shape) n *= static_cast<std::size_t>(dim);
      std::vector<std::byte> buf(n * sizeof(__nv_bfloat16));
      auto* p = reinterpret_cast<__nv_bfloat16*>(buf.data());
      for (std::size_t i = 0; i < n; ++i) p[i] = __float2bfloat16_rn(val != 999.0f ? val : fdist(rng));
      store.push_back(std::move(buf));
      entries.emplace_back(std::move(name),
                           TensorView{Dtype::bf16, std::move(shape), store.back().data(), store.back().size()});
    };
    auto add_lin_bf16 = [&](const std::string& stem, int r, int c, bool bias) {
      add_bf16(stem + ".weight", {r, c});
      if (bias) add_bf16(stem + ".bias", {r}, 0.01f);
    };
    const std::string cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    auto add_lin_i8 = [&](const std::string& stem, int r, int c) {
      std::vector<std::byte> wb(static_cast<std::size_t>(r) * c);
      auto* wp = reinterpret_cast<std::int8_t*>(wb.data());
      for (std::size_t i = 0; i < wb.size(); ++i) wp[i] = static_cast<std::int8_t>(idist(rng));
      store.push_back(std::move(wb));
      entries.emplace_back(stem + ".weight", TensorView{Dtype::i8, {r, c}, store.back().data(), store.back().size()});

      std::vector<std::byte> sb(static_cast<std::size_t>(r) * sizeof(float));
      auto* sp = reinterpret_cast<float*>(sb.data());
      for (int i = 0; i < r; ++i) sp[i] = sdist(rng);
      store.push_back(std::move(sb));
      entries.emplace_back(stem + ".weight_scale",
                           TensorView{Dtype::f32, {r}, store.back().data(), store.back().size()});

      std::vector<std::byte> cb(cq.size());
      std::memcpy(cb.data(), cq.data(), cq.size());
      store.push_back(std::move(cb));
      entries.emplace_back(stem + ".comfy_quant",
                           TensorView{Dtype::u8, {static_cast<std::int64_t>(cq.size())}, store.back().data(),
                                      store.back().size()});
    };
    add_bf16("embed_image_indicator.weight", {2, D});
    add_bf16("reference_latent_indicator.weight", {2, D});
    add_bf16("llm_cond_norm.weight", {LLM}, 1.0f);
    add_lin_bf16("input_proj", D, 128, true);
    add_lin_bf16("ref_latent_proj", D, 512, true);
    add_lin_bf16("llm_cond_proj", D, LLM, true);
    add_lin_bf16("t_embedding.mlp_in", D, D, true);
    add_lin_bf16("t_embedding.mlp_out", D, D, true);
    add_lin_bf16("adaln_proj", ADALN, D, true);
    add_lin_bf16("final_layer.adaln_modulation", D, ADALN, true);
    add_lin_bf16("final_layer.linear", 128, D, true);
    for (int i = 0; i < LAYERS; ++i) {
      const std::string bp = "layers." + std::to_string(i) + ".";
      add_bf16(bp + "attention_norm1.weight", {D}, 1.0f);
      add_bf16(bp + "attention_norm2.weight", {D}, 1.0f);
      add_bf16(bp + "ffn_norm1.weight", {D}, 1.0f);
      add_bf16(bp + "ffn_norm2.weight", {D}, 1.0f);
      add_bf16(bp + "attention.norm_q.weight", {H_DIM}, 1.0f);
      add_bf16(bp + "attention.norm_k.weight", {H_DIM}, 1.0f);
      add_lin_i8(bp + "adaln_modulation", 4 * D, ADALN);
      add_bf16(bp + "adaln_modulation.bias", {4 * D}, 0.01f);
      add_lin_i8(bp + "attention.qkv", 3 * D, D);
      add_lin_i8(bp + "attention.o", D, D);
      add_lin_i8(bp + "feed_forward.w1", MLP, D);
      add_lin_i8(bp + "feed_forward.w2", D, MLP);
      add_lin_i8(bp + "feed_forward.w3", MLP, D);
    }
    write_safetensors(i8_p, entries);

    auto i8_owner = std::make_shared<const Safetensors>(i8_p);
    const auto i8_arch = probe_arch(*i8_owner);
    require(i8_arch.has_value(), "probe synthetic int8 dit");

    auto eval_one = [&](Ideogram4Dit& dit) {
      CondSpec cond{llm_h.data(), 12, nullptr, 0, {}, 4, 4};
      dit.prepare_conditioning(cond, st.get());
      dit.prepare_timesteps(ts, st.get());
      dit.evaluate_step(0, reinterpret_cast<const float*>(d_z.at(0)), reinterpret_cast<__nv_bfloat16*>(d_v.at(0)),
                        plan::CudaGraph::off, st.get());
      std::vector<__nv_bfloat16> out(z_h.size());
      CUDA_CHECK(cudaMemcpyAsync(out.data(), d_v.at(0), out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                                 st.get()));
      CUDA_CHECK(cudaStreamSynchronize(st.get()));
      return out;
    };

    Ideogram4Dit d_res;
    d_res.load(i8_owner, *i8_arch, linear::Format::int8, {}, 0, dir, st.get());
    const auto out_res = eval_one(d_res);

    d_res.set_resident(2, st.get());
    const auto out_half = eval_one(d_res);
    require(std::memcmp(out_res.data(), out_half.data(), out_res.size() * sizeof(__nv_bfloat16)) == 0,
            "INT8-ConvRot resident(4/4) vs set_resident(2/4) bit-identical");

    d_res.set_resident(0, st.get());
    const auto out_zero = eval_one(d_res);
    require(std::memcmp(out_res.data(), out_zero.data(), out_res.size() * sizeof(__nv_bfloat16)) == 0,
            "INT8-ConvRot resident(4/4) vs set_resident(0/4) bit-identical");

    Ideogram4Dit d_unmapped;
    d_unmapped.load(i8_owner, *i8_arch, linear::Format::int8, {}, std::size_t(1) << 20, dir, st.get());
    require(d_unmapped.resident_blocks() == 0, "INT8-ConvRot tiny budget loads 0 resident blocks");
    const auto out_unmapped = eval_one(d_unmapped);
    require(std::memcmp(out_res.data(), out_unmapped.data(), out_res.size() * sizeof(__nv_bfloat16)) == 0,
            "INT8-ConvRot resident(4/4) vs unmapped streaming(0/4) bit-identical");
  }
}

}

int main() {
  test_dit_graph_streaming_and_lora();
  return 0;
}
