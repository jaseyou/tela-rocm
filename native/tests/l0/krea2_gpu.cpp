#include "common/test_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/krea2/config.h"
#include "models/krea2/dit.h"
#include "models/krea2/options.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::krea2;
namespace fs = std::filesystem;

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size() && !a.empty(), "cosine_sim: size mismatch");
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// 合成小型 Krea 2 SingleStreamDiT（支持 GQA 4Q/2KV、txtfusion 2+2 层 + 12 层 projector、ConvRot-256 量化与 LoRA）
void build_synthetic_krea2_dit(const fs::path& path) {
  constexpr int D = 512;       // 4 heads * 128
  constexpr int KV_D = 256;    // 2 kvheads * 128（GQA 2:1）
  constexpr int MLP = 512;     // 256 倍数，支持 OTF INT8 ConvRot-256
  constexpr int TD = 256;      // 2 txtheads * 128
  constexpr int TMLP = 512;
  constexpr int LAYERS = 2;
  constexpr int TXTLAYERS = 12;
  constexpr int PC = 64;       // 16 * 2 * 2

  std::mt19937 rng(20261216);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);

  std::vector<std::vector<std::uint16_t>> bf16_store;
  std::vector<std::vector<float>> f32_store;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float fixed_val = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t s : shape) n *= static_cast<std::size_t>(s);
    std::vector<std::uint16_t> buf(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float fv = (fixed_val != 999.0f) ? fixed_val : dist(rng);
      const __nv_bfloat16 b = __float2bfloat16_rn(fv);
      buf[i] = *reinterpret_cast<const std::uint16_t*>(&b);
    }
    bf16_store.push_back(std::move(buf));
    const auto& back = bf16_store.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::bf16, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(std::uint16_t)});
  };

  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float fixed_val = 0.0f) {
    std::size_t n = 1;
    for (std::int64_t s : shape) n *= static_cast<std::size_t>(s);
    std::vector<float> buf(n, fixed_val);
    f32_store.push_back(std::move(buf));
    const auto& back = f32_store.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };

  add_bf16("first.weight", {D, PC});
  add_bf16("first.bias", {D});
  add_bf16("tmlp.0.weight", {D, 256});
  add_bf16("tmlp.0.bias", {D});
  add_bf16("tmlp.2.weight", {D, D});
  add_bf16("tmlp.2.bias", {D});
  add_bf16("tproj.1.weight", {6 * D, D});
  add_bf16("tproj.1.bias", {6 * D});
  add_f32("txtmlp.0.scale", {TD}, 0.0f);
  add_bf16("txtmlp.1.weight", {D, TD});
  add_bf16("txtmlp.1.bias", {D});
  add_bf16("txtmlp.3.weight", {D, D});
  add_bf16("txtmlp.3.bias", {D});
  add_f32("last.norm.scale", {D}, 0.0f);
  add_bf16("last.modulation.lin", {2, D});
  add_bf16("last.linear.weight", {PC, D});
  add_bf16("last.linear.bias", {PC});
  add_bf16("txtfusion.projector.weight", {1, TXTLAYERS}, 1.0f / float(TXTLAYERS));

  for (const char* sub : {"layerwise_blocks", "refiner_blocks"}) {
    for (int i = 0; i < 2; ++i) {
      const std::string p = std::string("txtfusion.") + sub + "." + std::to_string(i) + ".";
      add_f32(p + "prenorm.scale", {TD}, 0.0f);
      add_f32(p + "postnorm.scale", {TD}, 0.0f);
      add_f32(p + "attn.qknorm.qnorm.scale", {128}, 0.0f);
      add_f32(p + "attn.qknorm.knorm.scale", {128}, 0.0f);
      add_bf16(p + "attn.wq.weight", {TD, TD});
      add_bf16(p + "attn.wk.weight", {TD, TD});
      add_bf16(p + "attn.wv.weight", {TD, TD});
      add_bf16(p + "attn.gate.weight", {TD, TD});
      add_bf16(p + "attn.wo.weight", {TD, TD});
      add_bf16(p + "mlp.gate.weight", {TMLP, TD});
      add_bf16(p + "mlp.up.weight", {TMLP, TD});
      add_bf16(p + "mlp.down.weight", {TD, TMLP});
    }
  }

  for (int i = 0; i < LAYERS; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    add_bf16(p + "mod.lin", {6 * D});
    add_f32(p + "prenorm.scale", {D}, 0.0f);
    add_f32(p + "postnorm.scale", {D}, 0.0f);
    add_f32(p + "attn.qknorm.qnorm.scale", {128}, 0.0f);
    add_f32(p + "attn.qknorm.knorm.scale", {128}, 0.0f);
    add_bf16(p + "attn.wq.weight", {D, D});
    add_bf16(p + "attn.wk.weight", {KV_D, D});
    add_bf16(p + "attn.wv.weight", {KV_D, D});
    add_bf16(p + "attn.gate.weight", {D, D});
    add_bf16(p + "attn.wo.weight", {D, D});
    add_bf16(p + "mlp.gate.weight", {MLP, D});
    add_bf16(p + "mlp.up.weight", {MLP, D});
    add_bf16(p + "mlp.down.weight", {D, MLP});
  }

  write_safetensors(path, entries);
}

// 合成 Diffusers 风格 LoRA（覆盖主干 blocks、txtfusion、projector、img_in、final_layer、tmlp、tproj、txt_in）
void build_synthetic_krea2_lora(const fs::path& path) {
  constexpr int D = 512;
  constexpr int KV_D = 256;
  constexpr int MLP = 512;
  constexpr int TD = 256;
  constexpr int TMLP = 512;
  constexpr int R = 8;

  std::mt19937 rng(98765);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  std::vector<std::vector<float>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string stem, int out_r, int in_c) {
    std::vector<float> down(std::size_t(R) * in_c);
    std::vector<float> up(std::size_t(out_r) * R);
    for (float& v : down) v = dist(rng);
    for (float& v : up) v = dist(rng);
    storage.push_back(std::move(down));
    const auto& bd = storage.back();
    entries.emplace_back(stem + ".lora_A.weight",
                         TensorView{Dtype::f32, {R, in_c}, reinterpret_cast<const std::byte*>(bd.data()),
                                    bd.size() * sizeof(float)});
    storage.push_back(std::move(up));
    const auto& bu = storage.back();
    entries.emplace_back(stem + ".lora_B.weight",
                         TensorView{Dtype::f32, {out_r, R}, reinterpret_cast<const std::byte*>(bu.data()),
                                    bu.size() * sizeof(float)});
  };

  add("transformer.img_in", D, 64);
  add("transformer.final_layer.linear", 64, D);
  add("transformer.time_embed.linear_1", D, 256);
  add("transformer.time_mod_proj", 6 * D, D);
  add("transformer.txt_in.linear_1", D, TD);
  add("transformer.text_fusion.projector", 1, 12);
  add("transformer.text_fusion.layerwise_blocks.0.attn.to_q", TD, TD);
  add("transformer.text_fusion.refiner_blocks.1.ff.up", TMLP, TD);

  for (int i = 0; i < 2; ++i) {
    const std::string p = "transformer.transformer_blocks." + std::to_string(i) + ".";
    add(p + "attn.to_q", D, D);
    add(p + "attn.to_k", KV_D, D);
    add(p + "attn.to_v", KV_D, D);
    add(p + "attn.to_gate", D, D);
    add(p + "attn.to_out.0", D, D);
    add(p + "ff.gate", MLP, D);
    add(p + "ff.up", MLP, D);
    add(p + "ff.down", D, MLP);
  }

  write_safetensors(path, entries);
}

void test_krea2_dit_and_graph(cudaStream_t stream) {
  const fs::path tmp = fs::temp_directory_path() / "tela_test_krea2";
  fs::create_directories(tmp);
  const fs::path ckpt_path = tmp / "krea2.safetensors";
  const fs::path lora_path = tmp / "retro.safetensors";
  build_synthetic_krea2_dit(ckpt_path);
  build_synthetic_krea2_lora(lora_path);

  auto st = std::make_shared<const Safetensors>(ckpt_path);
  const auto arch_opt = probe_arch(*st);
  require(arch_opt.has_value(), "probe_arch failed on synthetic krea2");
  const ArchConfig arch = *arch_opt;
  require(arch.layers == 2 && arch.features == 512 && arch.heads == 4 && arch.kvheads == 2 && arch.txtdim == 256,
          "probed krea2 arch mismatch");

  constexpr int L_TXT = 11;
  constexpr int LAT_H = 8, LAT_W = 8;  // 4x4 = 16 img tokens
  const std::size_t z_elems = std::size_t(16) * LAT_H * LAT_W;
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<__nv_bfloat16> taps_host(std::size_t(L_TXT) * 12u * arch.txtdim);
  for (auto& x : taps_host) x = __float2bfloat16_rn(dist(rng));
  std::vector<float> z_host(z_elems);
  for (float& x : z_host) x = dist(rng);

  Arena dz, dv;
  dz.resize(z_elems * sizeof(float));
  dv.resize(z_elems * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(dz.at(0), z_host.data(), z_elems * sizeof(float), cudaMemcpyHostToDevice, stream));

  const float ts[2] = {0.85f, 0.42f};
  auto run_once = [&](Krea2Dit& dit, int step, plan::CudaGraph gm) {
    dit.evaluate_step(0, step, reinterpret_cast<const float*>(dz.at(0)), reinterpret_cast<float*>(dv.at(0)), gm, stream);
    std::vector<float> out(z_elems);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), dv.at(0), z_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  };

  CondSpec cond{.taps_host = taps_host.data(), .l_text = L_TXT, .lat_h = LAT_H, .lat_w = LAT_W};

  // 1. BF16 eager vs HIP Graph vs streamed (1/2) vs park/restore
  Krea2Dit dit_bf16;
  dit_bf16.load(st, arch, linear::Format::bf16, {}, 0, tmp, stream);
  dit_bf16.prepare_timesteps(ts, stream);
  dit_bf16.prepare_conditioning(0, cond, stream);

  const auto out_bf16_eager = run_once(dit_bf16, 0, plan::CudaGraph::off);
  (void)run_once(dit_bf16, 0, plan::CudaGraph::on);  // warm
  const auto out_bf16_graph = run_once(dit_bf16, 0, plan::CudaGraph::on);  // capture + replay
  const auto out_bf16_replay = run_once(dit_bf16, 0, plan::CudaGraph::on); // replay
  require(dit_bf16.graph_cache_size() == 1, "krea2 bf16 graph should capture");
  require(cosine_sim(out_bf16_eager, out_bf16_graph) > 0.999999, "bf16 eager vs graph");
  require(out_bf16_graph == out_bf16_replay, "bf16 graph replay must be bit-identical");

  dit_bf16.set_resident(1, stream, 2);
  const auto out_streamed = run_once(dit_bf16, 0, plan::CudaGraph::off);
  require(cosine_sim(out_bf16_eager, out_streamed) > 0.999999, "bf16 resident vs streamed");

  require(dit_bf16.free_vram(stream), "krea2 free_vram should park");
  dit_bf16.prepare_timesteps(ts, stream);
  dit_bf16.prepare_conditioning(0, cond, stream);
  const auto out_restored = run_once(dit_bf16, 0, plan::CudaGraph::off);
  require(cosine_sim(out_bf16_eager, out_restored) > 0.999999, "bf16 restored parity");
  dit_bf16.release_vram();

  // 2. OTF INT8 ConvRot-256 融合路径 vs BF16 + HIP Graph 捕获回放
  Krea2Dit dit_i8;
  dit_i8.load(st, arch, linear::Format::int8, {}, 0, tmp, stream);
  dit_i8.prepare_timesteps(ts, stream);
  dit_i8.prepare_conditioning(0, cond, stream);
  const auto out_i8_eager = run_once(dit_i8, 0, plan::CudaGraph::off);
  require(cosine_sim(out_bf16_eager, out_i8_eager) > 0.998,
          "krea2 int8 vs bf16 cosine too low: " + std::to_string(cosine_sim(out_bf16_eager, out_i8_eager)));
  (void)run_once(dit_i8, 0, plan::CudaGraph::on);
  const auto out_i8_graph = run_once(dit_i8, 0, plan::CudaGraph::on);
  const auto out_i8_replay = run_once(dit_i8, 0, plan::CudaGraph::on);
  require(dit_i8.graph_cache_size() == 1, "krea2 int8 graph should capture");
  require(cosine_sim(out_i8_eager, out_i8_graph) > 0.999999, "int8 eager vs graph");
  require(out_i8_graph == out_i8_replay, "int8 graph replay bit-identical");
  dit_i8.release_vram();

  // 3. Diffusers LoRA fold vs branch 严格一致（涵盖 blocks + txtfusion + projector + top-level）
  const lora::File lf_fold{.path = lora_path, .strength = 0.8f, .apply = lora::Apply::fold};
  const lora::File lf_branch{.path = lora_path, .strength = 0.8f, .apply = lora::Apply::branch};

  Krea2Dit dit_fold, dit_branch;
  dit_fold.load(st, arch, linear::Format::bf16, std::span(&lf_fold, 1), 0, tmp, stream);
  dit_fold.prepare_timesteps(ts, stream);
  dit_fold.prepare_conditioning(0, cond, stream);
  const auto out_fold = run_once(dit_fold, 0, plan::CudaGraph::off);

  dit_branch.load(st, arch, linear::Format::bf16, std::span(&lf_branch, 1), 0, tmp, stream);
  dit_branch.prepare_timesteps(ts, stream);
  dit_branch.prepare_conditioning(0, cond, stream);
  const auto out_branch = run_once(dit_branch, 0, plan::CudaGraph::off);

  const double cos_lora = cosine_sim(out_fold, out_branch);
  require(cos_lora > 0.9999, "krea2 lora fold vs branch mismatch: " + std::to_string(cos_lora));
  require(cosine_sim(out_bf16_eager, out_fold) < 0.9999, "krea2 lora must materially change output");

  fs::remove_all(tmp);
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "krea2_gpu: SKIP (no GPU)\n";
    return 77;
  }
  gpu::Stream s = gpu::Stream::create();
  test_krea2_dit_and_graph(s);
  std::cout << "krea2_gpu: PASS\n";
  return 0;
}
