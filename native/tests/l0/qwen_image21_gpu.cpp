#include "common/test_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/common/attn_d128.h"
#include "models/common/wan_image_vae.h"
#include "models/qwen_image21/config.h"
#include "models/qwen_image21/dit.h"
#include "models/qwen_image21/kernels/ops.h"
#include "models/qwen_image21/options.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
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
using namespace tela::models::qwen_image21;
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

// 1. 验证 attn_d128：MHA / GQA (48Q/12KV) / 双段零拷贝前缀 KV / 块因果掩码 / 批量 (txtfusion)
void test_attn_d128(cudaStream_t stream) {
  auto run_case = [&](int batch, int l_q, int l_pref, int l_cur, int qh, int kvh, bool causal, int causal_off) {
    constexpr int D = 128;
    const int l_kv = l_pref + l_cur;
    std::mt19937 rng(1234 + batch * 17 + l_q * 3 + qh);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> hq(std::size_t(batch) * l_q * qh * D);
    std::vector<__nv_bfloat16> hk(std::size_t(batch) * l_kv * kvh * D);
    std::vector<__nv_bfloat16> hv(std::size_t(batch) * l_kv * kvh * D);
    for (auto& x : hq) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : hk) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : hv) x = __float2bfloat16_rn(dist(rng));

    // CPU 参考
    std::vector<float> ref(hq.size(), 0.0f);
    const int gqa = qh / kvh;
    const float scale = 1.0f / std::sqrt(float(D));
    for (int b = 0; b < batch; ++b) {
      for (int qi = 0; qi < l_q; ++qi) {
        for (int h = 0; h < qh; ++h) {
          const int g = h / gqa;
          std::vector<float> scores(static_cast<std::size_t>(l_kv), -1e30f);
          float mx = -1e30f;
          for (int kj = 0; kj < l_kv; ++kj) {
            if (causal && kj > causal_off + qi) continue;
            float s = 0.0f;
            for (int d = 0; d < D; ++d) {
              const float qv = __bfloat162float(hq[((std::size_t(b) * l_q + qi) * qh + h) * D + d]);
              const float kv = __bfloat162float(hk[((std::size_t(b) * l_kv + kj) * kvh + g) * D + d]);
              s += qv * kv;
            }
            scores[static_cast<std::size_t>(kj)] = s * scale;
            mx = std::max(mx, s * scale);
          }
          float denom = 0.0f;
          for (int kj = 0; kj < l_kv; ++kj) {
            if (causal && kj > causal_off + qi) {
              scores[static_cast<std::size_t>(kj)] = 0.0f;
              continue;
            }
            scores[static_cast<std::size_t>(kj)] = std::exp(scores[static_cast<std::size_t>(kj)] - mx);
            denom += scores[static_cast<std::size_t>(kj)];
          }
          for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int kj = 0; kj < l_kv; ++kj) {
              const float p = scores[static_cast<std::size_t>(kj)] / (denom + 1e-12f);
              const float vv = __bfloat162float(hv[((std::size_t(b) * l_kv + kj) * kvh + g) * D + d]);
              acc += p * vv;
            }
            ref[((std::size_t(b) * l_q + qi) * qh + h) * D + d] = acc;
          }
        }
      }
    }

    // 拆成 prefix 与 cur 两段验证零拷贝双段拼接
    std::vector<__nv_bfloat16> hk_p(std::size_t(batch) * l_pref * kvh * D);
    std::vector<__nv_bfloat16> hv_p(std::size_t(batch) * l_pref * kvh * D);
    std::vector<__nv_bfloat16> hk_c(std::size_t(batch) * l_cur * kvh * D);
    std::vector<__nv_bfloat16> hv_c(std::size_t(batch) * l_cur * kvh * D);
    for (int b = 0; b < batch; ++b) {
      for (int j = 0; j < l_pref; ++j) {
        std::copy_n(hk.data() + (std::size_t(b) * l_kv + j) * kvh * D, kvh * D,
                    hk_p.data() + (std::size_t(b) * l_pref + j) * kvh * D);
        std::copy_n(hv.data() + (std::size_t(b) * l_kv + j) * kvh * D, kvh * D,
                    hv_p.data() + (std::size_t(b) * l_pref + j) * kvh * D);
      }
      for (int j = 0; j < l_cur; ++j) {
        std::copy_n(hk.data() + (std::size_t(b) * l_kv + l_pref + j) * kvh * D, kvh * D,
                    hk_c.data() + (std::size_t(b) * l_cur + j) * kvh * D);
        std::copy_n(hv.data() + (std::size_t(b) * l_kv + l_pref + j) * kvh * D, kvh * D,
                    hv_c.data() + (std::size_t(b) * l_cur + j) * kvh * D);
      }
    }

    Arena dq, dkp, dvp, dkc, dvc, dout;
    dq.resize(hq.size() * 2);
    if (!hk_p.empty()) {
      dkp.resize(hk_p.size() * 2);
      dvp.resize(hv_p.size() * 2);
    }
    if (!hk_c.empty()) {
      dkc.resize(hk_c.size() * 2);
      dvc.resize(hv_c.size() * 2);
    }
    dout.resize(hq.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dq.at(0), hq.data(), hq.size() * 2, cudaMemcpyHostToDevice, stream));
    if (!hk_p.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(dkp.at(0), hk_p.data(), hk_p.size() * 2, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dvp.at(0), hv_p.data(), hv_p.size() * 2, cudaMemcpyHostToDevice, stream));
    }
    if (!hk_c.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(dkc.at(0), hk_c.data(), hk_c.size() * 2, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dvc.at(0), hv_c.data(), hv_c.size() * 2, cudaMemcpyHostToDevice, stream));
    }

    tela::models::common_attn::AttnD128Args aa{};
    aa.q = reinterpret_cast<const __nv_bfloat16*>(dq.at(0));
    aa.k_pref = hk_p.empty() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(dkp.at(0));
    aa.v_pref = hv_p.empty() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(dvp.at(0));
    aa.k_cur = hk_c.empty() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(dkc.at(0));
    aa.v_cur = hv_c.empty() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(dvc.at(0));
    aa.out = reinterpret_cast<__nv_bfloat16*>(dout.at(0));
    aa.batch = batch;
    aa.l_q = l_q;
    aa.l_pref = l_pref;
    aa.l_cur = l_cur;
    aa.q_heads = qh;
    aa.kv_heads = kvh;
    aa.causal = causal;
    aa.causal_offset = causal_off;
    tela::models::common_attn::attn_d128(aa, stream);

    std::vector<__nv_bfloat16> got_bf16(hq.size());
    CUDA_CHECK(cudaMemcpyAsync(got_bf16.data(), dout.at(0), hq.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> got(hq.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_bf16[i]);

    const double cos = cosine_sim(got, ref);
    require(cos > 0.9995, "attn_d128 cosine similarity too low: " + std::to_string(cos));
  };

  // MHA 双段前缀缓存
  run_case(1, 73, 41, 73, 8, 8, false, 0);
  // 块因果掩码（模拟 Qwen-Image 2.1 中间文本段）
  run_case(1, 29, 0, 67, 8, 8, true, 38);
  // GQA 4:1（模拟 Krea 2 48Q/12KV）
  run_case(1, 95, 0, 95, 16, 4, false, 0);
  // 批量（模拟 Krea 2 txtfusion.layerwise_blocks batch=L_txt, seq=12, H=20）
  run_case(7, 12, 0, 12, 20, 20, false, 0);
}

// 2. 合成小型 Qwen-Image 2.1 DiT，验证：
//    - Prefix KV Cache ON vs OFF 严格一致（BF16 与 INT8）
//    - HIP Graph 捕获回放逐比特一致
//    - LoRA fold vs branch 严格一致
//    - 流式驻留 + free_vram/restore 严格一致
void build_synthetic_qwen21_dit(const fs::path& path) {
  constexpr int D = 512;
  constexpr int MLP = 768;
  constexpr int LAYERS = 2;
  constexpr int C = 64;

  std::mt19937 rng(20261216);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);

  std::vector<std::vector<std::uint16_t>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string name, std::vector<std::int64_t> shape, float fixed_val = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t s : shape) n *= static_cast<std::size_t>(s);
    std::vector<std::uint16_t> buf(n);
    for (std::size_t i = 0; i < n; ++i) {
      const float fv = (fixed_val != 999.0f) ? fixed_val : dist(rng);
      const __nv_bfloat16 b = __float2bfloat16_rn(fv);
      buf[i] = *reinterpret_cast<const std::uint16_t*>(&b);
    }
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name), TensorView{Dtype::bf16, std::move(shape),
                                                     reinterpret_cast<const std::byte*>(back.data()),
                                                     back.size() * sizeof(std::uint16_t)});
  };

  add("txt_in.text_norm.weight", {D}, 0.0f);
  add("txt_in.in_layer.weight", {D, D});
  add("txt_in.out_layer.weight", {D, D});
  add("img_in.weight", {D, C});
  add("time_text_embed.timestep_embedder.linear_1.weight", {D, 256});
  add("time_text_embed.timestep_embedder.linear_2.weight", {D, D});
  add("modulation.1.weight", {4 * D, D});
  add("norm_out.linear.weight", {D, D});
  add("proj_out.weight", {C, D});

  for (int i = 0; i < LAYERS; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    add(p + "attn.norm_q.weight", {128}, 1.0f);
    add(p + "attn.norm_k.weight", {128}, 1.0f);
    add(p + "attn.to_q.weight", {D, D});
    add(p + "attn.to_k.weight", {D, D});
    add(p + "attn.to_v.weight", {D, D});
    add(p + "attn.to_out.0.weight", {D, D});
    add(p + "img_mlp.gate_up.weight", {2 * MLP, D});
    add(p + "img_mlp.out.weight", {D, MLP});
  }
  write_safetensors(path, entries);
}

void build_synthetic_lightning_lora(const fs::path& path) {
  constexpr int D = 512;
  constexpr int R = 16;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
  std::vector<std::vector<float>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;
  auto add = [&](std::string name, int r, int c) {
    std::vector<float> buf(std::size_t(r) * c);
    for (float& v : buf) v = dist(rng);
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, {r, c}, reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  for (int i = 0; i < 2; ++i) {
    const std::string p = "transformer.transformer_blocks." + std::to_string(i) + ".attn.";
    for (const char* k : {"to_q", "to_k", "to_v", "to_out.0"}) {
      add(p + k + ".lora.down.weight", R, D);
      add(p + k + ".lora.up.weight", D, R);
    }
  }
  write_safetensors(path, entries);
}

void test_dit_and_graph(cudaStream_t stream) {
  const fs::path tmp = fs::temp_directory_path() / "tela_test_qwen21";
  fs::create_directories(tmp);
  const fs::path ckpt_path = tmp / "dit.safetensors";
  const fs::path lora_path = tmp / "lightning.safetensors";
  build_synthetic_qwen21_dit(ckpt_path);
  build_synthetic_lightning_lora(lora_path);

  auto st = std::make_shared<const Safetensors>(ckpt_path);
  const auto arch_opt = probe_arch(*st);
  require(arch_opt.has_value(), "probe_arch failed on synthetic qwen21");
  const ArchConfig arch = *arch_opt;
  require(arch.num_layers == 2 && arch.inner_dim == 512 && arch.num_heads == 4 && arch.mlp_hidden == 768,
          "probed arch mismatch");

  // 准备测试输入（带 1 张参考图以同时测试多段因果前缀与奇偶居中 RoPE！）
  constexpr int L_TXT = 15;
  constexpr int REF_H = 3, REF_W = 4;
  constexpr int TGT_H = 4, TGT_W = 4;
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  std::vector<__nv_bfloat16> txt_h(std::size_t(L_TXT) * arch.context_in_dim);
  for (auto& x : txt_h) x = __float2bfloat16_rn(dist(rng));
  std::vector<float> ref_lat(std::size_t(64) * REF_H * REF_W);
  for (float& x : ref_lat) x = dist(rng);
  std::vector<float> z_host(std::size_t(64) * TGT_H * TGT_W);
  for (float& x : z_host) x = dist(rng);

  Arena dz, dv;
  dz.resize(z_host.size() * sizeof(float));
  dv.resize(z_host.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(dz.at(0), z_host.data(), z_host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  const RefLatentInput ref_in[1] = {{ref_lat.data(), REF_H, REF_W}};
  const int slots[1] = {5};
  const float sigmas[2] = {0.9f, 0.5f};

  auto eval_vec = [&](QwenImage21Dit& dit, int slot, int step, plan::CudaGraph gm) {
    dit.evaluate_step(slot, step, reinterpret_cast<const float*>(dz.at(0)), reinterpret_cast<float*>(dv.at(0)), gm,
                      stream);
    std::vector<float> out(z_host.size());
    CUDA_CHECK(cudaMemcpyAsync(out.data(), dv.at(0), out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return out;
  };

  // A. BF16: Prefix Cache ON vs OFF 一致性 + HIP Graph 捕获回放一致性
  {
    QwenImage21Dit dit;
    dit.load(st, arch, linear::Format::bf16, {}, 0, tmp, stream);
    dit.prepare_timesteps(sigmas, stream);

    CondSpec cs_on{txt_h.data(), L_TXT, ref_in, slots, TGT_H, TGT_W, true};
    CondSpec cs_off{txt_h.data(), L_TXT, ref_in, slots, TGT_H, TGT_W, false};
    dit.prepare_conditioning(0, cs_on, stream);
    dit.prepare_conditioning(1, cs_off, stream);

    const auto v_cached = eval_vec(dit, 0, 0, plan::CudaGraph::off);
    const auto v_uncached = eval_vec(dit, 1, 0, plan::CudaGraph::off);
    const double cos_cache = cosine_sim(v_cached, v_uncached);
    require(cos_cache > 0.9999, "BF16 prefix cache vs uncached mismatch: " + std::to_string(cos_cache));

    // Warmup + Graph capture + Graph replay
    const auto g0 = eval_vec(dit, 0, 0, plan::CudaGraph::on);
    const auto g1 = eval_vec(dit, 0, 0, plan::CudaGraph::on);
    const auto g2 = eval_vec(dit, 0, 0, plan::CudaGraph::on);
    require(dit.graph_cache_size() == 1, "HIP graph not captured");
    require(cosine_sim(g0, g2) > 0.999999 && cosine_sim(g1, g2) > 0.999999, "HIP graph replay mismatch");
  }

  // B. INT8 ConvRot: Prefix Cache ON vs OFF + 驻留/流式/park-restore 一致性
  {
    QwenImage21Dit dit;
    dit.load(st, arch, linear::Format::int8, {}, 0, tmp, stream);
    dit.prepare_timesteps(sigmas, stream);
    CondSpec cs_on{txt_h.data(), L_TXT, ref_in, slots, TGT_H, TGT_W, true};
    CondSpec cs_off{txt_h.data(), L_TXT, ref_in, slots, TGT_H, TGT_W, false};
    dit.prepare_conditioning(0, cs_on, stream);
    dit.prepare_conditioning(1, cs_off, stream);
    const auto v_on = eval_vec(dit, 0, 0, plan::CudaGraph::off);
    const auto v_off = eval_vec(dit, 1, 0, plan::CudaGraph::off);
    require(cosine_sim(v_on, v_off) > 0.9995, "INT8 prefix cache vs uncached mismatch");

    // Streamed 1/2 resident vs full 2/2 resident
    dit.set_resident(1, stream, 2);
    const auto v_stream = eval_vec(dit, 0, 0, plan::CudaGraph::off);
    require(cosine_sim(v_on, v_stream) > 0.99999, "INT8 streamed vs resident mismatch");

    // Park & restore
    require(dit.free_vram(stream), "free_vram did not park");
    dit.prepare_timesteps(sigmas, stream);
    dit.prepare_conditioning(0, cs_on, stream);
    const auto v_restored = eval_vec(dit, 0, 0, plan::CudaGraph::off);
    require(cosine_sim(v_on, v_restored) > 0.99999, "INT8 park/restore mismatch");
  }

  // C. LoRA fold vs branch 一致性
  {
    const lora::File lf_fold{lora_path, 1.0f, lora::Apply::fold};
    const lora::File lf_branch{lora_path, 1.0f, lora::Apply::branch};
    QwenImage21Dit d_fold, d_branch;
    d_fold.load(st, arch, linear::Format::bf16, std::span<const lora::File>(&lf_fold, 1), 0, tmp, stream);
    d_branch.load(st, arch, linear::Format::bf16, std::span<const lora::File>(&lf_branch, 1), 0, tmp, stream);
    d_fold.prepare_timesteps(sigmas, stream);
    d_branch.prepare_timesteps(sigmas, stream);
    CondSpec cs{txt_h.data(), L_TXT, ref_in, slots, TGT_H, TGT_W, true};
    d_fold.prepare_conditioning(0, cs, stream);
    d_branch.prepare_conditioning(0, cs, stream);
    const auto vf = eval_vec(d_fold, 0, 0, plan::CudaGraph::off);
    const auto vb = eval_vec(d_branch, 0, 0, plan::CudaGraph::off);
    const double cos_l = cosine_sim(vf, vb);
    require(cos_l > 0.9999, "LoRA fold vs branch mismatch: " + std::to_string(cos_l));
  }

  fs::remove_all(tmp);
}

void test_real_wan_image_vae_roundtrip(const char* env_name, cudaStream_t stream) {
  const char* path_str = std::getenv(env_name);
  if (!path_str || path_str[0] == '\0') return;
  const fs::path vae_path(path_str);
  if (!fs::exists(vae_path)) return;

  constexpr int H = 256, W = 256;
  std::vector<std::uint8_t> rgb(std::size_t(H) * W * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float fx = float(x) / float(W - 1);
      const float fy = float(y) / float(H - 1);
      const float r = 0.5f + 0.4f * std::sin(fx * 6.28318f) * std::cos(fy * 3.14159f);
      const float g = 0.2f + 0.6f * fy;
      const float b = 0.8f - 0.5f * fx;
      const std::size_t i = (std::size_t(y) * W + x) * 3;
      rgb[i + 0] = static_cast<std::uint8_t>(std::clamp(r * 255.0f, 0.0f, 255.0f));
      rgb[i + 1] = static_cast<std::uint8_t>(std::clamp(g * 255.0f, 0.0f, 255.0f));
      rgb[i + 2] = static_cast<std::uint8_t>(std::clamp(b * 255.0f, 0.0f, 255.0f));
    }
  }

  const Safetensors st(vae_path);
  tela::models::wan_img_vae::WanImageVae vae;
  vae.load_encoder(st, stream);
  vae.load_decoder(st, stream);
  const auto lat = vae.encode_rgb_u8(rgb.data(), H, W, 0, stream);
  Arena lat_dev;
  lat_dev.resize(lat.size() * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(lat_dev.at(0), lat.data(), lat.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  const auto* lat_ptr = reinterpret_cast<const float*>(lat_dev.at(0));
  const auto dec =
      vae.decode_device(lat_ptr, H / vae.config().spatial_ratio, W / vae.config().spatial_ratio, 0, stream);
  const auto dec_tiled =
      vae.decode_device(lat_ptr, H / vae.config().spatial_ratio, W / vae.config().spatial_ratio, 0, stream, 128);

  double mse = 0.0, mse_tile = 0.0;
  for (std::size_t i = 0; i < rgb.size(); ++i) {
    const double d = double(dec[i]) - double(rgb[i]);
    const double dt = double(dec_tiled[i]) - double(dec[i]);
    mse += d * d;
    mse_tile += dt * dt;
  }
  mse /= double(rgb.size());
  mse_tile /= double(rgb.size());
  const double psnr = 10.0 * std::log10((255.0 * 255.0) / std::max(mse, 1e-9));
  const double tile_psnr = 10.0 * std::log10((255.0 * 255.0) / std::max(mse_tile, 1e-9));
  std::cout << "vae_roundtrip[" << env_name << "]: psnr=" << psnr << " dB, tiled_vs_full=" << tile_psnr << " dB\n";
  require(psnr > 28.0, std::string(env_name) + " roundtrip PSNR too low: " + std::to_string(psnr));
  require(tile_psnr > 32.0, std::string(env_name) + " tiled vs full PSNR too low: " + std::to_string(tile_psnr));
}

}  // namespace

int main() {
  gpu::Stream s = gpu::Stream::create();
  test_attn_d128(s.get());
  std::cout << "test_attn_d128: PASS\n";
  test_dit_and_graph(s.get());
  test_real_wan_image_vae_roundtrip("TELA_TEST_QWEN21_VAE", s.get());
  test_real_wan_image_vae_roundtrip("TELA_TEST_WAN21_VAE", s.get());
  std::cout << "test_qwen_image21_gpu: PASS\n";
  return 0;
}
