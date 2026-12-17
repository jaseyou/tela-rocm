#include "check.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

namespace {

void write_tiny_st(const fs::path& p, const std::vector<std::string>& names) {
  std::vector<float> buf(4, 1.f);
  std::vector<std::pair<std::string, TensorView>> entries;
  for (const std::string& name : names) {
    entries.push_back({name, TensorView{.dtype = Dtype::f32, .shape = {4},
                                        .data = reinterpret_cast<const std::byte*>(buf.data()), .bytes = 16}});
  }
  write_safetensors(p, entries);
}

}  // namespace

int main() {
  return check::run("model_w4a4_checkpoint", [] {
    check::ScratchDir tmp("w4a4_ckpt");

    {
      const fs::path p = tmp.dir / "base.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight"});
      const Safetensors st(p);
      require(!model::has_w4a4_blocks(st), "base checkpoint must not report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "base checkpoint must not report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "sidecar.safetensors";
      write_tiny_st(p, {"blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.w_scale"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "sidecar must report has_w4a4_blocks");
      require(!model::is_self_contained_w4a4(st), "sidecar must NOT report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_unprefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained unprefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained unprefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "self_prefixed.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st), "self-contained prefixed must report has_w4a4_blocks");
      require(model::is_self_contained_w4a4(st), "self-contained prefixed must report is_self_contained_w4a4");
    }

    {
      const fs::path p = tmp.dir / "streamed_self.safetensors";
      const std::vector<float> adaln = {1.5f, -2.5f, 3.25f, 4.75f};
      const std::vector<std::uint16_t> norm_bf16 = {0x3f80u, 0x4000u};
      const std::vector<std::uint16_t> cond_bf16 = {0x3f80u, 0xbf80u, 0x4000u, 0xc000u};
      const int n = 8, k = 256, r = 32, g = 256;
      std::vector<std::uint8_t> qw(std::size_t(n) * (k / 2), 0x3Au);
      std::vector<std::uint16_t> ws(std::size_t(n) * (k / g), 0x3C00u);
      std::vector<std::uint16_t> lu(std::size_t(n) * r, 0x3F80u);
      std::vector<std::uint16_t> ld(std::size_t(r) * k, 0xBF80u);
      std::vector<std::uint16_t> sm(std::size_t(k), 0x3F80u);
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, adaln.size() * sizeof(float)},
          {"model.diffusion_model.token_refiner.final_norm.weight", "BF16", {2}, norm_bf16.size() * 2},
          {"model.diffusion_model.condition_proj.weight", "BF16", {2, 2}, cond_bf16.size() * 2},
          {"blocks.0.attn.qkv_proj.q_weight", "U8", {n, k / 2}, qw.size()},
          {"blocks.0.attn.qkv_proj.w_scale", "F16", {n, k / g}, ws.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_up", "BF16", {n, r}, lu.size() * 2},
          {"blocks.0.attn.qkv_proj.lora_down", "BF16", {r, k}, ld.size() * 2},
          {"blocks.0.attn.qkv_proj.smooth", "BF16", {k}, sm.size() * 2},
      };
      const std::vector<std::pair<std::string, std::string>> meta_in = {
          {"format", "tela_w4a4_v1"}, {"self_contained", "true"}, {"group_size", "256"}, {"rank", "32"},
      };
      SafetensorsStreamWriter writer(p, specs, meta_in);
      writer.write_host(adaln.data(), adaln.size() * sizeof(float));
      writer.write_host(norm_bf16.data(), norm_bf16.size() * 2);
      writer.write_host(cond_bf16.data(), cond_bf16.size() * 2);
      writer.write_host(qw.data(), qw.size());
      writer.write_host(ws.data(), ws.size() * 2);
      writer.write_host(lu.data(), lu.size() * 2);
      writer.write_host(ld.data(), ld.size() * 2);
      writer.write_host(sm.data(), sm.size() * 2);
      writer.finish();

      const Safetensors st(p);
      require(model::is_self_contained_w4a4(st), "SafetensorsStreamWriter output must be detected as self-contained W4A4");
      const auto& meta = st.metadata();
      require(meta.at("format") == "tela_w4a4_v1", "metadata format mismatch");
      require(meta.at("self_contained") == "true", "metadata self_contained mismatch");
      require(meta.at("group_size") == "256", "metadata group_size mismatch");
      require(meta.at("rank") == "32", "metadata rank mismatch");

      const TensorView& v_ad = st.at("model.diffusion_model.adaln_t_table");
      require(v_ad.bytes == adaln.size() * sizeof(float) && std::memcmp(v_ad.data, adaln.data(), v_ad.bytes) == 0,
              "adaln_t_table bytes mismatch");
      const TensorView& v_qw = st.at("blocks.0.attn.qkv_proj.q_weight");
      require(v_qw.bytes == qw.size() && std::memcmp(v_qw.data, qw.data(), v_qw.bytes) == 0,
              "q_weight bytes mismatch");
    }

    {
      const fs::path p = tmp.dir / "truncated.safetensors";
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, 16},
      };
      const std::string err = error_of([&] {
        SafetensorsStreamWriter writer(p, specs);
        writer.finish();
      });
      require(err.find("byte count mismatch") != std::string::npos, "expected byte count mismatch error, got: " + err);
      require(!fs::exists(p), "failed finish() must not publish truncated file");
    }

    {
      require(model::parse_keep_int8_blocks("") == 0, "empty keep_int8_blocks must return 0");
      require(model::parse_keep_int8_blocks("none") == 0, "none keep_int8_blocks must return 0");
      require(model::parse_keep_int8_blocks("off") == 0, "off keep_int8_blocks must return 0");

      const std::uint64_t mask = model::parse_keep_int8_blocks("1,31-37,49");
      const std::uint64_t expected = (std::uint64_t(1) << 1) | (std::uint64_t(0x7Fu) << 31) | (std::uint64_t(1) << 49);
      require(mask == expected, "keep_int8_blocks bitmask mismatch");
      require(model::format_keep_int8_blocks(mask) == "1,31-37,49", "keep_int8_blocks round-trip format mismatch");
      require(model::parse_keep_int8_blocks("0,2..4") ==
                  ((std::uint64_t(1) << 0) | (std::uint64_t(1) << 2) | (std::uint64_t(1) << 3) | (std::uint64_t(1) << 4)),
              "keep_int8_blocks dot-range mismatch");

      for (const char* bad : {"-1", "50", "37-31", "1,,2", ",1", "1,", "abc", "1-2-3"}) {
        require(!error_of([&] { (void)model::parse_keep_int8_blocks(bad); }).empty(),
                std::string("invalid keep_int8_blocks '") + bad + "' must throw");
      }
    }

    {
      const fs::path p = tmp.dir / "mixed_block0_int8_w4a4.safetensors";
      write_tiny_st(p, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                        "model.diffusion_model.condition_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
                        "model.diffusion_model.blocks.0.attn.qkv_proj.comfy_quant",
                        "blocks.1.attn.qkv_proj.q_weight"});
      const Safetensors st(p);
      require(model::has_w4a4_blocks(st) && model::is_self_contained_w4a4(st),
              "mixed W4A4 checkpoint with block 0 in INT8 must still detect W4A4");
      require(!model::has_nvfp4_blocks(st), "mixed W4A4 must not report NVFP4");
    }

    {
      const fs::path p = tmp.dir / "mixed_block0_int8_nvfp4.safetensors";
      std::vector<float> dummy(4, 1.f);
      std::vector<std::uint8_t> u8w(16, 0x21u);
      std::vector<std::uint8_t> sf(2, 0x38u);
      float s2 = 1.0f;
      std::vector<std::pair<std::string, TensorView>> entries = {
          {"model.diffusion_model.adaln_t_table",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.token_refiner.final_norm.weight",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.condition_proj.weight",
           {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::i8, {1, 16}, reinterpret_cast<const std::byte*>(u8w.data()), u8w.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight",
           {Dtype::u8, {1, 16}, reinterpret_cast<const std::byte*>(u8w.data()), u8w.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight_scale",
           {Dtype::f8_e4m3, {1, 2}, reinterpret_cast<const std::byte*>(sf.data()), sf.size()}},
          {"model.diffusion_model.blocks.1.attn.qkv_proj.weight_scale_2",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&s2), sizeof(s2)}},
      };
      write_safetensors(p, entries);
      const Safetensors st(p);
      require(model::has_nvfp4_blocks(st) && model::is_self_contained_nvfp4(st),
              "mixed NVFP4 checkpoint with block 0 in INT8 must still detect NVFP4");
      require(!model::has_w4a4_blocks(st), "mixed NVFP4 must not report W4A4");
    }
  });
}
