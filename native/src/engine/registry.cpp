#include "engine/engine_internal.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/h3/codecopsd.h"
#include "models/h3/pipeline.h"
#include "models/h3/refmod.h"
#include "models/ideogram4/pipeline.h"
#include "models/krea2/pipeline.h"
#include "models/qwen_image21/pipeline.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/relayvsr/pipeline.h"
#include "models/seedvr2/pipeline.h"

#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::engine {

bool codec_gazer_available() {
  return has_codec_gazer();
}

std::optional<float> parse_refmod_retention(std::string_view text) {
  return refmod::parse_retention_preset(text);
}

RefModSummary build_refmod(const RefModBuild& req) {
  return refmod::build_bundle(req);
}

DecodeSummary decode_latents(const DecodeBuild& req) {
  if (req.inputs.empty())
    throw ValidationError("decode: at least one latent .safetensors input is required", "inputs");
  if (req.output.empty())
    throw ValidationError("decode: -o <output> is required", "output");

  std::string family_name;
  for (std::size_t i = 0; i < req.inputs.size(); ++i) {
    check_file(req.inputs[i].path, "decode");
    const Safetensors st(req.inputs[i].path);
    std::string cur;
    if (const auto it = st.metadata().find("family"); it != st.metadata().end()) {
      cur = parse::ascii_lower(parse::trim(it->second));
    }
    if (cur.empty()) {
      const auto fmt_it = st.metadata().find("format");
      if (fmt_it != st.metadata().end() && parse::trim(fmt_it->second) == "tela_av_latent_v1") {
        cur = "h3";
      } else {
        throw ValidationError(
            std::format("decode: '{}' is missing 'family' metadata (expected a tela latent file)",
                        parse::utf8_from_path(req.inputs[i].path)),
            "inputs");
      }
    }
    if (i == 0) {
      family_name = std::move(cur);
    } else if (cur != family_name) {
      throw ValidationError(
          std::format("decode: cannot mix latent families '{}' and '{}' across inputs", family_name, cur), "inputs");
    }
  }

  for (const Family& f : detail::builtin_families()) {
    if (std::string_view(f.name) != family_name) continue;
    if (!f.decode_latents)
      throw ValidationError(std::format("decode: model family '{}' does not support `tela decode`", family_name),
                            "family");
    return f.decode_latents(req);
  }
  throw ValidationError(std::format("decode: unsupported latent family '{}'", family_name), "family");
}

namespace detail {

std::span<const Family> builtin_families() {
  static const Family k_families[] = {
      models::h3::family(),
      models::seedvr2::family(),
      models::relayvsr::family(),
      models::ideogram4::family(),
      models::qwen_image21::family(),
      models::krea2::family(),
  };
  return k_families;
}

bool try_quantize_encoder(const Options& opts, const std::filesystem::path& out_path,
                          cudaStream_t stream, tela_progress_fn, void*) {
  const Safetensors probe(opts.checkpoint);
  if (!text_encoder::is_qwen3vl_checkpoint(probe)) return false;
  if (opts.quantize_format != linear::Format::int4 && opts.quantize_format != linear::Format::nvfp4)
    throw std::runtime_error("tela quantize: Qwen-VL text encoder supports --format int4 or --format nvfp4");
  if (!opts.loras.empty())
    throw std::runtime_error("tela quantize: --lora is not supported for Qwen-VL text encoders");
  if (opts.quantize_format == linear::Format::nvfp4) {
    const int hadamard = opts.is_nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
    text_encoder::export_nvfp4(opts.checkpoint, out_path, stream, hadamard, true);
  } else {
    text_encoder::W4A8ExportOptions w4a8_opts;
    w4a8_opts.act_scales = opts.act_scales;
    w4a8_opts.hessians_dir = opts.hessians;
    text_encoder::export_w4a8(opts.checkpoint, out_path, stream, w4a8_opts);
  }
  return true;
}

}
}
