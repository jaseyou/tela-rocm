#include "cli.h"
#include "core/fetch.h"
#include "tela/engine.h"
#include "preview.h"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::cli {
namespace {

struct QuantizeCli {
  std::filesystem::path input, output;
  std::vector<std::string> options;
};

QuantizeCli parse_args(const std::vector<std::string>& args) {
  QuantizeCli q;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "in" || key == "checkpoint") {
      q.input = cur.need(key, eq);
      q.options.push_back("checkpoint=" + q.input.string());
    } else if (key == "output") q.output = cur.need(key, eq);
    else if (key == "format") q.options.push_back("format=" + cur.need(key, eq));
    else if (key == "offline") fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    else push_engine_opt(q.options, key, cur.opt(eq));
  }
  if (q.input.empty()) usage("quantize: --in <checkpoint> is missing");
  if (q.output.empty()) usage("quantize: -o <out.safetensors> is missing");
  return q;
}

}

namespace quantize {

int run(const std::vector<std::string>& args) {
  const QuantizeCli q = parse_args(args);
  std::vector<const char*> ptrs;
  ptrs.reserve(q.options.size());
  for (const std::string& o : q.options) ptrs.push_back(o.c_str());
  std::unique_ptr<PreviewHud> hud;
  if (is_preview_enabled(requested_preview_mode(q.options), 2))
    hud = std::make_unique<PreviewHud>(q.output.filename().string());
  const std::string out_str = q.output.string();
  const int rc = tela_quantize_checkpoint(ptrs.data(), int(ptrs.size()), out_str.c_str(),
                                        hud ? PreviewHud::callback : nullptr, hud.get());
  if (hud) hud->finish();
  if (rc != 0) throw std::runtime_error(tela_error(nullptr));
  return 0;
}

}

}
