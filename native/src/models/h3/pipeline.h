#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"

namespace tela::models::h3 {

const engine::Family& family();
engine::DecodeSummary decode_latents(const engine::DecodeBuild& req);

}
