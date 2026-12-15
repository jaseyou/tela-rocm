# Model Guide: Ideogram 4.6 dev

Weight setup, defaults, prompting craft, multi-reference editing, `--snapback` background locking, low-VRAM streaming, LoRA loading, and measured benchmarks for **Ideogram 4.6 dev** (`models/ideogram4/`).

> **Task playbook:** For step-by-step image-editing recipes (when to pick Ideogram 4.6 vs MiniMax-H3 `i2i`, `--snapback on`/`off`, 2-ref outfit & character-sheet transfers, chained turns, and `--from` remixes), see [`../tasks/image-edit.md`](../tasks/image-edit.md).

**Architecture:** 9.3B 34-layer single-stream flow-matching DiT (`head_dim = 256`, `patch_size = 2`, `ref_patch_size = 4`, 12 steps, CFG-free Euler), **Qwen3-VL-8B** text encoder (13-layer taps `{0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35}`, text-only), **Flux.2 32-ch VAE**, and native C++20 `--snapback`.

---

## 1. Required weights & Hugging Face download

All Ideogram 4.6 dev weights live in the official gated repository [`ideogram-ai/Ideogram-4.6-dev-Comfy`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) using the exact folder layout `$TELA_MODELS` expects (`diffusion_models/`, `text_encoders/`, `vae/`). Accept the model license on Hugging Face and authenticate (`huggingface-cli login`) before downloading.

| Role | Filename | Size | Subfolder | Notes |
|---|---|---:|---|---|
| **DiT (INT8, default)** | `ideogram_4.6_int8_convrot.safetensors` | `9.0 GB` | `diffusion_models/` | Recommended; pre-quantized INT8-ConvRot (`cos = 0.99923` vs BF16) |
| **DiT (BF16, optional)** | `ideogram_4.6_bf16.safetensors` | `18.0 GB` | `diffusion_models/` | Native BF16 (`--quant dit=bf16`) or on-the-fly ConvRot-256 INT8 (`--quant dit=int8`) |
| **Text Encoder (INT8)** | `qwen3vl_8b_int8_convrot.safetensors` | `8.8 GB` | `text_encoders/` | Auto-discovered by default; text-only 13-layer tap extraction |
| **Text Encoder (BF16, opt)** | `qwen3vl_8b_bf16.safetensors` | `16.4 GB` | `text_encoders/` | Auto-preferred when passing `--quant text=bf16` |
| **VAE (Flux.2 32-ch)** | `flux2-vae.safetensors` | `321 MB` | `vae/` | Auto-discovered in `vae/` (or pass `--vae <path>`) |
| **Tokenizer** | `qwen2-tokenizer` | bundled | built-in | Ships with `tela` (`assets/qwen2-tokenizer`); override with `--tokenizer <dir>` if needed |

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras}

# Authenticate once (ideogram-ai/Ideogram-4.6-dev-Comfy is license-gated)
huggingface-cli login

# 1. Recommended INT8-ConvRot stack (DiT + Qwen3-VL-8B + Flux.2 VAE)
huggingface-cli download ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Optional: BF16 DiT (for --quant dit=bf16 reference quality)
huggingface-cli download ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 3. Verify GPU, model roots, and residency
tela doctor
```

---

## 2. Defaults, geometry, `--snapback`, and engine rules

Passing `--checkpoint ideogram_4.6_int8_convrot.safetensors` (or `ideogram_4.6_bf16.safetensors`) auto-detects the `ideogram4` family, skips `presets/default.txt`, and auto-discovers `qwen3vl_8b_int8_convrot.safetensors`, `flux2-vae.safetensors`, and the bundled `qwen2-tokenizer`.

| Parameter | Default | Behavior & Bounds |
|---|---|---|
| `--steps` | `12` | Flow-matching Euler steps (`>= 1`). |
| `--sampler` | `euler` | Only `euler` is supported (other samplers fail fast). |
| `--cfg` / `--prompt-neg` | `1.0` / empty | **CFG-free model** — `--cfg > 1.0` and `--prompt-neg` fail fast upfront. |
| **Timestep schedule** | LogitNormal shift | Automatic per-resolution LogitNormal schedule (`mu=1.25`, `std=2.25`, `alpha=0.25`, `known_pixels=512×512`). |
| `--size` / `--width` `--height` | `1024×1024` (T2I) or `ref[0]` size (edit) | Output sides must be multiples of `16` (multiples of `32` recommended), `256..8192` px per side, max `4096×4096` (`16.7 MP`), max `6:1` aspect. |
| **Auto-sizing from `--ref`** | active when `--size` is omitted | Internally snaps `ref[0]` to multiples of `32`, generates at that grid, then bicubic-resizes output back to `ref[0]`'s exact `(W, H)` so `--snapback` is pixel-exact. |
| **Oversized `--ref` handling** | automatic | Any `--ref` above `4096×4096` (`>16.7 MP`) is automatically downscaled within the pixel cap and snapped to multiples of `32` before VAE encoding. |
| **Reference token budget** | `max_reference_tokens = 20480` | Each `--ref` is encoded at `32×32` px per token (`4×4` latent patches × `8×` VAE); sum across all `--ref` inputs must be `<= 20480`. |
| **Text token budget** | `max_text_tokens = 2048` | ChatML formatted automatically (T2I appends `<|im_start|>assistant\n`; `--ref` edits omit it). |
| `--snapback <on\|off>` | **`on`** | Pixel-exact background preservation on edits when output `(W, H) == ref[0]`'s `(W, H)`. Uses `change_thr=15`, `blur_sigma=8`, `feather=60`, and CIE Lab border-ring shade matching (`67.19 dB` / `98.76%` pixel-exact vs official `snapback.py`). Set `--snapback off` for global restyles, full lighting/background swaps, or multi-ref compositions where `ref[0]`'s background should not be locked. |
| `--quant dit=...` | checkpoint native | Supports `int8` or `bf16` only (`int4`/`w4a8`/`nvfp4` fail fast). Pre-quantized INT8 checkpoints reject `dit=bf16`; BF16 checkpoints support both `dit=bf16` and on-the-fly ConvRot-256 `dit=int8`. |
| `--quant text=...` | `auto` (`int8` preferred) | Supports `auto`, `int8`, `bf16`, `int4`, `w4a8`, `nvfp4`, `nvfp4a8`. |
| `--vae <path>` | auto `flux2-vae.safetensors` | Explicit Flux.2 VAE path or bare filename in `vae/`. |
| `--vram-budget <tier>` | `auto` | Streams cleanly down to **`3gb` VRAM + `8gb` RAM** (`2.03 GiB` 1K T2I, `2.64 GiB` `--ref` edit, `2.62 GiB` native 2K; `<1 GB` cgroup RAM), bit-exact (`0.0` MAE / `∞ dB` PSNR) with full 24 GB residency. |
| `--cuda-graph <auto\|on\|off>` | `auto` | Static-shape CUDA Graph capture enabled automatically when resident. |
| `--preset ideogram4.6` | optional | Sets `--steps 12 --sampler euler --width 1024 --height 1024 --quant dit=int8 --quant text=int8`. Omit `--preset ideogram4.6` on `--ref` edits if you want auto-sizing from `ref[0]` (because the preset pins `1024×1024`). |

---

## 3. Copy-paste CLI examples (every use case)

### 1. Text-to-Image (`1024×1024` & typography)

Omit `--size` for `1024×1024`, or pass any explicit `WxH` multiple of 16/32. Quote exact visible copy cleanly inside the prompt:

```bash
# Default 1024x1024 T2I with clean editorial typography (2.20 s DiT / 2.33 s warm serve on RTX 4090)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --steps 12 --seed 42 \
  --prompt 'Minimalist Swiss typographic exhibition poster on textured warm off-white cotton paper. Bold black grotesque headline reading "MILANO DESIGN WEEK" across the top, smaller clean subhead "14–20 APRIL · BRERA DISTRICT", a crisp crimson geometric arch in the center, flat studio lighting.' \
  -o poster_1k.png
```

### 2. Single-ref image edit (`--snapback on` vs `--snapback off`)

Omit `--size` so output dimensions match `--ref` automatically (required for pixel-exact `--snapback`).

- **`--snapback on` (default):** Locks untouched background pixels bit-exact to `--ref` with smooth 60 px feathered Lab shade-matched blending around edited regions — ideal for wardrobe swaps, object edits, storefront text rewrites, and retouching.
- **`--snapback off`:** Lets the model freely repaint lighting, atmosphere, and background across the entire canvas.

```bash
# Local edit with pixel-exact background lock (--snapback on is the default)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref photo.png --snapback on --steps 12 --seed 42 \
  --prompt "Change the woman's denim jacket to a tailored charcoal wool double-breasted blazer, keeping her face, hair, pose, lighting, and the entire street background unchanged." \
  -o edit_blazer.png

# Global relight / scene replacement (--snapback off so background is not pinned back)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref photo.png --snapback off --steps 12 --seed 42 \
  --prompt "Keep the exact woman, pose, and outfit from the reference image, but place her on a rain-slicked Tokyo crosswalk at night under cool neon storefront reflections." \
  -o edit_tokyo_night.png
```

### 3. Chained multi-turn edits (`e01 -> e02 -> e03`)

With `--snapback on`, untouched pixels survive repeated edit passes without cumulative VAE drift:

```bash
# Turn 1: change wardrobe
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref portrait.png --snapback on --steps 12 --seed 101 \
  --prompt "Replace her grey sweater with a structured ivory silk shirt with rolled cuffs, preserving her face, expression, hair, and background." \
  -o e01.png

# Turn 2: add accessory onto e01.png
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref e01.png --snapback on --steps 12 --seed 102 \
  --prompt "Add tortoiseshell acetate sunglasses resting naturally on her nose bridge, keeping her ivory silk shirt, hair, and background intact." \
  -o e02.png

# Turn 3: edit signage or prop onto e02.png
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref e02.png --snapback on --steps 12 --seed 103 \
  --prompt 'Place a ceramic espresso cup on the marble table in front of her and change the cafe window lettering in the background to read "BAR BRERA".' \
  -o e03.png
```

### 4. Multi-ref fusion (`2-ref` / `3-ref` identity + outfit + scene)

Pass multiple `--ref` flags in order and describe what to pull from each image (`first image`, `second image`, `third image`). Set `--size` explicitly and pass `--snapback off` so `ref[0]`'s background is not composited back onto the fused scene:

```bash
# 2-ref: identity (ref 1) + garment (ref 2)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref subject.png --ref jacket.png \
  --size 1024x1280 --snapback off --steps 12 --seed 42 \
  --prompt "Editorial street-style photograph of the woman from the first image wearing the leather trench coat from the second image, walking across a quiet cobblestone courtyard in overcast morning light, 35mm documentary lens." \
  -o fusion_2ref.png

# 3-ref: identity (ref 1) + outfit (ref 2) + location/scene (ref 3)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref subject.png --ref outfit.png --ref courtyard.png \
  --size 1024x1280 --snapback off --steps 12 --seed 42 \
  --prompt "Natural daylight photograph of the woman from the first image wearing the exact tailored outfit from the second image, standing naturally inside the stone courtyard from the third image with matching overcast shadows and perspective." \
  -o fusion_3ref.png
```

### 5. Native `2048×2048` 2K campaign poster

Ideogram 4.6 dev generates crisp native 2K (`16,384` tokens, **`11.98 s`** DiT / **`13.90 s`** CLI wall on RTX 4090 via `SM89+` `attn_d256_fp8`, **`−25.5%`** vs FP16) with automatic LogitNormal resolution shifting and tiled Flux.2 VAE decode (`337 ms`):

```bash
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --size 2048x2048 --steps 12 --seed 77 \
  --prompt 'High-fashion 2K campaign poster photograph of an architectural travertine pavilion at dusk with crisp matte studio lighting. Clean editorial serif masthead reading "ATELIER MILANO" centered at the top, subtle issue caption "AUTUMN / WINTER 2026" at the bottom edge, sharp woven linen textures, natural film grain.' \
  -o campaign_2k.png
```

### 6. Low-VRAM streaming (`--vram-budget 12gb` / `8gb` / `3gb`) & BF16 mode (`--quant dit=bf16`)

`Ideogram4Dit` streams transformer blocks over pinned host memory / NVMe spillover down to **`3 GB` VRAM + `8 GB` RAM** (`2.03 GiB` 1K T2I, `2.64 GiB` `--ref` edit, `2.62 GiB` native 2K) with bit-exact parity (`0.0` MAE / `∞ dB` PSNR vs 24 GB resident):

```bash
# 12 GB VRAM budget (streams smoothly on RTX 3060 / 4070 / 4070 Ti)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --vram-budget 12gb --size 1024x1024 --steps 12 --seed 42 \
  --prompt "Candid 35mm portrait in a Milanese bookshop, flat window daylight, natural skin texture." \
  -o out_12gb.png

# 8 GB VRAM budget (streams smoothly down to --vram-budget 3gb --ram-budget 8gb)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --vram-budget 8gb --ref photo.png --snapback on --steps 12 --seed 42 \
  --prompt "Change the coffee mug on the table to a matte black stoneware cup." \
  -o out_8gb.png

# Full BF16 reference precision (requires ideogram_4.6_bf16.safetensors)
tela render \
  --checkpoint ideogram_4.6_bf16.safetensors \
  --quant dit=bf16 --quant text=int8 \
  --size 1024x1024 --steps 12 --seed 42 \
  --prompt "Macro studio still life of brushed titanium watch gears on dark slate, crisp directional light." \
  -o out_bf16.png
```

*(Tip: Passing `--quant dit=int8` with `ideogram_4.6_bf16.safetensors` quantizes the BF16 weights to INT8-ConvRot on the fly if you only downloaded the BF16 file.)*

### 7. LoRA loading (`--lora adapter.safetensors:1.0:fold`)

Ideogram 4.6 supports repeatable `--lora <file[:strength[:fold|branch]]>` on both INT8 and BF16 checkpoints. `:fold` merges weights at load time (`0 ms` runtime overhead); `:branch` runs a runtime LoRA branch. Diffusers (`transformer.layers.*`, `to_q`/`to_k`/`to_v`, `to_out.0`, `w1`/`w3`), Kohya (`lora_unet_layers_*`), and LyCORIS (`lycoris_layers_*`) keys auto-map onto fused `attention.qkv`, `attention.o`, `feed_forward.w13`, `feed_forward.w2`, `adaln_modulation`, and top-level projections:

```bash
# Zero-overhead folded LoRA (bare filename resolves in $TELA_MODELS/loras/)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --lora adapter.safetensors:1.0:fold \
  --size 1024x1024 --steps 12 --seed 42 \
  --prompt "Editorial studio portrait on seamless warm grey backdrop, 85mm lens." \
  -o out_lora_fold.png

# Runtime branch LoRA (or stack multiple --lora flags)
tela render \
  --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --lora adapter.safetensors:0.8:branch \
  --size 1024x1024 --steps 12 --seed 42 \
  --prompt "Editorial studio portrait on seamless warm grey backdrop, 85mm lens." \
  -o out_lora_branch.png
```

---

## 4. Prompting tips for Ideogram 4.6 dev

- **Write clear natural English sentences** (no MiniMax-H3 6-section template and no `<Picture 1>` tags). Refer to inputs naturally by position: `"the woman from the first image"`, `"the jacket from the second image"`, `"the street cafe from the third image"`.
- **Wrap exact rendered text in quotes** (`reading "VOGUE ITALIA"`) and specify placement, typeface weight, and material (`embossed gold serif`, `weathered painted wood sign`, `clean black grotesque`).
- **Keep `--snapback on` prompts surgical:** Explicitly state what changes and note that face, lighting, and background remain unchanged so the edit diff stays tightly localized and `--snapback` preserves untouched pixels verbatim.
- **Avoid negative prompts:** Ideogram 4.6 dev is CFG-free (`--prompt-neg` is rejected); describe only what should appear in the final image.

---

## 5. Measured benchmarks & PyTorch parity

Measured with `TELA_PERF=1` on idle **RTX 4090 (`sm_89`)** and **RTX 3090 (`sm_86`)** at 12 steps (`ideogram_4.6_int8_convrot.safetensors` + `qwen3vl_8b_int8_convrot.safetensors` + `flux2-vae.safetensors`, `--quant dit=int8 --quant text=int8`), `0` hot register spills across `sm_86`/`sm_89`/`sm_120`, `0` `compute-sanitizer` racecheck/synccheck hazards, and `0.00 MiB` VRAM leak:

| Workload (12 Steps · `dit=int8 text=int8`) | GPU | DiT (`sample_ms`) | VAE (`decode_ms`) | CLI Render (`s=`) | True CLI Wall | Warm `tela serve` |
|---|---|---:|---:|---:|---:|---:|
| **`1024×1024` T2I** (`MILANO DESIGN WEEK`) | **RTX 4090 (`sm_89`)** | **`2.20 s`** | **`108 ms`** (`60 ms` warm) | **`3.52 s`** | **`3.84 s`** | **`2.33 s`** (`enc=0.03 s`) |
| **`1024×1408` 1-Ref Edit** (`--snapback on`) | **RTX 4090 (`sm_89`)** | **`4.05 s`** | **`314 ms`** *(incl. snapback)* | **`5.68 s`** | — | — |
| **`1024×1408` 1-Ref Relight** (`--snapback off`) | **RTX 4090 (`sm_89`)** | **`4.06 s`** | **`117 ms`** | **`5.47 s`** | — | — |
| **`1024×1408` 2-Ref Outfit Swap** (`--snapback on`) | **RTX 4090 (`sm_89`)** | **`4.44 s`** | — | — | — | — |
| **`1122×1402` 1-Ref Edit** (`--snapback on`) | **RTX 4090 (`sm_89`)** | **`4.45 s`** | **`367 ms`** *(incl. snapback)* | **`6.17 s`** | **`6.50 s`** | — |
| **`1920×960` 2-Ref Sheet Swap** (`Pick B`) | **RTX 4090 (`sm_89`)** | **`5.98 s`** | — | — | — | — |
| **`2048×2048` Native 2K T2I** (`16,384` tok) | **RTX 4090 (`sm_89`)** | **`11.98 s`** (`−25.5%`) | **`337 ms`** | **`13.55 s`** | **`13.90 s`** | — |
| **`1024×1024` T2I** (`attn_d256_f16` bit-exact) | **RTX 3090 (`sm_86`)** | **`6.19 s`** | — | — | **`8.93 s`** | **`6.55 s`** (`enc=0.03 s`) |
| **`2048×2048` Native 2K T2I** (`attn_d256_f16`) | **RTX 3090 (`sm_86`)** | **`40.18 s`** | — | — | — | — |

- **Attention kernels (`0` hot spills across `sm_86`/`sm_89`/`sm_120`):** On `sm_89+` (RTX 4090 / Blackwell), WHT256 `INT8-QK + FP8-PV` `attn_d256_fp8` runs **`1.95×`** faster than FP16 attention, cutting native 2K DiT by **`−25.5%`** (`16.06 s → 11.98 s`); RTX 3090 (`sm_86`) runs bit-exact `attn_d256_f16`. `fused_qkv_f16` hits **`615.1 TOPS`**; `fused_res_q` & `int8::quantize` hit **`935 GB/s` (`97.9%` HBM SOL)**.
- **PyTorch Oracle Parity:** Qwen3-VL 13-layer taps `cos = 0.999508`; Flux.2 VAE `53.03 dB` enc / `56.02 dB` dec; `snapback.cpp` vs `snapback.py` **`67.19 dB`** (`98.76%` pixel-exact); DiT BF16 `cos = 0.99985` (`47.17 dB`); DiT INT8-ConvRot `cos = 0.99923` (`0/2048` bit-exact resident vs streaming).
