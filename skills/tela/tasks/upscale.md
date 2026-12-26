# Upscaling Images & Videos (`--upscaler`)

`tela` runs native bare-metal C++20/CUDA 2D and 3D upscaling behind **one unified `--upscaler` flag** — either **standalone** on any existing `.mp4` or `.png` with `-i` (`--input` / `--ref`, no `--checkpoint`, no `--prompt`, original FPS and AAC audio preserved), or **chained** directly after any generator (`MiniMax-H3`, etc.) with automatic hard VRAM deload down to `--vram-budget 3gb`.

## Choosing an upscaler

| Alias | Checkpoint & VAE (auto-discovered in `$TELA_MODELS` / `$COMFYUI_MODELS`) | Best for | RTX 4090 `73f 1472×2624` | RTX 4090 `2D 2244×2804` |
|---|---|---|---|---|
| `relayvsr:x2` *(default fast pick)* | `relayvsr_x2_lightx2v_int8_convrot.safetensors` + `relayvsr_flash_vae_x2_fp32.safetensors` | Speed, low VRAM, batch video/image upscaling (`2.61 GiB` @ `3gb`, bit-exact) | **`3.07 s`** (`auto`) / **`2.81 s`** (`3gb`) | **`1.03 s`** (`auto`) / **`0.88 s`** (`3gb`) |
| `seedvr2:x2` (`seedvr2-3b:x2`) | `seedvr2_3b_int8_convrot.safetensors` + `seedvr2_ema_vae_fp16.safetensors` | Strong natural skin pores/texture, 3D temporal consistency | **`62.7 s`** (`18.4 GiB`) | **`2.79 s`** (`7.3 GiB`) / **`2.60 s`** (`3gb`) |
| `seedvr2-7b` *(default: `×2` + `INT8`)* | `seedvr2_7b_sharp_fp16.safetensors` (automatic on-the-fly ConvRot-256 INT8) + `seedvr2_ema_vae_fp16.safetensors` | Highest-fidelity hero shots & cleanest pores at 2× faster DiT than BF16 | **`66.5 s`** (`18.4 GiB`) | **`3.92 s`** warm (`9.9 GiB`) |
| `seedvr2-7b:quant=bf16` | `seedvr2_7b_sharp_fp16.safetensors` (BF16 opt-out) + `seedvr2_ema_vae_fp16.safetensors` | Maximum reference parity (`39.1 dB` vs ComfyUI) | **`76.8 s`** (`21.1 GiB`) | **`4.61 s`** (`17.4 GiB`) |

## 1. Standalone upscaling (existing video or image)

Omit `--checkpoint` and `--prompt`. Pass `-i <path>` (`--input` or `--ref`):

```bash
# Fast 2x video upscale (RelayVSR, defaults to x2 + INT8, keeps native FPS & AAC audio)
tela render -i clip.mp4 --upscaler relayvsr -o clip_2x.mp4

# Tune RelayVSR residual sharpness (detail in [0, 1], default 1.0)
tela render -i clip.mp4 --upscaler relayvsr:detail=0.85 -o clip_soft_2x.mp4

# Ultra-low-VRAM 2x video upscale (fits in < 2.7 GiB VRAM, bit-exact)
tela render -i clip.mp4 --upscaler relayvsr --vram-budget 3gb -o clip_2x.mp4

# High-texture 2x video upscale with SeedVR2 3B INT8 or 7B Sharp INT8 (both default to x2 + INT8)
tela render -i clip.mp4 --upscaler seedvr2 -o clip_seedvr2_3b.mp4
tela render -i clip.mp4 --upscaler seedvr2-7b -o clip_seedvr2_7b.mp4

# Explicit filepath (Linux or Windows drive-letter paths supported, plus optional :vae=<path> and :quant=bf16)
tela render -i clip.mp4 --upscaler /path/to/seedvr2_7b_sharp_fp16.safetensors:x2:quant=bf16 -o clip_bf16.mp4

# 2D still upscale (T=1, works identically for RelayVSR and SeedVR2)
tela render -i portrait.png --upscaler relayvsr -o portrait_2x.png
tela render -i portrait.png --upscaler seedvr2-7b -o portrait_7b_2x.png
```

## 2. Chained generate → hard-deload → upscale

Add `--upscaler <spec>` to any standard `tela render` command. `tela` finishes Stage A, transfers frames/audio into `StageTransfer`, hard-deloads Stage A VRAM, and runs the upscaler cleanly even on 3–8 GB GPUs:

```bash
# MiniMax-H3 still -> 2x RelayVSR inside 3 GB VRAM (2.47 GiB peak)
tela render \
  --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --vram-budget 3gb \
  --frames 1 --size 1024x1376 --seed 202 --prompt @prompt.txt \
  --upscaler relayvsr:x2 -o out_2x.png

# MiniMax-H3 video -> 2x RelayVSR or SeedVR2 (preserves generated audio & FPS)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced \
  --prompt @prompt.txt --upscaler relayvsr:x2 -o out_2x.mp4
```

## 3. Latent upscaler (`--latent-upscaler`): lifting latents instead of pixels

`--upscaler` above resamples decoded pixels at the end of the run. `--latent-upscaler` instead lifts
the **video latents** between two sampling stages, so stage 2 keeps generating at the larger size.
Bare filenames resolve inside `latent_upscale_models/` under the model roots.

Use it when you need new detail at the target resolution, not just a resampled frame. Cost is
2-4x a plain run, so cheap stills and thumbnail passes belong on `--upscaler`.

```bash
# Split mode: 6 steps at --size, latent lift, 2 steps at the lifted size
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --spark-warmup 0 \
  --size 960x544 --frames 362 --steps 8 --audio generate --seed 777 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:6+2:size=1920x1088 \
  --prompt @prompt.txt -o out_1920x1088.mp4

# Refine mode with explicit step count & stage-2 sampler override (works with windowing)
tela render ... --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:denoise=0.5:steps=4:sampler=euler:size=1920x1088

# Same-size in-place refine (no upscaler checkpoint loaded)
tela render ... --latent-upscaler none:denoise=0.3:steps=4:sampler=euler

# Upscale-only: lift the latents, no second denoise pass
tela render ... --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:size=1920x1088
```

Modifiers are shared with `docs/cli.md` (`--latent-upscaler`): `:<S1>+<S2>`, `:split=<sigma>`,
`:denoise=<d>`, `:steps=<n>` (`1|2` for TaoMate-RefVSR, or resampled refine steps with `:denoise=<d>`),
`:sampler=<name>` (stage-2 solver override), `:size=<WxH>`, `:x<scale>`, `none:denoise=<d>` (same-size in-place refine),
`off|none`. `--steps` must equal `S1+S2` (or match the `--knots` count), and `:size` needs both edges on multiples of 32.

### TaoMate-RefVSR 2K upscaling

Pass the TaoMate-RefVSR LoRA and spatial-residual latent upsampler via `--latent-upscaler upsampler.safetensors:x2`.
`tela` auto-detects the spatial-residual checkpoint and activates RefVSR refinement with default
`:denoise=0.5`, `2` Euler steps (`:steps=1|2`), locked audio, and automatic `--spark-warmup 0`
whenever `--spark on` is passed without an explicit warmup. Pass `--canvas` to upscale an existing
clip directly, or omit `--canvas` to generate stage 1 first.

```bash
# Standalone 2x RefVSR 2K video upscale with Spark
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --lora adapter.safetensors:1.0 \
  --latent-upscaler upsampler.safetensors:x2 --spark on \
  --canvas clip.mp4 --ref face.png \
  --prompt @prompt.txt -o clip_refvsr_2k.mp4
```

Measured on RTX 3090: `1.83×` faster than SeedVR2 7B at `46.11 dB` parity, and fits cleanly in
`--vram-budget 12gb` at `11.13 GiB` peak VRAM with zero DiT slowdown.

**Choosing a path for long clips.** Split mode holds stage 1 at step `S1` through an internal
`--stop-after-step`, and the windowed sampler rejects that, so **split cannot run with
`--window-frames > 0`**. Refine and upscale-only do window (stage 2 windows like stage 1); windowed
clips also need `--cfg 1.0`.

Measured on RTX 4080 SUPER 32 GB, INT8 base, `--steps 8`, 362 f @ 960x544, `--audio generate`, seed 777:

| path | extra work | total | notes |
|---|---|---|---|
| plain 960x544 | - | 111.5 s | windowed (`--window-frames 209 --window-overlap 39`); 114.9 s unwindowed |
| split `:6+2` to 1920x1088 | 4.8 s lift + 2 high-res steps | 310.9 s | peak 31278 MiB, needs unwindowed |
| split `:7+1` to 1920x1088 | 4.8 s lift + 1 high-res step | 229.5 s | peak 31198 MiB |
| refine `:denoise=0.5` to 1920x1088 | 4 high-res steps | 455.0 s | windows fine, peak 27619 MiB |
| pixel `--upscaler ...:x2` after 960x544 | 15.9 s upscale stage | 134.3 s | windows fine, no new sampling detail |

## Modifiers (`--upscaler <name|path|off>[:<modifier>...]`)

- **Scale:** `:x2` (default `x2` if omitted; `:x1`, `:x2`, `:x4` supported per model).
- **Precision:** `:quant=auto|int8|bf16|fp16` — default `auto` selects `INT8-ConvRot` (pre-quantized or automatic on-the-fly ConvRot-256 on 256-aligned FP16/BF16 checkpoints); pass `:quant=bf16` or `:quant=fp16` to opt out.
- **VAE override:** `:vae=<filename|path>` (optional; matching VAE is auto-discovered from `vae/` roots).
- **RelayVSR knobs:** `:detail=<0..1>` (default `1.0`), `:interval=<int>` (keyframe stride, default `15`), `:seed=<n>`.
- **SeedVR2 knobs:** `:color-fix=lab|wavelet|adain|off` (default `lab`), `:batch=<4k+1>` (temporal chunk pixel frames, `0` = auto), `:overlap=<n>` (latent overlap frames), `:tile=<px>` / `:tile-overlap=<px>`, `:noise=<f>`, `:seed=<n>`.
- **HTTP (`tela serve`):** Pass `"upscaler": "relayvsr:x2"` (bare model name/alias only — path traversal rejected) on `/v1/images/generations`, `/v1/images/edits`, or `/v1/videos` (chained or standalone by omitting `model` and `prompt`).
