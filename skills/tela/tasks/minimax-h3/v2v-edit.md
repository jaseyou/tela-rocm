# MiniMax-H3 Task: Video Editing, Inpainting, `--facefix` & Lossless `--dub` (`v2v-edit`)

> Prompt format, checkpoint catalog & official edit knots: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Edit objects or backgrounds across a clip using 1–2 edited keyframes (`Viggle Remake Edit`), repaint only a masked region of a video while locking untouched pixels (`--canvas` + `--mask`), repair/sharpen a face across frames via crop-and-paste (`--facefix`), or generate a new synchronized soundtrack on an existing video with lossless `-c:v copy` remux (`--dub`).

## Pick your mode

| Goal | Mechanism | Key Flags |
|---|---|---|
| **Object removal / replacement via 1–2 edited keyframes** | `Viggle Remake Edit` | `--preset viggle-remake --checkpoint viggle-remake-edit-int4.safetensors` + edit `--knots` + `--pins` |
| **Localized video inpainting (locked outside mask)** | Latent canvas + mask | `--canvas scene.mp4 --mask mask.mp4:grow=8:feather=12 --denoise 0.85 --audio scene.mp4` |
| **High-detail face/hand repair across a video** | Video `--facefix` crop-and-paste | `--canvas clip.mp4 --mask face_mask.mp4:feather=12 --facefix --denoise 0.65 --audio clip.mp4` |
| **Lossless video-to-audio dubbing (new soundtrack, untouched video)** | Locked video + `-c:v copy` remux | `--dub clip.mp4` (skips Video VAE decode; defaults to `--audio generate`) |

## Exact `--mask` contract

- **Supported files & resizing:** Image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) or video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`). `tela` bilinearly resizes `--mask` to match `--canvas`. A static image mask applies identically to every frame (use a video `.mp4` mask whenever the subject moves).
- **Channel semantics:** `tela` reads **RGB luminance** (`0.299R + 0.587G + 0.114B`, scaled `0..1`) — **NOT PNG alpha**:
  - **White (`255`)** = edit / regenerate.
  - **Black (`0`)** = keep original canvas untouched (`> 41–43 dB` PSNR on H.264 video).
  - **Gray (`1..254`)** = soft feathered blend; auto-enables Differential Diffusion (`--diff-diffusion auto`; override with `on` or `off`).
- **Inline modifiers (colon-separated after the path; FIXED execution order regardless of CLI order):**
  1. `:invert` (or `:inv`) — **runs first**: flips black and white.
  2. `:grow=<px>` — **runs second**: dilates the white edit region by `<px>` pixels (so `:invert:grow=4` flips first, then expands the edited background 4 px across the subject edge to eliminate halos).
  3. `:feather=<px>` — **runs third**: Gaussian-blurs mask edges by `<px>` pixels (omit if your mask is already pre-feathered).

## Exact CLI recipes

### 1. `Viggle Remake` Video Edit (official edit knots & `--pins`)

`--preset viggle-remake` ships swap knots; for `viggle-remake-edit-*`, override `--knots` with the official 6-step edit ladder below:

```bash
tela render --preset viggle-remake \
  --checkpoint viggle-remake-edit-int4.safetensors \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref /abs/edit_source.mp4 --ref /abs/edited_f12.png --ref /abs/edited_f190.png \
  --pins 12,190 --frames 226 --seed 42 \
  --prompt @/abs/edit_prompt.txt -o /abs/remake_edit.mp4
```

### 2. Localized video inpainting (preserving original audio)

Pass `--audio /abs/scene.mp4` (pointing to your canvas video) to preserve the original soundtrack cleanly.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --canvas /abs/scene.mp4 --mask /abs/jacket_mask.mp4:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --audio /abs/scene.mp4 --seed 42 \
  --prompt "Tailored dark crimson velvet coat matching the scene lighting and motion." \
  -o /abs/inpaint_jacket.mp4
```

### 3. Video `--facefix` crop-and-paste

`--facefix` computes the union bounding box of active mask pixels across all frames (after `:invert` → `:grow` → `:feather`, so `:grow` expands both the blend mask and crop box), pads by `+50%` on each side, renders **only that crop** at its own aspect ratio floored to `0.26 MP` (or `--size <X>mp` if passed; 3–7× faster DiT when the face stays localized), and feathers it seamlessly back onto `--canvas`'s full dimensions. `--diff-diffusion` defaults to `auto` here too.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --canvas /abs/base_swap.mp4 --mask /abs/face_mask_bw.mp4:feather=12 --facefix \
  --denoise 0.65 --refmod hero_1mp --audio /abs/base_swap.mp4 --seed 42 \
  --prompt "Sharp natural eyes, lips, and skin texture matching her exact likeness." \
  -o /abs/base_swap_facefix.mp4
```

### 4. Lossless video-to-audio dubbing (`--dub`)

`--dub <video>` locks 100% of the source video latents (`mask_video = 0`), defaults to `--audio generate`, skips both the DiT video final head and Video VAE decode, decodes only BigVGAN audio, and remuxes `-c:v copy` so the source video bitstream stays untouched. Pass an audio-only extension (`-o /abs/dubbed.wav`) to write generated audio directly, or `--dub off` / `--dub none` to clear it when remixing with `--from`.

```bash
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --dub /abs/silent_clip.mp4 --seed 42 \
  --prompt "Steady rain on cobblestones, distant traffic hum, soft leather footsteps." \
  -o /abs/dubbed.mp4
```

## Concrete examples

- **Inpaint background while protecting the foreground person (`:invert:grow=4:feather=10`):**
  When your mask marks the person in white (`255`), flip it with `:invert` so the background regenerates while the person stays locked:
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --canvas /abs/clip.mp4 --mask /abs/person_white_mask.mp4:invert:grow=4:feather=10 \
    --denoise 0.90 --audio /abs/clip.mp4 --seed 12 \
    --prompt "Quiet overcast stone alley in Paris with wet cobblestones and soft diffuse daylight." \
    -o /abs/bg_swap.mp4
  ```
- **Video `--facefix` using a raw `--ref` face sheet instead of `--refmod`:**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --canvas /abs/clip.mp4 --mask /abs/face_mask.mp4:grow=8:feather=12 --facefix \
    --denoise 0.65 --ref /abs/face_sheet.png:0.92mp --audio /abs/clip.mp4 --seed 42 \
    --prompt "Sharp natural eyes, lips, and unretouched skin texture matching <Picture 1>." \
    -o /abs/clip_facefix.mp4
  ```

## Gotchas & hard limits

- **Alpha channel is ignored on `--mask`.** Always use black-and-white / grayscale RGB masks; transparent PNGs with black RGB read as all-black (nothing edited).
- **`--mask` and `--denoise < 1.0` both require `--canvas`.** `--facefix` requires **both** `--canvas` and `--mask`, and rejects `--first-frame`, `--last-frame`, and `--pins`.
- **Audio preservation & two-pass quality:** When `--canvas <video.mp4>` has an audio track and `--audio` is omitted, `tela` **automatically preserves `canvas.audio`** (`AudioMode::forced`, encoded to `aac 192k` on write; falls back to `generate` only on silent canvases; passing explicit `--audio <file>` on a silent video fails fast). On **two-pass** workflows (inpaint → `--facefix`):
  1. Pass 1 (`-o /abs/step1.mp4`): pass `--crf 0 --pix-fmt yuv444p` (lossless full-chroma intermediate) and `--audio none` (skips unneeded audio work on the discarded intermediate; use a fresh filename or `TELA_OVERWRITE=1` so `-o` doesn't auto-bump).
  2. Pass 2 (`-o /abs/final.mp4`): pass `--canvas /abs/step1.mp4 --audio /abs/original_clip.mp4` so the original clip's audio is read and encoded once (`aac 192k`).
- **Canvas FPS, geometry, mask length & `--denoise` schedule:** Input canvas/mask videos resample to 24 fps; if a video `--mask` has fewer frames than `--canvas`, `tela` clamps/repeats the last mask frame. Omitting `--size` inherits `--canvas` dimensions rounded to the nearest multiple of 32 (`fit_cover` center-crop); omitting `--frames` clips `--canvas` **down** to `17k + 5` (requesting `--frames` longer than `--canvas` fails fast). `--denoise` (range `(0, 1]`, default `1.0`) rescales a shifted schedule across `[denoise, 0.0]` using `max(min(base_steps, 4), ceil(base_steps * denoise))` steps (e.g., 4 shifted steps at `--denoise 0.65` on a 6-step ladder). Use `0.55–0.75` for `--facefix` or structure-preserving tweaks, and `0.85–1.0` for garment/object/background swaps.
- **Mask `:grow`/`:feather` & `--facefix` tips:** Use `:grow=0` on loose pre-padded masks, `:grow=8` for tight hard-edged masks on 720p/1080p video, or `:grow=12..16` on high-res stills; use `:feather=8..12` (omit if pre-feathered). Large subject travel widens the `--facefix` union bbox — pass `--size 0.50mp` if a wide crop needs extra detail. Passing `--ref face_sheet.png:0.92mp` keeps full sheet detail instead of downscaling to the `0.26 MP` crop area.
- **`--dub` hard guards:** Requires a video file (`>= 5` frames) and an audio-capable checkpoint. Rejects `--canvas`, `--mask`, `--facefix`, `--denoise < 1.0`, `--extend`, `--controlnet`, `--dwd-adapter`, `--upscaler`, `--latent-upscaler`, `--shots`, `--frames 1`, `--audio none`, and full `--audio forced` (partial `--audio <path>:START-END` is allowed).
- **Model, VRAM & flag compatibility:** `minimax-h3-ref2va-int4.safetensors` + Pika `:branch` is the fastest 50/50 resident choice on 24 GB GPUs (switch to INT8 + `:fold` + `--quant dit=int8 --quant text=int8` only when exact INT8 parity is needed). `--canvas`/`--mask`/`--facefix` also work on `FL2VA` and `AnyFlow 2.0`, run single-pass (respecting `--vram-budget` block streaming), support `--ref-cache auto` with `--ref`, and let `--spark on` fall back harmlessly to dense below `12,288` rows on small crops. `Viggle Remake Edit` MUST override `--knots` (`1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0`) rather than keeping `--preset viggle-remake`'s swap knots.
