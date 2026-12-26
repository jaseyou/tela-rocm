# MiniMax-H3 Task: Reference-to-Video, Character Swap & Viggle Remake (`ref2v`)

> Prompt format, 6-section swap template, speech syntax, reference indexing & official knots: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Replace a performer in a video using a character sheet (`Ref2VA` or `Viggle Remake`), fuse multiple reference images/videos/voices (up to 16 videos or 16 discrete voice tracks), pin specific reference frames (`--pins`), or batch-render a list of guide clips (`--guides`).

## Pick your mode

| Mode | Checkpoint / Preset | Best For | Audio Default |
|---|---|---|---|
| **`Ref2VA` Character Swap** | `minimax-h3-ref2va-int4.safetensors` + Pika 6-step (or `--preset anyflow2-ref2va` 4-step) | Blurred/masked guides, high-res swaps up to 1+ MP with tight close-up lip-sync, multi-ref backgrounds/props, or new `--audio generate` speech | `forced` (copies guide audio verbatim) |
| **`Viggle Remake` Sheet Swap** | `--preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors` | Direct raw unblurred video swaps without hair/outfit bleed (`0.38–0.57 MP`, keeps guide audio) | `forced` |
| **`Viggle Remake` Pinned Keyframe Swap** | `--preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors` + `--pins` | Locking one or more raw reference images onto specific output frames (`--pins 0`, `--pins none,0`) | `forced` |
| **Multi-Video / Multi-Voice Fusion** | `minimax-h3-ref2va-int4.safetensors` + Pika LoRA | Combining motion from `<Video 1>` + scene from `<Video 2>`, or 2+ speaker voices `<Audio 1..N>` | `generate` (auto for `>= 2` videos or `>= 2` audio refs) |

## Exact CLI recipes

### 1. `Ref2VA` Character Swap (`--audio forced`, `--ref-cache auto`)

Add `--ref-cache auto` for free DnA KV caching whenever reference tokens are `>= 35%`. Write `@/abs/swap_prompt.txt` using Template 1 in [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on --ref-cache auto \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --size 0.92mp --seed 1489 \
  --prompt @/abs/swap_prompt.txt -o /abs/swap.mp4
```

- **Silent guide video?** Pass `--audio generate` (synthesize new audio) or `--audio none` (mute). `--audio forced` fails fast on silent guides outside `--remake`.
- **External audio track?** Pass `--audio /abs/voice.wav` (or `--ref /abs/voice.wav` for a single voice reference).
- **Prompt-only semantic ref (`:prompt`):** Append `:prompt` to any image or video `--ref` (e.g. `--ref mood.jpg:prompt` or `--ref clip.mp4:0.23mp:prompt`, order-independent with size/`:w<spec>`) to feed `<Picture K>`/`<Video K>` to Qwen3-VL while skipping its VAE encode and DiT reference rows (rejected on standalone audio, `tela refmod`, `--remake`, and pinned `--pins` slots).
- **Optional CodecOPSD token pruning (faster long guides):** Add `--ref-tokens codec --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref` (requires `codec_gazer=on` in `tela doctor`; stops upfront without its `:ref` LoRA, which runs as a runtime reference-row branch on INT8, INT4, and NVFP4 checkpoints). Default drops 70% of redundant video ref tokens (`codec:0.70`); disable VLM-side drop with `--ref-vlm-drop off`.

### 2. `Viggle Remake` Sheet Swap & Partial `--pins`

`--preset viggle-remake` sets `remake=on`, `lora=none`, `sampler=euler`, `cfg=1.0`, 6-step swap knots, `audio=forced`, `megapixels=0.38`, `keyframe-until=0.9`, and `spark=on`. You **must** pass `--checkpoint`.

```bash
# Unpinned sheet swap (:0.28mp on the guide cuts 0.57 MP wall time by ~27%)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors \
  --ref /abs/source.mp4:0.28mp --ref /abs/sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @/abs/remake_swap_prompt.txt -o /abs/remake_swap.mp4

# Partial pin: sheet.png stays unpinned, frame0.png pins to output frame 0
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors \
  --ref /abs/source.mp4 --ref /abs/sheet.png --ref /abs/frame0.png --pins none,0 \
  --frames 107 --seed 42 --prompt @/abs/remake_pin_prompt.txt -o /abs/remake_pin.mp4
```

- `--pins` takes one entry per **raw** `--ref` image in CLI order (does **not** count `--refmod` entries). Use `none`, `off`, `-`, or `x` to leave a raw image unpinned; omit `--pins` entirely rather than passing all `none`.
- `--keyframe-until <0..1>` sets the sigma threshold below which pinned keyframes release (`0.9` in `--preset viggle-remake` holds pins on coarse steps `0..3` and releases steps `4..5` for smooth motion; set `0.0` only for pixel-strict pinning across every step).
- You can replace `--ref /abs/sheet.png` with `--refmod <name>` for `0 ms` sheet encode (see [`refmod.md`](refmod.md)).

### 3. Multi-Video (`<Video 1..K>`) & Multi-Speaker Voice Refs (`<Audio 1..N>`)

Pass up to 16 `--ref <video>[:Xmp]` clips or up to 16 standalone audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`). For `>= 2` videos or `>= 2` standalone audio files, `tela` automatically switches to `--audio generate` (and rejects `--audio forced`).

```bash
# Multi-video fusion (character + motion clip + camera/scene clip)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/sheet.png:0.92mp --ref /abs/motion.mp4 --ref /abs/camera_scene.mp4:0.23mp \
  --frames 73 --seed 1489 --prompt @/abs/multi_video_prompt.txt -o /abs/multi_video.mp4

# Multi-speaker dialogue (2 faces + 2 discrete voice files)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/speaker1.png:0.92mp --ref /abs/speaker2.png:0.92mp \
  --ref /abs/voice1.wav --ref /abs/voice2.wav \
  --size 736x1024 --frames 107 --seed 1489 \
  --prompt @/abs/two_speakers_prompt.txt -o /abs/dialogue.mp4
```

### 4. Batch Rendering a Guide List (`--guides list.txt`)

One guide clip path per line (`#` comments and blank lines ignored). Keeps the engine warm and writes one output per clip into `-o /abs/batch_out/`:

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/sheet.png:0.92mp --guides /abs/guides.txt --audio forced --seed 1489 \
  --prompt @/abs/swap_prompt.txt -o /abs/batch_out/
```

## Concrete examples

- **4-step Apache-2.0 `AnyFlow 2.0 Ref2VA` on INT4 (`--lora none` clears preset's `:fold` before `:branch`):**
  ```bash
  tela render --preset anyflow2-ref2va \
    --checkpoint minimax-h3-ref2va-int4.safetensors \
    --lora none --lora anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:branch \
    --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --seed 1489 \
    --prompt @/abs/swap_prompt.txt -o /abs/swap_anyflow2.mp4
  ```
- **Blackwell NVFP4 swap with FP4 attention (`sm_120`/`sm_121`):**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-nvfp4.safetensors --quant attn=fp4 --spark on --ref-cache auto \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --size 0.92mp --seed 1489 \
    --prompt @/abs/swap_prompt.txt -o /abs/swap_nvfp4.mp4
  ```
- **Character swap + background replacement (`--ref subject.png --ref background.png --ref guide.mp4`):**
  ```bash
  tela render \
    --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
    --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
    --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
    --ref /abs/subject.png:0.92mp --ref /abs/studio_bg.png:0.92mp --ref /abs/guide.mp4 \
    --audio forced --seed 1489 --prompt @/abs/swap_and_bg.txt -o /abs/swap_bg.mp4
  ```

## Gotchas & hard limits

- **Sizing, aspect ratio & `:size` scaling:**
  - Omitting `--size` on `Ref2VA` defaults to **`0.92mp`** and inherits aspect ratio from **`<Video 1>`** (NOT `<Picture 1>`).
  - Video `--ref` size MUST be `:Xmp` (never `:WxH`; `Ref2VA` defaults guide feed to `0.23mp`, keeping tight lip-sync while saving tokens).
  - Image `--ref` accepts `:WxH` or `:Xmp` — both set a pixel-area cap and scale **down only** while preserving the image's exact aspect ratio (never upscaling or cropping). Omitting `:size` on a raw image ref scales down to match output pixel area in `Ref2VA` (identical to `:0.92mp` when `--size` is `0.92mp`), or matches the output short edge in `viggle-remake`. Audio refs reject both `:size` and `:w<spec>`.
- **Guide length, FPS, omitted `--frames` & audio trim:** All guide videos resample to 24 fps. Omitting `--frames` inherits `<Video 1>` clipped **down** to `17k + 5` (e.g., 5.0 s / 120 f → `107 f`), and `--audio forced` trims `<Audio 1>` cleanly to the rendered frame count (`4.46 s`). Explicit `--frames > 1` rounds **up** (`120` → `124`). If `<Video 1>` is shorter than `--frames`, `Viggle Remake` **fails fast**, whereas standard `Ref2VA` clips the guide ref down to `17k + 5` (so the final tail frames extend past the guide). Longer guides trim cleanly to `--frames` in both modes.
- **`Viggle Remake` hard checks & silent guides:** Requires **exactly 1** guide video, **at least 1** `--ref` image or visual `--refmod`, explicit `--checkpoint`, and `--frames >= 5`. Combines with `--pins` and non-colliding `--first-frame`/`--last-frame`. Unlike `Ref2VA`, `--remake` cleanly produces silent target audio if the source clip has no audio track (use `Ref2VA` when generating new speech with `--audio generate`).
- **Alternative samplers on `Ref2VA`:** Multistep solvers like `--sampler er_sde` work with both Pika 6-step LoRA (same Pika `--knots`) and 25-step base (`--steps 25 --shift 6/3`) in single-pass or `--window-blend pin` (never with `average`/`warmup`).
- **Batch `--guides list.txt` rejects `--ref <video>` (or `--guide`).**
- **Multi-video (`>= 2` `--ref <video>`) rejects `--ref-tokens pcrg` and `--ref-mask`.** Use `--ref-tokens full` or `--ref-tokens codec` (with its `:ref` LoRA).
- **`--ref-cache` modes:** `off` (default), `auto` (activates at `>= 35%` reusable ref tokens), `dna` (`{0}` for `<= 8` steps, `{0, steps/2}` for `> 8` steps), or explicit `dna:0,3`. Auto-disables in windowed renders.
- **Tight VRAM or RAM?** Combine directly with `--vram-budget` / `--ram-budget` / `--spill-dir` (see [`../low-vram-ram.md`](../low-vram-ram.md)).
