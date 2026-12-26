# MiniMax-H3 Task: Image-to-Video, Start/End Transitions & Loops (`i2v`)

> Prompt format, speech syntax, `17k + 5` frame cadence & official knots: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Animate a pixel-exact opening frame (`--first-frame`), morph smoothly from an opening frame to a closing frame (`--first-frame` + `--last-frame`), arrive at an end frame (`--last-frame` only), create a seamless visual loop (`--first-frame == --last-frame`), or animate an identity-locked reference image (`--ref <image>` on `Ref2VA`).

## Pick your mode

| Goal | Mechanism | Checkpoint | Key Flags |
|---|---|---|---|
| **Pixel-locked first-frame I2V** | `FL2VA` keyframe anchor | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (+ LightX2V 8-step LoRA, or INT4 `:branch`) | `--first-frame start.png --frames 124 --audio generate` |
| **Start-to-end keyframe transition** | `FL2VA` dual keyframe anchor | `FL2VA` + LightX2V 8-step (or 25-step base) | `--first-frame start.png --last-frame end.png` |
| **Seamless visual loop** | Same file on both keyframes (encoded once) | `FL2VA` + LightX2V 8-step (or 25-step base) | `--first-frame loop.png --last-frame loop.png` |
| **Identity-locked I2V + talking-head speech** | `Ref2VA` reference conditioning (not pixel-pinned frame 0) | `minimax-h3-ref2va-int4.safetensors` + Pika 6-step (or `--preset anyflow2-ref2va`) | `--ref face.png:0.92mp --audio generate` |

## Exact CLI recipes

### 1. 8-step Turbo `FL2VA` start-to-end transition (`--first-frame` + `--last-frame`)

Omit `--last-frame` for first-frame I2V, or omit `--first-frame` for end-frame arrival.

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame /abs/start.png --last-frame /abs/end.png \
  --frames 124 --audio generate --seed -1 \
  --prompt "Smooth handheld camera move gliding from the opening doorway into the overcast stone courtyard, soft footsteps and distant street ambience." \
  -o /abs/transition.mp4
```

*(When using `minimax-h3-fl2va-int4.safetensors` instead of INT8, append `:branch` to the LightX2V LoRA.)*

### 2. Seamless 5-second visual loop (`--first-frame == --last-frame`)

Passing the exact same path to both flags encodes the image once and locks frame 0 and the final frame identically (`--frames 124` = `5.2 s` at 24 fps, the nearest `17k + 5` step above 5.0 s). Use `minimax-h3-fl2va-int4.safetensors` (`11.8 GB`, 50/50 resident on 24 GB GPUs) with `:branch`, or `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`21 GB`) with `:fold`.

```bash
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:branch \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame /abs/rainy_cafe.png --last-frame /abs/rainy_cafe.png \
  --frames 124 --audio generate --seed -1 \
  --prompt "Locked tripod shot of raindrops sliding steadily down a cafe window at overcast dusk, gentle rain patter and quiet room hum, ambient sound only." \
  -o /abs/rain_loop.mp4
```

### 3. Identity-locked `Ref2VA` I2V + talking-head speech

Use `--ref <image>` on `Ref2VA` when you want subject identity preserved across camera angles or speaking performances (write `@/abs/speech_prompt.txt` using [`../../models/minimax-h3.md`](../../models/minimax-h3.md)).

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/face.png:0.92mp --size 736x1024 --frames 124 --audio generate --seed 42 \
  --prompt @/abs/speech_prompt.txt -o /abs/talking_head.mp4
```

## Concrete examples

- **First-frame-only I2V on INT4 `FL2VA` (25-step base Euler, no LoRA):**
  ```bash
  tela render \
    --checkpoint minimax-h3-fl2va-int4.safetensors --spark on \
    --sampler euler --steps 25 --shift 6/3 --cfg 1.0 \
    --first-frame /abs/harbor_morning.png --frames 90 --audio generate --seed 42 \
    --prompt "Static camera on a misty fishing harbor as small wooden boats rock gently on dark water, soft lapping waves and distant gulls." \
    -o /abs/harbor_i2v.mp4
  ```
- **4-step `AnyFlow 2.0 Ref2VA` identity-locked I2V (`--preset anyflow2-ref2va` on INT8):**
  ```bash
  tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
    --ref /abs/face.png:0.92mp --size 736x1312 --frames 107 --audio generate --seed 42 \
    --prompt @/abs/speech_prompt.txt -o /abs/anyflow2_i2v.mp4
  ```

## Gotchas & hard limits

- **`--first-frame` / `--last-frame` compatibility & indexing:** Can combine with `--ref` images/videos, `--refmod`, `--remake`, and non-colliding `--pins` (colliding indices such as `--first-frame` + `--pins 0` or `--last-frame` + `--pins <frames-1>` fail fast). They are unlabeled keyframes and do **not** create `<Picture 1>` slots — never write `<Picture 1>` in `--first-frame`/`--last-frame` prompts unless an explicit `--ref <image>` is also passed. Use `FL2VA` (LightX2V 8-step for speed, or 25-step base for maximum transition smoothness) rather than `AnyFlow 2.0 T2VA` or `pi-H3 1.5` for keyframe anchoring.
- **Requires video (`--frames >= 5`).** Passing `--frames 1` or an image output extension with `--first-frame`/`--last-frame` fails fast. `--audio` defaults to `generate` on `FL2VA`.
- **Default `--size` when omitted:** `0.92mp` (~720p, multiples of 32), inheriting aspect ratio from `--first-frame` → `--last-frame` → first `--ref` image. `--last-frame` is center-cropped to match the canvas aspect. LightX2V `768p` Turbo works cleanly at default `0.92mp` or explicit sizes like `1280x704` / `768x1344`.
- **Seamless loop audio note:** `--first-frame == --last-frame` locks the opening and closing visual frames identically; generated 32 kHz audio runs continuously across the clip without crossfading the end back to frame 0.
- **Never pass `--steps` and `--knots` together** (mutually exclusive; last flag wins).
