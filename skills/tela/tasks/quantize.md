# Task: Checkpoint Quantization & Full-Hessian Calibration (`tela quantize`)

**When to use:** Export a self-contained universal INT4 (`w4a8`, runs on `sm_86`/`sm_89`/`sm_120`/`sm_121`) or Blackwell NVFP4 (`sm_120`/`sm_121`) checkpoint from an INT8/BF16 DiT (optionally folding a LoRA at `0 ms` runtime cost), quantize a text encoder, or capture empirical Hessians for Full-Hessian GPTQ calibration.

## Pick your mode

| Mode | Speed | When to Use |
|---|---|---|
| **Zero-dataset fast `tela quantize`** | ~30 s on RTX 4090 | Fast custom DiT + folded LoRA bake using bundled activation scales |
| **Full-Hessian GPTQ (`--capture-hessians` → `--hessians`)** | Minutes (multi-run capture + Cholesky GPTQ) | Highest production quantization quality (both INT4 and Blackwell NVFP4) |
| **Text encoder quantization** | Fast one-shot | Shrink INT8/BF16 text encoders to universal INT4 W4A8 (`--format int4`) or Blackwell NVFP4 (`--format nvfp4`) |

## Exact CLI recipes

### 1. Fast zero-dataset DiT quantization + folded LoRA

`--format` defaults to `int4` (universal W4A8); pass `--format nvfp4` for Blackwell NVFP4. Folded LoRAs bake into the exported weights with **0 ms runtime overhead** (no `:branch` needed at inference).

```bash
# Universal INT4 (W4A8) DiT with folded LoRA
tela quantize \
  --format int4 \
  --in <base_int8.safetensors> \
  --lora <adapter_bf16.safetensors>:1.0 \
  -o "$TELA_MODELS/diffusion_models/custom-int4.safetensors"

# Blackwell NVFP4 DiT with folded LoRA
tela quantize \
  --format nvfp4 \
  --in <base_int8.safetensors> \
  --lora <adapter_bf16.safetensors>:1.0 \
  -o "$TELA_MODELS/diffusion_models/custom-nvfp4.safetensors"
```

### 2. Quantize a text encoder (explicit `--in` path required)

`tela quantize` auto-detects text encoder checkpoints when given their full path and exports W4A8 (`--format int4`) or Blackwell NVFP4 (`--format nvfp4`).

```bash
# Universal INT4 W4A8 text encoder
tela quantize \
  --format int4 \
  --in "$TELA_MODELS/text_encoders/<text_encoder_int8.safetensors>" \
  -o "$TELA_MODELS/text_encoders/<text_encoder_int4.safetensors>"

# Blackwell NVFP4 text encoder
tela quantize \
  --format nvfp4 \
  --in "$TELA_MODELS/text_encoders/<text_encoder_int8.safetensors>" \
  -o "$TELA_MODELS/text_encoders/<text_encoder_nvfp4.safetensors>"
```

### 3. Capture empirical Hessians & run Full-Hessian GPTQ (production recipe)

**Hard rule — calibrate every checkpoint on its own weights:** Never reuse a `--capture-hessians <dir>` captured on one checkpoint or fine-tune (e.g., a community fine-tune) when quantizing a different checkpoint (e.g., Official Base H3). Cross-checkpoint Hessian transfer causes `+2.5–3.0 dB` audio loudness drift.

**Step A** — Capture per-block Hessians on the **exact target checkpoint** across the full public calibration suite ([`sfumato-ai/tela-calibration-suite`](https://huggingface.co/datasets/sfumato-ai/tela-calibration-suite): **64 AV clips** for audio-video DiTs yielding `>= 100k` audio tokens, or **32 stills** for image DiTs). Each `tela render` run uses `< 1 GB` extra VRAM and accumulates into `<dir>/block_*.bin` + `manifest.json` + `h3-act-scales.safetensors`. No special capture flag is needed even if you plan to use `--hadamard 16` in Step B:

```bash
# Repeat across all 64 clips of sfumato-ai/tela-calibration-suite into one fresh dir per checkpoint
tela render \
  --checkpoint <target_base_int8.safetensors> \
  --quant dit=int8 --quant text=int8 --spark on \
  --capture-hessians /tmp/tela_hessians_<model> \
  --prompt @/abs/calib_prompt.txt -o /tmp/calib_run.mp4
```

**Step B** — Quantize using `--hessians /tmp/tela_hessians_<model>` (GPU FP64 Cholesky + Group-ActOrder GPTQ for INT4, or Full-Hessian Schur-Replay GPTQ + rank-32 SVDQuant for NVFP4). Default production recipe is **`K=0` (pure 4-bit)** with **`--av-lambda 0.25`** (`int4`) or **`--av-lambda 0.35`** (`nvfp4`):

```bash
# Default universal INT4 (W4A8, K=0, av_lambda=0.25)
tela quantize \
  --format int4 \
  --in <target_base_int8.safetensors> \
  --hessians /tmp/tela_hessians_<model> \
  --av-lambda 0.25 \
  -o "$TELA_MODELS/diffusion_models/<model>-int4.safetensors"

# Default Blackwell NVFP4 (K=0, av_lambda=0.35)
tela quantize \
  --format nvfp4 \
  --in <target_base_int8.safetensors> \
  --hessians /tmp/tela_hessians_<model> \
  --av-lambda 0.35 \
  -o "$TELA_MODELS/diffusion_models/<model>-nvfp4.safetensors"

# Optional power-user mixed-precision keep-list (e.g. K=4 boundary INT8 blocks)
tela quantize \
  --format int4 \
  --in <target_base_int8.safetensors> \
  --hessians /tmp/tela_hessians_<model> \
  --av-lambda 0.25 \
  --keep-int8-blocks 0,1,48,49 \
  -o "$TELA_MODELS/diffusion_models/<model>-int4-k4.safetensors"
```

## Concrete examples

- **NVFP4 export with Hadamard-16 rotation and custom activation scales (`--act-scales`):**
  ```bash
  tela quantize \
    --format nvfp4 --hadamard 16 \
    --in <base_int8.safetensors> \
    --act-scales /abs/custom_act_scales.safetensors \
    -o "$TELA_MODELS/diffusion_models/custom-had16-nvfp4.safetensors"
  ```
- **Quantize from an isolated model root on GPU 1 (`--models`, `--device`):**
  ```bash
  tela quantize \
    --models /abs/models --device 1 --format int4 \
    --in <base_int8.safetensors> \
    --hessians /tmp/tela_hessians \
    -o /abs/models/diffusion_models/custom-int4.safetensors
  ```

## Gotchas & hard limits

- **`--format nvfp4` export runs on ANY supported NVIDIA GPU (`sm_86`/`sm_89`/`sm_120`/`sm_121`).** Blackwell is only required at *inference time*, not during quantization.
- **Custom output filenames auto-detect cleanly.** `tela` identifies quantization format and modality from safetensors tensor keys and metadata, never from filename substrings.
- **Text encoder quantization MUST pass an explicit `--in` path.** Bare filenames passed to `--in` search `diffusion_models/` only.
- **Streaming & VRAM:** `tela quantize` accepts `--models <dir>`, `--device <N>`, and `--vram-budget <spec>`. Both DiT and large text encoders stream layer-by-layer cleanly on 8–24 GB GPUs.
- **Activation scales with `--hessians`:** For DiT `--hessians <dir>`, bundled activation scales (or explicit `--act-scales`) still apply SmoothQuant/AWQ pre-scaling alongside Full-Hessian GPTQ. For text encoders, `--format int4` accepts optional `--act-scales`/`--hessians` (or runs data-free W4A8 when omitted), while `--format nvfp4` uses built-in 4/6 scale search plus optional `--hadamard 16`.
- **Always use a fresh `--capture-hessians <dir>` per checkpoint/LoRA — NEVER transfer Hessians across checkpoints.** Capture accumulates into an existing directory; stale directories mix unrelated Hessians, and transferring Hessians from a fine-tune to a base checkpoint (or vice versa) causes `+2.5–3.0 dB` audio loudness drift. Delete the capture folder (`rm -rf /tmp/tela_hessians_*`) once quantize finishes — Hessian `.bin` files can reach tens of gigabytes.
- **`K=0` default vs `--keep-int8-blocks`:** Pure 4-bit `K=0` with `--av-lambda 0.25` (`int4`) / `0.35` (`nvfp4`) is the default because it stays smallest (`10.97 GiB` / `17.0 GiB` VRAM) and balanced across speech, whisper, and singing. `--keep-int8-blocks` is an optional power-user override; partial mid-block subsets (e.g. `K=8`) can introduce whisper loudness drift via non-monotonic 6-step error cancellation.
- **Published HuggingFace model cards:** Always include the exact verbatim `tela render --capture-hessians` and `tela quantize` CLI commands, BEFORE vs AFTER video+audio error table vs the exact INT8/BF16 parent, and a link to [`sfumato-ai/tela-calibration-suite`](https://huggingface.co/datasets/sfumato-ai/tela-calibration-suite).
- **Upfront rejections:** `:branch` on `--lora` in `tela quantize` is rejected (quantize folds only); `--lora` on a text encoder is rejected; `--hadamard` accepts `none`/`off`/`0` or `16`/`on`/`1`.
