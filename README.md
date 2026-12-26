<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="tela-rocm: AMD ROCm / HIP port of sfumato tela" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<h2 align="center">tela-rocm</h2>

<p align="center">
  <b>Community AMD ROCm / HIP port of <a href="https://github.com/sfumato-ai/tela">sfumato-ai/tela</a> (based on upstream <code>v0.6.1</code>)</b><br/>
  Bare-metal C++20 / HIP inference engine for MiniMax-H3 video/audio/stills (with Spectral Tracing, 3.26× native RDNA video decode, zero-NCCL DiT TP=2, PrefixStream anti-burn &amp; 40 Hz latent chaining), Qwen-Image 2.1, Krea 2, Ideogram 4.6-dev, RelayVSR, SeedVR2, SelfLift 3D, and OpenAI-compatible serving on AMD RDNA 3 &amp; RDNA 4 GPUs.
</p>

<p align="center">
  <a href="#english"><b>English</b></a> ·
  <a href="#简体中文"><b>简体中文</b></a> ·
  <a href="#verified-test-results-v0523"><b>Benchmarks &amp; Visuals (EN)</b></a> ·
  <a href="#双代-amd-显卡完整实测结果v0523"><b>完整实测与实拍对比 (中文)</b></a> ·
  <a href="https://github.com/sfumato-ai/tela"><b>Upstream sfumato-ai/tela (v0.6.1)</b></a> ·
  <a href="docs/cli.md"><b>CLI &amp; Server Docs</b></a> ·
  <a href="LICENSE"><b>License (BUSL-1.1)</b></a>
</p>

---

<a id="english"></a>

## English

> [!NOTE]
> **Unofficial Community Port & Licensing:** `tela-rocm` is an independent community AMD ROCm / HIP port tracking upstream [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) **`v0.5.23`**, extended with native `Qwen-Image 2.1` and `Krea 2` image engines, zero-NCCL `MiniMax-H3 DiT TP=2`, `PrefixStream` zero-NFE anti-burn, and `Tela-Bridge` 40 Hz latent chaining. All upstream source code and this fork remain licensed under **[BUSL-1.1](LICENSE)** (free for personal, academic, evaluation, and commercial use under `$1M` revenue/funding; see [ENTERPRISE.md](ENTERPRISE.md) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)).

### Highlights of the ROCm `v0.6.1` Port

- **New in `v0.6.1-rocm` — Upstream `v0.6.1` Sync (`LiteCa`, `TaoMate-RefVSR`, Unified WDDM/DXGI Capacity Ledger, `--extend`, `ControlNet` Ring Streaming & Multi-Threaded Tokenizer):**
  - **Upstream `v0.5.24–v0.6.1` Full Merge on ROCm:** Brings **`LiteCa`** step cache (`1.7×–1.8×` multi-step video speedup), native **`TaoMate-RefVSR`** 2K video upscaler, lossless latent `--extend` & continuous multi-latent `tela decode`, `--prefix-noise-aug`, `--spectral speed` + spectral ringing & Spark audio fixes, **ControlNet Ring streaming**, Ideogram 4.6 native inpaint/img2img/`DiffDiffusion`, O(1)-RAM streaming `FrameSink`, multi-shot `/v1/videos` & `--idle-unload` in `tela serve`, multi-threaded `EncodePool` tokenizer + zero-dependency `utf8proc`, `tela pull <recipe>`, and unified `core/capacity` memory ledger (extended with Windows ROCm DXGI `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` budget enforcement).
  - **All `tela-rocm` Extensions & Native RDNA 3/4 Kernels Preserved:** Keeps `gfx1201;gfx1200;gfx1100` 3-arch default targets, `Qwen-Image 2.1` & `Krea 2`, zero-NCCL `MiniMax-H3 DiT TP=2`, `PrefixStream` / `Tela-Bridge`, native RDNA 3/4 INT8 WMMA (`int8_rocm_wmma.cuh` + FP32 multi-branch `SwiGLU-Quant` fusion), and native `v_wmma` `W4A8` / `INT4` / `D=64` / `D=128` / `D=256` kernels.
  - **Verified on `R9700 (gfx1201)`:** 3-arch fatbin (`gfx1201;gfx1200;gfx1100`), **15/15** core CPU & GPU unit tests PASS (including `INT8` `bit-lock 7fd7eec7a5b27e28` & `n_br=1..4` multi-branch fusion, `W4A8`, `INT4 g=256`, `Flash`, `Fuzz`, `Qwen-Image 2.1`, `Krea 2`, `Ideogram 4.6`), `PF_DELTA = 0`.

- **New in `v0.5.23-rocm.1` — `RX 9060 XT (gfx1200)` Support, Windows DXGI VRAM Budget & RDNA 3/4 Kernel Upgrades:**
  - **Out-of-the-Box `gfx1200` (RDNA 4 / RX 9060 XT 16 GB) Target:** Default `TELA_ROCM_ARCHS` expanded to `"gfx1201;gfx1200;gfx1100"` across CMake and build scripts, with full compile-time and runtime guard coverage (`__gfx1200__` / `gfx1200`), resolving `device kernel image is invalid` on RX 9060 XT.
  - **Windows ROCm Build & Runtime Fixes:** Added Windows HIP SDK 7.2 + Clang/MSVC build support (`native/CMakeLists.txt` + `scripts/build_rocm_win.ps1`), dynamic `dxgi.dll` `IDXGIAdapter3::QueryVideoMemoryInfo` local VRAM budget queries in `vram.cpp` (preventing WDDM shared-memory spillover on 16 GB GPUs), and skipped `nvidia-smi` invocation under `TELA_ROCM` in `check.cpp` (eliminating `CreateProcessW failed` warnings).
  - **RDNA 4 / RDNA 3 Attention & INT8 WMMA Kernels:** Added native RDNA 3/4 INT8 WMMA GEMM / Gate / Dual-SwiGLU kernels (`int8_rocm_wmma.cuh`, keeping exact `bit-lock 7fd7eec7a5b27e28` parity and `TELA_ROCM_INT8_WMMA=0` escape hatch), vectorized `blas_rocm_bias.cu`, and `dense.cu` / `chunked.cu` / `spark/*` / `video_vae_attn.cu` / `dit_tp2.cu` attention & streaming refinements (including `gfx12` BF16 attention kernel path via `TELA_ATTN_BF16`). Verified on `R9700 (gfx1201)` with 3-arch fatbin (`gfx1201;gfx1200;gfx1100`), 13/13 core GPU unit tests passing, and `PF_DELTA = 0`.

- **New in `v0.5.23-rocm` — Spectral Tracing, 3.26× Native Video Decode, Dual-GPU `TP=2` & Anti-Burn (`PF_DELTA = 0`):**
  - **Upstream `v0.5.23` on ROCm:** Full support for model-agnostic **Spectral Tracing** (`--spectral on`, coarse-to-fine DCT diffusion), native **BT.709** MP4 VUI color tagging, optional native **FP16** video decoding (`--quant vae-video-dec=fp16`), and per-request HTTP LoRA switching in `tela serve`.
  - **Native Zero-Shuffle RDNA 4 / RDNA 3 `D=64` Video Decode Kernel (`flash.cu` + L3-Tiled GEMM + Fused `SwiGLU-Quant`):**
    - Replaces the emulated 40-shuffle `ViT3DDecoder` `D=64` attention path with a register-spill-free native `v_wmma` kernel (`attend_d64_rocm_kernel`, supporting both BF16 & FP16; escape hatch `TELA_ROCM_FLASH64_LEGACY=1`), adds 24 MiB L3-resident chunking for small decoder linear layers, and fuses `SwiGLU` + quantization (`-440 MiB` peak VRAM).
    - Single-layer decode attention speeds up **`10.4×`** (`43.25 ms → 4.15 ms`, BF16) / **`11.8×`** (`3.60 ms`, FP16) on `R9700 (gfx1201)` and **`6.6×–7.9×`** on `7900 XTX (gfx1100)`.
    - **Single-GPU `1088×1920` 158-frame (6.58 s) video (`--spectral on`):** on single 32 GB `R9700`, video decode drops **`107.3 s → 32.9 s`** (**`3.26×`**), full render **`751.4 s → 294.9 s`** (**`2.55×`**), peak VRAM **`27.37 GiB`**, fixed-seed parity **`SSIM = 0.9884 / PSNR = 43.92 dB`** (native FP16 decode `125.1 s → 52.6 s`, **`2.38×`**); on single 24 GB `7900 XTX` with `--vram-budget 16gb`, full render drops **`999.0 s → 481.1 s`** (**`2.08×`**, `22.53 GiB` peak).
  - **Zero-NCCL Dual-GPU `MiniMax-H3 DiT TP=2` (`TELA_TP=2`):**
    - Native P2P / SDMA INT8 activation overlap (`sdma_q8_overlap`), pure GPU flag synchronization, dual-GPU HIP Graph (`TELA_TP_GRAPH`), and pinned parallel weight loading (`TELA_TP_DEVICES`, `TELA_TP_MODE`, `TELA_TP_PROFILE`).
    - Verified on **dual 32 GB `R9700` combined (`TP=2`)**: `2K DiT` **`1.78×`**, `736p DiT` **`1.75×`**, exposed communication **`-86.8%`**, rank-0 VRAM **`-31.3%–37.3%`**, `PF_DELTA = 0`.
  - **Long-Form Video Anti-Burn & 40 Hz Latent Chaining (`PrefixStream` + `Tela-Bridge`):**
    - Zero-NFE anti-burn controls (`--spectral-clamp`, `--join-match`, `--context-hf-damp`) and 40 Hz latent prefix/stitch continuation (`--prefix-latent`, `--prefix-frames`, `--history-frames`, `--spectral-ref-latent`, `--decode-latent`, `--shots-overlap`).

- **4 Native Image Engine Families on AMD RDNA 3 & RDNA 4 (`HIP Graph ON`, `PF_DELTA = 0`):**
  - **`Qwen-Image 2.1` (`tela_qwen_image21`, community extension):** 60-layer MMDiT (`INT8 ConvRot` / `BF16`), Base (40-step CFG / 4-step Lightning LoRA) and Turbo (8-step `ManualSigmas`) auto-detection, multi-image `--ref` vision editing (`Qwen3-VL 8B` + `WanVAE2_2` 64-ch 16× RGBA, `50.77 dB` roundtrip PSNR), and automatic 512/64 feathered tiled VAE decoding for 2K (`2048×2048` in `11.49 GiB` VRAM on 7900 XTX).
  - **`Krea 2` (`tela_krea2`, community extension):** 8-step Flow-Matching DiT (`INT8 ConvRot`), `Qwen3-VL 4B` (`BF16`/`INT8`) encoder, `WanVAE 2.1` 16-ch 8× RGB (`51.37 dB` roundtrip PSNR, `0.72 s` tiled 2K VAE), and online LoRA merging (`RetroAnime`, `SoftWatercolor`, etc.).
  - **`Ideogram 4.6-dev` (`v0.5.21` upstream port):** 12-step Flow-Matching DiT + `Qwen3-VL 8B` + `Flux.2` VAE + dynamic resolution `Ideogram4Scheduler` (`12.68 GiB` VRAM on 7900 XTX).
  - **`MiniMax-H3-Image`:** Full `INT8` & `W4A8` T2I, 0–3 reference editing, masked inpainting, and `RelayVSR ×2` upscaling (`9.22 s` on R9700).
  - **Shared Image Infrastructure (`tela_image_common`):** Unified `d=128` native RDNA 3/3.5/4 `v_wmma` Flash Attention (`attn_d128.cu`, MHA/GQA/batch/block-causal/dual-segment KV) + dual-mode `WanImageVae` (`qwen21_wan22` & `wan21_16ch`) + automatic engine auto-detection in `registry.cpp` and ready-to-use presets in `native/presets/`.
  - **Native Zero-Shuffle RDNA 3 / 3.5 / 4 Hardware `v_wmma` Image Attention (`attn_d128.cu` & `attn_d256.cu`) + Portability Fixes:**
    - `attn_d128_rocm_kernel` (`Qwen-Image 2.1` & `Krea 2`, `Br=128, Bc=64`, software-pipelined KV loads, 0-bank-conflict online V transpose): cuts cross-lane shuffles from `1,186 → 2` on `gfx1201`, achieves **`0` VGPR spills / `0 B` scratch** on **both** `gfx1201` and `gfx1100` (`254 VGPR`), and delivers **`2.01×–5.61×` DiT speedup** (`Qwen-Image 2.1` `2048×2048` on R9700: `192.20 s → 34.23 s`, **`5.61×`**, `PSNR = 42.34 dB`; on 7900 XTX: `130.05 s → 36.30 s`, **`3.58×`**, `PSNR = 38.37 dB`; `--ref` edit on R9700: `26.21 s → 6.19 s`, **`4.23×`**, `PSNR = 44.53 dB`; `Krea 2` `2048×1152` on R9700: `70.36 s → 17.53 s`, **`4.01×`**).
    - `attn_d256_rocm_f16_kernel` (`Ideogram 4.6-dev`, `Br=64, Bc=32`, full FP32 accumulation, 0-bank-conflict V transpose): cuts spills from `153–159` (`584–620 B`) down to `13–28` (`56–116 B`), speeding up 7900 XTX 12-step DiT **`3.25×`** (`43.44 s → 13.37 s`, total `49.28 s → 17.91 s`, `PSNR = 41.64 dB`, `MAD = 0.146`).
    - Added **RDNA 3.5 (`gfx1150`–`gfx1153`, e.g., Strix Halo)** to all 20 hardware `v_wmma` guards and `profile.cpp` (`cc == 115`), and fixed `vram.cpp` (`self_used_bytes()` / `is_unified_memory()`) under `TELA_ROCM` so ROCm GPUs and unified-memory APUs report accurate `peak_vram` instead of probing `libcuda.so.1`.

- **Native Dual-Generation RDNA 3 / RDNA 4 Hardware WMMA Kernels (`gfx1100` & `gfx1201`):**
  - Zero-Python C++20 / HIP single binary with a self-contained ROCm compatibility layer (`native/compat/rocm/`).
  - **Hardware `v_wmma` `W4A8` (`HSVDQuant` + `Hadamard-GPTQ` + fused `SwiGLU-Quant`)** designed for AMD 64 KB LDS (`kBM=64`, single-buffered zero-staging `SmemMainT`, `w4a8_gemm` LDS `40,960 B`, `w4a8_swiglu` LDS `49,408 B`):
    - `w4a8_swiglu.cu.o`: `548` hardware `v_wmma` instructions, **`0` VGPR spills / `0 B` scratch** on both `gfx1201` (`251–252 VGPR`) and `gfx1100` (`237–238 VGPR`), down from `475 spills / 1,552 B`.
    - `w4a8_gemm.cu.o`: `1,360` hardware `v_wmma` instructions, `rank=32/0` hot-path spills reduced by **93.9%** (`1,314 spills / 3,632 B → 80 spills / 324 B`).
    - End-to-end `W4A8` DiT speedup of **7.5×–11.4×** over scalar fallback while cutting peak VRAM by **8.9–9.9 GiB (`~40%`)**, eliminating `heap_parks` on 24 GB `7900 XTX`, and completely resolving the `gfx1201` black-frame issue.
  - **Dense & Spark-H3 Sparse Attention on RDNA 3 & RDNA 4:**
    - `gfx1201` (RDNA 4): native hardware `v_wmma_f32_16x16x16_fp8_fp8` in-place FP8 `PV` + 64-WMMA latency hiding.
    - `gfx1100` (RDNA 3): per-tile `tile_max` full-range `[0, 255]` `uint8` quantization + unbiased `+0.5f` rounding + `v_sad_u8` numerator/denominator alignment, reducing `>200K`-token Spark FP64 oracle `rel_l2` by **11.8×** (`6.079e-02 → 5.133e-03`) and reaching **`27.26 dB` cross-architecture PSNR** against `gfx1201` on full 124-frame videos.
    - `-ffp-contract=off` on `reblock.cu` eliminates Clang HIP FMA contraction drift between SMEM and global paths (`0 differing indices` up to `280,037` rows).
  - **Upstream `v0.5.20` Features Verified on ROCm:** `SelfLift` 3D latent upscaler (`--latent-upscaler`), `RelayVSR ×2/×4` & `SeedVR2 7B/7B-sharp` (`--upscaler`), `--dial` steering vectors (`:hold`), `--ref :max` / `:prompt`, `--audio` partial dialogue lock, `ControlNet Union 2.0` (`--controlnet`), `--ref-tokens pcrg`, centered-covariance `reblock`, `core_heap` virtual memory parking/restoration, and OpenAI-compatible `tela serve`.
  - **L3-Tiled `im2col + rocBLAS BF16→FP32` 3D Convolution (`conv3d_bf16.cu`):**
    - Replaces the CUDA implicit-GEMM 64×`__shfl` emulation path on ROCm with vectorized `uint4`/`uint2` L3-resident chunked `im2col` (`col ≤ 36 MiB`, `acc ≤ 16 MiB` to stay inside RDNA 4's 64 MiB Infinity Cache at `108–131 TFLOPs`), multi-frame batching, identical-frame reuse, zero-frame skipping, in-place `residual == out` epilogue, and dynamic low-VRAM capping (`--vram-budget 3gb` verified).
    - **`SeedVR2 7B-sharp` (`540p → 1080p`):** 5-frame EMA-VAE **32.2× faster encode** (`79.96 s → 2.48 s`), **40.9× faster decode** (`210.57 s → 5.15 s`), **23.8× end-to-end** (`295.35 s → 12.42 s`, fixed-seed `PSNR = 51.68 dB`); full **56-frame 1080p** completes in **`119.63 s`** (down from `>20 min`).
    - **`SelfLift 3D` latent upscaler (`672×384 → 1344×768`, `56f`):** 3D-Conv stage **2.03× faster** (`24.1 s → 11.88 s`); **`RelayVSR ×4` 4K (`56f`)**: `66.17 s → 60.30 s`.

### Supported Hardware & Toolchains

| GPU Architecture | Verified Hardware | Status | Verified Scope |
|---|---|---|---|
| **RDNA 4 (`gfx1201`)** | AMD Radeon AI PRO R9700 (32 GB) | **Fully Verified** | All L0 + `Qwen-Image 2.1` + `Krea 2` + `Ideogram 4.6-dev` tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2/×4`, `SeedVR2 7B/7B-sharp`, `SelfLift 3D`, `--dial`, `--controlnet`, `--audio` lock, `tela serve` |
| **RDNA 3 (`gfx1100`)** | AMD Radeon RX 7900 XTX (24 GB) | **Fully Verified** | All core L0 + `Qwen-Image 2.1` + `Krea 2` + `Ideogram 4.6-dev` tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2`, `tela serve` |
| **RDNA 4 (`gfx1200`)** | AMD Radeon RX 9060 XT (16 GB) | **Community Verified (Windows 11 / HIP SDK 7.2)** | Default build target (`gfx1201;gfx1200;gfx1100`), `INT8` / `W4A8` self-tests, `DXGI` VRAM budget, `MiniMax-H3 Ref2VA` end-to-end rendering |
| **RDNA 3 / 3.5 siblings** (`gfx1101`, `gfx1102`, `gfx1150`–`gfx1153`) | — | Expected to work | Same hardware `v_wmma` ISA & unified-memory paths; pass `-DTELA_ROCM_ARCHS=...` |
| **CDNA (MI250/MI300) / RDNA 2** | — | **Not verified** | Currently unsupported / untested |

- **OS:** Linux (`x86_64`, primary CI/verified target) and Windows 11 (`x86_64`, HIP SDK 7.2 + Clang/VS 2022 via `scripts/build_rocm_win.ps1`, community-verified on RX 9060 XT).
- **ROCm Toolchains:** Auto-detected in `native/CMakeLists.txt`:
  - Standard **ROCm 7.2.4** (`/opt/rocm` or `-DTELA_ROCM_ROOT=/opt/rocm-7.2.4`, Clang 22)
  - **ROCm 10.2 / TheRock** SDK wheels (`-DTELA_ROCM_ROOT=<venv>/lib/python3.12/site-packages/_rocm_sdk_devel`, Clang 24)
- **Build Tools:** CMake ≥ 3.24, Ninja, C++20 compiler, `rocBLAS` / `hipBLASLt` / `rocPRIM` (`hipCUB`), `ffmpeg` (runtime muxing).

### Quick Build (Linux / ROCm)

```bash
git clone https://github.com/jaseyou/tela-rocm.git
cd tela-rocm

# Build for both RDNA 4 (gfx1201) and RDNA 3 (gfx1100)
# Option A: Standard /opt/rocm (e.g. ROCm 7.2.4)
cmake -S native -B build-rocm -G Ninja \
  -DTELA_ROCM=ON \
  -DTELA_ROCM_ROOT=/opt/rocm \
  -DTELA_ROCM_ARCHS="gfx1201;gfx1100" \
  -DCMAKE_BUILD_TYPE=Release

# Option B: TheRock / ROCm 10.2 Python SDK
# -DTELA_ROCM_ROOT=/path/to/venv/lib/python3.12/site-packages/_rocm_sdk_devel

cmake --build build-rocm --target tela -j "$(nproc)"
```

Build and run the 10 core L0 GPU unit tests:

```bash
cmake --build build-rocm --target \
  test_core_heap test_h3_latent_upscaler test_relayvsr_ops test_seedvr2_ops \
  test_kernels_w4a4_c test_kernels_linear_int4 test_kernels_linear_calibrate_int4 \
  test_kernels_linear_w4a8 test_kernels_linear_int8 test_kernels_attn_reblock_large \
  -j "$(nproc)"

# On multi-GPU hosts, unset ROCR_VISIBLE_DEVICES and select GPU via HIP_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
./build-rocm/test_kernels_linear_w4a8
```

Quick CLI examples for the new `v0.5.21` image engines (checkpoints auto-detected by `COMFYUI_MODELS` or full path):

```bash
export COMFYUI_MODELS=/path/to/ComfyUI/models

# 1. Qwen-Image 2.1 Turbo (8 steps, 1024x1024, ~12.6s / 12.31 GiB on 7900 XTX)
./build-rocm/tela render \
  --checkpoint qwen_image_2.1_turbo_int8_convrot.safetensors \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --vae qwen_image_2.1_vae_bf16.safetensors \
  --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 \
  --prompt 'Macro studio photo of an antique brass pocket watch engraved "QWEN 2.1 TURBO"' \
  -o qwen21_turbo.png

# 2. Qwen-Image 2.1 Reference Editing (--ref) or 4-step Lightning LoRA (--lora)
./build-rocm/tela render \
  --checkpoint qwen_image_2.1_turbo_int8_convrot.safetensors \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --vae qwen_image_2.1_vae_bf16.safetensors \
  --ref qwen21_turbo.png --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 \
  --prompt "Place the pocket watch on dark volcanic stone beside a porcelain espresso cup" \
  -o qwen21_edit.png

# 3. Krea 2 Turbo (+ optional RetroAnime / SoftWatercolor LoRA; ~11.8s 1K / ~25.4s 2K on R9700)
./build-rocm/tela render \
  --checkpoint krea2_turbo_int8_convrot.safetensors \
  --text-encoder qwen3vl_4b_int8_convrot.safetensors \
  --vae qwen_image_vae.safetensors \
  --lora krea2_retroanime.safetensors:0.8 \
  --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 \
  --prompt "1990s cel-shaded anime twilight overlook, girl standing beside red scooter" \
  -o krea2_anime.png

# 4. Ideogram 4.6-dev (12 steps, crisp typography, ~17.9s / 12.70 GiB on 7900 XTX)
./build-rocm/tela render \
  --checkpoint ideogram46_dev_int8_convrot.safetensors \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --vae flux2-vae.safetensors \
  --width 1024 --height 1024 --steps 12 --seed 42 \
  --prompt 'Minimalist Bauhaus poster on cream textured paper with bold text "TELA 0.5.21"' \
  -o ideogram46.png
# 5. MiniMax-H3 1080p 6.6s with v0.5.23 Spectral Tracing + 3.26x Native Decode
#    (Single 32 GB R9700: ~295s / 27.37 GiB; on 24 GB 7900 XTX add --vram-budget 16gb: ~481s / 22.53 GiB)
./build-rocm/tela render \
  --checkpoint minimax_h3_fused_refdelta_r1024_turbo8_mystic07_antiburn02_int8_convrot.safetensors \
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  --prompt @prompt.txt \
  --sampler euler --steps 8 --shift 12/3 --cfg 1.0 --seed 42 \
  --width 1088 --height 1920 --frames 158 \
  --spark on --spectral on --audio generate \
  --quant vae-video-enc=fp16 --quant vae-video-dec=int8:bf16 \
  -o out_1080p.mp4

# 6. Dual-GPU MiniMax-H3 DiT TP=2 (zero NCCL, requires pure INT8 pruned checkpoint on 2 GPUs)
HIP_VISIBLE_DEVICES=0,1 TELA_TP=2 ./build-rocm/tela render \
  --checkpoint minimax_h3_singularity_int8.safetensors \
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  --prompt @prompt.txt --width 1920 --height 1088 --frames 125 --spark on --audio generate \
  -o out_tp2.mp4
```

> [!TIP]
> When running with **ROCm 10.2 / TheRock** SDK wheels, prepend `_rocm_sdk_core/lib` to `LD_LIBRARY_PATH` at runtime so HIP virtual memory (`hipMemRelease`) releases pages cleanly back to `hipMemGetInfo`.

### Important Weight & Video Runtime Notes (`W4A8` / `Spark` / Windowing / `1080p` VRAM)

> [!WARNING]
> **`tela` `W4A8` vs. ComfyUI `*_w4a8.safetensors` & Missing Video VAE:**
> - `tela`'s `--quant dit=w4a8` and `--quant text=w4a8` require native **`HSVDQuant` + `Hadamard-GPTQ`** weights containing `qweight`, `wscales`, `lora_down`, `lora_up`, and `smooth` tensors (published in [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4), e.g., `minimax-h3-image-int4.safetensors` and `qwen3vl_32b_minimax_h3_int4.safetensors`). Third-party ComfyUI `*_w4a8.safetensors` files with a single `weight_scale` tensor are **not** compatible.
> - The official `MiniMax-H3-INT4` repository does **not** bundle the video VAE. For MiniMax-H3 video generation, download `minimax_h3_video_vae_int8_convrot.safetensors` separately from `Comfy-Org/MiniMax-H3` (`vae/`) into `$TELA_MODELS/vae/` or `$COMFYUI_MODELS/vae/`.

> [!TIP]
> **MiniMax-H3 Video Speed, 24 GB 1080p & 15s High-Resolution Tips:**
> - **24 GB GPUs (`7900 XTX`) at 1080p (`1088×1920` × `158f`):** Pass `--vram-budget 16gb` explicitly so 24 layers stay resident and 26 layers stream cleanly (`22.53 GiB` peak, `0` OOM); default auto budget attempts to keep all 50 layers resident and can run out of workspace during 1080p rendering.
> - `--spark-warmup` defaults to `0.2` (so an 8-step run executes `ceil(8 * 0.2) = 2` full-dense warmup steps). For apples-to-apples speed comparisons against 0-warmup sparse baselines (or faster 8-step video renders), pass `--spark-warmup 0.125 --spark-topk 0.20` (1 dense step + 7 Spark steps) or `--spark-warmup 0.0`.
> - For **15 s (`362f`) 1080p / 2K** video, prefer native sliding windows (`--window-frames 49 --window-overlap 9 --window-blend pin` on 32 GB R9700, or `--window-frames 125 --window-overlap 25 --vram-budget 17gb` on 24 GB 7900 XTX) instead of a single 362-frame window: this avoids quadratic $O(N^2)$ attention OOM/slowdown and lets a single 32 GB R9700 render **`2560×1440 × 362f` (`3.69 MP`) in `24.58 GiB` peak VRAM (`50/50` resident)**, and a 24 GB 7900 XTX render `1920×1088 × 362f` in `20.99 GiB`.

---

### Verified Test Results (`v0.5.23`)

All tests below were executed on Linux `x86_64` on **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB, ROCm 10.2 / Clang 24)** and **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB, ROCm 7.2.4 / Clang 22 & ROCm 10.2)**. Unless explicitly marked **`Dual R9700 (TP=2)`**, every benchmark runs on a **single GPU independently** (not multi-GPU combined). Every run recorded **`PF_DELTA = 0`** (zero kernel/GPU page faults in `dmesg`).

#### 0a. `v0.5.23` Spectral Tracing, Native 3.26× `ViT3DDecoder` & Dual-GPU `TP=2` (`PF_DELTA = 0`)

- **Single-GPU 1080p (`1088×1920`, `158f` / 6.58 s, 8 steps, `--spark on --audio generate`, fixed seed `42`):**

| GPU (Single Card Independently) | Spectral Tracing | Video Decode | DiT Time | Decode Time | Total Time | Speedup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| 32 GB R9700 (Legacy Decode) | OFF | INT8 | `643.5 s` | `107.5 s` | `751.4 s` | `1.00×` | `27.78 GiB` |
| 32 GB R9700 (Legacy Decode) | ON | INT8 | `261.0 s` | `107.3 s` | `368.8 s` | `2.04×` | `27.81 GiB` |
| **32 GB R9700 (`v0.5.23-rocm`)** | **ON** | **INT8** | `261.4 s` | **`32.9 s`** | **`294.9 s`** | **`2.55×`** | **`27.37 GiB`** |
| 32 GB R9700 (Legacy Decode) | ON | Native FP16 | `262.4 s` | `125.1 s` | `388.2 s` | `1.94×` | `27.87 GiB` |
| **32 GB R9700 (`v0.5.23-rocm`)** | **ON** | **Native FP16** | `262.9 s` | **`52.6 s`** | **`316.1 s`** | **`2.38×`** | `27.87 GiB` |
| 24 GB 7900 XTX (`--vram-budget 16gb`) | OFF | INT8 | `933.7 s` | `63.5 s` | `999.0 s` | `1.00×` | `22.49 GiB` |
| **24 GB 7900 XTX (`--vram-budget 16gb`)** | **ON** | **INT8** | `415.7 s` | `63.5 s` | **`481.1 s`** | **`2.08×`** | `22.53 GiB` |

- **Dual-GPU `MiniMax-H3 DiT TP=2` (`TELA_TP=2`, Dual 32 GB R9700 Combined, `PF_DELTA = 0`):** `2K` (`2560×1440`) DiT **`1.78×`** speedup, `736p` DiT **`1.75×`**, exposed inter-GPU communication cut by **`-86.8%`**, rank-0 peak VRAM reduced by **`-31.3%–37.3%`**.

#### 0. `v0.5.21` Multi-Family Native Image Engines — Dual-GPU Verification (`HIP Graph ON`, `PF_DELTA = 0`)

- **Unit & Parity Tests (100% PASS on both `R9700` & `7900 XTX`):** `engine_registry`, `ideogram4_cpu`, `qwen_image21_cpu`, `krea2_cpu`, `test_ideogram4_dit_and_graph`, `test_qwen_image21_gpu`, `test_krea2_gpu` (real-weight `WanVAE2_2` 64-ch roundtrip **`PSNR = 50.77 dB`** on R9700 / **`50.78 dB`** on XTX; `WanVAE 2.1` 16-ch roundtrip **`PSNR = 51.37 dB`** on R9700 / **`51.36 dB`** on XTX).

| Engine Family | Workload &amp; Configuration | GPU (Arch) | Total Time | Breakdown / Peak VRAM | Verification Notes (`PF_DELTA = 0`) |
|---|---|---|---:|---:|---|
| **`Qwen-Image 2.1`** | Base `1024×1024`, 40 steps, `CFG=4.0` (`INT8`) | R9700 (`gfx1201`) | `130.44 s` | `DiT 117.7 s` / `VAE 0.45 s` | Sharp bilingual typography (`"拉面 TELA 2.1"`) |
| **`Qwen-Image 2.1`** | Base `--ref` Edit `1024×1024`, 28 steps, `CFG=4.0` | R9700 (`gfx1201`) | `160.95 s` | `TE 5.2 s` / `DiT 147.0 s` | Faithful snowy night relight preserving storefront &amp; sign |
| **`Qwen-Image 2.1`** | Turbo `1024×1024`, 8 steps, `CFG=1.0` (`INT8`) | 7900 XTX (`gfx1100`) | **`19.03 s`** | `DiT 10.76 s` / **`12.25 GiB`** | Clean `"QWEN 2.1 TURBO"` dial engraving |
| **`Qwen-Image 2.1`** | Base + `Lightning 4-step` LoRA `1024×1024` | 7900 XTX (`gfx1100`) | **`14.54 s`** | `DiT 5.91 s` / **`12.25 GiB`** | Online LoRA merge + crisp ink-wash crane |
| **`Qwen-Image 2.1`** | Turbo `--ref` Edit `1024×1024`, 8 steps, `CFG=1.0` | 7900 XTX (`gfx1100`) | **`29.92 s`** | `DiT 21.1 s` / **`14.29 GiB`** | Preserved watch gears &amp; engraving on stone surface |
| **`Qwen-Image 2.1`** | Turbo `2048×2048` (`4.2 MP`), 8 steps, **Tiled VAE** | 7900 XTX (`gfx1100`) | `145.99 s` | `VAE 1.07 s` / **`11.49 GiB`** | Seamless 512/64 feathered tiling, zero seams |
| **`Krea 2`** | Turbo `1024×1024`, 8 steps (`Qwen3-VL 4B BF16`) | R9700 (`gfx1201`) | **`24.50 s`** | `DiT 17.5 s` / `VAE 0.25 s` | 35mm film grain &amp; coastal portrait lighting |
| **`Krea 2`** | Turbo `1024×1024`, 8 steps (`Qwen3-VL 4B INT8`) | 7900 XTX (`gfx1100`) | **`23.18 s`** | `DiT 18.2 s` / **`15.77 GiB`** | Consistent cross-GPU portrait &amp; lantern detail |
| **`Krea 2`** | Turbo + `RetroAnime` LoRA (`:0.8`), `1024×1024` | R9700 (`gfx1201`) | `33.63 s` | `LoRA + DiT 24.4 s` | Authentic 1990s cel-shaded anime keyframe |
| **`Krea 2`** | Turbo + `SoftWatercolor` LoRA (`:0.8`), `1024×1024` | 7900 XTX (`gfx1100`) | `30.57 s` | `LoRA + DiT 25.4 s` / `15.77 GiB` | Clean wet-on-wet botanical watercolor |
| **`Krea 2`** | Turbo `2048×1152` (`2.4 MP`), 8 steps, **Tiled VAE** | R9700 (`gfx1201`) | `80.39 s` | **`VAE 0.72 s`** | Zero-seam 2K Kyoto autumn pavilion |
| **`Ideogram 4.6-dev`** | `1024×1024`, 12 steps (`INT8` + `Flux.2` VAE) | 7900 XTX (`gfx1100`) | `50.24 s` | `DiT 41.2 s` / **`12.68 GiB`** | Exact Bauhaus poster typography (`"TELA 0.5.21"`) |
| **`MiniMax-H3-Image`** | `1024×1024`, 6 steps (`INT8`, regression check) | R9700 (`gfx1201`) | **`9.22 s`** | `DiT 2.7 s` / `20.48 GiB` | Zero regression on existing H3-Image path |

<p align="center">
  <img src="docs/assets/rocm/v0521_qwen21_dual_gpu.jpg" alt="tela-rocm v0.5.21 Qwen-Image 2.1 Dual-GPU Showcase: Base, Turbo, Lightning LoRA, --ref Edit, and 2K Tiled VAE" width="100%"><br/>
  <sub><b>`Qwen-Image 2.1` on AMD R9700 &amp; 7900 XTX (`v0.5.21`, `PF_DELTA = 0`):</b> Base 40-step (`"拉面 TELA 2.1"`), Turbo 8-step (`"QWEN 2.1 TURBO"`), 4-step Lightning LoRA, Base/Turbo `--ref` edits, and 2048×2048 tiled VAE (`11.49 GiB`).</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0521_krea2_ideogram4_dual_gpu.jpg" alt="tela-rocm v0.5.21 Krea 2, Ideogram 4.6-dev, and MiniMax-H3-Image Dual-GPU Showcase" width="100%"><br/>
  <sub><b>`Krea 2`, `Ideogram 4.6-dev` &amp; `MiniMax-H3-Image` (`v0.5.21`, `PF_DELTA = 0`):</b> Cross-GPU Krea 2 Turbo, RetroAnime &amp; SoftWatercolor LoRAs, 2048×1152 tiled VAE, Ideogram 4.6-dev (`"TELA 0.5.21"`), and H3-Image regression check.</sub>
</p>

#### 0b. Native Zero-Shuffle `v_wmma` Image Attention (`attn_d128` & `attn_d256`) Fixed-Seed A/B (`PF_DELTA = 0`)

Replacing the CUDA-emulated `mma.cuh` shuffle paths in `attn_d128.cu` and `attn_d256.cu` with native zero-shuffle RDNA 3/3.5/4 `v_wmma` kernels (`TELA_ROCM_ATTN128_LEGACY=1` / `TELA_ROCM_ATTN256_LEGACY=1` available for A/B toggle; verified `cos = 0.999997–0.999998`, `mean_err = 3.17e-5` vs FP32 reference across GQA/batch/causal-prefix shapes) yields **2.01×–5.61× DiT speedup** on both GPUs:

| GPU (Arch) | Engine &amp; Workload (`seed=42`, `INT8`) | Legacy DiT / Total | **Native `v_wmma` DiT / Total** | **DiT Speedup** | Fixed-Seed Parity / VRAM |
|---|---|---:|---:|---:|---|
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `1024×1024`, 10 steps (`CFG=1`) | `14.86 s` / `24.38 s` | **`4.67 s`** / **`12.31 s`** | **`3.18×`** (`−68.6%`) | `PSNR = 30.69 dB` / `12.91 GiB` |
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `--ref` Edit `1024×1024`, 10 steps | `26.21 s` / `36.40 s` | **`6.19 s`** / **`15.10 s`** | **`4.23×`** (`−76.4%`) | **`PSNR = 44.53 dB`** (`MAD 0.91`) / `14.92 GiB` |
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `2048×2048`, 10 steps (`CFG=1`) | `192.20 s` / `201.03 s` | **`34.23 s`** / `65.80 s`* | **`5.61×`** (`−82.2%`) | **`PSNR = 42.34 dB`** (`MAD 1.13`) / `12.16 GiB` |
| **R9700** (`gfx1201`) | `Krea 2 Turbo` `1024×1024`, 8 steps | `17.31 s` / `24.53 s` | **`6.65 s`** / **`11.80 s`** | **`2.60×`** (`−61.6%`) | `peak_vram = 16.43 GiB` *(fixed)* |
| **R9700** (`gfx1201`) | `Krea 2 Turbo` `2048×1152`, 8 steps | `70.36 s` / `77.45 s` | **`17.53 s`** / **`25.40 s`** | **`4.01×`** (`−75.1%`) | `3.05×` total / `18.22 GiB` |
| **7900 XTX** (`gfx1100`) | `Qwen-Image 2.1 Turbo` `1024×1024`, 8 steps | `11.68 s` / `18.76 s` | **`5.81 s`** / **`12.65 s`** | **`2.01×`** (`−50.3%`) | `1.48×` total / `12.31 GiB` |
| **7900 XTX** (`gfx1100`) | `Qwen-Image 2.1 Turbo` `2048×2048`, 8 steps | `130.05 s` / `146.26 s` | **`36.30 s`** / **`52.53 s`** | **`3.58×`** (`−72.1%`) | **`PSNR = 38.37 dB`** (`MAD 1.11`) / `11.55 GiB` |
| **7900 XTX** (`gfx1100`) | `Ideogram 4.6-dev` `1024×1024`, 12 steps | `43.44 s` / `49.28 s` | **`13.37 s`** / **`17.91 s`** | **`3.25×`** (`−69.2%`) | **`PSNR = 41.64 dB`** (`MAD 0.146`) / `12.70 GiB` |

<sub>*In the `R9700` `2048×2048` native run, text-encoder cold disk read spiked (`enc=27.50 s`, `vae=2.68 s`); excluding disk I/O jitter, DiT alone dropped by `157.97 s` (`5.61×`).</sub>

#### 1. Kernel ELF Audit (`v_wmma` Instructions, LDS & Register Spills)

| Kernel Object | Arch | Path / Variant | `v_wmma` Count | LDS Bytes (`< 64 KB`) | VGPRs | Before (Emulated/Scalar) Spills / Scratch | After (Native WMMA) Spills / Scratch | Spill Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `attn_d128.cu.o` | `gfx1201` | Native `Br=128, Bc=64` (`Q` in regs) | `64` (`2` shfl) | `16,384 B` | `254` | `45` / `184 B` (`1,186` shfl) | **`0` / `0 B`** | **`−100%`** |
| `attn_d128.cu.o` | `gfx1100` | Native `Br=128, Bc=64` (`Q` in LDS) | `64` | `49,152 B` | `254` | `45` / `184 B` (`1,186` shfl) | **`0` / `0 B`** | **`−100%`** |
| `attn_d256.cu.o` | `gfx1201` | Native `Br=64, Bc=32` (`FP32` acc) | `64` (`2` shfl) | `49,152 B` | `256` | `153` / `584 B` | **`28` / `116 B`** | **`−81.7%`** |
| `attn_d256.cu.o` | `gfx1100` | Native `Br=64, Bc=32` (`FP32` acc) | `64` | `49,152 B` | `256` | `159` / `620 B` | **`13` / `56 B`** | **`−91.8%`** |
| `w4a8_swiglu.cu.o` | `gfx1201` | Fused SwiGLU-Quant (`kBM=64`) | `548` | `49,408 B` | `251–252` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_swiglu.cu.o` | `gfx1100` | Fused SwiGLU-Quant (`kBM=64`) | `548` | `49,408 B` | `237–238` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | Hot (`rank=32/0`, `n=15`) | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | **`80` / `324 B`** | **`−93.9%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | Generic (`rank!=32`, `n=15`) | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | `82` / `332 B` | `−93.8%` |
| `w4a8_gemm.cu.o` | `gfx1100` | Hot (`rank=32/0`, `n=15`) | `1,360` | `40,960 B` | `256` | — | **`80–81` / `324 B`** | — |
| `w4a8_gemm.cu.o` | `gfx1100` | Generic (`rank!=32`, `n=15`) | `1,360` | `40,960 B` | `256` | — | `87–95` / `328–336 B` | — |
| `int4_swiglu.cu.o` / `int4_gemm.cu.o` | Dual | `kBM_SQ256=64` / `st[1]` | Native | `49,280 B` / `49,920 B` | — | `> 64 KB` *(failed)* | Fits `< 64 KB` LDS | Fixed |

#### 2. Core L0 GPU Unit Test Suite (10/10 PASS on R9700, 9/9 PASS on 7900 XTX, `PF_DELTA = 0`)

| Unit Test Target | Scope | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | Key Verified Assertions |
|---|---|---:|---:|---|
| `test_core_heap` | HIP virtual memory park/restore | **PASS** (`12.83 s`) | **PASS** (`12.60 s`) | `before=0`, `streaming=134,234,112 B`, `restored=0` |
| `test_h3_latent_upscaler` | `v0.5.20` SelfLift 3D upscaler ops | **PASS** (`1.86 s`) | **PASS** (`2.37 s`) | `slab_1` VRAM budget + `disk_streaming` tier + `conv3d_bf16` parity (`cos ≥ 0.9999`) |
| `test_relayvsr_ops` | `v0.5.20` RelayVSR ×2/×4 ops | **PASS** (`0.10 s`) | **PASS** (`0.18 s`) | `bicubic x4 lat6 24×24 → 96×96` matches host oracle |
| `test_seedvr2_ops` | `conv3d_bf16` all paths + Window RoPE | **PASS** (`< 1 s`) | *(dual-arch built)* | `c_in=12`, `nearest_up_2x`, `residual==out`, tail-pad & causal `stride_t=2` vs FP64 oracle (`max_abs < 0.03`) |
| `test_kernels_w4a4_c` | Shared library `libtela_w4a4.so` C API | **PASS** (`0.05 s`) | **PASS** (`0.03 s`) | `$ORIGIN` RUNPATH + C ABI verified |
| `test_kernels_linear_int4` | 21 INT4 GEMM & SwiGLU tests | **PASS** (`0.52 s`) | **PASS** (`0.42 s`) | `multiply_swiglu_quantize g=256 fc2_y_rel=0.000e+00` |
| `test_kernels_linear_calibrate_int4` | INT4 calibration & guards | **PASS** (`0.38 s`) | **PASS** (`1.20 s`) | `h3_width_5376_and_guards ok` |
| `test_kernels_linear_w4a8` | 25 W4A8 GEMM & SwiGLU tests | **PASS** (`1.11 s`) | **PASS** (`1.02 s`) | `W4A8 rel_l2=0.11635` (`1.42×` lower than W4A4), `q_diffs=0` |
| `test_kernels_linear_int8` | Full 12 model shapes + bit-lock | **PASS** (`5.48 s`) | **PASS** (`5.49 s`) | `fc2 m=4096 ratio=1.0000`, `ours vs floor = 2.16e-05` |
| `test_kernels_attn_reblock_large` | 40K–280K reblock + 220K Spark FP64 | **PASS** (`12.36 s`) | **PASS** (`13.40 s`) | `0 differing indices` (40K/280K); Spark `rel_l2`: **`1.803e-03`** (`gfx1201`), **`5.133e-03`** (`gfx1100`, down **11.8×** from `6.079e-02`, bar `2.5e-2`); centered cov `1.690e-03` |

#### 3. `H3-Image` `1344×768` (`0.98 MP`) — `INT8` vs. `W4A8 DiT` vs. Full `W4A8` (`dit=w4a8 + text=w4a8`)

Identical prompts, `seed=20262101`, `--lora none --image-vae auto`, 24 total runs (cold + warm per case). All 24 runs recorded **`PF_DELTA = 0`** and bit-exact cold/warm determinism (**`PSNR = inf dB`, `SSIM = 1.0000`, `max_abs = 0.0`**).

| GPU (Arch) | Task | Quant (`dit / text`) | `v0.5.19` DiT | `v0.5.20` DiT | Speedup vs `v0.5.19` | Cold Text Enc | Warm Total | Peak VRAM | `heap_parks` | PSNR / SSIM vs `INT8` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **R9700** (`gfx1201`) | T2I | `int8 / int8` | `1.90 s` | `1.94 s` | — | `5.58 s` | `2.47 s` | `23.0 GiB` | `0` | baseline |
| **R9700** (`gfx1201`) | T2I | `w4a8 / int8` | `36.62 s` *(black!)* | **`3.21 s`** | **11.4×** *(fixed)* | `5.58 s` | `3.83 s` | **`14.1 GiB`** (`−8.9 GiB`) | `0` | `22.92 dB / 0.8291` |
| **R9700** (`gfx1201`) | T2I | `w4a8 / w4a8` | — | **`3.17 s`** | — | **`2.44 s`** (`2.29×`) | **`3.70 s`** | **`14.1 GiB`** (`−8.9 GiB`) | `0` | `23.03 dB / 0.8367` |
| **R9700** (`gfx1201`) | 3-Ref | `int8 / int8` | `6.91 s` | `6.87 s` | — | `6.92 s` | `8.45 s` | `24.2 GiB` | `0` | baseline |
| **R9700** (`gfx1201`) | 3-Ref | `w4a8 / int8` | `129.36 s` | **`11.41 s`** | **11.3×** | `6.92 s` | `13.05 s` | **`14.3 GiB`** (`−9.9 GiB`) | `0` | `18.40 dB / 0.7244` |
| **R9700** (`gfx1201`) | 3-Ref | `w4a8 / w4a8` | — | **`11.43 s`** | — | **`4.31 s`** (`1.61×`) | `13.04 s` | **`14.4 GiB`** (`−9.8 GiB`) | `0` | `18.91 dB / 0.7464` |
| **7900 XTX** (`gfx1100`) | T2I | `int8 / int8` | `3.07 s` | `3.09 s` | — | `4.45 s` | `3.82 s` | `22.4 GiB` | `1` | baseline |
| **7900 XTX** (`gfx1100`) | T2I | `w4a8 / int8` | `30.42 s` | **`3.78 s`** | **8.0×** | `4.45 s` | `4.18 s` | **`13.4 GiB`** (`−9.0 GiB`) | **`0`** | `23.03 dB / 0.8504` |
| **7900 XTX** (`gfx1100`) | T2I | `w4a8 / w4a8` | — | **`3.91 s`** | — | **`2.55 s`** (`1.75×`) | `5.02 s` | **`13.5 GiB`** (`−8.9 GiB`) | **`0`** | `22.69 dB / 0.8267` |
| **7900 XTX** (`gfx1100`) | 3-Ref | `int8 / int8` | `11.41 s` | `11.37 s` | — | `6.79 s` | `13.23 s` | `23.0 GiB` | `1` | baseline |
| **7900 XTX** (`gfx1100`) | 3-Ref | `w4a8 / int8` | `108.39 s` | **`14.41 s`** | **7.5×** | `6.79 s` | `15.79 s` | **`13.6 GiB`** (`−9.4 GiB`) | **`0`** | `23.22 dB / 0.8336` |
| **7900 XTX** (`gfx1100`) | 3-Ref | `w4a8 / w4a8` | — | **`14.30 s`** | — | **`4.06 s`** (`1.67×`) | `15.63 s` | **`13.8 GiB`** (`−9.2 GiB`) | **`0`** | `24.25 dB / 0.8278` |

<p align="center">
  <img src="docs/assets/rocm/w4a8_t2i_dual_gpu.jpg" alt="R9700 vs 7900 XTX H3-Image T2I: INT8 vs W4A8 DiT vs Full W4A8" width="100%"><br/>
  <sub><b>H3-Image T2I (`1344×768`, same seed):</b> Top row R9700 (`gfx1201`), bottom row 7900 XTX (`gfx1100`); Left-to-right: `INT8`, `W4A8 DiT`, Full `W4A8` (`dit+text`).</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/w4a8_3ref_dual_gpu.jpg" alt="R9700 vs 7900 XTX H3-Image 3-Reference: INT8 vs W4A8 DiT vs Full W4A8" width="100%"><br/>
  <sub><b>H3-Image 3-Reference (`1344×768`, same seed):</b> Top row R9700 (`gfx1201`), bottom row 7900 XTX (`gfx1100`); `~9.4–9.9 GiB` VRAM saved with preserved subject &amp; lighting fidelity.</sub>
</p>

#### 4. Video, Spark Sparse Attention, RelayVSR ×2 & SelfLift 3D (`PF_DELTA = 0`)

| Workload | Exact Configuration (`dit=int8, text=w4a8`) | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | Verification Notes |
|---|---|---|---|---|
| **FL2VA Video (Dense)** | `864×480`, `124f` (5.2 s @ 24 fps), 4 steps | **`42.6 s`** (DiT `32.6 s`, VAE `5.6 s`, `23.3 GiB`) | **`58.1 s`** (DiT `46.8 s`, VAE `7.6 s`, `21.9 GiB`) | Video + Audio muxed cleanly |
| **FL2VA Video (Spark)** | `1024×576`, `124f` (5.2 s), 4 steps, `--spark on --spark-topk 0.25` (1 dense step) | **`50.3 s`** (DiT `36.7 s`, FP8-PV, `23.7 GiB`) | **`76.1 s`** (DiT `58.3 s`, INT8-PV + `qkv_chunk=2048`, `21.8 GiB`) | Cross-arch keyframe **`PSNR = 27.26 dB`** |
| **Ref2VA + Chained RelayVSR ×2** | `768×448 → 1536×896`, `73f`, 4 steps + `RelayVSR ×2` | `19.0 s` + **`12.6 s`** (DiT `4.65 s` + FlashVAE `7.98 s`) | `27.9 s` + **`11.4 s`** (DiT `5.28 s` + FlashVAE `6.14 s`) | Auto `release_vram` deloaded base model cleanly |
| **SelfLift 3D Latent Upscaler** | `512×320 → 1024×640`, `73f`, `3+1` steps (`v0.5.20`) | **`40.8 s`** (DiT `10.8 s` + 3D `20.2 s` + VAE `6.1 s`, `23.7 GiB`) | *(L0 unit test PASS)* | Clean 2× 3D latent refinement, zero grid artifacts |

<p align="center">
  <img src="docs/assets/rocm/spark_cross_arch_dual_gpu.jpg" alt="Spark Sparse Attention Cross-Architecture Parity: R9700 FP8-PV vs 7900 XTX INT8-PV" width="100%"><br/>
  <sub><b>Spark Sparse Attention (`1024×576`, `124f`, `top-k 25%`):</b> R9700 hardware FP8-PV (left) vs. 7900 XTX per-tile INT8-PV (right) — cross-architecture end-to-end keyframe <b>PSNR = 27.26 dB</b>.</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/video_upscaler_dual_gpu.jpg" alt="Dual-GPU Video, Chained RelayVSR 2x, and SelfLift 3D Keyframes" width="100%"><br/>
  <sub><b>Multimodal Video &amp; Upscaler Keyframes:</b> Left `FL2VA 864×480 124f`, center `Ref2VA + Chained RelayVSR ×2 (1536×896)`, top-right `v0.5.20 SelfLift 3D (1024×640)`.</sub>
</p>

#### 5. Persistent `tela serve` Full `W4A8` 7-Round Soak Test (No Memory Leak, `PF_DELTA = 0`)

Launched `tela serve` with Full `W4A8` (`dit=w4a8`, `text=w4a8`, `lora=none`, `image-vae=auto`) on loopback and sent 7 consecutive mixed HTTP requests covering dynamic resolution switching, multipart 2-reference editing, determinism re-check, `/free` VRAM reclamation, and post-`/free` hot reload:

| Step / Round | Endpoint &amp; Workload | R9700 Time / VRAM | 7900 XTX Time / VRAM | Check |
|---|---|---:|---:|---|
| Server Ready | `GET /readyz`, `GET /health` (`abi_version=5`) | Ready / `12,951 MiB` | Ready / `12,354 MiB` | `ok=true` |
| Round 1 | `POST /v1/images/generations` (`1344×768`, `seed=101`) | `5.56 s` / `14,205 MiB` | `6.12 s` / `13,549 MiB` | HTTP 200 |
| Round 2 | `POST /v1/images/generations` (`1024×1024`, `seed=102`) | `5.06 s` / `14,279 MiB` | `5.86 s` / `13,604 MiB` | HTTP 200 |
| Round 3 | `POST /v1/images/generations` (`768×1344`, `seed=103`) | `5.08 s` / `14,367 MiB` | `5.87 s` / `13,702 MiB` | HTTP 200 |
| Round 4 | `POST /v1/images/edits` (multipart 2-ref, `1344×768`, `seed=104`) | `40.16 s` / `14,688 MiB` | `46.43 s` / `14,091 MiB` | HTTP 200 |
| Round 5 | `POST /v1/images/generations` (`1344×768`, `seed=105`) | `5.07 s` / `14,754 MiB` | `6.04 s` / `14,123 MiB` | HTTP 200 |
| Round 6 | `POST /v1/images/generations` (`1344×768`, `seed=101` repeat) | **`3.25 s`** / `14,820 MiB` | **`4.04 s`** / `14,155 MiB` | **`max_abs = 0.0` vs R1** |
| Memory Reclaim | `POST /free` | `2.26 s` → **`2,592 MiB`** (`−12.2 GiB`) | `2.21 s` → **`1,927 MiB`** (`−12.2 GiB`) | `ok=true` |
| Round 7 | `POST /v1/images/generations` (post-`/free` hot reload, `seed=101`) | `12.06 s` / `14,907 MiB` | `12.05 s` / `14,210 MiB` | **`max_abs = 0.0` vs R1** |
| After Shutdown | Clean `SIGTERM` exit | **`1,477 MiB`** *(exact idle)* | **`852 MiB`** *(exact idle)* | **`0` leak, `PF_DELTA=0`** |

<p align="center">
  <img src="docs/assets/rocm/serve_soak_dual_gpu.jpg" alt="tela serve Full W4A8 Multi-Resolution and Multi-Reference Soak Outputs" width="100%"><br/>
  <sub><b>Persistent `tela serve` Full `W4A8` Soak Outputs:</b> Rounds 1–4 across `1344×768`, `1024×1024`, `768×1344`, and 2-ref `/v1/images/edits` on R9700 (top) &amp; 7900 XTX (bottom).</sub>
</p>

#### 6. ROCm `conv3d_bf16` Optimization (`SeedVR2` / `RelayVSR` / `SelfLift 3D`, R9700, `PF_DELTA = 0`)

On ROCm, the CUDA implicit-GEMM 3D convolution previously relied on emulated 64×`__shfl` matrix repack per `v_wmma`, stalling `SeedVR2` EMA-VAE. Replacing it with L3-resident vectorized `im2col + rocBLAS BF16→FP32` (`col ≤ 36 MiB`, `acc ≤ 16 MiB`; set `TELA_ROCM_CONV3D_IMPLICIT=1` to compare against the legacy path) yields massive speedups with near-identical pixel fidelity:

| Workload (`AMD Radeon AI PRO R9700`, `gfx1201`) | Before (Implicit Emul.) | After (L3 `im2col + rocBLAS`) | Speedup | Peak VRAM | Fixed-Seed Parity (`seed=42`) |
|---|---:|---:|---:|---:|---|
| **`SeedVR2 7B-sharp` 1f** (`960×544 → 1920×1088`) | `27.21 s` (`enc 7.83 / dit 3.24 / vae 16.14`) | **`5.11 s`** (`enc 0.97 / dit 3.17 / vae 0.96`) | **5.32×** *(VAE **16.8×**)* | `10.88 GiB` | **`PSNR = 51.68 dB`** (`97.79% ≤ 1`) |
| **`SeedVR2 7B-sharp` 5f** (`960×544×5 → 1920×1088×5`) | `295.35 s` (`enc 79.96 / dit 4.45 / vae 210.57`) | **`12.42 s`** (`enc 2.48 / dit 4.45 / vae 5.15`) | **23.8×** *(VAE **40.9×**)* | `12.11 GiB` | `PF_DELTA = 0` |
| **`SeedVR2 7B-sharp` 56f** (`960×544×56 → 1920×1088×56`) | `> 20 min` *(impractical)* | **`119.63 s`** (`enc 22.01 / dit 39.16 / vae 57.07`) | **> 10×** *(now practical)* | `27.57 GiB` | `crop1to1_lap = 53.54`, `PF_DELTA = 0` |
| **`SeedVR2 7B` 56f** (`960×544×56 → 1920×1088×56`) | `> 20 min` *(impractical)* | **`121.20 s`** (`enc 22.30 / dit 40.26 / vae 57.22`) | **> 10×** | `27.57 GiB` | `crop1to1_lap = 56.24`, `PF_DELTA = 0` |
| **`SeedVR2 7B-sharp` 1f `--vram-budget 3gb`** | — | **`8.96 s`** (`streamed 33/36`, `enc 1.76 / vae 1.06`) | — | **`4.32 GiB`** | `PSNR = 47.60 dB` vs auto VRAM |
| **`SelfLift 3D` 3D-Conv stage** (`672×384 → 1344×768`, `56f`) | `24.10 s` *(3D-Conv stage)* | **`11.88 s`** *(3D-Conv stage)* | **2.03×** | `26.33 GiB` | `PF_DELTA = 0` |
| **`RelayVSR ×4` 56f** (`960×544 → 3840×2176` 4K) | `66.17 s` (`dit 19.63 / vae 41.78`) | **`60.30 s`** (`dit 17.60 / vae 38.67`) | **1.10×** | `8.53 GiB` | 1f **`PSNR = 49.86 dB`** |
| **`RelayVSR ×2` 56f** (`960×544 → 1920×1088`) | `17.95 s` (`dit 6.48 / vae 10.03`) | **`16.31 s`** (`dit 6.32 / vae 8.78`) | **1.10×** | `7.65 GiB` | 1f **`PSNR = 51.80 dB`**; `3gb`: `24.85 s` |

#### 7. `v0.5.20` Advanced Features & Practical Pitfalls Verified on R9700 (`PF_DELTA = 0`)

All 7 workflows below were verified end-to-end on `R9700 (gfx1201)` using the 8-step fused Ref2VA INT8 checkpoint (`768×448`, `56f`/`73f`, `PF_DELTA = 0`):

| Feature / Pitfall | Measured R9700 Metrics | Practical Guidance & Verified Takeaway |
|---|---|---|
| **1. `--dial` 15 KB Steering Vectors (`:hold`)** | Zero VRAM delta (`25.27 → 25.20 GiB`), zero DiT overhead (`15.66 → 15.56 s`). Static-pose baseline `motion = 6.24` → `h3_motion:2.0` **`13.30 (+113.3%)`** → `h3_dramatic_light:2.0:hold + h3_motion:2.0` **`14.13 (+126.6%)`**. | Orthogonal `:hold` stacks dramatic lighting + motion cleanly. **Pitfall:** `h3_ink_wash` is **T2V-only** (photorealistic `--ref` locks out ink style even at `3.5–6.0`); on T2V, `+2.0`/`+3.5` brings ink-wash rice-paper aesthetics and `-2.0` flips cleanly to 3D cel-shaded anime. |
| **2. `--ref :max` & `--ref :prompt`** | `:max` boosts face-crop Laplacian **`+16.6%`** (`237.6 → 277.0`) and full-frame **`+20.1%`** (`185.3 → 222.6`, `34.5 s`, same `25.27 GiB`). `:prompt` skips VAE & DiT ref rows (`sheet_ms −18.7%..−25.8%`, total `−16.4%..−17.1%`). | **Pitfall:** `Qwen3-VL 32B` still reads `:prompt` semantics closely — avoid phrasing *"re-render into `<Picture 2>`"* (can trigger a mid-clip transition to `<Picture 2>`). Use texture-only style refs with *"inspired by `<Picture 2>`"* to transfer Dunhuang mural brushwork without identity drift. |
| **3. `--audio <wav>:0.4s-2.4s` Partial Lock** | Full lock (`44.78 s`): `0–0.4 s` `-97.7 dBFS`, `2.4–3.0 s` `-95.6 dBFS` *(dead silence)*. Span lock (`39.45 s`, `25.20 GiB`): dialogue locked bit-tight (**`corr = 1.0000`**), head/tail filled naturally to **`-25.1 / -34.2 dBFS`**. | Units are mandatory (`s` or `ms`, e.g. `:0.4s-2.4s` or `:400ms-2400ms`). Eliminates silent splice gaps cleanly. |
| **4. `--controlnet` Union 2.0 (8-step Ref2VA)** | `55.60 s` (`enc 18.35 s` incl. `controlnet 17.57 s`, `DiT 28.85 s`, `29.48 GiB`, `+4.21 GiB`). Against same-action prompt baseline: Canny Edge `IoU` **`0.088 → 0.142 (1.61×)`**, `F1` **`0.160 → 0.252 (1.58×)`**. | 8-step Ref2VA natively accepts `ControlNet Union 2.0 pruned INT8` (`10 blocks`), faithfully tracking old-video Canny silhouettes while swapping character (`:max`) and mural style (`:prompt`). |
| **5. `--ref-tokens codec` vs `pcrg:0.70:0.40`** | `codec_gazer` is `off` in default builds (`--ref-tokens codec` exits cleanly in `0.20 s`). On single-video ref, `pcrg:0.70:0.40` cuts DiT **`35.3 s → 26.1 s` (−26.1%)** and total **`60.95 s → 50.71 s` (−16.8%)** at identical `25.55 GiB`. | Reliable training-free acceleration for single-video Ref2VA; slightly softer (`Laplacian 86.7 → 78.5`) while preserving identity and motion. |
| **6. `RelayVSR ×4` Draft Rescue vs `540p→4K`** | `540p → 4K` (`60.3 s`, `8.53 GiB`) spreads pixels thin at 1:1 (`face lap = 7.78`, soft close-up). **`272p → 1088p` (`56f`) takes only `15.75 s` (`7.64 GiB`)**; **`288p` H3 draft (`23.25 s`) + `RelayVSR ×4` (`17.67 s`) = `40.9 s` total** to `1152p`. | Don't use `×4` to chase 1:1 4K from 540p (use `SeedVR2 7B-sharp` or `RelayVSR ×2` for 1080p). `RelayVSR ×4` shines at rescuing fast `272p/288p` drafts to crisp 1080p (note: H3 generation requires multiples of 32 → draft at `480×288`). |
| **7. `SelfLift` Fork Step & `3D-Conv` Tradeoff** | 8-step cold-night → golden-sunset fork: baseline `R−B = −31.4`; **Step 2 fork** succeeds (**`R−B = +14.7`**, `+46.1`); **Step 4 fork** stays cold (`R−B = −14.1`). `3D-Conv` `384p→768p` saves `~13–15%` time (even more after `conv3d_bf16` 2× speedup) but softens facial pores/hair vs native `1344×768`. | Fork by step 2 for major lighting/mood changes. On 32 GB cards, render final 768p hero shots natively when maximum micro-sharpness matters. |

<p align="center">
  <img src="docs/assets/rocm/v0520_upscaler_1to1_r9700.jpg" alt="1:1 Face Crop Comparison: RelayVSR x4 4K vs RelayVSR x2 vs SeedVR2 7B vs SeedVR2 7B-sharp" width="100%"><br/>
  <sub><b>1:1 Pixel Face Crops (`540p` source, R9700):</b> Left-to-right: `540p→4K RelayVSR ×4` (soft at 1:1 4K), `RelayVSR ×2`, `SeedVR2 7B`, `SeedVR2 7B-sharp` (cleanest skin/lashes; now `5.11 s`/frame &amp; `119.6 s`/56f after `conv3d_bf16` ROCm optimization).</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_draft_rescue_x4_r9700.jpg" alt="RelayVSR x4 Draft Rescue: 288p/272p Bicubic vs RelayVSR x4 1080p" width="100%"><br/>
  <sub><b>`RelayVSR ×4` Draft Rescue (`56f` in `15.8–17.7 s`, R9700):</b> Native `288p` draft &amp; `272p` source bicubic-upscaled vs. `RelayVSR ×4` reconstructing crisp pupils, lashes, and hair strands at `1088p/1152p`.</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_controlnet_union2_r9700.jpg" alt="ControlNet Union 2.0 + :prompt Dunhuang Mural Style Transfer on 8-step Ref2VA" width="100%"><br/>
  <sub><b>`ControlNet Union 2.0` + `--ref :prompt` (`768×448`, `56f`, R9700):</b> Top Canny guide, middle without ControlNet (`IoU=0.088`), bottom with ControlNet Union 2.0 (`IoU=0.142`, `1.61×`) — locks old-video motion while swapping character (`:max`) and transferring Dunhuang mural style (`:prompt`) with zero identity drift.</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_dial_inkwash_r9700.jpg" alt="15 KB --dial h3_ink_wash T2V Comparison on R9700" width="100%"><br/>
  <sub><b>`--dial` 15 KB Steering Vector (`h3_ink_wash`, T2V, `0` extra VRAM, R9700):</b> Top baseline, middle `+2.0` (ink-wash atmosphere), bottom `-2.0` (3D cel-shaded anime flip).</sub>
</p>

### Known Limitations & Scope

- **No Blackwell `NVFP4` / `NVFP4A8` / `attn=fp4`:** AMD RDNA 3/4 lack NVIDIA `sm_120` native micro-scaled FP4 Tensor Cores; use `INT8` or `W4A8` (`MiniMax-H3-INT4`) instead.
- **No CUDA `attn=fp8` dispatch flag:** On ROCm, `gfx1201` automatically uses hardware FP8 `v_wmma` inside its native Spark `PV` kernel, while `gfx1100` uses per-tile full-range `INT8` `v_wmma`.
- **HIP Graph capture:** `--cuda-graph` defaults to `off` for MiniMax-H3 video pipelines on ROCm builds, while all 4 native image families (`Qwen-Image 2.1`, `Krea 2`, `Ideogram 4.6-dev`, `MiniMax-H3-Image`) run cleanly with HIP Graph capture enabled on both RDNA 3 and RDNA 4.
- **`codec_gazer` optional static lib:** Disabled by default (`codec_gazer=off`); for single-video Ref2VA token reduction, use training-free `--ref-tokens pcrg:0.70:0.40` (verified `−26.1%` DiT time on R9700).

---

<a id="简体中文"></a>

## 简体中文

> [!NOTE]
> **社区移植与许可说明：** `tela-rocm` 是基于上游 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) **`v0.5.23`** 的独立社区 AMD ROCm / HIP 移植版本，并在此基础上原生扩展了 `Qwen-Image 2.1` 与 `Krea 2` 两套图像推理引擎、零 NCCL `MiniMax-H3 DiT TP=2` 双卡协同、`PrefixStream` 零 NFE 防烧糊以及 `Tela-Bridge` 40 Hz 潜空间续接。本仓库完整沿用上游 **[BUSL-1.1](LICENSE)** 开源商业许可协议（个人、学术、评估以及营收/融资低于 100 万美元的商业使用免费；商业授权与第三方声明见 [ENTERPRISE.md](ENTERPRISE.md) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)）。本仓库仅面向 Linux + AMD ROCm 源码构建，已移除上游 Windows / NVIDIA CUDA 安装脚本与 CI/Release 工作流。

### 本次 ROCm `v0.6.1` 移植核心特性

- **`v0.6.1-rocm` 核心更新：同步合并上游 `v0.6.1` 全特性（`LiteCa`、`TaoMate-RefVSR`、统一显存账本、`ControlNet` 流式环与多线程分词器）：**
  - **完整同步上游 `v0.5.24–v0.6.1`（58 项提交）：** 接入 **`LiteCa`** 步间缓存（多步视频提速 `1.7×–1.8×`）、原生 **`TaoMate-RefVSR`** 2K 视频超分、无损潜空间续拍 `--extend` 与多段 `tela decode`、`--prefix-noise-aug`、`--spectral speed` 与频域振铃/音频蜂鸣修复、**ControlNet 环形流式加载**、`Ideogram 4.6` 原生局部重绘/图生图/`DiffDiffusion`、`O(1)` 内存流式 `FrameSink`、`tela serve` 多镜头 `/v1/videos` 与空闲卸载、多线程 `EncodePool` 分词器 + 零外部依赖 `utf8proc`、`tela pull <recipe>`，以及统一 `core/capacity` 显存账本（并保留 Windows ROCm DXGI `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` 预算约束与跳过 `nvidia-smi` 警告修复）。
  - **完整保留全部 `tela-rocm` 自研扩展与 RDNA 3/4 底核：** 保留 `gfx1201;gfx1200;gfx1100` 三架构默认编译、`Qwen-Image 2.1` 与 `Krea 2`、`MiniMax-H3 DiT TP=2`、`PrefixStream` / `Tela-Bridge`、原生 RDNA 3/4 INT8 WMMA（含全 FP32 多路 `SwiGLU-Quant` 分支融合）以及 `W4A8` / `INT4` / `D=64` / `D=128` / `D=256` 原生硬件 `v_wmma` 核。
  - **`R9700 (gfx1201)` 真卡全绿验收：** 三架构 fatbin 核验通过，**15/15** 项核心 CPU / GPU 单测全绿（含 `INT8` `bit-lock 7fd7eec7a5b27e28` 与 `n_br=1..4` 多分支、`W4A8`、`INT4 g=256`、`Flash`、`Fuzz`、`Qwen-Image 2.1`、`Krea 2`、`Ideogram 4.6`），全程 `PF_DELTA = 0`。

- **`v0.5.23-rocm.1` 核心更新：新增 `RX 9060 XT (gfx1200)` 默认支持、Windows DXGI 显存预算与 RDNA 3/4 底核升级：**
  - **开箱支持 `gfx1200`（RDNA 4 / RX 9060 XT 16 GB）：** 默认 `TELA_ROCM_ARCHS` 扩充为 `"gfx1201;gfx1200;gfx1100"`，全仓编译期宏与运行时架构守卫补齐 `gfx1200`，彻底解决 RX 9060 XT 上 `device kernel image is invalid` 问题。
  - **Windows ROCm 构建与运行体验修复：** 补充 Windows HIP SDK 7.2 + Clang/MSVC 构建支持（`native/CMakeLists.txt` 与 `scripts/build_rocm_win.ps1`）；在 `vram.cpp` 接入动态加载 `dxgi.dll` 的 `IDXGIAdapter3::QueryVideoMemoryInfo` 本地显存预算查询，防止 16 GB 显卡在 WDDM 下自动预算溢出到共享系统内存；在 `check.cpp` 的 `TELA_ROCM` 分支跳过 `nvidia-smi` 调用，彻底消除 `CreateProcessW failed` 警告。
  - **RDNA 4 / RDNA 3 注意力与原生 INT8 WMMA 算子升级：** 引入原生双代 RDNA INT8 WMMA 矩阵乘 / 门控 / Dual-SwiGLU 核（`int8_rocm_wmma.cuh`，严格保持 `bit-lock 7fd7eec7a5b27e28` 逐位一致并保留 `TELA_ROCM_INT8_WMMA=0` 回退开关）、向量化 `blas_rocm_bias.cu`，以及 `dense.cu` / `chunked.cu` / `spark/*` / `video_vae_attn.cu` / `dit_tp2.cu` 注意力与流式优化（含 `gfx12` BF16 注意力核 `TELA_ATTN_BF16`）。已在 `R9700 (gfx1201)` 上完成三架构 fatbin 核验、13 项核心真卡单测全绿与 `PF_DELTA = 0` 验收。

- **`v0.5.23-rocm` 核心新增：频域加速、原生 3.26× 视频解码核、双卡 `TP=2` 与防烧糊续接（全程 `PF_DELTA = 0`）：**
  - **同步上游 `v0.5.23` 全特性：** 完整适配模型无关的 **频域加速（Spectral Tracing，`--spectral on`）**、原生 **BT.709** MP4 色彩标签直出、可选原生 **FP16** 视频解码（`--quant vae-video-dec=fp16`）以及 `tela serve` 按请求动态切换 LoRA。
  - **自研 RDNA 4 / RDNA 3 原生零重排 `D=64` 视频解码注意力核（`flash.cu` + 解码器 L3 分块 + `SwiGLU` 融合量化）：**
    - 彻底替换 `ViT3DDecoder` 原先每小块 40 次洗牌的兼容模拟路径，编写零溢栈原生 `v_wmma` 解码核（`attend_d64_rocm_kernel`，同时支持 BF16 与 FP16；保留 `TELA_ROCM_FLASH64_LEGACY=1` 回退开关），叠加解码器小权重 24 MiB L3 驻留分块与激活量化融合（峰值显存直省 `440 MiB`）。
    - 单层解码注意力在 `R9700 (gfx1201)` 上提速 **`10.4×`**（`43.25 ms → 4.15 ms`，BF16）/ **`11.8×`**（`3.60 ms`，FP16），在 `7900 XTX (gfx1100)` 上提速 **`6.6×–7.9×`**。
    - **各自独立单卡 1080p（`1088×1920`，`158` 帧 / 6.58 秒，`--spectral on`）实测：** 单张 32 GB `R9700` 收尾解码从 **`107.3 s → 32.9 s`**（**`3.26×`**），整片从 **`751.4 s → 294.9 s`**（**`2.55×`**），峰值显存 **`27.37 GiB`**，同种子逐帧对拍 **`SSIM = 0.9884 / PSNR = 43.92 dB`**（原生 FP16 解码亦从 `125.1 s → 52.6 s`、提速 **`2.38×`**）；单张 24 GB `7900 XTX` 配 `--vram-budget 16gb` 整片从 **`999.0 s → 481.1 s`**（**`2.08×`**，峰值 `22.53 GiB`）。
  - **零 NCCL 双卡 `MiniMax-H3 DiT TP=2`（`TELA_TP=2`）：**
    - 引入 `sdma_q8_overlap` 异步 INT8 激活重叠传输、纯 GPU 旗标同步、双卡 HIP Graph（`TELA_TP_GRAPH`）与锁页并行权重加载（支持 `TELA_TP_DEVICES` / `TELA_TP_MODE` / `TELA_TP_PROFILE`）。
    - **双张 32 GB `R9700` 并联（`TP=2`）实测：** `2K` DiT 提速 **`1.78×`**、`736p` DiT 提速 **`1.75×`**，暴露通信降低 **`-86.8%`**，主卡峰值显存直降 **`-31.3%–37.3%`**（`PF_DELTA = 0`）。
  - **长片零 NFE 防烧糊与 40 Hz 潜空间无缝续接（吸收 `PrefixStream` & `Tela-Bridge`）：**
    - 原生集成防烧糊三件套（`--spectral-clamp`、`--join-match`、`--context-hf-damp`）与 40 Hz 潜空间接力续拍（`--prefix-latent`、`--prefix-frames`、`--history-frames`、`--spectral-ref-latent`、`--decode-latent`、`--shots-overlap`）。

- **双代 AMD RDNA 3 / RDNA 4 原生支持四大图像引擎家族（全程开启 HIP Graph、`PF_DELTA = 0`）：**
  - **`Qwen-Image 2.1`（`tela_qwen_image21`，社区扩展）：** 原生 60 层 MMDiT（`INT8 ConvRot` / `BF16`），自动识别标准基座（40 步 CFG 或挂载 4 步 `Lightning` LoRA）与官方 `Turbo`（8 步固定 `ManualSigmas`），完整支持多图 `--ref` 参考编辑（`Qwen3-VL 8B` + `WanVAE2_2` 64 通道 16× RGBA，真实权重编解码回环 **`PSNR = 50.77 dB`**），超过 `2.5 MP` 自动启用 512/64 羽化分块 VAE（7900 XTX 跑 `2048×2048` 峰值仅 `11.49 GiB`）。
  - **`Krea 2`（`tela_krea2`，社区扩展）：** 原生 8 步 Flow-Matching DiT（`INT8 ConvRot`）+ `Qwen3-VL 4B`（`BF16`/`INT8`）+ `WanVAE 2.1` 16 通道 8× RGB（回环 **`PSNR = 51.37 dB`**，`2048×1152` 分块 VAE 仅 `0.72 s`），支持运行时在线合并 `RetroAnime`、`SoftWatercolor` 等多路 LoRA。
  - **`Ideogram 4.6-dev`（同步上游 `v0.5.21`）：** 12 步 Flow-Matching DiT + `Qwen3-VL 8B` + `Flux.2` VAE + 动态分辨率 `Ideogram4Scheduler`（7900 XTX 峰值 `12.68 GiB`）。
  - **`MiniMax-H3-Image`：** 完整 `INT8` / `W4A8` 文生图、0–3 图参考融合、蒙版局部重绘与 `RelayVSR ×2` 静图超分（R9700 回归实测 `9.22 s`）。
  - **共享图像基础层（`tela_image_common`）：** 统一 `d=128` 原生 RDNA 3/3.5/4 `v_wmma` Flash Attention（`attn_d128.cu`，支持 MHA/GQA/批处理/块因果/双段 KV）与双模式 `WanImageVae`（`qwen21_wan22` / `wan21_16ch`），并在 `registry.cpp` 完成自动权重识别及 `native/presets/` 开箱预设。
  - **图像注意力原生零重排 `v_wmma` 重构（`attn_d128.cu` & `attn_d256.cu`）与外卡兼容修复：**
    - `attn_d128_rocm_kernel`（`Qwen-Image 2.1` & `Krea 2`，`Br=128, Bc=64`、KV 软件流水预取、零存储体冲突在线 V 转置）：`gfx1201` 跨道洗牌由 `1,186` 条骤降至 `2` 条，双代架构 **`gfx1201` 与 `gfx1100` 均达成 `0` 溢栈 / `0 B` 私有栈（`254 VGPR`）**，实测 DiT 提速 **`2.01×–5.61×`**（`R9700` `Qwen-Image 2.1` `2048×2048`：`192.20 s → 34.23 s`、**`5.61×`**、`PSNR = 42.34 dB`；`--ref` 编辑：`26.21 s → 6.19 s`、**`4.23×`**、`PSNR = 44.53 dB`；`Krea 2` `2048×1152`：`70.36 s → 17.53 s`、**`4.01×`**；`7900 XTX` `Qwen-Image 2.1` `2048×2048`：`130.05 s → 36.30 s`、**`3.58×`**、`PSNR = 38.37 dB`）。
    - `attn_d256_rocm_f16_kernel`（`Ideogram 4.6-dev`，`Br=64, Bc=32`、全 FP32 累加、零冲突 V 转置）：溢栈由 `153–159` 次（`584–620 B`）大降 `81.7%–91.8%` 至 `13–28` 次（`56–116 B`），`7900 XTX` 12 步 DiT 提速 **`3.25×`**（`43.44 s → 13.37 s`，全流程 `49.28 s → 17.91 s`，`PSNR = 41.64 dB`，`MAD = 0.146`）。
    - 全仓 20 处 RDNA 3 硬件 `v_wmma` 宏守卫及 `profile.cpp`（`cc == 115`）补齐 **RDNA 3.5（`gfx1150`–`gfx1153`，如 Strix Halo）** 放行，并修复 `vram.cpp` 在 `TELA_ROCM` 下跳过 `libcuda.so.1` 探测，恢复 ROCm 独立显卡与统一内存 APU 的真实 `peak_vram` 统计。

- **双代 AMD RDNA 3 / RDNA 4 原生硬件 `v_wmma` 算子（`gfx1100` & `gfx1201`）：**
  - 零 Python 依赖的 C++20 / HIP 单二进制引擎，兼容层位于 `native/compat/rocm/`。
  - **硬件 `v_wmma` 重构 `W4A8`（`HSVDQuant` + `Hadamard-GPTQ` + 融合 `SwiGLU-Quant`）**，专为 AMD 64 KB LDS 深度定制（`kBM=64`、单缓冲零中转 `SmemMainT`，`w4a8_gemm` 总 LDS `40,960 B`，`w4a8_swiglu` 总 LDS `49,408 B`）：
    - `w4a8_swiglu.cu.o`：双代均生成 `548` 条硬件 `v_wmma` 指令，溢栈由 `475 次 / 1,552 B` 降至 **`0 spill / 0 B`**（`gfx1201`: `251–252 VGPR`，`gfx1100`: `237–238 VGPR`）。
    - `w4a8_gemm.cu.o`：双代均生成 `1,360` 条硬件 `v_wmma` 指令，`rank=32/0` 热路径溢栈下降 **93.9%**（`1,314 次 / 3,632 B → 80 次 / 324 B`）。
    - 端到端 `W4A8` DiT 推理相对标量回退提速 **7.5×–11.4×**，峰值显存直降 **8.9–9.9 GiB（约 −40%）**，彻底解决 `R9700` 文生图全黑问题，并让 24 GB `7900 XTX` 彻底告别 `heap_parks` 显存停泊换页。
  - **双代 Dense 与 Spark-H3 稀疏注意力深度调优：**
    - `gfx1201`（RDNA 4）：`Spark` `PV` 阶段直接调用硬件 `v_wmma_f32_16x16x16_fp8_fp8` 并叠加 64-WMMA 延迟隐藏。
    - `gfx1100`（RDNA 3）：`Spark` `INT8 PV` 改为每块 `tile_max` 满量程 `[0, 255]` 量化 + `+0.5f` 无偏四舍五入 + `v_sad_u8` 分子分母同口径对齐，`>200K` 长序列精度误差降低 **11.8×**（`6.079e-02 → 5.133e-03`），124 帧实机视频跨架构关键帧 **`PSNR = 27.26 dB`**。
    - `reblock.cu` 启用 `-ffp-contract=off`，消除 Clang HIP FMA 收缩在 SMEM 与 Global 路径间的边界漂移（`280,037` 行 `0` 索引差异）。
  - **完整跟进上游 `v0.5.20` 能力：** `SelfLift` 3D 潜空间两阶段超分（`--latent-upscaler`）、`RelayVSR ×2/×4` 与 `SeedVR2 7B/7B-sharp`（`--upscaler`）、`--dial` 引导向量（`:hold`）、`--ref :max`/`:prompt`、`--audio` 局部对白锁、`ControlNet Union 2.0`（`--controlnet`）、`--ref-tokens pcrg`、中心化协方差重分块、`core_heap` 虚拟显存按需释放/热恢复，以及 OpenAI 兼容持久化服务 `tela serve`。
  - **ROCm `conv3d_bf16` 三维卷积重构（L3 驻留分块向量化 `im2col + rocBLAS BF16→FP32`）：**
    - 将原 CUDA 隐式矩阵乘在 ROCm 下的 64 次 `__shfl` 重排路径替换为 `uint4`/`uint2` 向量化分块 `im2col + rocBLAS`（`col ≤ 36 MiB`、`acc ≤ 16 MiB`，热驻留 RDNA 4 `64 MiB` L3 缓存达到 `108–131 TFLOPs`），支持多帧合批、相同源帧复用、空帧跳过、`residual == out` 原地融合及低显存动态限幅（`--vram-budget 3gb` 实测通过）。
    - **`SeedVR2 7B-sharp`（`540p → 1080p`）：** 5 帧 `EMA-VAE` 编码提速 **`32.2×`**（`79.96 s → 2.48 s`）、解码提速 **`40.9×`**（`210.57 s → 5.15 s`）、端到端提速 **`23.8×`**（`295.35 s → 12.42 s`，同种子对拍 **`PSNR = 51.68 dB`**）；完整 **56 帧 1080p** 从超 20 分钟不可用降至 **`119.63 s`**。
    - **`SelfLift 3D` 潜空间放大（`672×384 → 1344×768`, `56f`）：** 3D-Conv 阶段提速 **`2.03×`**（`24.10 s → 11.88 s`）；**`RelayVSR ×4` 4K（`56f`）** 从 `66.17 s` 降至 `60.30 s`。

### 硬件支持与工具链要求

| GPU 架构 | 已实机验证型号 | 状态 | 验证范围 |
|---|---|---|---|
| **RDNA 4 (`gfx1201`)** | AMD Radeon AI PRO R9700 (32 GB) | **全栈验证通过** | 全部 L0 + `Qwen-Image 2.1` + `Krea 2` + `Ideogram 4.6-dev` 单测、`INT8`、`W4A8`、全栈 `W4A8`、`FL2VA`、`Ref2VA`、`Spark`、`RelayVSR ×2/×4`、`SeedVR2 7B/7B-sharp`、`SelfLift 3D`、`--dial`、`--controlnet`、`--audio` 局部锁、`tela serve` |
| **RDNA 3 (`gfx1100`)** | AMD Radeon RX 7900 XTX (24 GB) | **全栈验证通过** | 全部核心 L0 + `Qwen-Image 2.1` + `Krea 2` + `Ideogram 4.6-dev` 单测、`INT8`、`W4A8`、全栈 `W4A8`、`FL2VA`、`Ref2VA`、`Spark`、`RelayVSR ×2`、`tela serve` |
| **RDNA 4 (`gfx1200`)** | AMD Radeon RX 9060 XT (16 GB) | **社区实机验证（Windows 11 / HIP SDK 7.2）** | 已纳入默认构建目标（`gfx1201;gfx1200;gfx1100`），`INT8` / `W4A8` 自检全绿、`DXGI` 显存预算、`MiniMax-H3 Ref2VA` 端到端出片 |
| **RDNA 3 / 3.5 同族** (`gfx1101`, `gfx1102`, `gfx1150`–`gfx1153`) | — | 理论支持（未实机验证） | 已接入同代硬件 `v_wmma` 守卫与统一内存探测，构建时调整 `-DTELA_ROCM_ARCHS` |
| **CDNA (MI250/MI300) / RDNA 2** | — | **未验证 / 不在当前范围** | 暂未实测 |

- **操作系统：** Linux（`x86_64`，主验证平台）与 Windows 11（`x86_64`，HIP SDK 7.2 + Clang/VS 2022，配套 `scripts/build_rocm_win.ps1`，已在 RX 9060 XT 社区实测）。
- **ROCm 工具链：** `native/CMakeLists.txt` 自动探测以下两种工具链：
  - 标准 **ROCm 7.2.4**（`/opt/rocm` 或 `-DTELA_ROCM_ROOT=/opt/rocm-7.2.4`，Clang 22）
  - **ROCm 10.2 / TheRock** SDK（`-DTELA_ROCM_ROOT=<venv>/lib/python3.12/site-packages/_rocm_sdk_devel`，Clang 24）

### 一键构建与快速上手

```bash
git clone https://github.com/jaseyou/tela-rocm.git
cd tela-rocm

# 同时编译 RDNA 4 (gfx1201/gfx1200) 与 RDNA 3 (gfx1100)
cmake -S native -B build-rocm -G Ninja \
  -DTELA_ROCM=ON \
  -DTELA_ROCM_ROOT=/opt/rocm \
  -DTELA_ROCM_ARCHS="gfx1201;gfx1200;gfx1100" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-rocm --target tela -j "$(nproc)"
```

全栈 `W4A8` 文生图与常驻服务示例（需提前下载 [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)）：

```bash
# 多卡机器建议清理 ROCR_VISIBLE_DEVICES，仅用 HIP_VISIBLE_DEVICES 指定目标卡
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
export COMFYUI_MODELS=/path/to/ComfyUI/models

# 1. 全栈 W4A8 文生图（峰值仅 ~13.5–14.1 GiB，1344x768 约 3.2–3.9s DiT）
./build-rocm/tela render \
  --checkpoint /path/to/minimax-h3-image-int4.safetensors --quant dit=w4a8 \
  --text-encoder /path/to/qwen3vl_32b_minimax_h3_int4.safetensors --quant text=w4a8 \
  --lora none --image-vae auto --size 1344x768 --seed 42 \
  --prompt "Cinematic 35mm film still, misty bamboo forest at dawn, volumetric light" \
  -o out.png

# 2. 启动 OpenAI 兼容常驻 HTTP 服务（含 /v1/images/generations、/v1/images/edits、/free）
./build-rocm/tela serve --listen 127.0.0.1:8080 \
  --checkpoint /path/to/minimax-h3-image-int4.safetensors --quant dit=w4a8 \
  --text-encoder /path/to/qwen3vl_32b_minimax_h3_int4.safetensors --quant text=w4a8 \
  --lora none --image-vae auto

# 3. Qwen-Image 2.1 Turbo 8 步直出（支持 --ref 多图参考编辑与 4 步 Lightning LoRA）
./build-rocm/tela render \
  --checkpoint qwen_image_2.1_turbo_int8_convrot.safetensors \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --vae qwen_image_2.1_vae_bf16.safetensors \
  --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 \
  --prompt 'Macro studio photo of an antique brass pocket watch engraved "QWEN 2.1 TURBO"' \
  -o qwen21_turbo.png

# 4. Krea 2 Turbo 8 步（可选挂载 RetroAnime / SoftWatercolor LoRA）
./build-rocm/tela render \
  --checkpoint krea2_turbo_int8_convrot.safetensors \
  --text-encoder qwen3vl_4b_int8_convrot.safetensors \
  --vae qwen_image_vae.safetensors \
  --lora krea2_retroanime.safetensors:0.8 \
  --width 1024 --height 1024 --steps 8 --cfg 1.0 --seed 42 \
  --prompt "1990s cel-shaded anime twilight overlook, girl standing beside red scooter" \
  -o krea2_anime.png

# 5. Ideogram 4.6-dev 12 步直出（英文与数字排版）
./build-rocm/tela render \
  --checkpoint ideogram46_dev_int8_convrot.safetensors \
  --text-encoder qwen3vl_8b_int8_convrot.safetensors \
  --vae flux2-vae.safetensors \
  --width 1024 --height 1024 --steps 12 --seed 42 \
  --prompt 'Minimalist Bauhaus poster on cream textured paper with bold text "TELA 0.5.21"' \
  -o ideogram46.png
# 6. MiniMax-H3 1080p 6.6 秒有声视频（v0.5.23 频域加速 + 3.26× 原生解码核）
#    单张 32 GB R9700 约 295 秒 / 27.37 GiB；单张 24 GB 7900 XTX 请加 --vram-budget 16gb（约 481 秒 / 22.53 GiB）
./build-rocm/tela render \
  --checkpoint minimax_h3_fused_refdelta_r1024_turbo8_mystic07_antiburn02_int8_convrot.safetensors \
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  --prompt @prompt.txt \
  --sampler euler --steps 8 --shift 12/3 --cfg 1.0 --seed 42 \
  --width 1088 --height 1920 --frames 158 \
  --spark on --spectral on --audio generate \
  --quant vae-video-enc=fp16 --quant vae-video-dec=int8:bf16 \
  -o out_1080p.mp4

# 7. 双卡 MiniMax-H3 DiT TP=2（零 NCCL，需双卡 + 纯 INT8 剪枝权重）
HIP_VISIBLE_DEVICES=0,1 TELA_TP=2 ./build-rocm/tela render \
  --checkpoint minimax_h3_singularity_int8.safetensors \
  --text-encoder qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  --prompt @prompt.txt --width 1920 --height 1088 --frames 125 --spark on --audio generate \
  -o out_tp2.mp4
```

> [!WARNING]
> **避坑提示：`W4A8` 权重格式不互通 & 官方 INT4 包需单独补视频 VAE**
> - `tela` 的 `--quant dit=w4a8` 与 `--quant text=w4a8` 仅支持官方 **`HSVDQuant` + `Hadamard-GPTQ`** 格式（权重内含 `qweight` / `wscales` / `lora_down` / `lora_up` / `smooth` 五组张量，位于 [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)）。社区常见的 ComfyUI 单 `weight_scale` 格式 `*_w4a8.safetensors` 与之不兼容。
> - 官方 `MiniMax-H3-INT4` 仓库**不包含视频 VAE**；跑 MiniMax-H3 视频时需另从 `Comfy-Org/MiniMax-H3` 的 `vae/` 单独下载 `minimax_h3_video_vae_int8_convrot.safetensors` 放入 `$TELA_MODELS/vae/` 或 `$COMFYUI_MODELS/vae/`。

> [!TIP]
> **MiniMax-H3 视频提速、24 GB 跑 1080p 与 15 秒高分避坑提示：**
> - **24 GB 显卡（`7900 XTX`）跑 1080p（`1088×1920` × `158f`）：** 请显式指定 `--vram-budget 16gb`（24 层常驻显存、26 层边算边流式搬运，峰值稳压在 `22.53 GiB` 零报错）；不指定预算时默认策略会试图将 50 层全塞进显存，可能在分配 1080p 渲染工作区时触发显存不足。
> - `--spark-warmup` 默认值为 `0.2`（8 步时会按 `ceil(8×0.2) = 2` 强制跑满 **2 步全稠密**）。若在 8 步下追求速度或对标 0 预热稀疏基线，请显式指定 `--spark-warmup 0.125 --spark-topk 0.20`（1 步稠密 + 7 步稀疏）或 `--spark-warmup 0.0`。
> - 跑 **15 秒（`362f`）1080p / 2K** 视频建议使用原生滑窗（如 32 GB R9700 用 `--window-frames 49 --window-overlap 9 --window-blend pin`，24 GB 7900 XTX 用 `--window-frames 125 --window-overlap 25 --vram-budget 17gb`），避开单窗 362 帧的 $O(N^2)$ 显存墙与长尾耗时：实测单卡 32 GB R9700 可直接跑通 **`2560×1440 / 362f`（`3.69 MP`）且峰值仅 `24.58 GiB`**（`50/50` 全常驻），24 GB 7900 XTX 跑 `1920×1088 / 362f` 峰值仅 `20.99 GiB`。

---

### 双代 AMD 显卡完整实测结果（`v0.5.23`）

以下全部数据均在 Linux `x86_64` 环境下于 **AMD Radeon AI PRO R9700（`gfx1201`，32 GB，ROCm 10.2 / Clang 24）** 与 **AMD Radeon RX 7900 XTX（`gfx1100`，24 GB，ROCm 7.2.4 / Clang 22 及 ROCm 10.2）** 实机测得。除明确标注 **双张 `R9700` 并联（`TP=2`）** 的条目外，其余全部为**各自独立单卡实测**，所有轮次 `dmesg` GPU 页错增量均为 **`PF_DELTA = 0`**。

#### 0a. `v0.5.23` 频域加速、原生 3.26× 视频解码核与双卡 `TP=2` 实测（`PF_DELTA = 0`）

- **各自独立单卡 1080p（`1088×1920`，`158` 帧 / 6.58 秒，8 步采样，`--spark on --audio generate`，固定种子 `42`）：**

| 显卡（独立单卡） | 频域加速 | 视频解码模式 | 核心生成（DiT） | 收尾解码（VAE） | 整片总耗时 | 相对基线 | 峰值显存 |
|---|---|---|---:|---:|---:|---:|---:|
| 32 GB R9700（旧解码核） | 关闭 | INT8 | `643.5 s` | `107.5 s` | `751.4 s` | `1.00×` | `27.78 GiB` |
| 32 GB R9700（旧解码核） | 开启 | INT8 | `261.0 s` | `107.3 s` | `368.8 s` | `2.04×` | `27.81 GiB` |
| **32 GB R9700（`v0.5.23-rocm`）** | **开启** | **INT8** | `261.4 s` | **`32.9 s`** | **`294.9 s`** | **`2.55×`** | **`27.37 GiB`** |
| 32 GB R9700（旧解码核） | 开启 | 原生 FP16 | `262.4 s` | `125.1 s` | `388.2 s` | `1.94×` | `27.87 GiB` |
| **32 GB R9700（`v0.5.23-rocm`）** | **开启** | **原生 FP16** | `262.9 s` | **`52.6 s`** | **`316.1 s`** | **`2.38×`** | `27.87 GiB` |
| 24 GB 7900 XTX（16 GB 预算） | 关闭 | INT8 | `933.7 s` | `63.5 s` | `999.0 s` | `1.00×` | `22.49 GiB` |
| **24 GB 7900 XTX（16 GB 预算）** | **开启** | **INT8** | `415.7 s` | `63.5 s` | **`481.1 s`** | **`2.08×`** | `22.53 GiB` |

- **双张 32 GB `R9700` 并联 `MiniMax-H3 DiT TP=2`（`TELA_TP=2`，`PF_DELTA = 0`）：** `2K`（`2560×1440`）DiT 提速 **`1.78×`**，`736p` DiT 提速 **`1.75×`**，暴露通信下降 **`-86.8%`**，主卡峰值显存下降 **`-31.3%–37.3%`**。

#### 0. `v0.5.21` 四大原生图像引擎双卡实测（全程 HIP Graph 开启，`PF_DELTA = 0`）

- **单元与真实权重回环测试（双卡 100% PASS）：** `engine_registry`、`ideogram4_cpu`、`qwen_image21_cpu`、`krea2_cpu`、`test_ideogram4_dit_and_graph`、`test_qwen_image21_gpu`、`test_krea2_gpu` 全绿；真实权重编解码回环：`WanVAE2_2` 64 通道 **`PSNR = 50.77 dB`**（R9700）/ **`50.78 dB`**（7900 XTX），`WanVAE 2.1` 16 通道 **`PSNR = 51.37 dB`**（R9700）/ **`51.36 dB`**（7900 XTX）。

| 图像引擎家族 | 测试配置与场景 | 测试显卡（架构） | 总耗时 | 阶段拆分 / 峰值显存 | 实拍核验结论（`PF_DELTA = 0`） |
|---|---|---|---:|---:|---|
| **`Qwen-Image 2.1`** | Base `1024×1024`, 40 步, `CFG=4.0`（`INT8`） | R9700 (`gfx1201`) | `130.44 s` | DiT `117.7 s` / VAE `0.45 s` | 中英双语灯箱文字锐利（`"拉面 TELA 2.1"`） |
| **`Qwen-Image 2.1`** | Base `--ref` 参考编辑 `1024×1024`, 28 步, `CFG=4.0` | R9700 (`gfx1201`) | `160.95 s` | TE `5.2 s` / DiT `147.0 s` | 精准重打雪夜光影，原招牌与建筑结构完整保留 |
| **`Qwen-Image 2.1`** | Turbo `1024×1024`, 8 步, `CFG=1.0`（`INT8`） | 7900 XTX (`gfx1100`) | **`19.03 s`** | DiT `10.76 s` / **`12.25 GiB`** | 怀表表盘 `"QWEN 2.1 TURBO"` 铭文清晰无错字 |
| **`Qwen-Image 2.1`** | Base + `Lightning 4 步` LoRA `1024×1024` | 7900 XTX (`gfx1100`) | **`14.54 s`** | DiT `5.91 s` / **`12.25 GiB`** | 在线 LoRA 融合 + 水墨丹顶鹤构图完整 |
| **`Qwen-Image 2.1`** | Turbo `--ref` 参考编辑 `1024×1024`, 8 步, `CFG=1.0` | 7900 XTX (`gfx1100`) | **`29.92 s`** | DiT `21.1 s` / **`14.29 GiB`** | 完整保留怀表齿轮与刻字并自然置入火山岩场景 |
| **`Qwen-Image 2.1`** | Turbo `2048×2048`（`4.2 MP`）, 8 步, **分块 VAE** | 7900 XTX (`gfx1100`) | `145.99 s` | VAE `1.07 s` / **`11.49 GiB`** | 512/64 羽化分块解码，400 万像素零拼接缝 |
| **`Krea 2`** | Turbo `1024×1024`, 8 步（`Qwen3-VL 4B BF16`） | R9700 (`gfx1201`) | **`24.50 s`** | DiT `17.5 s` / VAE `0.25 s` | 35mm 胶片人像质感与自然海岸光影 |
| **`Krea 2`** | Turbo `1024×1024`, 8 步（`Qwen3-VL 4B INT8`） | 7900 XTX (`gfx1100`) | **`23.18 s`** | DiT `18.2 s` / **`15.77 GiB`** | 跨卡同种子人像与提灯细节高度一致 |
| **`Krea 2`** | Turbo + `RetroAnime` LoRA（`:0.8`）, `1024×1024` | R9700 (`gfx1201`) | `33.63 s` | LoRA + DiT `24.4 s` | 90 年代手绘赛璐璐动漫风完整呈现 |
| **`Krea 2`** | Turbo + `SoftWatercolor` LoRA（`:0.8`）, `1024×1024` | 7900 XTX (`gfx1100`) | `30.57 s` | LoRA + DiT `25.4 s` / `15.77 GiB` | 柔和湿画法水彩绘本笔触干净自然 |
| **`Krea 2`** | Turbo `2048×1152`（`2.4 MP`）, 8 步, **分块 VAE** | R9700 (`gfx1201`) | `80.39 s` | **`VAE 0.72 s`** | 2K 京都红叶亭台，分块零接缝 |
| **`Ideogram 4.6-dev`** | `1024×1024`, 12 步（`INT8` + `Flux.2` VAE） | 7900 XTX (`gfx1100`) | `50.24 s` | DiT `41.2 s` / **`12.68 GiB`** | 包豪斯海报 `"TELA 0.5.21"` 排版准确无畸变 |
| **`MiniMax-H3-Image`** | `1024×1024`, 6 步（`INT8`, 回归复核） | R9700 (`gfx1201`) | **`9.22 s`** | DiT `2.7 s` / `20.48 GiB` | 既有 H3-Image 管线零退化 |

<p align="center">
  <img src="docs/assets/rocm/v0521_qwen21_dual_gpu.jpg" alt="tela-rocm v0.5.21 Qwen-Image 2.1 双卡实拍合集" width="100%"><br/>
  <sub><b>`Qwen-Image 2.1` 双卡实拍合集（`v0.5.21`，`PF_DELTA = 0`）：</b>标准 40 步（`"拉面 TELA 2.1"`）、Turbo 8 步（`"QWEN 2.1 TURBO"`）、4 步 Lightning LoRA、Base/Turbo `--ref` 参考编辑与 `2048×2048` 分块 VAE（`11.49 GiB`）。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0521_krea2_ideogram4_dual_gpu.jpg" alt="tela-rocm v0.5.21 Krea 2、Ideogram 4.6-dev 与 H3-Image 双卡实拍合集" width="100%"><br/>
  <sub><b>`Krea 2`、`Ideogram 4.6-dev` 与 `MiniMax-H3-Image` 双卡实拍（`v0.5.21`，`PF_DELTA = 0`）：</b>跨卡 Krea 2 Turbo、RetroAnime / SoftWatercolor LoRA、`2048×1152` 分块 VAE、Ideogram 4.6-dev 海报（`"TELA 0.5.21"`）与 H3-Image 回归。</sub>
</p>

#### 0b. 图像注意力原生零重排 `v_wmma` 核（`attn_d128` & `attn_d256`）双卡同种子提速对拍（`PF_DELTA = 0`）

将 `attn_d128.cu` 与 `attn_d256.cu` 中基于 `mma.cuh` 跨道洗牌的模拟路径替换为原生 RDNA 3/3.5/4 `v_wmma` 内核（保留 `TELA_ROCM_ATTN128_LEGACY=1` / `TELA_ROCM_ATTN256_LEGACY=1` 一键回切开关；真实生产形状对拍 FP32 黄金参考 `cos = 0.999997–0.999998`、`mean_err = 3.17e-5`），双卡三引擎 DiT 提速达 **`2.01×–5.61×`**：

| 测试显卡（架构） | 引擎与负载（`seed=42`, `INT8`） | 旧核 DiT / 总耗时 | **新原生核 DiT / 总耗时** | **DiT 提速比** | 同种子精度 / 峰值显存 |
|---|---|---:|---:|---:|---|
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `1024×1024`, 10 步 (`CFG=1`) | `14.86 s` / `24.38 s` | **`4.67 s`** / **`12.31 s`** | **`3.18×`**（`−68.6%`） | `PSNR = 30.69 dB` / `12.91 GiB` |
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `--ref` 编辑 `1024×1024`, 10 步 | `26.21 s` / `36.40 s` | **`6.19 s`** / **`15.10 s`** | **`4.23×`**（`−76.4%`） | **`PSNR = 44.53 dB`**（`MAD 0.91`）/ `14.92 GiB` |
| **R9700** (`gfx1201`) | `Qwen-Image 2.1` `2048×2048`, 10 步 (`CFG=1`) | `192.20 s` / `201.03 s` | **`34.23 s`** / `65.80 s`* | **`5.61×`**（`−82.2%`） | **`PSNR = 42.34 dB`**（`MAD 1.13`）/ `12.16 GiB` |
| **R9700** (`gfx1201`) | `Krea 2 Turbo` `1024×1024`, 8 步 | `17.31 s` / `24.53 s` | **`6.65 s`** / **`11.80 s`** | **`2.60×`**（`−61.6%`） | `peak_vram = 16.43 GiB` *（已恢复上报）* |
| **R9700** (`gfx1201`) | `Krea 2 Turbo` `2048×1152`, 8 步 | `70.36 s` / `77.45 s` | **`17.53 s`** / **`25.40 s`** | **`4.01×`**（`−75.1%`） | 全流程 `3.05×` / `18.22 GiB` |
| **7900 XTX** (`gfx1100`) | `Qwen-Image 2.1 Turbo` `1024×1024`, 8 步 | `11.68 s` / `18.76 s` | **`5.81 s`** / **`12.65 s`** | **`2.01×`**（`−50.3%`） | 全流程 `1.48×` / `12.31 GiB` |
| **7900 XTX** (`gfx1100`) | `Qwen-Image 2.1 Turbo` `2048×2048`, 8 步 | `130.05 s` / `146.26 s` | **`36.30 s`** / **`52.53 s`** | **`3.58×`**（`−72.1%`） | **`PSNR = 38.37 dB`**（`MAD 1.11`）/ `11.55 GiB` |
| **7900 XTX** (`gfx1100`) | `Ideogram 4.6-dev` `1024×1024`, 12 步 | `43.44 s` / `49.28 s` | **`13.37 s`** / **`17.91 s`** | **`3.25×`**（`−69.2%`） | **`PSNR = 41.64 dB`**（`MAD 0.146`）/ `12.70 GiB` |

<sub>*`R9700` `2048×2048` 新核轮次中文本编码器遇磁盘冷读波动（`enc=27.50 s`，`vae=2.68 s`）；单看 DiT 计算耗时直降 `157.97 s`（`5.61×`）。</sub>

#### 1. 内核 ELF 寄存器与 LDS 静态审计

| 目标文件 | 架构 | 内核路径 / 变体 | `v_wmma` 指令数 | LDS 占用（`< 64 KB`） | VGPR 数 | 重构前（模拟/标量）溢栈 / 私有栈 | 重构后（原生 WMMA）溢栈 / 私有栈 | 溢栈降幅 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `attn_d128.cu.o` | `gfx1201` | 原生 `Br=128, Bc=64`（`Q` 驻寄存器） | `64`（`2` 洗牌） | `16,384 B` | `254` | `45` / `184 B`（`1,186` 洗牌） | **`0` / `0 B`** | **`−100%`** |
| `attn_d128.cu.o` | `gfx1100` | 原生 `Br=128, Bc=64`（`Q` 驻 LDS） | `64` | `49,152 B` | `254` | `45` / `184 B`（`1,186` 洗牌） | **`0` / `0 B`** | **`−100%`** |
| `attn_d256.cu.o` | `gfx1201` | 原生 `Br=64, Bc=32`（`FP32` 累加） | `64`（`2` 洗牌） | `49,152 B` | `256` | `153` / `584 B` | **`28` / `116 B`** | **`−81.7%`** |
| `attn_d256.cu.o` | `gfx1100` | 原生 `Br=64, Bc=32`（`FP32` 累加） | `64` | `49,152 B` | `256` | `159` / `620 B` | **`13` / `56 B`** | **`−91.8%`** |
| `w4a8_swiglu.cu.o` | `gfx1201` | 融合 SwiGLU-Quant（`kBM=64`） | `548` | `49,408 B` | `251–252` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_swiglu.cu.o` | `gfx1100` | 融合 SwiGLU-Quant（`kBM=64`） | `548` | `49,408 B` | `237–238` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | 生产热路径（`rank=32/0`, `n=15`） | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | **`80` / `324 B`** | **`−93.9%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | 通用大秩路径（`rank!=32`, `n=15`） | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | `82` / `332 B` | `−93.8%` |
| `w4a8_gemm.cu.o` | `gfx1100` | 生产热路径（`rank=32/0`, `n=15`） | `1,360` | `40,960 B` | `256` | — | **`80–81` / `324 B`** | — |
| `w4a8_gemm.cu.o` | `gfx1100` | 通用大秩路径（`rank!=32`, `n=15`） | `1,360` | `40,960 B` | `256` | — | `87–95` / `328–336 B` | — |
| `int4_swiglu.cu.o` / `int4_gemm.cu.o` | 双代 | `kBM_SQ256=64` / `st[1]` | 原生 | `49,280 B` / `49,920 B` | — | `> 64 KB`（编译/启动失败） | `< 64 KB` 全放行 | 已修复 |

#### 2. 10 项核心 L0 GPU 单元测试逐项成绩（R9700 10/10、7900 XTX 9/9 全绿，`PF_DELTA = 0`）

| 测试目标 | 覆盖内容 | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | 关键断言实测指标 |
|---|---|---:|---:|---|
| `test_core_heap` | HIP 虚拟显存停泊与释放 | **PASS**（`12.83 s`） | **PASS**（`12.60 s`） | `before=0`, `streaming=134,234,112 B`, `restored=0` |
| `test_h3_latent_upscaler` | `v0.5.20` SelfLift 3D 算子 | **PASS**（`1.86 s`） | **PASS**（`2.37 s`） | `slab_1` 显存预算 + `disk_streaming` + `conv3d_bf16` 对拍（`cos ≥ 0.9999`） |
| `test_relayvsr_ops` | `v0.5.20` RelayVSR ×2/×4 算子 | **PASS**（`0.10 s`） | **PASS**（`0.18 s`） | `bicubic x4 lat6 24×24 → 96×96` 匹配主机参考 |
| `test_seedvr2_ops` | `conv3d_bf16` 全路径与窗口 RoPE | **PASS**（`< 1 s`） | *（双架构已编）* | `c_in=12`、`nearest_up_2x`、`residual==out`、尾补零与因果 `stride_t=2` 对拍 FP64（`max_abs < 0.03`） |
| `test_kernels_w4a4_c` | 动态库 `libtela_w4a4.so` C 接口 | **PASS**（`0.05 s`） | **PASS**（`0.03 s`） | `$ORIGIN` RUNPATH + C ABI 正常 |
| `test_kernels_linear_int4` | 21 项 INT4 GEMM & SwiGLU | **PASS**（`0.52 s`） | **PASS**（`0.42 s`） | `multiply_swiglu_quantize g=256 fc2_y_rel=0.000e+00` |
| `test_kernels_linear_calibrate_int4` | INT4 校准与越界保护 | **PASS**（`0.38 s`） | **PASS**（`1.20 s`） | `h3_width_5376_and_guards ok` |
| `test_kernels_linear_w4a8` | 25 项 W4A8 GEMM & SwiGLU | **PASS**（`1.11 s`） | **PASS**（`1.02 s`） | `W4A8 rel_l2=0.11635`（较 W4A4 误差低 `1.42×`），`q_diffs=0` |
| `test_kernels_linear_int8` | 12 组全量大模型形状 + 哈希锁 | **PASS**（`5.48 s`） | **PASS**（`5.49 s`） | `fc2 m=4096 ratio=1.0000`，`ours vs floor = 2.16e-05` |
| `test_kernels_attn_reblock_large` | 40K–280K 重分块 + 220K Spark FP64 | **PASS**（`12.36 s`） | **PASS**（`13.40 s`） | `40K/280K` `0` 索引差异；Spark 误差：**`1.803e-03`**（`gfx1201`）、**`5.133e-03`**（`gfx1100`，较修前 `6.079e-02` 降 **11.8×**，阈值 `2.5e-2`）；中心化协方差 `1.690e-03` |

#### 3. `H3-Image` `1344×768`（`0.98 MP`）24 组同口径对拍：`INT8` vs `W4A8 DiT` vs 全栈 `W4A8`

同一提示词、`seed=20262101`、`--lora none --image-vae auto`，每项冷热双轮共 24 组；全程 **`PF_DELTA = 0`**，冷热复跑确定性全部达到 **`PSNR = inf dB / SSIM = 1.0000 / max_abs = 0.0`**。

| 显卡（架构） | 场景 | 量化档（`dit / text`） | `v0.5.19` DiT | `v0.5.20` DiT | 相对 `v0.5.19` 提速 | 冷文本编码 | 热轮总耗时 | 峰值显存 | `heap_parks` | 相对 `INT8` (`PSNR / SSIM`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **R9700** (`gfx1201`) | 文生图 | `int8 / int8` | `1.90 s` | `1.94 s` | — | `5.58 s` | `2.47 s` | `23.0 GiB` | `0` | 基线 |
| **R9700** (`gfx1201`) | 文生图 | `w4a8 / int8` | `36.62 s` *（全黑）* | **`3.21 s`** | **11.4×** *（彻底修复）* | `5.58 s` | `3.83 s` | **`14.1 GiB`**（`−8.9 GiB`） | `0` | `22.92 dB / 0.8291` |
| **R9700** (`gfx1201`) | 文生图 | `w4a8 / w4a8` | — | **`3.17 s`** | — | **`2.44 s`**（`2.29×`） | **`3.70 s`** | **`14.1 GiB`**（`−8.9 GiB`） | `0` | `23.03 dB / 0.8367` |
| **R9700** (`gfx1201`) | 三图参考 | `int8 / int8` | `6.91 s` | `6.87 s` | — | `6.92 s` | `8.45 s` | `24.2 GiB` | `0` | 基线 |
| **R9700** (`gfx1201`) | 三图参考 | `w4a8 / int8` | `129.36 s` | **`11.41 s`** | **11.3×** | `6.92 s` | `13.05 s` | **`14.3 GiB`**（`−9.9 GiB`） | `0` | `18.40 dB / 0.7244` |
| **R9700** (`gfx1201`) | 三图参考 | `w4a8 / w4a8` | — | **`11.43 s`** | — | **`4.31 s`**（`1.61×`） | `13.04 s` | **`14.4 GiB`**（`−9.8 GiB`） | `0` | `18.91 dB / 0.7464` |
| **7900 XTX** (`gfx1100`) | 文生图 | `int8 / int8` | `3.07 s` | `3.09 s` | — | `4.45 s` | `3.82 s` | `22.4 GiB` | `1` | 基线 |
| **7900 XTX** (`gfx1100`) | 文生图 | `w4a8 / int8` | `30.42 s` | **`3.78 s`** | **8.0×** | `4.45 s` | `4.18 s` | **`13.4 GiB`**（`−9.0 GiB`） | **`0`** | `23.03 dB / 0.8504` |
| **7900 XTX** (`gfx1100`) | 文生图 | `w4a8 / w4a8` | — | **`3.91 s`** | — | **`2.55 s`**（`1.75×`） | `5.02 s` | **`13.5 GiB`**（`−8.9 GiB`） | **`0`** | `22.69 dB / 0.8267` |
| **7900 XTX** (`gfx1100`) | 三图参考 | `int8 / int8` | `11.41 s` | `11.37 s` | — | `6.79 s` | `13.23 s` | `23.0 GiB` | `1` | 基线 |
| **7900 XTX** (`gfx1100`) | 三图参考 | `w4a8 / int8` | `108.39 s` | **`14.41 s`** | **7.5×** | `6.79 s` | `15.79 s` | **`13.6 GiB`**（`−9.4 GiB`） | **`0`** | `23.22 dB / 0.8336` |
| **7900 XTX** (`gfx1100`) | 三图参考 | `w4a8 / w4a8` | — | **`14.30 s`** | — | **`4.06 s`**（`1.67×`） | `15.63 s` | **`13.8 GiB`**（`−9.2 GiB`） | **`0`** | `24.25 dB / 0.8278` |

<p align="center">
  <img src="docs/assets/rocm/w4a8_t2i_dual_gpu.jpg" alt="双卡文生图实拍对比：INT8 vs W4A8 DiT vs 全栈 W4A8" width="100%"><br/>
  <sub><b>文生图实拍对比（`1344×768`，同种子）：</b>上排 R9700，下排 7900 XTX；从左至右依次为 `INT8`、`W4A8 DiT`、全栈 `W4A8`（`R9700` 全黑已彻底修复）。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/w4a8_3ref_dual_gpu.jpg" alt="双卡三图参考实拍对比：INT8 vs W4A8 DiT vs 全栈 W4A8" width="100%"><br/>
  <sub><b>三图参考实拍对比（`1344×768`，同种子）：</b>全栈 `W4A8` 显存直降 `9.4–9.9 GiB`，人物与场景光影保持高一致性。</sub>
</p>

#### 4. 视频、Spark 稀疏注意力、级联 `RelayVSR ×2` 与 `SelfLift 3D` 实测（`PF_DELTA = 0`）

| 测试项目 | 参数与配置（`dit=int8, text=w4a8`） | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | 实测结论 |
|---|---|---|---|---|
| **FL2VA 视频（Dense）** | `864×480`, `124f` (5.2 s @ 24 fps), 4 步 | **`42.6 s`**（DiT `32.6 s` / VAE `5.6 s` / `23.3 GiB`） | **`58.1 s`**（DiT `46.8 s` / VAE `7.6 s` / `21.9 GiB`） | 音画同步封装正常 |
| **FL2VA 视频（Spark）** | `1024×576`, `124f` (5.2 s), 4 步, `--spark on --spark-topk 0.25`（1 步稠密预热） | **`50.3 s`**（DiT `36.7 s`, FP8-PV, `23.7 GiB`） | **`76.1 s`**（DiT `58.3 s`, INT8-PV + `qkv_chunk=2048`, `21.8 GiB`） | 跨架构端到端关键帧 **`PSNR = 27.26 dB`** |
| **Ref2VA + 级联 RelayVSR ×2** | `768×448 → 1536×896`, `73f`, 4 步 + `RelayVSR ×2` | `19.0 s` + **`12.6 s`**（DiT `4.65 s` + FlashVAE `7.98 s`） | `27.9 s` + **`11.4 s`**（DiT `5.28 s` + FlashVAE `6.14 s`） | 自动 `release_vram` 卸载基模显存无异常 |
| **SelfLift 3D 潜空间超分** | `512×320 → 1024×640`, `73f`, `3+1` 步（`v0.5.20`） | **`40.8 s`**（DiT `10.8 s` + 3D `20.2 s` + VAE `6.1 s`, `23.7 GiB`） | *（L0 单测 PASS）* | 两阶段升维清晰锐利，零网格纹 |

<p align="center">
  <img src="docs/assets/rocm/spark_cross_arch_dual_gpu.jpg" alt="Spark 稀疏注意力双卡跨架构关键帧对比" width="100%"><br/>
  <sub><b>Spark 稀疏注意力实拍对比（`1024×576`, `124f`, `top-k 25%`）：</b>左图 R9700 原生 FP8-PV，右图 7900 XTX 每块满量程 INT8-PV，跨架构关键帧 <b>PSNR = 27.26 dB</b>。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/video_upscaler_dual_gpu.jpg" alt="双卡视频与超分实拍关键帧对比" width="100%"><br/>
  <sub><b>多模态视频与超分关键帧：</b>左列 `FL2VA 864×480 124f`，中列 `Ref2VA + 级联 RelayVSR ×2 (1536×896)`，右上 `v0.5.20 SelfLift 3D (1024×640)`。</sub>
</p>

#### 5. `tela serve` 全栈 `W4A8` 持久化服务连续 7 轮压测（无显存泄漏，`PF_DELTA = 0`）

本机回环启动 `tela serve`（全栈 `dit=w4a8 + text=w4a8`, `lora=none`, `image-vae=auto`），连续发送 7 轮混合 HTTP 请求，验证多分辨率切换、双图编辑、同种子确定性、`/free` 显存释放及释放后自动热恢复：

| 阶段 / 轮次 | 接口与测试内容 | R9700 耗时 / 显存 | 7900 XTX 耗时 / 显存 | 核验状态 |
|---|---|---:|---:|---|
| 服务就绪 | `GET /readyz`, `GET /health`（`abi_version=5`） | 就绪 / `12,951 MiB` | 就绪 / `12,354 MiB` | `ok=true` |
| 第 1 轮 | `POST /v1/images/generations`（`1344×768`, `seed=101`） | `5.56 s` / `14,205 MiB` | `6.12 s` / `13,549 MiB` | HTTP 200 |
| 第 2 轮 | `POST /v1/images/generations`（`1024×1024`, `seed=102`） | `5.06 s` / `14,279 MiB` | `5.86 s` / `13,604 MiB` | HTTP 200 |
| 第 3 轮 | `POST /v1/images/generations`（`768×1344`, `seed=103`） | `5.08 s` / `14,367 MiB` | `5.87 s` / `13,702 MiB` | HTTP 200 |
| 第 4 轮 | `POST /v1/images/edits`（multipart 双图参考, `1344×768`, `seed=104`） | `40.16 s` / `14,688 MiB` | `46.43 s` / `14,091 MiB` | HTTP 200 |
| 第 5 轮 | `POST /v1/images/generations`（`1344×768`, `seed=105`） | `5.07 s` / `14,754 MiB` | `6.04 s` / `14,123 MiB` | HTTP 200 |
| 第 6 轮 | `POST /v1/images/generations`（`1344×768`, 复跑 `seed=101`） | **`3.25 s`** / `14,820 MiB` | **`4.04 s`** / `14,155 MiB` | **对比第 1 轮 `max_abs = 0.0`** |
| 显存释放 | `POST /free` | `2.26 s` → **`2,592 MiB`**（释放 `12.2 GiB`） | `2.21 s` → **`1,927 MiB`**（释放 `12.2 GiB`） | `ok=true` |
| 第 7 轮 | `POST /v1/images/generations`（`/free` 后自动热恢复, `seed=101`） | `12.06 s` / `14,907 MiB` | `12.05 s` / `14,210 MiB` | **对比第 1 轮 `max_abs = 0.0`** |
| 停服后 | 发送 `SIGTERM` 优雅退出 | **`1,477 MiB`** *（精确回落空闲基线）* | **`852 MiB`** *（精确回落空闲基线）* | **0 显存泄漏、`PF_DELTA=0`** |

<p align="center">
  <img src="docs/assets/rocm/serve_soak_dual_gpu.jpg" alt="tela serve 全栈 W4A8 连续跨分辨率与双图编辑实拍" width="100%"><br/>
  <sub><b>`tela serve` 全栈 `W4A8` 连续压测实拍：</b>第 1–4 轮（`1344×768`、`1024×1024`、`768×1344` 与双图 `/v1/images/edits`），上排 R9700、下排 7900 XTX。</sub>
</p>

#### 6. ROCm `conv3d_bf16` 三维卷积重构实测（`SeedVR2` / `RelayVSR` / `SelfLift 3D`，R9700，`PF_DELTA = 0`）

重构前 `conv3d_bf16.cu` 在 ROCm 兼容头中通过逐次 64 次 `__shfl` 模拟 CUDA 隐式矩阵乘，导致 `SeedVR2` 的纯 `BF16` 3D 卷积 `EMA-VAE` 极慢。重构为 L3 缓存驻留向量化分块 `im2col + rocBLAS BF16→FP32`（`col ≤ 36 MiB`、`acc ≤ 16 MiB`；设置 `TELA_ROCM_CONV3D_IMPLICIT=1` 可一键切回旧核对照）后，三大引擎同步受益且数值高度一致：

| 负载场景（`AMD Radeon AI PRO R9700`, `gfx1201`） | 优化前（模拟核） | 优化后（L3 `im2col + rocBLAS`） | 提速倍率 | 峰值显存 | 同种子对拍（`seed=42`） |
|---|---:|---:|---:|---:|---|
| **`SeedVR2 7B-sharp` 单帧**（`960×544 → 1920×1088`） | `27.21 s`（编 `7.83` / DiT `3.24` / 解 `16.14`） | **`5.11 s`**（编 `0.97` / DiT `3.17` / 解 `0.96`） | **5.32×** *（VAE **16.8×**）* | `10.88 GiB` | **`PSNR = 51.68 dB`**（`97.79% ≤ 1`） |
| **`SeedVR2 7B-sharp` 5 帧**（`960×544×5 → 1920×1088×5`） | `295.35 s`（编 `79.96` / DiT `4.45` / 解 `210.57`） | **`12.42 s`**（编 `2.48` / DiT `4.45` / 解 `5.15`） | **23.8×** *（VAE **40.9×**）* | `12.11 GiB` | `PF_DELTA = 0` |
| **`SeedVR2 7B-sharp` 56 帧**（`960×544×56 → 1920×1088×56`） | `> 20 分钟` *（不可用）* | **`119.63 s`**（编 `22.01` / DiT `39.16` / 解 `57.07`） | **> 10×** *（进入实用）* | `27.57 GiB` | 面部 1:1 锐度 `53.54`，`PF_DELTA = 0` |
| **`SeedVR2 7B` 56 帧**（`960×544×56 → 1920×1088×56`） | `> 20 分钟` *（不可用）* | **`121.20 s`**（编 `22.30` / DiT `40.26` / 解 `57.22`） | **> 10×** | `27.57 GiB` | 面部 1:1 锐度 `56.24`，`PF_DELTA = 0` |
| **`SeedVR2 7B-sharp` 单帧 `--vram-budget 3gb`** | — | **`8.96 s`**（流式卸载 `33/36`，编 `1.76` / 解 `1.06`） | — | **`4.32 GiB`** | 对比满显存 `PSNR = 47.60 dB` |
| **`SelfLift 3D` 3D-Conv 阶段**（`672×384 → 1344×768`, `56f`） | `24.10 s` *（纯 3D-Conv 阶段）* | **`11.88 s`** *（纯 3D-Conv 阶段）* | **2.03×** | `26.33 GiB` | `PF_DELTA = 0` |
| **`RelayVSR ×4` 56 帧**（`960×544 → 3840×2176` 4K） | `66.17 s`（DiT `19.63` / VAE `41.78`） | **`60.30 s`**（DiT `17.60` / VAE `38.67`） | **1.10×** | `8.53 GiB` | 单帧 **`PSNR = 49.86 dB`** |
| **`RelayVSR ×2` 56 帧**（`960×544 → 1920×1088`） | `17.95 s`（DiT `6.48` / VAE `10.03`） | **`16.31 s`**（DiT `6.32` / VAE `8.78`） | **1.10×** | `7.65 GiB` | 单帧 **`PSNR = 51.80 dB`**；`3gb` 耗时 `24.85 s` |

#### 7. `v0.5.20` 进阶 7 大特性与避坑实测（R9700 8 步融合 Ref2VA INT8，`PF_DELTA = 0`）

| 特性 / 避坑项 | R9700 实测指标 | 避坑建议与实证结论 |
|---|---|---|
| **1. `--dial` 15 KB 引导向量（`:hold`）** | 零显存增量（`25.27 → 25.20 GiB`）、零 DiT 开销（`15.66 → 15.56 s`）。静态木偶基线运动均值 `6.24` → `h3_motion:2.0` **`13.30 (+113.3%)`** → `h3_dramatic_light:2.0:hold + h3_motion:2.0` **`14.13 (+126.6%)`**。 | `:hold` 可稳定正交叠加硬光与大幅动作。**避坑：** `h3_ink_wash` 仅在纯文生视频（T2V）生效（挂写实参考图时风格被母卡锁死）；T2V 下 `+2.0`/`+3.5` 出宣纸水墨留白、`-2.0` 反向切 3D 动漫 CG 风。 |
| **2. `--ref :max` 与 `--ref :prompt`** | `:max` 面部裁切锐度 **`+16.6%`**（`237.6 → 277.0`）、全图 **`+20.1%`**（`185.3 → 222.6`，`34.5 s`，显存持平）。`:prompt` 严格跳过 VAE 与 DiT 参考行（`sheet_ms −18.7%..−25.8%`，总耗时省 `16.4%..17.1%`）。 | **避坑：** `Qwen3-VL 32B` 仍会高保真读取 `:prompt` 图语义，提示词切忌写「严格重绘成 `<Picture 2>`」（易触发画面切走）；应选无大头像的纯纹理风格图配「受 `<Picture 2>` 笔触启发」，即可只染岩彩画风、人物 100% 零串脸。 |
| **3. `--audio <wav>:0.4s-2.4s` 局部对白锁** | 全锁（`44.78 s`）首尾死寂 `-97.7 / -95.6 dBFS`；局部锁（`39.45 s`, `25.20 GiB`）中段逐样钉死（**相关系数 `1.0000`**），首尾自动补全推门与风声至 **`-25.1 / -34.2 dBFS`**。 | 时间区间必须带显式单位（`s` 或 `ms`，如 `:0.4s-2.4s`），波形肉眼核验无拼接断层。 |
| **4. `--controlnet` Union 2.0 换壳重生** | `55.60 s`（控制网编码 `17.57 s` + DiT `28.85 s`，`29.48 GiB`，`+4.21 GiB`）。对照同动作提示词无控制网基线：Canny 边缘 `IoU` **`0.088 → 0.142 (1.61×)`**、`F1` **`0.160 → 0.252 (1.58×)`**。 | 8 步 Ref2VA 原生兼容 `ControlNet Union 2.0 pruned INT8`（10 块），可严丝合缝贴合旧片动作轮廓并同步换人物（`:max`）+ 敦煌壁画画风（`:prompt`）。 |
| **5. `--ref-tokens codec` 缺库与 `pcrg`** | 默认构建 `codec_gazer=off`（`--ref-tokens codec` `0.20 s` 清晰报错）。单视频参考改用 `pcrg:0.70:0.40`：DiT **`35.3 → 26.1 s`（快 `26.1%`）**、总耗时 **`60.95 → 50.71 s`（快 `16.8%`）**，显存不变（`25.55 GiB`）。 | 免训练省算力收益扎实，画面略柔和（`Laplacian 86.7 → 78.5`）但身份与动作轨迹同步良好。 |
| **6. `RelayVSR ×4` 救稿 vs `540p → 4K`** | `540p → 4K`（`60.3 s`, `8.53 GiB`）1:1 原像素看脸发肉（面部 `Laplacian = 7.78`）。**`272p → 1088p`（56 帧）仅 `15.75 s`（`7.64 GiB`）**；**原生 `288p` 抽卡（`23.25 s`）+ `RelayVSR ×4`（`17.67 s`）= `40.9 s`** 拿 `1152p` 清晰成片。 | 540p 升 1080p 画质首选 `SeedVR2 7B-sharp`（重构后仅 `119.6 s`/56 帧）或 `RelayVSR ×2`（`16.3 s`）；`RelayVSR ×4` 最强场景是 `272p/288p` 极速草稿一步救回 1080p（注：H3 原生生成宽高须为 32 倍数，草稿请设 `480×288`）。 |
| **7. `SelfLift` 分叉步数 & `3D-Conv` 权衡** | 8 步冷夜改夕阳：基线 `R−B = −31.4`；**第 2 步分叉**翻成满屏夕阳（**`R−B = +14.7`**，`+46.1`）；**第 4 步分叉**大光影已锁死（`R−B = −14.1`）。`3D-Conv` `384p→768p` 可省约 `13–15%` 耗时（叠加本次 3D 卷积提速后更省），但面部毛孔与碎发较原生 `1344×768` 柔焦。 | 大改光影须在前两步分叉；32 GB 显卡正片追求极限微距锐度建议直接原生出片。 |

<p align="center">
  <img src="docs/assets/rocm/v0520_upscaler_1to1_r9700.jpg" alt="1:1 面部裁切对比：RelayVSR x4 4K vs RelayVSR x2 vs SeedVR2 7B vs SeedVR2 7B-sharp" width="100%"><br/>
  <sub><b>1:1 原像素面部裁切（同源 `540p`，R9700）：</b>从左至右 `540p→4K RelayVSR ×4`（1:1 4K 发肉）、`RelayVSR ×2`、`SeedVR2 7B`、`SeedVR2 7B-sharp`（皮肤与睫毛最干净，经 `conv3d_bf16` 重构后单帧仅 `5.11 s`、56 帧 `119.6 s`）。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_draft_rescue_x4_r9700.jpg" alt="RelayVSR x4 极速草稿救回 1080p 对比" width="100%"><br/>
  <sub><b>`RelayVSR ×4` 草稿救回（56 帧仅 `15.8–17.7 s`，R9700）：</b>`288p` 原生抽卡与 `272p` 源片双三次放大 vs `RelayVSR ×4` 一步重建清晰瞳孔高光、睫毛与发丝。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_controlnet_union2_r9700.jpg" alt="ControlNet Union 2.0 叠加 :prompt 敦煌壁画风实拍对比" width="100%"><br/>
  <sub><b>`ControlNet Union 2.0` + `--ref :prompt`（`768×448`, `56f`, R9700）：</b>上排旧片 Canny 边缘，中排无控制网（`IoU=0.088`），下排挂 ControlNet Union 2.0（`IoU=0.142`, `1.61×`），贴合旧动作的同时完成新角色（`:max`）与敦煌壁画风（`:prompt`）零串脸融合。</sub>
</p>

<p align="center">
  <img src="docs/assets/rocm/v0520_dial_inkwash_r9700.jpg" alt="15 KB 引导向量 h3_ink_wash 文生视频双极对比" width="100%"><br/>
  <sub><b>`--dial` 15 KB 引导向量（`h3_ink_wash`，T2V 零显存增量，R9700）：</b>上排无向量基线，中排 `+2.0`（水墨留白意境），下排 `-2.0`（反向切换 3D 动漫风格）。</sub>
</p>

### 已知边界与非支持项

- **不支持 NVIDIA Blackwell 专属 `NVFP4` / `NVFP4A8` / `attn=fp4`：** AMD RDNA 3/4 无原生微缩放 FP4 矩阵指令，请使用 `INT8` 或 `W4A8`（`MiniMax-H3-INT4`）。
- **不支持 CUDA `attn=fp8` 开关：** ROCm 下 `gfx1201` 在 `Spark` `PV` 内核内部自动启用原生硬件 FP8 `v_wmma`，`gfx1100` 使用每块满量程 `INT8` `v_wmma`。
- **HIP Graph：** ROCm 路径下 MiniMax-H3 视频管线默认关闭 `--cuda-graph`，四大原生图像引擎（`Qwen-Image 2.1`、`Krea 2`、`Ideogram 4.6-dev`、`MiniMax-H3-Image`）在 RDNA 3 与 RDNA 4 上均已默认开启 HIP Graph 并稳定通过验证。
- **可选静态库 `codec_gazer`：** 默认未内置（`codec_gazer=off`）；单视频参考省算力可使用免训练的 `--ref-tokens pcrg:0.70:0.40`（R9700 实测 `DiT` 提速 `26.1%`）。
- **未测试平台：** CDNA（MI250/MI300）、RDNA 2 及 Windows ROCm 暂未实机验证。

---

### Acknowledgments & License / 致谢与许可

- Upstream project / 上游项目：[sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.21`)
- License / 协议：[BUSL-1.1](LICENSE) · [Enterprise Licensing](ENTERPRISE.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.txt)
