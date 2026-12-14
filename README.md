<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="tela-rocm: AMD ROCm / HIP port of sfumato tela" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<h2 align="center">tela-rocm</h2>

<p align="center">
  <b>Community AMD ROCm / HIP port of <a href="https://github.com/sfumato-ai/tela">sfumato-ai/tela</a> (based on upstream <code>v0.5.20</code>)</b><br/>
  Bare-metal C++20 / HIP inference engine for MiniMax-H3 video, audio, 16 MP stills, RelayVSR, SelfLift 3D, and OpenAI-compatible serving on AMD RDNA 3 &amp; RDNA 4 GPUs.
</p>

<p align="center">
  <a href="#english"><b>English</b></a> ·
  <a href="#简体中文"><b>简体中文</b></a> ·
  <a href="#verified-dual-gpu-test-results-v0520"><b>Benchmarks &amp; Visuals (EN)</b></a> ·
  <a href="#双代-amd-显卡完整实测结果v0520"><b>完整实测与实拍对比 (中文)</b></a> ·
  <a href="https://github.com/sfumato-ai/tela"><b>Upstream sfumato-ai/tela (v0.5.20)</b></a> ·
  <a href="docs/cli.md"><b>CLI &amp; Server Docs</b></a> ·
  <a href="LICENSE"><b>License (BUSL-1.1)</b></a>
</p>

---

<a id="english"></a>

## English

> [!NOTE]
> **Unofficial Community Port & Licensing:** `tela-rocm` is an independent community AMD ROCm / HIP port tracking upstream [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) **`v0.5.20`**. All upstream source code and this fork remain licensed under **[BUSL-1.1](LICENSE)** (free for personal, academic, evaluation, and commercial use under `$1M` revenue/funding; see [ENTERPRISE.md](ENTERPRISE.md) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)).

### Highlights of the ROCm `v0.5.20` Port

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
  - **Upstream `v0.5.20` Features Verified on ROCm:** `SelfLift` 3D latent upscaler (`--latent-upscaler`), `RelayVSR ×2/×4` (`--upscaler`), centered-covariance `reblock`, `core_heap` virtual memory parking/restoration, and OpenAI-compatible `tela serve` (`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`, `/free`, `/health`).

### Supported Hardware & Toolchains

| GPU Architecture | Verified Hardware | Status | Verified Scope |
|---|---|---|---|
| **RDNA 4 (`gfx1201`)** | AMD Radeon AI PRO R9700 (32 GB) | **Fully Verified** | 9/9 L0 tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2`, `SelfLift 3D`, `tela serve` |
| **RDNA 3 (`gfx1100`)** | AMD Radeon RX 7900 XTX (24 GB) | **Fully Verified** | 9/9 L0 tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2`, `tela serve` |
| **RDNA 4 / 3 siblings** (`gfx1200`, `gfx1101`, `gfx1102`) | — | Expected to work | Same ISA code paths; pass `-DTELA_ROCM_ARCHS=...` |
| **CDNA (MI250/MI300) / RDNA 2 / Windows ROCm** | — | **Not verified** | Currently unsupported / untested |

- **OS:** Linux (`x86_64`) only — **Windows has not been built or tested**; upstream Windows / NVIDIA CUDA install scripts and GitHub Actions workflows have been removed from this fork.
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

Build and run the 9 core L0 GPU unit tests:

```bash
cmake --build build-rocm --target \
  test_core_heap test_h3_latent_upscaler test_relayvsr_ops \
  test_kernels_w4a4_c test_kernels_linear_int4 test_kernels_linear_calibrate_int4 \
  test_kernels_linear_w4a8 test_kernels_linear_int8 test_kernels_attn_reblock_large \
  -j "$(nproc)"

# On multi-GPU hosts, unset ROCR_VISIBLE_DEVICES and select GPU via HIP_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
./build-rocm/test_kernels_linear_w4a8
```

> [!TIP]
> When running with **ROCm 10.2 / TheRock** SDK wheels, prepend `_rocm_sdk_core/lib` to `LD_LIBRARY_PATH` at runtime so HIP virtual memory (`hipMemRelease`) releases pages cleanly back to `hipMemGetInfo`.

### Important Weight Format Note (`W4A8`)

> [!WARNING]
> **`tela` `W4A8` vs. ComfyUI `*_w4a8.safetensors`:**
> `tela`'s `--quant dit=w4a8` and `--quant text=w4a8` require native **`HSVDQuant` + `Hadamard-GPTQ`** weights containing `qweight`, `wscales`, `lora_down`, `lora_up`, and `smooth` tensors (published in [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4), e.g., `minimax-h3-image-int4.safetensors` and `qwen3vl_32b_minimax_h3_int4.safetensors`).
> Third-party ComfyUI `*_w4a8.safetensors` files with a single `weight_scale` tensor use a different quantization layout and are **not** compatible with `tela` `W4A8`.

---

### Verified Dual-GPU Test Results (`v0.5.20`)

All tests below were executed on Linux `x86_64` with **ROCm 10.2 (Clang 24)** on **AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB)** and **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)**. Every test run recorded **`PF_DELTA = 0`** (zero kernel/GPU page faults in `dmesg`).

#### 1. Kernel ELF Audit (`v_wmma` Instructions, LDS & Register Spills)

| Kernel Object | Arch | Path / Variant | `v_wmma` Count | LDS Bytes (`< 64 KB`) | VGPRs | Before (Scalar) Spills / Scratch | After (`v0.5.20` WMMA) Spills / Scratch | Spill Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `w4a8_swiglu.cu.o` | `gfx1201` | Fused SwiGLU-Quant (`kBM=64`) | `548` | `49,408 B` | `251–252` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_swiglu.cu.o` | `gfx1100` | Fused SwiGLU-Quant (`kBM=64`) | `548` | `49,408 B` | `237–238` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | Hot (`rank=32/0`, `n=15`) | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | **`80` / `324 B`** | **`−93.9%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | Generic (`rank!=32`, `n=15`) | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | `82` / `332 B` | `−93.8%` |
| `w4a8_gemm.cu.o` | `gfx1100` | Hot (`rank=32/0`, `n=15`) | `1,360` | `40,960 B` | `256` | — | **`80–81` / `324 B`** | — |
| `w4a8_gemm.cu.o` | `gfx1100` | Generic (`rank!=32`, `n=15`) | `1,360` | `40,960 B` | `256` | — | `87–95` / `328–336 B` | — |
| `int4_swiglu.cu.o` / `int4_gemm.cu.o` | Dual | `kBM_SQ256=64` / `st[1]` | Native | `49,280 B` / `49,920 B` | — | `> 64 KB` *(failed)* | Fits `< 64 KB` LDS | Fixed |

#### 2. Core L0 GPU Unit Test Suite (9/9 PASS on Both Architectures, `PF_DELTA = 0`)

| Unit Test Target | Scope | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | Key Verified Assertions |
|---|---|---:|---:|---|
| `test_core_heap` | HIP virtual memory park/restore | **PASS** (`12.83 s`) | **PASS** (`12.60 s`) | `before=0`, `streaming=134,234,112 B`, `restored=0` |
| `test_h3_latent_upscaler` | `v0.5.20` SelfLift 3D upscaler ops | **PASS** (`1.86 s`) | **PASS** (`2.37 s`) | `slab_1` VRAM budget + `disk_streaming` tier |
| `test_relayvsr_ops` | `v0.5.20` RelayVSR ×2/×4 ops | **PASS** (`0.10 s`) | **PASS** (`0.18 s`) | `bicubic x4 lat6 24×24 → 96×96` matches host oracle |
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

### Known Limitations & Scope

- **No Blackwell `NVFP4` / `NVFP4A8` / `attn=fp4`:** AMD RDNA 3/4 lack NVIDIA `sm_120` native micro-scaled FP4 Tensor Cores; use `INT8` or `W4A8` (`MiniMax-H3-INT4`) instead.
- **No CUDA `attn=fp8` dispatch flag:** On ROCm, `gfx1201` automatically uses hardware FP8 `v_wmma` inside its native Spark `PV` kernel, while `gfx1100` uses per-tile full-range `INT8` `v_wmma`.
- **HIP Graph capture:** `--cuda-graph` defaults to `off` on ROCm builds.

---

<a id="简体中文"></a>

## 简体中文

> [!NOTE]
> **社区移植与许可说明：** `tela-rocm` 是基于上游 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) **`v0.5.20`** 的独立社区 AMD ROCm / HIP 移植版本，完整沿用上游 **[BUSL-1.1](LICENSE)** 开源商业许可协议（个人、学术、评估以及营收/融资低于 100 万美元的商业使用免费；商业授权与第三方声明见 [ENTERPRISE.md](ENTERPRISE.md) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)）。本仓库仅面向 Linux + AMD ROCm 源码构建，已移除上游 Windows / NVIDIA CUDA 安装脚本与 CI/Release 工作流。

### 本次 ROCm `v0.5.20` 移植核心特性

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
  - **完整跟进上游 `v0.5.20` 能力：** `SelfLift` 3D 潜空间两阶段超分（`--latent-upscaler`）、`RelayVSR ×2/×4`（`--upscaler`）、中心化协方差重分块、`core_heap` 虚拟显存按需释放/热恢复，以及 OpenAI 兼容持久化服务 `tela serve`。

### 硬件支持与工具链要求

| GPU 架构 | 已实机验证型号 | 状态 | 验证范围 |
|---|---|---|---|
| **RDNA 4 (`gfx1201`)** | AMD Radeon AI PRO R9700 (32 GB) | **全栈验证通过** | 9/9 核心 L0 单测、`INT8`、`W4A8`、全栈 `W4A8`、`FL2VA`、`Ref2VA`、`Spark`、`RelayVSR ×2`、`SelfLift 3D`、`tela serve` |
| **RDNA 3 (`gfx1100`)** | AMD Radeon RX 7900 XTX (24 GB) | **全栈验证通过** | 9/9 核心 L0 单测、`INT8`、`W4A8`、全栈 `W4A8`、`FL2VA`、`Ref2VA`、`Spark`、`RelayVSR ×2`、`tela serve` |
| **RDNA 4 / 3 同族** (`gfx1200`, `gfx1101`, `gfx1102`) | — | 理论支持（未实机验证） | 同代指令路径，构建时调整 `-DTELA_ROCM_ARCHS` |
| **CDNA (MI250/MI300) / RDNA 2 / Windows ROCm** | — | **未验证 / 不在当前范围** | 暂未实测 |

- **操作系统：** 仅限 Linux（`x86_64`）——**未在 Windows 上做过构建或测试**，已移除上游 Windows / CUDA 安装脚本与自动构建工作流。
- **ROCm 工具链：** `native/CMakeLists.txt` 自动探测以下两种工具链：
  - 标准 **ROCm 7.2.4**（`/opt/rocm` 或 `-DTELA_ROCM_ROOT=/opt/rocm-7.2.4`，Clang 22）
  - **ROCm 10.2 / TheRock** SDK（`-DTELA_ROCM_ROOT=<venv>/lib/python3.12/site-packages/_rocm_sdk_devel`，Clang 24）

### 一键构建与快速上手

```bash
git clone https://github.com/jaseyou/tela-rocm.git
cd tela-rocm

# 同时编译 RDNA 4 (gfx1201) 与 RDNA 3 (gfx1100)
cmake -S native -B build-rocm -G Ninja \
  -DTELA_ROCM=ON \
  -DTELA_ROCM_ROOT=/opt/rocm \
  -DTELA_ROCM_ARCHS="gfx1201;gfx1100" \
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
./build-rocm/tela serve --listen 127.0.0.1:8765 \
  --checkpoint /path/to/minimax-h3-image-int4.safetensors --quant dit=w4a8 \
  --text-encoder /path/to/qwen3vl_32b_minimax_h3_int4.safetensors --quant text=w4a8 \
  --lora none --image-vae auto
```

> [!WARNING]
> **避坑提示：`W4A8` 权重格式不互通**
> `tela` 的 `--quant dit=w4a8` 与 `--quant text=w4a8` 仅支持官方 **`HSVDQuant` + `Hadamard-GPTQ`** 格式（权重内含 `qweight` / `wscales` / `lora_down` / `lora_up` / `smooth` 五组张量，位于 [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)）。
> 社区常见的 ComfyUI 单 `weight_scale` 格式 `*_w4a8.safetensors` 与之格式不兼容，直接加载会报错。

---

### 双代 AMD 显卡完整实测结果（`v0.5.20`）

以下全部数据均在 Linux `x86_64` + **ROCm 10.2（Clang 24）** 环境下于 **AMD Radeon AI PRO R9700（`gfx1201`，32 GB）** 与 **AMD Radeon RX 7900 XTX（`gfx1100`，24 GB）** 实机测得，所有轮次 `dmesg` GPU 页错增量均为 **`PF_DELTA = 0`**。

#### 1. 内核 ELF 寄存器与 LDS 静态审计

| 目标文件 | 架构 | 内核路径 / 变体 | `v_wmma` 指令数 | LDS 占用（`< 64 KB`） | VGPR 数 | 重构前（标量）溢栈 / 私有栈 | 重构后（`v0.5.20`）溢栈 / 私有栈 | 溢栈降幅 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `w4a8_swiglu.cu.o` | `gfx1201` | 融合 SwiGLU-Quant（`kBM=64`） | `548` | `49,408 B` | `251–252` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_swiglu.cu.o` | `gfx1100` | 融合 SwiGLU-Quant（`kBM=64`） | `548` | `49,408 B` | `237–238` | `475` / `1,552 B` | **`0` / `0 B`** | **`−100%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | 生产热路径（`rank=32/0`, `n=15`） | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | **`80` / `324 B`** | **`−93.9%`** |
| `w4a8_gemm.cu.o` | `gfx1201` | 通用大秩路径（`rank!=32`, `n=15`） | `1,360` | `40,960 B` | `256` | `1,314` / `3,632 B` | `82` / `332 B` | `−93.8%` |
| `w4a8_gemm.cu.o` | `gfx1100` | 生产热路径（`rank=32/0`, `n=15`） | `1,360` | `40,960 B` | `256` | — | **`80–81` / `324 B`** | — |
| `w4a8_gemm.cu.o` | `gfx1100` | 通用大秩路径（`rank!=32`, `n=15`） | `1,360` | `40,960 B` | `256` | — | `87–95` / `328–336 B` | — |
| `int4_swiglu.cu.o` / `int4_gemm.cu.o` | 双代 | `kBM_SQ256=64` / `st[1]` | 原生 | `49,280 B` / `49,920 B` | — | `> 64 KB`（编译/启动失败） | `< 64 KB` 全放行 | 已修复 |

#### 2. 9 项核心 L0 GPU 单元测试逐项成绩（双卡全绿，`PF_DELTA = 0`）

| 测试目标 | 覆盖内容 | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | 关键断言实测指标 |
|---|---|---:|---:|---|
| `test_core_heap` | HIP 虚拟显存停泊与释放 | **PASS**（`12.83 s`） | **PASS**（`12.60 s`） | `before=0`, `streaming=134,234,112 B`, `restored=0` |
| `test_h3_latent_upscaler` | `v0.5.20` SelfLift 3D 算子 | **PASS**（`1.86 s`） | **PASS**（`2.37 s`） | `slab_1` 显存预算 + `disk_streaming` 分级通过 |
| `test_relayvsr_ops` | `v0.5.20` RelayVSR ×2/×4 算子 | **PASS**（`0.10 s`） | **PASS**（`0.18 s`） | `bicubic x4 lat6 24×24 → 96×96` 匹配主机参考 |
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

### 已知边界与非支持项

- **不支持 NVIDIA Blackwell 专属 `NVFP4` / `NVFP4A8` / `attn=fp4`：** AMD RDNA 3/4 无原生微缩放 FP4 矩阵指令，请使用 `INT8` 或 `W4A8`（`MiniMax-H3-INT4`）。
- **不支持 CUDA `attn=fp8` 开关：** ROCm 下 `gfx1201` 在 `Spark` `PV` 内核内部自动启用原生硬件 FP8 `v_wmma`，`gfx1100` 使用每块满量程 `INT8` `v_wmma`。
- **HIP Graph：** ROCm 路径下 `--cuda-graph` 默认关闭。
- **未测试平台：** CDNA（MI250/MI300）、RDNA 2 及 Windows ROCm 暂未实机验证。

---

### Acknowledgments & License / 致谢与许可

- Upstream project / 上游项目：[sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.20`)
- License / 协议：[BUSL-1.1](LICENSE) · [Enterprise Licensing](ENTERPRISE.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.txt)
