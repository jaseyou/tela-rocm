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
  <a href="docs/README_UPSTREAM.md"><b>Upstream v0.5.20 README</b></a> ·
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
  - Complete HIP / ROCm compatibility layer (`native/compat/rocm/`) with zero Python runtime dependency.
  - **Hardware `v_wmma` `W4A8` (`HSVDQuant` + `Hadamard-GPTQ` + fused `SwiGLU-Quant`)** tailored for AMD 64 KB LDS (`kBM=64`, single-buffered zero-staging `SmemMainT`, `w4a8_gemm` LDS `40,960 B`, `w4a8_swiglu` LDS `49,408 B`):
    - `w4a8_swiglu.cu.o`: `548` hardware `v_wmma` instructions, **`0` VGPR spills / `0 B` scratch** on both `gfx1201` (`251–252 VGPR`) and `gfx1100` (`237–238 VGPR`), down from `475 spills / 1,552 B`.
    - `w4a8_gemm.cu.o`: `1,360` hardware `v_wmma` instructions, `rank=32/0` hot-path spills reduced by **93.9%** (`1,314 spills / 3,632 B → 80 spills / 324 B`).
    - End-to-end `W4A8` DiT speedup of **7.5×–11.4×** over scalar fallback while saving **8.9–9.9 GiB VRAM** (`~40%` reduction), eliminating `heap_parks` on 24 GB `7900 XTX` and fixing the `gfx1201` black-frame bug completely.
  - **Dense & Spark-H3 Sparse Attention on RDNA 3 & RDNA 4:**
    - `gfx1201` (RDNA 4): native hardware `v_wmma_f32_16x16x16_fp8_fp8` in-place FP8 `PV` + 64-WMMA latency hiding.
    - `gfx1100` (RDNA 3): per-tile `tile_max` full-range `[0, 255]` `uint8` quantization + unbiased `+0.5f` rounding + `v_sad_u8` numerator/denominator alignment, reducing `>200K`-token Spark FP64 oracle `rel_l2` by **11.8×** (`6.079e-02 → 5.133e-03`) and achieving **`27.26 dB` cross-architecture PSNR** against `gfx1201` on full 124-frame videos.
    - `-ffp-contract=off` on `reblock.cu` eliminates Clang HIP FMA contraction drift between SMEM and global paths (`0 differing indices` up to `280,037` rows).
  - **Upstream `v0.5.20` Features Verified on ROCm:** `SelfLift` 3D latent upscaler (`--latent-upscaler`), `RelayVSR ×2/×4` (`--upscaler`), centered-covariance `reblock`, `core_heap` virtual memory parking/restoration, and OpenAI-compatible `tela serve` (`/v1/images/generations`, `/v1/images/edits`, `/v1/videos`, `/free`, `/health`).

### Supported Hardware & Toolchains

| GPU Architecture | Verified Hardware | Status | Notes |
|---|---|---|---|
| **RDNA 4 (`gfx1201`)** | AMD Radeon AI PRO R9700 (32 GB) | **Fully Verified** | 9/9 L0 tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2`, `SelfLift 3D`, `tela serve` |
| **RDNA 3 (`gfx1100`)** | AMD Radeon RX 7900 XTX (24 GB) | **Fully Verified** | 9/9 L0 tests, `INT8`, `W4A8`, Full `W4A8`, `FL2VA`, `Ref2VA`, `Spark`, `RelayVSR ×2`, `tela serve` |
| **RDNA 4 / 3 siblings** (`gfx1200`, `gfx1101`, `gfx1102`) | — | Expected to work | Same ISA code paths; pass `-DTELA_ROCM_ARCHS=...` |
| **CDNA (MI250/MI300) / RDNA 2 / Windows ROCm** | — | **Not verified** | Currently unsupported / untested |

- **OS:** Linux (`x86_64`)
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

# Tip on multi-GPU systems: unset ROCR_VISIBLE_DEVICES and select via HIP_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
./build-rocm/test_kernels_linear_w4a8
```

> [!TIP]
> If using **ROCm 10.2 / TheRock** wheel libraries, prepend `_rocm_sdk_core/lib` to `LD_LIBRARY_PATH` at runtime so HIP virtual memory (`hipMemRelease`) releases pages cleanly back to `hipMemGetInfo`.

### Important Weight Format Note (`W4A8`)

> [!WARNING]
> **`tela` `W4A8` vs. ComfyUI `*_w4a8.safetensors`:**
> `tela`'s `--quant dit=w4a8` and `--quant text=w4a8` require native **`HSVDQuant` + `Hadamard-GPTQ`** weights containing `qweight`, `wscales`, `lora_down`, `lora_up`, and `smooth` tensors (published in [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4), e.g., `minimax-h3-image-int4.safetensors` and `qwen3vl_32b_minimax_h3_int4.safetensors`).
> Third-party ComfyUI `*_w4a8.safetensors` files with a single `weight_scale` tensor use a different quantization layout and are **not** compatible with `tela` `W4A8`.

### Verified Dual-GPU Benchmarks (`v0.5.20`)

#### 1. `H3-Image` `1344×768` (`0.98 MP`) — `INT8` vs. `W4A8 DiT` vs. Full `W4A8` (`dit=w4a8 + text=w4a8`)

Same prompt, `seed=20262101`, `--lora none --image-vae auto`, `PF_DELTA=0` across all 24 runs, cold vs. warm determinism **`PSNR = inf dB` / `max_abs = 0.0`**.

| GPU (Arch) | Task | Quant (`dit / text`) | `v0.5.19` Scalar DiT | `v0.5.20` WMMA DiT | Speedup vs `v0.5.19` | Cold Text Enc | Peak VRAM | PSNR / SSIM vs `INT8` |
|---|---|---|---:|---:|---:|---:|---:|---|
| **R9700** (`gfx1201`) | T2I | `int8 / int8` | `1.90 s` | `1.94 s` | — | `5.58 s` | `23.0 GiB` | baseline |
| **R9700** (`gfx1201`) | T2I | `w4a8 / int8` | `36.62 s` *(black!)* | **`3.21 s`** | **11.4×** *(fixed)* | `5.58 s` | **`14.1 GiB`** (`−8.9 GiB`) | `22.92 dB / 0.8291` |
| **R9700** (`gfx1201`) | T2I | `w4a8 / w4a8` | — | **`3.17 s`** | — | **`2.44 s`** (`2.29×`) | **`14.1 GiB`** (`−8.9 GiB`) | `23.03 dB / 0.8367` |
| **R9700** (`gfx1201`) | 3-Ref | `int8 / int8` | `6.91 s` | `6.87 s` | — | `6.92 s` | `24.2 GiB` | baseline |
| **R9700** (`gfx1201`) | 3-Ref | `w4a8 / int8` | `129.36 s` | **`11.41 s`** | **11.3×** | `6.92 s` | **`14.3 GiB`** (`−9.9 GiB`) | `18.40 dB / 0.7244` |
| **R9700** (`gfx1201`) | 3-Ref | `w4a8 / w4a8` | — | **`11.43 s`** | — | **`4.31 s`** (`1.61×`) | **`14.4 GiB`** (`−9.8 GiB`) | `18.91 dB / 0.7464` |
| **7900 XTX** (`gfx1100`) | T2I | `int8 / int8` | `3.07 s` | `3.09 s` | — | `4.45 s` | `22.4 GiB` *(park=1)* | baseline |
| **7900 XTX** (`gfx1100`) | T2I | `w4a8 / int8` | `30.42 s` | **`3.78 s`** | **8.0×** | `4.45 s` | **`13.4 GiB`** *(park=0)* | `23.03 dB / 0.8504` |
| **7900 XTX** (`gfx1100`) | T2I | `w4a8 / w4a8` | — | **`3.91 s`** | — | **`2.55 s`** (`1.75×`) | **`13.5 GiB`** *(park=0)* | `22.69 dB / 0.8267` |
| **7900 XTX** (`gfx1100`) | 3-Ref | `int8 / int8` | `11.41 s` | `11.37 s` | — | `6.79 s` | `23.0 GiB` *(park=1)* | baseline |
| **7900 XTX** (`gfx1100`) | 3-Ref | `w4a8 / int8` | `108.39 s` | **`14.41 s`** | **7.5×** | `6.79 s` | **`13.6 GiB`** *(park=0)* | `23.22 dB / 0.8336` |
| **7900 XTX** (`gfx1100`) | 3-Ref | `w4a8 / w4a8` | — | **`14.30 s`** | — | **`4.06 s`** (`1.67×`) | **`13.8 GiB`** *(park=0)* | `24.25 dB / 0.8278` |

#### 2. Video, Spark Sparse Attention, Upscalers & Persistent `tela serve` Soak (`PF_DELTA = 0`)

| Workload | Config | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | Verification Notes |
|---|---|---|---|---|
| **FL2VA Video (Dense)** | `864×480`, `124f` (5.2 s), 4 steps, `dit=int8, text=w4a8` | `42.6 s` (DiT `32.6 s`) | `58.1 s` (DiT `46.8 s`) | Audio + Video muxed cleanly |
| **FL2VA Video (Spark)** | `1024×576`, `124f` (5.2 s), 4 steps, `--spark on --spark-topk 0.25` | **`50.3 s`** (DiT `36.7 s`, FP8-PV) | **`76.1 s`** (DiT `58.3 s`, INT8-PV) | Cross-arch keyframe **`PSNR = 27.26 dB`** |
| **Ref2VA + Chained RelayVSR ×2** | `768×448 → 1536×896`, `73f`, 4 steps | `19.0 s` + **`12.6 s`** | `27.9 s` + **`11.4 s`** | Auto `release_vram` deload verified |
| **SelfLift 3D Latent Upscaler** | `512×320 → 1024×640`, `73f`, `3+1` steps (`v0.5.20`) | **`40.8 s`** (DiT `10.8 s` + 3D `20.2 s`) | *(L0 unit test PASS)* | Clean 2× 3D latent refinement |
| **`tela serve` Full `W4A8` Soak** | 7 consecutive HTTP rounds (`1344×768` / `1024²` / `768×1344` + 2-ref `/v1/images/edits` + `/free` + reload) | **7/7 HTTP 200**, `5.06–5.56 s` T2I, `max_abs=0.0` | **7/7 HTTP 200**, `5.86–6.12 s` T2I, `max_abs=0.0` | `/free` releases `12.2 GiB`; `0` VRAM leak on exit |
| **Core L0 GPU Unit Tests** | 9 suites (`heap`, `selflift`, `relayvsr`, `w4a4`, `int4`, `cal_int4`, `w4a8`, `int8`, `reblock_large`) | **9/9 PASS** (`Spark 220K rel_l2 = 1.80e-3`) | **9/9 PASS** (`Spark 220K rel_l2 = 5.13e-3`) | `PF_DELTA = 0` on both GPUs |

### Known Limitations & Scope

- **No Blackwell `NVFP4` / `NVFP4A8` / `attn=fp4`:** AMD RDNA 3/4 lack NVIDIA `sm_120` native micro-scaled FP4 Tensor Cores; use `INT8` or `W4A8` (`MiniMax-H3-INT4`) instead.
- **No CUDA `attn=fp8` dispatch flag:** On ROCm, `gfx1201` automatically uses hardware FP8 `v_wmma` inside its native Spark `PV` kernel, while `gfx1100` uses per-tile full-range `INT8` `v_wmma`.
- **ROCm Graph capture:** `--cuda-graph` defaults to `off` on ROCm builds.

---

<a id="简体中文"></a>

## 简体中文

> [!NOTE]
> **社区移植与许可说明：** `tela-rocm` 是基于上游 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) **`v0.5.20`** 的独立社区 AMD ROCm / HIP 移植版本，完整沿用上游 **[BUSL-1.1](LICENSE)** 开源商业许可协议（个人、学术、评估以及营收/融资低于 100 万美元的商业使用免费；商业授权与第三方声明见 [ENTERPRISE.md](ENTERPRISE.md) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)）。上游完整原版文档归档于 [`docs/README_UPSTREAM.md`](docs/README_UPSTREAM.md)。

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

- **操作系统：** Linux（`x86_64`）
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

### 双代 AMD 显卡全量实测数据（`v0.5.20`）

#### 1. `H3-Image` `1344×768`（`0.98 MP`）同口径对拍：`INT8` vs `W4A8 DiT` vs 全栈 `W4A8`

同一提示词、`seed=20262101`、`--lora none --image-vae auto`；24 组实测全程 `PF_DELTA=0`（零 GPU 页错），冷热复跑确定性全部为 **`PSNR = inf dB / max_abs = 0.0`**。

| 显卡（架构） | 场景 | 量化档（`dit / text`） | `v0.5.19` 标量 DiT | `v0.5.20` WMMA DiT | 相对 `v0.5.19` 提速 | 冷文本编码 | 峰值显存 | 相对 `INT8` (`PSNR / SSIM`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **R9700** (`gfx1201`) | 文生图 | `int8 / int8` | `1.90 s` | `1.94 s` | — | `5.58 s` | `23.0 GiB` | 基线 |
| **R9700** (`gfx1201`) | 文生图 | `w4a8 / int8` | `36.62 s` *（全黑）* | **`3.21 s`** | **11.4×** *（彻底修复）* | `5.58 s` | **`14.1 GiB`**（`−8.9 GiB`） | `22.92 dB / 0.8291` |
| **R9700** (`gfx1201`) | 文生图 | `w4a8 / w4a8` | — | **`3.17 s`** | — | **`2.44 s`**（`2.29×`） | **`14.1 GiB`**（`−8.9 GiB`） | `23.03 dB / 0.8367` |
| **R9700** (`gfx1201`) | 三图参考 | `int8 / int8` | `6.91 s` | `6.87 s` | — | `6.92 s` | `24.2 GiB` | 基线 |
| **R9700** (`gfx1201`) | 三图参考 | `w4a8 / int8` | `129.36 s` | **`11.41 s`** | **11.3×** | `6.92 s` | **`14.3 GiB`**（`−9.9 GiB`） | `18.40 dB / 0.7244` |
| **R9700** (`gfx1201`) | 三图参考 | `w4a8 / w4a8` | — | **`11.43 s`** | — | **`4.31 s`**（`1.61×`） | **`14.4 GiB`**（`−9.8 GiB`） | `18.91 dB / 0.7464` |
| **7900 XTX** (`gfx1100`) | 文生图 | `int8 / int8` | `3.07 s` | `3.09 s` | — | `4.45 s` | `22.4 GiB` *（park=1）* | 基线 |
| **7900 XTX** (`gfx1100`) | 文生图 | `w4a8 / int8` | `30.42 s` | **`3.78 s`** | **8.0×** | `4.45 s` | **`13.4 GiB`** *（park=0）* | `23.03 dB / 0.8504` |
| **7900 XTX** (`gfx1100`) | 文生图 | `w4a8 / w4a8` | — | **`3.91 s`** | — | **`2.55 s`**（`1.75×`） | **`13.5 GiB`** *（park=0）* | `22.69 dB / 0.8267` |
| **7900 XTX** (`gfx1100`) | 三图参考 | `int8 / int8` | `11.41 s` | `11.37 s` | — | `6.79 s` | `23.0 GiB` *（park=1）* | 基线 |
| **7900 XTX** (`gfx1100`) | 三图参考 | `w4a8 / int8` | `108.39 s` | **`14.41 s`** | **7.5×** | `6.79 s` | **`13.6 GiB`** *（park=0）* | `23.22 dB / 0.8336` |
| **7900 XTX** (`gfx1100`) | 三图参考 | `w4a8 / w4a8` | — | **`14.30 s`** | — | **`4.06 s`**（`1.67×`） | **`13.8 GiB`** *（park=0）* | `24.25 dB / 0.8278` |

#### 2. 视频、Spark 稀疏注意力、超分与常驻服务连续稳定性压测（全程 `PF_DELTA = 0`）

| 测试项目 | 参数与配置 | R9700 (`gfx1201`) | 7900 XTX (`gfx1100`) | 验收结论 |
|---|---|---|---|---|
| **FL2VA 视频（Dense）** | `864×480`, `124f` (5.2 s), 4 步, `dit=int8, text=w4a8` | `42.6 s`（DiT `32.6 s`） | `58.1 s`（DiT `46.8 s`） | 音画同步封装正常，双卡构图一致 |
| **FL2VA 视频（Spark）** | `1024×576`, `124f` (5.2 s), 4 步, `--spark on --spark-topk 0.25` | **`50.3 s`**（DiT `36.7 s`, FP8-PV） | **`76.1 s`**（DiT `58.3 s`, INT8-PV） | 跨架构端到端关键帧 **`PSNR = 27.26 dB`** |
| **Ref2VA + 级联 RelayVSR ×2** | `768×448 → 1536×896`, `73f`, 4 步 | `19.0 s` + **`12.6 s`** | `27.9 s` + **`11.4 s`** | 自动 `release_vram` 硬卸载基模显存无异常 |
| **SelfLift 3D 潜空间超分** | `512×320 → 1024×640`, `73f`, `3+1` 步（`v0.5.20`） | **`40.8 s`**（DiT `10.8 s` + 3D `20.2 s`） | *（L0 单测 PASS）* | 两阶段升维清晰锐利，零网格纹 |
| **`tela serve` 全栈 `W4A8` 压测** | 连续 7 轮 HTTP 请求（跨 3 种画幅 + 双图 `/v1/images/edits` + `/free` + 热恢复） | **7/7 HTTP 200**，文生图 `5.06–5.56 s`，`max_abs=0.0` | **7/7 HTTP 200**，文生图 `5.86–6.12 s`，`max_abs=0.0` | `/free` 归还 `12.2 GiB`，停服显存 0 泄漏 |
| **9 项核心 L0 GPU 单测** | `heap` / `selflift` / `relayvsr` / `w4a4` / `int4` / `cal_int4` / `w4a8` / `int8` / `reblock_large` | **9/9 PASS**（`Spark 220K = 1.80e-3`） | **9/9 PASS**（`Spark 220K = 5.13e-3`） | 双卡 `PF_DELTA = 0` |

### 已知边界与非支持项

- **不支持 NVIDIA Blackwell 专属 `NVFP4` / `NVFP4A8` / `attn=fp4`：** AMD RDNA 3/4 无原生微缩放 FP4 矩阵指令，请使用 `INT8` 或 `W4A8`（`MiniMax-H3-INT4`）。
- **不支持 CUDA `attn=fp8` 开关：** ROCm 下 `gfx1201` 在 `Spark` `PV` 内核内部自动启用原生硬件 FP8 `v_wmma`，`gfx1100` 使用每块满量程 `INT8` `v_wmma`。
- **HIP Graph：** ROCm 路径下 `--cuda-graph` 默认关闭。
- **未测试平台：** CDNA（MI250/MI300）、RDNA 2 及 Windows ROCm 暂未实机验证。

---

### Acknowledgments & License / 致谢与许可

- Upstream project / 上游项目：[sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.20`)
- License / 协议：[BUSL-1.1](LICENSE) · [Enterprise Licensing](ENTERPRISE.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.txt)
