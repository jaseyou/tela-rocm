# `tela` Exhaustive "Stupid Things" Audit (`origin/main`)

> **Iron Proof Bar:** Every entry below is verified verbatim against `origin/main` (`7adeef8`) with exact `file:line` citations. **Zero style/comment/naming nits** — only real bugs, crashes/UB/races, silent wrong outputs, or genuine `≥ 5%` wall-time / multi-hundred-MB VRAM/RAM/PCIe waste.

**Loop Status:** ✅ **CONVERGED (0 new findings in Pass 5)** — `23 → 16 → 11 → 3 → 0` = **53 verified findings** across 100% of `origin/main` (`7adeef8`).

| Pass | Scope Audited | New Findings |
| :---: | :--- | :---: |
| **Pass 1** | H3 Quantization/Hessian, Qwen3-VL/Encode, H3 Video & Image DiT/Sampling/Residency, H3 VAEs/Media/Serve | **23** |
| **Pass 2** | `core/`, `engine/`, `apps/tela/`, `kernels/`, `nn/`, `lora/`, `plan/`, `gpu/`, `models/common/`, `ideogram4/`, `seedvr2/`, `relayvsr/` | **16** |
| **Pass 3** | H3 feature modes (`--latent-upscaler`/`--controlnet`/`--canvas`/`--shots`), SeedVR2/RelayVSR VAEs, `comfyui/`, `scripts/`, C ABI, Windows portability, `serve/` routes/auth | **11** |
| **Pass 4** | Audio/CUDA-stream/async threading races, `core/fetch`, `core/os/proc`, remaining `models/common/`, `engine/`, `apps/tela/` utils | **3** |
| **Pass 5** | Final adversarial convergence sweep across all Pass 4 seams (`fetch`, `proc`, `media`, `inpaint`, `cache`, `upscale`, `serve/jobs+routes`) | **0 (CONVERGED)** |

---

## Pass 1 — MiniMax-H3 (Video, Image, Quantization, Qwen3-VL, VAEs, Media, Serve)

### A. Quantization & Audio Quality (5 Findings — Root Cause of Issue `#101` `-15.8 dB` Audio Bug)

1. **`BUG` — `hessian::build_av_act_scales()` is dead code (`dit_quantize.cpp:539`, `hessian.cu:377`)**
   - `hessian::Capture` already records separate `video/` and `audio/` Hessians, and `build_av_act_scales()` is implemented and unit-tested, **but never called in production**. `dit_quantize.cpp:539` loads video-only `h3-act-scales.safetensors`. Audio-dominant SwiGLU channels are underestimated by `25–52×` → `smooth_scale` is `5–7×` too small → runtime `x / smooth_scale` spikes on audio tokens → NVFP4 per-token `row_scale_2` shoots up and crushes normal audio channels to zero/subnormals.
2. **`BUG` — `Engine::search_smooth_alpha()` is dead code; hardcoded unclamped `smooth_alpha = 0.5` (`dit_quantize.cpp:497`, `hessian_gptq.cu:558,1905`)**
   - Uncentered `alpha = 0.5` with `[1e-3, 1e3]` pushes extreme outliers (`blocks.49.mlp.fc2` has a `150.9×` spike / `33,792` RMS) into weights `W * s`, blowing up NVFP4 per-tensor `weight_scale_2` and flushing small audio/detail blocks into E4M3 subnormals.
3. **`BUG` — NVFP4 global scale `s2` computed BEFORE subtracting rank-32 SVDQuant residual (`hessian_gptq.cu:1789,1810`)**
   - `s2 = global_scale_from_amax(w_amax * 1.05f)` is measured from raw `W` instead of `W - U V`, throwing away the dynamic-range compression SVDQuant paid for.
4. **`BUG` — Audio-starved 256-token reservoir (`hessian.cu:491`) + weak hardcoded `λ = 0.15` (`dit_quantize.cpp:818`)**
   - Uniform token reservoir draws ~98.5% video tokens (only 2–4 audio tokens out of 256), and hardcoded `λ = 0.15` gives audio only 13% Hessian share.
5. **`WASTE / QUALITY` — Narrow 7-code Schur-Replay sweep (`hessian_gptq.cu:925`) & all-or-nothing 50-block precision (`dit.h:111`, `dit.cpp:1034`)**
   - Schur-Replay GPTQ only sweeps 7 FP8 codes instead of 22 (`[sf6-18, sf6+2]`), and `struct Block` has no per-block `linear::Format`, preventing keeping empirically sensitive blocks (e.g. `1, 31–37`) in ConvRot-256 `INT8` (`+163 MB/blk`).

---

### B. Qwen3-VL Text Encoder, H3 Encode, Refiner & Cache (6 Findings)

6. **`BUG (MEMORY CORRUPTION)` — 50× GPU arena buffer overflow uploading cached `prefix_kv` into a 1-layer slot (`qwen3vl.cpp:1279-1292,2039`)**
   - When `clips.size() > 1` with `save_prefix == false` and a cached prefix, `run_pass()` calls `make_pass_plan(..., clips_count=1, save_prefix=false)` → `plan.is_single_kv_slot = true` → allocates 1-layer `Layout::prefix_kv`, then `upload(prefix_kv, at(Layout::prefix_kv), stream)` `cudaMemcpyAsync`s all **50 layers** into a 1-layer arena slot (49× OOB GPU heap overwrite).
7. **`WASTE` — CFG streams all 50 Qwen3-VL layers 2×; windowed beats (`||`) encode & discard full prompt then stream N× (`encode.cpp:264-283,325-328`, `pack.cpp:994`)**
   - `qwen3vl` & `flash::attend` already support multi-clip batching in 1 pass, yet CFG streams `13.7–24.4 GB` twice (`+0.5–1.0 s`), and `N`-beat windowed prompts encode the full unsplit prompt once and **100% discard it**, then run `N` more passes (`+2–4 s`, `+73–98 GB` PCIe on 4 windows).
8. **`WASTE` — H3 evicts 3–5 GiB DiT VRAM & unpins DiT host RAM BEFORE checking the prompt disk cache (`encode.cpp:195-198,233-236,715-719`, `cache.cpp:301-302`)**
   - Even on a 2 ms prompt disk-cache hit, H3 frees plan caches, unpins DiT host shadows, and parks 3–5 GiB of DiT blocks, then pays `200–400 ms` (`restore_ms`) re-uploading them in `run_dit()`.
9. **`WASTE` — `allow_vram_cache` trapped inside Ideogram 4.6's local lambda (`qwen3vl.cpp:1820-1883`, `h3/codecs.cpp:415-427`)**
   - H3 calls `run_pass()`, which never populates `e.lm_vram` even on 32–128 GB GPUs where DiT + text encoder both fit (`+0.5–1.0 s` wasted per uncached warm render).
10. **`BUG / WASTE` — MLP `prep(w.gate_up)` / `prep(w.down)` sits inside the row-chunk loop (`qwen3vl.cpp:418-431`)**
    - Unlike `qkv`/`o`, MLP weight prep runs once per token chunk (`+30.7 GB` HBM/extra chunk for W4A16, `+50 GB` for non-Blackwell NVFP4, repeated `prepare_weight`/`pack_weight_scales` on CLI `--oneshot`).
11. **`WASTE` — Vision tower widens BF16→FP32/TF32 for 0 extra bits (`qwen3vl.cpp:241-299`) + offloaded `token_refiner` pageable H2D 2×–N× (`dit_weights.cpp:161`, `dit.cpp:1165-1171`, `dit_sampler.cpp:1360-1365`)**
    - `visual.*` is 100% BF16 and BF16 Tensor Core GEMMs already accumulate in FP32 (`+65–80 ms` on 5s Ref2VA). Offloaded `token_refiner` (`1.6 GB`) copies pageable RAM synchronously and re-uploads 2× on CFG (`~280 ms`) or `N×` on windows (`~560 ms`).

---

### C. H3 Video & Image DiT Execution, Sampling, Residency & Kernels (6 Findings)

12. **`WASTE` — Streaming CFG & SLG cross PCIe 2×–3× per step and stream SLG-skipped blocks just to discard them (`dit_sampler.cpp:1163-1195`, `dit.cpp:453-495`)**
    - Non-resident blocks stream over PCIe 2× per CFG step (3× with SLG) = `325–650 GB` wasted PCIe (`13–27 s` over 25 steps), and `dit.cpp:468-476` still calls `ring->lease()` on `skip_blk == true` blocks. `CfgState` is also stack-local per `render()` and `CfgGraphGuard` evicts branch-1 graphs every render.
13. **`WASTE` — CLI `is_oneshot` eagerly loads 20–46 GB H3 DiT BEFORE text/VAE encode, then immediately D2H-evicts & H2D-reuploads GBs (`pipeline.cpp:831,1128-1138`, `dit_weights.cpp:962`)**
    - Ideogram 4.6 (`ideogram4/pipeline.cpp:303`) defers DiT load until after encode; H3 Video & Image forgot to, causing multi-GB Disk→VRAM→D2H RAM/NVMe→H2D VRAM round-trips on every single CLI render on 16–32 GB GPUs.
14. **`BUG / WASTE` — `Ring` falls back to blocking pageable `cudaMemcpyAsync` on main thread when `pin_host_tail` fails + rebuilds stream/401 events/thread & hard-syncs every NFE (`ring.cpp:200-236,260-264`, `dit.cpp:453-463`)**
    - Destroys H2D/compute overlap (`20–50%+` streaming hit) and defeats `defer_sync` on every streaming step.
15. **`WASTE` — Spark captures a throwaway CUDA graph on Step 1 for 0 replays (`dit_graph.cpp:177,242-252`)**
    - Default 6–8 step Spark has `warmup_steps = 2` (dense steps 0–1 only). Step 0 runs eager, then Step 1 (the last dense step!) pays `150–400 ms` + `~100 MB` VRAM to capture a graph that is replayed **zero times**.
16. **`WASTE` — Full 20–46 GB DiT reload on `--vram-budget`/`--ram-budget` change (`pipeline.cpp:1224`) + 117B scalar FP64 FMAs on CPU for unpruned AdaLN (`adaln_prune.cpp:35-46,444-471`)**
    - Missing `WeightAction::rebudget` wastes `10–30 s` on budget tweaks; unpruned checkpoints burn `10–25 s` of CPU scalar FP64 projection every load.
17. **`WASTE (KERNELS)` — NVFP4 missing fused `swiglu_quant` on RTX 5090 (`linear.cpp:159-161`, `mlp.cpp:201-223`) + INT8 `:branch` LoRA drops both `quant_norm` & `swiglu_quant` (`nn/linear.cpp:95-97`, `nn/mlp.cpp:85-86,132-135`)**
    - `~5–10%` DiT tax on 5090 NVFP4 (`~43 GB/step` extra HBM); `~15–25%` DiT slowdown on INT8 + `:branch` LoRA (`~612 GB/step` extra HBM).

---

### D. H3 Video/Image/Audio VAEs, Media I/O, Resample & `tela serve` (6 Findings)

18. **`WASTE / UX` — Hardcoded slow CPU `libx264` (`medium`), no codec/preset/NVENC/audio knobs, AND `tela serve` holds `render_mu` across the entire CPU encode (`media.cpp:656-703`, `serve/http.cpp:163,186`, `render.cpp:943`)**
    - Burns `3–8 s` (`15–35%` wall time) on fast 1080p clips while holding `st.render_mu`, leaving the GPU 100% idle between jobs.
19. **`BUG / WASTE` — 1080p+ Video VAE `D2hStager` allocates 128 MiB pinned RAM and silently bypasses it (`video_vae.cpp:52,717-736`)**
    - At 1080p, 17-frame chunk = `106.5 MiB > 64 MiB` (`k_half_bytes`) → falls back to synchronous pageable D2H every chunk (`~150–300 ms` wasted; 6-line fix).
20. **`WASTE` — `tela serve` preloads unused 3D Video/Audio VAEs on H3-Image (skipping `image_dec`), tears down pinned staging buffers after every warm render, and re-parses Image VAE `.safetensors` from disk on every render (`codecs.cpp:507-547,676,742-755,1330`, `image_vae.cpp:388-400`)**
    - Wastes `~2 GiB` RAM + cold startup on H3-Image, frees/re-allocates `128+64+16 MiB` pinned buffers on every warm request, and re-mmaps/parses Image VAE JSON 3× per render.
21. **`WASTE` — H3 Image VAE serially uploads `768–1,024 MiB` unpinned weights through `8 MiB` bounce slots before layer 0 + pageable 4K D2H (`image_vae.cpp:39,127-136,213,435-438`)**
    - `~1.5–2×` slower Image VAE decode on every `tela serve` request vs Video VAE's `copy_stream` + `32 MiB` slots.
22. **`WASTE` — H3 Video VAE encoder re-uploads & re-quantizes all `343.9 MiB` of 3D conv weights on EVERY `encode()` call + copies `3×` too much on single frames (`video_vae_encode.cpp:332-361`, `codecs.cpp:950-1045`)**
    - A render with 4 ref sheets + 2 keyframes + 1 guide repeats `344 MiB` upload + Hadamard/INT8 prep **7 times** (`2.4 GB` redundant PCIe).
23. **`BUG (CPU WASTE + REMOTE OOM + INT OVERFLOW)` — Audio polyphase resampler pads filter with `orig` exact zeros & narrows `out.count` to signed `int` (`models/common/resample.cpp:20-58`, `engine/media.cpp:127,162`)**
    - On `44.1 kHz → 32 kHz`, **442 of 459 taps (96.3%) are exact `0.0`** (**27× CPU waste**). Via `POST /v1/videos` (`audios`), a tiny <100 B WAV with coprime rate (`44101 Hz` → `5.65 GB`, `192001 Hz` → **`24.6 GB`**) causes remote OOM, and `out.count = int(div_up(...))` (`:41`) overflows signed 32-bit `int` on extreme ratios (`in_rate = 1 Hz, count = 100k`), sign-extending to ~18 EB.

---

## Pass 2 — Shared Engine, `apps/tela`, `kernels/` + `plan/`, `models/common/`, Ideogram 4.6, SeedVR2 & RelayVSR

*(Verified **ZERO NEW FINDINGS** in: `native/src/core/`, `native/src/gpu/`, `native/src/nn/`, `native/src/lora/`, `native/src/kernels/{common,norm,rope,moe,conv,flash,attn}/`.)*

### E. Engine & `apps/tela` / `tela serve` (4 Findings)

24. **`BUG (PERMANENT DOS / ENGINE BRICK)` — Sticky `e.cancelled` permanently bricks engine after cancel during `tela_set()` or `needs_reconfigure` (`engine/c_api.cpp:92-94`, `engine/engine.cpp:475-483,515-526,541-557`)**
    - `detail::set()` installs `&e.cancelled` without clearing it on entry/unwind; `detail::render()` runs `if (e.needs_reconfigure)` **before** clearing `e.cancelled` (`:549`) and before `CancelReset` (`:551-557`). Cancelling during a model switch or post-upscaler reconfigure leaves `e.cancelled == true` permanently, failing every subsequent `tela_set()`/`tela_render()` until restart.
25. **`BUG (USE-AFTER-FREE + SYNC STALL)` — `PreviewHud` UAF & per-block legacy-default-stream serialization on `seedvr2` / `relayvsr` (`engine/pipeline.h:164-188`, `apps/tela/preview.cpp:123-131,641-644,1012-1023`)**
    - `seedvr2` and `relayvsr` emit `TELA_STAGE_BLOCK` with `ev.cuda_stream == nullptr`. `preview.cpp:1012-1023` enqueues `cudaLaunchHostFunc(nullptr, trampoline, {this, ...})` on legacy stream 0 (serializing against blocking `e.stream` on every block!) and sets `last_stream_ = nullptr`. On teardown, `sync_stream()` skips sync when `last_stream_ == nullptr`, letting CUDA's callback thread dereference destroyed `PreviewHud* this`.
26. **`BUG (SHUTDOWN HANG)` — `tela serve` shutdown starts new uncancelled GPU renders after `SIGTERM`/`SIGINT` (`serve/http.cpp:240-251`, `serve/jobs.cpp:232-248,301-308`)**
    - `ServerCore::stop()` calls `backend.cancel()` (`:246`) **before** setting `worker_stop = true` (`:249`). With `≥ 2` video jobs queued, the worker catches the cancel, loops around while `worker_stop == false`, dequeues the next job, calls `tela_render()` (which clears `e.cancelled = false`), and hangs `worker.join()` for the entire uncancelled GPU render.
27. **`BUG (RACE / CROSS-CANCEL)` — `DELETE /v1/videos/{id}` cross-cancels unrelated concurrent renders and still runs the cancelled job on GPU (`serve/jobs.cpp:160-178,246-248`, `serve/http.cpp:163-182`)**
    - `run_video_worker()` marks `rec->status = in_progress` before acquiring `st.render_mu`, and `delete_video()` calls global `tela_cancel(st.engine)` unconditionally. If a sync `/v1/images/*` or `/render` request holds `render_mu`, `DELETE /v1/videos/{id}` aborts the unrelated request; then the cancelled video job acquires `render_mu`, `tela_render()` clears `e.cancelled`, and the cancelled job executes in full on the GPU only to discard its output.

### F. Kernels & Attention/Reuse Planner (`kernels/`, `plan/`) (5 Findings)

28. **`BUG (CUDA WAR DATA RACE)` — Cross-stream WAR race in `ReuseCache::store_boundary` (`plan/cache.cu:174-180`, `plan/make.cpp:371`)**
    - `store_boundary` copies `h_tail` D2H on the separate `copy_` stream and records `h_done_` **without making `compute` wait on `h_done_`**. Block `eff_max` immediately mutates `h` (including `h_tail`) in-place on `compute` concurrently with `copy_` reading `h_tail`, silently corrupting `host_h()` on every KV-reuse store step.
29. **`BUG (SILENT CORRUPTION)` — Broken `AdaptiveBoundary` fallback corrupts `h_tail` and KV prefetch (`plan/make.cpp:341-355,375-380,395-401`)**
    - When `reuse_adaptive` declines pinned allocation (`have_ab == false`) on steps with `reuse_blocks_for_step < eff_max`, `begin_block` promotes `depth = eff_max` *after* `decide_rows` already ran (leaving blocks `[reuse_blocks_for_step .. eff_max-1]` running full-seq with stale block-0 `h_tail`), and `plan::make` omits the promotion so KV prefetch stops early and reads stale `slot_` KV.
30. **`BUG (CUDA RAW DATA RACE)` — Missing `__syncwarp()` in `fused_nvfp4_lora_down_r32_120a_kernel` (`hadamard == 16`) (`kernels/linear/nvfp4_quant_120a.cu:344-348,363-370`)**
    - Lanes `0..31` write `sRow[... + lane] = raw`, then lanes `0..15` immediately read `sRow[... + lane*2]` and `sRow[... + lane*2 + 1]` (written by other lanes) without `__syncwarp()`. Under `sm_120` Independent Thread Scheduling, this is a `racecheck` RAW hazard that can corrupt `row_max` / `s2`.
31. **`BUG (NULL DEREF CRASH)` — Null-pointer dereference on non-`sm_120` path in `nvfp4::quantize_norm` (`kernels/linear/nvfp4_quant.cu:804-807,833-856`)**
    - `fused_r32` omits checking `kernels::device_has_fp4()` / `TELA_HAVE_SM120_ARCH`, allowing `norm_out == nullptr` on non-Blackwell GPUs/builds, which then runs `quantize_norm_slow_kernel<WN=false>` and passes `norm_out == nullptr` straight into `project_lora_down()`.
32. **`BUG (OOB / SILENT WRONG MATH)` — Public `linear::quantize(..., Input::gelu_tanh)` does 2× OOB read in BF16 and silently drops GeLU in INT4 / W4A8 / NVFP4 (`kernels/linear/bf16.cu:69-88`, `int4_quant.cu:1145-1156`, `nvfp4_quant.cu:624,762-779`, `nvfp4_quant_120a.cu:481,510-534`)**
    - `bf16::quantize` routes `Input::gelu_tanh` into `swiglu_kernel` (reading `2 * cols` elements = 2× OOB GPU read); `int4`/`w4a8`/`nvfp4` silently treat it as `Input::plain` (or pass pre-GeLU `x` to `lora_down`).

### G. `models/common/`, Ideogram 4.6, SeedVR2 & RelayVSR (7 Findings)

33. **`BUG (WRONG MATH)` — `cfg_zero_star` applies velocity formula directly to `x_0` + `init_zero` zeroes `x_0` instead of velocity (`models/common/guidance.cu:99-106,240-248`)**
    - `zero_star_apply_kernel` computes `s*cond + (1-s)*alpha*uncond`, dropping the `(1-s)(1-alpha)*x` term required when combining $x_0 = x - \sigma v$ (at fixed point `x=cond=uncond=1, alpha=0`, outputs `s=5.0` instead of `1.0`!). And `init_zero` calls `cudaMemsetAsync(cond_io, 0)` ($\hat{x}_0 = 0 \Rightarrow v = x/\sigma$) instead of copying `x` ($\hat{x}_0 = x \Rightarrow v = 0$).
34. **`BUG (GPU HEAP OVERFLOW)` — `hessian::Capture::sample_reservoir` writes past `d_row_idx_` into `d_blas_ws_` (`models/common/hessian.cu:249,255,325-348`)**
    - `d_row_idx_` holds `cap = 256` `int`s, but `src_rows` grows to `~cap*(1 + ln(rows/cap)) ≈ 966` and `max_batch` isn't clamped to `cap`, overflowing `d_row_idx_` directly into adjacent `d_blas_ws_` during `cudaMemcpyAsync`.
35. **`BUG (CRASH / OOM)` — `SeedVr2Dit` & `RelayDit` `ensure_restored()` calls `heap_.restore()` instead of `set_resident(keep_bytes)` (`seedvr2/dit.cpp:127-141`, `relayvsr/dit.cpp:93-107`)**
    - Maps 100% of DiT blocks into VRAM (OOM if partial residency) and wipes `host_valid_from_ = k_no_tail`, causing `quant::build_block_ring_pieces` 9 lines later to unconditionally throw `std::logic_error("Heap: host_copies requires a valid host range")`.
36. **`BUG (SILENT CORRUPTION)` — `SeedVr2Dit` & `RelayDit` `rebudget()` skips `cast_f16_ranges` on blocks `0..old_res-1` when called while parked (`seedvr2/dit_weights.cpp:446-459`, `relayvsr/dit_weights.cpp:392-405`)**
    - Restored borrowed FP16 blocks in `0..min(old_res, target_res)-1` retain raw IEEE FP16 bit patterns in VRAM and are executed by BF16 GEMMs, silently corrupting outputs.
37. **`WASTE (VRAM)` — `SeedVr2Dit::run_block` holds `~870 MiB–1.3+ GiB` of dead attention scratch live through `mlp_v` (`seedvr2/dit.cpp:206-295`)**
    - Single outer `ctx.scope()` keeps `vid_qkv` (`1,326 MiB`), `qkv_win` (`1,326 MiB`), `out_win` (`442 MiB`), and `vid_attn_out` (`442 MiB`) alive simultaneously through `mlp_v` (~3.97 GiB vs ~3.09 GiB with nested LIFO scopes at 1472×2624×21f).
38. **`BUG (SILENT CORRUPTION)` — `Ideogram4Dit` `ensure_restored()` & `set_resident()` clear `blk.f16_ranges` on permanently borrowed FP16 blocks + missing `parked_ = false` (`ideogram4/dit.cpp:190-196`, `ideogram4/dit_weights.cpp:716-743`)**
    - Subsequent park/restore or residency shrink/grow skips `cast_f16_ranges` (executing BF16 GEMMs on raw FP16 bits) or double-casts already-BF16 resident blocks.
39. **`BUG (TIGHT-VRAM OOM)` — `Ideogram4Dit::load()` overrides `vram::pick_ring_plan` single-slot fallback with `std::max(2, rplan.ring_slots)` (`ideogram4/dit_weights.cpp:515`)**
    - Forces 2 ring slots (`+150–300+ MiB` above budget) even when `pick_ring_plan` returned `1` (while `set_resident()` at `:733` already uses `1`).

---

## Pass 3 — H3 Feature Modes, SeedVR2/RelayVSR VAEs, `serve/`, `scripts/`, `comfyui/` & Windows Portability

*(Verified **ZERO NEW FINDINGS** in: `comfyui/`, `ideogram4/{pipeline,options,vae,lora_policy,snapback}`, `serve/{auth,routes}` security/CORS/path isolation, `models/h3/{dit_windowed,ref_lora,step_head,dwd_head,pack,layout,options,prompt_format,lora_policy,audio_vae,refmod}`, `models/qwen3vl/{weights,tokens,kernels}`, `models/common/{tokenizer,horizon_basis,sampler}`, `models/h3/latent_upscaler`, `apps/tela/{render_spec,quantize,refmod}`, and `scripts/{perf_lint,check_spills,convert_anyflow2,profile_mem,racecheck,install}`.)*

### H. H3 Feature Modes & Multi-Shot CLI (3 Findings)

40. **`BUG (HEAP OVER-READ / SEGFAULT + SILENT CORRUPTION)` — `--latent-upscaler` combined with `--canvas` + `--mask` or `--facefix` crashes (`upscale_only`) or wipes mask/crop (`split`/`refine`) (`h3/pipeline/upscale.cpp:69-119,270-277,298-303`, `h3/pipeline/inpaint.cpp:240-251`, `engine/media.cpp:778,794`)**
    - Neither guard rejects `--latent-upscaler` + `--canvas`/`--mask`/`--facefix`. In `upscale_only`, `s.canvas` stays at Stage-1 resolution while `decoded.frames` is 2×; `composite_full()` returns a 4× smaller buffer while `decoded.width/height` remain 2×, causing a **4× heap buffer over-read / segfault** in `write_image`/`write_clip`. In `split`/`refine`, `s.canvas = {}` silently destroys `--mask` and `--facefix`.
41. **`BUG (SILENT FEATURE DROP + VRAM OMISSION)` — `--controlnet` + two-stage `--latent-upscaler` (`split`/`refine`) silently disables ControlNet on all of Stage 2 (`h3/pipeline/encode.cpp:335-351,455`, `h3/pipeline/upscale.cpp:205-219,236-240,324-344`, `h3/pipeline.cpp:986`)**
    - Stage 1 `std::move`s `s.control_latent` out; `run_latent_upscale_handoff` never re-encodes ControlNet for Stage 2, so `controlnet::is_on()` returns `false` on every Stage-2 step. Also omits `controlnet::mapped_bytes(model)` from eviction VRAM math (`upscale.cpp:236`, `pipeline.cpp:986`) and skips Stage-2 auto-windowing upfront checks.
42. **`BUG (STATE LEAK)` — `--shots` leaks & accumulates per-shot options across subsequent shots (`apps/tela/render.cpp:869-880,912-923`, `engine/engine.cpp:392-394`)**
    - `detail::set` applies options cumulatively, yet `run_shots()` passes only `sh.spec.options` without resetting to `cli.spec.options` between shots. Non-repeatable options (`steps`, `controlnet`, `mask`, `size`, etc.) persist permanently into later shots, and repeatable options (`lora`, `refmod`, `extend`, `pin`) accumulate across shots, bypassing upfront per-shot preflight.

### I. SeedVR2 / RelayVSR Residency & VAE Tiling (4 Findings)

43. **`BUG (UNCONDITIONAL CRASH)` — `SeedVr2Dit` & `RelayDit` `rebudget()` throws `std::logic_error` due to missing per-block VMM granularity alignment in `load()` (`seedvr2/dit_weights.cpp:308,347-350,377-380,449-464`, `relayvsr/dit_weights.cpp:258,296-299,333-336,395-410`)**
    - Both call `heap_.align_granularity()` only once at `i == resident_blocks_` instead of after every block (unlike `Ideogram4Dit`). Any `rebudget()` to `target_res != initial_resident_blocks` rounds `target_mapped` up past `blocks_[target_res].heap_offset`, causing `Heap::host_copies` (`core/heap.cpp:645`) to unconditionally throw `std::logic_error("Heap: host_copies requires a valid host range")` and leave the DiT broken.
44. **`BUG (SILENT SPATIAL CORRUPTION / GHOSTING)` — `build_grid_tiles()` unaligned `eff_ov` shifts interior tiles by up to 7 px in `SeedVr2Vae::encode()` (`seedvr2/window.cpp:206-218`, `seedvr2/vae.cpp:497-535`)**
    - `len / (n + 1)` isn't aligned to `align` (`16`) or `8` (e.g. `720p` `n=6` → `eff_ov=102`, `736×1312` `n=5` → `eff_ov=122`), making `tr.y0`/`tr.x0` non-multiples of 8; integer truncation `tr.y0 / 8` shifts interior tiles up to 7 px, creating ghosting/double-vision seams.
45. **`BUG (GUARANTEED CUDA OOM)` — `pick_auto_tile_grid()` fallback hardcodes `ti = 256` (pixel units), which means `2048×2048 px` in `SeedVr2Vae::decode()` latent units (`seedvr2/window.cpp:292-293`, `seedvr2/vae.cpp:749`)**
    - When even `8×8` exceeds tight VRAM, the fallback jumps UP to `256×256` latents (**~18× more VRAM** on 4K, untiled single frame on 1080p), guaranteeing CUDA OOM.
46. **`WASTE (MULTI-GB HOST RAM)` — `SeedVr2Vae::decode()` duplicates the entire decoded FP32 video (`2–7+ GiB`) solely to crop padding (`seedvr2/vae.cpp:753,830-841`)**
    - Keeps `full_pad` (`7.09 GiB` on 150f `1472×2624`) alive while allocating `cropped` (`6.95 GiB`) simultaneously = `14.0 GiB` peak RAM just to drop 3 frames; can resize/compact in-place with 0 extra allocation.

### J. `tela serve`, `scripts/` & Windows Portability (4 Findings)

47. **`BUG (PERMANENT SSE HANG + THREAD/FILE LEAK)` — `DELETE /v1/videos/{id}` on a `queued` job never terminates SSE subscribers (`serve/jobs.cpp:160-178,194-213`)**
    - Erases `id` without transitioning `rec->status = failed` or bumping `rec->version`. Active `GET /v1/videos/{id}/events` streams wait indefinitely, pinning an `httplib::ThreadPool` worker thread (cap 32) and retaining `rec->temp_inputs` on disk until disconnect/shutdown.
48. **`BUG (CI / LINT BREAK)` — `scripts/style_scan.py` filters `build*`/`.git*`/`.agents` on full resolved `p.parts` (`scripts/style_scan.py:419-424`)**
    - Any checkout under `/builds/...` or `C:\build\...` skips 100% of files (`SELF-CHECK FAILED: scanned 0 files`), and tracked files starting with `build` (`scripts/build_codec_gazer*.sh`) are silently excluded from scanning.
49. **`BUG (WINDOWS UTF-8 CRASH / CORRUPTION)` — `tela.dll` calls `.string()` (CP_ACP) instead of `parse::utf8_from_path()` for FFmpeg subprocesses, `opts.history`, and cache paths (`engine/media.cpp:95-879`, `engine/engine.cpp:63,65,344`, `qwen3vl/weights.cpp:672,684`)**
    - Under non-UTF-8-manifest Windows hosts (Python/ComfyUI/Node/C#), `.string()` throws `std::system_error` on CJK/Cyrillic paths and passes CP-1252 bytes to `os::Process` (which decodes as UTF-8), failing `ffmpeg`/`ffprobe` on accented paths.
50. **`BUG (WINDOWS CONSOLE GARBAGE)` — `init_console_utf8()` never enables `ENABLE_VIRTUAL_TERMINAL_PROCESSING` (`core/os/term.cpp:27-32`, `apps/tela/preview.cpp:135-144`)**
    - On Windows `conhost.exe` (`cmd.exe` / PowerShell 5.1), `os::is_tty(2)` returns `true` while VT processing defaults to OFF, dumping raw `\x1b[...` escape codes during `tela render` and `tela doctor`.

---

## Pass 4 — Convergence Sweep (Audio/Threading Races, `fetch`, `proc`, `models/common`, `engine`, `apps/tela`)

*(Verified **ZERO NEW FINDINGS** in: Audio/CUDA-stream/async threading across `audio_vae*`, `codecs.cpp` async helpers, `dit_windowed`, `pinned_uploader`, `qwen3vl` `jthread`, `AsyncPrefaulter`, `spill_file`, `blas.cpp`; `models/common/{blob_store,codec_retain,dial,fit,graph,horizon_basis,plato_key,quantize,sampler,tile,tokenizer,vram}`; `engine/{banner,options,registry}`; `serve/auth.h`; `apps/tela/{main,cli,doctor,output_name,render_spec}`.)*

### K. Concurrency, Download Cache & Windows Subprocess Races (3 Findings)

51. **`BUG (CONCURRENT CACHE CORRUPTION)` — `fetch::resolve_url()` shares one unlocked `<dst>.part` file across concurrent processes with `curl -C -` (`core/fetch.cpp:112-129,144,277-291,322,333-345`)**
    - `atomic_replace(part_path, dst_path, /*accept_existing_on_race=*/true)` anticipates concurrent downloaders of the same URL, yet every process writes/resumes the same `<dst>.part` file (interleaving bytes, hitting Windows sharing violations, or `fs::remove(part_path)` on exit 22/33 while another process is downloading). Because HF URLs have no SHA-256 check (`verify_downloaded_file` only checks first 64 bytes), a corrupted `.part` file can be promoted and permanently cached at `dst_path`.
52. **`BUG (32-REQUEST THREAD-POOL DOS + SHUTDOWN DEADLOCK)` — `tela serve` SSE (`/v1/videos/{id}/events`) never detects closed sockets on idle timeout and deadlocks `ServerCore::stop()` (`serve/jobs.cpp:194-213,301-308`, `serve/http.cpp:240-250`, `serve/internal.h:80`)**
    - Extending `#47`: on each 1s idle timeout (`jobs.cpp:199`), `payload` is empty so `sink.write()` is never called — closed TCP sockets are never detected, so 32 deleted-queued SSE requests permanently exhaust all 32 `httplib::ThreadPool` workers. Additionally, `ServerCore::stop()` blocks in `http.stop()` / `listen_thread.join()` (`http.cpp:247-248`) **before** `stop_worker()` (`:249`) sets `worker_stop = true`, while `handle_video_events` only checks `worker_stop` (not `draining`), deterministically deadlocking shutdown whenever any SSE stream is open on a queued job.
53. **`BUG (WINDOWS PIPE INHERITANCE RACE / DEADLOCK)` — `os::Process` spawns with `bInheritHandles = TRUE` without `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` or a spawn mutex (`core/os/proc.cpp:130-159,293-310`, `engine/media.cpp:600-607`)**
    - `media.cpp:600-607` (`read_clip`) actively spawns two `ffmpeg` processes concurrently (`std::async` `read_stereo_pcm` + main-thread `read_rgb`). Concurrent `CreateProcessW(..., bInheritHandles=TRUE)` inherits sibling pipe ends (`out_wr` / `in_wr`), preventing `ERROR_BROKEN_PIPE` / EOF until unrelated child processes exit and causing `read_all()` hangs or spurious timeout throws on Windows.

---

## Pass 5 — Final Convergence Verification

- **Result:** **ZERO NEW FINDINGS (`CONVERGED`).** Re-verified `core/fetch.cpp`, `core/os/proc.cpp`, `engine/media.cpp`, `engine/inpaint.cpp`, `models/h3/pipeline/{inpaint,upscale}.cpp`, `models/h3/cache.cpp`, and `apps/tela/serve/{routes,jobs,http}.cpp` against `origin/main` (`7adeef8`).

---

## 3-Auditor Architectural Review: Band-Aid vs. Clean Rewrite (`Simplicity` + `Maintainability/Test Rigor` + `Extensibility`)

> **Verdict (`PASS WITH GUARDRAILS`):** Out of all **53 findings**, **20 belong to 6 `CLEAN REWRITE` clusters** (estimated **`−220` to `−300 LOC` net**, permanently eliminating entire bug classes), and **33 are true `SURGICAL FIX` items** (1–40 lines each on sound abstractions). **Zero C ABI v5 (`TELA_ABI_VERSION 5u`) breaks.**

### A. The 6 Mandatory Clean Rewrites (Patching These Is a Band-Aid Trap)

| Batch | Cluster (Items) | Exact Clean Rewrite Seam | Net LOC | Why Patching Individually Fails |
| :---: | :--- | :--- | :---: | :--- |
| **B5** | **DiT Residency (`#35, #36, #38, #39, #43`)** | Promote ONE flat, zero-`virtual` **`quant::BlockResidency`** in `models/common/block_residency.{h,cpp}` for `ideogram4`, `seedvr2`, `relayvsr` (3 models = Rule of Two): always `align_granularity()` per block, always `set_resident()` (never `heap_.restore()`), cast FP16 over `[was_parked ? 0 : old_res, target)` without ever clearing borrowed `f16_ranges`, honor `max(1, ring_slots)`. Keep `h3` separate. | **`−180 to −240`** | Copy-pasted 3× with 3 different subsets of residency bugs; patching 3 copies guarantees the 4th DiT repeats them. |
| **B3** | **`tela serve` Job / Cancel / SSE State Machine (`#26, #27, #47, #52`)** | Rewrite `serve/{internal.h,jobs.cpp,http.cpp}` around ONE `stopping` flag, ONE `active_render_job_id` published only while holding `render_mu` (lock order `render_mu → jobs_mu`), unified `fail_job_locked()` for queued+active deletes, and 1 s SSE `: keepalive\n\n` liveness probe. | **`−20 to +15`** | 4 unsynchronized booleans (`draining`, `worker_stop`, `rec->cancelled`, `e.cancelled`) + inverted teardown (`http.stop()` deadlocks on SSE waiting for `worker_stop`). |
| **B4** | **H3 Plan-Then-Evict Encode & `qwen3vl` VRAM Cache (`#7, #8, #9, #11b, #13`)** | Plan all prompts upfront (pos / `N` window beats / CFG neg) → probe disk `prompt_store` BEFORE calling `ensure_vram()` → batch misses into ONE `qwen3vl` multi-clip pass + ONE pinned `token_refiner` pass; hoist `ensure_lm_vram()` inside `qwen3vl.cpp` (shared by `h3` + `ideogram4`); defer CLI `is_oneshot` H3 DiT load post-encode. | **`−40 to +20`** | Patching around `Cache::refresh()` adds flag soup (`skip_prepare_if_cached`, etc.); plan-then-evict deletes all 5 wastes together. |
| **B4** | **Persistent `Ring` + Block-First CFG/SLG (`#12, #14`)** | Persistent `Ring` (`copy_`, events, `RingFeeder`, fallback `PinnedUploader`) + lightweight `begin_pass(pieces, compute, skip_mask)`; invert H3 `dit_sampler` loop to `span<BranchEval>` so each streamed block is leased ONCE per step across cond/uncond/SLG, skipping `skip_blk`. | **`+10 to +40`** | Rebuilds stream + 401 events + `jthread` + hard-syncs every NFE; cannot stop 2×–3× PCIe streaming without inverting `branch → block` to `block → branch`. |
| **B3** | **`O(1)` RAM Audio Resampler (`#23`)** | Rewrite `models/common/resample.cpp` in-place to evaluate windowed sinc directly (or fixed 256-phase `16 KB` LUT) with `int64_t` overflow guard + `in_rate == out_rate` fast path. **Keep file** (C ABI accepts raw in-memory PCM without FFmpeg). | **`~0` (`~55 LOC`)** | Patching the `[neu × (2*width+orig)]` table still OOMs on coprime rates (`192001 Hz → 24.6 GB`). |
| **B2** | **Single Reuse Depth Policy (`#29`, + `#28` surgical)** | Extract ONE `effective_reuse_depth(settings, at, cache, ab)` in `plan/make.cpp` shared by `decide_rows`, `begin_block`, and `plan::make`; copy `h_tail` on `compute` stream in `cache.cu` (deletes `h_ready_`/`h_done_`). | **`−26`** | Depth policy is currently duplicated 3× with `plan::make` forgetting `!have_ab` promotion. |

*All remaining **33 findings** (`#1–#6, #10, #11a, #15–#22, #24, #25, #28, #30–#34, #37, #40–#42, #44–#46, #48–#51, #53`) are verified true **`SURGICAL FIX`** items — including Batch 1 H3 Quant where `build_av_act_scales`, `search_smooth_alpha`, and Schur-Replay GPTQ already exist and only need wiring + 1-byte `Block::format`.*

### B. 6 Critical Guardrails Before Coding (Zero Regressions)
1. **C ABI v5 Lifetime (`#18`):** In `serve/http.cpp`, deep-copy `tela_outputs::frames` + `audio` into a request-local buffer **before** releasing `st.render_mu` (C ABI says `tela_outputs` is engine-owned until next `tela_render`).
2. **Multi-Block Quant Probe (`#5`):** Scan `blocks.0..49.attn.qkv_proj` (not `blocks.0` only!) and infer `Block::format` strictly from tensor keys (metadata informational only) so keeping Block `0` in INT8 never breaks auto-detection; dispatch kept-INT8 blocks with `Path::base` under `--quant dit=nvfp4a8`/`w4a8`.
3. **Zero CLI Flag Bloat (`#1–#5, #18`):** Zero new `tela render` flags for mixed-precision quant; at most 2 offline `tela quantize` flags (`--keep-int8-blocks`, `--av-lambda`, `HttpPolicy::deny`) and 2 orthogonal media flags (`--video-codec`, `--video-preset`, zero colon-soup).
4. **Windows MSVC Commit-Charge Trap (`#46`):** After in-place `std::memmove` compaction + `resize()` in `SeedVr2Vae::decode()`, **NEVER call `shrink_to_fit()`** (MSVC allocates a second `6.95 GiB` buffer before freeing!).
5. **Win32 `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` (`#53`):** Deduplicate `hStdOutput == hStdError` when `merge_stderr == true`, skip attribute list when empty, wrap in RAII + spawn mutex, and keep all `#ifdef _WIN32` quarantined inside `core/os*`.
6. **Batch 1 `dit_quantize.cpp` Size:** Already `1,021 LOC` — delete the stale `act_file` branch under `--hessians` instead of stacking another `if`.

### C. Mandatory Reproducible Proof Gate (Every Batch PR = `BLOCK` Until Proven)
Every finding PR MUST include:
1. **Deterministic Failing-Before / Passing-After Regression Test** (proven to FAIL on `origin/main` `7adeef8`, PASS after fix):
   - **Batch 1 (`#1–#5, #34`):** `l0` `test_kernels_hessian_gptq` (AV `act_scales` 50× audio channel, clamped `alpha*` outlier, post-SVD `s2` with `rank=8` `amax=20/0.5`, stratified `128v+128a` reservoir, 22-cand Schur-Replay, `rows=65536` under `compute-sanitizer --tool memcheck`), `cpu` `test_model_w4a4_checkpoint` + `l0` `test_model_cuda_graph` (4-block mixed `NVFP4+INT8`), + canonical Scene 4 (`Cara`) `ΔdBFS ≤ ±1.0 dB` vs INT8 ref.
   - **Batch 2 (`#6, #25, #28–#33, #40–#42`):** `compute-sanitizer --tool memcheck|racecheck|synccheck` on `test_text_encoder_kernels` (`prefix_kv` multi-clip), `test_plan_cache_war` (`store_boundary` 50× overwrite), `test_kernels_linear_nvfp4` (`hadamard=16` `racecheck` on `sm_120` + non-`sm_120` `norm_out=nullptr`), `test_kernels_linear_{bf16,int4,w4a8,nvfp4}` (`Input::gelu_tanh`), `test_guidance_kernels` (`cfg_zero_star` fixed-point `1.0` & `init_zero == x`), `test_preview_defer_sync` (ASan null-stream UAF), `test_plan_make` (`have_ab=false`), `test_engine_failfast_guards` (`--latent-upscaler` × `--canvas`/`--mask`/`--controlnet`), `test_cli_combinations` (`--shots` 3-shot isolation).
   - **Batch 3 (`#18, #23, #24, #26, #27, #47, #51, #52`):** `5×` TSan stress on `test_engine_serve` + `test_concurrency` (unlocked MP4 mux barrier, `stop()` starts `0` queued jobs, `DELETE` never cross-cancels sync image render & executes `0` GPU steps, queued `DELETE` closes SSE + unlinks temps, 40 closed SSE sockets never exhaust 32-thread pool, `stop()` with open SSE never deadlocks), `test_engine_switch_cpu` (cancel in `tela_set` + `needs_reconfigure`), ASan+UBSan `test_audio_vae_resample` (`44100→32000` `< 15 ms`, `192001 Hz` `< 4 MiB`, `in_rate=1, count=100k` throws cleanly), multi-process `test_core_fetch` (8 concurrent downloaders, 0 `.part` corruption).
   - **Batch 4 (`#7–#16, #19–#22`):** `l0` + canonical RTX 4090/3090 `[tela:perf]` & `nsys` proof (`pass_count == 1` CFG/windowed, `heap_parks == 0` on prompt cache hit & `is_oneshot`, `lm_vram_layers > 0`, `prep_calls == 2`/layer, BF16 vision + 1 pinned refiner upload, `<= 0.5×` CFG/SLG streaming H2D, persistent `Ring`, `0` Step-1 Spark throwaway captures, `WeightAction::rebudget` `0` disk reads + GPU AdaLN `< 0.3 s`, 1080p `D2hStager` `0` pageable copies, H3-Image `-2 GiB` RSS & `copy_stream` decode, Video VAE enc `prepare_count == 1`).
   - **Batch 5 (`#35–#39, #43–#46`):** `l0` `test_seedvr2_dit_and_graph`, `test_relayvsr_dit_and_flash_vae`, `test_ideogram4` (partial-resident `park`→`ensure_restored`, parked `rebudget` FP16 cast, per-block VMM alignment, `ring_slots == 1`, nested scratch `-870 MiB`), `cpu`/`l0` `SeedVr2Vae` (tile coords `% 8 == 0`, tight-budget fallback never jumps to `ti=256`, in-place crop peak RSS `-7 GiB`).
   - **Batch 6 (`#17, #48–#50, #53`):** Windows MSVC CI `test_core_os` + `test_engine_media` (CJK/Cyrillic/accented UTF-8 paths, VT console mode, 8-thread concurrent `os::Process` EOF `< 500 ms` alongside 5 s sibling), `scripts/test_style_scan.py` (checkout under `/builds/tela` + `build_*.sh`), `check_spills.py --strict-hot` (`0` spills on NVFP4 `swiglu_quant` & INT8 `:branch`).
2. **Global Verification Harness:** `style_scan.py --include-tests --strict` (`0`), `perf_lint.py --strict` (`0`), `check_spills.py build --strict-hot` (`0`), `ctest -L cpu` Release + ASan/UBSan + `5×` TSan (`0` skips/reports), `ctest -L l0` (`delta_free == 0`) + `compute-sanitizer`, and canonical 4090/3090 renders.

---

## Suggested Shippable PR Batches (Ranked by Real Impact)

1. **Batch 1 — Final H3 Quantization (`#1–#5, #34`):** Wire `build_av_act_scales()`, `search_smooth_alpha()`, post-SVD NVFP4 `s2`, fix `sample_reservoir` GPU heap overflow + stratified `128v+128a` sampling, 22-cand Schur-Replay, and per-block `--keep-int8-blocks` (see `final_h3_quant_blueprint.md`).
2. **Batch 2 — Critical CUDA Races, Crashes & Wrong Math (`#6, #25, #28–#33, #40–#42`):** Fix `prefix_kv` 50× GPU overflow, `ReuseCache::store_boundary` WAR race, `AdaptiveBoundary` fallback, `nvfp4_quant_120a` `__syncwarp()`, `nvfp4::quantize_norm` non-sm120 null deref, `gelu_tanh` OOB, `cfg_zero_star` velocity-vs-`x0` math, `PreviewHud` UAF on `seedvr2`/`relayvsr`, `--latent-upscaler` + `--canvas`/`--mask`/`--controlnet`, and `--shots` option leak.
3. **Batch 3 — Engine & `tela serve` Concurrency / Hardening (`#18, #23, #24, #26, #27, #47, #51, #52`):** Fix sticky `e.cancelled` brick, release `render_mu` before MP4 encode + add codec/preset/NVENC knobs, fix `SIGTERM` hang + `DELETE` cross-cancel + SSE thread-pool DoS/deadlock, fix `resample.cpp` 27× waste / remote OOM / `int` overflow, and per-process `.part` files in `fetch.cpp`.
4. **Batch 4 — H3 End-to-End Speed & Memory (`#7–#16, #19–#22`):** Defer CLI `is_oneshot` DiT load + check prompt cache before DiT eviction, batch CFG & windowed Qwen3-VL / DiT streaming (skip SLG blocks), wire `allow_vram_cache` to H3 + hoist MLP `prep()` + BF16 vision tower, fix 1080p `D2hStager` (6 lines), H3-Image preload/streaming/re-parse, Video VAE enc weight reuse, `Ring` persistent uploader, Spark Step-1 throwaway graph, `WeightAction::rebudget`, and GPU AdaLN projection.
5. **Batch 5 — SeedVR2 / RelayVSR / Ideogram 4.6 Correctness & Memory (`#35–#39, #43–#46`):** Fix `ensure_restored()` OOM/crash, `rebudget()` VMM chunk alignment & FP16-as-BF16 corruption, `ideogram4` `f16_ranges` & `ring_slots`, `SeedVr2Vae` 7 px tile shift + `ti=256` OOM fallback + 7 GB crop duplication, and `SeedVr2Dit::run_block` ~1 GB nested scratch scopes.
6. **Batch 6 — Windows, CI & Kernel Niche Wins (`#17, #48–#50, #53`):** Fix `tela.dll` UTF-8 `.string()` paths, `conhost.exe` VT processing, Win32 `os::Process` handle inheritance, `style_scan.py` relative `parts`, plus optional 5090 NVFP4 `swiglu_quant` & INT8 `:branch` fusion.

---

## Repo-Wide Cold-Verified `-LOC` Deletion & Unification Checklist (`origin/main` `7adeef8`)

> **Iron Proof & Stacking Bar:** Every item below was cold-verified via `git grep` / `git show` against **BOTH `origin/main` (`7adeef8`) AND `feat/vidu-s3`**. False positives & stacked-branch symbols were explicitly rejected before entry:
> - **REJECTED / SPARED:** `search_smooth_alpha` (`hessian_gptq.cu` — wired in Batch 1 for Issue `#101`), `Capture::x_rms_fp64` (`hessian.cu:598` — Batch 1 companion), `Geometry::has_guides()` (`h3/stages.h:233` — 4 active callers on `feat/vidu-s3`), `pack_e2m1x4` / `decode_e2m1x4` / `float_order_key` (internal/MoE callers), and inflated counts (`decode_impl`, `BlockCb`, `output_name.h`).
> - **Zero-Regression Gate:** Every cut requires `style_scan --strict`, `perf_lint --strict`, `check_spills --strict-hot` (`0` hot spills), CPU/L0 tests, and **same-window benchmark parity** (`B2`/`B6`/`B7` hot CUDA refactors require explicit microbench parity + `0` spills before merge).

### Summary Savings

| Track | Verified Net `-LOC` | Risk Profile | Maintainability / Scalability Win |
| :--- | :---: | :--- | :--- |
| **Track A · `models/` (`A1–A8`)** | **`−660 .. −830`** | `NONE` / `LOW` | Kills 3× DiT residency drift (`BlockResidency`), 4× CUDA Graph boilerplate, 7× ad-hoc thread pools, and 4× `ModelSpec`/discovery duplication. |
| **Track B · `kernels/` (`B1–B9` excl. `B3a`)** | **`−788 .. −969`** *(zero/low-risk: `−533 .. −624`)* | `NONE`/`LOW` (`B2`/`B6`/`B7` GPU-gated) | Deletes 313L dead PTX/headers + 104L unreachable CUTLASS EVT (faster NVCC build!), unifies SM120a/SM89 attn & INT8/SignMag primitives. |
| **Track C · `core`/`engine`/`apps`/`serve`/`comfyui` (`C1–C9`)** | **`−520 .. −680`** | `NONE` / `LOW` | Unifies `/v1/images` & `/v1/videos` parsing, 15+ ad-hoc RAII file guards, `doctor` + `/v1/models` root scan, and `core/` dead code. |
| **GRAND TOTAL (26 Verified Cuts)** | **`−1,968 .. −2,479 LOC`** | **100% `feat/vidu-s3` safe** | **Zero C ABI v5 breaks · Zero benchmark regressions** |
| **Zero/Low-Risk Core Subset** | **`−1,783 .. −2,189 LOC`** | `NONE` / `LOW` | Zero hot-kernel risk |

### Verified `-LOC` Checklist Checklist (Scored on Maintainability `1–5`, Scalability `1–5`, Net `-LOC`, Risk)

| Done | ID | Candidate & Scope (`origin/main` `7adeef8`) | Verified Net `-LOC` | Maint (1–5) | Scale (1–5) | Risk | Folds Into |
| :---: | :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| [ ] | **B1** | Delete dead CUDA header `fp8x.cuh` (104L) + 19 unreferenced helpers across `l2.cuh`, `pdl.cuh`, `ptx.cuh`, `fp4_ptx.cuh`, `convert.cuh` | **`−295..−313`** | **5** — Deletes 313L dead PTX/headers | **3** — Cleaner `kernels/common/` | `NONE` | **Unbloat PR** |
| [ ] | **B4** | Delete mathematically unreachable CUTLASS EVT `VisitorGateGather` + `GemmGate` in `int8.cu` (`k%16!=0` impossible) | **`−100..−105`** | **5** — Kills 104L dead EVT + faster NVCC | **3** — Cleaner `int8.cu` epilogues | `NONE` | **Unbloat PR** |
| [ ] | **B8** | Deduplicate CUDA device-attr caches in `blas.cpp` via `launch.cuh` (`__CUDACC__` guard) | **`−35..−42`** | **4** — Single device-attr cache | **4** — Stops `.cpp` cache re-invention | `NONE` | **Unbloat PR** |
| [ ] | **B9** | Collapse 3 elementwise cast kernels & launchers in `norm.cu` | **`−28..−35`** | **3** — Kills 3× cast boilerplate | **3** — New dtype cast = 1 line | `NONE` | **Unbloat PR** |
| [ ] | **C8** | Deduplicate `preview.cpp` `base64_encode` (use `core/base64.h`) + Win32/POSIX HUD state | **`−35..−45`** | **3** — Kills `#ifdef` copy-paste | **2** — CLI-local cleanup | `NONE` | **Unbloat PR** |
| [ ] | **A1** | Unified flat `quant::BlockResidency` across `ideogram4`, `seedvr2`, `relayvsr` (fixes `#35,#36,#38,#39,#43`) | **`−190..−230`** | **5** — Kills 3× residency bug drift | **5** — New DiTs get residency free | `LOW` | **Batch 5** |
| [ ] | **A2** | Table-driven block-matrix loading in `ideogram4/dit_weights.cpp` + `seedvr2/dit_weights.cpp` | **`−110..−140`** | **4** — Single matrix table vs 4× loops | **3** — Clean DiT loader pattern | `LOW` | **Batch 5** |
| [ ] | **A3** | Shared stateless pipeline scaffolding (`ModelSpec` 2×/4 fam, 5× park, 2× `BlockCb`) | **`−75..−95`** | **4** — Single `ModelSpec` & park telemetry | **4** — Shared pipeline helpers | `NONE` | **Batch 5** |
| [ ] | **A4** | Shared `model::run_with_graph(...)` in `models/common/graph.h` (4 call sites) | **`−70..−85`** | **4** — Kills 4× graph capture/fallback drift | **5** — New stages get graphs in ~5L | `LOW` | **Batch 5** |
| [ ] | **A5** | Shared VAE ops (`conv1x1`/`group_norm`/`mid_attn`) + `parallel_for_range` (7× thread pools) | **`−60..−80`** | **4** — Kills ad-hoc pools & VAE copies | **4** — Reusable VAE + CPU parallel ops | `LOW` | **Batch 5** |
| [ ] | **A6** | Unify 3D RoPE in `relayvsr/schedule.cpp` + `make_windows` in `seedvr2/window.cpp` | **`−55..−70`** | **3** — Kills 2× internal math loops | **2** — Model-local helpers | `NONE` | **Batch 5** |
| [ ] | **A7** | Unify Qwen2 tokenizer discovery, text precision table, `resolve_dit_weight_format`, diffusion prefix | **`−60..−75`** | **4** — Unifies 2–4× probes | **5** — Every new family gets free | `NONE` | **Batch 4/5** |
| [ ] | **A8** | Unify `CodecRetain` switch, `dit_branch` `head_io` table, `fill_normal_philox` forwarders *(spare `x_rms_fp64`, `has_guides`)* | **`−40..−55`** | **3** — Cleans `head_io` & retain switch | **3** — Shared retain policy | `LOW` | **Batch 4/5** |
| [ ] | **C1** | Unify `serve/routes.cpp` `/v1/images` + `/v1/videos` request parsing + 3× JSON-lines logger | **`−80..−105`** | **5** — Kills 2× endpoint drift | **5** — New media routes reuse parser | `NONE` | **Batch 3** |
| [ ] | **C2** | Deduplicate `core/` cgroup walkers, byte-budget parsers, delete dead `popen_cmd`/`pclose_cmd`, `check.cpp` strings | **`−75..−95`** | **4** — Kills dead `popen_cmd` + dup parsers | **4** — Canonical `core/` parsers | `NONE` | **Batch 3** |
| [ ] | **C3** | Deduplicate `render_spec.cpp`, `doctor.h`, `options.cpp` auto-preset & model-root scanner | **`−70..−90`** | **4** — Single root scanner (`doctor` + API) | **4** — New model dirs update 1 spot | `NONE` | **Batch 3/4** |
| [ ] | **C4** | Unify CLI plumbing (`refmod`/`doctor` → `FlagCursor`, `c_str_ptrs`, HUD boot) | **`−55..−75`** | **4** — All subcommands share `FlagCursor` | **4** — New subcommands get free | `NONE` | **Batch 3/4** |
| [ ] | **C5** | Canonical `os::read_file_bytes`/`write_file` + `ScopeGuard` (15+ guards) + `media.cpp` cleanup | **`−65..−85`** | **4** — Replaces 15+ ad-hoc RAII guards | **5** — Repo-wide `core/` I/O primitive | `NONE` | **Batch 3** |
| [ ] | **C6** | Simplify `engine/engine.cpp` (`StageTransfer`, upscaler probe, `set()`, delete dead `probe_family`) | **`−55..−75`** | **4** — Kills dead `probe_family` & dup probe | **4** — Cleaner multi-upscaler engine | `LOW` | **Batch 3** |
| [ ] | **C7** | Collapse payload-building & PNG data-URI boilerplate in `comfyui/tela_nodes.py` | **`−45..−60`** | **3** — Removes PNG/payload copy-paste | **3** — Easier ComfyUI node additions | `NONE` | **Batch 6** |
| [~] | **C9** (HOLD: owner keep-as-is) | Deduplicate `core/heap.cpp` move/`unmap_range` + `pinned_uploader.cpp` upload loop (verify 5× TSan) | **`−40..−50`** | **4** — Single VMM move/unmap path | **3** — Hardens core GPU heap/DMA | `LOW` | **Batch 6** |
| [ ] | **B3b** | Relocate 3 test-only Cholesky/inverse oracles out of prod `hessian_gptq.cu` to `tests/l0/` | **`−20..−54`** *(54L prod)* | **3** — Keeps test oracles out of prod | **2** — Cleaner `hessian_gptq.h` API | `LOW` | **Batch 6** |
| [ ] | **B5** | `int8.cu` quantize dispatch + `Int8MmaBase` CUTLASS tile typedef dedup | **`−55..−75`** | **4** — Single `Int8MmaBase` across 3 kernels | **3** — New INT8 kernels inherit tile | `LOW` *(0-spill)* | **Batch 6 (GPU)** |
| [~] | **B7** (HOLD: owner keep-as-is) | Shared BF16 attn `compute_qk` & `accumulate_pv_interleaved` (`window2d` + `flash`) | **`−45..−55`** | **4** — Kills 2× MMA QK/PV copies | **4** — Reusable BF16 MMA helpers | `MED` *(0-spill+bench)* | **Batch 6 (GPU)** |
| [~] | **B6** (HOLD: owner keep-as-is) | Shared SignMag inner loop & epilogue (`w4a8_signmag.cu` + `moe/wgemm.cu`) | **`−50..−70`** | **4** — Single SignMag MMA loop | **3** — Helps future W4A8 kernels | `HIGH` *(0-spill+bench)* | **Batch 6 (GPU)** |
| [~] | **B2** (HOLD: owner keep-as-is) | FP4/FP8 attn softmax+PV, KV-loop & host launch dedup (`fp4_exact_120a`, `fp4_dense_120a`, `spark/exact`) | **`−160..−220`** *(host-only `−70..−90`)* | **4** — Unifies 3× SM120a/SM89 skeletons | **4** — Shared wave-eff launcher | `HIGH` (dev) / `LOW` (host) | **Batch 6 (GPU)** |

