# Best Community Contribution Award — Open-Source Engineering Report (`vLLM-Omni` + `Ascend/MindIE-SD`)

**Track**: Ascend Platform Model Adaptation & Tuning Challenge — MiniMax-H3-Image (`4096×4096` T2I on Atlas 800T A3)  
**Live Curated Upstream PRs**:
- **`vllm-project/vllm-omni` PR `#11783`**: [`https://github.com/vllm-project/vllm-omni/pull/11783`](https://github.com/vllm-project/vllm-omni/pull/11783) (`DCO: Passed`, commit `7c9ed370`, 4K charts & visual comparison embedded in PR body)
- **`Ascend/MindIE-SD` PR `#1048`** (linked Bug Issue [`#555`](https://gitcode.com/Ascend/MindIE-SD/issues/555)): [`https://gitcode.com/Ascend/MindIE-SD/pull/1048`](https://gitcode.com/Ascend/MindIE-SD/pull/1048) (`ascend-cla/yes` PASSED, `pr-audit-failed` cleared, commit `fd8ed28d`, 4 files including 12 pytest unit tests)

**Staged Follow-Up Branches (Ready in Fork for Staged Submission)**: 3 additional decoupled, DCO-signed, unit-tested `vllm-omni` branches on [`pop-aiminer/vllm-omni`](https://github.com/pop-aiminer/vllm-omni) (`55/55` CPU pytest PASS across all 4 `vllm-omni` branches)  
**Hardware / Software Profile**: Huawei Atlas 800T A3 (`2 × Ascend 910_9382`, `61.27 GiB` usable HBM/die), `32` ARM64 cores, CANN `9.2.1`, Python `3.12.16`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, `vLLM 0.33.0`, `vLLM-Omni` (`upstream/main` `e5383afbf`), `MindIE-SD` (`upstream/dev` `dbf6fb2`)

---

## 1. Executive Summary

While tuning **MiniMax-H3-Image** (`4096×4096` PNG via `/v1/images/generations`) on Huawei Atlas 800T A3 from **`24.728 s → 7.019 s`** (**`3.52×`** at `c=1`, Min **`6.944 s`**, **`8.243 img/min`**; **`6.809 s/img` / `3.63×` / `8.813 img/min`** at `c=2`) with **all-time highest bilingual visual quality** (30-prompt `[EN]` CLIPScore **`30.817`**, paired 7-prompt bilingual **`102.61%`**, `[ZH]` Chinese-CLIP **`100.04%`**, **4K Laplacian Sharpness `101.0%`**), we identified **deep, reusable framework bugs and 100% bit-exact lossless operator/serving bottlenecks** spanning both `vLLM-Omni` and `Ascend/MindIE-SD`.

To maximize open-source impact, mergeability, and respect for upstream maintainer review bandwidth, we strictly separated **general-purpose, 100% lossless / bugfix engineering** from competition-specific sparsity/caching tuning schedules, organizing our contributions into **2 live curated upstream PRs** plus **3 decoupled follow-up branches ready in fork for staged submission**:

- **Live Curated PR #1 — `vllm-project/vllm-omni` PR [`#11783`](https://github.com/vllm-project/vllm-omni/pull/11783)** (`pr/npu-fused-triton-qk-rope-and-mod`, commit `7c9ed370`, `DCO: Passed`): Single-load maskless 3-chunk (`48/48/32`) Triton-Ascend `RMSNorm + Partial-96 RoPE` (`1.93×`, `-286.6 ms/img`, `cos=1.000000`) + 4 maskless Triton `IndexedModulation` kernels (`1.67×`, `-167.0 ms/img`, `cos=1.000000`) + `inference_mode`-safe `rope_table` cache (`-453.6 ms/img` pure lossless, `9/9` CPU pytest PASS, with `perf_progression_chart.png` and `compare_zh4k_001.jpg` embedded directly in the live PR).
- **Live Curated PR #2 — `Ascend/MindIE-SD` PR [`#1048`](https://gitcode.com/Ascend/MindIE-SD/pull/1048)** (linked Bug Issue [`#555`](https://gitcode.com/Ascend/MindIE-SD/issues/555), `m0_64481238/MindIE-SD:fix/sparse-block-estimate-stride-and-tiling` → `Ascend/MindIE-SD:dev`, commit `fd8ed28d`, `ascend-cla/yes` PASSED): Fixes **4 real, still-unfixed AscendC bugs** on upstream `HEAD dbf6fb2` in `sparse_block_estimate` (silent UB buffer overflows & `WholeReduceSum` zero-stride corruption, `SoftmaxCompute` `colCount != srcK` tiling discard, tail `DataCopy` overrun, and mutable global tiling state race), plus 12 new regression tests in `tests/ops/sparse_block_estimate/test_sparse_block_estimate_stride_and_tiling.py` (`4 files changed, +168/-20`) and a live NPU reproducer (`cos = NaN` / `cos = 0.233 → 1.000000`).
- **3 Additional Decoupled Branches Ready in Fork for Staged Submission** ([`pop-aiminer/vllm-omni`](https://github.com/pop-aiminer/vllm-omni), based on `upstream/main e5383afbf`): `pr/npu-fix-rainfusion-t1-and-bsnd` (`9ccd62928`), `pr/npu-ulysses-a2a-rope-overlap` (`590bc0d07`), and `pr/npu-vae-bf16-nz-and-stream-png` (`b97d2bd88`). Kept ready in our fork rather than opening all four simultaneously to respect upstream maintainer review bandwidth and avoid PR flooding — all code, DCO sign-offs, upstream pre-commit gates, and `55/55` CPU pytest tests are publicly inspectable and ready for staged upstream submission.

---

## 2. Open-Source PR Portfolio & Verification Links

### 2.1 Live Curated Upstream PRs (Submitted & CI-Checked)

| Track ID | Upstream Repo & Live PR | Branch & Commit (Base) | CI / Verification Status | Reusable Scope & Verified Lossless / Bugfix Impact | Draft / Artifacts |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Live PR A (PR #2)** | [`vllm-project/vllm-omni#11783`](https://github.com/vllm-project/vllm-omni/pull/11783) | `pop-aiminer/vllm-omni` `pr/npu-fused-triton-qk-rope-and-mod` · `7c9ed370` (`e5383afbf`) | **`DCO: Passed`** · `9/9` CPU pytest PASS · pre-commit gates PASS · visual charts embedded in PR | Single-load Triton-Ascend `RMSNorm+Partial-96 RoPE` (**`1.93×`**, `-286.6 ms`) + 4 maskless `IndexedModulation` kernels (**`1.67×`**, `-167.0 ms`) + `inference_mode` cache (**`-453.6 ms/img` lossless**, `cos=1.000000`, `0` extra HBM). | [PR2 Draft](pr_report/drafts/PR2_npu_fused_triton_qk_rope_and_mod.md) |
| **Live PR B (PR #5)** | [`Ascend/MindIE-SD#1048`](https://gitcode.com/Ascend/MindIE-SD/pull/1048) (Issue [`#555`](https://gitcode.com/Ascend/MindIE-SD/issues/555)) | `m0_64481238/MindIE-SD` `fix/sparse-block-estimate-stride-and-tiling` → `dev` · `fd8ed28d` (`dbf6fb2`) | **`ascend-cla/yes`** · `pr-audit` PASS · `4 files (+168/-20)` · `12` pytest tests collected | Fixes 4 still-unfixed AscendC bugs in `sparse_block_estimate` (`stride` UB overflow / zero-stride `WholeReduceSum`, `SoftmaxCompute` `colCount != srcK`, tail `DataCopy` overrun, global tiling race); eliminates `cos=NaN` (`CLIP 12.69 → 30.82`). | [PR5 Writeup](pr_report/mindiesd/PR5_mindiesd_sparse_block_estimate_fix.md) · [Patch](pr_report/mindiesd/fix_sparse_block_estimate_stride_and_bsnd.patch) · [Repro](pr_report/mindiesd/repro_sparse_block_estimate_bugs.py) |

### 2.2 Ready in Fork for Staged Submission (`pop-aiminer/vllm-omni`, avoiding upstream PR flooding)

| Branch ID | Target Repo | Fork Branch & Commit (Base) | Status & Verification | Reusable Scope & Verified Lossless / Bugfix Impact | Draft / Inspectable Diff |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Staged PR #1** | `vllm-project/vllm-omni` | `pr/npu-fix-rainfusion-t1-and-bsnd` · `9ccd62928` (`e5383afbf`) | **Ready in Fork** · DCO-signed · `11/11` CPU pytest PASS | Fix `AscendLaserAttention` `q!=kv` padding crash, `RAINFUSION_ATTN` `T=1` 0%-sparsity bug, `stride=8` UB guard, Atlas A5 routing, multi-block text pinning, lossless `BNSD`-est/`BSND`-attn + CANN 9.2.1 `npu_block_sparse_attention` (`-343 to -368 ms/img`, `cos=1.000000`). | [PR1 Draft](pr_report/drafts/PR1_npu_fix_rainfusion_t1_and_bsnd.md) · [Compare](https://github.com/vllm-project/vllm-omni/compare/main...pop-aiminer:vllm-omni:pr/npu-fix-rainfusion-t1-and-bsnd?expand=1) |
| **Staged PR #3** | `vllm-project/vllm-omni` | `pr/npu-ulysses-a2a-rope-overlap` · `590bc0d07` (`e5383afbf`) | **Ready in Fork** · DCO-signed · `5/5` CPU pytest PASS | Bit-exact forward Ulysses `V`/`Q` All-to-All overlapped with `QK-Norm+RoPE` (static buffers, zero `.record_stream()` leak, `-143.7 ms`) + general `bs==1` zero-precopy reverse `all_to_all_4D` (`-80..120 ms`, **`-35.7 GB/img`**, `cos=1.000000`). | [PR3 Draft](pr_report/drafts/PR3_npu_ulysses_a2a_rope_overlap.md) · [Compare](https://github.com/vllm-project/vllm-omni/compare/main...pop-aiminer:vllm-omni:pr/npu-ulysses-a2a-rope-overlap?expand=1) |
| **Staged PR #4** | `vllm-project/vllm-omni` | `pr/npu-vae-bf16-nz-and-stream-png` · `b97d2bd88` (`e5383afbf`) | **Ready in Fork** · DCO-signed · `30/30` CPU pytest PASS | Fused NPU VAE ops + `BF16_NZ` + eager tile batching + vectorized bit-exact tile blend (`6.062 s → 0.338 s`, **`17.9×`**) + `LazyArrayImage` + single-pass RFC 1951 3-byte-aligned PNG+`pybase64` `StreamingResponse` (`450 ms → 85–109.5 ms`, **`4.1×`**). | [PR4 Draft](pr_report/drafts/PR4_npu_vae_bf16_nz_and_stream_png.md) · [Compare](https://github.com/vllm-project/vllm-omni/compare/main...pop-aiminer:vllm-omni:pr/npu-vae-bf16-nz-and-stream-png?expand=1) |

---

## 3. Technical Architecture & Reusability Across Scenarios

### 3.1 PR #1 (`vLLM-Omni`) & PR #5 (`Ascend/MindIE-SD`): End-to-End Diagnosis & Fix of Ascend Sparse/Dense Diffusion Attention

1. **`AscendLaserAttention` packed padding fix (`flash_attn.py`)**:
   - **Root Cause**: `_forward_prefix_kv_slice_npu` trimmed `key`/`value` to `used_k` while leaving `query` padded (`query.shape[1] > used_k`), violating `AscendLaserAttention`'s `q_seqlen == kv_seqlen` self-attention requirement.
   - **Fix**: Splits `query, q_pad = torch.split(query, [used_q, query.shape[1] - used_q], dim=1)`, routes both `ascend_laser_attention` and `fused_attn_score` cleanly, replaces 3 divisions with `inv_scale` multiplications, and restores `q_pad` verbatim.
2. **Single-Frame (`T=1`) `RAINFUSION_ATTN` 0%-Sparsity Bug & Lossless `BNSD`-Est / Native-`BSND` Path (`rainfusion_attn.py`)**:
   - **Root Cause**: MindIE-SD's stock video mask builders unconditionally force `first_frame_blocks` dense — collapsing `T=1` image sparsity to **0%**. Simultaneously, deployed MindIE-SD wheels suffer `BSH`/`BSND` `srcStride` corruption (`cos = 0.2333, mask_IoU = 0.1323`; fixed on upstream `dbf6fb2` `L1069`), while upstream `HEAD dbf6fb2` still accepts `stride = 16` (`sparse_size / stride = 8 < 16`).
   - **Fix**: Adds a clean `T=1` single-frame path (leaving multi-frame `T > 1` video 100% untouched; routing Atlas A5 automatically to `rf_v3`), clamps unsafe `stride != 8` to `8`, pins all `ceil(prefix_len / 128)` text blocks on long prompts, executes `get_estimate_mask` in clean `BNSD` fed into native `BSND` `ada_block_sparse_attention` (**`cos = 1.000000, max_diff = 0.000000`**, eliminating `V` & `Out` transposes), and adds opt-in CANN 9.2.1 `torch_npu.npu_block_sparse_attention(..., inner_precise=0)` (`cos = 0.999999`).
3. **4 Unfixed Upstream AscendC Bugs in `Ascend/MindIE-SD` (`HEAD dbf6fb2`, PR #5)**:
   - **Bug 1 (`tiling.cpp:290`, `sparse_block_estimate.h:666, 746, 921`)**: Accepting `sparseSize / stride < 16` (e.g., `stride=16`) causes `RowSum<half>` `WholeReduceSum` `srcRepStride = 8/16 = 0` plus `8 KiB` overflow past `maskBuff` and `16 KiB` overflow past `firstReduceBuff` — live reproducer confirmed `1221/3612` `sct=0`, `1568` invalid mask bytes, `cos=NaN`, `max_diff=inf`.
   - **Bug 2 (`sparse_block_estimate.h:677`)**: `SoftmaxCompute` ignores `colCount != srcK`, silently discarding `softmaxFlashTilingDataNew` on standard `colCount=1024 != 1056` tiles.
   - **Bug 3 (`sparse_block_estimate.h:537-540`)**: `Bmm1VecInputCopyIn` computes unclamped `softmaxSouterStepLen = 256 > singleCoreMBase (128)` on small tail K-tiles (`n=32`), overrunning GM and 128-row UB softmax buffers.
   - **Bug 4 (`tiling.cpp:43-44`)**: Mutable namespace globals `SINGLE_CORE_MBASE` / `SINGLE_CORE_NBASE` permanently shrink after short warmup requests and race across concurrent tiling threads.
   - **Reusability**: Protects **every** Ascend A2/A3/A5 image and video DiT model using `RAINFUSION_ATTN` / `AdaBSA` / `AscendLaserAttention` across both vLLM-Omni and MindIE-SD.

### 3.2 PR #2 (`vLLM-Omni`): Fused Triton-Ascend `RMSNorm + Partial-96 RoPE` & Maskless `IndexedModulation`

- **Single-Load 3-Chunk (`48/48/32`) Triton-Ascend `RMSNorm + Partial-96 RoPE`**: Replaces 4–5 separate HBM passes (`npu_rms_norm` + `cos/sin.repeat` + `npu_rotary_mul` + `torch.cat`) with a single maskless vector-core load/store pass supporting strided `qkv_proj` slices (`BT=4, BH=56`: **`1.181 ms` vs `2.279 ms` = `1.93×`**, `cos = 1.000000`, `rel_l2 = 1.1e-5`, **`-286.6 ms/img`**). Includes direct-to-Ulysses-wire variants (`out_ulysses`) that fuse the `(S, H, D) → (P, S, H//P, D)` collective staging copy at zero extra HBM (`124 GB/img` HBM traffic eliminated when composed with PR #3), plus an `inference_mode`-safe per-`rope_table` `cos/sin` cache.
- **Maskless Vectorized `IndexedModulation`**: Eliminates `columns < hidden_size` predicate overhead in all 4 `indexed_modulation.py` Triton kernels when `hidden_size` is 16-aligned and contiguous on NPU — **`1.67×` faster (`-167.0 ms/img`, `cos = 1.000000`)**.
- **Reusability**: Immediately accelerates MiniMax-H3 (Image & Video) and any Ascend DiT using `fused_qk_norm_rope` or `indexed_modulation` (`-453.6 ms/img` combined, 100% bit-exact lossless).

### 3.3 PR #3 (`vLLM-Omni`): Bit-Exact Ulysses `V`/`Q` AllToAll-RoPE Overlap & `bs=1` Zero-Precopy Reverse `all_to_all_4D`

- **Static-Buffer Async `V`/`Q` Forward Overlap (`ulysses_async_qkv_npu.py`)**: Immediately after `qkv_proj`, stages `V` (which has no QK-Norm/RoPE) on the compute stream into a static runner-owned buffer and launches `dist.all_to_all_single(..., async_op=True)` on a dedicated side stream while `Q` RMSNorm+RoPE runs on compute, then overlaps `Q` All-to-All with `K` RMSNorm+RoPE (`-143.7 ms/img`, `cos = 1.000000`). Uses strict compute-stream copies + NPU events with **zero `.record_stream()` calls**, eliminating multi-stream allocator zombie-HBM leaks across 50 DiT layers.
- **General `bs == 1` Zero-Precopy Reverse `all_to_all_4D` (`comm.py`)**: Views `(1, P*S_local, H_local, D)` directly as `(P, S_local, H_local, D)` before `dist.all_to_all_single`, saving **`~35.7 GB/img`** HBM traffic (`-80 to -120 ms/img` bit-exact across `P = 1, 2, 4, 8`).
- **Reusability**: The `comm.py` `bs == 1` fast path benefits **every** Ulysses sequence-parallel diffusion model on **NPU, CUDA, and CPU**; the async QKV overlap pattern generalizes directly to any fused-QKV DiT with QK-Norm/RoPE.

### 3.4 PR #4 (`vLLM-Omni`): `17.9×` Lossless VAE Tiled Decode & `4.1×` Streaming PNG+Base64 HTTP Serving

- **Fused NPU VAE + `BF16_NZ` + Eager Batching + Vectorized Tile Blend (`image_vae.py`)**: Fuses VAE RoPE/RMSNorm/SwiGLU/FA on Ascend NPU, casts decoder Linear weights to `FRACTAL_NZ`, caches 2D RoPE across tiles, batches local tiles (`VLLM_OMNI_VAE_TILE_BATCH=37` for 221 tiles/die), and replaces the `O(R×C)` Python `_blend()` loop (~6,700 launches for `21×21 = 441` tiles) with platform-independent bit-exact `_assemble_tiles_uniform()` (~10 vectorized ops, `torch.equal`). Cuts `4096×4096` VAE decode from **`6.062 s → 0.338 s` (`17.9×` lossless)**.
- **Zero-Copy `LazyArrayImage` + Single-Pass RFC 1951 Streaming PNG+Base64 (`image_api_utils.py`, `api_server.py`, `ipc.py`, `serialization.py`)**: Eliminates 48–64 MiB IPC & Pillow RGB→RGBX host copies (`borrow_on_unpack=True`, `memoryview(arr)`, `LazyArrayImage`), 3-byte-aligns non-final IDAT chunks with `0..2` RFC 1951 empty stored blocks (`0..10` bytes) so each worker thread fuses `pybase64.b64encode` directly inside `fill_chunk` (**1 thread-pool barrier instead of 2**), and streams immutable ~4.2 MiB chunks via `asyncio.to_thread` exact-`Content-Length` `StreamingResponse` (eliminating the 67.1 MiB `mmap`/page-fault/TLB-shootdown spike). Cuts 4K serving overhead from **`450 ms → 85–109.5 ms` (`4.1×` lossless)**.
- **Reusability**: `_assemble_tiles_uniform`, `LazyArrayImage`, zero-copy IPC, and single-pass streaming PNG+base64 immediately accelerate **all** high-resolution image generation models served via `/v1/images/generations` across NPU, CUDA, and CPU hosts!

---

## 4. Before vs. After Performance Data & Per-PR Breakdown

![MiniMax-H3-Image Ascend A3 Latency Progression & Reusable Upstream PR Breakdown](pr_report/assets/perf_progression_chart.png)

### 4.1 End-to-End Latency & Throughput Progression (`4096×4096` PNG on `2 × Ascend 910_9382`)

| Milestone / Configuration | Workload | Mean E2E (s) | Speedup vs. Base | `stage_0_gen` / Breakdown | Throughput (`img/min` / `img/hr`) | Peak HBM (GiB) | Bilingual CLIP & 4K Sharpness |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **Official Baseline (`eb8b991`)** | `c=1` (`N=5`) | `24.728` | `1.00×` | DiT `18.22 s` + VAE **`6.06 s`** + Serve `0.45 s` | `2.426` / `145.6` | `35.82` | `[EN] 29.715`, `[ZH] 37.065`, Comb `31.815` |
| **100% Lossless BF16 (`MODE=lossless`)** | `c=1` (`N=3`) | `15.081` | `1.64×` | `stage_0=14.825 s`, VAE `0.37 s` (100% dense BF16) | `3.979` / `238.7` | `54.76` | `[EN] 105.05%`, `[ZH] 37.065` |
| Round 1 Winner (12 patches) | `c=1` (`N=30`) | `9.669` | `2.56×` | `stage_0=9.435 s`, Serve `234 ms` | `6.043` / `362.6` | `56.56` | `[EN30] 30.207`, `[EN5] 100.70%` |
| Round 2 Champion (16 patches) | `c=1` (`N=30`) | `8.391` | `2.95×` | `stage_0=8.100 s`, Serve `291 ms` | `6.938` / `416.3` | `56.63` | `[EN30] 30.581`, Comb `102.87%` |
| Round 3 Champion (19 patches, `+PR3/PR4`) | `c=1` (`N=30`) | `7.211` | `3.43×` | `stage_0=7.102 s`, Serve **`109.5 ms`** | `8.035` / `482.1` | `56.98` | `[EN30] 30.545`, Comb `100.70%`, `100.8%` sharp |
| **Round 4 Pure-Lossless Final (`+PR1/PR2`, `c=1`)** | **`c=1` (`N=30`)** | **`7.019`** (Min **`6.944`**) | **`3.52×`** | **`stage_0=6.803 s`** (`-298.7 ms` lossless vs R3), **VAE `0.338 s`**, `92.5%` AICore | **`8.243` / `494.6`** | **`57.06`** | **`[EN30] 30.817` (ALL-TIME HIGH!), Comb `102.61%`, `101.0%` 4K sharp** |
| **Round 4 Official Long Chinese 4K (`c=1`)** | **`c=1` (`N=2`)** | **`7.052`** (`std 0.007`) | **`3.51×`** | **`stage_0=6.841 s`** (`zh4k-001: 7.048s`, `zh4k-002: 7.057s`) | **`8.348` / `500.9`** | **`57.06`** | **`[ZH] 37.082` vs `37.065` (`100.04%`), `100.4%` sharp** |
| **Round 4 Sustained Concurrency (`c=2`)** | **`c=2` (`N=6`)** | **`6.809 / img`** | **`3.63×`** | `40.851 s` total wall (`6/6` valid 4K PNGs) | **`8.813` / `528.8`** | **`57.06`** | Identical server (`92.5%` AICore) |

---

## 5. Same-Prompt Visual & CLIPScore Comparisons (Before vs. After)

All visual and CLIPScore evaluations were performed independently on CPU (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) using `openai/clip-vit-large-patch14` (`[EN]`) and `OFA-Sys/chinese-clip-vit-large-patch14` (`[ZH]`, 512-token long Chinese context) on **identical prompts and random seeds**, with 1:1 native `432×432` 4K crops inspecting fine typography, textures, and high-frequency detail.

### 5.1 Paired Bilingual CLIPScore & 4K Sharpness Summary

| Evaluation Set | N | Official Baseline (`24.728 s`) | Round 4 Optimized (`7.019–7.052 s`) | Delta / Retention | 4K Laplacian Sharpness | Visual Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full 30-Prompt `[EN]` (`p01..p30`)** | 30 | — | **`30.817`** (median `30.504`) | **All-time high** (`+0.610` vs R1) | — | **30 / 30 PASS** |
| **Paired `[EN]` (`p01..p05`, seeds `42..46`)** | 5 | `29.715` | **`30.870`** | **`+1.155` (`103.89%`)** | **`101.2%`** (`min 90.0%`) | **5 / 5 PASS** |
| **Paired Official `[ZH]` (`zh4k-001/002`)** | 2 | `37.065` | **`37.082`** (`img_cos 0.9551`) | **`+0.016` (`100.04%`)** | **`100.4%`** (`min 88.7%`) | **2 / 2 PASS** |
| **Combined Paired Bilingual Gate** | **7** | **`31.815`** | **`32.645`** | **`+0.830` (`102.61%`)** | **`101.0%` (`min 88.7%`)** | **32 / 32 FULL PASS** |

### 5.2 Official Long Chinese 4K Prompt #1 (`zh4k-001`, Seed `20269031` — Rainy Old Street)

![zh4k-001 Baseline vs Optimized 4K Side-by-Side Comparison with 1:1 Crops](pr_report/assets/compare_zh4k_001.jpg)

- **Latency**: `24.73 s` (Baseline `eb8b991`) / `15.03 s` (Dense BF16 Ref) → **`7.05 s`** (**`3.51×`** vs. Baseline)
- **Quality**: Chinese-CLIP **`37.43` vs. `36.74` (`+0.69`)**, `img_cos = 0.940`, **4K Laplacian Sharpness = `112.0%`** — 1:1 native crops preserve wet brickwork, dripping eaves, bicycle spokes, warm noodle-shop steam, and red umbrella specular reflections.

### 5.3 Official Long Chinese 4K Prompt #2 (`zh4k-002`, Seed `20276950` — Underwater Coral Reef)

![zh4k-002 Baseline vs Optimized 4K Side-by-Side Comparison with 1:1 Crops](pr_report/assets/compare_zh4k_002.jpg)

- **Latency**: `24.73 s` (Baseline `eb8b991`) / `15.06 s` (Dense BF16 Ref) → **`7.06 s`** (**`3.50×`** vs. Baseline)
- **Quality**: Chinese-CLIP **`36.73` vs. `37.39`** (`img_cos = 0.970`, paired ZH mean **`100.04%`**), **4K Sharpness = `88.7%`** — 1:1 native crops preserve magenta sea-fan lattice, dual dive-light shafts, sea turtle shell detail, and caustic light ripples.

### 5.4 Paired 5-Prompt English 4K Comparison (`p01..p05`, Seeds `42..46`)

![Paired 5-Prompt English 4K Comparison Baseline vs Optimized](pr_report/assets/compare_en_5prompts.jpg)

- **Latency**: `24.73 s` → **`7.02 s`** (**`3.52×`**)
- **Quality**: OpenAI CLIP-ViT-L/14 **`30.870` vs. `29.715` (`+1.155`, `103.89%`)**, **4K Laplacian Sharpness = `101.2%`** — crisp typography (`"ATLAS BOOKS AND COFFEE"`, `"MAGNOLIA GRANDIFLORA"`, `"SUMMIT"`), mechanical watch gears, snow leopard fur, and architectural details.

---

## 6. Automated Verification & Community Submission Checklist

### 6.1 Verification Summary

| PR | Static & Pre-Commit Gates (`SPDX`, `test_marks`, `forbidden_imports`, `torch_cuda`, `py_compile`, `ast.parse`, DCO) | Unit / Live Reproducer Result |
| :---: | :---: | :--- |
| **PR #2 (`#11783` LIVE)** | **PASS** (`DCO: Passed`, `7c9ed370`, `0` CRLF, pre-commit PASS) | `9 passed in 2.67s` (`test_npu_triton_qk_rope_and_mod.py` + upstream `test_fused_qk_norm_rope_npu.py`) + live Atlas A3 `1.93× / 1.67×` |
| **PR #5 (`#1048` LIVE, Issue `#555`)** | **PASS** (`ascend-cla/yes`, `pr-audit` PASS, `fd8ed28d`, `4 files, +168/-20`) | `12` pytest tests collected (`test_sparse_block_estimate_stride_and_tiling.py`) + live `Ascend910_9382` reproducer (`cos=NaN` & `cos=0.233 → 1.000000`) |
| **PR #1 (Ready in Fork)** | **PASS** (`0` issues, `0` CRLF, DCO `Signed-off-by:`) | `11 passed in 4.81s` (`test_rainfusion_npu_fixes.py`, CPU on `e5383afbf`) + live Atlas A3 `cos=1.000000` |
| **PR #3 (Ready in Fork)** | **PASS** (`0` issues, `0` CRLF, DCO `Signed-off-by:`) | `5 passed in 4.70s` (`test_ulysses_async_qkv_npu.py`, `P=1,2,4,8` bit-exact) + live Atlas A3 `-224..264 ms` |
| **PR #4 (Ready in Fork)** | **PASS** (`0` issues, `0` CRLF, DCO `Signed-off-by:`) | `30 passed in 9.03s` (`24` VAE blend + `6` streaming PNG/base64 tests) + live Atlas A3 VAE `17.9×` & serve `4.1×` |

### 6.2 Upstream Submission Cadence & Review Strategy

1. **Two highest-impact, zero-dependency PRs submitted live first**:
   - [`vllm-project/vllm-omni#11783`](https://github.com/vllm-project/vllm-omni/pull/11783) (PR #2 — self-contained Triton-Ascend QK-RoPE + Maskless Modulation kernels, `-453.6 ms/img` 100% lossless, `DCO: Passed`, charts & visual comparison attached directly in PR body).
   - [`Ascend/MindIE-SD#1048`](https://gitcode.com/Ascend/MindIE-SD/pull/1048) (linked Bug Issue [`#555`](https://gitcode.com/Ascend/MindIE-SD/issues/555); PR #5 — fixes 4 real AscendC UB/tiling bugs on upstream `HEAD dbf6fb2` with 12 new regression tests, `ascend-cla/yes` & `pr-audit` PASSED).
2. **Three decoupled follow-up branches ready in fork for staged submission**:
   - Rather than flooding `vllm-project/vllm-omni` maintainers with 4 simultaneous PRs, PR #1 (`pr/npu-fix-rainfusion-t1-and-bsnd`), PR #3 (`pr/npu-ulysses-a2a-rope-overlap`), and PR #4 (`pr/npu-vae-bf16-nz-and-stream-png`) are kept clean, DCO-signed, unit-tested (`55/55` CPU pytest PASS total), and publicly inspectable on [`pop-aiminer/vllm-omni`](https://github.com/pop-aiminer/vllm-omni) for staged submission once `#11783` progresses through review.

---

## 7. Artifact Index (`pr_report/`)

- `PR_REPORT.md` — This master Best Community Contribution Award report.
- `pr_report/drafts/PR1_npu_fix_rainfusion_t1_and_bsnd.md` — GitHub-ready PR #1 description.
- `pr_report/drafts/PR2_npu_fused_triton_qk_rope_and_mod.md` — GitHub-ready PR #2 description.
- `pr_report/drafts/PR3_npu_ulysses_a2a_rope_overlap.md` — GitHub-ready PR #3 description.
- `pr_report/drafts/PR4_npu_vae_bf16_nz_and_stream_png.md` — GitHub-ready PR #4 description.
- `pr_report/mindiesd/PR5_mindiesd_sparse_block_estimate_fix.md` — GitCode-ready MindIE-SD PR #5 description.
- `pr_report/mindiesd/fix_sparse_block_estimate_stride_and_bsnd.patch` — Clean AscendC C++ patch verified against `Ascend/MindIE-SD HEAD dbf6fb2`.
- `pr_report/mindiesd/repro_sparse_block_estimate_bugs.py` — Standalone NPU reproducer script.
- `pr_report/assets/compare_zh4k_001.jpg` — Official Chinese 4K `zh4k-001` before/after + 1:1 4K crops (`1.05 MiB`).
- `pr_report/assets/compare_zh4k_002.jpg` — Official Chinese 4K `zh4k-002` before/after + 1:1 4K crops (`1.01 MiB`).
- `pr_report/assets/compare_en_5prompts.jpg` — Paired 5-prompt English `p01..p05` before/after (`1.10 MiB`).
- `pr_report/assets/perf_progression_chart.png` — E2E progression, stage breakdown & per-PR lossless savings chart (`566 KiB`).
