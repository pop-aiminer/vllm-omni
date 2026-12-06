# MiniMax-H3-Image Ascend A3 Optimization & Tuning Solution

## 1. Executive Summary

This submission optimizes **MiniMax-H3-Image** (`MiniMaxAI/MiniMax-H3-Image`, official weights unmodified) on **Huawei Ascend Atlas 800T A3** (`2 × Ascend910_9382` dies, `61.27 GiB` usable HBM per die / `122.55 GiB` total) using **vLLM-Omni** (base commit `eb8b991`, CANN `9.2.1`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, MindIE-SD) for **4096×4096 PNG** text-to-image generation over the OpenAI-compatible `POST /v1/images/generations` endpoint (`num_inference_steps=6`, `guidance_scale=1`, `generator_device=cpu`).

Across the full **30-prompt 4096×4096** competition benchmark (`benchmark.output`), the **official long Chinese 4K prompt suite** (`zh4k-001`, `zh4k-002`), and **sustained `concurrency=2` serving**, our locked **16-patch stack** (`pipeline/01..07` + `kernels/01..09`) achieves:

| Track / Configuration | E2E Mean (s) | E2E P50 (s) | E2E Min / Max (s) | Speedup vs Baseline | Throughput (img/min) | Peak HBM / Die (GiB) | Mean AICore | Paired Bilingual CLIPScore_100 (vs 31.815 Combined Ref) | 30-Prompt `[EN]` CLIPScore_100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Baseline** (`USP=2` + DiT DLO offload) | `24.728` | `24.759` | `24.250 / 24.993` | `1.00×` | `2.400` | `35.82 / 35.57` | `81.52% / 81.45%` | `31.815` (`[EN] 29.715`, `[ZH] 37.065`) | — |
| **Lossless BF16 Track** (`MODE=lossless`, `TP=2`, Zero-Offload + `BF16_NZ` + `LaserAttn` + Fused VAE) | `15.081` (`15.047` ZH) | `15.086` | `15.057 / 15.098` | **`1.64×`** | `3.931` (`3.953` ZH) | `54.76 / 54.12` (`52.35` R1) | `89.47% / 89.47%` | `[EN] 29.811` vs `28.378` (**`105.05%`**, N=3) / `[ZH] 37.065` (ref) | — |
| **Round 1 Winner** (12 patches, 30 prompts, `c=1`) | `9.669` | `9.652` | `9.585 / 9.803` | `2.56×` (`-60.9%`) | `6.043` (`297.85s` / 30) | `56.56 / 56.04` | `93.65% / 93.44%` | `[EN] 29.922` (`+0.207`, `100.70%`, N=5) | `30.207` (30/30 PASS) |
| **Round 2 Final Champion (`MODE=turbo`, 16 patches, 30 prompts, `c=1`)** | **`8.391`** (`stage0=8.100`) | **`8.397`** | **`8.261 / 8.546`** | **`2.95×`** (`-66.1%`) | **`6.938`** (`259.44s` / 30) | **`56.63 / 56.24`** | **`93.25% / 93.36%`** | **`32.728` (`+0.913`, `102.87%`!)** (`[EN] 105.27%`, `[ZH] 98.06%`) | **`30.581`** (`+0.374` vs R1, **30/30 PASS**) |
| **Round 2 Final Official Chinese 4K (`MODE=turbo`, `zh4k-001/002`, `c=1`)** | **`8.363`** (`stage0=8.116`) | `8.363` | `8.354 / 8.371` | **`2.96×`** | **`7.061`** | `56.63 / 56.24` | `78.26% / 78.26%` | `[ZH] 36.345` (`98.06%`, `img_cos=0.9612`, **95–99% 4K sharp**; `37.213 / 100.40%` on R2-Exp3 gate) | — |
| **Round 2 Final Sustained `concurrency=2` (`MODE=turbo`, 6 prompts, `c=2`)** | **`8.149 / img`** | — | `48.892s` / 6 imgs | **`3.03×`** | **`7.363`** (`441.79 img/hr`) | `56.63 / 56.24` | `92.80% / 92.40%` | Verified identical server | — |
| **Optional Sub-8s Speed Preset (`MODE=fast`, `R2-Exp8`, 7-prompt gate, `c=1`)** | **`7.884`** (`stage0=7.732`) | `7.885` | `7.859 / 7.912` | **`3.14×`** (`-68.1%`) | **`7.381`** | `58.50 / 58.23` | `91.3%` | `31.715` (`99.69%`; `[EN] 100.24%`, `[ZH] 98.58%`; ~25–35% softer 4K texture) | — |

- **Reliability & Output Integrity**: `38 / 38` succeeded (`30/30` EN + `2/2` official ZH + `6/6` `c=2`), `0` failed, `38 / 38` valid exact `4096×4096` RGB PNGs (`48.01 MiB` each), ultra-tight variance (`std = 0.076 s` across 30 diverse English prompts; `std = 0.011 s` on official long Chinese prompts).
- **Quality & 4K Sharpness Fidelity**: Independently verified on CPU (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) using `openai/clip-vit-large-patch14` (English) and `OFA-Sys/chinese-clip-vit-large-patch14` (Chinese):
  - **30-Prompt `[EN]` Mean CLIPScore_100 = `30.581`** (`w=2.5` `0.7645`) — **`+0.374` higher than Round 1 (`30.207`)** while **`-1.278 s/img` faster** (`8.391 s` vs `9.669 s`).
  - **Paired 7-Prompt Bilingual Retention = `102.87%` (`32.728 vs 31.815`, `+0.913`)** — **ALL 5/5 English paired prompts beat baseline (`31.281 vs 29.715`, `105.27%`)**, and **both official Chinese 4K prompts preserve `95.3%–99.3%` of baseline 4K Laplacian sharpness** (`zh4k-001: 1570 vs 1648`, `zh4k-002: 1121 vs 1129`, `mean_img_clip_cos = 0.9612`), with **32/32 visual inspection PASS**.

---

## 2. Deliverables Inventory

All competition artifacts are self-contained under `/workspace/work/deliverables/` (LF-only line endings, verified clean-apply with `0` diff vs the live benchmarked repository):

| File / Directory | Description |
| :--- | :--- |
| `start.sh` | Production auto-scaling server launcher supporting **1 / 2 / 4 / 8 Ascend A3 dies** (`DP_SIZE=2` on 4/8 dies), official default weights path `/home/model_weights/MiniMax-H3-Image` (auto-falling back to `/workspace/MiniMax-H3-Image`), `MODE=turbo` (default locked Round 2 Champion `R2-Exp3`), `MODE=fast` (optional `7.884 s` sub-8s preset `R2-Exp8`), `MODE=lossless` (100% BF16), MindIE-SD `ASCEND_CUSTOM_OPP_PATH`, CANN 9.2.1 tuning, and `--port` / `--mode` / `--model` / `--dry-run`. |
| `README.md` & `readme.me` | Byte-identical engineering report, 16-patch architecture guide, full Round 1 + Round 2 experiment ledger, and reproduction instructions. |
| `benchmark.output` | Complete official 30-prompt `4096×4096` competition benchmark report (`r2_final_30prompts_winner`: `30/30` succeeded, **`8.391 s` mean E2E**, `259.439 s` total wall time, `6.938 img/min`). |
| `Dockerfile.competition` | Reproducible Docker image definition based on `quay.io/ascend/vllm-omni:minimax-h3-image-a3` that applies and `py_compile`-verifies all **16 patches** across **27 modified/added Python files** at build time. |
| `apply_all_patches.sh` | Idempotent one-command patch manager (`--apply`, `--check`, `--status`, `--revert`) applying all 16 patches in exact verified order (`pipeline/01..06` → `kernels/01..06` → `pipeline/07` → `kernels/07..09`; `0` diff vs live benchmarked repo). |
| `patches/pipeline/01..07` | 7 modular pipeline, memory-placement, parallelism, selective residual caching, IPC, and serving-layer patches. |
| `patches/kernels/01..09` | 9 modular Ascend A3 operator, attention, quantization, VAE, modulation, and collective communication patches. |

---

## 3. Environment & Hardware Profile

- **Accelerator**: Huawei Atlas 800T A3 — `2 × Ascend910_9382` dies (`65,536 MiB` physical / `61.27 GiB` usable HBM per die)
- **Host**: `32` ARM64 (`aarch64`) CPU cores, `128 GiB` cgroup host RAM, `16 GiB` `/dev/shm`
- **Software Stack**:
  - Base container image: `quay.io/ascend/vllm-omni:minimax-h3-image-a3`
  - CANN `9.2.1` + Ascend NPU IR + NNAL ATB (`cxx_abi=1`)
  - Python `3.12.16` (`/usr/local/python3.12.16/bin/python3`)
  - `torch 2.10.0`, `torch_npu 2.10.0.post7`, `mindiesd` (with AscendC `customize_transformer` / `aie_ascendc` / `customize` OPP), `vllm 0.33.0`, `vllm-omni` commit `eb8b991`
  - Official model weights: `MiniMaxAI/MiniMax-H3-Image` (auto-detected at `/home/model_weights/MiniMax-H3-Image` or `/workspace/MiniMax-H3-Image`; zero weight modification or fine-tuning)
- **Upstream Reference Audit**: Audited `Ascend-SACT/MiniMax-H3-Image-NPU` (`2869e5c` snapshot) and `vllm_omni`'s `batched_packing.py`. Confirmed our 16-patch stack strictly supersedes the upstream Ascend-SACT patch (which lacked INT8 quantization, AdaBSA 2D sparsity, fused VAE, modulation fusion, selective caching, and zero-copy PNG/IPC), while adopting its NPU LANCZOS resize guard (`pipeline/07`), `/home/model_weights/MiniMax-H3-Image` path convention, and launcher env hygiene (`VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HCCL_EXEC_TIMEOUT=3600`, `TOKENIZERS_PARALLELISM=false`). Confirmed `batched_packing.py` is inapplicable to `4096×4096` MiniMax-H3-Image (requires `step_execution` and would 4× attention + OOM 61.27 GiB HBM), whereas async-output + `pipeline/05..06` delivers `c=2` overlap (`8.149 s/img`, `7.363 img/min`) at zero extra HBM, and `DP_SIZE=2` scales cleanly on 4/8 dies.

---

## 4. Optimization Architecture (16 Modular Patches)

### 4.1 Zero-Offload Memory Placement, Selective Caching & Serving Optimizations (`patches/pipeline/01..07`)

1. **`pipeline/01_npu_adaln_offload_and_fast_cache.patch` — AdaLN CPU Offload & Sync-Free Projection Cache**:
   - MiniMax-H3's 50-layer DiT AdaLN projections (`96,768 × 2,688 × 50`) occupy **24.22 GiB BF16** (40% of DiT weights) and exceed Ascend `npu_quant_matmul`'s `out_features <= 65535` hardware limit.
   - Offloading `MiniMaxH3AdalnProj` to CPU in exact BF16 (enabled by default on NPU for both BF16 and online INT8) frees **24.22 GiB/die** under `USP=2` (`12.11 GiB/die` under `TP=2`) at **zero steady-state runtime cost** because MiniMax-H3-Image uses 6 fixed PDD timesteps whose projected outputs (~55 MiB) hit `ExactProjectionCache` on every request after warmup.
   - Replaces 306 per-layer NPU HCCL AllReduce + `.item()` host syncs in `ExactProjectionCache` with a single CPU `gloo` batch vote per step (`prepare_batch_vote()`), and enables `MiniMaxH3RefinedText` step reuse (`embeddings.index_copy_`).
   - **Impact**: Eliminates 6-step DiT layerwise DLO AllGather offload completely — DiT (`19.0 GiB/die` INT8 `USP=2`, or `18.9 GiB/die` BF16 `TP=2`), Qwen3-VL Text Encoder (`23.4 GiB/die` BF16 `TP=2`), and Image VAE (`1.5 GiB/die`) all stay **100% HBM-resident** on 2 A3 dies.
2. **`pipeline/02_npu_vae_graphs_and_vectorized_blend.patch` — NPU VAE Runtime & Vectorized Bit-Exact Tile Blending**:
   - Backports Huawei Ascend NPU VAE tile-graph runtime (`npu_deterministic=false`, scoped `allow_internal_format=False`/`jit_compile=False` so DiT retains `FRACTAL_NZ` weights).
   - Replaces the `O(R×C)` nested Python `_blend()` loop (~840 blends / ~6,700 tiny kernel launches for `21×21 = 441` tiles at `4096×4096`) with bit-exact vectorized `_assemble_tiles_uniform()` (~10 tensor ops).
3. **`pipeline/03_pipeline_sync_free_and_progress_and_lazy_vision.patch` — Sync-Free Denoise Loop, Progress Hook & Lazy Vision Tower**:
   - Publishes denoise step progress (`minimax_h3_publish_denoise_progress(step, sigma, num_steps)`) in `MiniMaxH3ImagePipeline._denoise()`, unlocking step-scheduled sparse attention (`RAINFUSION_ATTN` / `AdaBSA`) and step-selective caching.
   - Keeps Qwen3-VL's unused `vision` tower lazily on CPU for T2I (**-1.2 GiB/die HBM**), skips redundant cross-rank text broadcasts when `text_encoder_tp_size == dit_world`, backports sync-free `_unique_step_timesteps`, CPU `gloo` object broadcast, and NPU RMSNorm mixed-dtype safety.
4. **`pipeline/04_npu_ulysses_hccl_overlap.patch` — Zero-Zombie-HBM Chunked NPU Ulysses HCCL Overlap (Opt-In)**:
   - Rewritten in Round 2 to copy dynamic caller `q/k/v` and `attn out` tensors into pre-allocated static staging buffers (`fwd_in`, `rev_in`) on the `compute` stream synchronized via `ev_fwd_in`/`ev_attn` — **zero `.record_stream(side)` calls**, reducing overlap HBM overhead from `+21.4 GiB` thrashing (`63.996 GiB`) to **`+0.31 GiB` (`57.06 GiB` verified in `R2-Exp4`)**.
   - Kept opt-in (`VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS=0` on 2-die A3 where `kernels/09` outperforms 2-chunk AIV contention by `42 ms` E2E; available for 4/8-die topologies).
5. **`pipeline/05_serving_fast_png_and_ipc.patch` — Single-Pass Parallel Uncompressed PNG & Non-Blocking API Server**:
   - Single-pass row-aligned 16-thread `encode_png_uncompressed` with parallel O(1)-combined Adler-32 + CRC-32 checksums (`3× → 1×` temp buffers), fork-safe `_PNG_POOL`, `memoryview` msgpack encoding, `asyncio.to_thread` offloading for response encoding, and 60 s NPU worker shutdown grace.
6. **`pipeline/06_zero_copy_image_ipc_and_json.patch` — Zero-Copy SHM Image IPC, `LazyArrayImage` & 16-Thread Direct JSON Response**:
   - Fixes `vllm_omni/diffusion/ipc.py:_tensor_to_shm` invoking `aclrtMallocHost` (`pin_memory=True`) + 48 MiB copy + `d2h_stream.synchronize()` on already-CPU `pixels.cpu()`, and sets `borrow_on_unpack=True` (eliminating `_array_from_shm`'s 48 MiB `array.copy()` via `_SharedMemoryLease`).
   - Introduces `LazyArrayImage(PIL.Image.Image)` (`__array_interface__` zero-copy view, lazy `load()` materialization) to eliminate Pillow's eager 48→64 MiB RGB→RGBX copy (`Image.fromarray`) and 64→48 MiB unpack (`np.asarray`).
   - Adds a reusable pre-faulted 48 MiB PNG scratch buffer (eliminating 12,288 kernel `mmap_lock` page faults) + **16-thread parallel `pybase64`** writing directly into a single zero-copy `memoryview` HTTP body (`Response(content=mv)`), cutting post-forward serving overhead from **`0.410 s → 0.124–0.195 s`** (100% bit-exact lossless).
7. **`pipeline/07_npu_selective_residual_cache.patch` — Selective Per-Step / Per-Layer Residual Cache (`step_residual_cache.py`) & NPU LANCZOS Fix**:
   - Guided by real-weights `50 × 6` layer similarity probing on `zh4k-001` & `p01` (which revealed `L0..20` attention residuals are ultra-stable across adjacent steps at `cos = 0.90–0.997`, whereas `L21..49` drive high-frequency 4K texture synthesis), adds zero-overhead opt-in `VLLM_OMNI_H3_ATTN_CACHE`, `VLLM_OMNI_H3_FFN_CACHE`, and `VLLM_OMNI_H3_BLOCK_CACHE` hooks in `minimax_h3_blocks.py` and `minimax_h3_transformer.py` (cleanly flushing `kernels/06` `defer_gate` at range boundaries, with per-request cache lifecycle cleared before VAE decode) plus Ascend-SACT's NPU LANCZOS resize fix in `pipeline_minimax_h3_image.py`.
   - **Locked Champion Schedule (`VLLM_OMNI_H3_ATTN_CACHE="2:0-14,4:0-21"`, `CACHE_QUANT=none`)**: Reuses exact-BF16 **pre-gate** attention residuals strictly on `L0..20` on alternating Steps `2` and `4` (35 attention skips) while modulating every reused layer with the **current step's exact AdaLN `gate_msa`** and keeping **Steps `0, 1, 3, 5`, all `300` MLPs, all `300` AdaLN projections, and `L21..49` 100% fresh** — saving **`~0.65 s/img`** at **`0.00 GiB` HBM bloat** while **improving** paired bilingual CLIPScore to **`102.87%–103.44%`** and preserving **95–99% baseline 4K sharpness**!

### 4.2 Ascend A3 Kernel, Attention, Quantization & Comm Optimizations (`patches/kernels/01..09`)

8. **`kernels/01_npu_attention_laser_and_rainfusion.patch` — `AscendLaserAttention` & 2D `AdaBSA`**:
   - Wires MindIE-SD `AscendLaserAttention` for dense attention (step 0) and 2D spatially aware `AdaBSA` (`RAINFUSION_ATTN`, `start_step=1, end_step=0, stride=8`) for steps 1–5.
9. **`kernels/02_npu_vae_fused_ops.patch` — Fused Ascend VAE Decoder (`NPU_FA`)**:
   - Replaces unfused PyTorch VAE RMSNorm, RoPE, SwiGLU, and SDPA with fused `torch_npu` ops + `VLLM_OMNI_VAE_NPU_FA=1`.
10. **`kernels/03_npu_int8_nz_and_text_encoder_quant.patch` — Online INT8 `FRACTAL_NZ (nk_t)` & Quantization Hooks**:
    - Enables online dynamic W8A8 INT8 DiT quantization (`--diffusion-quantization-config '{"transformer":{"method":"int8"}}'`) with pre-formatted `FRACTAL_NZ` (`nk_t`) weights for Ascend Cube cores, plus optional `text_encoder` INT8 support.
11. **`kernels/04_npu_dit_fused_ops_and_compile.patch` — `BF16_NZ`, Multi-Row `indexed_modulation` & Static Seq Bucketing**:
    - Adds `FRACTAL_NZ` for lossless BF16 linear layers (`VLLM_OMNI_NPU_BF16_NZ=1`), multi-row Triton `indexed_modulation` (`VLLM_OMNI_NPU_MOD_MULTIROW=8`), and optional static shape bucketing.
12. **`kernels/05_npu_eager_vae_batch_and_rope_inplace.patch` — Eager Batched VAE (`B=32`) & In-Place RoPE**:
    - Adds eager batched tile execution (`VLLM_OMNI_VAE_TILE_BATCH=32`) in `image_vae.py` when `npu_vae_tile_graph=false` — cutting 4096×4096 VAE decode from **6.062 s → 0.361 s (16.8×)** while unlocking **`TASK_QUEUE_ENABLE=2`** across all 300 DiT layers (incompatible with VAE NPUGraph capture).
    - Adds `VLLM_OMNI_NPU_ROPE_INPLACE=1` eliminating `2 × 118 MiB` `torch.cat` allocations per layer (~35 GB/img HBM traffic).
13. **`kernels/06_npu_block_boundary_and_adabsa_zero_copy.patch` — DiT Block-Boundary Fusion & AdaBSA Zero-Copy Transpose**:
    - Fuses block `i` trailing `indexed_gate` + block `i+1` leading `rms_norm_indexed_scale_shift` (**-294 Triton kernel launches/img**, 100% bit-exact).
    - Fuses `index_select + transpose(1,2).contiguous()` in 2D `AdaBSA` (**-118 GB/img redundant copies**, 100% bit-exact).
14. **`kernels/07_npu_adabsa_r2_text_pin_mask_reuse_schedule.patch` — Multi-Block Text Pinning, Cross-Step Mask Reuse & Per-Step Sparsity Schedule**:
    - Pins ALL `ceil(prefix_len / 128)` text blocks on both query rows and key columns (`VLLM_OMNI_ADABSA_PIN_TEXT=1`, `VLLM_OMNI_ADABSA_PIN_TEXT_ROWS=1`), critical for official long Chinese 4K prompts (`103–120` Qwen3-VL tokens).
    - Reuses AdaBSA block-estimate masks from refresh steps (`VLLM_OMNI_ADABSA_MASK_REUSE="1,3"`, chunk-indexed for multi-chunk safety), cutting 3/5 `sparse_block_estimate` overhead completely (**-0.45 s/img**).
    - Supports per-step sparsity schedules (`VLLM_OMNI_ADABSA_STEP_SPARSITIES="0.0,0.85,0.85,0.86,0.86,0.86"`), keeping Step 0 100% dense (`AscendLaserAttention`) for global composition & Chinese prompt fidelity while raising Steps 1–5 sparsity cleanly.
15. **`kernels/08_npu_maskless_modulation.patch` — 100% Lossless Maskless Vectorized Modulation**:
    - Replaces masked Triton loops in all 4 `indexed_modulation.py` ops with maskless contiguous vectorization (`VLLM_OMNI_NPU_MOD_MASKLESS=1`, handling arbitrary row strides for `chunk(6)` AdaLN views + CANN `uint16` grid chunking) — **`1.67×` faster (`0.697 ms → 0.418 ms` / call, `-167 ms/img` 100% bit-exact lossless)**.
16. **`kernels/09_npu_zero_precopy_reverse_alltoall.patch` — 100% Lossless Zero-Precopy Reverse 4D All-to-All**:
    - Eliminates the redundant `119 MiB` pre-transpose copy inside reverse `all_to_all_4D` (`scatter_idx=1, gather_idx=2`) when `bs == 1` (`(1, P*S_local, H_local, D)` is already contiguous as `(P, S_local, H_local, D)`), saving **~35.7 GB/img** HBM bandwidth across 300 layers (**`-80..120 ms/img` 100% bit-exact lossless**, verified across `P=1,2,4,8`).

---

## 5. Controlled A/B Experiment Progression & Engineering Findings

Every optimization across **Round 1 (15 runs)** and **Round 2 (15 runs)** was A/B tested on `DevEnv_264285` (`4096×4096` PNG) and gated on independent bilingual CPU CLIPScore, 4K Laplacian sharpness, and full-image visual inspection before promotion (complete ledger in `/workspace/work/bench_results.json`):

| Exp ID | Configuration Summary | N (c) | Mean E2E (s) | Speedup | Stage0 / Key Telemetry | Peak HBM (GiB) | Bilingual CLIPScore_100 & 4K Sharpness | Gate / Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `baseline` | Official `USP=2` + DiT DLO AllGather offload | 5 (1) | `24.728` | `1.00×` | `denoise 18.22 / vae 6.06` | `35.82` | `[EN] 29.715` (N=5), `[ZH] 37.065` (N=2), Comb `31.815` | Baseline |
| `r1_exp1` / `r2_bf16` | **Lossless BF16** `TP=2` Zero-Offload + AdaLN CPU + `BF16_NZ` + LaserAttn + Fused VAE B32 | 3 (1) | `15.081` (`15.047` ZH) | `1.64×` | `stage0=14.825 / vae 0.37` | `54.76` | `[EN] 29.811` (`105.05%`, N=3) / `[ZH] 37.065` | **PASS** (`MODE=lossless`) |
| `r1_exp2` | Online INT8 `TP=2` Zero-Offload + `INT8_NZ(nk_t)` + LaserAttn + Fused VAE B32 | 3 (1) | `12.468` | `1.98×` | `denoise 11.79 / vae 0.37` | `43.07` | `[EN] 28.802` (`101.49%`, N=3) | **PASS** |
| `r1_exp3` | Online INT8 `USP=2` Zero-Offload + `INT8_NZ(nk_t)` + LaserAttn + Fused VAE B32 | 3 (1) | `11.855` | `2.09×` | `denoise 11.17 / vae 0.37` | `53.92` | `[EN] 27.823` (`98.05%`, N=3) | Promoted to `AdaBSA` |
| `r1_exp5b` | `r1_exp3` + `AdaBSA 2D` (`sp=0.75`) + `TASK_QUEUE=2` + `HCCL_AIV` + `ROPE_INPLACE` + Eager VAE B32 | 3 (1) | `10.207` | `2.42×` | `denoise 9.38 / vae 0.36` | `56.57` | `[EN] 30.371` (`107.03%`, N=3) | **PASS** |
| `r1_exp6` | `r1_exp5b` + old `OVERLAP_CHUNKS=2` (with `record_stream`) | 5 (1) | `23.619` | `1.05×` | HBM allocator thrashing | `63.99` | — | **REJECTED** (fixed in R2 `pipeline/04`) |
| `r1_exp8a` | All 12 R1 patches + `ADABSA_STRIDE=16` + `unset CPU_AFFINITY_CONF` | 5 (1) | `8.258` | `3.00×` | `post=0.124s` | `56.60` | `[EN] 12.690` (`42.71%`, black stripes) | **REJECTED** (`stride=16` MindIE-SD OOB) |
| `r1_final_30` | **Round 1 Winner** (12 patches, `sp=0.82`, `stride=8`, `unset CPU_AFFINITY_CONF`) | 30 (1) | `9.669` | `2.56×` | `stage0=9.435` | `56.56` | `[EN5] 29.922` (`100.70%`), `[EN30] 30.207` | R1 Baseline Winner |
| `R2-Exp1` | `+ kernels/07` (text pin + `MASK_REUSE="1,3"` + `0.60,0.85,0.85,0.90,0.90,0.90`) | 7 (1) | `8.771` | `2.82×` | `stage0=8.602` | `56.94` | Comb `32.555` (`102.33%`; EN `104.26%`, ZH `98.44%`) | **PASS** (showed Step-0 dense needed) |
| `R2-Exp2` | `+ kernels/08` + `BLOCK_CACHE="2:1-18,4:1-21,5:4-18"` (Cache-C2b) | 7 (1) | `7.724` | `3.20×` | `stage0=7.512` | `56.74` | Comb `31.146` (`97.90%`; ZH `96.12%`, haze/blur) | **HARD FAIL** (aborted `BLOCK_CACHE`) |
| **`R2-Exp3`** | **ALL 16 patches (`kernels/08+09` + Step-5-fresh `L0..20` `ATTN_CACHE="2:0-14,4:0-21"` + `0.0,0.85,0.85,0.86,0.86,0.86`)** | **7 (1)** | **`8.294`** | **`2.98×`** | **`stage0=8.102`** | **`56.74`** | **Comb `32.910` (`103.44%`!), `[EN] 104.96%`, `[ZH] 100.40%`, worst `-0.39`, 93–102% 4K sharp!** | **LOCKED R2 CHAMPION** |
| `R2-Exp4` | `R2-Exp3` + zero-zombie `pipeline/04` (`OVERLAP_CHUNKS=2`) + chunk-indexed `kernels/07` | 7 (1) | `8.336` | `2.97×` | `stage0=8.069` (`-33ms`), E2E `+42ms` | `57.06` | Verified `+0.31 GiB` zero-zombie fix (down from `63.996 GiB`) | Kept `OVERLAP=0` on 2-die A3 |
| `R2-Exp5a` | `ADABSA_2D=0` + checkerboard `ATTN_CACHE` (incl. Step 5 & `L21..49`) + `FFN_CACHE` | 7 (1) | `7.481` | `3.31×` | `stage0=7.378` | `58.60` | Comb `31.368` (`98.59%`, **-39% to -47% 4K blur**) | **REJECTED** (`ADABSA_2D=1` + Step-5 fresh mandatory) |
| `R2-Exp6` | `ADABSA_2D=1` + Step-5-fresh `ATTN+FFN` + `CACHE_QUANT=int8` | 7 (1) | `8.197` | `3.02×` | `+360ms` quant overhead + RGB Std haze | `57.00` | Contrast haze | **REJECTED** (`CACHE_QUANT=none`) |
| `R2-Exp7` | `ADABSA_2D=1` + exact BF16 `ATTN_CACHE="2:0-20+48-50,4:0-29+44-50"` (57 skips) | 7 (1) | `7.889` | `3.13×` | `stage0=7.714` | `57.84` | Comb `31.805` (`99.97%`), **BUT -39% to -51% 4K blur!** | **REJECTED** (isolated `L21..49` blur) |
| `R2-Exp8` | `ADABSA_2D=1` + Step-5-fresh `ATTN_CACHE="2:0-18,3:18-29+48-50,4:0-18"` + S3 `FFN_CACHE` + `0.87/0.88` | 7 (1) | **`7.884`** | **`3.14×`** | `stage0=7.732`, `7.381 img/min` | `58.50` | Comb `31.715` (`99.69%`; EN `100.24%`, ZH `98.58%`), 65–72% 4K sharp | **PASS** (Optional `MODE=fast` preset) |
| `R2-Exp9` | Strictly `L0..20` `ATTN_CACHE="2:0-21,4:0-21"` + S3 `FFN_CACHE="3:0-8+11+13"` + `0.87/0.88` | 7 (1) | `~8.03` | `3.08×` | `stage0=7.898` | `57.82` | Comb `31.532` (`99.11%`), worst `-3.93` (`p02`), 70–80% 4K sharp | Lost head-to-head vs `R2-Exp3` |
| **`r2_final_30`** | **Locked Round 2 Champion (`R2-Exp3`) — Full 30-Prompt Competition Run (`c=1`)** | **30 (1)** | **`8.391`** | **`2.95×`** | **`stage0=8.100`, `6.938 img/min`** | **`56.63`** | **`[EN30] 30.581` (`+0.374` vs R1!), `[EN5] 31.281` (`105.27%`, 5/5 beat baseline!)** | **30/30 FINAL PASS** |
| **`r2_final_zh4k`** | **Locked Round 2 Champion (`R2-Exp3`) — Official Chinese 4K Suite (`c=1`)** | **2 (1)** | **`8.363`** | **`2.96×`** | **`stage0=8.116`, `7.061 img/min`** | **`56.63`** | **`[ZH] 36.345` (`98.06%`, `img_cos=0.9612`), 95.3%–99.3% 4K sharp!** | **2/2 FINAL PASS** |
| **`r2_final_c2`** | **Locked Round 2 Champion (`R2-Exp3`) — Sustained `concurrency=2` (`p01..p06`)** | **6 (2)** | **`8.149/img`** | **`3.03×`** | **`48.892s` wall, `7.363 img/min`** | **`56.63`** | Verified identical server (`92.8% / 92.4%` AICore) | **6/6 FINAL PASS** |

### Key Negative Findings & Guardrails Locked in `start.sh`
- **NEVER set `VLLM_OMNI_ADABSA_STRIDE=16`**: MindIE-SD's `sparse_block_estimate.h:488` hardcodes `16 = sparseSize / 8`, causing out-of-bounds reads (`zero_rows=4096`, `NaN`) at `stride=16` (`CLIP 42.7%`). `start.sh` locks `VLLM_OMNI_ADABSA_STRIDE=8`.
- **ALWAYS `unset CPU_AFFINITY_CONF`**: Setting `CPU_AFFINITY_CONF=1` pins APIServer's 16-thread PNG and 16-thread `pybase64` pools to restricted ARM cores, regressing post-forward latency by `+150–200 ms/img`.
- **ALWAYS lock `VLLM_OMNI_ADABSA_2D=1`**: Disabling 2D spatial block locality (`ADABSA_2D=0`) saves `~276 ms` but causes `-37% to -47%` 4K Laplacian sharpness collapse across portraits, fur, and fine lattice textures (`R2-Exp5a`).
- **NEVER cache Step 5, `L21..49`, or multi-step `BLOCK_CACHE` for crisp 4K detail**: `BLOCK_CACHE` (`R2-Exp2`) drops timestep AdaLN conditioning; caching `L21..49` (`R2-Exp5a`/`R2-Exp7`) blurs high-frequency 4K synthesis by `-40% to -51%`; `CACHE_QUANT=int8` (`R2-Exp6`) adds `+360 ms` quant overhead and contrast haze. `MODE=turbo` strictly uses exact-BF16 pre-gate `ATTN_CACHE="2:0-14,4:0-21"` on `L0..20` only, keeping Steps `0, 1, 3, 5`, `L21..49`, all `300` MLPs, and all `300` AdaLN gates 100% fresh.
- **Lock `VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS=0` on 2-die A3**: Even after eliminating the `+21.4 GiB` zombie-HBM leak (`57.06 GiB` in `R2-Exp4`), 2-chunk 14-head AdaBSA overlap adds `+42 ms` E2E vs `OVERLAP=0` + `kernels/09` zero-precopy reverse A2A on 2 dies.
- **Skip 50-block DiT `ACLGraph` on 2-die A3**: Graph breaks around `_project_cached` and `_run_packed_attention` require ~37 GiB/die of persistent static buffers; `TASK_QUEUE_ENABLE=2` achieves `93.3%` mean AICore with `0` extra HBM.

---

## 6. Quality & 4K Visual Verification Summary

Independent evaluation conducted on CPU (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) using `openai/clip-vit-large-patch14` (`[EN]`) and `OFA-Sys/chinese-clip-vit-large-patch14` (`[ZH]`):
- **Full 30-Prompt English Set (`p01..p30`, `r2_final_30prompts_winner`)**: `30 / 30` valid exact `4096×4096` PNGs (`48.01 MiB` each), **Mean CLIPScore_100 = `30.581`** (`w=2.5` mean `0.7645`, Median `30.001`, Min `22.719`, Max `39.313`) — **`+0.374` higher than Round 1 (`30.207`)**.
- **Paired Bilingual Baseline Set (`p01..p05` + `zh4k-001/002` vs official baseline)**:
  - **Combined 7-Prompt Paired Mean**: **`32.728` vs `31.815` (`+0.913`, `102.87%` retention)**.
  - **`[EN]` Paired (`p01..p05`)**: **`31.281` vs `29.715` (`+1.566`, `105.27%` retention — ALL 5/5 prompts beat baseline!)**; `mean_img_clip_cos = 0.9128`, `mean_SSIM = 0.7703`, `mean_PSNR = 17.04 dB`.
  - **`[ZH]` Paired (`zh4k-001`, `zh4k-002`)**: **`36.345` vs `37.065` (`-0.720`, `98.06%`, `mean_img_clip_cos = 0.9612`, `mean_PSNR = 17.17 dB`)** — with **95.3% (`1570 vs 1648`)** and **99.3% (`1121 vs 1129`)** baseline 4K Laplacian sharpness (and `37.213 / 100.40%` on the identical-config `R2-Exp3` gate run).
- **Full 32-Image Visual Sanity Audit**: All 30 English + 2 official Chinese `4096×4096` PNGs inspected in full contact sheets — **32/32 razor-sharp and artifact-free**, preserving ultra-fine 4K textures (`zh4k-001` wet bricks, dripping eaves, bicycle spokes, steaming noodle shop, red umbrella; `zh4k-002` dual dive lights, magenta sea-fan lattice, sea turtle, silver fish, caustics), crisp typography (`SUMMIT`, `ATLAS BOOKS AND COFFEE`, `MAGNOLIA GRANDIFLORA`), watch gears (`p26`), Gothic vaults (`p22`), and Chinese ink wash + red seal (`p25`).

---

## 7. Reproduction Guide

### Option A: Apply All 16 Patches Directly Inside Official Ascend A3 Container

```bash
# 1. Verify and apply all 16 patches onto /vllm-workspace/vllm-omni (base commit eb8b991)
cd /workspace/work/deliverables
bash apply_all_patches.sh --apply
bash apply_all_patches.sh --status

# 2. Launch the optimized server (auto-detects /home/model_weights/MiniMax-H3-Image
#    or /workspace/MiniMax-H3-Image, and 1/2/4/8 Ascend A3 dies; default PORT=18089)
bash start.sh /home/model_weights/MiniMax-H3-Image
```

#### Multi-Die Auto-Scaling & Mode Options (`start.sh`)

```bash
# Default Round 2 Competition Champion (MODE=turbo, 8.39s c=1 / 8.15s c=2 on 2 dies;
# auto-scales 2->USP2, 4->USP4, 8->USP8):
bash start.sh /workspace/MiniMax-H3-Image

# Custom port (e.g., official Ascend-SACT port 9098):
bash start.sh /home/model_weights/MiniMax-H3-Image --port 9098

# Optional sub-8s speed preset (MODE=fast, R2-Exp8, 7.884s / 3.14x, 99.69% bilingual CLIP):
MODE=fast bash start.sh /workspace/MiniMax-H3-Image

# 100% lossless BF16 track (MODE=lossless, 15.08s / 1.64x on 2 dies, zero quantization/sparsity):
MODE=lossless bash start.sh /workspace/MiniMax-H3-Image

# High-throughput data-parallel serving on 4 or 8 A3 dies (e.g., 8 dies -> DP=2 x USP=4):
DP_SIZE=2 bash start.sh /workspace/MiniMax-H3-Image

# Dry-run inspection without touching NPUs:
NUM_NPUS=4 bash start.sh --dry-run
```

### Option B: Build Reproducible Competition Docker Image

```bash
cd /workspace/work/deliverables
docker build -f Dockerfile.competition -t minimax-h3-image-a3:competition .

docker run --rm --net=host --ipc=host --shm-size=16g \
  --device=/dev/davinci0 --device=/dev/davinci1 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /path/to/MiniMax-H3-Image:/home/model_weights/MiniMax-H3-Image:ro \
  minimax-h3-image-a3:competition
```

### Running the 30-Prompt + Official Chinese 4K Benchmarks & Quality Gates

```bash
# 1. Official 30-prompt 4096x4096 benchmark (1 warmup + 30 measured, produces benchmark.output)
python3 /workspace/work/eval/run_benchmark.py \
  --base-url http://127.0.0.1:18089 \
  --model MiniMaxAI/MiniMax-H3-Image \
  --prompts /workspace/work/eval/prompts_30.json \
  --num-prompts 30 --warmup 1 --concurrency 1 \
  --size 4096x4096 \
  --out-dir /workspace/work/runs/repro_30prompts \
  --output-report /workspace/work/runs/repro_30prompts/benchmark.output

# 2. Official long Chinese 4096x4096 benchmark (zh4k-001 & zh4k-002)
python3 /workspace/work/eval/run_benchmark.py \
  --base-url http://127.0.0.1:18089 \
  --model MiniMaxAI/MiniMax-H3-Image \
  --prompts /workspace/work/eval/prompts_zh4k_official.json \
  --num-prompts 2 --warmup 0 --concurrency 1 \
  --size 4096x4096 \
  --out-dir /workspace/work/runs/repro_zh4k \
  --output-report /workspace/work/runs/repro_zh4k/benchmark.output

# 3. Verify 30-prompt [EN] & official [ZH] CLIPScore on CPU (zero NPU contention)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 /workspace/work/eval/eval_clipscore.py \
  --clip-mode auto \
  --prompts /workspace/work/eval/prompts_30.json \
  --images-dir /workspace/work/runs/repro_30prompts/images \
  --num-prompts 30 --expected-size 4096x4096 \
  --output-json /workspace/work/runs/repro_30prompts/clipscore.json

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 /workspace/work/eval/eval_clipscore.py \
  --clip-mode auto \
  --prompts /workspace/work/eval/prompts_zh4k_official.json \
  --images-dir /workspace/work/runs/repro_zh4k/images \
  --baseline-dir /workspace/work/baseline_images \
  --num-prompts 2 --expected-size 4096x4096 \
  --output-json /workspace/work/runs/repro_zh4k/clipscore_zh.json
```
