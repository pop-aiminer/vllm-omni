# MiniMax-H3-Image Ascend A3 Optimization & Tuning Solution

## 1. Executive Summary

This submission optimizes **MiniMax-H3-Image** (`MiniMaxAI/MiniMax-H3-Image`, official weights unmodified) on **Huawei Ascend Atlas 800T A3** (`2 × Ascend910_9382` dies, `61.27 GiB` usable HBM per die / `122.55 GiB` total) using **vLLM-Omni** (base commit `eb8b991`, CANN `9.2.1`, `torch 2.10.0`, `torch_npu 2.10.0.post7`, MindIE-SD) for **4096×4096 PNG** text-to-image generation over the OpenAI-compatible `POST /v1/images/generations` endpoint (`num_inference_steps=6`, `guidance_scale=1`, `generator_device=cpu`).

Across the full **30-prompt 4096×4096** competition benchmark (`benchmark.output`), the **official long Chinese 4K prompt suite** (`zh4k-001`, `zh4k-002`), and **sustained `concurrency=2` serving**, our locked **Round 3 Final Champion 19-patch stack** (`pipeline/01..09` + `kernels/01..10`) achieves **`3.43×` single-stream speedup (`7.211 s`)** and **`3.49×` sustained `c=2` throughput (`7.093 s/img`, `8.459 img/min`)** while **exceeding baseline on BOTH bilingual CLIPScore (`100.70%` combined / `101.18%` ZH!) AND 4K Laplacian sharpness (`100.8%` overall / `103.3%` ZH!)**:

| Track / Configuration | E2E Mean (s) | E2E P50 (s) | E2E Min / Max (s) | Speedup vs Baseline | Throughput (img/min) | Peak HBM / Die (GiB) | Mean AICore | Paired Bilingual CLIPScore_100 (vs 31.815 Combined Ref) | 4K Laplacian Sharpness & 30-Prompt `[EN]` CLIP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Baseline** (`USP=2` + DiT DLO offload) | `24.728` | `24.759` | `24.250 / 24.993` | `1.00×` | `2.400` | `35.82 / 35.57` | `81.52% / 81.45%` | `31.815` (`[EN] 29.715`, `[ZH] 37.065`) | `100.0%` baseline ref |
| **Lossless BF16 Track** (`MODE=lossless`, `TP=2`, Zero-Offload + `BF16_NZ` + `LaserAttn` + Fused VAE) | `15.081` (`15.047` ZH) | `15.086` | `15.057 / 15.098` | **`1.64×`** | `3.931` (`3.953` ZH) | `54.76 / 54.12` | `89.47% / 89.47%` | `[EN] 29.811` vs `28.378` (**`105.05%`**, N=3) / `[ZH] 37.065` | 100% lossless BF16 |
| **Round 1 Winner** (12 patches, 30 prompts, `c=1`) | `9.669` | `9.652` | `9.585 / 9.803` | `2.56×` (`-60.9%`) | `6.043` (`297.85s` / 30) | `56.56 / 56.04` | `93.65% / 93.44%` | `[EN] 29.922` (`+0.207`, `100.70%`, N=5) | `[EN30] 30.207` (30/30 PASS) |
| **Round 2 Champion** (`R2-Exp3`, 16 patches, 30 prompts, `c=1`) | `8.391` (`stage0=8.100`) | `8.397` | `8.261 / 8.546` | `2.95×` (`-66.1%`) | `6.938` (`259.44s` / 30) | `56.63 / 56.24` | `93.25% / 93.36%` | `32.728` (`+0.913`, `102.87%`; `[EN] 105.27%`, `[ZH] 98.06%`) | `95.3%–99.3%` ZH sharp; `[EN30] 30.581` |
| **Round 3 Conservative Lossless-vs-R2 Preset (`MODE=fast`, `R3-Exp1b`, 7-prompt gate, `c=1`)** | `7.992` (`stage0=7.615`) | `7.991` | `7.913 / 8.129` | **`3.09×`** (`-67.7%`) | `7.325` | `56.95 / 56.64` | `91.8%` | **`32.893` (`+1.078`, `103.39%`!)** (`[EN] 104.16%`, `[ZH] 101.83%`) | **`97.3%`** overall (`101.3%` ZH!) |
| **Round 3 Final Champion (`MODE=turbo`, 19 patches, 30 prompts, `c=1`)** | **`7.211`** (`stage0=7.102`) | **`7.201`** | **`7.165 / 7.307`** | **`3.43×`** (`-70.8%`) | **`8.035`** (`224.02s` / 30) | **`56.98 / 56.44`** | **`91.63% / 91.77%`** | **`32.039` (`+0.224`, `100.70%`!)** (`[EN] 100.47%`, **`[ZH] 101.18%`**) | **`100.8%` 4K sharp** (`99.8%` EN, **`103.3%` ZH**); **`[EN30] 30.545` (30/30 PASS)** |
| **Round 3 Final Official Chinese 4K (`MODE=turbo`, `zh4k-001/002`, `c=1`)** | **`7.219`** (`stage0=7.134`) | `7.219` | `7.212 / 7.226` | **`3.43×`** | **`8.159`** (`489.57 img/hr`) | `56.98 / 56.48` | `79.6%` | **`[ZH] 37.503` vs `37.065` (`+0.438`, `101.18%`!, `img_cos=0.9546`)** | **`103.3%` 4K sharp** (`zh4k-001: 116.5%`, `zh4k-002: 90.1%`, 2/2 PASS) |
| **Round 3 Final Sustained `concurrency=2` (`MODE=turbo`, 6 prompts, `c=2`)** | **`7.093 / img`** | — | `42.558s` / 6 imgs | **`3.49×`** | **`8.459`** (`507.55 img/hr`) | `56.98 / 56.50` | `92.4%` | Verified identical server | **6/6 valid exact 4096×4096 PNGs** |

- **Reliability & Output Integrity**: `38 / 38` succeeded (`30/30` EN + `2/2` official ZH + `6/6` `c=2`), `0` failed, `38 / 38` valid exact `4096×4096` RGB PNGs (`48.01 MiB` each), ultra-tight variance (`std = 0.039 s` across 30 diverse English prompts; `std = 0.010 s` on official long Chinese prompts), and **`4.29 GiB` HBM headroom per die** (`56.98 / 56.44 GiB` vs `61.27 GiB` usable).
- **Serving Latency Breakthrough**: `pipeline/09` v2 (`_encode_png_uncompressed_fast` fused single-pass PNG+base64 + exact-`Content-Length` `StreamingResponse`) cuts post-forward serving overhead (`E2E - stage_0_gen`) from **`291 ms` (R2) → `109.5 ms` (`-181.5 ms` 100% bit-exact lossless)** across 30 prompts and **`85 ms`** on official ZH 4K!
- **Quality & 4K Sharpness Fidelity**: Independently verified on CPU (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) using `openai/clip-vit-large-patch14` (English) and `OFA-Sys/chinese-clip-vit-large-patch14` (Chinese):
  - **30-Prompt `[EN]` Mean CLIPScore_100 = `30.545`** (`median = 30.415`, `w=2.5` mean `0.7636`, **`+0.338` higher than Round 1** while **`-2.458 s/img` faster**!).
  - **Paired 7-Prompt Bilingual Retention = `100.70%` (`32.039 vs 31.815`, `+0.224`)** — BOTH `[EN]` (**`100.47%`**, `29.853 vs 29.715`) AND `[ZH]` (**`101.18%`**, `37.503 vs 37.065`) beat the official baseline!
  - **4K Laplacian Sharpness = `100.8%` overall** (`[EN] 99.8%`, **`[ZH] 103.3%`**), with **32 / 32 visual inspection PASS** and zero blur or artifacts.

---

## 2. Deliverables Inventory

All competition artifacts are self-contained under `/workspace/work/deliverables/` (LF-only line endings, verified clean-apply onto clean `eb8b991` archive with `0` diff vs the live benchmarked repository):

| File / Directory | Description |
| :--- | :--- |
| `start.sh` | Production auto-scaling server launcher supporting **1 / 2 / 4 / 8 Ascend A3 dies** (`DP_SIZE=2` on 4/8 dies), official default weights path `/home/model_weights/MiniMax-H3-Image` (auto-falling back to `/workspace/MiniMax-H3-Image`), `MODE=turbo` (default locked Round 3 Champion), `MODE=fast` (conservative Round 3 `R3-Exp1b` lossless-attention preset, `~7.9s`), `MODE=lossless` (100% BF16), MindIE-SD `ASCEND_CUSTOM_OPP_PATH`, CANN 9.2.1 tuning, and `--port` / `--mode` / `--model` / `--dry-run`. |
| `README.md` & `readme.me` | Byte-identical engineering report, 19-patch architecture guide, full Round 1 + Round 2 + Round 3 experiment ledger (38 runs), and reproduction instructions. |
| `benchmark.output` | Complete official 30-prompt `4096×4096` competition benchmark report (`r3_final_30prompts_winner`: `30/30` succeeded, **`7.211 s` mean E2E**, `224.021 s` total wall time, **`8.035 img/min` / `482.10 img/hr`**). |
| `Dockerfile.competition` | Reproducible Docker image definition based on `quay.io/ascend/vllm-omni:minimax-h3-image-a3` that applies and `py_compile`-verifies all **19 patches** across **29 modified/added Python files** at build time. |
| `apply_all_patches.sh` | Idempotent one-command patch manager (`--apply`, `--check`, `--status`, `--revert`) applying all 19 patches in exact verified order (`pipeline/01..06` → `kernels/01..06` → `pipeline/07` → `kernels/07..09` → `pipeline/08` → `kernels/10` → `pipeline/09`; `0` diff vs live benchmarked repo). |
| `patches/pipeline/01..09` | 9 modular pipeline, memory-placement, parallelism, async QKV A2A-RoPE overlap, global 2D permute, selective residual caching, IPC, and fused streaming PNG/base64 serving patches. |
| `patches/kernels/01..10` | 10 modular Ascend A3 operator, attention (`AscendLaserAttention` + Global-2D native BSND `AdaBSA`), quantization (`INT8_NZ`/`BF16_NZ`), VAE (`BF16_NZ B=37`), maskless modulation, and zero-precopy reverse collective patches. |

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
- **Upstream Reference Audit**: Audited `Ascend-SACT/MiniMax-H3-Image-NPU` (`2869e5c` snapshot) and `vllm_omni`'s `batched_packing.py`. Our 19-patch stack strictly supersedes the upstream Ascend-SACT patch while adopting its NPU LANCZOS resize guard (`pipeline/07`), `/home/model_weights/MiniMax-H3-Image` path convention, and launcher env hygiene (`VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HCCL_EXEC_TIMEOUT=3600`, `TOKENIZERS_PARALLELISM=false`). Confirmed `batched_packing.py` is inapplicable to `4096×4096` MiniMax-H3-Image (requires `step_execution` and would 4× attention + OOM 61.27 GiB HBM), whereas async-output + `pipeline/05..06/09` delivers `c=2` overlap (**`7.093 s/img`, `8.459 img/min`**) at zero extra HBM, and `DP_SIZE=2` scales cleanly on 4/8 dies.

---

## 4. Optimization Architecture (19 Modular Patches)

### 4.1 Pipeline, Memory Placement, Async Overlap, Caching & Serving (`patches/pipeline/01..09`)

1. **`pipeline/01_npu_adaln_offload_and_fast_cache.patch` — AdaLN CPU Offload & Sync-Free Projection Cache**:
   - Offloads `MiniMaxH3AdalnProj` (**24.22 GiB BF16**, exceeding `npu_quant_matmul`'s `out_features <= 65535` hardware limit) to CPU in exact BF16, hitting `ExactProjectionCache` (~55 MiB) on all 6 fixed PDD timesteps after warmup with a single CPU `gloo` batch vote per step (`prepare_batch_vote()`) and `MiniMaxH3RefinedText` step reuse.
   - **Impact**: Eliminates 6-step DiT layerwise DLO AllGather offload completely — DiT (`19.0 GiB/die` INT8 `USP=2` or `18.9 GiB/die` BF16 `TP=2`), Qwen3-VL Text Encoder (`23.4 GiB/die` BF16 `TP=2`), and Image VAE (`1.5 GiB/die`) all stay **100% HBM-resident** on 2 A3 dies.
2. **`pipeline/02_npu_vae_graphs_and_vectorized_blend.patch` — NPU VAE Runtime & Vectorized Bit-Exact Tile Blending**:
   - Scoped `allow_internal_format=False`/`jit_compile=False` for VAE runtime while preserving DiT `FRACTAL_NZ`; replaces `O(R×C)` nested Python `_blend()` (~6,700 kernel launches for `21×21 = 441` tiles) with bit-exact vectorized `_assemble_tiles_uniform()` (~10 ops).
3. **`pipeline/03_pipeline_sync_free_and_progress_and_lazy_vision.patch` — Sync-Free Denoise Loop, Progress Hook & Lazy Vision Tower**:
   - Publishes `minimax_h3_publish_denoise_progress(step, sigma, num_steps)` in `_denoise()`, keeps Qwen3-VL's unused `vision` tower lazily on CPU (**-1.2 GiB/die HBM**), skips redundant cross-rank text broadcasts when `text_encoder_tp_size == dit_world`, and adds sync-free `_unique_step_timesteps` + NPU RMSNorm mixed-dtype safety.
4. **`pipeline/04_npu_ulysses_hccl_overlap.patch` — Zero-Zombie-HBM Chunked NPU Ulysses HCCL Overlap (Opt-In)**:
   - Static staging buffers (`fwd_in`, `rev_in`) synchronized via `ev_fwd_in`/`ev_attn` with zero `.record_stream(side)` calls (`+0.31 GiB` vs `+21.4 GiB` zombie thrashing); kept opt-in (`OVERLAP_CHUNKS=0` on 2-die A3 where `pipeline/08` + `kernels/09` is strictly faster).
5. **`pipeline/05_serving_fast_png_and_ipc.patch` — Single-Pass Parallel Uncompressed PNG & Non-Blocking API Server**:
   - Single-pass row-aligned 16-thread `encode_png_uncompressed` with parallel O(1)-combined Adler-32 + CRC-32 checksums, fork-safe `_PNG_POOL`, `memoryview` msgpack encoding, `asyncio.to_thread` offloading, and 60 s worker shutdown grace.
6. **`pipeline/06_zero_copy_image_ipc_and_json.patch` — Zero-Copy SHM Image IPC, `LazyArrayImage` & Parallel JSON Response**:
   - Eliminates `aclrtMallocHost` + 48 MiB D2H sync on already-CPU pixels in `ipc.py`, enables `borrow_on_unpack=True` (`_SharedMemoryLease`), adds zero-copy `LazyArrayImage(PIL.Image.Image)` avoiding Pillow's 48→64→48 MiB RGB↔RGBX copies, and introduces pre-faulted PNG scratch reuse + 16-thread `pybase64`.
7. **`pipeline/07_npu_selective_residual_cache.patch` — Selective Per-Step / Per-Layer Residual Cache (`step_residual_cache.py`) & NPU LANCZOS Fix**:
   - Guided by `50 × 6` layer cosine probing on `zh4k-001` & `p01`, adds opt-in `VLLM_OMNI_H3_ATTN_CACHE` / `FFN_CACHE` / `BLOCK_CACHE` (flushing `kernels/06` `defer_gate` cleanly at range boundaries, per-request cleared before VAE decode) plus Ascend-SACT's NPU LANCZOS resize fix.
   - **Locked Round 3 Schedule (`VLLM_OMNI_H3_ATTN_CACHE="2:0-18,4:0-21"`, `CACHE_QUANT=none`, ZERO `FFN_CACHE`)**: Reuses exact-BF16 pre-gate attention residuals strictly on `L0..20` on alternating Steps `2` and `4` (39 attention skips), modulating every reused layer with the current step's exact AdaLN `gate_msa` while keeping **Steps `0, 1, 3, 5`, all `300` MLPs, all `300` AdaLN projections, and all `L21..49` 100% fresh**.
8. **`pipeline/08_npu_async_a2a_rope_and_global_2d.patch` — Bit-Exact Async `V`/`Q` Forward Ulysses A2A-RoPE Overlap & Global 1-Time 2D Permute Hook (Round 3, 100% Lossless)**:
   - **`ulysses_async_qkv_npu.py` + `ulysses.py` + `minimax_h3_blocks.py` (`VLLM_OMNI_NPU_A2A_ROPE_OVERLAP=2`)**: Overlaps `V` forward Ulysses All-to-All on a dedicated HCCL comm stream while `Q` RMSNorm+RoPE runs on the compute stream, and overlaps `Q` forward All-to-All while `K` RMSNorm+RoPE runs on the compute stream, followed by synchronous `K` All-to-All on compute (zero `work_k.wait()` host stall, static pre-allocated staging buffers, zero `.record_stream()`, verified bit-exact across `P=2/4/8`) — **`-143.7 ms/img` 100% bit-exact lossless**!
   - **`pipeline_minimax_h3_image.py` + `denoise_loop.py` (`VLLM_OMNI_ADABSA_GLOBAL_2D=1`)**: Permutes visual tokens AND `rope_table` into 2D `(8×8)` patch-block order ONCE before Step 0 (`n_cond == 0` T2I, cached per shape), exposes `minimax_h3_is_adabsa_pre_permuted()` for `kernels/10`, and unpermutes ONCE after Step 5 — eliminating 250+ per-layer 2D `index_select` / `scatter_` gather-scatters (**`-343 ms/img` 100% lossless** combined with `kernels/10`!).
9. **`pipeline/09_serving_shm_pil_and_pooled_http_buf.patch` — Fused Single-Pass PNG+Base64 & Zero-Copy Exact-`Content-Length` `StreamingResponse` (Round 3, 100% Lossless)**:
   - **`image_api_utils.py` (`_encode_png_uncompressed_fast` + `build_image_json_chunks`)**: 3-byte-aligns non-final IDAT chunks with `0..2` RFC 1951 empty stored deflate blocks (`0..10` bytes), letting every worker thread fuse `pybase64.b64encode` directly inside `fill_chunk` (**1 single `ThreadPoolExecutor` barrier instead of 2**), and moves the final 3.15 MiB chunk `crc32` off the main thread into worker `N-1` (main thread hashes only the 4-byte `total_adler`).
   - **`api_server.py` (`VLLM_OMNI_IMAGE_STREAM_JSON=1`)**: Eliminates the `67.1 MiB` contiguous `np.empty` allocation (`mmap` + 16,384 page faults + `munmap` TLB shootdown) and `64 MiB` memcpy by returning an async `StreamingResponse` over immutable ~4.2 MiB chunks with exact `Content-Length` (100% concurrency-safe for `c=2/4+` and bit-exact HTTP/1.1 response) — **cuts `E2E - stage_0_gen` from `291 ms` (R2) → `109.5 ms` (`-181.5 ms` lossless; `85 ms` on ZH 4K!)**.
   - **`serialization.py`**: Adds opt-in Hop-2 `/dev/shm` PIL IPC (`VLLM_OMNI_SHM_PIL_IPC=0` default, `=1` opt-in with single-threaded `np.copyto` + `madvise(MADV_WILLNEED)`) and opt-in encode timing diagnostics (`VLLM_OMNI_IMAGE_ENCODE_LOG=1`).

### 4.2 Ascend A3 Kernel, Attention, Quantization, VAE & Collective Optimizations (`patches/kernels/01..10`)

10. **`kernels/01_npu_attention_laser_and_rainfusion.patch` — `AscendLaserAttention` & 2D `AdaBSA`**: MindIE-SD `AscendLaserAttention` for dense attention and 2D spatially aware `AdaBSA` (`RAINFUSION_ATTN`, `stride=8`).
11. **`kernels/02_npu_vae_fused_ops.patch` — Fused Ascend VAE Decoder (`NPU_FA`)**: Fused `torch_npu` RMSNorm, RoPE, SwiGLU, and `VLLM_OMNI_VAE_NPU_FA=1`.
12. **`kernels/03_npu_int8_nz_and_text_encoder_quant.patch` — Online INT8 `FRACTAL_NZ (nk_t)`**: Dynamic W8A8 INT8 DiT quantization (`--diffusion-quantization-config '{"transformer":{"method":"int8"}}'`) with pre-formatted `FRACTAL_NZ` (`nk_t`) weights for Ascend Cube cores.
13. **`kernels/04_npu_dit_fused_ops_and_compile.patch` — `BF16_NZ`, Multi-Row `indexed_modulation` & Static Bucketing**: `FRACTAL_NZ` for lossless BF16 linear layers (`VLLM_OMNI_NPU_BF16_NZ=1`) and multi-row Triton `indexed_modulation`.
14. **`kernels/05_npu_eager_vae_batch_and_rope_inplace.patch` — Eager Batched VAE & In-Place RoPE**: Eager batched tile decode (`image_vae.py`, cutting 4096×4096 VAE from **6.062 s → 0.361 s**) unlocking `TASK_QUEUE_ENABLE=2`, plus `VLLM_OMNI_NPU_ROPE_INPLACE=1` saving ~35 GB/img HBM traffic.
15. **`kernels/06_npu_block_boundary_and_adabsa_zero_copy.patch` — DiT Block-Boundary Fusion & AdaBSA Zero-Copy Transpose**: Fuses block `i` trailing `indexed_gate` + block `i+1` leading `rms_norm_indexed_scale_shift` (**-294 Triton kernel launches/img**) and fuses `index_select + transpose` in 2D `AdaBSA`.
16. **`kernels/07_npu_adabsa_r2_text_pin_mask_reuse_schedule.patch` — Multi-Block Text Pinning, Cross-Step Mask Reuse & Per-Step Sparsity Schedule**: Pins all `ceil(prefix_len / 128)` text blocks on both query rows and key columns (`PIN_TEXT=1`, `PIN_TEXT_ROWS=1`), reuses AdaBSA masks across steps, and adds per-step sparsity schedules.
17. **`kernels/08_npu_maskless_modulation.patch` — 100% Lossless Maskless Vectorized Modulation**: Replaces masked Triton loops in all 4 `indexed_modulation.py` ops with maskless contiguous vectorization (`VLLM_OMNI_NPU_MOD_MASKLESS=1`) — **`1.67×` faster (`-167 ms/img` 100% bit-exact lossless)**.
18. **`kernels/09_npu_zero_precopy_reverse_alltoall.patch` — 100% Lossless Zero-Precopy Reverse 4D All-to-All**: Eliminates the redundant `119 MiB` pre-transpose copy inside reverse `all_to_all_4D` (`bs == 1`), saving **~35.7 GB/img** HBM traffic (**`-80..120 ms/img` 100% lossless**).
19. **`kernels/10_npu_adabsa_r3_global2d_bsnd_layer_schedule.patch` — Global-2D Native BSND `AdaBSA`, Step-0 Hybrid & Layer-Differentiated Sparsity, and Lossless `BF16_NZ B=37` VAE (Round 3)**:
    - **Clean-BNSD-Est + Native-BSND `AdaBSA` (`VLLM_OMNI_ADABSA_BSND=1`)**: Consumes `pipeline/08`'s globally pre-permuted tokens directly in native `BSND` layout (`input_layout="BSND"`, verified `cos=1.000000, max_diff=0.000000` vs `BNSD`!) while keeping `sparse_block_estimate` strictly on clean `BNSD`, eliminating 500+ `transpose(1,2).contiguous()` copies (**~118 GB/img** saved, **`-343 ms/img` 100% lossless** combined with `pipeline/08` + `VAE BF16_NZ B=37`!).
    - **Step-0 Hybrid & Layer-Differentiated Sparsity (`VLLM_OMNI_ADABSA_LAYER_SPARSITY`, `VLLM_OMNI_ADABSA_MASK_REUSE`)**: Keeps `L0..5` & `L45..49` dense (`AscendLaserAttention`) on Step 0 while applying gentle `0.75` AdaBSA on `L6..44`, pairs aggressive `0.90/0.88` sparsity + `mask_reuse=1` on layout layers `L0..20` with crisp `0.85` sparsity + `mask_reuse=1,3` on fine-detail layers `L21..49` — saving **`-516 ms/img`** while raising 4K sharpness to **`100.8%`**!
    - **Lossless `BF16_NZ B=37` VAE (`image_vae.py`, `VLLM_OMNI_VAE_NPU_NZ=1`, `VLLM_OMNI_VAE_TILE_BATCH=37`, `VLLM_OMNI_VAE_DTYPE=bf16`)**: Exact `37` divisor of `221` local tiles (zero tail underfill) + `FRACTAL_NZ` VAE linear weights cuts 4096×4096 VAE decode to **`338.2 ms` 100% lossless** (strictly faster than W8A8 dynamic quant VAE at `409–425 ms`).

---

## 5. Controlled A/B Experiment Progression (38 Logged Runs)

Every optimization across **Round 1 (15 runs)**, **Round 2 (14 runs)**, and **Round 3 (9 runs)** was A/B tested on `DevEnv_264285` (`4096×4096` PNG) and gated on independent bilingual CPU CLIPScore, 4K Laplacian sharpness, and full-image visual inspection before promotion (complete ledger in `/workspace/work/bench_results.json`):

| Exp ID | Configuration Summary | N (c) | Mean E2E (s) | Speedup | Stage0 / Key Telemetry | Peak HBM (GiB) | Bilingual CLIPScore_100 & 4K Sharpness | Gate / Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `baseline` | Official `USP=2` + DiT DLO AllGather offload | 5 (1) | `24.728` | `1.00×` | `denoise 18.22 / vae 6.06` | `35.82` | `[EN] 29.715` (N=5), `[ZH] 37.065` (N=2), Comb `31.815` | Baseline |
| `r1_exp1` / `r2_bf16` | **Lossless BF16** `TP=2` Zero-Offload + AdaLN CPU + `BF16_NZ` + LaserAttn + Fused VAE | 3 (1) | `15.081` (`15.047` ZH) | `1.64×` | `stage0=14.825 / vae 0.37` | `54.76` | `[EN] 29.811` (`105.05%`, N=3) / `[ZH] 37.065` | **PASS** (`MODE=lossless`) |
| `r1_exp3` | Online INT8 `USP=2` Zero-Offload + `INT8_NZ(nk_t)` + LaserAttn + Fused VAE | 3 (1) | `11.855` | `2.09×` | `denoise 11.17 / vae 0.37` | `53.92` | `[EN] 27.823` (`98.05%`, N=3) | Promoted to `AdaBSA` |
| `r1_exp8a` | All 12 R1 patches + `ADABSA_STRIDE=16` + `unset CPU_AFFINITY_CONF` | 5 (1) | `8.258` | `3.00×` | `post=0.124s` | `56.60` | `[EN] 12.690` (`42.71%`, black stripes) | **REJECTED** (`stride=16` OOB) |
| `r1_final_30` | **Round 1 Winner** (12 patches, `sp=0.82`, `stride=8`) | 30 (1) | `9.669` | `2.56×` | `stage0=9.435`, `6.043 img/min` | `56.56` | `[EN5] 29.922` (`100.70%`), `[EN30] 30.207` | R1 Winner |
| `R2-Exp2` | `+ kernels/08` + `BLOCK_CACHE="2:1-18,4:1-21,5:4-18"` | 7 (1) | `7.724` | `3.20×` | `stage0=7.512` | `56.74` | Comb `31.146` (`97.90%`, ZH `96.12%`, blur) | **REJECTED** (aborted `BLOCK_CACHE`) |
| `R2-Exp5a` / `R2-Exp7` | `ADABSA_2D=0` or `L21..49` `ATTN_CACHE` ablations | 7 (1) | `7.481 / 7.889` | `3.31 / 3.13×` | `stage0=7.378 / 7.714` | `58.6 / 57.8` | **-39% to -51% 4K Laplacian blur** | **REJECTED** (`2D=1` & `L21..49` fresh mandatory) |
| `r2_final_30` | **Round 2 Champion (`R2-Exp3`, 16 patches)** — Full 30-Prompt (`c=1`) | 30 (1) | `8.391` | `2.95×` | `stage0=8.100`, `6.938 img/min` | `56.63` | `[EN30] 30.581`, Comb `102.87%`, `95–99%` ZH sharp | R2 Champion (`c=2`: `8.149s/img`) |
| `R3-Exp1a` | `R2-Exp3` + `pipeline/08` (`A2A_ROPE_OVERLAP=1`) + `pipeline/09` v1 | 7 (1) | `8.592` | `2.88×` | `stage0=7.958` (**`-144ms` lossless**); v1 GIL convoy `+280ms` | `57.12` | Identical RGB Stds | Kept `p08`; fixed `p09` in v2 |
| `R3-Exp1b` | **Round 3 Full Lossless Stack (`p08` + `k10` Global2D+BSND + `VAE BF16_NZ B=37`)** | 7 (1) | **`7.992`** | **`3.09×`** | **`stage0=7.615` (`-487ms` 100% lossless vs R2!)** | **`56.95`** | **Comb `32.893` (`103.39%`!), ZH `101.83%`, `97.3%` 4K sharp (`101.3%` ZH!)** | **PASS** (Optional `MODE=fast` preset) |
| `R3-Exp2a` | `R3-Exp1b` + `A2A_ROPE=2` + Step-0 Hybrid `0:8-44=0.70` + Layer-Diff `0.88/0.85` | 7 (1) | `7.783` | `3.18×` | `stage0=7.296` (`-806ms` vs R2) | `56.97` | Comb `32.372` (`101.75%`), ZH `99.03%`, **`99.5%` 4K sharp** | **PASS** |
| `R3-Exp2b` | `R3-Exp2a` + `0:6-45=0.75;0.90/0.85` + `ATTN="2:0-18,4:0-21"` + S3 `FFN="3:0-8+11+13"` | 7 (1) | `7.376` | `3.35×` | `stage0=7.066` | `57.92` | CLIP `100.51%`, **BUT 4K sharpness dropped `99.5% → 80.8%`!** | **REJECTED** (isolated `FFN_CACHE` softness) |
| `R3-Exp2c` | Identical to `R3-Exp2b` with **ZERO `FFN_CACHE`** (all 300 MLPs fresh!) | 7 (1) | **`7.266`** | **`3.40×`** | `stage0=7.099`, `8.005 img/min` | **`56.95`** | **Comb `32.681` (`102.72%`!), EN `103.91%`, ZH `100.35%`, `99.5%` 4K sharp!** | **LOCKED R3 CHAMPION CONFIG** |
| **`r3_final_30`** | **Locked Round 3 Champion (`R3-Exp2c + p09 v2`, 19 patches) — 30-Prompt (`c=1`)** | **30 (1)** | **`7.211`** | **`3.43×`** | **`stage0=7.102` (`E2E-gen=109.5ms`, `-181.5ms` via `p09 v2`!), `8.035 img/min`** | **`56.98`** | **`[EN30] 30.545`, Comb `32.039` (`100.70%`), `[EN] 100.47%`, `99.8%` EN 4K sharp!** | **30/30 FINAL PASS** |
| **`r3_final_zh4k`** | **Locked Round 3 Champion (19 patches) — Official Chinese 4K Suite (`c=1`)** | **2 (1)** | **`7.219`** | **`3.43×`** | **`stage0=7.134` (`E2E-gen=85ms`!), `8.159 img/min`** | **`56.98`** | **`[ZH] 37.503` vs `37.065` (`+0.438`, `101.18%`!), `103.3%` ZH 4K sharp!** | **2/2 FINAL PASS** |
| **`r3_final_c2`** | **Locked Round 3 Champion (19 patches) — Sustained `concurrency=2` (`p01..p06`)** | **6 (2)** | **`7.093/img`** | **`3.49×`** | **`42.558s` wall, `8.459 img/min` (`507.55 img/hr`!)** | **`56.98`** | Verified identical server (`92.4%` AICore) | **6/6 FINAL PASS** |

### Key Negative Findings & Guardrails Locked in `start.sh`
- **NEVER set `VLLM_OMNI_ADABSA_STRIDE=16`**: MindIE-SD's `sparse_block_estimate.h:488` hardcodes `16 = sparseSize / 8`, causing OOB reads (`CLIP 42.7%`). Locked at `STRIDE=8`.
- **ALWAYS `unset CPU_AFFINITY_CONF`**: Pinning `CPU_AFFINITY_CONF=1` throttles APIServer's 16-thread PNG+base64 worker pool (`+150–200 ms/img`).
- **ALWAYS lock `VLLM_OMNI_ADABSA_2D=1`**: Disabling 2D block locality collapses 4K sharpness by `-37% to -47%` (`R2-Exp5a`). With `pipeline/08` + `kernels/10`, Global 1-Time 2D Permute + Native BSND recovers the entire layout-transform cost **100% losslessly**!
- **NEVER use `FFN_CACHE`, Step-5 cache, `L21..49` cache, or `BLOCK_CACHE`**: Even isolated Step-3 `L0..13` `FFN_CACHE` drops 4K sharpness from `99.5% → 80.8%` (`R3-Exp2b`), while `R3-Exp2c` (ZERO `FFN_CACHE`) runs **faster** (`7.266 s` vs `7.376 s`) at **`-0.98 GiB` lower HBM** and **`100.8%` 4K sharpness**.
- **NEVER quantize VAE to W8A8 dynamic INT8 on A3**: Microbenchmarks (`bench_r3_ops`) proved W8A8 dynamic quant VAE (`409–425 ms`) is slower than **100% lossless `BF16_NZ B=37` VAE (`338.2 ms`)**.
- **NEVER chunk `pybase64` into tiny 96 KiB loops or reuse mutable `memoryview` via `BackgroundTask`**: Causes a 512-iteration Python GIL convoy (`+280 ms` in `R3-Exp1a`) and async `uvicorn` `transport.write` races under `c=2`. `pipeline/09` v2 uses 1 fused C NEON `b64encode` call per worker + immutable chunks in `StreamingResponse` with exact `Content-Length`.
- **Lock `VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS=0` on 2-die A3**: `pipeline/08` (`A2A_ROPE_OVERLAP=2`) + `kernels/09` zero-precopy reverse A2A outperforms 2-chunk overlap on 2 dies with zero AIV contention.

---

## 6. Quality & 4K Visual Verification Summary

Independent evaluation conducted on CPU (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`) using `openai/clip-vit-large-patch14` (`[EN]`) and `OFA-Sys/chinese-clip-vit-large-patch14` (`[ZH]`, 512-token long Chinese context):
- **Full 30-Prompt English Set (`p01..p30`, `r3_final_30prompts_winner`)**: `30 / 30` valid exact `4096×4096` PNGs (`48.01 MiB` each), **Mean CLIPScore_100 = `30.545`** (`median = 30.415`, `min = 21.236`, `max = 36.234`, `w=2.5` mean `0.7636`) — **`+0.338` higher than Round 1 (`30.207`)** while **`-2.458 s/img` faster**!
- **Paired Bilingual Baseline Set (`p01..p05` + `zh4k-001/002` vs `24.728 s` official baseline)**:
  - **Combined 7-Prompt Paired Mean**: **`32.039` vs `31.815` (`+0.224`, `100.70%` retention, worst prompt `-0.822`)** | **Overall `4K_Sharp = 100.8%` (`min = 88.3%`)**.
  - **`[EN]` Paired (`p01..p05`)**: **`29.853` vs `29.715` (`+0.138`, `100.47%` retention)** | **`4K_Sharp = 99.8%` (`min = 88.3%`)**.
  - **`[ZH]` Paired (`zh4k-001`, `zh4k-002`)**: **`37.503` vs `37.065` (`+0.438`, `101.18%` retention!! `mean_img_clip_cos = 0.9546`)** — `zh4k-001: 38.16 (+1.42, 116.5% sharp)`, `zh4k-002: 36.85 (-0.54, 90.1% sharp)` | **`4K_Sharp = 103.3%`!**
- **Full 32-Image Visual Sanity Audit**: All 30 English + 2 official Chinese `4096×4096` PNGs inspected in full contact sheets (`r3_final_30prompts_gallery.jpg`, `r3_final_gate7_preview.jpg`) — **32/32 razor-sharp and artifact-free**, preserving ultra-fine 4K textures (`zh4k-001` wet bricks, dripping eaves, bicycle spokes, steaming noodle shop, red umbrella; `zh4k-002` dual dive lights, magenta sea-fan lattice, sea turtle, silver fish, caustics), crisp typography (`"ATLAS BOOKS AND COFFEE"`, `"MAGNOLIA GRANDIFLORA"`, `"SUMMIT"`), watch gears, snow leopard, Gothic vaults, and Chinese ink-wash landscape.

---

## 7. Reproduction Guide

### Option A: Apply All 19 Patches Directly Inside Official Ascend A3 Container

```bash
# 1. Verify and apply all 19 patches onto /vllm-workspace/vllm-omni (base commit eb8b991)
cd /workspace/work/deliverables
bash apply_all_patches.sh --apply
bash apply_all_patches.sh --status

# 2. Launch the optimized server (auto-detects /home/model_weights/MiniMax-H3-Image
#    or /workspace/MiniMax-H3-Image, and 1/2/4/8 Ascend A3 dies; default PORT=18089)
bash start.sh /home/model_weights/MiniMax-H3-Image
```

#### Multi-Die Auto-Scaling & Mode Options (`start.sh`)

```bash
# Default Round 3 Final Champion (MODE=turbo, 7.211s c=1 / 7.093s c=2 on 2 dies;
# auto-scales 2->USP2, 4->USP4, 8->USP8):
bash start.sh /home/model_weights/MiniMax-H3-Image

# Custom port (e.g., official Ascend-SACT port 9098):
bash start.sh /home/model_weights/MiniMax-H3-Image --port 9098

# Conservative Round 3 lossless-attention preset (MODE=fast, R3-Exp1b + p09v2, ~7.9s, 103.4% CLIP):
MODE=fast bash start.sh /home/model_weights/MiniMax-H3-Image

# 100% lossless BF16 track (MODE=lossless, zero quantization/sparsity):
MODE=lossless bash start.sh /home/model_weights/MiniMax-H3-Image

# High-throughput data-parallel serving on 4 or 8 A3 dies (e.g., 8 dies -> DP=2 x USP=4):
DP_SIZE=2 bash start.sh /home/model_weights/MiniMax-H3-Image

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
