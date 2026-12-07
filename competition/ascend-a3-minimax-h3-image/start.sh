#!/usr/bin/env bash
# Auto-scaling production launcher for optimized MiniMax-H3-Image on Huawei Ascend A3 (1/2/4/8 dies).
#
# Architecture (Round 5 Champion — 23-patch stack: pipeline/01..11 v2 + kernels/01..12):
#   - Default DP_MODE=1 (MODE=turbo / fast): Launches DP independent single-die USP=1 workers
#     (zero HCCL Ulysses AllToAll, UniProcDiffusionExecutor zero-IPC, TEXT_ENC_INT8=1 resident)
#     behind dp_proxy.py (zero-copy 4 MiB streaming, parallel shadow-warmup across all dies,
#     global fair FIFO least-in-flight load balancing) on PORT (default 18089), with cross-process
#     coordinated shared-storage loading (pipeline/11 v2, W=2, dead-shard pruning, POSIX_FADV_DONTNEED).
#   - DP_MODE=0 (or MODE=lossless): Launches a single multi-die USP/TP vllm-omni instance directly.
#
# Usage:
#   bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image [--port 18089] [--mode turbo|fast|lossless] [--dry-run]
#
# Key environment overrides:
#   MODEL_PATH / MODEL_DIR     Path to official MiniMax-H3-Image weights (or --model-dir / --model / $1)
#   SERVED_MODEL_NAME          OpenAI served model name (default: MiniMaxAI/MiniMax-H3-Image)
#   HOST / PORT                Bind host/port (default: 0.0.0.0 / 18089; or --port / --port=)
#   INIT_TIMEOUT               Orchestrator startup timeout in seconds (default: 1800)
#   STAGE_INIT_TIMEOUT         Per-stage startup timeout in seconds (default: 1800)
#   NUM_NPUS                   Override detected Ascend die count (1, 2, 4, or 8)
#   DP_MODE                    1 for multi-instance single-die DP+proxy (default for turbo/fast); 0 for single USP instance
#   MODE                       turbo (default) | fast | lossless (or --mode / --mode=)
#   AUTO_APPLY_PATCHES         1 to idempotently apply bundled 23 patches before launch (default: 1; skipped on --dry-run)
#   VLLM_OMNI_REPO             Target vllm-omni repo for auto-patch bootstrap (default: /vllm-workspace/vllm-omni)
#   MAX_INFLIGHT_PER_BACKEND   Per-backend concurrency cap in dp_proxy.py (default: 1)
#   SHADOW_WARMUP              1 to fan out first inference request to warm all dies in parallel (default: 1)
#   DRY_RUN                    1 to print resolved env + launch commands without starting server

# --- 1. Source Ascend CANN / ATB environment BEFORE enabling strict `set -u` ---
export PATH="/usr/local/python3.12.16/bin:${PATH}"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -f /usr/local/Ascend/cann-9.2.1/share/info/ascendnpu-ir/bin/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/cann-9.2.1/share/info/ascendnpu-ir/bin/set_env.sh
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
fi
for _lib in \
  /usr/local/Ascend/driver/lib64 \
  /usr/local/Ascend/driver/lib64/common \
  /usr/local/Ascend/driver/lib64/driver \
  /usr/local/python3.12.16/lib \
  /usr/local/lib; do
  if [[ -d "${_lib}" && ":${LD_LIBRARY_PATH:-}:" != *":${_lib}:"* ]]; then
    export LD_LIBRARY_PATH="${_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  fi
done

set -euo pipefail

# --- 2. Resolve model path & runtime defaults ---
usage() {
  cat <<'EOF'
Usage:
  bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image [options]

Options:
  --model-dir <path> | --model-dir=<path>   Path to official MiniMax-H3-Image weights
  --model <path>     | --model=<path>       Alias for --model-dir
  --model-path <path>| --model-path=<path>  Alias for --model-dir
  --port <port>      | --port=<port>        HTTP bind port (default: 18089)
  --host <host>      | --host=<host>        HTTP bind host (default: 0.0.0.0)
  --mode <mode>      | --mode=<mode>        turbo (default) | fast | lossless
  --dry-run                                 Print resolved launch commands without starting server
  -h, --help                                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --port=*)
      PORT="${1#--port=}"
      shift
      ;;
    --host)
      HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --host=*)
      HOST="${1#--host=}"
      shift
      ;;
    --mode)
      MODE="${2:?--mode requires a value}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#--mode=}"
      shift
      ;;
    --model-dir|--model|--model-path)
      MODEL_PATH="${2:?$1 requires a value}"
      shift 2
      ;;
    --model-dir=*)
      MODEL_PATH="${1#--model-dir=}"
      shift
      ;;
    --model=*)
      MODEL_PATH="${1#--model=}"
      shift
      ;;
    --model-path=*)
      MODEL_PATH="${1#--model-path=}"
      shift
      ;;
    *)
      if [[ -z "${MODEL_PATH:-}" ]]; then
        MODEL_PATH="$1"
      fi
      shift
      ;;
  esac
done

MODEL_PATH="${MODEL_PATH:-${MODEL_DIR:-${MODEL:-}}}"
if [[ -z "${MODEL_PATH}" ]]; then
  for cand in \
    /home/model_weights/MiniMax-H3-Image \
    /workspace/MiniMax-H3-Image \
    /models/MiniMax-H3-Image \
    /workspace/shared_assets/models/MiniMax/MiniMax-H3-Image \
    /data/MiniMax-H3-Image; do
    if [[ -d "${cand}" ]]; then
      MODEL_PATH="${cand}"
      break
    fi
  done
fi
MODEL_PATH="${MODEL_PATH:-/home/model_weights/MiniMax-H3-Image}"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-MiniMaxAI/MiniMax-H3-Image}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18089}"
INIT_TIMEOUT="${INIT_TIMEOUT:-1800}"
STAGE_INIT_TIMEOUT="${STAGE_INIT_TIMEOUT:-1800}"
MODE="${MODE:-turbo}"
DRY_RUN="${DRY_RUN:-0}"
VLLM_BIN="${VLLM_BIN:-vllm}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/python3.12.16/bin/python3}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || echo python3)"
fi
AUTO_APPLY_PATCHES="${AUTO_APPLY_PATCHES:-1}"
VLLM_OMNI_REPO="${VLLM_OMNI_REPO:-${VLLM_OMNI_DIR:-/vllm-workspace/vllm-omni}}"

SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  SCRIPT_PATH="$(readlink -f "${SCRIPT_PATH}" 2>/dev/null || echo "${SCRIPT_PATH}")"
fi
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PATCH_SCRIPT="${SCRIPT_DIR}/apply_all_patches.sh"
if [[ -z "${PROXY_SCRIPT:-}" ]]; then
  if [[ -f "${SCRIPT_DIR}/dp_proxy.py" ]]; then
    PROXY_SCRIPT="${SCRIPT_DIR}/dp_proxy.py"
  else
    PROXY_SCRIPT="${SCRIPT_DIR}/patches/pipeline/dp_proxy.py"
  fi
fi

# --- 3. Auto-detect Ascend NPU devices & host RAM headroom ---
resolve_device_ids() {
  if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
    echo "${ASCEND_RT_VISIBLE_DEVICES}" | tr ',' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | grep -v '^$'
    return
  fi
  if command -v npu-smi >/dev/null 2>&1; then
    local ids
    ids="$(npu-smi info -m 2>/dev/null | awk '$5 ~ /^Ascend/ && $3 ~ /^[0-9]+$/ {print $3}' || true)"
    if [[ -n "${ids}" ]]; then
      echo "${ids}"
      return
    fi
  fi
  echo "0"
  echo "1"
}

mapfile -t DETECTED_DEVICES < <(resolve_device_ids)
if [[ -n "${NUM_NPUS:-}" ]]; then
  NPUS="${NUM_NPUS}"
  if (( ${#DETECTED_DEVICES[@]} >= NPUS )); then
    DEVICE_IDS=("${DETECTED_DEVICES[@]:0:${NPUS}}")
  else
    mapfile -t DEVICE_IDS < <(seq 0 $((NPUS - 1)))
  fi
else
  DEVICE_IDS=("${DETECTED_DEVICES[@]}")
  NPUS="${#DEVICE_IDS[@]}"
  if (( NPUS == 0 )); then
    NPUS=2
    DEVICE_IDS=("0" "1")
  fi
fi

detect_host_ram_gib() {
  local limit_bytes=""
  for f in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory.max; do
    if [[ -r "${f}" ]]; then
      local val
      val="$(cat "${f}" 2>/dev/null || true)"
      if [[ "${val}" =~ ^[0-9]+$ ]] && (( val > 0 && val < 1125899906842624 )); then
        limit_bytes="${val}"
        break
      fi
    fi
  done
  if [[ -n "${limit_bytes}" ]]; then
    echo $(( limit_bytes / 1073741824 ))
    return
  fi
  awk '/MemTotal:/ {printf "%d\n", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo "128"
}

HOST_RAM_GIB="$(detect_host_ram_gib)"
DP_SIZE="${DP_SIZE:-1}"

if [[ -z "${DP_MODE:-}" ]]; then
  if [[ "${MODE}" == "turbo" || "${MODE}" == "fast" ]]; then
    DP_MODE=1
  else
    DP_MODE=0
  fi
fi

# Safety guard on constrained RAM containers with 4/8 dies: each USP=1 worker needs ~30 GiB Host RAM
if [[ "${DP_MODE}" == "1" ]] && (( NPUS > 2 )) && [[ -z "${FORCE_DP_MODE:-}" ]]; then
  NEED_RAM_GIB=$(( NPUS * 32 + 16 ))
  if (( HOST_RAM_GIB < NEED_RAM_GIB )); then
    echo "INFO: Host RAM (${HOST_RAM_GIB} GiB) < ${NEED_RAM_GIB} GiB for DP=${NPUS}; falling back to DP_MODE=0 (USP)." >&2
    DP_MODE=0
  fi
fi

# --- 4. MindIE-SD custom AscendC OPP & CANN 9.2.1 turbo environment ---
MINDIESD_OPP_DEFAULT="/usr/local/python3.12.16/lib/python3.12/site-packages/mindiesd/ops/vendors"
MINDIESD_OPP="${MINDIESD_OPP:-${MINDIESD_OPP_DEFAULT}}"
if [[ -d "${MINDIESD_OPP}" ]]; then
  OPP_PARTS=()
  for sub in customize_transformer aie_ascendc customize; do
    if [[ -d "${MINDIESD_OPP}/${sub}" ]]; then
      OPP_PARTS+=("${MINDIESD_OPP}/${sub}")
    fi
  done
  if [[ ${#OPP_PARTS[@]} -gt 0 ]]; then
    JOINED_OPP="$(IFS=:; echo "${OPP_PARTS[*]}")"
    export ASCEND_CUSTOM_OPP_PATH="${JOINED_OPP}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
  fi
fi

export PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"

# Keep ASCEND_LAUNCH_BLOCKING and CPU_AFFINITY_CONF UNSET so PNG + pybase64 worker pools use all ARM cores.
unset ASCEND_LAUNCH_BLOCKING
unset CPU_AFFINITY_CONF

export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-10000}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-256}"

# Shared lossless kernel, comm, VAE, weight-loader, and serving optimizations
export MINDIE_SD_FA_TYPE="${MINDIE_SD_FA_TYPE:-ascend_laser_attention}"
export VLLM_OMNI_H3_BLOCK_BOUNDARY_FUSE="${VLLM_OMNI_H3_BLOCK_BOUNDARY_FUSE:-1}"
export VLLM_OMNI_NPU_MOD_MASKLESS="${VLLM_OMNI_NPU_MOD_MASKLESS:-1}"
export VLLM_OMNI_NPU_MOD_MULTIROW="${VLLM_OMNI_NPU_MOD_MULTIROW:-8}"
export VLLM_OMNI_NPU_ROPE_INPLACE="${VLLM_OMNI_NPU_ROPE_INPLACE:-1}"
export VLLM_OMNI_NPU_TRITON_QK_ROPE="${VLLM_OMNI_NPU_TRITON_QK_ROPE:-2}"
export VLLM_OMNI_VAE_NPU_FUSED="${VLLM_OMNI_VAE_NPU_FUSED:-1}"
export VLLM_OMNI_VAE_NPU_FA="${VLLM_OMNI_VAE_NPU_FA:-1}"
export VLLM_OMNI_VAE_NPU_NZ="${VLLM_OMNI_VAE_NPU_NZ:-1}"
# Lock B=37 by default (~58 GiB HBM on USP=1, >3 GiB headroom vs 61.27 GiB; B=49 reaches 60.55 GiB).
export VLLM_OMNI_VAE_TILE_BATCH="${VLLM_OMNI_VAE_TILE_BATCH:-37}"
export VLLM_OMNI_VAE_DTYPE="${VLLM_OMNI_VAE_DTYPE:-bf16}"
export VLLM_OMNI_IMAGE_STREAM_JSON="${VLLM_OMNI_IMAGE_STREAM_JSON:-1}"
export VLLM_OMNI_SHM_PIL_IPC="${VLLM_OMNI_SHM_PIL_IPC:-0}"
export VLLM_OMNI_COORDINATED_WEIGHT_LOAD="${VLLM_OMNI_COORDINATED_WEIGHT_LOAD:-1}"

if [[ "${DP_MODE}" == "1" ]] && (( NPUS >= 2 )); then
  export VLLM_OMNI_NPU_A2A_ROPE_OVERLAP="${VLLM_OMNI_NPU_A2A_ROPE_OVERLAP:-0}"
  export VLLM_OMNI_WEIGHT_LOAD_WINDOW="${VLLM_OMNI_WEIGHT_LOAD_WINDOW:-2}"
  if [[ -z "${VLLM_OMNI_PNG_THREADS:-}" ]]; then
    if (( NPUS >= 4 )); then
      export VLLM_OMNI_PNG_THREADS=4
    else
      export VLLM_OMNI_PNG_THREADS=8
    fi
  fi
else
  export VLLM_OMNI_NPU_A2A_ROPE_OVERLAP="${VLLM_OMNI_NPU_A2A_ROPE_OVERLAP:-2}"
  export VLLM_OMNI_WEIGHT_LOAD_WINDOW="${VLLM_OMNI_WEIGHT_LOAD_WINDOW:-4}"
  export VLLM_OMNI_PNG_THREADS="${VLLM_OMNI_PNG_THREADS:-16}"
fi

# --- 5. Mode & optimization presets ---
EXTRA_FLAGS=()
ADDITIONAL_CFG='{"npu_vae_tile_graph":false,"npu_deterministic":false,"minimax_h3_reuse_refined_text":true}'

if [[ "${MODE}" == "turbo" || "${MODE}" == "fast" ]]; then
  ADABSA_STRIDE="${ADABSA_STRIDE:-8}"
  ADABSA_END_STEP="${ADABSA_END_STEP:-0}"
  OVERLAP_CHUNKS="${OVERLAP_CHUNKS:-0}"
  # Single-die USP=1 requires TEXT_ENC_INT8=1 (~43-44 GiB weights); USP>=2 defaults to BF16 unless overridden.
  if [[ "${DP_MODE}" == "1" ]] || (( NPUS == 1 )); then
    TEXT_ENC_INT8="${TEXT_ENC_INT8:-1}"
  else
    TEXT_ENC_INT8="${TEXT_ENC_INT8:-0}"
  fi

  export VLLM_OMNI_RF_KERNEL="${VLLM_OMNI_RF_KERNEL:-ada_bsa}"
  export VLLM_OMNI_ADABSA_2D="${VLLM_OMNI_ADABSA_2D:-1}"
  export VLLM_OMNI_ADABSA_STRIDE="${ADABSA_STRIDE}"
  export VLLM_OMNI_ADABSA_PIN_TEXT="${VLLM_OMNI_ADABSA_PIN_TEXT:-1}"
  export VLLM_OMNI_ADABSA_PIN_TEXT_ROWS="${VLLM_OMNI_ADABSA_PIN_TEXT_ROWS:-1}"
  export VLLM_OMNI_ADABSA_GLOBAL_2D="${VLLM_OMNI_ADABSA_GLOBAL_2D:-1}"
  export VLLM_OMNI_ADABSA_BSND="${VLLM_OMNI_ADABSA_BSND:-1}"
  export VLLM_OMNI_ADABSA_REFRESH_NPU_BSA="${VLLM_OMNI_ADABSA_REFRESH_NPU_BSA:-1}"
  export VLLM_OMNI_NPU_INT8_NZ="${VLLM_OMNI_NPU_INT8_NZ:-1}"
  export VLLM_OMNI_NPU_INT8_NZ_LAYOUT="${VLLM_OMNI_NPU_INT8_NZ_LAYOUT:-nk_t}"
  export VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS="${OVERLAP_CHUNKS}"

  if [[ "${MODE}" == "turbo" ]]; then
    # Round 5 Champion preset (Sprint 3 winner defaults; overridable by env)
    ADABSA_START_STEP="${ADABSA_START_STEP:-0}"
    ADABSA_SPARSITY="${ADABSA_SPARSITY:-0.85}"
    export VLLM_OMNI_ADABSA_BSND_POOL="${VLLM_OMNI_ADABSA_BSND_POOL:-1}"
    export VLLM_OMNI_ADABSA_BSND_POOL_STRIDE="${VLLM_OMNI_ADABSA_BSND_POOL_STRIDE:-2}"
    export VLLM_OMNI_H3_CACHE_PRESET="${VLLM_OMNI_H3_CACHE_PRESET:-t1_block}"
    export VLLM_OMNI_ADABSA_LAYER_SPARSITY="${VLLM_OMNI_ADABSA_LAYER_SPARSITY:-0:3-47=0.80;1-4:0-21=0.92,21-50=0.87;5:0-21=0.90,21-50=0.86}"
    export VLLM_OMNI_ADABSA_MASK_REUSE="${VLLM_OMNI_ADABSA_MASK_REUSE:-0-3:1;3-21:0;21-50:1,3}"
    export VLLM_OMNI_ADABSA_STEP_SPARSITIES="${VLLM_OMNI_ADABSA_STEP_SPARSITIES:-0.0,0.85,0.85,0.85,0.85,0.85}"
    export VLLM_OMNI_H3_CACHE_QUANT="${VLLM_OMNI_H3_CACHE_QUANT:-int8}"
  else
    # Conservative Round 4 lossless-attention preset
    ADABSA_START_STEP="${ADABSA_START_STEP:-1}"
    ADABSA_SPARSITY="${ADABSA_SPARSITY:-0.85}"
    unset VLLM_OMNI_H3_CACHE_PRESET VLLM_OMNI_ADABSA_LAYER_SPARSITY VLLM_OMNI_H3_FFN_CACHE VLLM_OMNI_H3_BLOCK_CACHE
    export VLLM_OMNI_ADABSA_BSND_POOL="${VLLM_OMNI_ADABSA_BSND_POOL:-0}"
    export VLLM_OMNI_ADABSA_MASK_REUSE="${VLLM_OMNI_ADABSA_MASK_REUSE:-1,3}"
    export VLLM_OMNI_ADABSA_STEP_SPARSITIES="${VLLM_OMNI_ADABSA_STEP_SPARSITIES:-0.0,0.85,0.85,0.86,0.86,0.86}"
    export VLLM_OMNI_H3_ATTN_CACHE="${VLLM_OMNI_H3_ATTN_CACHE:-2:0-14,4:0-21}"
    export VLLM_OMNI_H3_CACHE_QUANT="${VLLM_OMNI_H3_CACHE_QUANT:-none}"
  fi

  if [[ "${OVERLAP_CHUNKS}" -gt 0 ]]; then
    export VLLM_OMNI_NPU_ULYSSES_OVERLAP_SKIP_VERIFY="${VLLM_OMNI_NPU_ULYSSES_OVERLAP_SKIP_VERIFY:-1}"
    export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-1}"
  fi

  if [[ "${TEXT_ENC_INT8}" == "1" ]]; then
    QUANT_CFG='{"transformer":{"method":"int8"},"text_encoder":{"method":"int8"}}'
  else
    QUANT_CFG='{"transformer":{"method":"int8"}}'
  fi
  ATTN_CFG="{\"default\":{\"backend\":\"RAINFUSION_ATTN\",\"block_sparse\":{\"start_step\":${ADABSA_START_STEP},\"end_step\":${ADABSA_END_STEP},\"sparsity\":${ADABSA_SPARSITY}}}}"

  EXTRA_FLAGS+=(
    --diffusion-quantization-config "${QUANT_CFG}"
    --diffusion-attention-config "${ATTN_CFG}"
  )

elif [[ "${MODE}" == "lossless" ]]; then
  DP_MODE=0
  unset VLLM_OMNI_H3_CACHE_PRESET VLLM_OMNI_H3_BLOCK_CACHE VLLM_OMNI_H3_ATTN_CACHE VLLM_OMNI_H3_FFN_CACHE VLLM_OMNI_ADABSA_LAYER_SPARSITY
  export VLLM_OMNI_NPU_BF16_NZ="${VLLM_OMNI_NPU_BF16_NZ:-1}"
  export VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS="${OVERLAP_CHUNKS:-0}"
else
  echo "ERROR: unsupported MODE='${MODE}' (expected 'turbo', 'fast', or 'lossless')" >&2
  exit 2
fi

# --- 6. Idempotent 23-patch auto-bootstrap (runs ONCE before spawning any DP workers) ---
run_auto_patch_bootstrap() {
  if [[ "${AUTO_APPLY_PATCHES}" == "1" ]]; then
    if [[ -f "${PATCH_SCRIPT}" && -d "${VLLM_OMNI_REPO}" ]]; then
      echo "=== Auto-Patch Bootstrap (${PATCH_SCRIPT} --repo ${VLLM_OMNI_REPO} --apply) ==="
      bash "${PATCH_SCRIPT}" --repo "${VLLM_OMNI_REPO}" --apply
    else
      echo "INFO: Skipping auto-patch bootstrap (PATCH_SCRIPT='${PATCH_SCRIPT}', VLLM_OMNI_REPO='${VLLM_OMNI_REPO}')."
    fi
  fi
}

# --- 7A. Multi-Instance Single-Die DP=N (USP=1) + Streaming Reverse Proxy ---
if [[ "${DP_MODE}" == "1" ]] && (( NPUS >= 2 )); then
  BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-18190}"
  if (( PORT >= BACKEND_BASE_PORT && PORT < BACKEND_BASE_PORT + NPUS )); then
    BACKEND_BASE_PORT=$((PORT + 100))
  fi
  MAX_INFLIGHT_PER_BACKEND="${MAX_INFLIGHT_PER_BACKEND:-1}"
  SHADOW_WARMUP="${SHADOW_WARMUP:-1}"
  SHADOW_FLAG="--shadow-warmup"
  if [[ "${SHADOW_WARMUP}" == "0" ]]; then
    SHADOW_FLAG="--no-shadow-warmup"
  fi

  COMMON_ARGS=(
    serve "${MODEL_PATH}" --omni
    --served-model-name "${SERVED_MODEL_NAME}"
    --num-gpus 1
    --tensor-parallel-size 1
    --usp 1
    --text-encoder-tp-size 1
    --enforce-eager
    --init-timeout "${INIT_TIMEOUT}"
    --stage-init-timeout "${STAGE_INIT_TIMEOUT}"
    --additional-config "${ADDITIONAL_CFG}"
    "${EXTRA_FLAGS[@]}"
  )
  if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    COMMON_ARGS+=(${VLLM_EXTRA_ARGS})
  fi

  BACKENDS=()
  echo "=== MiniMax-H3-Image Ascend A3 Launch (Round 5 DP=${NPUS}, USP=1) ==="
  echo "MODE=${MODE} DP_MODE=1 NPUS=${NPUS} DEVICES=(${DEVICE_IDS[*]}) PORT=${PORT} HOST_RAM=${HOST_RAM_GIB}GiB"
  echo "MODEL_PATH=${MODEL_PATH} TE_INT8=${TEXT_ENC_INT8} VAE_B=${VLLM_OMNI_VAE_TILE_BATCH} PNG_T=${VLLM_OMNI_PNG_THREADS} WLOAD_W=${VLLM_OMNI_WEIGHT_LOAD_WINDOW}"
  echo "A1_POOL=${VLLM_OMNI_ADABSA_BSND_POOL:-0}/s${VLLM_OMNI_ADABSA_BSND_POOL_STRIDE:-1} CACHE_PRESET=${VLLM_OMNI_H3_CACHE_PRESET:-none} LAYER_SPARSITY=${VLLM_OMNI_ADABSA_LAYER_SPARSITY:-none} MASK_REUSE=${VLLM_OMNI_ADABSA_MASK_REUSE:-none}"
  for (( r=0; r<NPUS; r++ )); do
    bport=$((BACKEND_BASE_PORT + r))
    mport=$((29600 + r * 37))
    BACKENDS+=("http://127.0.0.1:${bport}")
    echo "WORKER[${r}]: ASCEND_RT_VISIBLE_DEVICES=${DEVICE_IDS[$r]} MASTER_PORT=${mport} ${VLLM_BIN} ${COMMON_ARGS[*]} --host 127.0.0.1 --port ${bport}"
  done
  BACKENDS_CSV="$(IFS=,; echo "${BACKENDS[*]}")"
  echo "PROXY: ${PYTHON_BIN} ${PROXY_SCRIPT} --host ${HOST} --port ${PORT} --backends ${BACKENDS_CSV} --max-inflight-per-backend ${MAX_INFLIGHT_PER_BACKEND} ${SHADOW_FLAG}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    exit 0
  fi

  if [[ ! -f "${PROXY_SCRIPT}" ]]; then
    echo "ERROR: dp_proxy.py not found at ${PROXY_SCRIPT}" >&2
    exit 1
  fi

  run_auto_patch_bootstrap

  COORD_DIR="$(mktemp -d /tmp/vllm_omni_dp_wload_XXXXXX)"
  WORKER_PIDS=()
  PROXY_PID=""

  cleanup_dp() {
    local rc=$?
    trap - EXIT INT TERM
    echo "=== Shutting down DP=${NPUS} proxy and workers ===" >&2
    touch "${COORD_DIR}/ABORT" 2>/dev/null || true
    if [[ -n "${PROXY_PID}" ]]; then kill -TERM "${PROXY_PID}" 2>/dev/null || true; fi
    for pid in "${WORKER_PIDS[@]:-}"; do
      kill -TERM "${pid}" 2>/dev/null || true
    done
    sleep 2
    if [[ -n "${PROXY_PID}" ]]; then kill -KILL "${PROXY_PID}" 2>/dev/null || true; fi
    for pid in "${WORKER_PIDS[@]:-}"; do
      kill -KILL "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    rm -rf "${COORD_DIR}" 2>/dev/null || true
    exit "${rc}"
  }
  trap cleanup_dp EXIT INT TERM

  for (( r=0; r<NPUS; r++ )); do
    bport=$((BACKEND_BASE_PORT + r))
    mport=$((29600 + r * 37))
    if [[ -n "${DP_LOG_DIR:-}" ]]; then
      mkdir -p "${DP_LOG_DIR}"
      (
        export ASCEND_RT_VISIBLE_DEVICES="${DEVICE_IDS[$r]}"
        export MASTER_PORT="${mport}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_DIR="${COORD_DIR}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_RANK="${r}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_SIZE="${NPUS}"
        exec "${VLLM_BIN}" "${COMMON_ARGS[@]}" --host 127.0.0.1 --port "${bport}"
      ) > "${DP_LOG_DIR}/worker_${r}.log" 2>&1 &
    else
      (
        export ASCEND_RT_VISIBLE_DEVICES="${DEVICE_IDS[$r]}"
        export MASTER_PORT="${mport}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_DIR="${COORD_DIR}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_RANK="${r}"
        export VLLM_OMNI_WEIGHT_LOAD_COORD_SIZE="${NPUS}"
        exec "${VLLM_BIN}" "${COMMON_ARGS[@]}" --host 127.0.0.1 --port "${bport}"
      ) &
    fi
    WORKER_PIDS+=("$!")
  done

  "${PYTHON_BIN}" "${PROXY_SCRIPT}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --backends "${BACKENDS_CSV}" \
    --max-inflight-per-backend "${MAX_INFLIGHT_PER_BACKEND}" \
    "${SHADOW_FLAG}" &
  PROXY_PID="$!"

  while true; do
    if ! kill -0 "${PROXY_PID}" 2>/dev/null; then
      echo "ERROR: dp_proxy exited unexpectedly" >&2
      exit 1
    fi
    for (( r=0; r<NPUS; r++ )); do
      if ! kill -0 "${WORKER_PIDS[$r]}" 2>/dev/null; then
        echo "ERROR: DP worker ${r} (pid=${WORKER_PIDS[$r]}) exited unexpectedly" >&2
        touch "${COORD_DIR}/ABORT" 2>/dev/null || true
        exit 1
      fi
    done
    sleep 2
  done
fi

# --- 7B. Single-Instance Launch (1 die USP=1, DP_MODE=0 USP, or MODE=lossless BF16) ---
if [[ "${MODE}" == "lossless" ]]; then
  if (( NPUS >= 8 )); then
    TP_SIZE=2; USP_SIZE=4; TE_TP_SIZE=8
  elif (( NPUS >= 4 )); then
    TP_SIZE=2; USP_SIZE=2; TE_TP_SIZE=4
  elif (( NPUS >= 2 )); then
    TP_SIZE=2; USP_SIZE=1; TE_TP_SIZE=2
  else
    TP_SIZE=1; USP_SIZE=1; TE_TP_SIZE=1
    EXTRA_FLAGS+=(--enable-layerwise-offload)
  fi
else
  if (( NPUS >= 8 )); then
    if (( DP_SIZE == 2 )); then
      TP_SIZE=1; USP_SIZE=4; TE_TP_SIZE=4
      EXTRA_FLAGS+=(--data-parallel-size 2)
    else
      TP_SIZE=1; USP_SIZE=8; TE_TP_SIZE=8
    fi
  elif (( NPUS >= 4 )); then
    if (( DP_SIZE == 2 )); then
      TP_SIZE=1; USP_SIZE=2; TE_TP_SIZE=2
      EXTRA_FLAGS+=(--data-parallel-size 2)
    else
      TP_SIZE=1; USP_SIZE=4; TE_TP_SIZE=4
    fi
  elif (( NPUS >= 2 )); then
    TP_SIZE=1; USP_SIZE=2; TE_TP_SIZE=2
  else
    # Single-die with TEXT_ENC_INT8=1 fits natively in ~58 GiB HBM (no CPU offload required!)
    TP_SIZE=1; USP_SIZE=1; TE_TP_SIZE=1
  fi
fi

CMD=(
  "${VLLM_BIN}" serve "${MODEL_PATH}" --omni
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --num-gpus "${NPUS}"
  --tensor-parallel-size "${TP_SIZE}"
  --usp "${USP_SIZE}"
  --text-encoder-tp-size "${TE_TP_SIZE}"
  --enforce-eager
  --init-timeout "${INIT_TIMEOUT}"
  --stage-init-timeout "${STAGE_INIT_TIMEOUT}"
  --additional-config "${ADDITIONAL_CFG}"
  "${EXTRA_FLAGS[@]}"
)
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  CMD+=(${VLLM_EXTRA_ARGS})
fi

echo "=== MiniMax-H3-Image Ascend A3 Launch (Single-Instance) ==="
echo "MODE=${MODE} DP_MODE=0 NPUS=${NPUS} TP=${TP_SIZE} USP=${USP_SIZE} TEXT_ENC_TP=${TE_TP_SIZE} PORT=${PORT}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "CMD: ${CMD[*]}"

if [[ "${DRY_RUN}" == "1" ]]; then
  exit 0
fi

run_auto_patch_bootstrap
exec "${CMD[@]}"
