#!/usr/bin/env bash
# Apply, verify, check status of, or revert all 23 Ascend A3 MiniMax-H3-Image
# optimization patches (pipeline/01..11 + kernels/01..12) against vLLM-Omni (base eb8b991).
#
# Usage:
#   bash apply_all_patches.sh [--repo <vllm-omni-dir>] [--apply|--check|--status|--revert]
#
# Environment:
#   VLLM_OMNI_REPO / VLLM_OMNI_DIR  Target vllm-omni repo root (default: /vllm-workspace/vllm-omni)

set -euo pipefail

REPO_DIR="${VLLM_OMNI_REPO:-${VLLM_OMNI_DIR:-/vllm-workspace/vllm-omni}}"
SCRIPT_PATH="${BASH_SOURCE[0]}"
if command -v readlink >/dev/null 2>&1; then
  SCRIPT_PATH="$(readlink -f "${SCRIPT_PATH}" 2>/dev/null || echo "${SCRIPT_PATH}")"
fi
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PATCH_ROOT="${SCRIPT_DIR}/patches"

# Exact verified application order (23 patches on base commit eb8b991):
#   pipeline/01..06 -> kernels/01..06 -> pipeline/07 -> kernels/07..09
#   -> pipeline/08 -> kernels/10 -> pipeline/09 -> pipeline/10 -> kernels/11 -> pipeline/11 -> kernels/12.
# Note: kernels/01b is intentionally omitted because pipeline/03 already adds
# minimax_h3_publish_denoise_progress() to pipeline_minimax_h3_image.py.
ALL_PATCHES=(
  "pipeline/01_npu_adaln_offload_and_fast_cache.patch"
  "pipeline/02_npu_vae_graphs_and_vectorized_blend.patch"
  "pipeline/03_pipeline_sync_free_and_progress_and_lazy_vision.patch"
  "pipeline/04_npu_ulysses_hccl_overlap.patch"
  "pipeline/05_serving_fast_png_and_ipc.patch"
  "pipeline/06_zero_copy_image_ipc_and_json.patch"
  "kernels/01_npu_attention_laser_and_rainfusion.patch"
  "kernels/02_npu_vae_fused_ops.patch"
  "kernels/03_npu_int8_nz_and_text_encoder_quant.patch"
  "kernels/04_npu_dit_fused_ops_and_compile.patch"
  "kernels/05_npu_eager_vae_batch_and_rope_inplace.patch"
  "kernels/06_npu_block_boundary_and_adabsa_zero_copy.patch"
  "pipeline/07_npu_selective_residual_cache.patch"
  "kernels/07_npu_adabsa_r2_text_pin_mask_reuse_schedule.patch"
  "kernels/08_npu_maskless_modulation.patch"
  "kernels/09_npu_zero_precopy_reverse_alltoall.patch"
  "pipeline/08_npu_async_a2a_rope_and_global_2d.patch"
  "kernels/10_npu_adabsa_r3_global2d_bsnd_layer_schedule.patch"
  "pipeline/09_serving_shm_pil_and_pooled_http_buf.patch"
  "pipeline/10_npu_fused_qk_rope_wire_and_shm_ring.patch"
  "kernels/11_npu_fused_triton_qk_norm_rope96_and_bsa_refresh.patch"
  "pipeline/11_fast_shared_storage_weight_load.patch"
  "kernels/12_npu_bsnd_pool_mask_and_taylor_cache.patch"
)

ACTION="--apply"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo)
      REPO_DIR="${2:?--repo requires a directory path}"
      shift 2
      ;;
    --repo=*)
      REPO_DIR="${1#--repo=}"
      shift
      ;;
    --apply|apply|--check|check|--status|status|--revert|revert)
      ACTION="$1"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--repo <vllm-omni-dir>] [--apply|--check|--status|--revert]"
      exit 0
      ;;
    *)
      echo "Usage: $0 [--repo <vllm-omni-dir>] [--apply|--check|--status|--revert]" >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "${REPO_DIR}" ]]; then
  echo "ERROR: target vllm-omni repo directory does not exist: ${REPO_DIR}" >&2
  exit 1
fi
REPO_DIR="$(cd "${REPO_DIR}" && pwd)"

for rel in "${ALL_PATCHES[@]}"; do
  if [[ ! -f "${PATCH_ROOT}/${rel}" ]]; then
    echo "ERROR: missing patch file: ${PATCH_ROOT}/${rel}" >&2
    exit 1
  fi
done

repo_git_apply() {
  if [[ -d "${REPO_DIR}/.git" || -f "${REPO_DIR}/.git" ]]; then
    git -c safe.directory='*' -C "${REPO_DIR}" apply "$@"
  else
    local parent_dir
    parent_dir="$(dirname "${REPO_DIR}")"
    GIT_CEILING_DIRECTORIES="${parent_dir}" git -c safe.directory='*' -C "${REPO_DIR}" apply "$@"
  fi
}

collect_patch_files() {
  local tmp_dir="$1"
  for rel in "${ALL_PATCHES[@]}"; do
    local p="${PATCH_ROOT}/${rel}"
    while IFS= read -r f; do
      [[ -n "${f}" && -f "${REPO_DIR}/${f}" && ! -f "${tmp_dir}/${f}" ]] || continue
      mkdir -p "${tmp_dir}/$(dirname "${f}")"
      cp -p "${REPO_DIR}/${f}" "${tmp_dir}/${f}"
    done < <(grep -E '^(\+\+\+|---) [ab]/' "${p}" | sed -E 's#^(\+\+\+|---) [ab]/##' | sort -u)
  done
  git -c safe.directory='*' -C "${tmp_dir}" init -q
}

case "${ACTION}" in
  --status|status)
    echo "=== Target repo: ${REPO_DIR} ==="
    git -c safe.directory='*' -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo "(non-git directory)"
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/omni_all23_status.XXXXXX")"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    collect_patch_files "${TMP_DIR}"
    declare -A STATES
    for (( i=${#ALL_PATCHES[@]}-1; i>=0; i-- )); do
      rel="${ALL_PATCHES[$i]}"
      p="${PATCH_ROOT}/${rel}"
      if git -c safe.directory='*' -C "${TMP_DIR}" apply --reverse "${p}" 2>/dev/null; then
        STATES["${rel}"]="APPLIED"
      elif git -c safe.directory='*' -C "${TMP_DIR}" apply --check "${p}" 2>/dev/null; then
        STATES["${rel}"]="READY"
      else
        STATES["${rel}"]="UNAPPLIED"
      fi
    done
    for rel in "${ALL_PATCHES[@]}"; do
      printf "  [%-9s] %s\n" "${STATES[${rel}]}" "${rel}"
    done
    ;;

  --check|check)
    # Verify full sequential application in an isolated temporary sandbox
    # without mutating REPO_DIR.
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/omni_all23_check.XXXXXX")"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    collect_patch_files "${TMP_DIR}"
    for rel in "${ALL_PATCHES[@]}"; do
      echo "[CHECK] ${rel}"
      git -c safe.directory='*' -C "${TMP_DIR}" apply "${PATCH_ROOT}/${rel}"
    done
    echo "ALL ${#ALL_PATCHES[@]} PATCHES CHECKED CLEANLY."
    ;;

  --apply|apply)
    # Stack-aware idempotency check in an isolated sandbox: detects both full
    # 22/22 application and partial/incremental upgrades (e.g. 21/22 -> 22/22).
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/omni_all23_idemp.XXXXXX")"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    collect_patch_files "${TMP_DIR}"
    declare -A ALREADY_APPLIED
    APPLIED_COUNT=0
    for (( i=${#ALL_PATCHES[@]}-1; i>=0; i-- )); do
      rel="${ALL_PATCHES[$i]}"
      if git -c safe.directory='*' -C "${TMP_DIR}" apply --reverse "${PATCH_ROOT}/${rel}" 2>/dev/null; then
        ALREADY_APPLIED["${rel}"]=1
        APPLIED_COUNT=$((APPLIED_COUNT + 1))
      else
        ALREADY_APPLIED["${rel}"]=0
      fi
    done
    if [[ "${APPLIED_COUNT}" == "${#ALL_PATCHES[@]}" ]]; then
      echo "ALL ${#ALL_PATCHES[@]} PATCHES ALREADY APPLIED."
      exit 0
    fi
    for rel in "${ALL_PATCHES[@]}"; do
      p="${PATCH_ROOT}/${rel}"
      if [[ "${ALREADY_APPLIED[${rel}]}" == "1" ]] || repo_git_apply --reverse --check "${p}" 2>/dev/null; then
        echo "[SKIP ALREADY APPLIED] ${rel}"
      else
        echo "[APPLY] ${rel}"
        repo_git_apply "${p}"
      fi
    done
    echo "ALL ${#ALL_PATCHES[@]} PATCHES APPLIED CLEANLY."
    ;;

  --revert|revert)
    for (( i=${#ALL_PATCHES[@]}-1; i>=0; i-- )); do
      rel="${ALL_PATCHES[$i]}"
      p="${PATCH_ROOT}/${rel}"
      if repo_git_apply --reverse --check "${p}" 2>/dev/null; then
        echo "[REVERT] ${rel}"
        repo_git_apply --reverse "${p}"
      else
        echo "[SKIP NOT APPLIED] ${rel}"
      fi
    done
    echo "ALL ${#ALL_PATCHES[@]} PATCHES REVERTED."
    ;;

  *)
    echo "Usage: $0 [--repo <vllm-omni-dir>] [--apply|--check|--status|--revert]" >&2
    exit 2
    ;;
esac
