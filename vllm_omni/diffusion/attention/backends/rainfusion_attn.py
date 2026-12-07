# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import functools
import inspect
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    PackedPaddingMetadata,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available

logger = init_logger(__name__)

# The rf_v2 kernel only implements a 128-token block.
_BLOCK_SIZE = 128

# Below this many video blocks, the pooling and gather that block selection adds
# cost more than the QK work it removes, so stay dense.
_MIN_VIDEO_BLOCKS = 32

# rf_v2's ``input_layout`` describes the caller's tensors, and everything below
# slices the sequence on dim 1. vLLM-Omni diffusion attention hands the impl
# [B, S, N, D], so that is the only layout this backend accepts.
_INPUT_LAYOUT = "BSND"

# rf_v2 precision mode: 0 = high precision, 1 = high performance. Kept at the
# precise setting because the sparsity knob is the intended perf lever, and on
# A5 devices the kernel is routed to rf_v3, which overrides this anyway.
_INNER_PRECISE = 0

# Bounded cache for single-frame (T=1) multi-span permutations so 50 layers x 6 steps
# do not rebuild the same 16k-token index permutation 300 times per 4096x4096 image.
_RF_SINGLE_FRAME_PERM_CACHE: OrderedDict[
    tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]
] = OrderedDict()
_RF_PERM_CACHE_MAX = 16

_ADABSA_DIAG_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ADABSA_2D_NBR_CACHE: dict[tuple, torch.Tensor] = {}
_BSND_POOL_TRITON_KERNEL: Any = None
_BSND_SPLIT2_TRITON_KERNEL: Any = None
_BSND_YPOOL4_TRITON_KERNEL: Any = None
_BSND_POOL_TRITON_UNSUPPORTED: bool = False


def _get_cached_diag_indices(
    num_blocks: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (diag, prev_clamped, next_clamped) [1, 1, N, 1] int64 tensors for scatter_."""
    key = (num_blocks, str(device))
    cached = _ADABSA_DIAG_CACHE.get(key)
    if cached is None:
        base = torch.arange(num_blocks, device=device, dtype=torch.long)
        diag = base.view(1, 1, num_blocks, 1)
        prev_idx = (base - 1).clamp(min=0).view(1, 1, num_blocks, 1)
        next_idx = (base + 1).clamp(max=max(0, num_blocks - 1)).view(1, 1, num_blocks, 1)
        cached = (diag, prev_idx, next_idx)
        if len(_ADABSA_DIAG_CACHE) >= 32:
            _ADABSA_DIAG_CACHE.clear()
        _ADABSA_DIAG_CACHE[key] = cached
    return cached


def _get_cached_2d_neighbor_indices(
    num_blocks: int,
    device: torch.device,
    *,
    w_blk: int = 0,
    pin_2d_mode: str = "7nbr",
    has_straddle: bool = False,
    keep_diag: bool = True,
    keep_tridiag: bool = True,
) -> torch.Tensor | None:
    """Return cached [1, 1, N, K] int64 column indices for single-scatter 2D neighbor pinning.

    In 2D-tiled 8x16 blocks (``w_blk = W_tok // 16 = 8`` at 4K), horizontal neighbors are
    ``+-1`` and vertical ``y=256*k`` neighbors are ``+-w_blk``. When ``prefix_len % 128 != 0``,
    every 8x16 visual block straddles two AdaBSA blocks, so bottom-edge ``y=7`` tokens and
    top-edge ``y=0`` tokens directly across ``y=256*k`` also couple at exact offset
    ``+-(w_blk - 1)``. Pinning ``{0, +-1, +-w_blk, +-(w_blk - 1)}`` in one ``scatter_``
    eliminates horizontal ``y=256*k`` seams across all prefix lengths.
    """
    mode = pin_2d_mode.strip().lower()
    use_2d = w_blk >= 2 and mode not in ("0", "off", "false", "none", "tridiag")
    use_straddle_vert = use_2d and has_straddle and mode in ("7nbr", "auto", "1", "true", "on")
    use_tridiag_only = (not use_2d) and keep_tridiag and has_straddle
    key = (num_blocks, str(device), w_blk if use_2d else 0, use_straddle_vert, keep_diag, use_tridiag_only)
    cached = _ADABSA_2D_NBR_CACHE.get(key)
    if cached is not None:
        return cached
    offsets: list[int] = []
    if keep_diag:
        offsets.append(0)
    if use_2d:
        offsets.extend((-1, 1, -w_blk, w_blk))
        if use_straddle_vert:
            offsets.extend((-(w_blk - 1), w_blk - 1))
    elif use_tridiag_only:
        offsets.extend((-1, 1))
    if not offsets:
        return None
    # Preserve order while deduplicating (e.g. w_blk == 2 -> w_blk - 1 == 1).
    uniq_offsets = list(dict.fromkeys(offsets))
    base = torch.arange(num_blocks, device=device, dtype=torch.long)
    max_col = max(0, num_blocks - 1)
    cols = torch.stack([(base + o).clamp(0, max_col) for o in uniq_offsets], dim=-1)
    cols = cols.view(1, 1, num_blocks, len(uniq_offsets)).contiguous()
    if len(_ADABSA_2D_NBR_CACHE) >= 64:
        _ADABSA_2D_NBR_CACHE.clear()
    _ADABSA_2D_NBR_CACHE[key] = cols
    return cols


def _get_bsnd_qk_pool_triton_kernel() -> Any:
    global _BSND_POOL_TRITON_KERNEL, _BSND_POOL_TRITON_UNSUPPORTED
    if _BSND_POOL_TRITON_KERNEL is not None or _BSND_POOL_TRITON_UNSUPPORTED:
        return _BSND_POOL_TRITON_KERNEL
    try:
        from vllm.triton_utils import tl, triton

        @triton.jit
        def _npu_bsnd_qk_block_mean_pool_kernel(
            q_ptr,
            k_ptr,
            q_out_ptr,
            k_out_ptr,
            seq_len,
            stride_b,
            stride_s,
            stride_out_b,
            stride_out_h,
            head_groups,
            BLOCK_SIZE: tl.constexpr,
            POOL_STRIDE: tl.constexpr,
            GH: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BT: tl.constexpr,
        ):
            blk_idx = tl.program_id(0)
            bg = tl.program_id(1)
            b = bg // head_groups
            h0 = (bg % head_groups) * GH
            blk_start = blk_idx * BLOCK_SIZE
            blk_end = tl.minimum(blk_start + BLOCK_SIZE, seq_len)
            count = (blk_end - blk_start + POOL_STRIDE - 1) // POOL_STRIDE

            col = tl.arange(0, GH * HEAD_DIM)
            t_step = tl.arange(0, BT)
            acc_q = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)
            acc_k = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)

            n_steps: tl.constexpr = BLOCK_SIZE // POOL_STRIDE
            base_ptr_off = b * stride_b + h0 * HEAD_DIM + col[None, :]
            for step_base in tl.static_range(0, n_steps, BT):
                t_offs = blk_start + (step_base + t_step) * POOL_STRIDE
                t_mask = t_offs < blk_end
                ptrs_off = base_ptr_off + t_offs[:, None] * stride_s
                qv = tl.load(q_ptr + ptrs_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
                kv = tl.load(k_ptr + ptrs_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
                acc_q += tl.sum(qv, axis=0)
                acc_k += tl.sum(kv, axis=0)

            inv_count = 1.0 / tl.maximum(count, 1).to(tl.float32)
            q_mean = tl.reshape(acc_q * inv_count, (GH, HEAD_DIM))
            k_mean = tl.reshape(acc_k * inv_count, (GH, HEAD_DIM))

            gh_offs = tl.arange(0, GH)
            d_offs = tl.arange(0, HEAD_DIM)
            out_off = (
                b * stride_out_b
                + (h0 + gh_offs[:, None]) * stride_out_h
                + blk_idx * HEAD_DIM
                + d_offs[None, :]
            )
            tl.store(q_out_ptr + out_off, q_mean.to(q_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_off, k_mean.to(k_out_ptr.dtype.element_ty))

        _BSND_POOL_TRITON_KERNEL = _npu_bsnd_qk_block_mean_pool_kernel
    except Exception:
        _BSND_POOL_TRITON_UNSUPPORTED = True
        return None
    return _BSND_POOL_TRITON_KERNEL


def _get_bsnd_qk_split2_triton_kernel() -> Any:
    global _BSND_SPLIT2_TRITON_KERNEL, _BSND_POOL_TRITON_UNSUPPORTED
    if _BSND_SPLIT2_TRITON_KERNEL is not None or _BSND_POOL_TRITON_UNSUPPORTED:
        return _BSND_SPLIT2_TRITON_KERNEL
    try:
        from vllm.triton_utils import tl, triton

        @triton.jit
        def _npu_bsnd_qk_split2_pool_kernel(
            q_ptr,
            k_ptr,
            q_out_ptr,
            k_out_ptr,
            seq_len,
            split_offset,
            stride_b,
            stride_s,
            stride_out_b,
            stride_out_h,
            head_groups,
            BLOCK_SIZE: tl.constexpr,
            POOL_STRIDE: tl.constexpr,
            GH: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BT: tl.constexpr,
        ):
            blk_idx = tl.program_id(0)
            bg = tl.program_id(1)
            b = bg // head_groups
            h0 = (bg % head_groups) * GH
            blk_start = blk_idx * BLOCK_SIZE
            blk_end = tl.minimum(blk_start + BLOCK_SIZE, seq_len)
            split_pos = tl.minimum(blk_start + split_offset, blk_end)

            col = tl.arange(0, GH * HEAD_DIM)
            t_step = tl.arange(0, BT)
            acc_qa = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)
            acc_ka = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)
            acc_qb = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)
            acc_kb = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)

            first_b_step = (split_pos - blk_start + POOL_STRIDE - 1) // POOL_STRIDE
            total_steps = (blk_end - blk_start + POOL_STRIDE - 1) // POOL_STRIDE
            cnt_a = first_b_step
            cnt_b = tl.maximum(total_steps - first_b_step, 0)

            n_steps: tl.constexpr = BLOCK_SIZE // POOL_STRIDE
            base_ptr_off = b * stride_b + h0 * HEAD_DIM + col[None, :]
            for step_base in tl.static_range(0, n_steps, BT):
                t_offs = blk_start + (step_base + t_step) * POOL_STRIDE
                t_mask = t_offs < blk_end
                ma = ((t_offs < split_pos) & t_mask)[:, None].to(tl.float32)
                mb = ((t_offs >= split_pos) & t_mask)[:, None].to(tl.float32)
                ptrs_off = base_ptr_off + t_offs[:, None] * stride_s
                qv = tl.load(q_ptr + ptrs_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
                kv = tl.load(k_ptr + ptrs_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
                acc_qa += tl.sum(qv * ma, axis=0)
                acc_ka += tl.sum(kv * ma, axis=0)
                acc_qb += tl.sum(qv * mb, axis=0)
                acc_kb += tl.sum(kv * mb, axis=0)

            inv_a = 1.0 / tl.maximum(cnt_a, 1).to(tl.float32)
            qa_mean = acc_qa * inv_a
            ka_mean = acc_ka * inv_a
            has_b = cnt_b > 0
            inv_b = 1.0 / tl.maximum(cnt_b, 1).to(tl.float32)
            qb_mean = tl.where(has_b, acc_qb * inv_b, qa_mean)
            kb_mean = tl.where(has_b, acc_kb * inv_b, ka_mean)

            gh_offs = tl.arange(0, GH)
            d_offs = tl.arange(0, HEAD_DIM)
            out_a = (
                b * stride_out_b
                + (h0 + gh_offs[:, None]) * stride_out_h
                + (2 * blk_idx) * HEAD_DIM
                + d_offs[None, :]
            )
            out_b = out_a + HEAD_DIM
            tl.store(q_out_ptr + out_a, tl.reshape(qa_mean, (GH, HEAD_DIM)).to(q_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_a, tl.reshape(ka_mean, (GH, HEAD_DIM)).to(k_out_ptr.dtype.element_ty))
            tl.store(q_out_ptr + out_b, tl.reshape(qb_mean, (GH, HEAD_DIM)).to(q_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_b, tl.reshape(kb_mean, (GH, HEAD_DIM)).to(k_out_ptr.dtype.element_ty))

        _BSND_SPLIT2_TRITON_KERNEL = _npu_bsnd_qk_split2_pool_kernel
    except Exception:
        _BSND_POOL_TRITON_UNSUPPORTED = True
        return None
    return _BSND_SPLIT2_TRITON_KERNEL


def _get_bsnd_qk_ypool4_triton_kernel() -> Any:
    global _BSND_YPOOL4_TRITON_KERNEL, _BSND_POOL_TRITON_UNSUPPORTED
    if _BSND_YPOOL4_TRITON_KERNEL is not None or _BSND_POOL_TRITON_UNSUPPORTED:
        return _BSND_YPOOL4_TRITON_KERNEL
    try:
        from vllm.triton_utils import tl, triton

        @triton.jit
        def _npu_bsnd_qk_ypool4_pool_kernel(
            q_ptr,
            k_ptr,
            q_out_ptr,
            k_out_ptr,
            seq_len,
            stride_b,
            stride_s,
            stride_out_b,
            stride_out_h,
            head_groups,
            SUB_SIZE: tl.constexpr,
            POOL_STRIDE: tl.constexpr,
            GH: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BT: tl.constexpr,
        ):
            """Pool each 128-tok block into 4x32-tok quadrants preserving y-RoPE."""
            sub_idx = tl.program_id(0)
            bg = tl.program_id(1)
            b = bg // head_groups
            h0 = (bg % head_groups) * GH
            s_start = sub_idx * SUB_SIZE
            s_end = tl.minimum(s_start + SUB_SIZE, seq_len)
            count = tl.maximum((s_end - s_start + POOL_STRIDE - 1) // POOL_STRIDE, 0)

            col = tl.arange(0, GH * HEAD_DIM)
            t_step = tl.arange(0, BT)
            acc_q = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)
            acc_k = tl.zeros((GH * HEAD_DIM,), dtype=tl.float32)

            n_steps: tl.constexpr = SUB_SIZE // POOL_STRIDE
            base_off = b * stride_b + h0 * HEAD_DIM + col[None, :]
            for sb in tl.static_range(0, n_steps, BT):
                t_offs = s_start + (sb + t_step) * POOL_STRIDE
                t_mask = t_offs < s_end
                ptrs = base_off + t_offs[:, None] * stride_s
                qv = tl.load(q_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
                kv = tl.load(k_ptr + ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
                acc_q += tl.sum(qv, axis=0)
                acc_k += tl.sum(kv, axis=0)

            inv_c = tl.where(count > 0, 1.0 / tl.maximum(count, 1).to(tl.float32), 0.0)
            gh_offs = tl.arange(0, GH)
            d_offs = tl.arange(0, HEAD_DIM)
            out_off = (
                b * stride_out_b
                + (h0 + gh_offs[:, None]) * stride_out_h
                + sub_idx * HEAD_DIM
                + d_offs[None, :]
            )
            tl.store(q_out_ptr + out_off, tl.reshape(acc_q * inv_c, (GH, HEAD_DIM)).to(q_out_ptr.dtype.element_ty))
            tl.store(k_out_ptr + out_off, tl.reshape(acc_k * inv_c, (GH, HEAD_DIM)).to(k_out_ptr.dtype.element_ty))

        _BSND_YPOOL4_TRITON_KERNEL = _npu_bsnd_qk_ypool4_pool_kernel
    except Exception:
        _BSND_POOL_TRITON_UNSUPPORTED = True
        return None
    return _BSND_YPOOL4_TRITON_KERNEL


def _bsnd_block_ypool4_torch(
    x: torch.Tensor, block_size: int, pool_stride: int = 1
) -> torch.Tensor:
    """Reference BSND->BNSD 4-quadrant sub-block mean pool ([B, H, 4*num_blocks, D])."""
    bsz, seq_len, num_heads, head_dim = x.shape
    sub_size = block_size // 4
    num_blocks = math.ceil(seq_len / block_size)
    n_sub = num_blocks * 4
    full_subs = seq_len // sub_size
    rem = seq_len - full_subs * sub_size
    out = torch.zeros((bsz, n_sub, num_heads, head_dim), dtype=x.dtype, device=x.device)
    if full_subs > 0:
        main = x[:, : full_subs * sub_size].reshape(bsz * full_subs, sub_size, num_heads * head_dim)
        if pool_stride > 1 and sub_size % pool_stride == 0:
            main = main[:, ::pool_stride, :]
        out[:, :full_subs] = main.mean(dim=1).view(bsz, full_subs, num_heads, head_dim)
    if rem > 0:
        tail = x[:, full_subs * sub_size :]
        if pool_stride > 1:
            tail = tail[:, ::pool_stride, :, :]
        out[:, full_subs : full_subs + 1] = tail.mean(dim=1, keepdim=True)
    return out.transpose(1, 2).contiguous()


def _bsnd_qk_ypool4_mean_pool(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    pool_stride: int = 2,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool BSND Q & K into BNSD [B, H, 4*num_blocks, D] (32-tok y-preserving quadrants)."""
    global _BSND_POOL_TRITON_UNSUPPORTED
    bsz, seq_len, num_heads, head_dim = q.shape
    sub_size = block_size // 4
    num_blocks = math.ceil(seq_len / block_size)
    n_sub = num_blocks * 4
    eff_stride = pool_stride if (pool_stride > 0 and sub_size % pool_stride == 0) else 1
    if (
        use_triton
        and q.device.type == "npu"
        and not _BSND_POOL_TRITON_UNSUPPORTED
        and q.shape == k.shape
        and q.dtype == k.dtype
        and q.is_contiguous()
        and k.is_contiguous()
        and head_dim > 0
        and (head_dim & (head_dim - 1)) == 0
    ):
        kernel = _get_bsnd_qk_ypool4_triton_kernel()
        if kernel is not None:
            if num_heads % 8 == 0 and head_dim <= 128:
                gh = 8
            elif num_heads % 4 == 0:
                gh = 4
            elif num_heads % 2 == 0:
                gh = 2
            else:
                gh = 1
            head_groups = num_heads // gh
            n_steps = sub_size // eff_stride
            bt = 8 if n_steps >= 8 else (4 if n_steps >= 4 else (2 if n_steps >= 2 else 1))
            q_out = torch.empty((bsz, num_heads, n_sub, head_dim), dtype=q.dtype, device=q.device)
            k_out = torch.empty((bsz, num_heads, n_sub, head_dim), dtype=k.dtype, device=k.device)
            try:
                kernel[(n_sub, bsz * head_groups)](
                    q,
                    k,
                    q_out,
                    k_out,
                    seq_len,
                    q.stride(0),
                    q.stride(1),
                    q_out.stride(0),
                    q_out.stride(1),
                    head_groups,
                    SUB_SIZE=sub_size,
                    POOL_STRIDE=eff_stride,
                    GH=gh,
                    HEAD_DIM=head_dim,
                    BT=bt,
                )
                return q_out, k_out
            except Exception as exc:
                _BSND_POOL_TRITON_UNSUPPORTED = True
                logger.warning_once(
                    "BSND Triton ypool4 failed (%s); falling back to PyTorch ypool4.",
                    exc,
                )
    return (
        _bsnd_block_ypool4_torch(q, block_size, eff_stride),
        _bsnd_block_ypool4_torch(k, block_size, eff_stride),
    )


def _bsnd_block_split2_mean_pool_torch(
    x: torch.Tensor, block_size: int, split_offset: int, pool_stride: int = 1
) -> torch.Tensor:
    """Pool [B, S, H, D] into [B, H, 2*num_blocks, D] split at exact prefix_len % block_size."""
    bsz, seq_len, num_heads, head_dim = x.shape
    full_blocks = seq_len // block_size
    rem = seq_len - full_blocks * block_size
    parts: list[torch.Tensor] = []
    if full_blocks > 0:
        main = x[:, : full_blocks * block_size].reshape(bsz * full_blocks, block_size, num_heads * head_dim)
        if pool_stride > 1 and block_size % pool_stride == 0:
            main = main[:, ::pool_stride, :]
        cut = (split_offset + pool_stride - 1) // pool_stride
        part_a = main[:, :cut, :].mean(dim=1)
        part_b = main[:, cut:, :].mean(dim=1) if cut < main.shape[1] else part_a
        stacked = torch.stack((part_a, part_b), dim=1).view(bsz, 2 * full_blocks, num_heads, head_dim)
        parts.append(stacked)
    if rem > 0:
        tail = x[:, full_blocks * block_size :]
        if pool_stride > 1:
            tail = tail[:, ::pool_stride, :, :]
        eff_split = min(split_offset, rem)
        cut = (eff_split + pool_stride - 1) // pool_stride
        t_a = tail[:, :cut].mean(dim=1, keepdim=True)
        t_b = tail[:, cut:].mean(dim=1, keepdim=True) if cut < tail.shape[1] else t_a
        parts.append(torch.cat((t_a, t_b), dim=1))
    pooled_bsnd = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    return pooled_bsnd.transpose(1, 2).contiguous()


def _bsnd_block_mean_pool_torch(
    x: torch.Tensor, block_size: int, pool_stride: int = 1
) -> torch.Tensor:
    """Pool [B, S, H, D] BSND tensor into [B, H, num_blocks, D] BNSD block means without full-S transpose."""
    bsz, seq_len, num_heads, head_dim = x.shape
    full_blocks = seq_len // block_size
    rem = seq_len - full_blocks * block_size
    parts: list[torch.Tensor] = []
    if full_blocks > 0:
        main = x[:, : full_blocks * block_size].reshape(bsz * full_blocks, block_size, num_heads * head_dim)
        if pool_stride > 1 and block_size % pool_stride == 0:
            main = main[:, ::pool_stride, :]
        parts.append(main.mean(dim=1).view(bsz, full_blocks, num_heads, head_dim))
    if rem > 0:
        tail = x[:, full_blocks * block_size :]
        if pool_stride > 1:
            tail = tail[:, ::pool_stride, :, :]
        parts.append(tail.mean(dim=1, keepdim=True))
    pooled_bsnd = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
    # [B, N_blk, H, D] is 128x smaller than [B, S, H, D] -> transpose is negligible.
    return pooled_bsnd.transpose(1, 2).contiguous()


def _bsnd_qk_block_mean_pool(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    pool_stride: int = 1,
    *,
    split_offset: int = 0,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool contiguous BSND Q & K [B, S, H, D] directly into BNSD [B, H, M*num_blocks, D].

    When ``0 < split_offset < block_size`` (non-128-aligned text prefix), each 128-token block
    is split at ``split_offset`` into two pure 2D-tile sub-blocks (M=2) in one HBM pass so
    straddling tokens (e.g. left-edge 8-token strips when prefix_len=120) are never diluted
    by adjacent opposite-edge tiles.
    """
    global _BSND_POOL_TRITON_UNSUPPORTED
    bsz, seq_len, num_heads, head_dim = q.shape
    num_blocks = math.ceil(seq_len / block_size)
    use_split2 = 0 < split_offset < block_size
    if (
        use_triton
        and q.device.type == "npu"
        and not _BSND_POOL_TRITON_UNSUPPORTED
        and q.shape == k.shape
        and q.dtype == k.dtype
        and q.is_contiguous()
        and k.is_contiguous()
        and block_size % pool_stride == 0
        and head_dim > 0
        and (head_dim & (head_dim - 1)) == 0
    ):
        kernel = _get_bsnd_qk_split2_triton_kernel() if use_split2 else _get_bsnd_qk_pool_triton_kernel()
        if kernel is not None:
            if num_heads % 8 == 0 and head_dim <= 128:
                gh = 8
            elif num_heads % 4 == 0:
                gh = 4
            elif num_heads % 2 == 0:
                gh = 2
            else:
                gh = 1
            head_groups = num_heads // gh
            n_steps = block_size // pool_stride
            bt = 8 if n_steps >= 8 else (4 if n_steps >= 4 else (2 if n_steps >= 2 else 1))
            out_blocks = 2 * num_blocks if use_split2 else num_blocks
            q_out = torch.empty((bsz, num_heads, out_blocks, head_dim), dtype=q.dtype, device=q.device)
            k_out = torch.empty((bsz, num_heads, out_blocks, head_dim), dtype=k.dtype, device=k.device)
            try:
                if use_split2:
                    kernel[(num_blocks, bsz * head_groups)](
                        q,
                        k,
                        q_out,
                        k_out,
                        seq_len,
                        split_offset,
                        q.stride(0),
                        q.stride(1),
                        q_out.stride(0),
                        q_out.stride(1),
                        head_groups,
                        BLOCK_SIZE=block_size,
                        POOL_STRIDE=pool_stride,
                        GH=gh,
                        HEAD_DIM=head_dim,
                        BT=bt,
                    )
                else:
                    kernel[(num_blocks, bsz * head_groups)](
                        q,
                        k,
                        q_out,
                        k_out,
                        seq_len,
                        q.stride(0),
                        q.stride(1),
                        q_out.stride(0),
                        q_out.stride(1),
                        head_groups,
                        BLOCK_SIZE=block_size,
                        POOL_STRIDE=pool_stride,
                        GH=gh,
                        HEAD_DIM=head_dim,
                        BT=bt,
                    )
                return q_out, k_out
            except Exception as exc:
                _BSND_POOL_TRITON_UNSUPPORTED = True
                logger.warning_once(
                    "BSND Triton block-mean-pool failed (%s); falling back to PyTorch BSND pool.",
                    exc,
                )
    if use_split2:
        return (
            _bsnd_block_split2_mean_pool_torch(q, block_size, split_offset, pool_stride),
            _bsnd_block_split2_mean_pool_torch(k, block_size, split_offset, pool_stride),
        )
    return (
        _bsnd_block_mean_pool_torch(q, block_size, pool_stride),
        _bsnd_block_mean_pool_torch(k, block_size, pool_stride),
    )


def _build_smask_from_topk(
    topk_idx: torch.Tensor,
    num_blocks: int,
    n_txt_blocks: int,
    *,
    keep_diag: bool = True,
    keep_tridiag: bool = True,
    w_blk: int = 0,
    pin_2d_mode: str = "7nbr",
    has_straddle: bool = False,
    pin_text: bool = True,
    pin_text_rows: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 32-aligned int8 smask [B, H, N_blk, align32] and int32 sct [B, H, N_blk] for AdaBSA."""
    bsz, head_num = topk_idx.shape[0], topk_idx.shape[1]
    align32 = ((num_blocks + 31) // 32) * 32
    smask = torch.zeros((bsz, head_num, num_blocks, align32), dtype=torch.int8, device=topk_idx.device)
    idx_i64 = topk_idx if topk_idx.dtype == torch.int64 else topk_idx.to(torch.int64)
    smask.scatter_(-1, idx_i64, 1)
    # Single 4D scatter_ pins self + 2D spatial neighbors (avoids 26x aclnnIndexPut cliff).
    nbr_cols = _get_cached_2d_neighbor_indices(
        num_blocks,
        topk_idx.device,
        w_blk=w_blk,
        pin_2d_mode=pin_2d_mode,
        has_straddle=has_straddle,
        keep_diag=keep_diag,
        keep_tridiag=keep_tridiag,
    )
    if nbr_cols is not None:
        smask.scatter_(-1, nbr_cols.expand(bsz, head_num, num_blocks, -1), 1)
    if n_txt_blocks > 0 and pin_text:
        smask[:, :, :, :n_txt_blocks] = 1
        if pin_text_rows:
            smask[:, :, :n_txt_blocks, :num_blocks] = 1
    else:
        smask[:, :, :, 0] = 1
    # Padding columns [num_blocks:align32] are guaranteed 0 -> full-row sum avoids slice copy.
    sct = smask.sum(dim=-1, dtype=torch.int32).contiguous()
    return smask, sct


def _estimate_mask_bsnd_pool(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    *,
    scale: float,
    sparsity: float,
    cdf_threshold: float,
    block_size: int,
    n_txt_blocks: int,
    prefix_len: int = 0,
    pool_stride: int = 2,
    pool_mode: str = "ypool4",
    w_blk: int = 0,
    pin_2d_mode: str = "7nbr",
    use_split2: bool = True,
    use_triton: bool = True,
    fp32_matmul: bool = False,
    keep_diag: bool = True,
    keep_tridiag: bool = True,
    pin_text: bool = True,
    pin_text_rows: bool = True,
    save_topk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Zero-full-transpose BSND mask estimator for native BSND AdaBSA.

    Default ``pool_mode="ypool4"`` splits each 128-token 2D tile block into 4x32-token
    quadrants preserving ``y``-RoPE alignment, applies row-normalized ``softmax`` per
    sub-query before ``avg_pool2d(4, 4)``, and pins exact 2D horizontal+vertical neighbors
    (``+-1, +-w_blk, +-(w_blk-1)``) so ``y=256*k`` and ``x=512*k`` boundaries stay seamless.
    """
    bsz, seq_len, head_num, _ = q_c.shape
    num_blocks = math.ceil(seq_len / block_size)
    has_straddle = (prefix_len % block_size) != 0
    use_ypool4 = pool_mode.strip().lower() == "ypool4" and block_size % 4 == 0
    if use_ypool4:
        sub_size = block_size // 4
        n_sub = num_blocks * 4
        q_pool, k_pool = _bsnd_qk_ypool4_mean_pool(
            q_c, k_c, block_size, pool_stride, use_triton=use_triton
        )
        if fp32_matmul:
            raw_scores = torch.matmul(q_pool.float(), k_pool.float().transpose(-1, -2))
        else:
            raw_scores = torch.matmul(q_pool, k_pool.transpose(-1, -2))
        valid_subs = math.ceil(seq_len / sub_size)
        if valid_subs < n_sub:
            raw_scores[..., valid_subs:] = -1e4
        probs_sub = torch.softmax(raw_scores * scale, dim=-1, dtype=torch.float32)
        if valid_subs < n_sub:
            probs_sub[..., valid_subs:, :] = 0.0
        scores = torch.nn.functional.avg_pool2d(probs_sub, kernel_size=4, stride=4)
    else:
        split_offset = (prefix_len % block_size) if (use_split2 and prefix_len > 0) else 0
        q_pool, k_pool = _bsnd_qk_block_mean_pool(
            q_c, k_c, block_size, pool_stride, split_offset=split_offset, use_triton=use_triton
        )
        if fp32_matmul:
            raw_scores = torch.matmul(q_pool.float(), k_pool.float().transpose(-1, -2))
        else:
            raw_scores = torch.matmul(q_pool, k_pool.transpose(-1, -2))
        if split_offset > 0:
            # Reduce 2x2 tile-aligned sub-blocks via hardware MaxPool2D -> [B, H, N_blk, N_blk].
            scores = torch.nn.functional.max_pool2d(raw_scores, kernel_size=2, stride=2).float()
        else:
            scores = raw_scores if raw_scores.dtype == torch.float32 else raw_scores.float()

    keep_k = max(1, min(num_blocks, math.ceil(num_blocks * (1.0 - sparsity))))
    if cdf_threshold < 1.0:
        if use_ypool4:
            probs = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            probs = torch.softmax(scores * scale, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        # Keep every block up to and including the first block crossing cdf_threshold,
        # floored by keep_k so row_sparse lower bound is always respected.
        cdf_keep = (cumsum - sorted_probs) < cdf_threshold
        cdf_keep[..., :keep_k] = True
        align32 = ((num_blocks + 31) // 32) * 32
        smask = torch.zeros((bsz, head_num, num_blocks, align32), dtype=torch.int8, device=q_c.device)
        smask.scatter_(-1, sorted_idx, cdf_keep.to(torch.int8))
        nbr_cols = _get_cached_2d_neighbor_indices(
            num_blocks,
            q_c.device,
            w_blk=w_blk,
            pin_2d_mode=pin_2d_mode,
            has_straddle=has_straddle,
            keep_diag=keep_diag,
            keep_tridiag=keep_tridiag,
        )
        if nbr_cols is not None:
            smask.scatter_(-1, nbr_cols.expand(bsz, head_num, num_blocks, -1), 1)
        if n_txt_blocks > 0 and pin_text:
            smask[:, :, :, :n_txt_blocks] = 1
            if pin_text_rows:
                smask[:, :, :n_txt_blocks, :num_blocks] = 1
        else:
            smask[:, :, :, 0] = 1
        sct = smask.sum(dim=-1, dtype=torch.int32).contiguous()
        return smask, sct, None

    need_sorted = bool(save_topk and num_blocks <= 32767)
    topk_idx = torch.topk(scores, k=keep_k, dim=-1, sorted=need_sorted).indices
    smask, sct = _build_smask_from_topk(
        topk_idx,
        num_blocks,
        n_txt_blocks,
        keep_diag=keep_diag,
        keep_tridiag=keep_tridiag,
        w_blk=w_blk,
        pin_2d_mode=pin_2d_mode,
        has_straddle=has_straddle,
        pin_text=pin_text,
        pin_text_rows=pin_text_rows,
    )
    topk_saved = topk_idx.to(torch.int16).contiguous() if need_sorted else None
    return smask, sct, topk_saved


@functools.lru_cache(maxsize=32)
def _parse_float_schedule(raw: str) -> tuple[float, ...]:
    vals: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if s:
            vals.append(float(s))
    return tuple(vals)


@functools.lru_cache(maxsize=32)
def _parse_int_set(raw: str) -> frozenset[int]:
    vals: set[int] = set()
    for part in raw.split(","):
        s = part.strip()
        if s:
            vals.add(int(s))
    return frozenset(vals)


def _expand_step_spec(spec: str) -> list[int]:
    spec = spec.strip()
    if spec == "*":
        return list(range(32))
    out: list[int] = []
    for tok in spec.split("+"):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b) + 1))  # inclusive step range
        else:
            out.append(int(tok))
    return out


def _expand_layer_spec(spec: str) -> list[int]:
    spec = spec.strip()
    if spec == "*":
        return list(range(128))
    out: list[int] = []
    for tok in spec.split("+"):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.extend(range(int(a), int(b)))  # half-open [a, b), matching ATTN_CACHE
        else:
            out.append(int(tok))
    return out


@functools.lru_cache(maxsize=32)
def _parse_layer_sparsity_table(raw: str) -> dict[int, tuple[float, dict[int, float]]]:
    """Parse VLLM_OMNI_ADABSA_LAYER_SPARSITY into step -> (default_sp, {layer_idx: sp}).

    Example: '0:8-44=0.72;1-4:0-21=0.90,21-50=0.85;5:0-21=0.88,21-50=0.84'
    Steps listed default unlisted layers to 0.0 (dense LaserAttn) unless '*' is set.
    Steps not listed return None on lookup and fall back to STEP_SPARSITIES / config.
    """
    table: dict[int, tuple[float, dict[int, float]]] = {}
    for seg in raw.split(";"):
        seg = seg.strip()
        if not seg or ":" not in seg:
            continue
        st_spec, body = seg.split(":", 1)
        for st in _expand_step_spec(st_spec):
            default_val, lmap = table.get(st, (0.0, {}))
            lmap = dict(lmap)
            for item in body.split(","):
                item = item.strip()
                if not item or "=" not in item:
                    continue
                lspec, vstr = item.split("=", 1)
                val = float(vstr.strip())
                if lspec.strip() == "*":
                    default_val = val
                else:
                    for li in _expand_layer_spec(lspec):
                        lmap[li] = val
            table[st] = (default_val, lmap)
    return table


def _lookup_layer_sparsity(raw: str, step_idx: int, layer_idx: int | None) -> float | None:
    table = _parse_layer_sparsity_table(raw)
    entry = table.get(step_idx)
    if entry is None:
        return None
    default_val, lmap = entry
    if layer_idx is not None and layer_idx in lmap:
        return lmap[layer_idx]
    return default_val


@functools.lru_cache(maxsize=32)
def _parse_mask_reuse_spec(raw: str) -> tuple[frozenset[int], dict[int, frozenset[int]]]:
    """Parse VLLM_OMNI_ADABSA_MASK_REUSE: flat ('1,3') or layer-grouped ('0-21:1;21-50:1,3')."""
    if ":" not in raw:
        return _parse_int_set(raw), {}
    default_set: frozenset[int] = frozenset()
    lmap: dict[int, frozenset[int]] = {}
    for seg in raw.split(";"):
        seg = seg.strip()
        if not seg or ":" not in seg:
            continue
        lspec, st_csv = seg.split(":", 1)
        rset = _parse_int_set(st_csv)
        if lspec.strip() == "*":
            default_set = rset
        else:
            for li in _expand_layer_spec(lspec):
                lmap[li] = rset
    return default_set, lmap


def _is_adabsa_pre_permuted() -> bool:
    try:
        from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_is_adabsa_pre_permuted

        return bool(minimax_h3_is_adabsa_pre_permuted())
    except Exception:
        return False


def _span_shape(span: dict[str, object]) -> tuple[int, int, int]:
    raw = span.get("latent_shape") or span.get("latent_grid")
    if raw is None:
        raise KeyError(f"RainFusion video span missing latent_shape/latent_grid: {span!r}")
    return tuple(int(x) for x in raw)  # type: ignore[return-value]


def _is_single_frame_plan(plan: "RainFusionPlan") -> bool:
    if os.getenv("VLLM_OMNI_RF_PROTECT_FIRST_FRAME", "0") == "1":
        return False
    if plan.video_spans is not None:
        return all(_span_shape(span)[0] == 1 for span in plan.video_spans)
    if plan.latent_shape is not None and len(plan.latent_shape) >= 1:
        return int(plan.latent_shape[0]) == 1
    return False


def _get_cached_single_frame_permutation(
    video_spans: tuple[dict[str, object], ...] | list[dict[str, object]],
    seq_len: int,
    block_size: int,
    input_layout: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    spans_key = tuple((int(s["start"]), _span_shape(s)) for s in video_spans)
    key = (spans_key, seq_len, block_size, input_layout, str(device))
    cached = _RF_SINGLE_FRAME_PERM_CACHE.get(key)
    if cached is not None:
        _RF_SINGLE_FRAME_PERM_CACHE.move_to_end(key)
        return cached
    from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import (
        _multi_span_permutation,
        _normalize_video_spans,
    )

    norm_input = [{"start": int(s["start"]), "latent_shape": list(_span_shape(s))} for s in video_spans]
    spans_norm = _normalize_video_spans(norm_input, seq_len)
    perm, inv, dense_blocks, _first_frame_blocks = _multi_span_permutation(
        spans_norm, seq_len, block_size, input_layout, device
    )
    dense_idx = (
        torch.tensor(sorted(dense_blocks), device=device, dtype=torch.long) if dense_blocks else None
    )
    num_blocks = math.ceil(seq_len / block_size)
    entry = (perm, inv, dense_idx, num_blocks)
    _RF_SINGLE_FRAME_PERM_CACHE[key] = entry
    if len(_RF_SINGLE_FRAME_PERM_CACHE) > _RF_PERM_CACHE_MAX:
        _RF_SINGLE_FRAME_PERM_CACHE.popitem(last=False)
    return entry

_WRONG_PLATFORM = (
    "RAINFUSION_ATTN runs the MindIE-SD rf_v2 kernel and is available on Ascend NPU only. "
    "Select FLASH_ATTN or TORCH_SDPA on this platform."
)

_MISSING_MINDIESD = (
    "RAINFUSION_ATTN requires MindIE-SD. Please install MindIE-SD to enable RainFusion sparse "
    "attention on Ascend NPU. For installation details, see https://gitcode.com/Ascend/MindIE-SD "
    "Otherwise, use FlashAttention by setting DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN"
)

_INCOMPATIBLE_MINDIESD = (
    "RAINFUSION_ATTN requires a MindIE-SD build whose sparse_attention supports the video_spans "
    "argument. Please upgrade MindIE-SD or select FLASH_ATTN."
)


# Whether the installed mindiesd ``sparse_attention`` accepts ``precision=``.
# Releases without it accept the kwarg through ``**kwargs`` but silently ignore
# it, so a requested mix/fp8 mode would silently run the BF16 path. Cached
# because forwards run per layer per denoise step.
@functools.cache
def _mindiesd_supports_precision() -> bool:
    try:
        from inspect import signature

        from mindiesd import sparse_attention

        return "precision" in signature(sparse_attention).parameters
    except Exception:
        return False


def _try_extract_layer_index(prefix: str) -> int | None:
    if not prefix:
        return None
    try:
        return extract_layer_index(prefix)
    except (AssertionError, ValueError):
        return None


def _supports_video_spans(sparse_attention: Any) -> bool:
    try:
        return "video_spans" in inspect.signature(sparse_attention).parameters
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class RainFusionConfig:
    """Resolved RainFusion controls for one attention layer.

    ``sparsity`` is the nominal fraction of key blocks dropped per query block.
    The realized sparsity is lower because rf_v2 always keeps the prefix rows and
    the first-frame blocks. ``start_step`` and ``skip_layers`` are the accuracy
    knobs: early denoise steps and specific DiT blocks stay dense.
    """

    sparsity: float = 0.0
    start_step: int = 0
    end_step: int = 0
    precision: str = "bf16"
    skip_layers: frozenset[int] = frozenset()

    @classmethod
    def from_backend_kwargs(cls, backend_kwargs: dict | None) -> RainFusionConfig:
        bk = backend_kwargs or {}
        return cls(
            sparsity=float(bk.get("sparsity", 0.0)),
            start_step=int(bk.get("start_step", 0)),
            end_step=int(bk.get("end_step", 0)),
            precision=str(bk.get("precision", "bf16")),
            skip_layers=frozenset(bk.get("skip_layers") or ()),
        )

    @property
    def enabled(self) -> bool:
        return self.sparsity > 0.0


@dataclass(frozen=True)
class RainFusionPlan:
    """Per-forward geometry handed to the rf_v2 kernel."""

    used_len: int
    prefix_len: int | None = None
    latent_shape: list[int] | None = None
    video_spans: list[dict[str, object]] | None = None


class RainFusionAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    supported_platforms: tuple[str, ...] = ("npu",)
    # The impl trims [real, pad] packed tensors to the valid prefix with
    # [:, :used] itself, so models may run the padded layout without
    # materializing a padding mask (a forward that carries one anyway falls
    # back dense in _resolve_plan).
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def validate_available(cls) -> None:
        from importlib.util import find_spec

        if find_spec("mindiesd") is None:
            raise ValueError(_MISSING_MINDIESD)
        try:
            from mindiesd import sparse_attention
        except ImportError as exc:
            raise ValueError(_MISSING_MINDIESD) from exc
        if not callable(sparse_attention):
            raise ValueError(_MISSING_MINDIESD)
        # Single-video Wan only needs the legacy geometry. Check video_spans
        # when a forward actually carries multiple videos.

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 96, 128, 192, 256]

    @staticmethod
    def get_name() -> str:
        return "RAINFUSION_ATTN"

    @staticmethod
    def get_impl_cls() -> type[RainFusionAttentionImpl]:
        return RainFusionAttentionImpl


class RainFusionAttentionImpl(AttentionImpl):
    """Block-sparse video attention via MindIE-SD RainFusion (rf_v2) on Ascend NPU.

    Sparsity applies only to the video segment of a packed multimodal sequence,
    whose extent the model publishes as ``AttentionMetadata.video_layout``. Every
    other case — warmup denoise steps, exempt layers, a layer that does not declare
    ``qkv_layout="BSND"``, sequences without a published video segment, video
    segments too short to pay for block selection — delegates to FlashAttention,
    so a model can select this backend unconditionally. MindIE-SD handles an
    irregular video tail internally, retaining it outside the sparse blocks.
    """

    _supported_kv_cache_dtypes = {"npu": {"fp8", "mxfp4"}}

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.qkv_layout = qkv_layout
        self.rainfusion = RainFusionConfig.from_backend_kwargs(backend_kwargs)
        self.layer_idx = _try_extract_layer_index(prefix)

        if self.rainfusion.enabled:
            self._validate_parallel_config()
            if causal:
                raise ValueError(
                    "RAINFUSION_ATTN does not support causal attention: rf_v2 selects key "
                    "blocks by pooled relevance and cannot express a causal mask. Select "
                    "FLASH_ATTN for causal roles."
                )
            if qkv_layout is not None and qkv_layout.upper() != _INPUT_LAYOUT:
                raise ValueError(
                    f"RAINFUSION_ATTN needs {_INPUT_LAYOUT} tensors to locate the video segment along "
                    f"the sequence axis, but this layer declares qkv_layout={qkv_layout!r}. Select "
                    "FLASH_ATTN for this role."
                )

        self.dense_fallback = FlashAttentionBackend.get_impl_cls()(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            qkv_layout=qkv_layout,
        )

    def _validate_parallel_config(self) -> None:
        config = get_current_diffusion_config_or_none()
        parallel_config = getattr(config, "parallel_config", None)
        if getattr(parallel_config, "allgather_degree", 1) > 1:
            raise ValueError("RAINFUSION_ATTN requires full Q/K/V sequences; AllGather-KV SP is unsupported.")
        ring_degree = getattr(parallel_config, "ring_degree", 1)
        if ring_degree > 1:
            # Ring gives each rank a slice of the sequence, so block selection
            # would score only local keys and the layer bypasses the backend
            # entirely (see Attention._run_ring_attention).
            raise ValueError(
                "RAINFUSION_ATTN is not compatible with ring sequence parallelism "
                f"(ring_degree={ring_degree}): rf_v2 needs the whole key sequence to rank "
                "blocks. Use Ulysses SP (ring_degree=1) instead."
            )

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        # ROCm and MUSA route through forward_cuda by default, so this covers them too.
        raise NotImplementedError(_WRONG_PLATFORM)

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(_WRONG_PLATFORM)

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        reference_rows = (
            int(attn_metadata.extra.get("minimax_h3_compact_reference_rows", 0)) if attn_metadata is not None else 0
        )
        if reference_rows:
            if self.qkv_layout != _INPUT_LAYOUT:
                raise ValueError("RainFusion reference-KV reuse requires BSND layout")
            if key.shape != value.shape or key.shape[1] != query.shape[1] + reference_rows:
                raise ValueError("RainFusion cached KV must be a reference prefix followed by target KV")
            layout = attn_metadata.video_layout
            if layout is not None and layout.video_spans:
                used_q = int(attn_metadata.extra["max_seqlen_q"])
                if layout.used_len != used_q:
                    raise ValueError("compact RainFusion video layout must match valid target Q length")
                used_kv = int(attn_metadata.extra["max_seqlen_k"])
                if used_kv != used_q + reference_rows:
                    raise ValueError("compact RainFusion valid KV length must include the reference prefix")
                kv_layout = attn_metadata.extra.get("minimax_h3_reference_kv_video_layout")
                if kv_layout is None:
                    kv_layout = replace(
                        layout,
                        used_len=used_kv,
                        video_spans=tuple(
                            replace(span, start=span.start + reference_rows) for span in layout.video_spans
                        ),
                    )
                if kv_layout.used_len != used_kv:
                    raise ValueError("RainFusion reference KV video layout must match valid KV length")
                sparse_metadata = replace(
                    attn_metadata,
                    packed_padding=None,
                    extra={**attn_metadata.extra, "max_seqlen_q": used_kv},
                    video_layout=kv_layout,
                )
                plan = self._resolve_plan(sparse_metadata)
                if plan is not None:
                    if self._can_use_hybrid(query, attn_metadata):
                        q_spans = tuple((span.start, tuple(span.latent_grid)) for span in layout.video_spans)
                        return self._forward_hybrid_npu(
                            query, key, value, attn_metadata, plan, reference_rows, q_spans=q_spans
                        )
                    # MindIE-SD's rf_v2 ABI requires equal Q/K/V sequence
                    # lengths. Add dummy reference queries only after Ulysses;
                    # their outputs are discarded, so no reference projection
                    # or sequence-parallel exchange is reintroduced.
                    logger.info_once(
                        "RAINFUSION_ATTN reference-KV reuse active: reference_rows=%d, "
                        "target_q_rows=%d, mode=padded_query; dummy reference outputs discarded.",
                        reference_rows,
                        used_q,
                    )
                    dummy_q = query.new_zeros((query.shape[0], reference_rows, *query.shape[2:]))
                    full_q = torch.cat((dummy_q, query), dim=1)
                    return self._forward_sparse_npu(full_q, key, value, plan, sparse_metadata)[:, reference_rows:]
            else:
                logger.warning_once(
                    "RAINFUSION_ATTN reference-KV reuse staying dense: no compatible compact video geometry."
                )
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)

        plan = self._resolve_plan(attn_metadata)
        if plan is None:
            return self.dense_fallback.forward_npu(query, key, value, attn_metadata)
        if query.ndim != 4 or key.shape != query.shape or value.shape != query.shape or plan.used_len > query.shape[1]:
            raise ValueError("RainFusion video geometry must fit identical full-sequence BSND Q/K/V tensors.")
        return self._forward_sparse_npu(query, key, value, plan, attn_metadata)

    def _can_use_hybrid(self, query: torch.Tensor, metadata: AttentionMetadata | None) -> bool:
        if (
            metadata is None
            or not metadata.extra.get("minimax_h3_compact_reference_rows", 0)
            or query.device.type != "npu"
            or query.ndim != 4
            or query.shape[0] != 1
            or self.qkv_layout != _INPUT_LAYOUT
            or self.rainfusion.precision != "bf16"
            or metadata.attn_mask is not None
            or metadata.extra.get("kv_cache_dtype", "bf16") not in ("float", "bf16")
            or not metadata.extra.get("npu_attn_varlen", False)
        ):
            return False
        try:
            from mindiesd.utils.get_platform import is_a5_device
        except ImportError:
            return False
        return not is_a5_device()

    def _forward_hybrid_npu(self, query, key, value, metadata, sparse_plan, reference_rows, *, q_spans):
        from vllm_omni.diffusion.attention.ops.rainfusion_hybrid import get_hybrid_plan, hybrid_attention

        used_q = int(metadata.extra["max_seqlen_q"])
        used_kv = int(metadata.extra["max_seqlen_k"])
        if sparse_plan.video_spans is not None:
            kv_spans = tuple((int(span["start"]), tuple(span["latent_shape"])) for span in sparse_plan.video_spans)
        else:
            kv_spans = ((sparse_plan.prefix_len, tuple(sparse_plan.latent_shape)),)
        plan = get_hybrid_plan(used_q, used_kv, q_spans, kv_spans, str(query.device))

        def dense_forward(q, k, v, geometry):
            extra = {
                **metadata.extra,
                "npu_attn_varlen": True,
                "cu_seqlens_q": geometry.dense_cu_q,
                "cu_seqlens_k": geometry.dense_cu_k,
                "max_seqlen_q": geometry.dense_query_rows,
                "max_seqlen_k": geometry.key_rows,
                "valid_kv_length": geometry.key_rows,
            }
            dense_metadata = AttentionMetadata(
                extra=extra,
                packed_padding=PackedPaddingMetadata(
                    q_length=geometry.dense_query_rows,
                    kv_length=geometry.key_rows,
                    cu_seqlens_q=geometry.dense_cu_q,
                    cu_seqlens_k=geometry.dense_cu_k,
                ),
            )
            return self.dense_fallback.forward_npu(q, k, v, dense_metadata)

        logger.info_once(
            "RAINFUSION_ATTN hybrid active: dense_q_rows=%d, sparse_q_rows=%d, kv_rows=%d, kernel=%s, dtype=%s; "
            "dense guards use Flash, geometry indices cached across layers.",
            plan.dense_query_rows,
            plan.sparse_query_rows,
            plan.key_rows,
            "bsa",
            "fp16",
        )
        if reference_rows:
            logger.info_once(
                "RAINFUSION_ATTN reference-KV reuse active: reference_rows=%d, target_q_rows=%d, "
                "mode=rectangular_hybrid, dummy_reference_q_rows=0.",
                reference_rows,
                used_q,
            )
        out = hybrid_attention(
            query[:, :used_q],
            key[:, :used_kv],
            value[:, :used_kv],
            plan,
            dense_forward,
            sparsity=self.rainfusion.sparsity,
            scale=self.softmax_scale,
            inner_precise=_INNER_PRECISE,
            kernel_dtype="fp16",
            input_scale=float(metadata.extra.get("laser_input_scale", 256.0)),
        )
        if used_q == query.shape[1]:
            return out
        padded = torch.zeros_like(query)
        padded[:, :used_q] = out
        return padded

    def _resolve_plan(self, attn_metadata: AttentionMetadata | None) -> RainFusionPlan | None:
        """Return the rf_v2 geometry, or None when this forward must stay dense."""
        rf = self.rainfusion
        if not rf.enabled:
            return None
        if self.layer_idx is not None and self.layer_idx in rf.skip_layers:
            return None
        env_skip_raw = os.getenv("VLLM_OMNI_ADABSA_SKIP_LAYERS", "").strip()
        if env_skip_raw and self.layer_idx is not None and self.layer_idx in _parse_int_set(env_skip_raw):
            return None
        step_idx = total_steps = None
        if is_forward_context_available():
            step_idx = get_forward_context().denoise_step_idx
            total_steps = get_forward_context().total_denoise_steps
        layer_sp_raw = os.getenv("VLLM_OMNI_ADABSA_LAYER_SPARSITY", "").strip()
        layer_sp_override = (
            _lookup_layer_sparsity(layer_sp_raw, step_idx, self.layer_idx)
            if (layer_sp_raw and step_idx is not None)
            else None
        )
        step_sched_raw = os.getenv("VLLM_OMNI_ADABSA_STEP_SPARSITIES", "").strip()
        if layer_sp_override is not None:
            if layer_sp_override <= 0.0:
                return None
        elif step_sched_raw and step_idx is not None:
            sched = _parse_float_schedule(step_sched_raw)
            if sched:
                eff_sp = sched[step_idx] if step_idx < len(sched) else sched[-1]
                if eff_sp <= 0.0:
                    return None
        else:
            if (rf.start_step and step_idx is None) or (rf.end_step and (step_idx is None or total_steps is None)):
                return None
            if step_idx is not None:
                if step_idx < rf.start_step:
                    return None
                # Tail fallback: keep the last ``end_step`` denoise steps dense.
                if rf.end_step > 0 and total_steps is not None and step_idx >= total_steps - rf.end_step:
                    return None
        if self.qkv_layout is None:
            # The sparse path reads the sequence off dim 1, which the tensors alone
            # do not establish, and the dense fallback resolves an absent layout its
            # own way. Sparsifying on an assumption would put the two paths on
            # different axes, so an undeclared layout stays dense.
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: this layer does not declare qkv_layout, and rf_v2 "
                "needs %s to locate the video segment along the sequence axis. Set qkv_layout=%r on "
                "the Attention layer to enable sparsity.",
                _INPUT_LAYOUT,
                _INPUT_LAYOUT,
            )
            return None

        if attn_metadata is None:
            return None

        layout = attn_metadata.video_layout
        if layout is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: this attention role carries no video segment. The "
                "model must publish AttentionMetadata.video_layout for the sequence to be sparsified."
            )
            return None

        # The sparse Runtime constructs its own block mask. It cannot preserve
        # an arbitrary caller-supplied mask or piecewise visibility constraints.
        mask = attn_metadata.attn_mask
        padding_only = layout.used_len is not None
        if attn_metadata.full_attn_spans is not None or (
            mask is not None and not (padding_only and mask.ndim == 2 and mask.dtype == torch.bool)
        ):
            return None
        max_seqlen_q = attn_metadata.extra.get("max_seqlen_q", layout.used_len)
        if max_seqlen_q is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: attention metadata is missing max_seqlen_q, so the "
                "video segment cannot be confirmed to be the tail of packed document 0."
            )
            return None

        if layout.video_spans:
            return self._resolve_multi_span_plan(layout, max_seqlen_q)

        if layout.prefix_len is None or layout.latent_grid is None:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: video layout has neither a legacy video tail nor multi-video spans."
            )
            return None
        prefix_len = int(layout.prefix_len)
        latent_shape = [int(dim) for dim in layout.latent_grid]
        # rf_v2 splits the sequence as [prefix | t*h*w video rows]. Document 0 of
        # the packed sequence holds those rows; anything past it is alignment
        # padding that rf_v2 must not see.
        video_len = math.prod(latent_shape)
        used_len = prefix_len + video_len

        if used_len != int(max_seqlen_q):
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: prefix (%d) plus latent grid %s does not fill "
                "packed document 0 (%d rows). rf_v2 requires the video segment to be its tail.",
                prefix_len,
                tuple(latent_shape),
                int(max_seqlen_q),
            )
            return None
        if video_len < _MIN_VIDEO_BLOCKS * _BLOCK_SIZE:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: %d video rows is under the %d-row "
                "(%d block) threshold where sparse selection pays off.",
                video_len,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
                _MIN_VIDEO_BLOCKS,
            )
            return None
        logger.info_once(
            "RAINFUSION_ATTN active: sparsity=%.2f, start_step=%d, exempt_layers=%d, "
            "latent_grid=%s, prefix_rows=%d, video_rows=%d. Realized sparsity is lower than nominal "
            "because prefix and first-frame blocks are always kept.",
            rf.sparsity,
            rf.start_step,
            len(rf.skip_layers),
            tuple(latent_shape),
            prefix_len,
            video_len,
        )
        return RainFusionPlan(
            used_len=used_len,
            prefix_len=prefix_len,
            latent_shape=latent_shape,
        )

    def _resolve_multi_span_plan(self, layout, max_seqlen_q: int) -> RainFusionPlan | None:
        """Validate Ref2VA's non-contiguous video grids before sparse dispatch."""
        used_len = layout.used_len
        if used_len is None or int(used_len) != int(max_seqlen_q):
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video layout used_len=%r does not match packed document 0 (%d).",
                used_len,
                int(max_seqlen_q),
            )
            return None

        spans: list[dict[str, object]] = []
        span_summaries: list[str] = []
        previous_end = 0
        target_count = 0
        video_seqlen = 0
        boundary_dense_seqlen = 0
        previous_video_length: int | None = None
        for span in sorted(layout.video_spans, key=lambda item: item.start):
            grid = tuple(int(dim) for dim in span.latent_grid)
            length = math.prod(grid)
            start = int(span.start)
            if (
                len(grid) != 3
                or any(dim <= 0 for dim in grid)
                or start < previous_end
                or start + length > int(used_len)
            ):
                logger.warning_once(
                    "RAINFUSION_ATTN staying dense: invalid multi-video span start=%d grid=%s used_len=%d.",
                    start,
                    grid,
                    int(used_len),
                )
                return None
            role = span.role
            if role not in ("reference", "target"):
                logger.warning_once("RAINFUSION_ATTN staying dense: unsupported multi-video span role %r.", role)
                return None
            if role == "target":
                target_count += 1
            if previous_video_length is not None:
                # rf_v2 works on fixed 128-token blocks. The preceding clip
                # needs these dense rows to complete its tail block before
                # this clip begins, otherwise one sparse block would cross a
                # clip boundary.
                boundary_dense_seqlen += (-previous_video_length) % _BLOCK_SIZE
            spans.append({"start": start, "latent_shape": list(grid)})
            span_summaries.append(f"role={role}, start={start}, seqlen={length}, latent_shape={grid}")
            previous_end = start + length
            video_seqlen += length
            previous_video_length = length

        if target_count != 1:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: Ref2VA layout must contain exactly one target video span, got %d.",
                target_count,
            )
            return None
        if video_seqlen < _MIN_VIDEO_BLOCKS * _BLOCK_SIZE:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video seqlen=%d is under the sparse threshold seqlen=%d.",
                video_seqlen,
                _MIN_VIDEO_BLOCKS * _BLOCK_SIZE,
            )
            return None
        dense_context_seqlen = int(used_len) - video_seqlen
        if boundary_dense_seqlen > dense_context_seqlen:
            logger.warning_once(
                "RAINFUSION_ATTN staying dense: multi-video spans need dense_context_seqlen=%d "
                "to isolate clip block boundaries, but this layout has only %d.",
                boundary_dense_seqlen,
                dense_context_seqlen,
            )
            return None
        logger.info_once(
            "RAINFUSION_ATTN multi-video active: sparsity=%.2f, spans=[%s], "
            "video_seqlen=%d, dense_context_seqlen=%d, valid_packed_seqlen=%d.",
            self.rainfusion.sparsity,
            "; ".join(span_summaries),
            video_seqlen,
            dense_context_seqlen,
            int(used_len),
        )
        return RainFusionPlan(used_len=int(used_len), video_spans=spans)

    def _forward_sparse_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        plan: RainFusionPlan,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        try:
            from mindiesd import sparse_attention
        except ImportError:
            raise ImportError(_MISSING_MINDIESD)
        if plan.video_spans is not None and not _supports_video_spans(sparse_attention):
            raise ValueError(_INCOMPATIBLE_MINDIESD)
        extra = attn_metadata.extra if attn_metadata else {}
        requested = extra.get("kv_cache_dtype", self.rainfusion.precision)
        reason = None
        if requested in ("float", "bf16"):
            precision = "bf16"
        else:
            precision = requested
            if not _mindiesd_supports_precision():
                reason = "MindIE-SD sparse_attention must explicitly support precision"
            elif requested in ("fp8", "mxfp4") and query.shape[0] != 1:
                reason = "quantized Wan BSA requires batch size 1"
            elif requested in ("fp8", "mxfp4") and (query.shape[-1] < 64 or query.shape[-1] & (query.shape[-1] - 1)):
                reason = "BSA Hadamard rotations require a power-of-two head dimension of at least 64"
        if reason is not None:
            raise ValueError(
                f"RainFusion precision {requested!r} is unavailable: {reason}. "
                "Set diffusion_kv_cache_dtype or block_sparse.precision to a method supported by the installed "
                "MindIE-SD, or disable attention quantization. Automatic precision fallback is not performed."
            )

        logger.info_once("RainFusion uses MindIE-SD sparse attention, precision=%s.", precision)
        used = plan.used_len
        # Split query once: the valid prefix drives the kernel, the padding
        # tail is reused verbatim as the output padding below. All views,
        # zero-copy. split_with_sizes always yields both parts, including an
        # empty tail when the sequence needs no padding.
        q, q_pad = torch.split(query, [used, query.shape[1] - used], dim=1)
        k, v = key[:, :used], value[:, :used]
        # Single-frame (T=1) image fast path: MindIE-SD's stock multi-span and
        # rf_v2 mask builders unconditionally force first_frame_blocks dense. For
        # T=1 images, frame 0 IS 100% of the visual tokens, resulting in 0%
        # sparsity while paying rearrange/pooling overhead. Bypass first-frame
        # pinning for T=1 spans (keeping dense context + diagonal self-blocks).
        if _is_single_frame_plan(plan):
            out = self._forward_sparse_npu_single_frame(q, k, v, plan, precision=precision, extra=extra)
        else:
            # Ulysses has already gathered the full sequence onto this rank and split
            # the heads, so read the head count off the tensor rather than num_heads.
            common_kwargs: dict[str, object] = {
                # rf_v2 ignores precision on non-A5 devices. Route all quantized
                # layouts through rf_v3 and let MindIE validate their block geometry.
                "sparse_type": "rf_v3" if precision != "bf16" else "rf_v2",
                "scale": self.softmax_scale,
                "head_num": query.shape[-2],
                "input_layout": _INPUT_LAYOUT,
                "inner_precise": 4 if precision != "bf16" else _INNER_PRECISE,
                "block_size": _BLOCK_SIZE,
                "sparsity": self.rainfusion.sparsity,
                "precision": precision,
            }
            if plan.video_spans is not None:
                out = sparse_attention(
                    q,
                    k,
                    v,
                    video_spans=plan.video_spans,
                    **common_kwargs,
                )
            else:
                assert plan.prefix_len is not None and plan.latent_shape is not None
                common_kwargs.update(
                    txt_len=plan.prefix_len,
                    latent_shape_q=plan.latent_shape,
                    latent_shape_k=plan.latent_shape,
                )
                out = sparse_attention(q, k, v, **common_kwargs)
        if used == query.shape[1]:
            return out
        # Only the first ``used`` rows are read back downstream, so the padding
        # payload is free. Reuse the query tail split off above instead of
        # zeroing a fresh buffer: a single cat write, no extra allocation, and
        # always finite values (uninitialized memory could hold NaN bit
        # patterns).
        return torch.cat([out, q_pad], dim=1)

    def _forward_sparse_npu_single_frame(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        plan: RainFusionPlan,
        *,
        precision: str,
        extra: dict,
    ) -> torch.Tensor:
        head_num = q.shape[-2]
        seq_len = q.shape[1]
        kernel = os.getenv("VLLM_OMNI_RF_KERNEL", "rf_v3" if precision != "bf16" else "ada_bsa").lower()
        keep_diag = os.getenv("VLLM_OMNI_RF_KEEP_DIAG", "1") != "0"
        use_fp16 = os.getenv("VLLM_OMNI_RF_FP16", "0") == "1"
        inner_precise_env = os.getenv("VLLM_OMNI_RF_INNER_PRECISE")
        if inner_precise_env is not None:
            inner_precise = int(inner_precise_env)
        else:
            inner_precise = 1 if use_fp16 else (4 if precision != "bf16" else _INNER_PRECISE)
        # CANN RainFusionAttention rejects inner_precise != 0 when dtype is BF16 (errno 561103).
        if kernel == "rf_v2" and not use_fp16 and inner_precise != 0:
            inner_precise = 0

        logger.info_once(
            "RAINFUSION_ATTN T=1 single-frame path active: kernel=%s, sparsity=%.2f, "
            "precision=%s, fp16=%s, inner_precise=%d, keep_diag=%s, used_len=%d.",
            kernel,
            self.rainfusion.sparsity,
            precision,
            use_fp16,
            inner_precise,
            keep_diag,
            seq_len,
        )

        if kernel == "ada_bsa":
            from mindiesd.layers.flash_attn.sparse_flash_attn_ada_bsa import (
                ada_block_sparse_attention,
                get_estimate_mask,
            )

            step_idx = get_forward_context().denoise_step_idx if is_forward_context_available() else None
            eff_sparsity = self.rainfusion.sparsity
            layer_sp_raw = os.getenv("VLLM_OMNI_ADABSA_LAYER_SPARSITY", "").strip()
            layer_sp_override = (
                _lookup_layer_sparsity(layer_sp_raw, step_idx, self.layer_idx)
                if (layer_sp_raw and step_idx is not None)
                else None
            )
            if layer_sp_override is not None:
                eff_sparsity = layer_sp_override
            else:
                step_sched_raw = os.getenv("VLLM_OMNI_ADABSA_STEP_SPARSITIES", "").strip()
                if step_sched_raw and step_idx is not None:
                    sched = _parse_float_schedule(step_sched_raw)
                    if sched:
                        eff_sparsity = sched[step_idx] if step_idx < len(sched) else sched[-1]

            cdf_threshold = float(os.getenv("VLLM_OMNI_ADABSA_CDF", "1.0"))
            step_cdf_raw = os.getenv("VLLM_OMNI_ADABSA_STEP_CDFS", "").strip()
            if step_cdf_raw and step_idx is not None:
                cdf_sched = _parse_float_schedule(step_cdf_raw)
                if cdf_sched:
                    cdf_threshold = cdf_sched[step_idx] if step_idx < len(cdf_sched) else cdf_sched[-1]

            stride = int(os.getenv("VLLM_OMNI_ADABSA_STRIDE", "8"))
            if stride != 8 and os.getenv("VLLM_OMNI_ADABSA_ALLOW_UNSAFE_STRIDE", "0") != "1":
                logger.warning_once(
                    "Clamping VLLM_OMNI_ADABSA_STRIDE=%d to 8 (MindIE-SD sparse_block_estimate "
                    "hardcodes 16=sparseSize/8 in SoftMaxShapeInfo).",
                    stride,
                )
                stride = 8

            # Determine prefix (text/reference) token count for multi-block dense pinning.
            video_spans_2d = plan.video_spans
            if video_spans_2d is None and plan.prefix_len is not None and plan.latent_shape is not None:
                video_spans_2d = ({"start": int(plan.prefix_len), "latent_shape": list(plan.latent_shape)},)
            prefix_len = int(video_spans_2d[0]["start"]) if (video_spans_2d and len(video_spans_2d) >= 1) else int(plan.prefix_len or 0)
            num_blocks = math.ceil(seq_len / _BLOCK_SIZE)
            n_txt_blocks = min(num_blocks, math.ceil(prefix_len / _BLOCK_SIZE)) if prefix_len > 0 else 0

            # If _denoise() globally pre-permuted T2I visual tokens once before Step 0,
            # tokens are ALREADY in exact 2D tile order -> skip per-layer gather/scatter!
            pre_permuted_2d = _is_adabsa_pre_permuted()
            use_2d = (os.getenv("VLLM_OMNI_ADABSA_2D", "0") == "1") and not pre_permuted_2d
            use_fp16_ada = os.getenv("VLLM_OMNI_ADABSA_FP16", "0") == "1" and q.dtype == torch.bfloat16

            # Native BSND ada_block_sparse_attention (bit-exact cos=1.0, max_diff=0.0 when fed
            # clean BNSD smask/sct; avoids MindIE-SD sparse_block_estimate.h:1006 BSH/BSND bug):
            # - Reuse steps: ZERO transposes on Q, K, V, or Output!
            # - Refresh steps: ONLY 2 transposes (Q, K for BNSD estimate), 0 V/Output transpose!
            use_native_bsnd = (
                not use_2d
                and not use_fp16_ada
                and os.getenv("VLLM_OMNI_ADABSA_BSND", "1") != "0"
            )

            # Resolve cross-step AdaBSA mask cache first so native BSND reuse steps skip Q/K transposes!
            mask_reuse_raw = os.getenv("VLLM_OMNI_ADABSA_MASK_REUSE", "").strip()
            pin_text = os.getenv("VLLM_OMNI_ADABSA_PIN_TEXT", "1") != "0"
            pin_rows = os.getenv("VLLM_OMNI_ADABSA_PIN_TEXT_ROWS", "1") != "0"
            bsnd_pool_raw = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL", "0").strip()
            use_bsnd_pool = bsnd_pool_raw not in ("", "0", "false", "False")
            bsnd_pool_mode = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_MODE", "ypool4").strip().lower()
            bsnd_pool_pin2d = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_PIN2D", "7nbr").strip().lower()
            bsnd_pool_stride = int(os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_STRIDE", "2") or "2")
            if bsnd_pool_stride <= 0 or _BLOCK_SIZE % bsnd_pool_stride != 0:
                bsnd_pool_stride = 2
            bsnd_pool_triton = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_TRITON", "1") != "0"
            bsnd_pool_fp32 = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_FP32", "0") == "1"
            bsnd_pool_keep_diag = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_KEEP_DIAG", "1") != "0"
            bsnd_pool_split2 = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_SPLIT2", "1") != "0"
            bsnd_pool_tridiag = os.getenv("VLLM_OMNI_ADABSA_BSND_POOL_TRIDIAG", "1") != "0"

            # Derive 2D block-row stride (w_blk = W_tok // 16 = 8 at 4K) when visual tokens are
            # globally pre-permuted into 8x16 AdaBSA blocks so vertical y=256*k neighbors are pinned.
            bsnd_pool_w_blk = 0
            if pre_permuted_2d and video_spans_2d and len(video_spans_2d) == 1:
                try:
                    t_tok, h_tok, w_tok = _span_shape(video_spans_2d[0])
                    if t_tok == 1 and h_tok % 8 == 0 and w_tok % 16 == 0 and w_tok >= 32:
                        bsnd_pool_w_blk = w_tok // 16
                except Exception:
                    bsnd_pool_w_blk = 0

            smask = None
            sct = None
            mask_cache_key = (seq_len, head_num, n_txt_blocks, str(q.device))
            chunk_idx = 0
            mask_cache: dict[int, tuple] | None = None
            refresh_steps: frozenset[int] = frozenset()
            if mask_reuse_raw and step_idx is not None:
                overlap_chunks = int(os.getenv("VLLM_OMNI_NPU_ULYSSES_OVERLAP_CHUNKS", "0") or "0")
                if overlap_chunks > 1:
                    if getattr(self, "_adabsa_last_step", None) == step_idx:
                        chunk_idx = (getattr(self, "_adabsa_chunk_idx", 0) + 1) % overlap_chunks
                    else:
                        chunk_idx = 0
                else:
                    chunk_idx = 0
                self._adabsa_last_step = step_idx
                self._adabsa_chunk_idx = chunk_idx

                mask_cache = getattr(self, "_adabsa_mask_cache", None)
                if not isinstance(mask_cache, dict):
                    mask_cache = {}
                    self._adabsa_mask_cache = mask_cache
                default_rset, layer_rsets = _parse_mask_reuse_spec(mask_reuse_raw)
                refresh_steps = (
                    layer_rsets[self.layer_idx]
                    if (self.layer_idx is not None and self.layer_idx in layer_rsets)
                    else default_rset
                )
                cached_mask = mask_cache.get(chunk_idx)
                if (
                    step_idx not in refresh_steps
                    and cached_mask is not None
                    and cached_mask[0] < step_idx
                    and cached_mask[1] == mask_cache_key
                ):
                    smask, sct = cached_mask[2], cached_mask[3]
                    cached_sp = cached_mask[4] if len(cached_mask) >= 5 else eff_sparsity
                    cached_topk = cached_mask[5] if len(cached_mask) >= 6 else None
                    # When reusing an earlier lower-sparsity mask (e.g. Step 0 sp=0.80 -> Step 1 sp=0.92),
                    # trim the saved sorted top-k ranking in ~0.03 ms so Step 1 gets full tighter sparsity.
                    if cached_topk is not None and eff_sparsity > cached_sp + 1e-6:
                        new_keep_k = max(1, min(num_blocks, math.ceil(num_blocks * (1.0 - eff_sparsity))))
                        if new_keep_k < cached_topk.shape[-1]:
                            trimmed_topk = cached_topk[..., :new_keep_k]
                            smask, sct = _build_smask_from_topk(
                                trimmed_topk,
                                num_blocks,
                                n_txt_blocks,
                                keep_diag=bsnd_pool_keep_diag,
                                keep_tridiag=bsnd_pool_tridiag,
                                w_blk=bsnd_pool_w_blk,
                                pin_2d_mode=bsnd_pool_pin2d,
                                has_straddle=(prefix_len % _BLOCK_SIZE != 0),
                                pin_text=pin_text,
                                pin_text_rows=pin_rows,
                            )
                            mask_cache[chunk_idx] = (
                                step_idx,
                                mask_cache_key,
                                smask,
                                sct,
                                eff_sparsity,
                                trimmed_topk,
                            )
                elif chunk_idx == 0 and cached_mask is not None and cached_mask[0] >= step_idx:
                    mask_cache.clear()

            if use_native_bsnd:
                q_c = q if q.is_contiguous() else q.contiguous()
                k_c = k if k.is_contiguous() else k.contiguous()
                v_c = v if v.is_contiguous() else v.contiguous()
                q_bnsd_est = None
                k_bnsd_est = None
                if smask is None or sct is None:
                    topk_saved = None
                    if use_bsnd_pool:
                        save_topk = (
                            mask_cache is not None
                            and step_idx is not None
                            and (step_idx > 0 or 0 in refresh_steps)
                        )
                        smask, sct, topk_saved = _estimate_mask_bsnd_pool(
                            q_c,
                            k_c,
                            scale=self.softmax_scale,
                            sparsity=eff_sparsity,
                            cdf_threshold=cdf_threshold,
                            block_size=_BLOCK_SIZE,
                            n_txt_blocks=n_txt_blocks,
                            prefix_len=prefix_len,
                            pool_stride=bsnd_pool_stride,
                            pool_mode=bsnd_pool_mode,
                            w_blk=bsnd_pool_w_blk,
                            pin_2d_mode=bsnd_pool_pin2d,
                            use_split2=bsnd_pool_split2,
                            use_triton=bsnd_pool_triton,
                            fp32_matmul=bsnd_pool_fp32,
                            keep_diag=bsnd_pool_keep_diag,
                            keep_tridiag=bsnd_pool_tridiag,
                            pin_text=pin_text,
                            pin_text_rows=pin_rows,
                            save_topk=save_topk,
                        )
                    else:
                        # Only transpose Q & K for bug-free BNSD sparse_block_estimate; V & Output stay BSND!
                        q_bnsd_est = q_c.transpose(1, 2).contiguous()
                        k_bnsd_est = k_c.transpose(1, 2).contiguous()
                        smask, sct = get_estimate_mask(
                            q_bnsd_est,
                            k_bnsd_est,
                            None,
                            scale=self.softmax_scale,
                            head_num=head_num,
                            is_causal=False,
                            input_layout="BNSD",
                            sparsity=eff_sparsity,
                            cdf_threshold=cdf_threshold,
                            sparse_size=_BLOCK_SIZE,
                            stride=stride,
                        )
                        if n_txt_blocks > 0 and pin_text:
                            if n_txt_blocks > 1 or pin_rows:
                                smask[:, :, :, :n_txt_blocks] = 1
                                if pin_rows:
                                    smask[:, :, :n_txt_blocks, :num_blocks] = 1
                                sct = smask[:, :, :, :num_blocks].sum(dim=-1, dtype=torch.int32)
                    if mask_cache is not None and step_idx is not None and (step_idx > 0 or 0 in refresh_steps):
                        mask_cache[chunk_idx] = (
                            step_idx,
                            mask_cache_key,
                            smask,
                            sct,
                            eff_sparsity,
                            topk_saved,
                        )

                # Opt-in CANN 9.2.1 native npu_block_sparse_attention (BNSD, inner_precise=0) on
                # mask-refresh calls where Q/K BNSD are ALREADY materialized (beats MindIE-SD BSND
                # by +0.65 ms/L at sp=0.75 with cos=0.999999).
                refresh_bsa_raw = os.getenv("VLLM_OMNI_ADABSA_REFRESH_NPU_BSA", "0").strip()
                if (
                    q_bnsd_est is not None
                    and refresh_bsa_raw not in ("", "0", "false", "False")
                    and q_c.dtype == torch.bfloat16
                ):
                    max_sp = 0.80 if refresh_bsa_raw == "1" else float(refresh_bsa_raw)
                    if eff_sparsity <= max_sp:
                        import torch_npu

                        out_bnsd, _ = torch_npu.npu_block_sparse_attention(
                            q_bnsd_est,
                            k_bnsd_est,
                            v_c.transpose(1, 2).contiguous(),
                            smask[:, :, :num_blocks, :num_blocks].to(torch.int8).contiguous(),
                            [_BLOCK_SIZE, _BLOCK_SIZE],
                            q_input_layout="BNSD",
                            kv_input_layout="BNSD",
                            num_key_value_heads=head_num,
                            scale_value=self.softmax_scale,
                            inner_precise=0,
                            softmax_lse_flag=0,
                        )
                        return out_bnsd.transpose(1, 2).contiguous()
                q_bnsd_est = None
                k_bnsd_est = None
                return ada_block_sparse_attention(
                    q_c,
                    k_c,
                    v_c,
                    smask,
                    sct,
                    scale=self.softmax_scale,
                    head_num=head_num,
                    is_causal=False,
                    input_layout="BSND",
                    sparse_size=_BLOCK_SIZE,
                )

            inv_2d = None
            if use_2d and video_spans_2d is not None and len(video_spans_2d) == 1:
                start0 = int(video_spans_2d[0]["start"])
                shape0 = _span_shape(video_spans_2d[0])
                if start0 + math.prod(shape0) == seq_len:
                    from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import _span_rearranged_indices

                    cache_key = ("ada2d", start0, shape0, seq_len, str(q.device))
                    cached_2d = _RF_SINGLE_FRAME_PERM_CACHE.get(cache_key)
                    if cached_2d is None:
                        prefix_idx = torch.arange(0, start0, device=q.device, dtype=torch.long)
                        img_idx = _span_rearranged_indices(start0, shape0, _INPUT_LAYOUT, q.device)
                        perm_2d = torch.cat((prefix_idx, img_idx), dim=0)
                        inv_2d = torch.empty_like(perm_2d)
                        inv_2d[perm_2d] = torch.arange(seq_len, device=q.device, dtype=torch.long)
                        cached_2d = (perm_2d, inv_2d, None, 0)
                        _RF_SINGLE_FRAME_PERM_CACHE[cache_key] = cached_2d
                        if len(_RF_SINGLE_FRAME_PERM_CACHE) > _RF_PERM_CACHE_MAX:
                            _RF_SINGLE_FRAME_PERM_CACHE.popitem(last=False)
                    else:
                        perm_2d, inv_2d = cached_2d[0], cached_2d[1]
                    q_bnsd = q.transpose(1, 2).index_select(2, perm_2d)
                    k_bnsd = k.transpose(1, 2).index_select(2, perm_2d)
                    v_bnsd = v.transpose(1, 2).index_select(2, perm_2d)
                    if not q_bnsd.is_contiguous():
                        q_bnsd = q_bnsd.contiguous()
                        k_bnsd = k_bnsd.contiguous()
                        v_bnsd = v_bnsd.contiguous()
            if inv_2d is None:
                q_bnsd = q.transpose(1, 2).contiguous()
                k_bnsd = k.transpose(1, 2).contiguous()
                v_bnsd = v.transpose(1, 2).contiguous()

            eff_scale = self.softmax_scale
            restore_scale = 1.0
            out_dtype = q_bnsd.dtype
            if use_fp16_ada:
                in_scale_raw = extra.get("laser_input_scale", 256.0)
                in_scale = float(in_scale_raw) if isinstance(in_scale_raw, (int, float)) and in_scale_raw > 1 else 256.0
                inv_in_scale = 1.0 / in_scale
                q_bnsd = (q_bnsd * inv_in_scale).to(torch.float16)
                k_bnsd = (k_bnsd * inv_in_scale).to(torch.float16)
                v_bnsd = (v_bnsd * inv_in_scale).to(torch.float16)
                eff_scale = self.softmax_scale * (in_scale * in_scale)
                restore_scale = in_scale

            if smask is None or sct is None:
                smask, sct = get_estimate_mask(
                    q_bnsd,
                    k_bnsd,
                    v_bnsd,
                    scale=eff_scale,
                    head_num=head_num,
                    is_causal=False,
                    input_layout="BNSD",
                    sparsity=eff_sparsity,
                    cdf_threshold=cdf_threshold,
                    sparse_size=_BLOCK_SIZE,
                    stride=stride,
                )
                if n_txt_blocks > 0 and os.getenv("VLLM_OMNI_ADABSA_PIN_TEXT", "1") != "0":
                    pin_rows = os.getenv("VLLM_OMNI_ADABSA_PIN_TEXT_ROWS", "1") != "0"
                    if n_txt_blocks > 1 or pin_rows:
                        smask[:, :, :, :n_txt_blocks] = 1
                        if pin_rows:
                            smask[:, :, :n_txt_blocks, :num_blocks] = 1
                        sct = smask[:, :, :, :num_blocks].sum(dim=-1, dtype=torch.int32)
                if mask_cache is not None and step_idx is not None and (step_idx > 0 or 0 in refresh_steps):
                    mask_cache[chunk_idx] = (step_idx, mask_cache_key, smask, sct)

            out_bnsd = ada_block_sparse_attention(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                smask,
                sct,
                scale=eff_scale,
                head_num=head_num,
                is_causal=False,
                input_layout="BNSD",
                sparse_size=_BLOCK_SIZE,
            )
            if use_fp16_ada:
                out_bnsd = out_bnsd.to(out_dtype) * restore_scale
            if inv_2d is not None:
                out_bsnd = out_bnsd.transpose(1, 2).index_select(1, inv_2d)
                return out_bsnd if out_bsnd.is_contiguous() else out_bsnd.contiguous()
            return out_bnsd.transpose(1, 2).contiguous()

        video_spans = plan.video_spans
        if video_spans is None:
            assert plan.prefix_len is not None and plan.latent_shape is not None
            video_spans = ({"start": int(plan.prefix_len), "latent_shape": list(plan.latent_shape)},)

        from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v2 import (
            _index_sequence,
            avgpool,
            get_mask_index,
            rain_fusion_attention,
        )

        perm, inv, dense_idx, num_blocks = _get_cached_single_frame_permutation(
            video_spans, seq_len, _BLOCK_SIZE, _INPUT_LAYOUT, q.device
        )
        q_rf = _index_sequence(q, perm, _INPUT_LAYOUT)
        k_rf = _index_sequence(k, perm, _INPUT_LAYOUT)
        v_rf = _index_sequence(v, perm, _INPUT_LAYOUT)

        qkv_pool = avgpool(torch.cat((q_rf, k_rf, v_rf), dim=0), _BLOCK_SIZE, _INPUT_LAYOUT)
        query_pool, key_pool, _ = torch.chunk(qkv_pool, 3, dim=0)
        # Exact tie-free FP32 top-k scatter (monotonic equivalent to softmax top-k,
        # without BF16 softmax quantization ties that inflate block density).
        scores = torch.einsum("blnd,bsnd->bnls", query_pool.float(), key_pool.float()) * self.softmax_scale
        keep_len = max(1, math.ceil(scores.shape[-1] * (1.0 - self.rainfusion.sparsity)))
        topk_idx = torch.topk(scores, k=keep_len, dim=-1).indices
        mask = torch.zeros(scores.shape, dtype=torch.bool, device=scores.device)
        mask.scatter_(-1, topk_idx, True)
        if keep_diag:
            diag = torch.arange(num_blocks, device=mask.device, dtype=torch.long)
            mask[:, :, diag, diag] = True
        if dense_idx is not None:
            mask[:, :, dense_idx, :] = True
            mask[:, :, :, dense_idx] = True

        if kernel == "eagle_bsa":
            from mindiesd.layers import _custom_ops as mindie_ops

            out_bnsd, _ = mindie_ops.eagle_block_sparse_attention(
                q_rf.transpose(1, 2).contiguous(),
                k_rf.transpose(1, 2).contiguous(),
                v_rf.transpose(1, 2).contiguous(),
                block_sparse_mask=mask.to(torch.int8).contiguous(),
                block_shape=[_BLOCK_SIZE, _BLOCK_SIZE],
                q_input_layout="BNSD",
                kv_input_layout="BNSD",
                num_key_value_heads=head_num,
                scale_value=self.softmax_scale,
                inner_precise=inner_precise,
                actual_seq_lengths=[seq_len] * q_rf.shape[0],
                actual_seq_lengths_kv=[seq_len] * q_rf.shape[0],
            )
            out_rf = out_bnsd.transpose(1, 2).contiguous()
            return out_rf.index_select(1, inv)

        if kernel == "rf_v3":
            from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import bsa_sparse_attention_v3

            if len(video_spans) == 1:
                shape0 = _span_shape(video_spans[0])
                if int(video_spans[0]["start"]) + math.prod(shape0) == seq_len:
                    out, _ = bsa_sparse_attention_v3(
                        q,
                        k,
                        v,
                        scale=self.softmax_scale,
                        head_num=head_num,
                        input_layout=_INPUT_LAYOUT,
                        txt_len=int(video_spans[0]["start"]),
                        latent_shape_q=list(shape0),
                        latent_shape_k=list(shape0),
                        sparsity=self.rainfusion.sparsity,
                        block_size=_BLOCK_SIZE,
                        precision=precision,
                        inner_precise=inner_precise,
                        protect_first_frame=False,
                        cached_mask=mask.to(torch.int8),
                    )
                    return out

        # Default: MindIE-SD rf_v2 (ops.rain_fusion_attention) with T=1 mask
        select_idx = get_mask_index(mask)[0].transpose(0, 1)
        select_num_idx = mask[0].transpose(0, 1).sum(dim=-1)
        actual_seq = [seq_len] * q_rf.shape[0]
        eff_scale = self.softmax_scale
        restore_scale = 1.0
        out_dtype = q_rf.dtype
        if use_fp16:
            input_scale_raw = extra.get("laser_input_scale", 256.0)
            input_scale = float(input_scale_raw) if isinstance(input_scale_raw, (int, float)) and input_scale_raw > 1 else 256.0
            inv_scale = 1.0 / input_scale
            q_rf = (q_rf * inv_scale).to(torch.float16)
            k_rf = (k_rf * inv_scale).to(torch.float16)
            v_rf = (v_rf * inv_scale).to(torch.float16)
            eff_scale = self.softmax_scale * (input_scale**2)
            restore_scale = input_scale

        out_rf = rain_fusion_attention(
            q_rf.squeeze(0),
            k_rf.squeeze(0),
            v_rf.squeeze(0),
            scale=eff_scale,
            head_num=head_num,
            input_layout="TND",
            select_idx=select_idx,
            select_num_idx=select_num_idx,
            blockshape=[_BLOCK_SIZE, _BLOCK_SIZE],
            actual_seq_lengths=actual_seq,
            actual_seq_lengths_kv=actual_seq,
            inner_precise=inner_precise,
        ).unsqueeze(0)
        if use_fp16:
            out_rf = out_rf.to(out_dtype) * restore_scale
        return out_rf.index_select(1, inv)
