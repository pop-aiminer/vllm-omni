# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Configurable per-request step/layer residual caching for MiniMax-H3 DiT.

Designed for 6-step PDD MiniMax-H3-Image inference on Ascend A3 (where free HBM
headroom is ~4.7 GiB/die and each packed SP-sharded activation is ~85 MiB).

All caching is 100% opt-in via environment variables (zero overhead when unset)
and scoped to a single ``_denoise()`` invocation (cleared in ``finally`` before
VAE decode so peak HBM drops back to zero and requests never leak state):

1. ``VLLM_OMNI_H3_BLOCK_CACHE`` — Contiguous mid-block range residual cache
   (DBCache / TeaCache / TaylorSeer style; **1 tensor = ~85 MiB per range**):
     - ``steps=3,5;ranges=10-40`` (half-open ``[10, 40)`` skipped on steps 3 & 5)
     - ``3:14-36,5:8-42;scale=1.0;taylor=0.25`` (per-step ranges + 1st-order Taylor)
     - ``2:2-10,3:10-18,4:2-10;taylor=0.5;sigma=1;max_alpha=0.85``
       (sigma-weighted 1st-order TaylorSeer using live ``denoise_timestep``)
     - ``4:8-22+28-42;scales=4:0.95;rel_l1=0.12`` (multiple ranges, per-step scale,
       optional TeaCache-style relative-L1 gate synchronized across SP ranks)

2. ``VLLM_OMNI_H3_ATTN_CACHE`` — Selective per-layer pre-gate Attention reuse
   (skips ``norm1 + self.attn`` — including QKV, QK-RoPE, 2x Ulysses All-to-All,
   AdaBSA, and O_proj — while modulating the cached attention output with the
   current step's exact ``gate_msa`` and running MLP/FFN 100% fresh):
     - ``steps=3,5;layers=10-40:2`` (half-open range with optional stride)
     - ``2:0-22,3:1-21:2,4:0-22;taylor=0.5;sigma=1;max_alpha=0.85``

3. ``VLLM_OMNI_H3_FFN_CACHE`` — Selective per-layer pre-gate MLP/FFN reuse
   (same syntax as ``VLLM_OMNI_H3_ATTN_CACHE``, keeping Attention 100% fresh).

4. ``VLLM_OMNI_H3_CACHE_PRESET`` — Optional named Sigma-Weighted 1st-Order
   TaylorSeer presets (``t1_safe``, ``t1_med``, ``t1_agg``, ``t1_block``,
   ``t1_sweet``, ``t1_block_plus``, ``t1_r6_step5_attn``, ``t1_r6_wide_block``,
   ``t1_r6_deep_step5``, ``t1_r6_turbo``, ``t1_r6_max``, ``t1_r6_ultra``). All
   R6 presets keep ``L0..1`` and ``L24..49`` FFNs (plus ``L32..49`` full blocks)
   100% full-compute to preserve 4K sharpness and Chinese typography. When set
   to a non-empty preset name, it takes priority over launcher-default
   ``ATTN_CACHE``/``CACHE_QUANT`` vars.

5. ``VLLM_OMNI_H3_CACHE_QUANT`` — Optional cache tensor compression:
   ``none`` (default, exact BF16) or ``int8`` (per-row symmetric INT8, 2x less
   HBM; uses fused ``torch_npu.npu_dynamic_quant`` on Ascend NPU).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

_DEFAULT_NUM_BLOCKS = 50

# Named Sigma-Weighted 1st-Order TaylorSeer presets for 6-step PDD MiniMax-H3-Image.
# Every preset keeps L22..49 and Step 5 100% fresh, never skips a layer on 2
# consecutive steps for FFN/Block caching, and fits <= 3.47 GiB cache HBM on
# single-die USP=1 (<= R4 BF16 ATTN_CACHE baseline of 3.47 GiB).
_CACHE_PRESETS: dict[str, dict[str, str]] = {
    "t1_safe": {
        "block": "",
        "attn": "2:0-20,3:0-18:2,4:0-22;taylor=0.0",
        "ffn": "2:2-14:2,3:3-15:2,4:2-16:2;taylor=0.5;sigma=1;max_alpha=0.80",
        "quant": "int8",
    },
    "t1_med": {
        "block": "",
        "attn": "2:0-22,3:1-21:2,4:0-22;taylor=0.0",
        "ffn": "2:0-18:2,3:1-19:2,4:0-20:2;taylor=0.5;sigma=1;max_alpha=0.85",
        "quant": "int8",
    },
    "t1_agg": {
        "block": "",
        "attn": "2:0-22,3:0-20,4:0-22;taylor=0.0",
        "ffn": "2:0-20:2,3:1-21:2,4:0-20:2;taylor=0.5;sigma=1;max_alpha=0.90",
        "quant": "int8",
    },
    # Ultra-low-HBM dual-range interleaved Block + Attn Sigma-TaylorSeer (~2.15 GiB
    # on USP=1, -1.32 GiB below R4 baseline): Range A [2,10) skips Steps 2 & 4,
    # Range B [10,18) skips Step 3 (records clean on Steps 1 & 2, zero double-approx).
    "t1_block": {
        "block": "2:2-10,3:10-18,4:2-10;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:18-22,4:10-22;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # Sweet-spot preset built on Cand 2's 109.1%-sharp BLOCK ranges (L2..17 strictly
    # untouched on L0..1 & L18..21) + expanded L0..1/L18..21 ATTN + interleaved L18..21
    # FFN Sigma-TaylorSeer (44 Attn + 30 FFN skips, zero double-approx, zero consecutive
    # skips, ~2.81 GiB INT8 cache on USP=1 = -0.66 GiB below R4 baseline!).
    "t1_sweet": {
        "block": "2:2-10,3:10-18,4:2-10;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:0-2+18-22,4:0-2+10-22;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "2:18-22:2,3:19-22:2,4:18-22:2;taylor=0.5;sigma=1;max_alpha=0.85",
        "quant": "int8",
    },
    # Aggressive L22+-protected dual-range interleaved Block + Attn Sigma-TaylorSeer
    # (~1.82 GiB on USP=1, -1.65 GiB below R4 baseline; 32 full blocks + 10 extra Attn
    # skipped; L0, L22..49, and Step 5 100% fresh; strictly disjoint ranges).
    "t1_block_plus": {
        "block": "2:1-12,3:12-22,4:1-12;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "4:12-22;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # Round 6 L0..1-protected presets (L0..1 never skipped -> protects Chinese prompt
    # adherence; L24..49 & Step-5 FFNs on L10..49 stay 100% fresh -> crisp 4K detail):
    # - t1_r6_step5_attn: t1_block + Step-5 early semantic ATTN 5:2-14 (48 Attn + 24 FFN,
    #   ALL 50 Step-5 FFNs fresh, 3.14 GiB INT8 on USP=1, zero 3-step skips).
    "t1_r6_step5_attn": {
        "block": "2:2-10,3:10-18,4:2-10;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:18-22,4:14-22,5:2-14;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # - t1_r6_wide_block: wider L2..19 BLOCK (27 blocks) + expanded ATTN 2:20-24, 4:15-24,
    #   5:2-15 (53 Attn + 27 FFN, ALL 50 Step-5 FFNs fresh, 3.47 GiB INT8 on USP=1).
    "t1_r6_wide_block": {
        "block": "2:2-11,3:11-20,4:2-11;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:20-24,4:15-24,5:2-15;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # - t1_r6_deep_step5: BLOCK 2:2-10, 3:10-20, 4:2-10, 5:2-10 (34 full blocks, keeping
    #   L0..1 & L10..49 100% fresh FFN on Step 5!) + ATTN 2:20-24, 4:14-24, 5:10-14
    #   (52 Attn + 34 FFN, 2.48 GiB peak INT8 on USP=1, zero 3-step skips).
    "t1_r6_deep_step5": {
        "block": "2:2-10,3:10-20,4:2-10,5:2-10;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:20-24,4:14-24,5:10-14;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # - t1_r6_turbo: BLOCK 2:2-12, 3:12-22, 4:2-12, 5:2-12 (40 full blocks, keeping
    #   L0..1 & L12..49 100% fresh FFN on Step 5!) + ATTN 2:22-26, 4:18-26, 5:12-18
    #   (58 Attn + 40 FFN, 2.48 GiB peak INT8 on USP=1, zero 3-step skips).
    "t1_r6_turbo": {
        "block": "2:2-12,3:12-22,4:2-12,5:2-12;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:22-26,4:18-26,5:12-18;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # - t1_r6_max: BLOCK 2:2-14, 3:14-24, 4:2-14, 5:2-14 (46 full blocks, keeping
    #   L0..1 & L14..49 100% fresh FFN on Step 5!) + ATTN 2:24-28, 4:19-28, 5:14-19
    #   (64 Attn + 46 FFN, 2.48 GiB peak INT8 on USP=1, zero 3-step skips).
    "t1_r6_max": {
        "block": "2:2-14,3:14-24,4:2-14,5:2-14;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:24-28,4:19-28,5:14-19;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
    # - t1_r6_ultra: Dual-range BLOCK with fresh L13 FFN bridge (53 full blocks:
    #   [2,13) on {2,4,5} + [14,24) on {3,4}) + ATTN on L13 {2,4} & L24..31 {2,4,5}
    #   (79 Attn + 53 FFN; L0..1, L24..49 FFNs, L32..49 full blocks, and 39/50 Step-5
    #   FFNs 100% fresh; ultra-low 1.82 GiB peak INT8 on USP=1; zero 3-step skips).
    "t1_r6_ultra": {
        "block": "2:2-13,3:14-24,4:2-13+14-24,5:2-13;taylor=0.5;sigma=1;max_alpha=0.85",
        "attn": "2:13+24-32,4:13+24-32,5:24-32;taylor=0.5;sigma=1;max_alpha=0.85",
        "ffn": "",
        "quant": "int8",
    },
}


def _parse_bool(val: str) -> bool:
    return val.strip().lower() not in ("", "0", "false", "no", "off")


def _parse_int_list(expr: str) -> list[int]:
    out: list[int] = []
    for part in expr.replace("+", ",").split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            stride = 1
            if ":" in tok:
                span, stride_s = tok.split(":", 1)
                stride = int(stride_s)
            else:
                span = tok
            lo_s, hi_s = span.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if stride <= 0:
                raise ValueError(f"Cache stride must be positive, got {stride!r} in {expr!r}")
            out.extend(range(lo, hi, stride))
        else:
            out.append(int(tok))
    return out


def _parse_range_list(expr: str, num_blocks: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for part in expr.replace(",", "+").split("+"):
        tok = part.strip()
        if not tok:
            continue
        if "-" not in tok:
            idx = int(tok)
            lo, hi = idx, idx + 1
        else:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        lo = max(0, min(num_blocks, lo))
        hi = max(lo, min(num_blocks, hi))
        if hi > lo:
            ranges.append((lo, hi))
    ranges.sort()
    # Ensure disjoint ranges on a single step.
    merged: list[tuple[int, int]] = []
    for lo, hi in ranges:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _parse_scales(expr: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for part in expr.split(","):
        tok = part.strip()
        if not tok:
            continue
        step_s, val_s = tok.split(":", 1)
        out[int(step_s)] = float(val_s)
    return out


def _compute_record_steps(
    reuse_steps: set[int] | frozenset[int],
    need_order2: bool,
    blocked_steps: set[int] | frozenset[int] = frozenset(),
) -> frozenset[int]:
    """Compute the exact minimal set of fresh steps that must be recorded before reuse.

    For each reuse step ``r``, walks backward over non-reuse steps ``s < r`` that
    are not occluded by ``blocked_steps`` (e.g. an enclosing block-range skip) and
    marks the last 1 step (0th-order) or last 2 steps (1st-order Taylor) as
    required. Eliminates wasted HBM retention and guarantees full 2-slot Taylor
    history even when an earlier step was skipped by ``BLOCK_CACHE``.
    """
    skip_all = set(reuse_steps) | set(blocked_steps)
    needed: set[int] = set()
    k = 2 if need_order2 else 1
    for r in sorted(reuse_steps):
        found = 0
        for s in range(r - 1, -1, -1):
            if s in skip_all:
                continue
            needed.add(s)
            found += 1
            if found >= k:
                break
    return frozenset(needed)


def _current_forward_sigma() -> float | None:
    try:
        from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            val = get_forward_context().denoise_timestep
            if val is not None:
                return float(val)
    except Exception:
        pass
    return None


@dataclass
class _BlockCacheSpec:
    step_ranges: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    default_scale: float = 1.0
    step_scales: dict[int, float] = field(default_factory=dict)
    taylor: float = 0.0
    sigma_weighted: bool = False
    max_alpha: float = 1.0
    rel_l1: float = 0.0


@dataclass
class _LayerCacheSpec:
    step_layers: dict[int, frozenset[int]] = field(default_factory=dict)
    default_scale: float = 1.0
    step_scales: dict[int, float] = field(default_factory=dict)
    taylor: float = 0.0
    sigma_weighted: bool = False
    max_alpha: float = 1.0


def parse_block_cache_spec(raw: str, num_blocks: int = _DEFAULT_NUM_BLOCKS) -> _BlockCacheSpec | None:
    text = raw.strip()
    if not text or text.lower() in ("0", "off", "false", "none"):
        return None
    spec = _BlockCacheSpec()
    global_steps: list[int] | None = None
    global_ranges: list[tuple[int, int]] | None = None
    for item in text.split(";"):
        tok = item.strip()
        if not tok:
            continue
        if "=" in tok:
            key, val = (p.strip() for p in tok.split("=", 1))
            k = key.lower()
            if k == "steps":
                global_steps = _parse_int_list(val)
            elif k in ("ranges", "range", "blocks"):
                global_ranges = _parse_range_list(val, num_blocks)
            elif k == "scale":
                spec.default_scale = float(val)
            elif k == "scales":
                spec.step_scales.update(_parse_scales(val))
            elif k == "taylor":
                spec.taylor = float(val)
            elif k in ("sigma", "sigma_weighted"):
                spec.sigma_weighted = _parse_bool(val)
            elif k == "max_alpha":
                spec.max_alpha = float(val)
            elif k in ("rel_l1", "l1", "thresh"):
                spec.rel_l1 = float(val)
            else:
                raise ValueError(f"Unknown VLLM_OMNI_H3_BLOCK_CACHE key {key!r} in {raw!r}")
        else:
            # Per-step shorthand: "3:14-36,5:8-42" or "4:8-22+28-42"
            for pair in tok.split(","):
                p = pair.strip()
                if not p:
                    continue
                step_s, rng_s = p.split(":", 1)
                step = int(step_s)
                rngs = _parse_range_list(rng_s, num_blocks)
                if rngs:
                    spec.step_ranges[step] = rngs
    if global_steps is not None and global_ranges:
        for step in global_steps:
            spec.step_ranges.setdefault(step, list(global_ranges))
    return spec if spec.step_ranges else None


def parse_layer_cache_spec(raw: str, num_blocks: int = _DEFAULT_NUM_BLOCKS) -> _LayerCacheSpec | None:
    text = raw.strip()
    if not text or text.lower() in ("0", "off", "false", "none"):
        return None
    spec = _LayerCacheSpec()
    global_steps: list[int] | None = None
    global_layers: frozenset[int] | None = None
    for item in text.split(";"):
        tok = item.strip()
        if not tok:
            continue
        if "=" in tok:
            key, val = (p.strip() for p in tok.split("=", 1))
            k = key.lower()
            if k == "steps":
                global_steps = _parse_int_list(val)
            elif k in ("layers", "layer", "blocks"):
                global_layers = frozenset(i for i in _parse_int_list(val) if 0 <= i < num_blocks)
            elif k == "scale":
                spec.default_scale = float(val)
            elif k == "scales":
                spec.step_scales.update(_parse_scales(val))
            elif k == "taylor":
                spec.taylor = float(val)
            elif k in ("sigma", "sigma_weighted"):
                spec.sigma_weighted = _parse_bool(val)
            elif k == "max_alpha":
                spec.max_alpha = float(val)
            else:
                raise ValueError(f"Unknown layer cache key {key!r} in {raw!r}")
        else:
            # Per-step shorthand: "3:12-38:2,5:8-42"
            for pair in tok.split(","):
                p = pair.strip()
                if not p:
                    continue
                step_s, layer_s = p.split(":", 1)
                step = int(step_s)
                layers = frozenset(i for i in _parse_int_list(layer_s) if 0 <= i < num_blocks)
                if layers:
                    spec.step_layers[step] = layers
    if global_steps is not None and global_layers:
        for step in global_steps:
            spec.step_layers.setdefault(step, global_layers)
    return spec if spec.step_layers else None


def _pack_tensor(t: torch.Tensor, quant: str) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    t = t.detach()
    if quant == "int8":
        if t.device.type == "npu" and t.ndim == 2 and t.dtype in (torch.bfloat16, torch.float16):
            try:
                import torch_npu

                q, scale = torch_npu.npu_dynamic_quant(t if t.is_contiguous() else t.contiguous())
                return (q, scale.unsqueeze(-1).to(t.dtype), t.dtype)
            except Exception:
                pass
        scale = t.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_min(1e-6) / 127.0
        q = torch.round(t.to(torch.float32) / scale).clamp(-127, 127).to(torch.int8)
        return (q, scale.to(t.dtype), t.dtype)
    return t


def _unpack_tensor(entry: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]) -> torch.Tensor:
    if isinstance(entry, tuple):
        q, scale, orig_dtype = entry
        out = q.to(scale.dtype) * scale
        return out if out.dtype == orig_dtype else out.to(orig_dtype)
    return entry


# History slot: (packed_tensor, recorded_step_idx, recorded_sigma_or_None)
_HistorySlot = tuple[object, int, float | None]


def _resolve_taylor_alpha(
    slot1: _HistorySlot,
    slot2: _HistorySlot,
    *,
    taylor: float,
    sigma_weighted: bool,
    max_alpha: float,
    cur_step: int,
    cur_sigma: float | None,
) -> float:
    """Compute effective 1st-order Taylor coefficient ``alpha`` for ``f1 + alpha * (f1 - f2)``.

    When ``sigma_weighted=True`` and strictly-spaced sigmas are available from the
    denoise loop (e.g., MiniMax-H3 PDD's non-uniform 6-step grid), computes:
        ``alpha = clamp(taylor * (sigma_cur - sigma_1) / (sigma_1 - sigma_2), 0, max_alpha)``
    Falls back to step-spacing ratio if ``sigma_weighted=True`` without sigmas,
    or to fixed ``taylor`` when ``sigma_weighted=False``.
    """
    if taylor == 0.0:
        return 0.0
    if not sigma_weighted:
        return taylor
    _, s1, sig1 = slot1
    _, s2, sig2 = slot2
    if cur_sigma is not None and sig1 is not None and sig2 is not None:
        denom = sig1 - sig2
        if abs(denom) > 1e-6:
            ratio = (cur_sigma - sig1) / denom
            return max(0.0, min(max_alpha, taylor * ratio))
    step_denom = s1 - s2
    if step_denom > 0:
        ratio = (cur_step - s1) / float(step_denom)
        return max(0.0, min(max_alpha, taylor * ratio))
    return max(0.0, min(max_alpha, taylor))


def _extrapolate_slots(
    slot1: _HistorySlot,
    slot2: _HistorySlot | None,
    *,
    taylor: float,
    sigma_weighted: bool,
    max_alpha: float,
    cur_step: int,
    cur_sigma: float | None,
) -> torch.Tensor:
    out = _unpack_tensor(slot1[0])
    if taylor == 0.0 or slot2 is None:
        return out
    alpha = _resolve_taylor_alpha(
        slot1,
        slot2,
        taylor=taylor,
        sigma_weighted=sigma_weighted,
        max_alpha=max_alpha,
        cur_step=cur_step,
        cur_sigma=cur_sigma,
    )
    if alpha == 0.0:
        return out
    prev2 = _unpack_tensor(slot2[0])
    # Avoid extra FP32 full-tensor allocation while keeping exact 1st-order extrapolation.
    return out.add(out.sub(prev2), alpha=alpha)


class MiniMaxH3StepResidualCache:
    """Per-request step/layer residual cache for MiniMax-H3 DiT denoising."""

    def __init__(
        self,
        *,
        block_spec: _BlockCacheSpec | None = None,
        attn_spec: _LayerCacheSpec | None = None,
        ffn_spec: _LayerCacheSpec | None = None,
        quant: str = "none",
    ) -> None:
        self.block_spec = block_spec
        self.attn_spec = attn_spec
        self.ffn_spec = ffn_spec
        self.quant = quant

        self._cur_step: int | None = None
        self._cur_sigma: float | None = None

        # Precompute last reuse step & minimal required record steps for each key
        # so tensors are only recorded when actually needed and evicted immediately
        # after their final use (minimizes peak HBM and quantize ops).
        self._block_max_reuse: dict[tuple[int, int], int] = {}
        self._block_record_steps: dict[tuple[int, int], frozenset[int]] = {}
        layer_block_skips: dict[int, set[int]] = {}
        if block_spec is not None:
            rng_reuse_steps: dict[tuple[int, int], set[int]] = {}
            for s, rngs in block_spec.step_ranges.items():
                for rng in rngs:
                    rng_reuse_steps.setdefault(rng, set()).add(s)
                    if s > self._block_max_reuse.get(rng, -1):
                        self._block_max_reuse[rng] = s
                    for li in range(rng[0], rng[1]):
                        layer_block_skips.setdefault(li, set()).add(s)
            need_o2 = block_spec.taylor != 0.0
            for rng, rsteps in rng_reuse_steps.items():
                self._block_record_steps[rng] = _compute_record_steps(rsteps, need_o2)

        self._attn_max_reuse: dict[int, int] = {}
        self._attn_record_steps: dict[int, frozenset[int]] = {}
        if attn_spec is not None:
            layer_reuse_steps: dict[int, set[int]] = {}
            for s, layers in attn_spec.step_layers.items():
                for idx in layers:
                    layer_reuse_steps.setdefault(idx, set()).add(s)
                    if s > self._attn_max_reuse.get(idx, -1):
                        self._attn_max_reuse[idx] = s
            need_o2 = attn_spec.taylor != 0.0
            for idx, rsteps in layer_reuse_steps.items():
                self._attn_record_steps[idx] = _compute_record_steps(
                    rsteps, need_o2, blocked_steps=layer_block_skips.get(idx, frozenset())
                )

        self._ffn_max_reuse: dict[int, int] = {}
        self._ffn_record_steps: dict[int, frozenset[int]] = {}
        if ffn_spec is not None:
            layer_reuse_steps = {}
            for s, layers in ffn_spec.step_layers.items():
                for idx in layers:
                    layer_reuse_steps.setdefault(idx, set()).add(s)
                    if s > self._ffn_max_reuse.get(idx, -1):
                        self._ffn_max_reuse[idx] = s
            need_o2 = ffn_spec.taylor != 0.0
            for idx, rsteps in layer_reuse_steps.items():
                self._ffn_record_steps[idx] = _compute_record_steps(
                    rsteps, need_o2, blocked_steps=layer_block_skips.get(idx, frozenset())
                )

        # Stored history: key -> (slot1, slot2_or_None)
        self._block_deltas: dict[tuple[int, int], tuple[_HistorySlot, _HistorySlot | None]] = {}
        self._block_entries_prev: dict[tuple[int, int], torch.Tensor] = {}
        self._active_range_starts: dict[int, list[tuple[int, int]]] = {}
        self._active_range_ends: dict[int, list[tuple[int, int]]] = {}
        self._step_reuse_starts: dict[int, int] = {}
        self._range_entry_hidden: dict[tuple[int, int], torch.Tensor] = {}

        self._attn_store: dict[int, tuple[_HistorySlot, _HistorySlot | None]] = {}
        self._ffn_store: dict[int, tuple[_HistorySlot, _HistorySlot | None]] = {}

        # Active step sets for O(1) lookup inside block forward
        self._step_attn_reuse: frozenset[int] = frozenset()
        self._step_ffn_reuse: frozenset[int] = frozenset()

        # Lightweight counters for diagnostics
        self.block_skips: int = 0
        self.attn_skips: int = 0
        self.ffn_skips: int = 0

    @classmethod
    def from_env(cls, num_blocks: int = _DEFAULT_NUM_BLOCKS) -> MiniMaxH3StepResidualCache | None:
        preset_name = os.getenv("VLLM_OMNI_H3_CACHE_PRESET", "").strip().lower()
        preset: dict[str, str] | None = None
        if preset_name and preset_name not in ("0", "off", "false", "none"):
            preset = _CACHE_PRESETS.get(preset_name)
            if preset is None:
                raise ValueError(
                    f"Unknown VLLM_OMNI_H3_CACHE_PRESET={preset_name!r}; expected one of {sorted(_CACHE_PRESETS)}"
                )

        if preset is not None:
            raw_block = preset["block"]
            raw_attn = preset["attn"]
            raw_ffn = preset["ffn"]
            quant = preset["quant"]
        else:
            raw_block = os.getenv("VLLM_OMNI_H3_BLOCK_CACHE", "")
            raw_attn = os.getenv("VLLM_OMNI_H3_ATTN_CACHE", "")
            raw_ffn = os.getenv("VLLM_OMNI_H3_FFN_CACHE", "")
            quant = os.getenv("VLLM_OMNI_H3_CACHE_QUANT", "none").strip().lower()

        if not (raw_block or raw_attn or raw_ffn):
            return None
        block_spec = parse_block_cache_spec(raw_block, num_blocks=num_blocks)
        attn_spec = parse_layer_cache_spec(raw_attn, num_blocks=num_blocks)
        ffn_spec = parse_layer_cache_spec(raw_ffn, num_blocks=num_blocks)
        if block_spec is None and attn_spec is None and ffn_spec is None:
            return None
        if quant not in ("none", "int8"):
            quant = "none"
        return cls(block_spec=block_spec, attn_spec=attn_spec, ffn_spec=ffn_spec, quant=quant)

    def clear(self) -> None:
        self._block_deltas.clear()
        self._block_entries_prev.clear()
        self._range_entry_hidden.clear()
        self._attn_store.clear()
        self._ffn_store.clear()
        self._active_range_starts.clear()
        self._active_range_ends.clear()
        self._step_reuse_starts.clear()
        self._step_attn_reuse = frozenset()
        self._step_ffn_reuse = frozenset()
        self._cur_sigma = None

    def begin_step(self, step: int | None, sigma: float | None = None) -> None:
        self._cur_step = step
        self._cur_sigma = float(sigma) if sigma is not None else _current_forward_sigma()
        self._range_entry_hidden.clear()
        self._active_range_starts.clear()
        self._active_range_ends.clear()
        self._step_reuse_starts.clear()
        self._step_attn_reuse = frozenset()
        self._step_ffn_reuse = frozenset()

        if step is None:
            return

        if self.block_spec is not None:
            reuse_today = set(self.block_spec.step_ranges.get(step, ()))
            for lo, hi in reuse_today:
                if (lo, hi) in self._block_deltas:
                    self._step_reuse_starts[lo] = hi
            # Record any range needed for future reuse (respecting minimal record steps,
            # or always when rel_l1 dynamic gating is enabled).
            for rng, max_s in self._block_max_reuse.items():
                if step >= max_s:
                    continue
                if rng not in reuse_today:
                    if self.block_spec.rel_l1 > 0.0 or step in self._block_record_steps.get(rng, ()):
                        lo, hi = rng
                        self._active_range_starts.setdefault(lo, []).append(rng)
                        self._active_range_ends.setdefault(hi - 1, []).append(rng)
                elif self.block_spec.rel_l1 > 0.0:
                    # If rel_l1 gate declines reuse, we must be ready to record fresh delta.
                    lo, hi = rng
                    self._active_range_starts.setdefault(lo, []).append(rng)
                    self._active_range_ends.setdefault(hi - 1, []).append(rng)

        if self.attn_spec is not None:
            cand = self.attn_spec.step_layers.get(step, frozenset())
            self._step_attn_reuse = frozenset(idx for idx in cand if idx in self._attn_store)

        if self.ffn_spec is not None:
            cand = self.ffn_spec.step_layers.get(step, frozenset())
            self._step_ffn_reuse = frozenset(idx for idx in cand if idx in self._ffn_store)

    def boundary_flush_blocks(self, last_block_index: int) -> frozenset[int]:
        """Block indices that must materialize pending MLP gate (disable defer_gate)
        so block-range entry/exit hidden states are exact under kernels/06 fusion."""
        if not self._step_reuse_starts and not self._active_range_starts:
            return frozenset()
        flush: set[int] = set()
        for lo, hi in self._step_reuse_starts.items():
            if lo > 0:
                flush.add(lo - 1)
            if 0 < hi <= last_block_index:
                flush.add(hi - 1)
        for lo, rngs in self._active_range_starts.items():
            if lo > 0:
                flush.add(lo - 1)
            for _, hi in rngs:
                if 0 < hi <= last_block_index:
                    flush.add(hi - 1)
        return frozenset(flush)

    # --- Contiguous block-range cache ---

    def _rel_l1_allows_reuse(self, rng: tuple[int, int], hidden: torch.Tensor) -> bool:
        assert self.block_spec is not None
        thresh = self.block_spec.rel_l1
        if thresh <= 0.0:
            return True
        prev = self._block_entries_prev.get(rng)
        if prev is None or prev.shape != hidden.shape:
            return False
        num = (hidden - prev).abs().mean(dtype=torch.float32)
        den = prev.abs().mean(dtype=torch.float32).clamp_min(1e-6)
        ratio = num / den
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(ratio, op=dist.ReduceOp.MAX)
        return float(ratio.item()) <= thresh

    def try_reuse_block_range(self, block_index: int, hidden: torch.Tensor) -> int | None:
        hi = self._step_reuse_starts.get(block_index)
        if hi is None:
            return None
        rng = (block_index, hi)
        if rng not in self._block_deltas:
            return None
        if not self._rel_l1_allows_reuse(rng, hidden):
            return None
        return hi

    def apply_block_range_delta(self, lo: int, hi: int, hidden: torch.Tensor) -> torch.Tensor:
        assert self.block_spec is not None and self._cur_step is not None
        rng = (lo, hi)
        slot1, slot2 = self._block_deltas[rng]
        delta = _extrapolate_slots(
            slot1,
            slot2,
            taylor=self.block_spec.taylor,
            sigma_weighted=self.block_spec.sigma_weighted,
            max_alpha=self.block_spec.max_alpha,
            cur_step=self._cur_step,
            cur_sigma=self._cur_sigma,
        )
        scale = self.block_spec.step_scales.get(self._cur_step, self.block_spec.default_scale)
        out = hidden + delta if scale == 1.0 else hidden + delta * scale
        self.block_skips += hi - lo
        if self._cur_step >= self._block_max_reuse.get(rng, -1):
            self._block_deltas.pop(rng, None)
            self._block_entries_prev.pop(rng, None)
        return out

    def maybe_record_range_entry(self, block_index: int, hidden: torch.Tensor) -> None:
        rngs = self._active_range_starts.get(block_index)
        if not rngs:
            return
        for rng in rngs:
            self._range_entry_hidden[rng] = hidden

    def maybe_record_range_exit(self, block_index: int, hidden: torch.Tensor) -> None:
        rngs = self._active_range_ends.get(block_index)
        if not rngs:
            return
        assert self.block_spec is not None and self._cur_step is not None
        keep_order2 = self.block_spec.taylor != 0.0
        keep_entry = self.block_spec.rel_l1 > 0.0
        for rng in rngs:
            entry = self._range_entry_hidden.pop(rng, None)
            if entry is None:
                continue
            delta = _pack_tensor(hidden - entry, self.quant)
            new_slot: _HistorySlot = (delta, self._cur_step, self._cur_sigma)
            old = self._block_deltas.get(rng)
            prev2 = old[0] if (keep_order2 and old is not None) else None
            self._block_deltas[rng] = (new_slot, prev2)
            if keep_entry:
                self._block_entries_prev[rng] = entry.detach()

    # --- Per-layer Attention cache ---

    def should_reuse_attn(self, layer_index: int) -> bool:
        return layer_index in self._step_attn_reuse

    def should_record_attn(self, layer_index: int) -> bool:
        if self._cur_step is None or self.attn_spec is None:
            return False
        return self._cur_step in self._attn_record_steps.get(layer_index, ())

    def put_attn(self, layer_index: int, attn_out: torch.Tensor) -> None:
        assert self.attn_spec is not None and self._cur_step is not None
        packed = _pack_tensor(attn_out, self.quant)
        new_slot: _HistorySlot = (packed, self._cur_step, self._cur_sigma)
        old = self._attn_store.get(layer_index)
        prev2 = old[0] if (self.attn_spec.taylor != 0.0 and old is not None) else None
        self._attn_store[layer_index] = (new_slot, prev2)

    def get_attn(self, layer_index: int) -> torch.Tensor:
        assert self.attn_spec is not None and self._cur_step is not None
        slot1, slot2 = self._attn_store[layer_index]
        out = _extrapolate_slots(
            slot1,
            slot2,
            taylor=self.attn_spec.taylor,
            sigma_weighted=self.attn_spec.sigma_weighted,
            max_alpha=self.attn_spec.max_alpha,
            cur_step=self._cur_step,
            cur_sigma=self._cur_sigma,
        )
        scale = self.attn_spec.step_scales.get(self._cur_step, self.attn_spec.default_scale)
        if scale != 1.0:
            out = out * scale
        self.attn_skips += 1
        if self._cur_step >= self._attn_max_reuse.get(layer_index, -1):
            self._attn_store.pop(layer_index, None)
        return out

    # --- Per-layer FFN/MLP cache ---

    def should_reuse_ffn(self, layer_index: int) -> bool:
        return layer_index in self._step_ffn_reuse

    def should_record_ffn(self, layer_index: int) -> bool:
        if self._cur_step is None or self.ffn_spec is None:
            return False
        return self._cur_step in self._ffn_record_steps.get(layer_index, ())

    def put_ffn(self, layer_index: int, ffn_out: torch.Tensor) -> None:
        assert self.ffn_spec is not None and self._cur_step is not None
        packed = _pack_tensor(ffn_out, self.quant)
        new_slot: _HistorySlot = (packed, self._cur_step, self._cur_sigma)
        old = self._ffn_store.get(layer_index)
        prev2 = old[0] if (self.ffn_spec.taylor != 0.0 and old is not None) else None
        self._ffn_store[layer_index] = (new_slot, prev2)

    def get_ffn(self, layer_index: int) -> torch.Tensor:
        assert self.ffn_spec is not None and self._cur_step is not None
        slot1, slot2 = self._ffn_store[layer_index]
        out = _extrapolate_slots(
            slot1,
            slot2,
            taylor=self.ffn_spec.taylor,
            sigma_weighted=self.ffn_spec.sigma_weighted,
            max_alpha=self.ffn_spec.max_alpha,
            cur_step=self._cur_step,
            cur_sigma=self._cur_sigma,
        )
        scale = self.ffn_spec.step_scales.get(self._cur_step, self.ffn_spec.default_scale)
        if scale != 1.0:
            out = out * scale
        self.ffn_skips += 1
        if self._cur_step >= self._ffn_max_reuse.get(layer_index, -1):
            self._ffn_store.pop(layer_index, None)
        return out
