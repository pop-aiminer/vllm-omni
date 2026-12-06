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
     - ``4:8-22+28-42;scales=4:0.95;rel_l1=0.12`` (multiple ranges, per-step scale,
       optional TeaCache-style relative-L1 gate synchronized across SP ranks)

2. ``VLLM_OMNI_H3_ATTN_CACHE`` — Selective per-layer pre-gate Attention reuse
   (skips ``norm1 + self.attn`` — including QKV, QK-RoPE, 2x Ulysses All-to-All,
   AdaBSA, and O_proj — while modulating the cached attention output with the
   current step's exact ``gate_msa`` and running MLP/FFN 100% fresh):
     - ``steps=3,5;layers=10-40:2`` (half-open range with optional stride)
     - ``3:14-36:2,5:8-42;scale=1.0;taylor=0.0``

3. ``VLLM_OMNI_H3_FFN_CACHE`` — Selective per-layer pre-gate MLP/FFN reuse
   (same syntax as ``VLLM_OMNI_H3_ATTN_CACHE``, keeping Attention 100% fresh).

4. ``VLLM_OMNI_H3_CACHE_QUANT`` — Optional cache tensor compression:
   ``none`` (default, exact BF16) or ``int8`` (per-row symmetric INT8, 2x less HBM).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

_DEFAULT_NUM_BLOCKS = 50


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


@dataclass
class _BlockCacheSpec:
    step_ranges: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    default_scale: float = 1.0
    step_scales: dict[int, float] = field(default_factory=dict)
    taylor: float = 0.0
    rel_l1: float = 0.0


@dataclass
class _LayerCacheSpec:
    step_layers: dict[int, frozenset[int]] = field(default_factory=dict)
    default_scale: float = 1.0
    step_scales: dict[int, float] = field(default_factory=dict)
    taylor: float = 0.0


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
        scale = t.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_min(1e-6) / 127.0
        q = torch.round(t.to(torch.float32) / scale).clamp(-127, 127).to(torch.int8)
        return (q, scale.to(torch.bfloat16), t.dtype)
    return t


def _unpack_tensor(entry: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]) -> torch.Tensor:
    if isinstance(entry, tuple):
        q, scale, orig_dtype = entry
        return (q.to(scale.dtype) * scale).to(orig_dtype)
    return entry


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

        # Precompute last reuse step for each key so entries are evicted
        # immediately after their final use (minimizes peak HBM).
        self._block_max_reuse: dict[tuple[int, int], int] = {}
        if block_spec is not None:
            for s, rngs in block_spec.step_ranges.items():
                for rng in rngs:
                    if s > self._block_max_reuse.get(rng, -1):
                        self._block_max_reuse[rng] = s

        self._attn_max_reuse: dict[int, int] = {}
        if attn_spec is not None:
            for s, layers in attn_spec.step_layers.items():
                for idx in layers:
                    if s > self._attn_max_reuse.get(idx, -1):
                        self._attn_max_reuse[idx] = s

        self._ffn_max_reuse: dict[int, int] = {}
        if ffn_spec is not None:
            for s, layers in ffn_spec.step_layers.items():
                for idx in layers:
                    if s > self._ffn_max_reuse.get(idx, -1):
                        self._ffn_max_reuse[idx] = s

        # Stored deltas: key -> (prev1, prev2_or_None)
        self._block_deltas: dict[tuple[int, int], tuple[object, object | None]] = {}
        self._block_entries_prev: dict[tuple[int, int], torch.Tensor] = {}
        self._active_range_starts: dict[int, list[tuple[int, int]]] = {}
        self._active_range_ends: dict[int, list[tuple[int, int]]] = {}
        self._step_reuse_starts: dict[int, int] = {}
        self._range_entry_hidden: dict[tuple[int, int], torch.Tensor] = {}

        self._attn_store: dict[int, tuple[object, object | None]] = {}
        self._ffn_store: dict[int, tuple[object, object | None]] = {}

        # Active step sets for O(1) lookup inside block forward
        self._step_attn_reuse: frozenset[int] = frozenset()
        self._step_ffn_reuse: frozenset[int] = frozenset()

        # Lightweight counters for diagnostics
        self.block_skips: int = 0
        self.attn_skips: int = 0
        self.ffn_skips: int = 0

    @classmethod
    def from_env(cls, num_blocks: int = _DEFAULT_NUM_BLOCKS) -> MiniMaxH3StepResidualCache | None:
        raw_block = os.getenv("VLLM_OMNI_H3_BLOCK_CACHE", "")
        raw_attn = os.getenv("VLLM_OMNI_H3_ATTN_CACHE", "")
        raw_ffn = os.getenv("VLLM_OMNI_H3_FFN_CACHE", "")
        if not (raw_block or raw_attn or raw_ffn):
            return None
        block_spec = parse_block_cache_spec(raw_block, num_blocks=num_blocks)
        attn_spec = parse_layer_cache_spec(raw_attn, num_blocks=num_blocks)
        ffn_spec = parse_layer_cache_spec(raw_ffn, num_blocks=num_blocks)
        if block_spec is None and attn_spec is None and ffn_spec is None:
            return None
        quant = os.getenv("VLLM_OMNI_H3_CACHE_QUANT", "none").strip().lower()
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

    def begin_step(self, step: int | None) -> None:
        self._cur_step = step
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
            # Record any range that is NOT skipped today and still has a future reuse step.
            for rng, max_s in self._block_max_reuse.items():
                if step < max_s and rng not in reuse_today:
                    lo, hi = rng
                    self._active_range_starts.setdefault(lo, []).append(rng)
                    self._active_range_ends.setdefault(hi - 1, []).append(rng)
                elif step < max_s and rng in reuse_today and self.block_spec.rel_l1 > 0.0:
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
        prev1, prev2 = self._block_deltas[rng]
        delta = _unpack_tensor(prev1)
        if self.block_spec.taylor != 0.0 and prev2 is not None:
            delta2 = _unpack_tensor(prev2)
            delta = delta + self.block_spec.taylor * (delta - delta2)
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
        assert self.block_spec is not None
        keep_order2 = self.block_spec.taylor != 0.0
        keep_entry = self.block_spec.rel_l1 > 0.0
        for rng in rngs:
            entry = self._range_entry_hidden.pop(rng, None)
            if entry is None:
                continue
            delta = _pack_tensor(hidden - entry, self.quant)
            old = self._block_deltas.get(rng)
            prev2 = old[0] if (keep_order2 and old is not None) else None
            self._block_deltas[rng] = (delta, prev2)
            if keep_entry:
                self._block_entries_prev[rng] = entry.detach()

    # --- Per-layer Attention cache ---

    def should_reuse_attn(self, layer_index: int) -> bool:
        return layer_index in self._step_attn_reuse

    def should_record_attn(self, layer_index: int) -> bool:
        if self._cur_step is None or self.attn_spec is None:
            return False
        return self._cur_step < self._attn_max_reuse.get(layer_index, -1)

    def put_attn(self, layer_index: int, attn_out: torch.Tensor) -> None:
        assert self.attn_spec is not None
        packed = _pack_tensor(attn_out, self.quant)
        old = self._attn_store.get(layer_index)
        prev2 = old[0] if (self.attn_spec.taylor != 0.0 and old is not None) else None
        self._attn_store[layer_index] = (packed, prev2)

    def get_attn(self, layer_index: int) -> torch.Tensor:
        assert self.attn_spec is not None and self._cur_step is not None
        prev1, prev2 = self._attn_store[layer_index]
        out = _unpack_tensor(prev1)
        if self.attn_spec.taylor != 0.0 and prev2 is not None:
            out = out + self.attn_spec.taylor * (out - _unpack_tensor(prev2))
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
        return self._cur_step < self._ffn_max_reuse.get(layer_index, -1)

    def put_ffn(self, layer_index: int, ffn_out: torch.Tensor) -> None:
        assert self.ffn_spec is not None
        packed = _pack_tensor(ffn_out, self.quant)
        old = self._ffn_store.get(layer_index)
        prev2 = old[0] if (self.ffn_spec.taylor != 0.0 and old is not None) else None
        self._ffn_store[layer_index] = (packed, prev2)

    def get_ffn(self, layer_index: int) -> torch.Tensor:
        assert self.ffn_spec is not None and self._cur_step is not None
        prev1, prev2 = self._ffn_store[layer_index]
        out = _unpack_tensor(prev1)
        if self.ffn_spec.taylor != 0.0 and prev2 is not None:
            out = out + self.ffn_spec.taylor * (out - _unpack_tensor(prev2))
        scale = self.ffn_spec.step_scales.get(self._cur_step, self.ffn_spec.default_scale)
        if scale != 1.0:
            out = out * scale
        self.ffn_skips += 1
        if self._cur_step >= self._ffn_max_reuse.get(layer_index, -1):
            self._ffn_store.pop(layer_index, None)
        return out
