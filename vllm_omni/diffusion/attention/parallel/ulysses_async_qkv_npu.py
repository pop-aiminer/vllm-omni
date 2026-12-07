# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bit-exact async V/Q forward Ulysses All-to-All overlapped with QK-Norm + RoPE on Ascend NPU.

In DiT attention layers where ``qkv_proj`` projects ``(q, k, v)`` together, ``v`` does
not undergo QK-RMSNorm or RoPE. By staging ``v`` into a static runner-owned buffer on the
compute stream and launching ``all_to_all_single(..., async_op=True)`` on a side stream
immediately after ``qkv_proj``, ``V`` communication overlaps with ``Q`` RMSNorm+RoPE, and
``Q`` communication overlaps with ``K`` RMSNorm+RoPE.

All copies from caller-owned dynamic tensors happen strictly on the compute stream before
recording NPU events for the side stream: zero ``.record_stream(side)`` calls, zero
cross-stream UAF, and zero multi-stream allocator zombie-HBM pinning across DiT layers.

Opt-in via ``VLLM_OMNI_NPU_A2A_ROPE_OVERLAP=1`` (all 3 forward A2As on side stream)
or ``VLLM_OMNI_NPU_A2A_ROPE_OVERLAP=2`` (V/Q async on side stream, K sync on compute).
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from vllm_omni.diffusion.layers import fused_qk_norm_rope as _fused_qk_rope_mod


def _apply_npu_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    rotary_dim: int,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    import torch_npu

    x_norm = torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    if cos_sin is not None:
        return _fused_qk_rope_mod._npu_apply_rope_table(x_norm, rope_table, rotary_dim, cos_sin=cos_sin)
    return _fused_qk_rope_mod._npu_apply_rope_table(x_norm, rope_table, rotary_dim)


class NPUAsyncQKVAllToAllRunner:
    """Per-(group, device) runner with pre-allocated static staging buffers."""

    def __init__(self, group: dist.ProcessGroup, *, device: torch.device) -> None:
        self.group = group
        self.n = dist.get_world_size(group)
        self.device = torch.device(device)
        self.stream = torch.npu.Stream(device=self.device)
        self.ev_v = torch.npu.Event()
        self.ev_q = torch.npu.Event()
        self.ev_k = torch.npu.Event()
        self.layout: tuple | None = None
        self.v_in: torch.Tensor | None = None
        self.v_out: torch.Tensor | None = None
        self.q_in: torch.Tensor | None = None
        self.q_out: torch.Tensor | None = None
        self.k_in: torch.Tensor | None = None
        self.k_out: torch.Tensor | None = None

    def _configure(self, seq_local: int, heads: int, head_dim: int, dtype: torch.dtype) -> None:
        layout = (seq_local, heads, head_dim, dtype)
        if layout == self.layout:
            return
        n = self.n
        if heads % n:
            raise ValueError(f"heads {heads} not divisible by ulysses world size {n}")
        torch.npu.synchronize(self.device)
        self.s, self.h, self.d = seq_local, heads, head_dim
        self.hpr = heads // n
        self.dtype = dtype
        wire_shape = (n, seq_local, 1, self.hpr, head_dim)
        self.v_in = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.v_out = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.q_in = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.q_out = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.k_in = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.k_out = torch.empty(wire_shape, dtype=dtype, device=self.device)
        self.layout = layout

    @torch.compiler.disable
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        rope_table: torch.Tensor,
        eps: float,
        rotary_dim: int,
        *,
        mode: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Q/K RMSNorm+RoPE overlapped with forward Ulysses All-to-All for V, Q, K.

        Inputs ``q, k, v`` have shape ``(S_local, H, D)`` (contiguous along ``(H, D)``;
        may be strided along dim 0 when sliced from fused ``qkv_proj``).
        Returns ``(q_ex, k_ex, v_ex)`` of shape ``(1, P * S_local, H / P, D)``.
        """
        s, n, hpr, d = self.s, self.n, self.hpr, self.d
        assert self.v_in is not None and self.v_out is not None
        assert self.q_in is not None and self.q_out is not None
        assert self.k_in is not None and self.k_out is not None

        compute = torch.npu.current_stream(self.device)
        side = self.stream

        # 1. Stage V on compute stream and immediately launch async V All-to-All on side.
        #    ev_v recorded on compute also orders side behind the previous layer's attention
        #    kernel reads of v_out / q_out / k_out, preventing any overwrite race.
        self.v_in.copy_(v.view(s, n, hpr, d).unsqueeze(0).permute(2, 1, 0, 3, 4))
        self.ev_v.record(compute)
        side.wait_event(self.ev_v)
        with torch.npu.stream(side):
            work_v = dist.all_to_all_single(self.v_out, self.v_in, group=self.group, async_op=True)

        fused_single_fn = (
            getattr(_fused_qk_rope_mod, "npu_fused_rms_norm_rope_single", None)
            if os.getenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "2").strip() != "0"
            else None
        )
        cos_sin_fn = getattr(_fused_qk_rope_mod, "_npu_get_expanded_cos_sin", None)
        cos_sin = None if fused_single_fn is not None or cos_sin_fn is None else cos_sin_fn(rope_table, rotary_dim)

        # 2. Compute Q RMSNorm + RoPE (writing directly into q_in when fused_single_fn
        #    is available) while V HCCL runs on side.
        if fused_single_fn is not None:
            q_wire = fused_single_fn(q, q_weight, rope_table, eps, rotary_dim=rotary_dim, out_ulysses=self.q_in)
            if q_wire is not self.q_in:
                self.q_in.copy_(q_wire.view(s, n, hpr, d).unsqueeze(0).permute(2, 1, 0, 3, 4))
        else:
            q_rot = _apply_npu_norm_rope(q, q_weight, rope_table, eps, rotary_dim, cos_sin)
            self.q_in.copy_(q_rot.view(s, n, hpr, d).unsqueeze(0).permute(2, 1, 0, 3, 4))
        self.ev_q.record(compute)
        side.wait_event(self.ev_q)
        with torch.npu.stream(side):
            work_q = dist.all_to_all_single(self.q_out, self.q_in, group=self.group, async_op=True)

        # 3. Compute K RMSNorm + RoPE while Q HCCL runs on side.
        if fused_single_fn is not None:
            k_wire = fused_single_fn(k, k_weight, rope_table, eps, rotary_dim=rotary_dim, out_ulysses=self.k_in)
            if k_wire is not self.k_in:
                self.k_in.copy_(k_wire.view(s, n, hpr, d).unsqueeze(0).permute(2, 1, 0, 3, 4))
        else:
            k_rot = _apply_npu_norm_rope(k, k_weight, rope_table, eps, rotary_dim, cos_sin)
            self.k_in.copy_(k_rot.view(s, n, hpr, d).unsqueeze(0).permute(2, 1, 0, 3, 4))

        # 4. Complete all three forward All-to-Alls.
        if mode == 2:
            work_v.wait()
            work_q.wait()
            compute.wait_stream(side)
            dist.all_to_all_single(self.k_out, self.k_in, group=self.group)
        else:
            self.ev_k.record(compute)
            side.wait_event(self.ev_k)
            with torch.npu.stream(side):
                work_k = dist.all_to_all_single(self.k_out, self.k_in, group=self.group, async_op=True)
            work_v.wait()
            work_q.wait()
            work_k.wait()
            compute.wait_stream(side)

        full_s = n * s
        return (
            self.q_out.view(1, full_s, hpr, d),
            self.k_out.view(1, full_s, hpr, d),
            self.v_out.view(1, full_s, hpr, d),
        )


_RUNNERS: dict[tuple, NPUAsyncQKVAllToAllRunner] = {}


def run_ulysses_async_qkv_npu(
    pg: dist.ProcessGroup,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    *,
    rotary_dim: int = 96,
    mode: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run overlapped QK-Norm+RoPE and forward Ulysses All-to-All on Ascend NPU."""
    s, h, d = q.shape
    cache_key = (pg.group_name, q.device)
    runner = _RUNNERS.get(cache_key)
    if runner is None:
        runner = _RUNNERS[cache_key] = NPUAsyncQKVAllToAllRunner(pg, device=q.device)
    runner._configure(s, h, d, q.dtype)
    return runner.run(q, k, v, q_weight, k_weight, rope_table, eps, rotary_dim, mode=mode)


def clear_ulysses_async_qkv_npu_runners() -> None:
    """Release static runner staging buffers."""
    if not _RUNNERS:
        return
    for device in {runner.device for runner in _RUNNERS.values()}:
        torch.npu.synchronize(device)
    _RUNNERS.clear()
