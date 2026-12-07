# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for zero-precopy reverse all_to_all_4D and pre-exchanged Ulysses hook."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.distributed import comm

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_reverse_all_to_all_4d_bs1_matches_general_path(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    """Verify bs=1 zero-precopy reverse all_to_all_4D is bit-identical to general bs>1 layout."""
    shard_seq, shard_hc, hs = 7, 4, 16
    seqlen = world_size * shard_seq
    torch.manual_seed(world_size)
    # Full per-rank inputs: rank r holds (1, P * S_local, H_local, D)
    rank_inputs = [torch.randn(1, seqlen, shard_hc, hs, dtype=torch.bfloat16) for _ in range(world_size)]

    def run_simulated_a2a(inputs_per_rank: list[torch.Tensor], *, use_bs2_dup: bool) -> list[torch.Tensor]:
        # Capture every rank's input_t passed to all_to_all_single, simulate exact P x P transpose,
        # and complete each rank's post-processing.
        staged: list[torch.Tensor] = []

        def fake_world_size(_group):
            return world_size

        monkeypatch.setattr(dist, "get_world_size", fake_world_size)

        if world_size == 1:
            x0 = torch.cat([inputs_per_rank[0], inputs_per_rank[0]], dim=0) if use_bs2_dup else inputs_per_rank[0]
            out0 = comm.all_to_all_4D(x0, scatter_idx=1, gather_idx=2, group=None, use_sync=False)
            return [out0[:1]]

        # Two-pass simulation: first collect each rank's send buffer, then exchange slices.
        for x in inputs_per_rank:
            t = torch.cat([x, x], dim=0) if use_bs2_dup else x

            def capture(out_buf, in_buf, group=None):
                staged.append(in_buf.clone())

            monkeypatch.setattr(dist, "all_to_all_single", capture)
            comm.all_to_all_4D(t, scatter_idx=1, gather_idx=2, group=None, use_sync=False)

        results: list[torch.Tensor] = []
        for rank, x in enumerate(inputs_per_rank):
            t = torch.cat([x, x], dim=0) if use_bs2_dup else x

            def deliver(out_buf, in_buf, group=None, _r=rank):
                for src in range(world_size):
                    out_buf[src].copy_(staged[src][_r])

            monkeypatch.setattr(dist, "all_to_all_single", deliver)
            out = comm.all_to_all_4D(t, scatter_idx=1, gather_idx=2, group=None, use_sync=False)
            results.append(out[:1])
        return results

    fast_bs1 = run_simulated_a2a(rank_inputs, use_bs2_dup=False)
    ref_general = run_simulated_a2a(rank_inputs, use_bs2_dup=True)

    for r in range(world_size):
        assert fast_bs1[r].shape == (1, shard_seq, world_size * shard_hc, hs)
        assert torch.equal(fast_bs1[r], ref_general[r])


def test_ulysses_pre_attention_skips_duplicate_exchange_when_pre_exchanged() -> None:
    strategy = UlyssesParallelAttention.__new__(UlyssesParallelAttention)
    strategy._ulysses_pg = SimpleNamespace(group_name="ulysses_test")
    strategy._scatter_idx = 2
    strategy._gather_idx = 1
    strategy._use_sync = False

    q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    meta = AttentionMetadata(extra={"_npu_pre_exchanged_ulysses": True})

    q_out, k_out, v_out, meta_out, ctx = strategy.pre_attention(q, k, v, meta)

    assert q_out is q and k_out is k and v_out is v and meta_out is meta
    assert ctx.name == "ulysses"
    assert ctx.ulysses_pg is strategy._ulysses_pg
    assert ctx.scatter_idx == 2 and ctx.gather_idx == 1
