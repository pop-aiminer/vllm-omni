# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for Ascend NPU RainFusion T=1, AdaBSA guards, and LaserAttn Q/KV slicing."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.rainfusion_attn import (
    RainFusionAttentionImpl,
    RainFusionPlan,
    _clamp_adabsa_stride,
    _count_prefix_blocks,
    _default_single_frame_kernel,
    _is_single_frame_plan,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_is_single_frame_plan_distinguishes_image_and_video(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_RF_PROTECT_FIRST_FRAME", raising=False)
    img_plan = RainFusionPlan(prefix_len=128, used_len=128 + 64 * 64, latent_shape=[1, 64, 64])
    vid_plan = RainFusionPlan(prefix_len=128, used_len=128 + 4 * 16 * 64, latent_shape=[4, 16, 64])
    multi_img = RainFusionPlan(
        used_len=5000,
        video_spans=[{"start": 64, "latent_shape": [1, 32, 32]}, {"start": 2000, "latent_shape": [1, 32, 32]}],
    )
    mixed_plan = RainFusionPlan(
        used_len=5000,
        video_spans=[{"start": 64, "latent_shape": [1, 32, 32]}, {"start": 2000, "latent_shape": [4, 16, 32]}],
    )

    assert _is_single_frame_plan(img_plan) is True
    assert _is_single_frame_plan(multi_img) is True
    assert _is_single_frame_plan(vid_plan) is False
    assert _is_single_frame_plan(mixed_plan) is False

    monkeypatch.setenv("VLLM_OMNI_RF_PROTECT_FIRST_FRAME", "1")
    assert _is_single_frame_plan(img_plan) is False


def test_clamp_adabsa_stride_protects_against_mindiesd_oob(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_ADABSA_ALLOW_UNSAFE_STRIDE", raising=False)
    assert _clamp_adabsa_stride(8) == 8
    assert _clamp_adabsa_stride(16) == 8
    assert _clamp_adabsa_stride(4) == 8

    monkeypatch.setenv("VLLM_OMNI_ADABSA_ALLOW_UNSAFE_STRIDE", "1")
    assert _clamp_adabsa_stride(16) == 16


def test_default_single_frame_kernel_routes_a5_and_quantized_to_rf_v3() -> None:
    assert _default_single_frame_kernel("bf16", is_a5=False) == "ada_bsa"
    assert _default_single_frame_kernel("bf16", is_a5=True) == "rf_v3"
    assert _default_single_frame_kernel("mix", is_a5=False) == "rf_v3"
    assert _default_single_frame_kernel("fp8", is_a5=True) == "rf_v3"


@pytest.mark.parametrize(
    ("prefix_len", "seq_len", "expected"),
    [
        (0, 1024, 0),
        (1, 1024, 1),
        (128, 1024, 1),
        (129, 1024, 2),
        (512, 1024, 4),
        (2048, 512, 4),
    ],
)
def test_count_prefix_blocks_pins_all_text_blocks(prefix_len: int, seq_len: int, expected: int) -> None:
    assert _count_prefix_blocks(prefix_len, seq_len) == expected


def test_flash_attn_prefix_kv_slice_slices_query_to_match_kv(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_attention_forward(query, key, value, *, scale, layout, **kwargs):
        captured["q_shape"] = tuple(query.shape)
        captured["k_shape"] = tuple(key.shape)
        captured["v_shape"] = tuple(value.shape)
        captured["scale"] = scale
        captured["layout"] = layout
        return query * 2.0

    fake_mindiesd = types.ModuleType("mindiesd")
    fake_mindiesd.attention_forward = fake_attention_forward
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")

    impl = FlashAttentionImpl(num_heads=4, head_size=64, softmax_scale=0.125)
    monkeypatch.setattr(impl, "_resolve_packed_seq_npu", lambda q, k, e, qr: ([10], [10]))

    q = torch.ones(1, 16, 4, 64, dtype=torch.bfloat16)
    q[:, 10:] = 3.0
    k = torch.ones(1, 16, 4, 64, dtype=torch.bfloat16)
    v = torch.ones(1, 16, 4, 64, dtype=torch.bfloat16)
    out = impl._forward_prefix_kv_slice_npu(q, k, v, {"laser_input_scale": 4.0}, query_ranges=None)

    assert out is not None
    assert captured["q_shape"] == (1, 10, 4, 64)
    assert captured["k_shape"] == (1, 10, 4, 64)
    assert captured["v_shape"] == (1, 10, 4, 64)
    assert captured["scale"] == pytest.approx(0.125 * 16.0)
    assert out.shape == (1, 16, 4, 64)
    assert torch.equal(out[:, :10], torch.full((1, 10, 4, 64), 2.0, dtype=torch.bfloat16))
    assert torch.equal(out[:, 10:], torch.full((1, 6, 4, 64), 3.0, dtype=torch.bfloat16))


def test_adabsa_bnsd_estimate_native_bsnd_attention_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    def fake_get_estimate_mask(q, k, v, *, input_layout, stride, **kwargs):
        calls["est_layout"] = input_layout
        calls["est_q_shape"] = tuple(q.shape)
        calls["est_v_is_none"] = v is None
        calls["est_stride"] = stride
        n_blocks = (q.shape[2] + 127) // 128
        smask = torch.zeros((1, q.shape[1], n_blocks, n_blocks), dtype=torch.int8)
        sct = torch.zeros((1, q.shape[1], n_blocks), dtype=torch.int32)
        return smask, sct

    def fake_ada_bsa(q, k, v, smask, sct, *, input_layout, **kwargs):
        calls["attn_layout"] = input_layout
        calls["attn_q_shape"] = tuple(q.shape)
        calls["smask_prefix_cols"] = int(smask[:, :, :, :2].min().item())
        calls["smask_prefix_rows"] = int(smask[:, :, :2, :].min().item())
        return q

    ada_mod = types.ModuleType("mindiesd.layers.flash_attn.sparse_flash_attn_ada_bsa")
    ada_mod.get_estimate_mask = fake_get_estimate_mask
    ada_mod.ada_block_sparse_attention = fake_ada_bsa
    monkeypatch.setitem(sys.modules, "mindiesd.layers.flash_attn.sparse_flash_attn_ada_bsa", ada_mod)
    monkeypatch.setenv("VLLM_OMNI_RF_KERNEL", "ada_bsa")
    monkeypatch.setenv("VLLM_OMNI_ADABSA_STRIDE", "16")  # must clamp to 8
    monkeypatch.setenv("VLLM_OMNI_ADABSA_2D", "0")
    monkeypatch.setenv("VLLM_OMNI_ADABSA_BSND", "1")
    monkeypatch.delenv("VLLM_OMNI_ADABSA_REFRESH_NPU_BSA", raising=False)

    impl = RainFusionAttentionImpl(
        num_heads=4,
        head_size=128,
        softmax_scale=128**-0.5,
        qkv_layout="BSND",
        backend_kwargs={"sparsity": 0.85},
    )
    q = torch.randn(1, 512, 4, 128, dtype=torch.bfloat16)
    plan = RainFusionPlan(prefix_len=200, used_len=512, latent_shape=[1, 16, 16])
    out = impl._forward_sparse_npu_single_frame(q, q, q, plan, precision="bf16", extra={})

    assert out.shape == (1, 512, 4, 128)
    assert calls["est_layout"] == "BNSD"
    assert calls["est_q_shape"] == (1, 4, 512, 128)
    assert calls["est_v_is_none"] is True
    assert calls["est_stride"] == 8
    assert calls["attn_layout"] == "BSND"
    assert calls["attn_q_shape"] == (1, 512, 4, 128)
    assert calls["smask_prefix_cols"] == 1
    assert calls["smask_prefix_rows"] == 1
