# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for vectorized MiniMax-H3 VAE tile blending bit-exactness."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.image_vae import (
    _assemble_tiles,
    _assemble_tiles_uniform,
    _blend,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _reference_assemble_tiles(
    rows: list[list[torch.Tensor]],
    y_overlap: list[int],
    x_overlap: list[int],
) -> torch.Tensor:
    last_row, last_col = len(rows) - 1, len(rows[0]) - 1
    height = sum(row[0].shape[-2] - (y_overlap[i] if i < last_row else 0) for i, row in enumerate(rows))
    width = sum(tile.shape[-1] - (x_overlap[j] if j < last_col else 0) for j, tile in enumerate(rows[0]))
    output = rows[0][0].new_empty((*rows[0][0].shape[:-2], height, width))
    top = 0
    for i, row in enumerate(rows):
        left = 0
        for j, tile in enumerate(row):
            blended = tile
            if i:
                blended = _blend(rows[i - 1][j], blended, y_overlap[i - 1], -2)
            if j:
                blended = _blend(row[j - 1], blended, x_overlap[j - 1], -1)
            body = blended[
                ...,
                : None if i == last_row else blended.shape[-2] - y_overlap[i],
                : None if j == last_col else blended.shape[-1] - x_overlap[j],
            ]
            output[..., top : top + body.shape[-2], left : left + body.shape[-1]] = body
            left += body.shape[-1]
        top += row[0].shape[-2] - (y_overlap[i] if i < last_row else 0)
    return output


@pytest.mark.parametrize("grid_shape", [(1, 3), (3, 1), (3, 4), (5, 5)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("overlap", [(0, 0), (8, 12), (16, 16)])
def test_vectorized_tile_assembly_matches_reference_bit_for_bit(
    grid_shape: tuple[int, int],
    dtype: torch.dtype,
    overlap: tuple[int, int],
) -> None:
    n_rows, n_cols = grid_shape
    yo, xo = overlap
    torch.manual_seed(42)
    rows = [[torch.randn(1, 3, 32, 32, dtype=dtype) for _ in range(n_cols)] for _ in range(n_rows)]
    y_ov = [yo] * max(0, n_rows - 1)
    x_ov = [xo] * max(0, n_cols - 1)

    expected = _reference_assemble_tiles(rows, y_ov, x_ov)
    actual_direct = _assemble_tiles_uniform(rows, yo, xo)
    actual_dispatch = _assemble_tiles(rows, y_ov, x_ov)

    assert torch.equal(actual_direct, expected)
    assert torch.equal(actual_dispatch, expected)
