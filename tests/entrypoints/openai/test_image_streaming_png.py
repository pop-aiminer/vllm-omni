# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for LazyArrayImage and single-pass RFC 1951 streaming PNG + base64 JSON encoding."""

from __future__ import annotations

import base64
import io
import json
import zlib

import numpy as np
import PIL.Image
import pytest

from vllm_omni.entrypoints.openai.image_api_utils import (
    LazyArrayImage,
    _adler32_combine,
    build_image_json_body,
    build_image_json_chunks,
    encode_png_uncompressed,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_adler32_combine_matches_zlib_reference() -> None:
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size=200_000, dtype=np.uint8).tobytes()
    split = 73_129
    a1 = zlib.adler32(data[:split])
    a2 = zlib.adler32(data[split:])
    assert _adler32_combine(a1, a2, len(data) - split) == zlib.adler32(data)


def test_lazy_array_image_defers_pillow_materialization_and_preserves_pixels() -> None:
    rng = np.random.default_rng(11)
    arr = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    lazy = LazyArrayImage(arr, mode="RGB")

    assert lazy._im is None
    assert lazy.size == (96, 64)
    assert lazy.mode == "RGB"
    assert np.array_equal(np.asarray(lazy), arr)
    assert lazy._im is None  # __array_interface__ must not trigger Pillow RGBX copy

    # Accessing .im or .load() materializes transparently with identical pixels.
    lazy.load()
    assert lazy._im is not None
    assert np.array_equal(np.asarray(lazy), arr)


@pytest.mark.parametrize(
    ("mode", "size"),
    [
        ("RGB", (257, 193)),
        ("RGBA", (128, 129)),
        ("L", (311, 211)),
        ("RGB", (1024, 512)),
    ],
)
def test_streaming_png_json_chunks_decode_bit_identically(mode: str, size: tuple[int, int]) -> None:
    w, h = size
    channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    rng = np.random.default_rng(w * 31 + h)
    shape = (h, w) if channels == 1 else (h, w, channels)
    pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
    img = LazyArrayImage(pixels, mode=mode)

    # 1. Direct encode_png_uncompressed decodes to exact pixels.
    raw_png = bytes(encode_png_uncompressed(img))
    with PIL.Image.open(io.BytesIO(raw_png)) as decoded:
        assert decoded.mode == mode
        assert decoded.size == (w, h)
        assert np.array_equal(np.asarray(decoded), pixels)

    # 2. Single-pass RFC 1951 3-byte-aligned PNG + base64 JSON streaming chunks.
    token = "__SLOT_0__"
    template = json.dumps({"data": [{"b64_json": token}]}).encode("utf-8")
    chunks, total_len = build_image_json_chunks(
        template,
        [token.encode("ascii")],
        [img],
        output_format="png",
        output_compression=100,
    )
    payload = b"".join(chunks)
    assert len(payload) == total_len
    parsed = json.loads(payload)
    streamed_png = base64.b64decode(parsed["data"][0]["b64_json"])
    with PIL.Image.open(io.BytesIO(streamed_png)) as decoded_stream:
        assert decoded_stream.mode == mode
        assert decoded_stream.size == (w, h)
        assert np.array_equal(np.asarray(decoded_stream), pixels)

    # 3. Contiguous build_image_json_body also decodes bit-identically.
    body = bytes(
        build_image_json_body(
            template,
            [token.encode("ascii")],
            [img],
            output_format="png",
            output_compression=100,
        )
    )
    parsed_body = json.loads(body)
    body_png = base64.b64decode(parsed_body["data"][0]["b64_json"])
    with PIL.Image.open(io.BytesIO(body_png)) as decoded_body:
        assert np.array_equal(np.asarray(decoded_body), pixels)
