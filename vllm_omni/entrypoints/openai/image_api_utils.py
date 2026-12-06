# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Shared media utilities for OpenAI-compatible image APIs.

PUT HERE:
  - Pure media helpers with no FastAPI Request / app-state / job semantics:
    size parsing, image encode/base64, layered-layer validation.

DO NOT PUT HERE:
  - ``/v1/images*`` request/engine/job helpers — those go in ``images.helpers``.

LONGEVITY:
  - This root utils file is a **temporary shared home**.
  - TODO(#5227, P1.2): tidy up / absorb into the images family (e.g. ``images/media.py``
    or equivalent) in the P1.2 image modality PR; do not treat this file as the
    long-term owner.
  - ``images.helpers`` is the longer home for endpoint-specific logic through
    P0.2/P0.3 until P1.2 further splits it.

See ``openai/README.md`` and ``images/README.md`` (utils vs helpers, no overlap).
"""

import io
import os
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import PIL.Image
import pybase64 as base64


class LazyArrayImage(PIL.Image.Image):
    """Zero-copy ``PIL.Image.Image`` backed by a contiguous ``uint8`` array.

    Defers Pillow's eager RGB->RGBX C-buffer conversion (48 MiB -> 64 MiB at
    4096x4096) until a Pillow pixel operation actually invokes ``load()`` or
    accesses ``.im``. Fast paths (``encode_png_uncompressed``,
    ``OmniMsgpackEncoder``, ``np.asarray``) read the backing array directly
    without copying.
    """

    def __init__(self, array: np.ndarray, mode: str = "RGB") -> None:
        super().__init__()
        arr = np.ascontiguousarray(array, dtype=np.uint8)
        self._array: np.ndarray | None = arr
        self._mode = mode
        h, w = arr.shape[:2]
        self._size = (int(w), int(h))

    def _materialize(self) -> None:
        if self._im is None and self._array is not None:
            materialized = PIL.Image.fromarray(self._array, mode=self._mode)
            self._im = materialized.im
            self._mode = materialized.mode
            self._size = materialized.size

    @property
    def im(self):
        self._materialize()
        return self._im

    @im.setter
    def im(self, value) -> None:
        self._im = value

    def load(self):
        self._materialize()
        return super().load()

    @property
    def __array_interface__(self):
        if self._im is None and self._array is not None:
            return self._array.__array_interface__
        return super().__array_interface__

    def tobytes(self, encoder_name: str = "raw", *args):
        if encoder_name == "raw" and not args and self._im is None and self._array is not None:
            return self._array.tobytes()
        self._materialize()
        return super().tobytes(encoder_name, *args)

    def close(self) -> None:
        self._array = None
        super().close()

SUPPORTED_LAYERED_RESOLUTIONS = (640, 1024)
SUPPORTED_LAYERED_LAYERS_RANGE = range(2, 11)


def parse_size(size_str: str) -> tuple[int, int]:
    """Parse size string to width and height tuple.

    Args:
        size_str: Size in format "WIDTHxHEIGHT" (e.g., "1024x1024")

    Returns:
        Tuple of (width, height)

    Raises:
        ValueError: If size format is invalid
    """
    if not size_str or not isinstance(size_str, str):
        raise ValueError(
            f"Size must be a non-empty string in format 'WIDTHxHEIGHT' (e.g., '1024x1024'), got: {size_str}"
        )

    parts = size_str.split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid size format: '{size_str}'. Expected format: 'WIDTHxHEIGHT' (e.g., '1024x1024'). "
            f"Did you mean to use 'x' as separator?"
        )

    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError:
        raise ValueError(f"Invalid size format: '{size_str}'. Width and height must be integers.")

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid size: {width}x{height}. Width and height must be positive integers.")

    return width, height


def encode_image_base64(image: PIL.Image.Image) -> str:
    """Encode PIL Image to base64 PNG string.

    Args:
        image: PIL Image object

    Returns:
        Base64-encoded PNG image as string
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def prepare_image_for_output_format(image: PIL.Image.Image, format: str) -> PIL.Image.Image:
    fmt = format.lower()
    if fmt not in {"jpg", "jpeg"}:
        return image

    if image.mode == "RGB":
        return image

    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        alpha_image = image.convert("RGBA")
        flattened = PIL.Image.new("RGB", alpha_image.size, (255, 255, 255))
        flattened.paste(alpha_image, mask=alpha_image.getchannel("A"))
        return flattened

    return image.convert("RGB")


def encode_image_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> bytes | memoryview:
    """Encode a PIL image in the requested format with compression from 0 to 100."""
    image = prepare_image_for_output_format(image, format)
    pil_format = "jpeg" if format == "jpg" else format
    save_kwargs = {}
    if format in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif format == "png":
        save_kwargs["compress_level"] = max(0, min(9, 9 - output_compression // 11))

    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        # Level 0 stores the image uncompressed; PIL still runs per-row
        # adaptive filtering, which cannot shrink stored data.
        return encode_png_uncompressed(image)
    with io.BytesIO() as buffer:
        image.save(buffer, format=pil_format, **save_kwargs)
        return buffer.getvalue()


def encode_image_base64_with_compression(
    image: PIL.Image.Image, format: str = "png", output_compression: int = 100
) -> str:
    """Encode a PIL image as base64 with the requested format and compression."""
    return base64.b64encode_as_string(encode_image_with_compression(image, format, output_compression))


# PIL mode -> (PNG color type, channels) for 8-bit images.
_UNCOMPRESSED_PNG_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}
_STORED_BLOCK = 65535
_IDAT_CHUNK = 8 << 20
_EMPTY_STORED_BLOCK = b"\x00\x00\x00\xff\xff"
_ZLIB_HEADER = b"\x78\x01"


def _resolve_png_threads() -> int:
    raw = os.getenv("VLLM_OMNI_PNG_THREADS")
    if raw:
        try:
            return max(1, min(32, int(raw)))
        except ValueError:
            pass
    return min(16, max(8, os.cpu_count() or 8))


_PNG_THREADS = _resolve_png_threads()
_PNG_POOL: ThreadPoolExecutor | None = None
_PNG_SCRATCH_LOCK = threading.Lock()
_PNG_SCRATCH_BUF: np.ndarray | None = None
_MOD_ADLER = 65521


def _png_pool() -> ThreadPoolExecutor:
    global _PNG_POOL
    if _PNG_POOL is None:
        _PNG_POOL = ThreadPoolExecutor(max_workers=_PNG_THREADS, thread_name_prefix="png-encode")
    return _PNG_POOL


def _drop_png_pool_after_fork() -> None:
    # A forked child inherits the pool reference without its worker threads.
    global _PNG_POOL, _PNG_SCRATCH_BUF
    _PNG_POOL = None
    _PNG_SCRATCH_BUF = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_png_pool_after_fork)


def _adler32_combine(adler1: int, adler2: int, len2: int) -> int:
    """Combine two Adler-32 checksums in O(1) (identical to zlib adler32_combine)."""
    rem = len2 % _MOD_ADLER
    sum1 = adler1 & 0xFFFF
    sum2 = (rem * sum1) % _MOD_ADLER
    sum1 += (adler2 & 0xFFFF) + _MOD_ADLER - 1
    sum2 += ((adler1 >> 16) & 0xFFFF) + ((adler2 >> 16) & 0xFFFF) + _MOD_ADLER - rem
    if sum1 >= _MOD_ADLER:
        sum1 -= _MOD_ADLER
    if sum1 >= _MOD_ADLER:
        sum1 -= _MOD_ADLER
    if sum2 >= (_MOD_ADLER << 1):
        sum2 -= _MOD_ADLER << 1
    if sum2 >= _MOD_ADLER:
        sum2 -= _MOD_ADLER
    return sum1 | (sum2 << 16)


def _parallel_ranges(fn, total: int) -> None:
    """Run ``fn(start, stop)`` over ``total`` items split across the pool (numpy
    copies and zlib checksums release the GIL)."""
    if total <= 0:
        return
    step = -(-total // _PNG_THREADS)
    list(_png_pool().map(lambda index: fn(index * step, min(total, (index + 1) * step)), range(-(-total // step))))


def _encode_png_uncompressed_fast(
    image: PIL.Image.Image,
    scratch: np.ndarray | None = None,
    *,
    emit_b64_chunks: bool = False,
) -> tuple[np.ndarray, int, list[bytes] | None]:
    """Encode an 8-bit L/RGB/RGBA image into a caller-supplied or new uint8 array.

    When ``emit_b64_chunks=True`` and ``row_bytes <= _STORED_BLOCK``, each
    non-final IDAT chunk is 3-byte aligned with 0..2 RFC 1951 empty stored
    blocks (0..10 bytes) so every worker thread fuses ``pybase64.b64encode``
    into the same single ``fill_chunk`` pass (1 thread-pool barrier instead of
    2) while keeping per-block Adler-32 and CRC-32 L1/L2-cache resident.
    """
    color_type, channels = _UNCOMPRESSED_PNG_MODES[image.mode]
    width, height = image.size
    row_bytes = 1 + width * channels
    if row_bytes <= _STORED_BLOCK and height > 0:
        pixels = np.asarray(image, dtype=np.uint8).reshape(height, width * channels)
        rows_per_block = _STORED_BLOCK // row_bytes
        blocks = (height + rows_per_block - 1) // rows_per_block
        blocks_per_chunk = max(1, (blocks + _PNG_THREADS - 1) // _PNG_THREADS)
        chunks = (blocks + blocks_per_chunk - 1) // blocks_per_chunk

        ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
        head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
        end = _png_chunk(b"IEND", b"")

        chunk_specs: list[tuple[int, int, int, int, int, int, int, int]] = []
        pos = len(head)
        for ci in range(chunks):
            b0 = ci * blocks_per_chunk
            b1 = min(blocks, b0 + blocks_per_chunk)
            r0 = b0 * rows_per_block
            r1 = min(height, b1 * rows_per_block)
            n_blk = b1 - b0
            is_last = ci == chunks - 1
            base_payload_len = (2 if ci == 0 else 0) + (r1 - r0) * row_bytes + 5 * n_blk + (4 if is_last else 0)
            pad_blocks = (base_payload_len % 3) if (emit_b64_chunks and not is_last) else 0
            payload_len = base_payload_len + 5 * pad_blocks
            b64_start = 0 if ci == 0 else pos
            if not is_last:
                b64_end = pos + 12 + payload_len
            else:
                ready_end = pos + 8 + payload_len - 4
                b64_end = b64_start + ((ready_end - b64_start) // 3) * 3
            chunk_specs.append((ci, pos, b0, b1, payload_len, pad_blocks, b64_start, b64_end))
            pos += 8 + payload_len + 4
        total_bytes = pos + len(end)
        if scratch is not None and scratch.size >= total_bytes:
            output = scratch[:total_bytes]
        else:
            output = np.empty(total_bytes, dtype=np.uint8)
        out_mv = memoryview(output).cast("B")
        out_mv[: len(head)] = head
        out_mv[pos:total_bytes] = end
        idat_crc = zlib.crc32(b"IDAT")
        adlers = [1] * chunks
        raw_lens = [0] * chunks
        last_crc = [idat_crc]
        b64_chunks: list[bytes] | None = [b""] * chunks if emit_b64_chunks else None

        def fill_chunk(spec: tuple[int, int, int, int, int, int, int, int]) -> None:
            ci, out_pos, b0, b1, payload_len, pad_blocks, b64_start, b64_end = spec
            out_mv[out_pos : out_pos + 8] = struct.pack(">I", payload_len) + b"IDAT"
            cur = out_pos + 8
            if ci == 0:
                out_mv[cur : cur + 2] = _ZLIB_HEADER
                cur += 2
            adl = 1
            rlen = 0
            for b in range(b0, b1):
                rb0 = b * rows_per_block
                rb1 = min(height, rb0 + rows_per_block)
                n_rows = rb1 - rb0
                blen = n_rows * row_bytes
                out_mv[cur : cur + 5] = struct.pack(
                    "<BHH", 1 if b == blocks - 1 else 0, blen, blen ^ 0xFFFF
                )
                cur += 5
                block_view = output[cur : cur + blen].reshape(n_rows, row_bytes)
                block_view[:, 0] = 0
                block_view[:, 1:] = pixels[rb0:rb1]
                adl = zlib.adler32(out_mv[cur : cur + blen], adl)
                rlen += blen
                cur += blen
            if pad_blocks:
                pad = _EMPTY_STORED_BLOCK * pad_blocks
                out_mv[cur : cur + len(pad)] = pad
                cur += len(pad)
            adlers[ci] = adl
            raw_lens[ci] = rlen
            if ci < chunks - 1:
                crc = zlib.crc32(out_mv[out_pos + 8 : out_pos + 8 + payload_len], idat_crc) & 0xFFFFFFFF
                out_mv[out_pos + 8 + payload_len : out_pos + 12 + payload_len] = struct.pack(">I", crc)
            else:
                last_crc[0] = zlib.crc32(out_mv[out_pos + 8 : out_pos + 8 + payload_len - 4], idat_crc)
            if b64_chunks is not None:
                b64_chunks[ci] = base64.b64encode(out_mv[b64_start:b64_end])

        list(_png_pool().map(fill_chunk, chunk_specs))
        total_adler = adlers[0]
        for ci in range(1, chunks):
            total_adler = _adler32_combine(total_adler, adlers[ci], raw_lens[ci])
        _, out_pos, _, _, payload_len, _, _, last_b64_end = chunk_specs[-1]
        adler_bytes = struct.pack(">I", total_adler & 0xFFFFFFFF)
        out_mv[out_pos + 8 + payload_len - 4 : out_pos + 8 + payload_len] = adler_bytes
        crc = zlib.crc32(adler_bytes, last_crc[0]) & 0xFFFFFFFF
        out_mv[out_pos + 8 + payload_len : out_pos + 12 + payload_len] = struct.pack(">I", crc)
        if b64_chunks is not None:
            b64_chunks.append(base64.b64encode(out_mv[last_b64_end:total_bytes]))
        return output, total_bytes, b64_chunks

    pixels = np.frombuffer(image.tobytes(), dtype=np.uint8).reshape(height, width * channels)
    raw = np.empty((height, 1 + width * channels), dtype=np.uint8)

    def fill_rows(start: int, stop: int) -> None:
        raw[start:stop, 0] = 0
        raw[start:stop, 1:] = pixels[start:stop]

    _parallel_ranges(fill_rows, height)
    raw = raw.reshape(-1)
    size = raw.size
    blocks = max(1, -(-size // _STORED_BLOCK))
    lengths = np.full(blocks, _STORED_BLOCK, dtype=np.int64)
    lengths[-1] = size - _STORED_BLOCK * (blocks - 1)
    headers = np.zeros((blocks, 5), dtype=np.uint8)
    headers[-1, 0] = 1  # BFINAL
    headers[:, 1], headers[:, 2] = lengths & 0xFF, lengths >> 8
    headers[:, 3], headers[:, 4] = ~lengths & 0xFF, (~lengths >> 8) & 0xFF
    stream = np.empty(2 + size + 5 * blocks + 4, dtype=np.uint8)
    stream[:2] = (0x78, 0x01)
    body = stream[2:-4]
    full = blocks - 1
    if full:
        grid = body[: full * (_STORED_BLOCK + 5)].reshape(full, _STORED_BLOCK + 5)

        def fill_blocks(start: int, stop: int) -> None:
            grid[start:stop, :5] = headers[start:stop]
            grid[start:stop, 5:] = raw[start * _STORED_BLOCK : stop * _STORED_BLOCK].reshape(
                stop - start, _STORED_BLOCK
            )

        _parallel_ranges(fill_blocks, full)
    tail = body[full * (_STORED_BLOCK + 5) :]
    tail[:5] = headers[-1]
    tail[5:] = raw[full * _STORED_BLOCK :]
    stream[-4:] = np.frombuffer(struct.pack(">I", zlib.adler32(raw)), dtype=np.uint8)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    head = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
    end = _png_chunk(b"IEND", b"")
    chunks = -(-stream.size // _IDAT_CHUNK)
    total_bytes = len(head) + stream.size + 12 * chunks + len(end)
    output = np.empty(total_bytes, dtype=np.uint8)
    output[: len(head)] = np.frombuffer(head, dtype=np.uint8)
    output[total_bytes - len(end) :] = np.frombuffer(end, dtype=np.uint8)
    idat_crc = zlib.crc32(b"IDAT")

    def write_chunk(index: int) -> None:
        start, stop = index * _IDAT_CHUNK, min(stream.size, (index + 1) * _IDAT_CHUNK)
        offset = len(head) + index * (_IDAT_CHUNK + 12)
        payload = stream[start:stop]
        crc = zlib.crc32(memoryview(payload), idat_crc) & 0xFFFFFFFF
        output[offset : offset + 8] = np.frombuffer(struct.pack(">I", stop - start) + b"IDAT", dtype=np.uint8)
        output[offset + 8 : offset + 8 + payload.size] = payload
        output[offset + 8 + payload.size : offset + 12 + payload.size] = np.frombuffer(
            struct.pack(">I", crc), dtype=np.uint8
        )

    list(_png_pool().map(write_chunk, range(chunks)))
    return output, total_bytes, (b64encode_parallel_chunks(output[:total_bytes]) if emit_b64_chunks else None)


def _encode_png_uncompressed_into(
    image: PIL.Image.Image,
    scratch: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Encode an 8-bit L/RGB/RGBA image into a caller-supplied or new uint8 array.

    Returns ``(buffer, nbytes)`` where ``buffer[:nbytes]`` holds the complete
    uncompressed PNG byte stream.
    """
    output, total_bytes, _ = _encode_png_uncompressed_fast(image, scratch=scratch, emit_b64_chunks=False)
    return output, total_bytes


def encode_png_uncompressed(image: PIL.Image.Image) -> memoryview:
    """Encode an 8-bit L/RGB/RGBA image as an uncompressed (zlib level 0) PNG.

    Every scanline uses filter type None and the zlib stream holds row-aligned
    stored deflate blocks written directly into the final IDAT buffer in one
    parallel pass with parallel Adler-32 and CRC-32 checksums. Decodes
    bit-identically to ``image`` while cutting temporary buffers from 3x to 1x.
    """
    output, total_bytes = _encode_png_uncompressed_into(image, scratch=None)
    return output[:total_bytes].data.cast("B")


def b64encode_parallel_into(src: memoryview | bytes | bytearray, dst: memoryview) -> int:
    """Parallel base64-encode ``src`` directly into ``dst`` (bit-exact with pybase64)."""
    src_mv = memoryview(src).cast("B")
    total = len(src_mv)
    if total == 0:
        return 0
    out_len = ((total + 2) // 3) * 4
    if total < (1 << 20):
        enc = base64.b64encode(src_mv)
        dst[: len(enc)] = enc
        return len(enc)
    chunk_in = max(3, ((total // _PNG_THREADS) // 3) * 3)
    specs: list[tuple[int, int, int]] = []
    pos = 0
    while pos < total:
        nxt = min(total, pos + chunk_in)
        if total - nxt < chunk_in // 2:
            nxt = total
        specs.append((pos, nxt, (pos // 3) * 4))
        pos = nxt

    def encode_slice(spec: tuple[int, int, int]) -> None:
        s0, s1, d0 = spec
        enc = base64.b64encode(src_mv[s0:s1])
        dst[d0 : d0 + len(enc)] = enc

    list(_png_pool().map(encode_slice, specs))
    return out_len


def b64encode_parallel_chunks(src: memoryview | bytes | bytearray) -> list[bytes]:
    """Parallel base64-encode ``src`` into immutable ``bytes`` chunks (bit-exact with pybase64)."""
    src_mv = memoryview(src).cast("B")
    total = len(src_mv)
    if total == 0:
        return []
    if total < (1 << 20):
        return [base64.b64encode(src_mv)]
    chunk_in = max(3, ((total // _PNG_THREADS) // 3) * 3)
    slices: list[memoryview] = []
    pos = 0
    while pos < total:
        nxt = min(total, pos + chunk_in)
        if total - nxt < chunk_in // 2:
            nxt = total
        slices.append(src_mv[pos:nxt])
        pos = nxt
    return list(_png_pool().map(base64.b64encode, slices))


def _encode_image_b64_chunks(
    image: PIL.Image.Image,
    *,
    output_format: str,
    output_compression: int,
    scratch: np.ndarray | None = None,
) -> tuple[list[bytes], np.ndarray | None, int]:
    image = prepare_image_for_output_format(image, output_format)
    pil_format = "jpeg" if output_format == "jpg" else output_format
    save_kwargs: dict[str, int] = {}
    if output_format in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif output_format == "png":
        save_kwargs["compress_level"] = max(0, min(9, 9 - output_compression // 11))
    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        buf, nbytes, b64_chunks = _encode_png_uncompressed_fast(image, scratch=scratch, emit_b64_chunks=True)
        assert b64_chunks is not None
        return b64_chunks, buf, nbytes
    bio = io.BytesIO()
    image.save(bio, format=pil_format, **save_kwargs)
    raw_mv = bio.getbuffer()
    return b64encode_parallel_chunks(raw_mv), None, len(raw_mv)


def build_image_json_chunks(
    template: bytes,
    placeholders: list[bytes],
    images: list[PIL.Image.Image],
    *,
    output_format: str,
    output_compression: int,
    timing_out: dict[str, float] | None = None,
) -> tuple[list[bytes], int]:
    """Build immutable HTTP JSON response chunks without allocating a 67 MiB staging buffer.

    Returns ``(chunks, total_len)`` where ``b"".join(chunks)`` is a valid JSON
    ``ImageGenerationResponse`` with exact length ``total_len``, safe for
    asynchronous ``StreamingResponse`` transmission under concurrent requests.
    """
    global _PNG_SCRATCH_BUF
    t0 = time.perf_counter() if timing_out is not None else 0.0

    segments: list[bytes] = []
    cursor = 0
    for token in placeholders:
        idx = template.find(token, cursor)
        if idx < 0:
            raise ValueError("Placeholder token missing from serialized JSON template")
        segments.append(template[cursor:idx])
        cursor = idx + len(token)
    segments.append(template[cursor:])

    chunks: list[bytes] = []
    raw_bytes_total = 0
    if len(images) == 1:
        use_scratch = _PNG_SCRATCH_LOCK.acquire(blocking=False)
        try:
            scratch = _PNG_SCRATCH_BUF if use_scratch else None
            b64_chunks, used_buf, raw_nbytes = _encode_image_b64_chunks(
                images[0],
                output_format=output_format,
                output_compression=output_compression,
                scratch=scratch,
            )
            raw_bytes_total = raw_nbytes
            if use_scratch and used_buf is not None and (_PNG_SCRATCH_BUF is None or used_buf.size > _PNG_SCRATCH_BUF.size):
                _PNG_SCRATCH_BUF = used_buf
        finally:
            if use_scratch:
                _PNG_SCRATCH_LOCK.release()
        seg0, seg1 = segments[0], segments[1]
        if seg0:
            chunks.append(seg0)
        if b64_chunks:
            chunks.extend(b64_chunks[:-1])
            tail = b64_chunks[-1] + seg1 if seg1 else b64_chunks[-1]
            if tail:
                chunks.append(tail)
        elif seg1:
            chunks.append(seg1)
    else:
        for seg, img in zip(segments, images):
            if seg:
                chunks.append(seg)
            b64_chunks, _, raw_nbytes = _encode_image_b64_chunks(
                img,
                output_format=output_format,
                output_compression=output_compression,
                scratch=None,
            )
            raw_bytes_total += raw_nbytes
            chunks.extend(c for c in b64_chunks if c)
        tail = segments[-1]
        if tail:
            chunks.append(tail)

    total_len = sum(len(c) for c in chunks)
    if timing_out is not None:
        timing_out["encode_ms"] = (time.perf_counter() - t0) * 1000.0
        timing_out["raw_bytes"] = float(raw_bytes_total)
        timing_out["out_bytes"] = float(total_len)
        timing_out["chunks"] = float(len(chunks))
        timing_out["threads"] = float(_PNG_THREADS)
    return chunks, total_len


def _encode_image_raw_bytes(
    image: PIL.Image.Image,
    *,
    output_format: str,
    output_compression: int,
    scratch: np.ndarray | None = None,
) -> tuple[memoryview, np.ndarray | None]:
    image = prepare_image_for_output_format(image, output_format)
    pil_format = "jpeg" if output_format == "jpg" else output_format
    save_kwargs: dict[str, int] = {}
    if output_format in ("jpg", "jpeg", "webp"):
        save_kwargs["quality"] = output_compression
    elif output_format == "png":
        save_kwargs["compress_level"] = max(0, min(9, 9 - output_compression // 11))
    if save_kwargs.get("compress_level") == 0 and image.mode in _UNCOMPRESSED_PNG_MODES:
        buf, nbytes = _encode_png_uncompressed_into(image, scratch=scratch)
        return buf[:nbytes].data.cast("B"), buf
    bio = io.BytesIO()
    image.save(bio, format=pil_format, **save_kwargs)
    return bio.getbuffer(), None


def build_image_json_body(
    template: bytes,
    placeholders: list[bytes],
    images: list[PIL.Image.Image],
    *,
    output_format: str,
    output_compression: int,
) -> memoryview:
    """Splice parallel base64-encoded image payloads directly into a JSON body.

    Produces a contiguous ``memoryview`` byte-for-byte identical to serializing
    ``ImageGenerationResponse`` with ``orjson.dumps``, without allocating an
    intermediate 64 MiB Python ``str`` or scanning base64 ASCII for JSON escapes.
    """
    global _PNG_SCRATCH_BUF

    segments: list[bytes] = []
    cursor = 0
    for token in placeholders:
        idx = template.find(token, cursor)
        if idx < 0:
            raise ValueError("Placeholder token missing from serialized JSON template")
        segments.append(template[cursor:idx])
        cursor = idx + len(token)
    segments.append(template[cursor:])

    if len(images) == 1:
        use_scratch = _PNG_SCRATCH_LOCK.acquire(blocking=False)
        try:
            scratch = _PNG_SCRATCH_BUF if use_scratch else None
            raw_mv, used_buf = _encode_image_raw_bytes(
                images[0],
                output_format=output_format,
                output_compression=output_compression,
                scratch=scratch,
            )
            if use_scratch and used_buf is not None and (_PNG_SCRATCH_BUF is None or used_buf.size > _PNG_SCRATCH_BUF.size):
                _PNG_SCRATCH_BUF = used_buf
            b64_len = ((len(raw_mv) + 2) // 3) * 4
            seg0, seg1 = segments[0], segments[1]
            total_len = len(seg0) + b64_len + len(seg1)
            out = np.empty(total_len, dtype=np.uint8)
            out_mv = out.data.cast("B")
            out_mv[: len(seg0)] = seg0
            b64encode_parallel_into(raw_mv, out_mv[len(seg0) : len(seg0) + b64_len])
            out_mv[len(seg0) + b64_len :] = seg1
            return out_mv
        finally:
            if use_scratch:
                _PNG_SCRATCH_LOCK.release()

    raw_payloads = [
        _encode_image_raw_bytes(
            img,
            output_format=output_format,
            output_compression=output_compression,
            scratch=None,
        )[0]
        for img in images
    ]
    b64_lens = [((len(raw) + 2) // 3) * 4 for raw in raw_payloads]
    total_len = sum(len(seg) for seg in segments) + sum(b64_lens)
    out = np.empty(total_len, dtype=np.uint8)
    out_mv = out.data.cast("B")
    pos = 0
    for seg, raw_mv, b64_len in zip(segments, raw_payloads, b64_lens):
        if seg:
            out_mv[pos : pos + len(seg)] = seg
            pos += len(seg)
        b64encode_parallel_into(raw_mv, out_mv[pos : pos + b64_len])
        pos += b64_len
    tail = segments[-1]
    if tail:
        out_mv[pos : pos + len(tail)] = tail
    return out_mv


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(tag)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def validate_layered_layers(layers: int | None) -> int | None:
    """Validate the Qwen-Image-Layered ``layers`` parameter."""
    if layers is None:
        return None
    if layers not in SUPPORTED_LAYERED_LAYERS_RANGE:
        raise ValueError(
            f"Invalid layers value {layers}. layers must be between "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.start} and "
            f"{SUPPORTED_LAYERED_LAYERS_RANGE.stop - 1} inclusive."
        )
    return layers
