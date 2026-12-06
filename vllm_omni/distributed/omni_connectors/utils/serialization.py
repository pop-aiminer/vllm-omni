# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import atexit
import mmap
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from typing import Any

import msgspec
import numpy as np
import torch
from msgspec import msgpack
from PIL import Image
from vllm.outputs import CompletionOutput, RequestOutput

# Type markers for custom serialization
_TENSOR_MARKER = "__tensor__"
_NDARRAY_MARKER = "__ndarray__"
_PIL_IMAGE_MARKER = "__pil_image__"

# Keys that identify a RequestOutput dict (for reconstruction)
_REQUEST_OUTPUT_KEYS = frozenset({"request_id", "prompt", "prompt_token_ids", "outputs", "finished"})

# Keys that identify a CompletionOutput dict (for reconstruction)
_COMPLETION_OUTPUT_KEYS = frozenset({"index", "text", "token_ids", "finish_reason"})

# Keys that identify an OmniRequestOutput dict (for reconstruction)
# OmniRequestOutput has 'final_output_type' which is unique, or can be identified by
# having 'finished' and ('images' or 'final_output_type')
_OMNI_REQUEST_OUTPUT_KEYS = frozenset({"finished", "final_output_type"})

# Persistent pre-mapped /dev/shm ring for Hop-2 PIL IPC (VLLM_OMNI_SHM_PIL_IPC=2).
# Default 2 slots so warmup + req 1 pre-fault all PTEs and steady-state requests
# incur zero shm_open/mmap/page-fault/munmap TLB shootdowns.
_PIL_SHM_RING_SLOTS = max(2, min(8, int(os.getenv("VLLM_OMNI_SHM_PIL_RING_SLOTS", "2") or "2")))
_PIL_SHM_RING_MIN_BYTES = 52 * 1024 * 1024
_PIL_SHM_RING_LOCK = threading.Lock()
_PIL_SHM_RING_SENDER: list[tuple[Any, int] | None] = [None] * _PIL_SHM_RING_SLOTS
_PIL_SHM_RING_IDX = 0
_PIL_SHM_RING_RECV: OrderedDict[str, Any] = OrderedDict()
_PIL_SHM_RING_RECV_MAX = 16


def _cleanup_pil_shm_ring() -> None:
    with _PIL_SHM_RING_LOCK:
        for i, entry in enumerate(_PIL_SHM_RING_SENDER):
            if entry is not None:
                shm, _ = entry
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
                _PIL_SHM_RING_SENDER[i] = None
        for shm in _PIL_SHM_RING_RECV.values():
            try:
                shm.close()
            except Exception:
                pass
        _PIL_SHM_RING_RECV.clear()


def _drop_pil_shm_ring_after_fork() -> None:
    global _PIL_SHM_RING_IDX
    for i in range(len(_PIL_SHM_RING_SENDER)):
        _PIL_SHM_RING_SENDER[i] = None
    _PIL_SHM_RING_RECV.clear()
    _PIL_SHM_RING_IDX = 0


atexit.register(_cleanup_pil_shm_ring)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_drop_pil_shm_ring_after_fork)


def _acquire_pil_shm_ring_slot(nbytes: int) -> Any:
    global _PIL_SHM_RING_IDX
    from multiprocessing import shared_memory

    with _PIL_SHM_RING_LOCK:
        idx = _PIL_SHM_RING_IDX % _PIL_SHM_RING_SLOTS
        _PIL_SHM_RING_IDX += 1
        entry = _PIL_SHM_RING_SENDER[idx]
        if entry is not None and entry[1] >= nbytes:
            return entry[0]
        if entry is not None:
            old_shm, _ = entry
            try:
                old_shm.close()
            except Exception:
                pass
            try:
                old_shm.unlink()
            except Exception:
                pass
            _PIL_SHM_RING_SENDER[idx] = None
        cap = max(nbytes, _PIL_SHM_RING_MIN_BYTES)
        shm = shared_memory.SharedMemory(create=True, size=cap)
        _PIL_SHM_RING_SENDER[idx] = (shm, cap)
        return shm


def _open_pil_shm_ring_recv(name: str) -> Any:
    from multiprocessing import resource_tracker, shared_memory

    with _PIL_SHM_RING_LOCK:
        shm = _PIL_SHM_RING_RECV.get(name)
        if shm is not None:
            _PIL_SHM_RING_RECV.move_to_end(name)
            return shm
        shm = shared_memory.SharedMemory(name=name)
        try:
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        if hasattr(mmap, "MADV_WILLNEED"):
            try:
                shm_mmap = getattr(shm, "_mmap", None)
                if shm_mmap is not None:
                    shm_mmap.madvise(mmap.MADV_WILLNEED)
            except Exception:
                pass
        _PIL_SHM_RING_RECV[name] = shm
        while len(_PIL_SHM_RING_RECV) > _PIL_SHM_RING_RECV_MAX:
            _, evicted = _PIL_SHM_RING_RECV.popitem(last=False)
            try:
                evicted.close()
            except Exception:
                pass
        return shm


class OmniMsgpackEncoder:
    """
    This implementation is adapted from vLLM’s MsgpackEncoder.
    However, zero-copy support has not been implemented yet.
    Handles torch.Tensor, numpy.ndarray, PIL.Image, RequestOutput and
    CompletionOutput by converting them to serializable dict representations.
    TODO: Enable zero-copy support.
    """

    def __init__(self):
        self.encoder = msgpack.Encoder(enc_hook=self._enc_hook)

    def encode(self, obj: Any) -> bytes:
        """Encode an object to bytes."""
        return self.encoder.encode(obj)

    def encode_into(self, obj: Any, buffer: bytearray) -> int:
        """Encode into a caller-owned bytearray and return the written length."""
        self.encoder.encode_into(obj, buffer)
        return len(buffer)

    def _enc_hook(self, obj: Any) -> Any:
        """Custom encoding hook for non-standard types."""
        # torch.Tensor
        if isinstance(obj, torch.Tensor):
            return self._encode_tensor(obj)

        # numpy.ndarray (exclude object/void dtypes)
        if isinstance(obj, np.ndarray) and obj.dtype.kind not in ("O", "V"):
            return self._encode_ndarray(obj)

        # PIL.Image
        if isinstance(obj, Image.Image):
            return self._encode_pil_image(obj)

        # RequestOutput (not a dataclass, needs special handling).
        # Note: OmniRequestOutput subclasses RequestOutput but is a dataclass,
        # so msgspec encodes it natively (field map) and it never reaches
        # this hook.
        if isinstance(obj, RequestOutput):
            return self._encode_request_output(obj)

        # CompletionOutput (dataclass)
        if isinstance(obj, CompletionOutput):
            return self._encode_completion_output(obj)

        # Other dataclasses
        if is_dataclass(obj) and not isinstance(obj, type):
            return asdict(obj)

        # slice
        if isinstance(obj, slice):
            return (obj.start, obj.stop, obj.step)

        raise TypeError(
            f"Object of type {type(obj).__name__} is not serializable. "
            "Supported types: torch.Tensor, np.ndarray, PIL.Image, dataclass, "
            "RequestOutput, and standard Python types (dict, list, str, int, float, bool, None, bytes)."
        )

    def _encode_tensor(self, tensor: torch.Tensor) -> dict[str, Any]:
        """Encode torch.Tensor to dict."""
        # Flatten: a contiguous tensor can still have a non-unit last stride
        # beside a size-1 dimension, which view(uint8) rejects. This also
        # covers 0-d tensors; decode restores the shape.
        t = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return {
            _TENSOR_MARKER: True,
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "shape": list(tensor.shape),
            "data": memoryview(t.numpy()),
        }

    def _encode_ndarray(self, arr: np.ndarray) -> dict[str, Any]:
        """Encode numpy.ndarray to dict."""
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return {
            _NDARRAY_MARKER: True,
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "data": arr.tobytes(),
        }

    def _encode_pil_image(self, img: Image.Image) -> dict[str, Any]:
        """Encode PIL.Image to dict, optionally routing large images via POSIX /dev/shm."""
        arr = np.asarray(img, dtype=np.uint8)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        shm_mode = os.getenv("VLLM_OMNI_SHM_PIL_IPC", "0").strip().lower()
        if arr.nbytes >= 4_000_000 and shm_mode in ("1", "2", "ring") and os.path.isdir("/dev/shm"):
            try:
                if shm_mode in ("2", "ring"):
                    shm = _acquire_pil_shm_ring_slot(int(arr.nbytes))
                    shm_view = np.ndarray(arr.shape, dtype=np.uint8, buffer=shm.buf[: arr.nbytes])
                    np.copyto(shm_view, arr)
                    del shm_view
                    return {
                        _PIL_IMAGE_MARKER: True,
                        "mode": img.mode,
                        "shape": list(arr.shape),
                        "shm_handle": {
                            "name": shm.name,
                            "shape": list(arr.shape),
                            "numpy_dtype": "uint8",
                            "nbytes": int(arr.nbytes),
                            "persistent_ring": True,
                        },
                    }
                from multiprocessing import shared_memory

                shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
                shm_view = np.ndarray(arr.shape, dtype=np.uint8, buffer=shm.buf[: arr.nbytes])
                try:
                    try:
                        np.copyto(shm_view, arr)
                    finally:
                        del shm_view
                        shm.close()
                except BaseException:
                    shm.unlink()
                    raise
                return {
                    _PIL_IMAGE_MARKER: True,
                    "mode": img.mode,
                    "shape": list(arr.shape),
                    "shm_handle": {
                        "name": shm.name,
                        "shape": list(arr.shape),
                        "numpy_dtype": "uint8",
                        "nbytes": int(arr.nbytes),
                        "borrow_on_unpack": True,
                    },
                }
            except Exception:
                pass
        return {
            _PIL_IMAGE_MARKER: True,
            "mode": img.mode,
            "shape": list(arr.shape),
            "data": memoryview(arr),
        }

    def _encode_request_output(self, obj: RequestOutput) -> dict[str, Any]:
        """Encode RequestOutput to dict.

        RequestOutput is not a dataclass, so we manually extract its attributes.
        Also handles dynamically added 'multimodal_output' attribute.
        """
        # msgspec can serialize CompletionOutput dataclasses directly, but it
        # drops dynamic fields such as multimodal_output. Encode them manually
        # to preserve multimodal payloads across IPC.
        encoded_outputs = []
        for o in obj.outputs:
            if isinstance(o, CompletionOutput):
                encoded_outputs.append(self._encode_completion_output(o))
            else:
                encoded_outputs.append(o)

        result = {
            "request_id": obj.request_id,
            "prompt": obj.prompt,
            "prompt_token_ids": obj.prompt_token_ids,
            "prompt_logprobs": obj.prompt_logprobs,
            "outputs": encoded_outputs,
            "finished": obj.finished,
            "metrics": obj.metrics,
            "lora_request": obj.lora_request,
            "encoder_prompt": obj.encoder_prompt,
            "encoder_prompt_token_ids": obj.encoder_prompt_token_ids,
            "num_cached_tokens": obj.num_cached_tokens,
            "kv_transfer_params": obj.kv_transfer_params,
        }
        # Handle multimodal_output attribute (MultimodalPayload or dict)
        mm_output = getattr(obj, "multimodal_output", None)
        if mm_output is not None:
            if isinstance(mm_output, Mapping):
                result["multimodal_output"] = dict(mm_output)
            else:
                result["multimodal_output"] = mm_output
        return result

    def _encode_completion_output(self, obj: CompletionOutput) -> dict[str, Any]:
        """Encode CompletionOutput to dict, preserving multimodal payloads."""
        result = asdict(obj)
        mm_output = getattr(obj, "multimodal_output", None)
        if mm_output is not None:
            # Convert MultimodalPayload to plain dict for wire format
            if isinstance(mm_output, Mapping):
                result["multimodal_output"] = dict(mm_output)
            else:
                result["multimodal_output"] = mm_output
        return result


class OmniMsgpackDecoder:
    """
    This implementation is adapted from vLLM’s MsgpackDecoder.
    However, zero-copy support has not been implemented yet.

    Automatically reconstructs torch.Tensor, numpy.ndarray, PIL.Image,
    RequestOutput and CompletionOutput from their dict representations.
    TODO: Enable zero-copy support.
    """

    def __init__(self):
        self.decoder = msgpack.Decoder()

    def decode(self, data: bytes | bytearray | memoryview) -> Any:
        """Decode bytes to object."""
        result = self.decoder.decode(data)
        return self._post_process(result)

    def _post_process(self, obj: Any) -> Any:
        """Recursively restore tensor/ndarray/image/RequestOutput/OmniRequestOutput from their dict representations."""
        if isinstance(obj, dict):
            # Check for type markers first
            if obj.get(_TENSOR_MARKER):
                return self._decode_tensor(obj)
            if obj.get(_NDARRAY_MARKER):
                return self._decode_ndarray(obj)
            if obj.get(_PIL_IMAGE_MARKER):
                return self._decode_pil_image(obj)

            # Process values recursively first
            processed = {k: self._post_process(v) for k, v in obj.items()}

            # Check if this looks like an OmniRequestOutput (check before RequestOutput
            # since OmniRequestOutput may also have some RequestOutput-like fields)
            if self._is_omni_request_output(processed):
                return self._decode_omni_request_output(processed)

            # Check if this looks like a RequestOutput
            if _REQUEST_OUTPUT_KEYS.issubset(processed.keys()):
                return self._decode_request_output(processed)

            # Check if this looks like a CompletionOutput
            if _COMPLETION_OUTPUT_KEYS.issubset(processed.keys()):
                return self._decode_completion_output(processed)

            return processed

        if isinstance(obj, list):
            return [self._post_process(item) for item in obj]

        if isinstance(obj, tuple):
            return tuple(self._post_process(item) for item in obj)

        return obj

    def _is_omni_request_output(self, obj: dict[str, Any]) -> bool:
        """Check if a dict looks like an OmniRequestOutput.

        OmniRequestOutput can be identified by:
        - Having 'finished' and 'final_output_type' fields (unique to OmniRequestOutput)
        - OR having 'finished' and 'images' fields (diffusion mode)
        """
        # Must have 'finished' field
        if "finished" not in obj:
            return False

        # Check for unique identifier: 'final_output_type'
        if "final_output_type" in obj:
            return True

        # Alternative: check for 'images' field (diffusion mode)
        if "images" in obj:
            return True

        return False

    def _decode_omni_request_output(self, obj: dict[str, Any]) -> Any:
        """Decode dict to OmniRequestOutput.

        By the time this runs, ``_post_process`` has already reconstructed
        nested values bottom-up (CompletionOutput, tensors, images, ...), so
        the object is built directly from the known dataclass fields.
        """
        from vllm_omni.outputs import OmniRequestOutput

        data = dict(obj)
        # Legacy wire format (pre-inheritance): the stage output was nested
        # under "request_output". Merge its content into the new object.
        legacy_inner = data.pop("request_output", None)
        field_names = {f.name for f in fields(OmniRequestOutput)}
        known = {k: v for k, v in data.items() if k in field_names}
        try:
            out = OmniRequestOutput(**known)
        except Exception:
            # Defensive fallback; should rarely happen if
            # _is_omni_request_output is correct.
            return obj
        if legacy_inner is not None and not isinstance(legacy_inner, dict):
            out._copy_content_from(legacy_inner)
        return out

    def _decode_tensor(self, obj: dict[str, Any]) -> torch.Tensor:
        """Decode dict to torch.Tensor."""
        dtype_str = obj["dtype"]
        shape = obj["shape"]
        data = obj["data"]

        torch_dtype = getattr(torch, dtype_str)
        if not data:
            return torch.empty(shape, dtype=torch_dtype)

        buffer = bytearray(data) if isinstance(data, (bytes, memoryview)) else data
        arr = torch.frombuffer(buffer, dtype=torch.uint8)
        return arr.view(torch_dtype).reshape(shape)

    def _decode_ndarray(self, obj: dict[str, Any]) -> np.ndarray:
        """Decode dict to numpy.ndarray."""
        dtype = obj["dtype"]
        shape = obj["shape"]
        data = obj["data"]
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    def _decode_pil_image(self, obj: dict[str, Any]) -> Image.Image:
        """Decode dict to PIL.Image (zero-copy borrow when routed via /dev/shm)."""
        mode = obj["mode"]
        shape = obj["shape"]
        shm_handle = obj.get("shm_handle")
        if shm_handle is not None:
            if shm_handle.get("persistent_ring"):
                shm = _open_pil_shm_ring_recv(shm_handle["name"])
                arr = np.ndarray(
                    shm_handle["shape"],
                    dtype=np.uint8,
                    buffer=shm.buf[: shm_handle["nbytes"]],
                )
            else:
                from vllm_omni.diffusion.ipc import _array_from_shm

                arr = _array_from_shm(shm_handle)
                # Pre-populate PTEs in one syscall before multi-threaded PNG encoding
                # to avoid 16-thread minor page-fault contention on mmap_lock.
                if hasattr(mmap, "MADV_WILLNEED"):
                    try:
                        shm = getattr(getattr(arr, "base", None), "shm", None)
                        shm_mmap = getattr(shm, "_mmap", None)
                        if shm_mmap is not None:
                            shm_mmap.madvise(mmap.MADV_WILLNEED)
                    except Exception:
                        pass
        else:
            data = obj["data"]
            arr = np.frombuffer(data, dtype=np.uint8).reshape(shape)
        if mode in ("L", "RGB", "RGBA"):
            try:
                from vllm_omni.entrypoints.openai.image_api_utils import LazyArrayImage

                return LazyArrayImage(arr, mode=mode)
            except Exception:
                pass
        return Image.fromarray(arr, mode=mode)

    def _decode_completion_output(self, obj: dict[str, Any]) -> CompletionOutput:
        """Decode dict to CompletionOutput using msgspec.convert."""
        mm_output = obj.pop("multimodal_output", None)
        co = msgspec.convert(obj, CompletionOutput)
        if mm_output is not None:
            setattr(co, "multimodal_output", mm_output)
        return co

    def _decode_request_output(self, obj: dict[str, Any]) -> RequestOutput:
        """Decode dict to RequestOutput.

        RequestOutput is not a dataclass, so msgspec.convert doesn't work.
        We construct it manually using only the known __init__ parameters to
        avoid triggering the "Ignoring extra arguments" warning in vllm.
        Fields that are not part of RequestOutput.__init__ (e.g.
        multimodal_output) are extracted first and
        then restored as dynamic attributes after construction.
        """
        # Extract dynamically-added / non-init fields before constructing so
        # they are not passed as unknown **kwargs to RequestOutput.__init__.
        mm_output = obj.pop("multimodal_output", None)

        ro = RequestOutput(**obj)

        # Restore dynamic attributes that are not part of __init__.
        if mm_output is not None:
            setattr(ro, "multimodal_output", mm_output)
        return ro


class OmniSerde:
    """Serialization/deserialization handler for Omni IPC."""

    def __init__(self):
        self.encoder = OmniMsgpackEncoder()
        self.decoder = OmniMsgpackDecoder()

    def serialize(self, obj: Any) -> bytes:
        """Serialize an object to bytes."""
        return self.encoder.encode(obj)

    def serialize_into(self, obj: Any, buffer: bytearray) -> int:
        """Serialize into a caller-owned bytearray and return the written length."""
        return self.encoder.encode_into(obj, buffer)

    def deserialize(self, data: bytes | bytearray | memoryview) -> Any:
        """Deserialize bytes to an object."""
        return self.decoder.decode(data)


# Global instance for simple interface
OmniSerializer = OmniSerde()
