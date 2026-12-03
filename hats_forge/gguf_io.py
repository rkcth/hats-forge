"""Minimal, spec-compliant GGUF v3 binary writer and reader for Radiance control vectors.

GGUF stores tensor dimensions in reverse of NumPy C-contiguous shape:
a NumPy array of shape ``(rows, cols)`` is stored with GGUF ``ne = [cols, rows]``
so that the contiguous memory layout matches Radiance's column-major ``ne[0]``
fastest-varying index convention.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor dtypes used by control vectors
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_GGML_DTYPE_TO_NP = {
    GGML_TYPE_F32: np.float32,
    GGML_TYPE_F16: np.float16,
}

_NP_TO_GGML_DTYPE = {
    np.dtype(np.float32): GGML_TYPE_F32,
    np.dtype(np.float16): GGML_TYPE_F16,
}


@dataclass(frozen=True)
class GgufTensorRecord:
    """Metadata and array data for a single GGUF tensor."""

    name: str
    gguf_dims: Tuple[int, ...]  # GGUF order: ne[0] fastest
    ggml_type: int
    data: np.ndarray  # C-contiguous array whose reversed shape == gguf_dims


@dataclass(frozen=True)
class GgufDocument:
    """Parsed GGUF v3 file."""

    version: int
    metadata: Dict[str, Any]
    tensors: Dict[str, GgufTensorRecord]


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_kv(key: str, value: Any) -> bytes:
    buf = bytearray(_pack_string(key))
    if isinstance(value, bool):
        buf += struct.pack("<I?", GGUF_TYPE_BOOL, value)
    elif isinstance(value, (int, np.integer)):
        iv = int(value)
        if -2**31 <= iv < 2**31:
            buf += struct.pack("<Ii", GGUF_TYPE_INT32, iv)
        else:
            buf += struct.pack("<Iq", GGUF_TYPE_INT64, iv)
    elif isinstance(value, (float, np.floating)):
        buf += struct.pack("<If", GGUF_TYPE_FLOAT32, float(value))
    elif isinstance(value, str):
        buf += struct.pack("<I", GGUF_TYPE_STRING)
        buf += _pack_string(value)
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, 0)
        elif all(isinstance(x, str) for x in value):
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(value))
            for item in value:
                buf += _pack_string(item)
        elif all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in value):
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, len(value))
            for item in value:
                buf += struct.pack("<i", int(item))
        elif all(isinstance(x, (int, float, np.number)) and not isinstance(x, bool) for x in value):
            buf += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, len(value))
            for item in value:
                buf += struct.pack("<f", float(item))
        else:
            raise TypeError(f"Unsupported GGUF array element types for key '{key}'")
    else:
        raise TypeError(f"Unsupported GGUF metadata type {type(value).__name__} for key '{key}'")
    return bytes(buf)


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class GgufWriter:
    """Writes GGUF v3 control-vector containers cleanly with 32-byte alignment."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError("alignment must be a positive power of two")
        self.alignment = alignment
        self._metadata: Dict[str, Any] = {}
        self._tensors: List[Tuple[str, np.ndarray, int]] = []
        self._tensor_names: set[str] = set()

    def add_kv(self, key: str, value: Any) -> None:
        self._metadata[key] = value

    def add_int64(self, key: str, value: int) -> None:
        # Marker tuple to force INT64 encoding when Radiance calls get_i64
        self._metadata[key] = ("__int64__", int(value))

    def add_tensor(self, name: str, array: np.ndarray, *, dtype: np.dtype | type = np.float32) -> None:
        if name in self._tensor_names:
            raise ValueError(f"Duplicate GGUF tensor name: {name}")
        arr = np.ascontiguousarray(array, dtype=dtype)
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"Tensor '{name}' must be 1D..4D, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor '{name}' contains non-finite values")
        ggml_type = _NP_TO_GGML_DTYPE.get(arr.dtype)
        if ggml_type is None:
            raise ValueError(f"Unsupported GGUF tensor dtype {arr.dtype} for '{name}'")
        self._tensor_names.add(name)
        self._tensors.append((name, arr, ggml_type))

    def write(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        kv_items: List[Tuple[str, Any]] = list(self._metadata.items())
        if self.alignment != GGUF_DEFAULT_ALIGNMENT:
            kv_items.append(("general.alignment", int(self.alignment)))

        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self._tensors), len(kv_items))

        for k, v in kv_items:
            if isinstance(v, tuple) and len(v) == 2 and v[0] == "__int64__":
                header += _pack_string(k)
                header += struct.pack("<Iq", GGUF_TYPE_INT64, int(v[1]))
            else:
                header += _pack_kv(k, v)

        # Compute aligned data offsets relative to start of data section
        rel_offset = 0
        tensor_blobs: List[Tuple[bytes, int]] = []
        for name, arr, ggml_type in self._tensors:
            rel_offset = _align_up(rel_offset, self.alignment)
            raw = arr.tobytes(order="C")
            # GGUF ne[] reverses NumPy C-order shape so ne[0] is fastest-varying
            gguf_dims = list(reversed(arr.shape))
            header += _pack_string(name)
            header += struct.pack("<I", len(gguf_dims))
            for dim in gguf_dims:
                header += struct.pack("<Q", int(dim))
            header += struct.pack("<IQ", ggml_type, rel_offset)
            tensor_blobs.append((raw, rel_offset))
            rel_offset += len(raw)

        data_start = _align_up(len(header), self.alignment)
        pad_header = data_start - len(header)

        with out_path.open("wb") as f:
            f.write(header)
            if pad_header:
                f.write(b"\x00" * pad_header)
            cur = 0
            for raw, target_rel in tensor_blobs:
                if target_rel > cur:
                    f.write(b"\x00" * (target_rel - cur))
                    cur = target_rel
                f.write(raw)
                cur += len(raw)

        return out_path


def _read_u64(buf: memoryview, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: memoryview, pos: int) -> Tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    raw = bytes(buf[pos : pos + n])
    return raw.decode("utf-8"), pos + n


def _read_value(buf: memoryview, pos: int, vtype: int) -> Tuple[Any, int]:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack_from("<B", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack_from("<b", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack_from("<H", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack_from("<h", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack_from("<?", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_STRING:
        return _read_str(buf, pos)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack_from("<Q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack_from("<q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        items = []
        for _ in range(count):
            val, pos = _read_value(buf, pos, elem_type)
            items.append(val)
        return items, pos
    raise ValueError(f"Unknown GGUF metadata type {vtype}")


def read_gguf(path: str | Path) -> GgufDocument:
    """Parse a GGUF v3 file and return all metadata KV pairs and tensors."""
    raw_bytes = Path(path).read_bytes()
    buf = memoryview(raw_bytes)
    if len(buf) < 24 or bytes(buf[:4]) != GGUF_MAGIC:
        raise ValueError(f"{path}: invalid GGUF magic")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != GGUF_VERSION:
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    pos = 24
    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key, pos = _read_str(buf, pos)
        vtype = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        val, pos = _read_value(buf, pos, vtype)
        metadata[key] = val

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    tensor_headers: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name, pos = _read_str(buf, pos)
        n_dims = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        dims: List[int] = []
        for _ in range(n_dims):
            d, pos = _read_u64(buf, pos)
            dims.append(int(d))
        ggml_type, rel_offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        tensor_headers.append((name, tuple(dims), ggml_type, int(rel_offset)))

    data_start = _align_up(pos, alignment)
    tensors: Dict[str, GgufTensorRecord] = {}
    for name, gguf_dims, ggml_type, rel_offset in tensor_headers:
        np_dtype = _GGML_DTYPE_TO_NP.get(ggml_type)
        if np_dtype is None:
            raise ValueError(f"{path}: unsupported ggml_type {ggml_type} for tensor '{name}'")
        np_shape = tuple(reversed(gguf_dims))
        n_elem = int(np.prod(np_shape))
        byte_len = n_elem * np.dtype(np_dtype).itemsize
        start = data_start + rel_offset
        end = start + byte_len
        if end > len(buf):
            raise ValueError(f"{path}: tensor '{name}' extends past EOF ({end} > {len(buf)})")
        arr = np.frombuffer(buf[start:end], dtype=np_dtype).reshape(np_shape).copy()
        tensors[name] = GgufTensorRecord(
            name=name,
            gguf_dims=gguf_dims,
            ggml_type=ggml_type,
            data=arr,
        )

    return GgufDocument(version=version, metadata=metadata, tensors=tensors)
