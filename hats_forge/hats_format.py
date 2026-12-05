"""Single-file portable ``.hats`` v1.0 control-vector bundle codec.

Combines the UTF-8 JSON manifest (full HATS / CAST v3+ schema) and 64-byte aligned
row-major binary tensors into one self-verifying file:

    [64 B HatsHeader]
    [UTF-8 JSON Manifest] [pad -> 8 B]
    [T * 128 B HatsTensorDesc table] [pad -> 64 B]
    [64-byte aligned tensor payload blob] [pad -> 64 B]
    [64 B HatsFooter (with whole-file SHA-256)]

Pure Python + NumPy (zero extra runtime dependencies). A standalone ``.hats`` file
is byte-for-byte identical to a ``HATS`` section embedded inside an ``.omni`` file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hats_forge.gguf_io import read_gguf

# ---- Wire format constants ----
HATS_MAGIC = b"HATS\x00\x00\x00\x01"
HATS_FOOTER_MAGIC = b"HATSFTR\x01"
HATS_FORMAT_MAJOR = 1
HATS_FORMAT_MINOR = 0
HATS_FORMAT_VERSION = f"{HATS_FORMAT_MAJOR}.{HATS_FORMAT_MINOR}"

HATS_HEADER_STRUCT = struct.Struct("<8sHHIIIQQQQQ")
HATS_TENSOR_DESC_STRUCT = struct.Struct("<64sHHI4QQQQ")
HATS_FOOTER_STRUCT = struct.Struct("<8sII32sQQ")

HATS_HEADER_SIZE = HATS_HEADER_STRUCT.size  # 64
HATS_TENSOR_DESC_SIZE = HATS_TENSOR_DESC_STRUCT.size  # 128
HATS_FOOTER_SIZE = HATS_FOOTER_STRUCT.size  # 64
HATS_TENSOR_ALIGN = 64

assert HATS_HEADER_SIZE == 64
assert HATS_TENSOR_DESC_SIZE == 128
assert HATS_FOOTER_SIZE == 64

# ---- Header capability flags ----
HATS_FLAG_PER_STREAM = 1 << 0
HATS_FLAG_HAS_OOD = 1 << 1
HATS_FLAG_HAS_TOKEN_GATES = 1 << 2
HATS_FLAG_HAS_CONDITIONAL = 1 << 3
HATS_FLAG_HAS_THINK_EXIT = 1 << 4
HATS_FLAG_HAS_TTC_ROUTE_N = 1 << 5

# ---- Tensor dtype enum ----
HATS_DTYPE_F32 = 0
HATS_DTYPE_F16 = 1
HATS_DTYPE_BF16 = 2
HATS_DTYPE_F64 = 3
HATS_DTYPE_I32 = 4
HATS_DTYPE_I64 = 5
HATS_DTYPE_U8 = 6

HATS_DTYPE_NAMES: Dict[int, str] = {
    HATS_DTYPE_F32: "f32",
    HATS_DTYPE_F16: "f16",
    HATS_DTYPE_BF16: "bf16",
    HATS_DTYPE_F64: "f64",
    HATS_DTYPE_I32: "i32",
    HATS_DTYPE_I64: "i64",
    HATS_DTYPE_U8: "u8",
}

HATS_DTYPE_ITEMSIZE: Dict[int, int] = {
    HATS_DTYPE_F32: 4,
    HATS_DTYPE_F16: 2,
    HATS_DTYPE_BF16: 2,
    HATS_DTYPE_F64: 8,
    HATS_DTYPE_I32: 4,
    HATS_DTYPE_I64: 8,
    HATS_DTYPE_U8: 1,
}

_HATS_DTYPE_TO_NP: Dict[int, Any] = {
    HATS_DTYPE_F32: np.float32,
    HATS_DTYPE_F16: np.float16,
    HATS_DTYPE_BF16: np.uint16,  # Raw little-endian bfloat16 bit representation
    HATS_DTYPE_F64: np.float64,
    HATS_DTYPE_I32: np.int32,
    HATS_DTYPE_I64: np.int64,
    HATS_DTYPE_U8: np.uint8,
}

_NP_DTYPE_TO_HATS: Dict[np.dtype[Any], int] = {
    np.dtype(np.float32): HATS_DTYPE_F32,
    np.dtype(np.float16): HATS_DTYPE_F16,
    np.dtype(np.float64): HATS_DTYPE_F64,
    np.dtype(np.int32): HATS_DTYPE_I32,
    np.dtype(np.int64): HATS_DTYPE_I64,
    np.dtype(np.uint8): HATS_DTYPE_U8,
}

_VALID_EFFORT_KEYS = frozenset({"low", "medium", "high", "xhigh"})

# Canonical versioned filename regex: <stem>-v<N>.(hats|omni), N >= 1 without leading zeros
_VERSIONED_NAME_RE = re.compile(r"^(?P<stem>.+)-v(?P<version>[1-9][0-9]*)(?P<ext>\.(?:hats|omni))$")
_TRAILING_VERSION_RE = re.compile(r"-v[1-9][0-9]*$")


def align_up(offset: int, alignment: int) -> int:
    """Round ``offset`` up to the next multiple of power-of-two ``alignment``."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def strip_artifact_stem(name_or_path: str | Path) -> str:
    """Normalize a path or stem by removing known extensions and trailing ``-v<N>``."""
    base = Path(name_or_path).name
    for suffix in (
        ".control-vector.gguf",
        ".control-vector.json",
        ".hats",
        ".omni",
        ".rad",
        ".gguf",
        ".json",
        ".npz",
    ):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    base = _TRAILING_VERSION_RE.sub("", base)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-._")
    return cleaned or "model"


def canonical_hats_filename(stem: str, version: int = 1) -> str:
    """Build canonical ``<stem>-v<N>.hats`` filename (monotonic integer ``version >= 1``)."""
    ver = int(version)
    if ver < 1 or ver > 0xFFFFFFFF:
        raise ValueError(f"artifact_version must be in [1, 2^32-1], got {version}")
    clean = strip_artifact_stem(stem)
    return f"{clean}-v{ver}.hats"


def parse_versioned_filename(path: str | Path) -> Tuple[str, Optional[int], str]:
    """Parse ``<stem>-v<N>.<ext>`` returning ``(stem, version_or_none, ext)``."""
    p = Path(path)
    m = _VERSIONED_NAME_RE.match(p.name)
    if m is not None:
        return m.group("stem"), int(m.group("version")), m.group("ext")
    ext = p.suffix.lower()
    return strip_artifact_stem(p.name), None, ext


def bump_version_filename(
    path: str | Path,
    *,
    new_version: Optional[int] = None,
    default_ext: Optional[str] = None,
) -> Path:
    """Return sibling path with bumped ``-v<N>`` version suffix."""
    p = Path(path)
    stem, cur_ver, ext = parse_versioned_filename(p)
    use_ext = ext if ext in (".hats", ".omni") else (default_ext or ext or ".hats")
    if not use_ext.startswith("."):
        use_ext = "." + use_ext
    target_ver = int(new_version) if new_version is not None else ((cur_ver + 1) if cur_ver is not None else 2)
    if target_ver < 1 or target_ver > 0xFFFFFFFF:
        raise ValueError(f"new_version must be in [1, 2^32-1], got {target_ver}")
    return p.with_name(f"{stem}-v{target_ver}{use_ext}")


@dataclass(frozen=True)
class HatsHeader:
    """Parsed 64-byte ``.hats`` v1.0 binary header."""

    format_major: int
    format_minor: int
    artifact_version: int
    flags: int
    tensor_count: int
    manifest_offset: int
    manifest_size: int
    tensor_table_offset: int
    data_offset: int
    total_size: int

    @property
    def format_version(self) -> str:
        return f"{self.format_major}.{self.format_minor}"


@dataclass(frozen=True)
class HatsFooter:
    """Parsed 64-byte ``.hats`` v1.0 integrity footer."""

    artifact_version: int
    flags: int
    content_sha256: bytes
    total_size: int

    @property
    def sha256_hex(self) -> str:
        return self.content_sha256.hex()


@dataclass(frozen=True)
class HatsTensorRecord:
    """Parsed tensor descriptor + row-major NumPy array from a ``.hats`` bundle."""

    name: str
    dtype: int
    shape: Tuple[int, ...]
    data_offset: int
    byte_size: int
    data: np.ndarray

    @property
    def dtype_name(self) -> str:
        return HATS_DTYPE_NAMES.get(self.dtype, f"unknown({self.dtype})")


@dataclass(frozen=True)
class HatsBundle:
    """In-memory representation of a parsed ``.hats`` v1.0 single-file bundle."""

    header: HatsHeader
    footer: HatsFooter
    manifest: Dict[str, Any]
    tensors: Dict[str, HatsTensorRecord]


def _derive_flags(manifest: Mapping[str, Any], tensor_names: Mapping[str, Any]) -> int:
    flags = 0
    if bool(manifest.get("per_stream", False)) or int(manifest.get("hc_streams", 1)) > 1:
        flags |= HATS_FLAG_PER_STREAM
    if "router.ood_basis" in tensor_names or "router.ood_whiten" in tensor_names:
        flags |= HATS_FLAG_HAS_OOD
    if any(k.startswith("tgate.") or k.startswith("gate.") for k in tensor_names):
        flags |= HATS_FLAG_HAS_TOKEN_GATES
    auto_ref = manifest.get("auto_refusal")
    has_embedded_ref = isinstance(auto_ref, Mapping) and bool(auto_ref.get("enabled", False))
    if (
        has_embedded_ref
        or "refusal.condition.w" in tensor_names
        or "refusal.condition.mu" in tensor_names
        or "condition.w" in tensor_names
        or "condition.mu" in tensor_names
        or manifest.get("condition_layer") is not None
    ):
        flags |= HATS_FLAG_HAS_CONDITIONAL
    cast = manifest.get("cast")
    if isinstance(cast, Mapping):
        te = cast.get("think_exit")
        te_eff = cast.get("think_exit_by_effort")
        if (isinstance(te, Mapping) and bool(te.get("enabled", False))) or (
            isinstance(te_eff, Mapping) and len(te_eff) > 0
        ):
            flags |= HATS_FLAG_HAS_THINK_EXIT
        trn = cast.get("ttc_route_n")
        if isinstance(trn, list) and any(int(x) > 1 for x in trn):
            flags |= HATS_FLAG_HAS_TTC_ROUTE_N
    return flags


def _normalize_tensor_input(
    name: str,
    value: np.ndarray | Tuple[np.ndarray, int],
) -> Tuple[np.ndarray, int]:
    """Return ``(contiguous_ndarray, hats_dtype_code)`` with strict finiteness checks."""
    if isinstance(value, tuple) and len(value) == 2:
        arr_raw, explicit_dtype = value
        hats_dtype = int(explicit_dtype)
        np_dt = _HATS_DTYPE_TO_NP.get(hats_dtype)
        if np_dt is None:
            raise ValueError(f"Unsupported explicit HATS dtype {hats_dtype} for tensor '{name}'")
        arr = np.ascontiguousarray(arr_raw, dtype=np_dt)
    else:
        arr = np.ascontiguousarray(value)
        hats_dtype = _NP_DTYPE_TO_HATS.get(arr.dtype, -1)
        if hats_dtype < 0:
            raise ValueError(f"Unsupported NumPy dtype {arr.dtype} for HATS tensor '{name}'")

    if arr.ndim < 1 or arr.ndim > 4:
        raise ValueError(f"Tensor '{name}' must be 1D..4D, got shape {arr.shape}")
    if any(d <= 0 for d in arr.shape):
        raise ValueError(f"Tensor '{name}' has non-positive dimension in shape {arr.shape}")

    if hats_dtype in (HATS_DTYPE_F32, HATS_DTYPE_F16, HATS_DTYPE_F64):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor '{name}' contains non-finite (NaN/Inf) values")
    elif hats_dtype == HATS_DTYPE_BF16:
        # Exponent bits all 1 (0x7F80) indicates Inf or NaN in IEEE bfloat16
        if np.any((arr & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ValueError(f"BF16 tensor '{name}' contains non-finite (NaN/Inf) values")

    if name in ("router.ood_whiten", "router.ood_inv_std"):
        if hats_dtype in (HATS_DTYPE_F32, HATS_DTYPE_F16, HATS_DTYPE_F64) and np.any(arr <= 0.0):
            raise ValueError(f"Tensor '{name}' must be strictly positive (> 0)")

    return arr, hats_dtype


def serialize_hats(
    manifest: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray | Tuple[np.ndarray, int]],
    *,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = None,
    flags: Optional[int] = None,
) -> bytes:
    """Serialize a manifest dict + named tensors into exact ``.hats`` v1.0 wire bytes."""
    ver = int(artifact_version)
    if ver < 1 or ver > 0xFFFFFFFF:
        raise ValueError(f"artifact_version must be in [1, 2^32-1], got {artifact_version}")
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")

    norm_manifest: Dict[str, Any] = copy.deepcopy(dict(manifest))
    norm_manifest["format"] = "hats"
    norm_manifest["format_version"] = HATS_FORMAT_VERSION
    norm_manifest["artifact_version"] = ver
    if artifact_semver is not None:
        norm_manifest["artifact_semver"] = str(artifact_semver)

    # Validate & prepare tensors deterministically in insertion order
    prepared: List[Tuple[str, bytes, int, Tuple[int, ...], bytes]] = []
    seen_names: set[str] = set()
    for tname, tval in tensors.items():
        if not tname or not isinstance(tname, str):
            raise ValueError(f"Invalid tensor name: {tname!r}")
        if tname in seen_names:
            raise ValueError(f"Duplicate tensor name: {tname!r}")
        name_bytes = tname.encode("utf-8")
        if len(name_bytes) > 63:
            raise ValueError(f"Tensor name '{tname}' exceeds 63 UTF-8 bytes ({len(name_bytes)})")
        if b"\x00" in name_bytes:
            raise ValueError(f"Tensor name '{tname}' must not contain NUL bytes")
        arr, hats_dtype = _normalize_tensor_input(tname, tval)
        raw_tensor = arr.tobytes(order="C")
        seen_names.add(tname)
        prepared.append((tname, name_bytes, hats_dtype, tuple(int(d) for d in arr.shape), raw_tensor))

    eff_flags = _derive_flags(norm_manifest, seen_names) if flags is None else int(flags)
    if eff_flags < 0 or eff_flags > 0xFFFFFFFF:
        raise ValueError(f"flags must fit in uint32, got {eff_flags}")

    manifest_bytes = json.dumps(norm_manifest, indent=2, sort_keys=False).encode("utf-8")
    manifest_offset = HATS_HEADER_SIZE
    manifest_size = len(manifest_bytes)
    tensor_table_offset = align_up(manifest_offset + manifest_size, 8)
    tensor_table_size = len(prepared) * HATS_TENSOR_DESC_SIZE
    data_offset = align_up(tensor_table_offset + tensor_table_size, HATS_TENSOR_ALIGN)

    # Lay out each tensor at a 64-byte aligned absolute offset
    cur_off = data_offset
    desc_bytes = bytearray()
    blob_parts: List[Tuple[int, bytes]] = []
    for _tname, name_bytes, hats_dtype, shape, raw_tensor in prepared:
        cur_off = align_up(cur_off, HATS_TENSOR_ALIGN)
        padded_name = name_bytes.ljust(64, b"\x00")
        shape4 = list(shape) + [0] * (4 - len(shape))
        desc_bytes += HATS_TENSOR_DESC_STRUCT.pack(
            padded_name,
            hats_dtype,
            len(shape),
            0,  # flags
            shape4[0],
            shape4[1],
            shape4[2],
            shape4[3],
            cur_off,
            len(raw_tensor),
            0,  # reserved
        )
        blob_parts.append((cur_off, raw_tensor))
        cur_off += len(raw_tensor)

    footer_offset = align_up(cur_off, HATS_TENSOR_ALIGN)
    total_size = footer_offset + HATS_FOOTER_SIZE

    header_bytes = HATS_HEADER_STRUCT.pack(
        HATS_MAGIC,
        HATS_FORMAT_MAJOR,
        HATS_FORMAT_MINOR,
        ver,
        eff_flags,
        len(prepared),
        manifest_offset,
        manifest_size,
        tensor_table_offset,
        data_offset,
        total_size,
    )

    out = bytearray(total_size)
    out[0:HATS_HEADER_SIZE] = header_bytes
    out[manifest_offset : manifest_offset + manifest_size] = manifest_bytes
    out[tensor_table_offset : tensor_table_offset + tensor_table_size] = desc_bytes
    for off, raw_tensor in blob_parts:
        out[off : off + len(raw_tensor)] = raw_tensor

    content_sha256 = hashlib.sha256(memoryview(out)[:footer_offset]).digest()
    footer_bytes = HATS_FOOTER_STRUCT.pack(
        HATS_FOOTER_MAGIC,
        ver,
        eff_flags,
        content_sha256,
        total_size,
        0,
    )
    out[footer_offset:total_size] = footer_bytes
    return bytes(out)


def write_hats(
    path: str | Path,
    manifest: Mapping[str, Any],
    tensors: Mapping[str, np.ndarray | Tuple[np.ndarray, int]],
    *,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = None,
    flags: Optional[int] = None,
) -> Path:
    """Write a complete, verified ``.hats`` v1.0 single-file bundle to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = serialize_hats(
        manifest,
        tensors,
        artifact_version=artifact_version,
        artifact_semver=artifact_semver,
        flags=flags,
    )
    out_path.write_bytes(blob)
    return out_path


def read_hats_bytes(
    raw: bytes | bytearray | memoryview,
    *,
    verify_sha256: bool = True,
    check_finite: bool = True,
) -> HatsBundle:
    """Parse and validate a ``.hats`` v1.0 bundle directly from memory (zero-copy friendly)."""
    mv = memoryview(raw)
    nbytes = len(mv)
    if nbytes < HATS_HEADER_SIZE + HATS_FOOTER_SIZE:
        raise ValueError(f"HATS buffer too small ({nbytes} bytes, minimum {HATS_HEADER_SIZE + HATS_FOOTER_SIZE})")
    if nbytes % HATS_TENSOR_ALIGN != 0:
        raise ValueError(f"HATS total size {nbytes} is not {HATS_TENSOR_ALIGN}-byte aligned")

    (
        magic,
        fmt_major,
        fmt_minor,
        artifact_ver,
        flags,
        tensor_count,
        manifest_off,
        manifest_size,
        table_off,
        data_off,
        total_size,
    ) = HATS_HEADER_STRUCT.unpack_from(mv, 0)

    if magic != HATS_MAGIC:
        raise ValueError(f"Invalid HATS magic: {magic!r} (expected {HATS_MAGIC!r})")
    if fmt_major != HATS_FORMAT_MAJOR:
        raise ValueError(f"Unsupported HATS format major version {fmt_major} (expected {HATS_FORMAT_MAJOR})")
    if artifact_ver < 1:
        raise ValueError(f"Invalid HATS artifact_version {artifact_ver} (must be >= 1)")
    if total_size != nbytes:
        raise ValueError(f"HATS header total_size ({total_size}) != actual size ({nbytes})")

    footer_off = total_size - HATS_FOOTER_SIZE
    f_magic, f_art_ver, f_flags, f_sha256, f_total_size, _f_res = HATS_FOOTER_STRUCT.unpack_from(mv, footer_off)
    if f_magic != HATS_FOOTER_MAGIC:
        raise ValueError(f"Invalid HATS footer magic: {f_magic!r} (expected {HATS_FOOTER_MAGIC!r})")
    if f_art_ver != artifact_ver:
        raise ValueError(
            f"HATS header/footer artifact_version mismatch ({artifact_ver} vs {f_art_ver})"
        )
    if f_flags != flags:
        raise ValueError(f"HATS header/footer flags mismatch ({flags:#x} vs {f_flags:#x})")
    if f_total_size != total_size:
        raise ValueError(f"HATS header/footer total_size mismatch ({total_size} vs {f_total_size})")

    if verify_sha256:
        actual_sha = hashlib.sha256(mv[:footer_off]).digest()
        if actual_sha != f_sha256:
            raise ValueError(
                f"HATS SHA-256 integrity mismatch: expected {f_sha256.hex()}, got {actual_sha.hex()}"
            )

    table_size = tensor_count * HATS_TENSOR_DESC_SIZE
    if manifest_off < HATS_HEADER_SIZE or manifest_size == 0:
        raise ValueError(f"Invalid HATS manifest offset/size ({manifest_off}, {manifest_size})")
    if manifest_off + manifest_size > table_off:
        raise ValueError("HATS manifest overlaps tensor descriptor table")
    if table_off % 8 != 0:
        raise ValueError(f"HATS tensor_table_offset ({table_off}) not 8-byte aligned")
    if table_off + table_size > data_off:
        raise ValueError("HATS tensor descriptor table overlaps tensor data section")
    if data_off % HATS_TENSOR_ALIGN != 0:
        raise ValueError(f"HATS data_offset ({data_off}) not {HATS_TENSOR_ALIGN}-byte aligned")
    if data_off > footer_off:
        raise ValueError(f"HATS data_offset ({data_off}) exceeds footer_offset ({footer_off})")

    try:
        manifest = json.loads(bytes(mv[manifest_off : manifest_off + manifest_size]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid HATS UTF-8 JSON manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("HATS manifest root must be a JSON object")

    man_ver = manifest.get("artifact_version")
    if man_ver is None or int(man_ver) != artifact_ver:
        raise ValueError(
            f"HATS manifest artifact_version ({man_ver!r}) != binary header artifact_version ({artifact_ver})"
        )

    tensors: Dict[str, HatsTensorRecord] = {}
    occupied_ranges: List[Tuple[int, int, str]] = []
    for i in range(tensor_count):
        pos = table_off + i * HATS_TENSOR_DESC_SIZE
        raw_name, dtype, ndim, _tflags, d0, d1, d2, d3, t_off, byte_size, _res = (
            HATS_TENSOR_DESC_STRUCT.unpack_from(mv, pos)
        )
        nul = raw_name.find(b"\x00")
        if nul <= 0:
            raise ValueError(f"HATS tensor[{i}] has missing/empty NUL-terminated name")
        try:
            tname = raw_name[:nul].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"HATS tensor[{i}] name is not valid UTF-8") from exc
        if tname in tensors:
            raise ValueError(f"Duplicate HATS tensor name '{tname}'")
        if dtype not in _HATS_DTYPE_TO_NP:
            raise ValueError(f"Unsupported HATS dtype {dtype} for tensor '{tname}'")
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Invalid ndim {ndim} for tensor '{tname}'")
        raw_dims = (d0, d1, d2, d3)
        shape = tuple(int(x) for x in raw_dims[:ndim])
        if any(x <= 0 for x in shape) or any(x != 0 for x in raw_dims[ndim:]):
            raise ValueError(f"Invalid shape {raw_dims} for ndim={ndim} on tensor '{tname}'")

        expected_bytes = int(np.prod(shape, dtype=np.int64)) * HATS_DTYPE_ITEMSIZE[dtype]
        if byte_size != expected_bytes:
            raise ValueError(
                f"HATS tensor '{tname}' byte_size mismatch: header={byte_size}, shape*itemsize={expected_bytes}"
            )
        if t_off % HATS_TENSOR_ALIGN != 0:
            raise ValueError(
                f"HATS tensor '{tname}' data_offset {t_off} is not {HATS_TENSOR_ALIGN}-byte aligned"
            )
        if t_off < data_off or t_off + byte_size > footer_off:
            raise ValueError(
                f"HATS tensor '{tname}' range [{t_off}, {t_off + byte_size}) out of bounds [{data_off}, {footer_off})"
            )
        occupied_ranges.append((t_off, t_off + byte_size, tname))

        np_dt = _HATS_DTYPE_TO_NP[dtype]
        arr = np.frombuffer(mv[t_off : t_off + byte_size], dtype=np_dt).reshape(shape).copy()
        if check_finite:
            if dtype in (HATS_DTYPE_F32, HATS_DTYPE_F16, HATS_DTYPE_F64) and not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite value detected in HATS tensor '{tname}'")
            if dtype == HATS_DTYPE_BF16 and np.any((arr & np.uint16(0x7F80)) == np.uint16(0x7F80)):
                raise ValueError(f"Non-finite BF16 value detected in HATS tensor '{tname}'")
            if tname in ("router.ood_whiten", "router.ood_inv_std") and dtype in (
                HATS_DTYPE_F32,
                HATS_DTYPE_F16,
                HATS_DTYPE_F64,
            ):
                if np.any(arr <= 0.0):
                    raise ValueError(f"HATS tensor '{tname}' must be strictly positive (> 0)")

        tensors[tname] = HatsTensorRecord(
            name=tname,
            dtype=dtype,
            shape=shape,
            data_offset=t_off,
            byte_size=byte_size,
            data=arr,
        )

    # Ensure tensor byte ranges never overlap
    occupied_ranges.sort(key=lambda x: x[0])
    for idx in range(1, len(occupied_ranges)):
        prev_start, prev_end, prev_name = occupied_ranges[idx - 1]
        cur_start, _cur_end, cur_name = occupied_ranges[idx]
        if cur_start < prev_end:
            raise ValueError(
                f"Overlapping HATS tensors: '{prev_name}' [{prev_start}, {prev_end}) vs '{cur_name}' at {cur_start}"
            )

    header = HatsHeader(
        format_major=fmt_major,
        format_minor=fmt_minor,
        artifact_version=artifact_ver,
        flags=flags,
        tensor_count=tensor_count,
        manifest_offset=manifest_off,
        manifest_size=manifest_size,
        tensor_table_offset=table_off,
        data_offset=data_off,
        total_size=total_size,
    )
    footer = HatsFooter(
        artifact_version=f_art_ver,
        flags=f_flags,
        content_sha256=f_sha256,
        total_size=f_total_size,
    )
    return HatsBundle(header=header, footer=footer, manifest=manifest, tensors=tensors)


def read_hats(
    path: str | Path,
    *,
    verify_sha256: bool = True,
    check_finite: bool = True,
) -> HatsBundle:
    """Read and parse a ``.hats`` v1.0 file from disk."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"HATS file not found: {p}")
    return read_hats_bytes(p.read_bytes(), verify_sha256=verify_sha256, check_finite=check_finite)


def _validate_hats_semantics(
    bundle: HatsBundle,
    *,
    expected_artifact_version: Optional[int] = None,
    expected_model_hint: Optional[str] = None,
    check_allowlist: bool = False,
) -> None:
    man = bundle.manifest
    if expected_artifact_version is not None and bundle.header.artifact_version != int(expected_artifact_version):
        raise ValueError(
            f"HATS artifact_version mismatch: got {bundle.header.artifact_version}, "
            f"expected {expected_artifact_version}"
        )

    model_hint = str(man.get("model_hint") or (man.get("hats_forge") or {}).get("arch_hint") or "")
    if check_allowlist and model_hint:
        from hats_forge.model_inspector import RADIANCE_ARCH_ID_ALLOWLIST

        if model_hint not in RADIANCE_ARCH_ID_ALLOWLIST:
            raise ValueError(
                f"HATS model_hint {model_hint!r} is not in Radiance allowlist {sorted(RADIANCE_ARCH_ID_ALLOWLIST)}"
            )
    if expected_model_hint is not None and model_hint != expected_model_hint:
        raise ValueError(f"HATS model_hint mismatch: got {model_hint!r}, expected {expected_model_hint!r}")

    mode = man.get("mode")
    if mode not in ("cast", "project", "add"):
        raise ValueError(f"Unsupported HATS manifest mode: {mode!r}")

    layer_range = man.get("layer_range")
    if not isinstance(layer_range, list) or len(layer_range) != 2:
        raise ValueError(f"HATS manifest missing valid 2-element layer_range: {layer_range!r}")
    first_l, last_l = int(layer_range[0]), int(layer_range[1])
    if first_l < 1 or last_l < first_l:
        raise ValueError(f"Invalid HATS layer_range [{first_l}, {last_l}]")

    for l in range(first_l, last_l + 1):
        if f"direction.{l}" not in bundle.tensors:
            raise ValueError(f"HATS bundle missing required tensor 'direction.{l}' for layer_range [{first_l}, {last_l}]")

    if mode == "cast":
        cast = man.get("cast")
        if not isinstance(cast, dict):
            raise ValueError("HATS mode='cast' requires 'cast' object in manifest")
        R = int(cast["n_routes"])
        E = int(cast["n_experts"])
        router_layer = int(cast["router_layer"])
        if not (1 <= R <= 16) or not (1 <= E <= 16):
            raise ValueError(f"Invalid HATS CAST dimensions: n_routes={R}, n_experts={E}")
        if router_layer < 0:
            raise ValueError(f"HATS cast.router_layer ({router_layer}) must be >= 0")
        for req in ("router.mu", "router.w"):
            if req not in bundle.tensors:
                raise ValueError(f"HATS CAST bundle missing required tensor '{req}'")
        if "route_map" in cast:
            rmap = cast["route_map"]
            if not isinstance(rmap, list) or len(rmap) != R:
                raise ValueError("HATS cast.route_map length != n_routes")
        if "ttc_route_n" in cast and cast["ttc_route_n"] is not None:
            trn = cast["ttc_route_n"]
            if not isinstance(trn, list) or len(trn) != R or any(not (1 <= int(x) <= 16) for x in trn):
                raise ValueError(f"Invalid HATS cast.ttc_route_n: {trn!r}")
        te_eff = cast.get("think_exit_by_effort")
        if isinstance(te_eff, dict):
            bad_keys = [k for k in te_eff.keys() if str(k).lower() not in _VALID_EFFORT_KEYS]
            if bad_keys:
                raise ValueError(f"Invalid HATS think_exit_by_effort keys: {bad_keys}")

    # Validate optional embedded single-file auto_refusal block & refusal.* tensors
    auto_ref = man.get("auto_refusal")
    if isinstance(auto_ref, dict) and bool(auto_ref.get("enabled", False)):
        cond_l = int(auto_ref.get("condition_layer", -1))
        ref_first = int(auto_ref.get("first_layer", first_l))
        ref_last = int(auto_ref.get("last_layer", last_l))
        ref_tau = float(auto_ref.get("threshold", 0.0))
        ref_scale = float(auto_ref.get("scale", 1.0))
        ref_has_mu = bool(auto_ref.get("has_mu", "refusal.condition.mu" in bundle.tensors))
        if cond_l < 1:
            raise ValueError(f"HATS auto_refusal.condition_layer must be >= 1, got {cond_l}")
        if ref_first < 1 or ref_last < ref_first:
            raise ValueError(f"Invalid HATS auto_refusal layer range [{ref_first}, {ref_last}]")
        if not np.isfinite(ref_tau) or not (-1.0 <= ref_tau <= 1.0):
            raise ValueError(f"HATS auto_refusal.threshold must be in [-1, 1], got {ref_tau}")
        if not np.isfinite(ref_scale) or ref_scale <= 0.0:
            raise ValueError(f"HATS auto_refusal.scale must be > 0, got {ref_scale}")
        if "refusal.condition.w" not in bundle.tensors:
            raise ValueError("HATS auto_refusal.enabled=true requires tensor 'refusal.condition.w'")
        cw_rec = bundle.tensors["refusal.condition.w"]
        if len(cw_rec.shape) != 1 or cw_rec.dtype != HATS_DTYPE_F32:
            raise ValueError(
                f"HATS 'refusal.condition.w' must be 1D F32 [n_embd], got shape={cw_rec.shape} dtype={cw_rec.dtype_name}"
            )
        D_ref = cw_rec.shape[0]
        if ref_has_mu:
            if "refusal.condition.mu" not in bundle.tensors:
                raise ValueError("HATS auto_refusal.has_mu=true requires tensor 'refusal.condition.mu'")
            cmu_rec = bundle.tensors["refusal.condition.mu"]
            if cmu_rec.shape != (D_ref,) or cmu_rec.dtype != HATS_DTYPE_F32:
                raise ValueError(
                    f"HATS 'refusal.condition.mu' must be F32 ({D_ref},), got shape={cmu_rec.shape}"
                )
        for rl in range(ref_first, ref_last + 1):
            rname = f"refusal.dir.{rl}"
            if rname not in bundle.tensors:
                raise ValueError(
                    f"HATS auto_refusal missing required tensor '{rname}' for [{ref_first}, {ref_last}]"
                )
            rrec = bundle.tensors[rname]
            if rrec.dtype != HATS_DTYPE_F32:
                raise ValueError(f"HATS '{rname}' must be F32, got {rrec.dtype_name}")
            ok_1d = len(rrec.shape) == 1 and (rrec.shape[0] == D_ref or rrec.shape[0] % D_ref == 0)
            ok_2d = len(rrec.shape) == 2 and rrec.shape[1] == D_ref
            if not (ok_1d or ok_2d):
                raise ValueError(
                    f"HATS '{rname}' shape {rrec.shape} incompatible with refusal.condition.w width {D_ref}"
                )


def verify_hats_bytes(
    raw: bytes | bytearray | memoryview,
    *,
    expected_artifact_version: Optional[int] = None,
    expected_model_hint: Optional[str] = None,
    check_allowlist: bool = False,
) -> Dict[str, Any]:
    """Full cryptographic + structural + HATS/CAST semantic verification from memory."""
    bundle = read_hats_bytes(raw, verify_sha256=True, check_finite=True)
    _validate_hats_semantics(
        bundle,
        expected_artifact_version=expected_artifact_version,
        expected_model_hint=expected_model_hint,
        check_allowlist=check_allowlist,
    )
    return _bundle_summary(bundle)


def verify_hats(
    path: str | Path,
    *,
    expected_artifact_version: Optional[int] = None,
    expected_model_hint: Optional[str] = None,
    check_filename_version: bool = True,
    check_allowlist: bool = False,
) -> Dict[str, Any]:
    """Verify a ``.hats`` v1.0 file on disk (SHA-256, 64 B alignment, schema, optional filename version)."""
    p = Path(path)
    bundle = read_hats(p, verify_sha256=True, check_finite=True)
    _validate_hats_semantics(
        bundle,
        expected_artifact_version=expected_artifact_version,
        expected_model_hint=expected_model_hint,
        check_allowlist=check_allowlist,
    )
    if check_filename_version:
        _stem, fname_ver, _ext = parse_versioned_filename(p)
        if fname_ver is not None and fname_ver != bundle.header.artifact_version:
            raise ValueError(
                f"HATS filename version (-v{fname_ver}) disagrees with embedded "
                f"artifact_version ({bundle.header.artifact_version}) in '{p.name}'"
            )
    summary = _bundle_summary(bundle)
    summary["path"] = str(p)
    return summary


def _bundle_summary(bundle: HatsBundle) -> Dict[str, Any]:
    man = bundle.manifest
    cast = man.get("cast") if isinstance(man.get("cast"), dict) else {}
    auto_ref = man.get("auto_refusal") if isinstance(man.get("auto_refusal"), dict) else None
    return {
        "format": "hats",
        "format_version": bundle.header.format_version,
        "artifact_version": bundle.header.artifact_version,
        "artifact_semver": man.get("artifact_semver"),
        "flags": bundle.header.flags,
        "mode": man.get("mode"),
        "model_hint": man.get("model_hint") or (man.get("hats_forge") or {}).get("arch_hint"),
        "hc_streams": int(man.get("hc_streams", (man.get("hats_forge") or {}).get("hc_streams", 1))),
        "layer_range": man.get("layer_range"),
        "n_routes": cast.get("n_routes"),
        "n_experts": cast.get("n_experts"),
        "route_names": cast.get("route_names"),
        "expert_names": cast.get("expert_names"),
        "auto_refusal_embedded": bool(auto_ref is not None and auto_ref.get("enabled", False)),
        "auto_refusal": auto_ref,
        "n_tensors": bundle.header.tensor_count,
        "total_size": bundle.header.total_size,
        "content_sha256": bundle.footer.sha256_hex,
        "tensors": [
            {
                "name": rec.name,
                "dtype": rec.dtype_name,
                "shape": list(rec.shape),
                "data_offset": rec.data_offset,
                "byte_size": rec.byte_size,
                "aligned_64": (rec.data_offset % HATS_TENSOR_ALIGN == 0),
            }
            for rec in bundle.tensors.values()
        ],
    }


def inspect_hats(path: str | Path, *, verify: bool = True) -> Dict[str, Any]:
    """Inspect a ``.hats`` v1.0 file and return a JSON-serializable summary dict."""
    if verify:
        return verify_hats(path, check_filename_version=False)
    p = Path(path)
    bundle = read_hats(p, verify_sha256=False, check_finite=False)
    summary = _bundle_summary(bundle)
    summary["path"] = str(p)
    return summary


def convert_gguf_json_to_hats(
    gguf_path: str | Path,
    json_path: Optional[str | Path] = None,
    out_path: Optional[str | Path] = None,
    *,
    refusal_gguf_path: Optional[str | Path] = None,
    refusal_json_path: Optional[str | Path] = None,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = None,
    verify: bool = True,
) -> Path:
    """Losslessly convert a legacy ``.control-vector.gguf`` + ``.json`` pair into one ``.hats`` file.

    GGUF reversed ``ne[]`` dimensions are automatically read into row-major C-contiguous
    NumPy shapes via :func:`hats_forge.gguf_io.read_gguf`, and GGUF metadata keys
    (``controlvector.model_hint``, ``controlvector.per_stream``, ``hats_forge.*``)
    are preserved cleanly inside the ``.hats`` UTF-8 JSON manifest.

    If ``refusal_gguf_path`` is provided, also merges the standalone conditional refusal
    sidecar (``condition.w``, ``condition.mu``, ``direction.<l>``) directly into the same
    single ``.hats`` file under ``manifest["auto_refusal"]`` and ``refusal.*`` tensors.
    """
    gp = Path(gguf_path)
    if not gp.is_file():
        raise ValueError(f"GGUF file not found: {gp}")
    jp = Path(json_path) if json_path is not None else gp.with_suffix(".json")
    if not jp.is_file():
        raise ValueError(f"JSON sidecar not found: {jp}")

    doc = read_gguf(gp)
    if doc.metadata.get("general.architecture") != "controlvector":
        raise ValueError(
            f"Expected GGUF general.architecture='controlvector', got {doc.metadata.get('general.architecture')!r}"
        )

    sidecar = json.loads(jp.read_text(encoding="utf-8"))
    if not isinstance(sidecar, dict):
        raise ValueError(f"{jp}: JSON sidecar must be an object")

    manifest: Dict[str, Any] = copy.deepcopy(sidecar)
    model_hint = doc.metadata.get("controlvector.model_hint")
    if model_hint and "model_hint" not in manifest:
        manifest["model_hint"] = str(model_hint)
    per_stream_kv = int(doc.metadata.get("controlvector.per_stream", 0)) == 1
    hf_meta = manifest.get("hats_forge") if isinstance(manifest.get("hats_forge"), dict) else {}
    hc_streams = int(manifest.get("hc_streams", hf_meta.get("hc_streams", 4 if per_stream_kv else 1)))
    manifest["hc_streams"] = hc_streams
    manifest["per_stream"] = bool(per_stream_kv or hc_streams > 1)
    if "layout" not in manifest and doc.metadata.get("hats_forge.layout"):
        manifest["layout"] = str(doc.metadata["hats_forge.layout"])
    manifest["source_gguf_metadata"] = {
        k: v for k, v in doc.metadata.items() if isinstance(v, (str, int, float, bool))
    }

    tensors: Dict[str, np.ndarray] = {name: rec.data for name, rec in doc.tensors.items()}

    # Optional merge of standalone conditional auto-refusal sidecar into single .hats file
    if refusal_gguf_path is not None:
        rgp = Path(refusal_gguf_path)
        if not rgp.is_file():
            raise ValueError(f"Refusal GGUF file not found: {rgp}")
        rjp = Path(refusal_json_path) if refusal_json_path is not None else rgp.with_suffix(".json")
        if not rjp.is_file():
            raise ValueError(f"Refusal JSON sidecar not found: {rjp}")
        rdoc = read_gguf(rgp)
        rjson = json.loads(rjp.read_text(encoding="utf-8"))
        if not isinstance(rjson, dict):
            raise ValueError(f"{rjp}: refusal JSON sidecar must be an object")
        r_dirs = sorted(
            (int(k[10:]), rec.data.astype(np.float32))
            for k, rec in rdoc.tensors.items()
            if k.startswith("direction.")
        )
        if not r_dirs:
            raise ValueError(f"{rgp}: refusal sidecar holds no direction.<l> tensors")
        rlr = rjson.get("layer_range")
        if isinstance(rlr, list) and len(rlr) == 2:
            r_first, r_last = int(rlr[0]), int(rlr[1])
        else:
            r_first, r_last = r_dirs[0][0], r_dirs[-1][0]
        cond_layer = int(rjson.get("condition_layer", r_first))
        if "condition.w" in rdoc.tensors:
            cw = rdoc.tensors["condition.w"].data.astype(np.float32).reshape(-1)
        else:
            # Default to stream-averaged unit direction at condition_layer
            d_cond = dict(r_dirs).get(cond_layer, r_dirs[0][1])
            d_2d = d_cond.reshape(hc_streams, -1) if (hc_streams > 1 and d_cond.size % hc_streams == 0) else d_cond.reshape(1, -1)
            cw = d_2d.mean(axis=0).astype(np.float32)
            nrm = float(np.linalg.norm(cw))
            if nrm > 0.0:
                cw = (cw / nrm).astype(np.float32)
        tensors["refusal.condition.w"] = cw
        has_mu = "condition.mu" in rdoc.tensors
        if has_mu:
            tensors["refusal.condition.mu"] = rdoc.tensors["condition.mu"].data.astype(np.float32).reshape(-1)
        for rl, arr in r_dirs:
            if r_first <= rl <= r_last:
                tensors[f"refusal.dir.{rl}"] = arr
        manifest["auto_refusal"] = {
            "enabled": True,
            "condition_layer": cond_layer,
            "threshold": float(rjson.get("condition_threshold", 0.20)),
            "invert": bool(rjson.get("condition_invert", False)),
            "scale": float(rjson.get("scale", 1.0)),
            "first_layer": r_first,
            "last_layer": r_last,
            "has_mu": has_mu,
        }

    if out_path is None:
        target = gp.parent / canonical_hats_filename(gp.name, version=artifact_version)
    else:
        target = Path(out_path)
        if target.is_dir():
            target = target / canonical_hats_filename(gp.name, version=artifact_version)

    written = write_hats(
        target,
        manifest,
        tensors,
        artifact_version=artifact_version,
        artifact_semver=artifact_semver,
    )
    if verify:
        verify_hats(written, expected_artifact_version=artifact_version, check_filename_version=False)
    return written


# =============================================================================
# Add-Only Expert Insertion (`hats-forge add-expert`)
# =============================================================================

HATS_CAST_MAX_EXPERTS = 16
HATS_CAST_MAX_ROUTES = 16

_PHASE_NAME_TO_IDX: Dict[str, int] = {
    "0": 0,
    "early": 0,
    "prefill": 0,
    "1": 1,
    "think_late": 1,
    "think": 1,
    "2": 2,
    "output": 2,
}


def parse_phase_list(phases: str | Sequence[int | str]) -> Tuple[int, ...]:
    """Parse phase specification (e.g. ``'all'``, ``'output'``, ``'early,output'``, ``(0, 2)``)."""
    if isinstance(phases, str):
        raw_s = phases.strip().lower()
        if not raw_s or raw_s == "all":
            return (0, 1, 2)
        tokens: Sequence[int | str] = [tok.strip() for tok in raw_s.split(",") if tok.strip()]
    else:
        tokens = list(phases)
    if not tokens:
        raise ValueError("phases must not be empty")
    out: List[int] = []
    for tok in tokens:
        if isinstance(tok, bool):
            raise ValueError(f"Invalid phase specifier: {tok!r}")
        if isinstance(tok, int):
            if tok not in (0, 1, 2):
                raise ValueError(f"Phase index must be in {{0, 1, 2}}, got {tok}")
            idx = tok
        else:
            key = str(tok).strip().lower()
            if key == "all":
                return (0, 1, 2)
            if key not in _PHASE_NAME_TO_IDX:
                raise ValueError(
                    f"Unknown phase {tok!r}; expected 'all' or subset of early, think_late, output (0, 1, 2)"
                )
            idx = _PHASE_NAME_TO_IDX[key]
        if idx not in out:
            out.append(idx)
    return tuple(sorted(out))


@dataclass(frozen=True)
class ExpertSpec:
    """Specification for appending one new expert into an existing CAST ``.hats`` bundle."""

    name: str
    directions: Dict[int, np.ndarray]
    target_cos: Optional[float | Sequence[float]] = None
    target_proj: Optional[Dict[int, np.ndarray]] = None
    inject_mode: Optional[str] = None
    bind_route: Optional[str] = None
    route_name: Optional[str] = None
    phases: Tuple[int, ...] = (0, 1, 2)
    router_weight: Optional[np.ndarray] = None
    router_bias: float = 0.0
    ttc_n: int = 1
    match_layer_norms: bool = False


def _detect_direction_layout(
    shape: Tuple[int, ...],
    *,
    n_experts: int,
    hc_streams: int,
) -> Tuple[str, int]:
    """Infer ``(layout, hidden_size)`` from an existing ``direction.<l>`` tensor shape."""
    if len(shape) != 2:
        raise ValueError(f"Expected 2D CAST direction tensor, got shape {shape}")
    rows, cols = int(shape[0]), int(shape[1])
    if hc_streams == 1:
        if rows != n_experts:
            raise ValueError(f"direction tensor rows ({rows}) != n_experts ({n_experts}) for hc_streams=1")
        return "single", cols
    if rows == n_experts * hc_streams:
        return "code000", cols
    if rows == n_experts and cols % hc_streams == 0:
        return "flat", cols // hc_streams
    raise ValueError(
        f"Cannot infer direction layout from shape {shape} with n_experts={n_experts}, hc_streams={hc_streams}"
    )


def _detect_router_layout(
    shape: Tuple[int, ...],
    *,
    n_routes: int,
    hc_streams: int,
    hidden_size: int,
) -> str:
    """Infer ``router.w`` layout: ``'mean'`` (R, D), ``'code000'`` (R*hc, D), or ``'flat'`` (R, hc*D)."""
    if shape == (n_routes, hidden_size):
        return "mean"
    if hc_streams > 1 and shape == (n_routes * hc_streams, hidden_size):
        return "code000"
    if hc_streams > 1 and shape == (n_routes, hc_streams * hidden_size):
        return "flat"
    raise ValueError(
        f"Unsupported router.w shape {shape} for n_routes={n_routes}, hc_streams={hc_streams}, D={hidden_size}"
    )


def _reshape_single_expert_dir(
    arr: np.ndarray,
    *,
    hc_streams: int,
    hidden_size: int,
    label: str,
) -> np.ndarray:
    """Normalize one expert's layer direction to contiguous float32 shape ``(hc_streams, hidden_size)``."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Expert direction '{label}' contains non-finite (NaN/Inf) values")
    if hc_streams == 1:
        if a.shape == (hidden_size,):
            return np.ascontiguousarray(a.reshape(1, hidden_size))
        if a.shape == (1, hidden_size):
            return np.ascontiguousarray(a)
        raise ValueError(
            f"Expert direction '{label}' has shape {a.shape}; expected ({hidden_size},) or (1, {hidden_size})"
        )
    if a.shape == (hc_streams, hidden_size):
        return np.ascontiguousarray(a)
    if a.shape == (hc_streams * hidden_size,):
        return np.ascontiguousarray(a.reshape(hc_streams, hidden_size))
    if a.shape == (1, hc_streams * hidden_size):
        return np.ascontiguousarray(a.reshape(hc_streams, hidden_size))
    raise ValueError(
        f"Expert direction '{label}' has shape {a.shape}; expected ({hc_streams}, {hidden_size}) or ({hc_streams * hidden_size},)"
    )


def _reshape_router_row(
    arr: np.ndarray,
    *,
    router_layout: str,
    hc_streams: int,
    hidden_size: int,
    label: str,
) -> np.ndarray:
    """Normalize one route's weight vector to match existing ``router.w`` row shape."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Router weight '{label}' contains non-finite (NaN/Inf) values")
    if router_layout == "mean":
        if a.shape in ((hidden_size,), (1, hidden_size)):
            return np.ascontiguousarray(a.reshape(1, hidden_size))
        raise ValueError(
            f"Router weight '{label}' has shape {a.shape}; expected ({hidden_size},) or (1, {hidden_size})"
        )
    if router_layout == "code000":
        if a.shape in ((hc_streams, hidden_size), (hc_streams * hidden_size,), (1, hc_streams * hidden_size)):
            return np.ascontiguousarray(a.reshape(hc_streams, hidden_size))
        raise ValueError(
            f"Router weight '{label}' has shape {a.shape}; expected ({hc_streams}, {hidden_size}) or ({hc_streams * hidden_size},)"
        )
    # flat: (1, hc * D)
    if a.shape in ((hc_streams, hidden_size), (hc_streams * hidden_size,), (1, hc_streams * hidden_size)):
        return np.ascontiguousarray(a.reshape(1, hc_streams * hidden_size))
    raise ValueError(
        f"Router weight '{label}' has shape {a.shape}; expected ({hc_streams}, {hidden_size}) or ({hc_streams * hidden_size},)"
    )


def load_expert_spec_from_file(
    path: str | Path,
    *,
    name: Optional[str] = None,
    source_expert: Optional[str | int] = None,
    target_cos: Optional[float | Sequence[float]] = None,
    bind_route: Optional[str] = None,
    route_name: Optional[str] = None,
    phases: str | Sequence[int | str] = (0, 1, 2),
    router_weight: Optional[np.ndarray] = None,
    router_bias: Optional[float] = None,
    ttc_n: int = 1,
    match_layer_norms: bool = False,
) -> ExpertSpec:
    """Load one expert's per-layer directions (and optional target_proj/router row) from ``.npz``, ``.hats``, or ``.gguf``."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Expert source file not found: {p}")
    ext = p.suffix.lower()
    norm_phases = parse_phase_list(phases)
    resolved_name = name
    directions: Dict[int, np.ndarray] = {}
    target_proj: Optional[Dict[int, np.ndarray]] = None
    inferred_tcos = target_cos
    inferred_rw = router_weight
    inferred_rb = 0.0 if router_bias is None else float(router_bias)

    if ext == ".npz":
        with np.load(p, allow_pickle=False) as zf:
            tp_map: Dict[int, np.ndarray] = {}
            for key in zf.files:
                if key.startswith("direction."):
                    layer_idx = int(key.split(".", 1)[1])
                    directions[layer_idx] = np.asarray(zf[key], dtype=np.float32)
                elif key.startswith("target_proj."):
                    layer_idx = int(key.split(".", 1)[1])
                    tp_map[layer_idx] = np.asarray(zf[key], dtype=np.float32)
            if tp_map:
                target_proj = tp_map
            if inferred_rw is None and "router.w" in zf.files:
                inferred_rw = np.asarray(zf["router.w"], dtype=np.float32)
            if router_bias is None and "router.bias" in zf.files:
                rb_arr = np.asarray(zf["router.bias"], dtype=np.float32).reshape(-1)
                if rb_arr.size != 1:
                    raise ValueError(f"{p}: router.bias must be scalar, got shape {zf['router.bias'].shape}")
                inferred_rb = float(rb_arr[0])
            if inferred_tcos is None and "target_cos" in zf.files:
                tc_arr = np.asarray(zf["target_cos"], dtype=np.float32).reshape(-1)
                inferred_tcos = float(tc_arr[0]) if tc_arr.size == 1 else [float(x) for x in tc_arr.tolist()]
        if not resolved_name:
            resolved_name = strip_artifact_stem(p.name)

    elif ext == ".hats":
        src = read_hats(p, verify_sha256=True, check_finite=True)
        src_mode = src.manifest.get("mode")
        lr = src.manifest.get("layer_range")
        if not isinstance(lr, list) or len(lr) != 2:
            raise ValueError(f"{p}: source .hats missing valid layer_range")
        s_first, s_last = int(lr[0]), int(lr[1])
        if src_mode in ("add", "project"):
            for l in range(s_first, s_last + 1):
                directions[l] = src.tensors[f"direction.{l}"].data.astype(np.float32)
            if not resolved_name:
                resolved_name = strip_artifact_stem(p.name)
        elif src_mode == "cast":
            scast = src.manifest["cast"]
            s_E = int(scast["n_experts"])
            s_hc = int(src.manifest.get("hc_streams", (src.manifest.get("hats_forge") or {}).get("hc_streams", 1)))
            s_names = list(scast.get("expert_names") or [f"expert_{i}" for i in range(s_E)])
            if source_expert is None:
                if s_E == 1:
                    e_idx = 0
                else:
                    raise ValueError(
                        f"{p}: source CAST .hats has {s_E} experts ({s_names}); specify source_expert to select one"
                    )
            elif isinstance(source_expert, int):
                e_idx = source_expert
            elif source_expert in s_names:
                e_idx = s_names.index(source_expert)
            else:
                try:
                    e_idx = int(source_expert)
                except ValueError as exc:
                    raise ValueError(
                        f"{p}: source_expert {source_expert!r} not found in {s_names}"
                    ) from exc
            if not (0 <= e_idx < s_E):
                raise ValueError(f"{p}: source_expert index {e_idx} out of range [0, {s_E})")
            if not resolved_name:
                resolved_name = s_names[e_idx]
            layout, D_src = _detect_direction_layout(
                src.tensors[f"direction.{s_first}"].shape,
                n_experts=s_E,
                hc_streams=s_hc,
            )
            tp_map = {}
            for l in range(s_first, s_last + 1):
                raw_d = src.tensors[f"direction.{l}"].data.astype(np.float32)
                if layout == "single":
                    directions[l] = raw_d[e_idx].copy()
                elif layout == "code000":
                    directions[l] = raw_d[e_idx * s_hc : (e_idx + 1) * s_hc].copy()
                else:
                    directions[l] = raw_d[e_idx].reshape(s_hc, D_src).copy()
                tkey = f"target_proj.{l}"
                if tkey in src.tensors:
                    tp_map[l] = src.tensors[tkey].data[e_idx].astype(np.float32).copy()
            if tp_map:
                target_proj = tp_map
            if inferred_tcos is None and isinstance(scast.get("expert_target_cos"), list):
                inferred_tcos = copy.deepcopy(scast["expert_target_cos"][e_idx])
        else:
            raise ValueError(f"{p}: unsupported source .hats mode {src_mode!r}")

    elif ext == ".gguf":
        doc = read_gguf(p)
        dir_keys = sorted(
            (int(k.split(".", 1)[1]), k)
            for k in doc.tensors.keys()
            if k.startswith("direction.")
        )
        if not dir_keys:
            raise ValueError(f"{p}: GGUF file contains no direction.<l> tensors")
        per_stream = int(doc.metadata.get("controlvector.per_stream", 0)) == 1
        for l, k in dir_keys:
            arr = doc.tensors[k].data.astype(np.float32)
            if arr.ndim == 1:
                directions[l] = arr.copy()
            elif arr.ndim == 2:
                if source_expert is None:
                    if arr.shape[0] == 1 or per_stream:
                        directions[l] = arr.copy()
                    else:
                        raise ValueError(
                            f"{p}: 2D GGUF tensor '{k}' has shape {arr.shape}; pass source_expert index to select one row"
                        )
                else:
                    idx = int(source_expert)
                    if not (0 <= idx < arr.shape[0]):
                        raise ValueError(f"{p}: source_expert index {idx} out of range [0, {arr.shape[0]})")
                    directions[l] = arr[idx].copy()
            else:
                raise ValueError(f"{p}: unsupported direction tensor ndim={arr.ndim} on '{k}'")
        if not resolved_name:
            resolved_name = strip_artifact_stem(p.name)

    else:
        raise ValueError(f"Unsupported expert file extension '{ext}' (expected .npz, .hats, or .gguf)")

    if not directions:
        raise ValueError(f"{p}: no direction.<l> tensors found")
    if not resolved_name or not str(resolved_name).strip():
        raise ValueError("Expert name must be a non-empty string")

    return ExpertSpec(
        name=str(resolved_name).strip(),
        directions=directions,
        target_cos=inferred_tcos,
        target_proj=target_proj,
        bind_route=bind_route,
        route_name=route_name,
        phases=norm_phases,
        router_weight=inferred_rw,
        router_bias=inferred_rb,
        ttc_n=int(ttc_n),
        match_layer_norms=bool(match_layer_norms),
    )


def add_experts_to_hats(
    base_hats_path: str | Path,
    experts: Sequence[ExpertSpec],
    out_path: Optional[str | Path] = None,
    *,
    artifact_version: Optional[int] = None,
    artifact_semver: Optional[str] = None,
    verify: bool = True,
) -> Path:
    """Append one or more new experts into an existing CAST ``.hats`` bundle without regenerating existing experts.

    Existing expert slices (``0..old_E-1``), untouched router/OOD/token-gate/auto-refusal tensors,
    and all existing tensor dtypes are preserved bit-for-bit. Strictly add-only: refuses to overwrite
    an existing expert or route name and enforces Radiance's ``kCastMaxExperts = 16`` / ``kCastMaxRoutes = 16`` caps.
    """
    if not experts:
        raise ValueError("add_experts_to_hats requires at least one ExpertSpec")

    src_path = Path(base_hats_path)
    bundle = read_hats(src_path, verify_sha256=True, check_finite=True)
    _validate_hats_semantics(bundle)

    if bundle.manifest.get("mode") != "cast":
        raise ValueError(
            f"add-expert requires a base CAST .hats bundle (mode='cast'), got mode={bundle.manifest.get('mode')!r}"
        )

    manifest = copy.deepcopy(bundle.manifest)
    cast = manifest["cast"]
    hf_meta = manifest.get("hats_forge") if isinstance(manifest.get("hats_forge"), dict) else {}
    strict_c0 = bool(hf_meta.get("strict_code000", False))

    first_l, last_l = int(manifest["layer_range"][0]), int(manifest["layer_range"][1])
    layers = list(range(first_l, last_l + 1))
    span = len(layers)

    hc = int(manifest.get("hc_streams", hf_meta.get("hc_streams", 1)))
    if hc < 1:
        raise ValueError(f"Invalid hc_streams={hc} in base .hats manifest")

    E = int(cast["n_experts"])
    R = int(cast["n_routes"])
    max_e = 8 if strict_c0 else HATS_CAST_MAX_EXPERTS
    max_r = 8 if strict_c0 else HATS_CAST_MAX_ROUTES

    dir_layout, D = _detect_direction_layout(
        bundle.tensors[f"direction.{first_l}"].shape,
        n_experts=E,
        hc_streams=hc,
    )
    router_layout = _detect_router_layout(
        bundle.tensors["router.w"].shape,
        n_routes=R,
        hc_streams=hc,
        hidden_size=D,
    )

    # Preserve every tensor's exact original dtype & bytes
    out_tensors: Dict[str, Tuple[np.ndarray, int]] = {
        tname: (rec.data.copy(), rec.dtype) for tname, rec in bundle.tensors.items()
    }

    expert_names: List[str] = list(cast.get("expert_names") or [f"expert_{i}" for i in range(E)])
    if len(expert_names) != E:
        raise ValueError(f"Base manifest expert_names length ({len(expert_names)}) != n_experts ({E})")
    route_names: List[str] = list(cast.get("route_names") or [f"route_{i}" for i in range(R)])
    if len(route_names) != R:
        raise ValueError(f"Base manifest route_names length ({len(route_names)}) != n_routes ({R})")

    route_map: List[List[int]] = [list(map(int, row)) for row in cast["route_map"]]
    router_bias: List[float] = [float(x) for x in cast["router_bias"]]
    has_target_proj_tensors = all(f"target_proj.{l}" in out_tensors for l in layers)
    per_layer_v_norm_meta: Dict[str, float] = (
        hf_meta.get("per_layer_v_norm") if isinstance(hf_meta.get("per_layer_v_norm"), dict) else {}
    )

    added_log: List[Dict[str, Any]] = list(manifest.get("added_experts") or [])

    for spec in experts:
        ename = str(spec.name).strip()
        if not ename:
            raise ValueError("Expert name must be non-empty")
        if ename in expert_names:
            raise ValueError(
                f"Expert '{ename}' already exists in base bundle (add-only insertion refuses overwrites)"
            )
        if E + 1 > max_e:
            raise ValueError(
                f"Cannot append expert '{ename}': n_experts would become {E + 1}, exceeding max {max_e}"
            )
        if spec.bind_route is not None and spec.route_name is not None:
            raise ValueError(
                f"Expert '{ename}': bind_route ({spec.bind_route!r}) and route_name ({spec.route_name!r}) are mutually exclusive"
            )

        norm_phases = parse_phase_list(spec.phases)

        # Validate all layers upfront before mutating tensors
        missing_layers = [l for l in layers if l not in spec.directions]
        if missing_layers:
            raise ValueError(
                f"Expert '{ename}' missing direction tensors for base layer_range [{first_l}, {last_l}]: {missing_layers}"
            )

        # Validate route action upfront before mutating state
        if spec.bind_route is not None:
            if spec.bind_route not in route_names:
                raise ValueError(
                    f"Expert '{ename}': bind_route {spec.bind_route!r} not found in existing routes {route_names}"
                )
        if spec.route_name is not None:
            rname = str(spec.route_name).strip()
            if not rname:
                raise ValueError(f"Expert '{ename}': route_name must be non-empty")
            if rname in route_names:
                raise ValueError(
                    f"Route '{rname}' already exists in base bundle (add-only insertion refuses overwrites)"
                )
            if R + 1 > max_r:
                raise ValueError(
                    f"Cannot append route '{rname}': n_routes would become {R + 1}, exceeding max {max_r}"
                )
            if spec.router_weight is None:
                raise ValueError(f"Adding new route '{rname}' requires router_weight")
            if not np.isfinite(float(spec.router_bias)):
                raise ValueError(f"Route '{rname}' router_bias must be finite, got {spec.router_bias!r}")
            if not (1 <= int(spec.ttc_n) <= 16):
                raise ValueError(f"Route '{rname}' ttc_n must be in [1, 16], got {spec.ttc_n}")

        # Prepare per-layer directions and append to direction.<l>
        for l in layers:
            d_hc = _reshape_single_expert_dir(
                spec.directions[l],
                hc_streams=hc,
                hidden_size=D,
                label=f"{ename}.direction.{l}",
            )  # (hc, D) float32

            cur_arr, cur_dtype = out_tensors[f"direction.{l}"]
            if cur_dtype != HATS_DTYPE_F32:
                raise ValueError(f"Base direction.{l} must be F32 for add-expert, got {HATS_DTYPE_NAMES.get(cur_dtype)}")

            if spec.match_layer_norms:
                if str(l) in per_layer_v_norm_meta:
                    target_norm = float(per_layer_v_norm_meta[str(l)])
                else:
                    if dir_layout == "flat":
                        cur_view = cur_arr.reshape(E, hc, D)
                    elif dir_layout == "code000":
                        cur_view = cur_arr.reshape(E, hc, D)
                    else:
                        cur_view = cur_arr.reshape(E, 1, D)
                    target_norm = float(np.median(np.linalg.norm(cur_view.astype(np.float64), axis=-1)))
                norms = np.linalg.norm(d_hc.astype(np.float64), axis=-1, keepdims=True)
                if np.any(norms <= 1e-12):
                    raise ValueError(
                        f"Expert '{ename}' direction.{l} has zero-norm stream; cannot apply match_layer_norms"
                    )
                d_hc = (d_hc.astype(np.float64) * (target_norm / norms)).astype(np.float32)

            if dir_layout == "single":
                append_block = d_hc  # (1, D)
            elif dir_layout == "code000":
                append_block = d_hc  # (hc, D)
            else:
                append_block = d_hc.reshape(1, hc * D)

            new_dir = np.ascontiguousarray(np.concatenate([cur_arr, append_block], axis=0), dtype=np.float32)
            out_tensors[f"direction.{l}"] = (new_dir, cur_dtype)

            if has_target_proj_tensors:
                tp_arr, tp_dtype = out_tensors[f"target_proj.{l}"]
                if spec.target_proj is not None and l in spec.target_proj:
                    tp_row = np.asarray(spec.target_proj[l], dtype=np.float32).reshape(1, hc)
                elif spec.target_cos is not None:
                    if isinstance(spec.target_cos, (int, float)):
                        tc_l = float(spec.target_cos)
                    else:
                        tc_list = [float(x) for x in spec.target_cos]
                        tc_l = tc_list[0] if len(tc_list) == 1 else tc_list[l - first_l]
                    tp_row = np.full((1, hc), tc_l, dtype=np.float32)
                else:
                    tp_row = np.median(tp_arr.astype(np.float64), axis=0, keepdims=True).astype(np.float32)
                if not np.all(np.isfinite(tp_row)):
                    raise ValueError(f"Non-finite target_proj.{l} for expert '{ename}'")
                out_tensors[f"target_proj.{l}"] = (
                    np.ascontiguousarray(np.concatenate([tp_arr, tp_row], axis=0), dtype=np.float32),
                    tp_dtype,
                )

        # Update manifest per-expert metadata
        new_e_idx = E
        expert_names.append(ename)
        E += 1
        cast["n_experts"] = E
        cast["expert_names"] = list(expert_names)

        if "expert_target_cos" in cast and cast["expert_target_cos"] is not None:
            etc = list(cast["expert_target_cos"])
            uses_per_layer = bool(etc and isinstance(etc[0], list))
            if spec.target_cos is None:
                if uses_per_layer:
                    flat_vals = [float(v) for row in etc for v in (row if isinstance(row, list) else [row])]
                    default_tc = round(float(np.mean(flat_vals)) if flat_vals else 0.18, 6)
                    new_entry: Any = [default_tc] * span
                else:
                    flat_vals = [float(v) for v in etc]
                    new_entry = round(float(np.mean(flat_vals)) if flat_vals else 0.18, 6)
            elif isinstance(spec.target_cos, (int, float)):
                v = float(spec.target_cos)
                if not np.isfinite(v) or not (0.0 < v < 1.0):
                    raise ValueError(f"Expert '{ename}' target_cos must be in (0, 1), got {v}")
                new_entry = [round(v, 6)] * span if uses_per_layer else round(v, 6)
            else:
                vals = [float(x) for x in spec.target_cos]
                if len(vals) not in (1, span):
                    raise ValueError(
                        f"Expert '{ename}' target_cos length {len(vals)} must be 1 or span={span}"
                    )
                if any((not np.isfinite(v) or not (0.0 < v < 1.0)) for v in vals):
                    raise ValueError(f"Expert '{ename}' target_cos values must be in (0, 1): {vals}")
                if uses_per_layer:
                    new_entry = [round(vals[0], 6)] * span if len(vals) == 1 else [round(v, 6) for v in vals]
                else:
                    new_entry = round(vals[0], 6) if len(vals) == 1 else [round(v, 6) for v in vals]
            etc.append(new_entry)
            cast["expert_target_cos"] = etc

        if "expert_target_proj" in cast and isinstance(cast["expert_target_proj"], list):
            etp = list(cast["expert_target_proj"])
            uses_per_layer = bool(etp and isinstance(etp[0], list))
            val_scalar = float(spec.target_cos) if isinstance(spec.target_cos, (int, float)) else 0.18
            etp.append([round(val_scalar, 6)] * span if uses_per_layer else round(val_scalar, 6))
            cast["expert_target_proj"] = etp

        if isinstance(cast.get("target_proj"), list):
            tp_list = list(cast["target_proj"])
            val_scalar = float(spec.target_cos) if isinstance(spec.target_cos, (int, float)) else (
                float(np.mean(tp_list)) if tp_list else 0.18
            )
            tp_list.append(round(val_scalar, 6))
            cast["target_proj"] = tp_list

        if isinstance(cast.get("expert_inject_mode"), list):
            eim = list(cast["expert_inject_mode"])
            eim.append(spec.inject_mode or str(cast.get("inject_mode", "clamped_norm_preserving")))
            cast["expert_inject_mode"] = eim

        # Optional route binding or new route append
        route_action: Dict[str, Any] = {"type": "expert_only"}
        if spec.bind_route is not None:
            r_idx = route_names.index(spec.bind_route)
            for p_idx in norm_phases:
                route_map[r_idx][p_idx] = new_e_idx
            route_action = {
                "type": "bind_route",
                "route_name": spec.bind_route,
                "route_index": r_idx,
                "phases": list(norm_phases),
            }
        elif spec.route_name is not None:
            rname = str(spec.route_name).strip()
            rw_cur, rw_dtype = out_tensors["router.w"]
            if rw_dtype != HATS_DTYPE_F32:
                raise ValueError(f"Base router.w must be F32 to add a route, got {HATS_DTYPE_NAMES.get(rw_dtype)}")
            assert spec.router_weight is not None
            rw_row = _reshape_router_row(
                spec.router_weight,
                router_layout=router_layout,
                hc_streams=hc,
                hidden_size=D,
                label=f"{rname}.router.w",
            )
            out_tensors["router.w"] = (
                np.ascontiguousarray(np.concatenate([rw_cur, rw_row], axis=0), dtype=np.float32),
                rw_dtype,
            )
            router_bias.append(round(float(spec.router_bias), 6))
            route_names.append(rname)
            new_rmap_row = [new_e_idx if p in norm_phases else -1 for p in (0, 1, 2)]
            route_map.append(new_rmap_row)
            if isinstance(cast.get("ttc_route_n"), list):
                cast["ttc_route_n"] = list(cast["ttc_route_n"]) + [int(spec.ttc_n)]
            new_r_idx = R
            R += 1
            cast["n_routes"] = R
            cast["route_names"] = list(route_names)
            cast["router_bias"] = list(router_bias)
            route_action = {
                "type": "add_route",
                "route_name": rname,
                "route_index": new_r_idx,
                "phases": list(norm_phases),
                "ttc_n": int(spec.ttc_n),
            }

        cast["route_map"] = route_map
        added_log.append(
            {
                "name": ename,
                "expert_index": new_e_idx,
                "base_artifact_version": bundle.header.artifact_version,
                "base_sha256": bundle.footer.sha256_hex,
                "match_layer_norms": bool(spec.match_layer_norms),
                "route_action": route_action,
            }
        )

    manifest["added_experts"] = added_log

    target_ver = (
        int(artifact_version) if artifact_version is not None else int(bundle.header.artifact_version) + 1
    )
    if target_ver < 1 or target_ver > 0xFFFFFFFF:
        raise ValueError(f"artifact_version must be in [1, 2^32-1], got {target_ver}")

    if out_path is None:
        target = bump_version_filename(src_path, new_version=target_ver, default_ext=".hats")
    else:
        target = Path(out_path)
        if target.is_dir():
            target = target / canonical_hats_filename(src_path.name, version=target_ver)

    written = write_hats(
        target,
        manifest,
        out_tensors,
        artifact_version=target_ver,
        artifact_semver=artifact_semver,
    )
    if verify:
        verify_hats(
            written,
            expected_artifact_version=target_ver,
            check_filename_version=(out_path is None),
        )
    return written


def add_expert_to_hats(
    base_hats_path: str | Path,
    expert: ExpertSpec,
    out_path: Optional[str | Path] = None,
    *,
    artifact_version: Optional[int] = None,
    artifact_semver: Optional[str] = None,
    verify: bool = True,
) -> Path:
    """Append a single new expert into an existing CAST ``.hats`` bundle (add-only)."""
    return add_experts_to_hats(
        base_hats_path,
        [expert],
        out_path=out_path,
        artifact_version=artifact_version,
        artifact_semver=artifact_semver,
        verify=verify,
    )
