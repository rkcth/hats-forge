"""Radiance Omni ``.omni`` v1.0 single-file, 4 KiB-aligned, footer-indexed container codec.

File layout:
    Offset 0x0000               [64 B]      OmniHeader (magic = b"OMNI\\x00\\x00\\x00\\x01", CRC32)
    Offset 0x0040 .. 0x0FFF     [4,032 B]   Zero padding to 4,096 B
    Offset 0x1000 (4 KiB)       [W B]       WEIGHTS section (e.g. verbatim .rad container)
    Offset ...    (4 KiB)       [Tok B]     Optional TOKENIZER section
    Offset ...    (4 KiB)       [Drf B]     Optional DRAFTER section
    Offset ...    (4 KiB)       [Cfg B]     Optional CONFIG section
    Offset ...    (4 KiB)       [H B]       Zero or more HATS sections (BYTE-IDENTICAL to .hats!)
    Offset ...    (4 KiB)       [M B]       MANIFEST JSON (includes hardware & hardware.profiles[])
    Offset dir    (4 KiB)       [S * 128 B] OmniSectionEntry[section_count]
    Offset EOF-64               [64 B]      OmniFooter (magic = b"OMNIFTR\\x01" + Merkle SHA-256)

Pure Python + NumPy (zero extra deps). Streams large weights in 4 MiB chunks, and
performs O(MB) append-only ``.hats`` swaps without touching weight bytes at offset 4096.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from hats_forge.hats_format import (
    align_up,
    bump_version_filename,
    canonical_hats_filename,
    parse_versioned_filename,
    read_hats_bytes,
    strip_artifact_stem,
    verify_hats_bytes,
)

# ---- Wire format constants ----
OMNI_MAGIC = b"OMNI\x00\x00\x00\x01"
OMNI_FOOTER_MAGIC = b"OMNIFTR\x01"
OMNI_FORMAT_MAJOR = 1
OMNI_FORMAT_MINOR = 0
OMNI_FORMAT_VERSION = f"{OMNI_FORMAT_MAJOR}.{OMNI_FORMAT_MINOR}"
OMNI_SECTION_ALIGN = 4096
OMNI_ALIGN_2M = 2 * 1024 * 1024
_STREAM_CHUNK = 4 * 1024 * 1024  # 4 MiB streaming I/O buffer
_RAD_MAGIC = b"RAD1"

OMNI_HEADER_STRUCT = struct.Struct("<8sHHIIIQQQQII")
OMNI_SECTION_STRUCT = struct.Struct("<II48sIIQQQQ32s")
OMNI_FOOTER_STRUCT = struct.Struct("<8sHHIQII32s")

OMNI_HEADER_SIZE = OMNI_HEADER_STRUCT.size  # 64
OMNI_SECTION_SIZE = OMNI_SECTION_STRUCT.size  # 128
OMNI_FOOTER_SIZE = OMNI_FOOTER_STRUCT.size  # 64

assert OMNI_HEADER_SIZE == 64
assert OMNI_SECTION_SIZE == 128
assert OMNI_FOOTER_SIZE == 64

# ---- Header flags ----
OMNI_FLAG_HAS_WEIGHTS = 1 << 0
OMNI_FLAG_HAS_TOKENIZER = 1 << 1
OMNI_FLAG_HAS_DRAFTER = 1 << 2
OMNI_FLAG_HAS_HATS = 1 << 3
OMNI_FLAG_FOOTER_ONLY = 1 << 4

# ---- Section type enum ----
OMNI_SEC_WEIGHTS = 1
OMNI_SEC_TOKENIZER = 2
OMNI_SEC_DRAFTER = 3
OMNI_SEC_HATS = 4
OMNI_SEC_MANIFEST = 5
OMNI_SEC_CONFIG = 6
OMNI_SEC_CUSTOM = 7

OMNI_SECTION_TYPE_NAMES: Dict[int, str] = {
    OMNI_SEC_WEIGHTS: "weights",
    OMNI_SEC_TOKENIZER: "tokenizer",
    OMNI_SEC_DRAFTER: "drafter",
    OMNI_SEC_HATS: "hats",
    OMNI_SEC_MANIFEST: "manifest",
    OMNI_SEC_CONFIG: "config",
    OMNI_SEC_CUSTOM: "custom",
}

# ---- Section flags ----
OMNI_SEC_FLAG_DEFAULT = 1 << 0
OMNI_SEC_FLAG_RAD_CONTAINER = 1 << 1
OMNI_SEC_FLAG_TOMBSTONE = 1 << 2


def canonical_omni_filename(stem: str, version: int = 1) -> str:
    """Build canonical ``<stem>-v<N>.omni`` filename (monotonic integer ``version >= 1``)."""
    ver = int(version)
    if ver < 1 or ver > 0xFFFFFFFF:
        raise ValueError(f"artifact_version must be in [1, 2^32-1], got {version}")
    clean = strip_artifact_stem(stem)
    return f"{clean}-v{ver}.omni"


@dataclass(frozen=True)
class OmniHeader:
    """Parsed 64-byte ``.omni`` preamble header."""

    format_major: int
    format_minor: int
    artifact_version: int
    flags: int
    section_align: int
    created_epoch: int
    weights_offset: int
    weights_size: int
    latest_footer_offset: int
    header_crc32: int

    @property
    def format_version(self) -> str:
        return f"{self.format_major}.{self.format_minor}"


@dataclass(frozen=True)
class OmniSectionEntry:
    """Parsed 128-byte ``.omni`` section directory entry."""

    section_type: int
    flags: int
    name: str
    section_artifact_version: int
    offset: int
    size: int
    padded_size: int
    generation: int
    sha256: bytes

    @property
    def type_name(self) -> str:
        return OMNI_SECTION_TYPE_NAMES.get(self.section_type, f"unknown({self.section_type})")

    @property
    def is_default(self) -> bool:
        return bool(self.flags & OMNI_SEC_FLAG_DEFAULT)

    @property
    def is_rad_container(self) -> bool:
        return bool(self.flags & OMNI_SEC_FLAG_RAD_CONTAINER)

    @property
    def sha256_hex(self) -> str:
        return self.sha256.hex()

    def with_flags(self, new_flags: int) -> "OmniSectionEntry":
        return OmniSectionEntry(
            section_type=self.section_type,
            flags=int(new_flags),
            name=self.name,
            section_artifact_version=self.section_artifact_version,
            offset=self.offset,
            size=self.size,
            padded_size=self.padded_size,
            generation=self.generation,
            sha256=self.sha256,
        )


@dataclass(frozen=True)
class OmniFooter:
    """Parsed 64-byte ``.omni`` Merkle-rooted footer."""

    format_major: int
    format_minor: int
    artifact_version: int
    directory_offset: int
    directory_size: int
    section_count: int
    directory_sha256: bytes

    @property
    def format_version(self) -> str:
        return f"{self.format_major}.{self.format_minor}"

    @property
    def sha256_hex(self) -> str:
        return self.directory_sha256.hex()


@dataclass(frozen=True)
class OmniIndex:
    """Lightweight parsed index of an ``.omni`` file (zero weight bytes read)."""

    path: Path
    file_size: int
    header: OmniHeader
    footer: OmniFooter
    sections: Tuple[OmniSectionEntry, ...]
    manifest: Dict[str, Any]

    def find_section(self, section_type: int, name: Optional[str] = None) -> Optional[OmniSectionEntry]:
        for sec in self.sections:
            if sec.section_type == section_type and (name is None or sec.name == name):
                return sec
        return None

    def hats_sections(self) -> List[OmniSectionEntry]:
        return [sec for sec in self.sections if sec.section_type == OMNI_SEC_HATS]

    def default_hats_section(self) -> Optional[OmniSectionEntry]:
        for sec in self.sections:
            if sec.section_type == OMNI_SEC_HATS and sec.is_default:
                return sec
        return None


def _pack_header(
    *,
    artifact_version: int,
    flags: int,
    section_align: int,
    created_epoch: int,
    weights_offset: int,
    weights_size: int,
    latest_footer_offset: int,
) -> bytes:
    prefix = struct.pack(
        "<8sHHIIIQQQQ",
        OMNI_MAGIC,
        OMNI_FORMAT_MAJOR,
        OMNI_FORMAT_MINOR,
        int(artifact_version),
        int(flags),
        int(section_align),
        int(created_epoch),
        int(weights_offset),
        int(weights_size),
        int(latest_footer_offset),
    )
    crc = zlib.crc32(prefix) & 0xFFFFFFFF
    return prefix + struct.pack("<II", crc, 0)


def _pack_section(entry: OmniSectionEntry) -> bytes:
    name_bytes = entry.name.encode("utf-8")
    if not name_bytes or len(name_bytes) > 47 or b"\x00" in name_bytes:
        raise ValueError(f"Invalid OMNI section name {entry.name!r} (must be 1..47 UTF-8 bytes without NUL)")
    if len(entry.sha256) != 32:
        raise ValueError(f"Section '{entry.name}' sha256 must be 32 bytes")
    return OMNI_SECTION_STRUCT.pack(
        int(entry.section_type),
        int(entry.flags),
        name_bytes.ljust(48, b"\x00"),
        int(entry.section_artifact_version),
        0,
        int(entry.offset),
        int(entry.size),
        int(entry.padded_size),
        int(entry.generation),
        entry.sha256,
    )


def _pack_footer(
    *,
    artifact_version: int,
    directory_offset: int,
    directory_bytes: bytes,
    section_count: int,
) -> bytes:
    prefix = struct.pack(
        "<8sHHIQII",
        OMNI_FOOTER_MAGIC,
        OMNI_FORMAT_MAJOR,
        OMNI_FORMAT_MINOR,
        int(artifact_version),
        int(directory_offset),
        len(directory_bytes),
        int(section_count),
    )
    digest = hashlib.sha256(prefix + directory_bytes).digest()
    return prefix + digest


def _compute_header_flags(sections: Sequence[OmniSectionEntry]) -> int:
    flags = 0
    for sec in sections:
        if sec.section_type == OMNI_SEC_WEIGHTS:
            flags |= OMNI_FLAG_HAS_WEIGHTS
        elif sec.section_type == OMNI_SEC_TOKENIZER:
            flags |= OMNI_FLAG_HAS_TOKENIZER
        elif sec.section_type == OMNI_SEC_DRAFTER:
            flags |= OMNI_FLAG_HAS_DRAFTER
        elif sec.section_type == OMNI_SEC_HATS:
            flags |= OMNI_FLAG_HAS_HATS
    return flags


def _write_zero_pad(f: Any, cur_pos: int, target_pos: int) -> int:
    pad = target_pos - cur_pos
    if pad < 0:
        raise ValueError(f"Negative padding requested ({cur_pos} -> {target_pos})")
    if pad > 0:
        zeros = b"\x00" * min(pad, 65536)
        rem = pad
        while rem > 0:
            n = min(rem, len(zeros))
            f.write(zeros[:n])
            rem -= n
    return target_pos


def _stream_file_section(
    dst: Any,
    src_path: Path,
    *,
    section_type: int,
    name: str,
    flags: int,
    section_artifact_version: int,
    generation: int,
    align: int = OMNI_SECTION_ALIGN,
    start_align: Optional[int] = None,
) -> Tuple[OmniSectionEntry, int]:
    """Stream ``src_path`` into ``dst`` at aligned offset while hashing SHA-256 on the fly."""
    cur = dst.tell()
    eff_start_align = start_align or align
    sec_off = align_up(cur, eff_start_align)
    _write_zero_pad(dst, cur, sec_off)

    h = hashlib.sha256()
    total = 0
    first4 = b""
    with src_path.open("rb") as src:
        while True:
            chunk = src.read(_STREAM_CHUNK)
            if not chunk:
                break
            if len(first4) < 4:
                first4 += chunk[: 4 - len(first4)]
            h.update(chunk)
            dst.write(chunk)
            total += len(chunk)

    eff_flags = int(flags)
    if first4 == _RAD_MAGIC:
        eff_flags |= OMNI_SEC_FLAG_RAD_CONTAINER

    padded = align_up(total, align)
    end_off = _write_zero_pad(dst, sec_off + total, sec_off + padded)
    entry = OmniSectionEntry(
        section_type=section_type,
        flags=eff_flags,
        name=name,
        section_artifact_version=int(section_artifact_version),
        offset=sec_off,
        size=total,
        padded_size=padded,
        generation=int(generation),
        sha256=h.digest(),
    )
    return entry, end_off


def _write_bytes_section(
    dst: Any,
    payload: bytes,
    *,
    section_type: int,
    name: str,
    flags: int,
    section_artifact_version: int,
    generation: int,
    align: int = OMNI_SECTION_ALIGN,
) -> Tuple[OmniSectionEntry, int]:
    cur = dst.tell()
    sec_off = align_up(cur, align)
    _write_zero_pad(dst, cur, sec_off)

    dst.write(payload)
    total = len(payload)
    padded = align_up(total, align)
    end_off = _write_zero_pad(dst, sec_off + total, sec_off + padded)
    eff_flags = int(flags)
    if payload[:4] == _RAD_MAGIC:
        eff_flags |= OMNI_SEC_FLAG_RAD_CONTAINER

    entry = OmniSectionEntry(
        section_type=section_type,
        flags=eff_flags,
        name=name,
        section_artifact_version=int(section_artifact_version),
        offset=sec_off,
        size=total,
        padded_size=padded,
        generation=int(generation),
        sha256=hashlib.sha256(payload).digest(),
    )
    return entry, end_off


def _normalize_hardware_block(hardware: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate and normalize the optional ``hardware`` block (including ``profiles[]``)."""
    if hardware is None:
        return None
    if not isinstance(hardware, Mapping):
        raise TypeError("hardware must be a mapping")
    hw: Dict[str, Any] = copy.deepcopy(dict(hardware))
    for num_key in ("min_vram_gb", "min_system_ram_gb"):
        if num_key in hw and hw[num_key] is not None:
            val = float(hw[num_key])
            if val < 0.0:
                raise ValueError(f"hardware.{num_key} must be >= 0, got {val}")
            hw[num_key] = round(val, 2)
    if "profiles" in hw and hw["profiles"] is not None:
        if not isinstance(hw["profiles"], list):
            raise ValueError("hardware.profiles must be a list of hardware profile objects")
        norm_profiles: List[Dict[str, Any]] = []
        for idx, prof in enumerate(hw["profiles"]):
            if not isinstance(prof, Mapping):
                raise ValueError(f"hardware.profiles[{idx}] must be an object")
            p = dict(prof)
            for req in ("name", "min_vram_gb", "min_system_ram_gb", "mode"):
                if req not in p:
                    raise ValueError(f"hardware.profiles[{idx}] missing required key '{req}'")
            p["min_vram_gb"] = round(float(p["min_vram_gb"]), 2)
            p["min_system_ram_gb"] = round(float(p["min_system_ram_gb"]), 2)
            if p["min_vram_gb"] < 0.0 or p["min_system_ram_gb"] < 0.0:
                raise ValueError(f"hardware.profiles[{idx}] has negative memory requirement")
            norm_profiles.append(p)
        hw["profiles"] = norm_profiles
    return hw


def _hats_profile_meta(hats_bytes: bytes, *, generation: int) -> Tuple[int, Dict[str, Any]]:
    """Validate embedded ``.hats`` bytes and return ``(hats_artifact_version, profile_summary)``."""
    summary = verify_hats_bytes(hats_bytes)
    bundle = read_hats_bytes(hats_bytes, verify_sha256=False, check_finite=False)
    return bundle.header.artifact_version, {
        "artifact_version": bundle.header.artifact_version,
        "artifact_semver": bundle.manifest.get("artifact_semver"),
        "format_version": bundle.header.format_version,
        "mode": summary.get("mode"),
        "model_hint": summary.get("model_hint"),
        "layer_range": summary.get("layer_range"),
        "n_routes": summary.get("n_routes"),
        "n_experts": summary.get("n_experts"),
        "content_sha256": summary.get("content_sha256"),
        "generation": int(generation),
    }


def pack_omni(
    out_path: str | Path,
    *,
    weights_path: Optional[str | Path] = None,
    tokenizer_path: Optional[str | Path] = None,
    drafter_path: Optional[str | Path] = None,
    config_path: Optional[str | Path] = None,
    hats_bundles: Optional[Mapping[str, str | Path | bytes]] = None,
    default_hats: Optional[str] = None,
    model_id: Optional[str] = None,
    arch_hint: Optional[str] = None,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = None,
    hardware: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    align_weights_2m: bool = False,
    created_epoch: int = 0,
    verify: bool = True,
) -> Path:
    """Stream-pack model weights + optional tokenizer/drafter/config + ``.hats`` bundles into ``.omni`` v1.0.

    Zero re-quantization: ``weights_path`` (e.g. a ``.rad`` container or raw model blob)
    is streamed in 4 MiB chunks straight to offset 4,096 (or 2 MiB if ``align_weights_2m``),
    and every ``.hats`` bundle is embedded byte-for-byte verbatim at a 4 KiB-aligned offset.
    """
    ver = int(artifact_version)
    if ver < 1 or ver > 0xFFFFFFFF:
        raise ValueError(f"artifact_version must be in [1, 2^32-1], got {artifact_version}")

    target = Path(out_path)
    if target.is_dir():
        stem = model_id or (weights_path and Path(weights_path).name) or "model"
        target = target / canonical_omni_filename(str(stem), version=ver)
    target.parent.mkdir(parents=True, exist_ok=True)

    hats_map: Dict[str, bytes] = {}
    if hats_bundles:
        for prof_name, src in hats_bundles.items():
            if not prof_name or len(prof_name.encode("utf-8")) > 47:
                raise ValueError(f"Invalid HATS profile name: {prof_name!r}")
            if isinstance(src, (bytes, bytearray, memoryview)):
                raw_hats = bytes(src)
            else:
                hp = Path(src)
                if not hp.is_file():
                    raise ValueError(f"HATS bundle file not found: {hp}")
                raw_hats = hp.read_bytes()
            # Fail-closed validation before writing anything
            verify_hats_bytes(raw_hats)
            hats_map[prof_name] = raw_hats

    resolved_default: Optional[str] = default_hats
    if resolved_default is not None:
        if resolved_default not in hats_map:
            raise ValueError(
                f"default_hats={resolved_default!r} not found in hats_bundles {sorted(hats_map.keys())}"
            )
    elif len(hats_map) > 0:
        resolved_default = "auto" if "auto" in hats_map else next(iter(hats_map.keys()))

    norm_hw = _normalize_hardware_block(hardware)

    sections: List[OmniSectionEntry] = []
    weights_offset = 0
    weights_size = 0
    hats_profiles_manifest: Dict[str, Any] = {}

    with target.open("wb") as f:
        # Reserve 4,096-byte preamble region (64-byte header written last)
        f.write(b"\x00" * OMNI_SECTION_ALIGN)

        # 1. Primary WEIGHTS section at exact offset 4,096 (or 2 MiB)
        if weights_path is not None:
            wp = Path(weights_path)
            if not wp.is_file():
                raise ValueError(f"Weights file not found: {wp}")
            w_entry, _ = _stream_file_section(
                f,
                wp,
                section_type=OMNI_SEC_WEIGHTS,
                name="weights",
                flags=OMNI_SEC_FLAG_DEFAULT,
                section_artifact_version=ver,
                generation=ver,
                align=OMNI_SECTION_ALIGN,
                start_align=OMNI_ALIGN_2M if align_weights_2m else OMNI_SECTION_ALIGN,
            )
            sections.append(w_entry)
            weights_offset = w_entry.offset
            weights_size = w_entry.size

        # 2. Optional TOKENIZER section
        if tokenizer_path is not None:
            tp = Path(tokenizer_path)
            if not tp.is_file():
                raise ValueError(f"Tokenizer file not found: {tp}")
            t_entry, _ = _stream_file_section(
                f,
                tp,
                section_type=OMNI_SEC_TOKENIZER,
                name="tokenizer",
                flags=0,
                section_artifact_version=ver,
                generation=ver,
            )
            sections.append(t_entry)

        # 3. Optional DRAFTER section
        if drafter_path is not None:
            dp = Path(drafter_path)
            if not dp.is_file():
                raise ValueError(f"Drafter file not found: {dp}")
            d_entry, _ = _stream_file_section(
                f,
                dp,
                section_type=OMNI_SEC_DRAFTER,
                name="drafter",
                flags=0,
                section_artifact_version=ver,
                generation=ver,
            )
            sections.append(d_entry)

        # 4. Optional CONFIG section
        if config_path is not None:
            cp = Path(config_path)
            if not cp.is_file():
                raise ValueError(f"Config file not found: {cp}")
            c_entry, _ = _stream_file_section(
                f,
                cp,
                section_type=OMNI_SEC_CONFIG,
                name="config",
                flags=0,
                section_artifact_version=ver,
                generation=ver,
            )
            sections.append(c_entry)

        # 5. Zero or more byte-identical HATS sections
        for prof_name, raw_hats in hats_map.items():
            h_ver, h_meta = _hats_profile_meta(raw_hats, generation=ver)
            sec_flags = OMNI_SEC_FLAG_DEFAULT if prof_name == resolved_default else 0
            h_entry, _ = _write_bytes_section(
                f,
                raw_hats,
                section_type=OMNI_SEC_HATS,
                name=prof_name,
                flags=sec_flags,
                section_artifact_version=h_ver,
                generation=ver,
            )
            sections.append(h_entry)
            hats_profiles_manifest[prof_name] = h_meta

        # 6. MANIFEST JSON section
        manifest: Dict[str, Any] = {
            "format": "omni",
            "format_version": OMNI_FORMAT_VERSION,
            "artifact_version": ver,
            "model_id": model_id or strip_artifact_stem(target.name),
            "arch_hint": arch_hint,
            "default_hats": resolved_default,
            "hats_profiles": hats_profiles_manifest,
            "history": [
                {
                    "artifact_version": ver,
                    "action": "pack",
                    "profiles": sorted(hats_map.keys()),
                }
            ],
        }
        if artifact_semver is not None:
            manifest["artifact_semver"] = str(artifact_semver)
        if norm_hw is not None:
            manifest["hardware"] = norm_hw
        if metadata:
            manifest["metadata"] = copy.deepcopy(dict(metadata))

        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        m_entry, _ = _write_bytes_section(
            f,
            manifest_bytes,
            section_type=OMNI_SEC_MANIFEST,
            name="manifest",
            flags=0,
            section_artifact_version=ver,
            generation=ver,
        )
        sections.append(m_entry)

        # 7. Active Section Directory (4 KiB aligned)
        dir_off = align_up(f.tell(), OMNI_SECTION_ALIGN)
        _write_zero_pad(f, f.tell(), dir_off)
        dir_bytes = b"".join(_pack_section(sec) for sec in sections)
        f.write(dir_bytes)

        # 8. 64-byte Merkle-rooted OmniFooter at EOF
        footer_off = f.tell()
        footer_bytes = _pack_footer(
            artifact_version=ver,
            directory_offset=dir_off,
            directory_bytes=dir_bytes,
            section_count=len(sections),
        )
        f.write(footer_bytes)
        f.flush()

        # 9. Write 64-byte OmniHeader at offset 0
        hdr_bytes = _pack_header(
            artifact_version=ver,
            flags=_compute_header_flags(sections),
            section_align=OMNI_SECTION_ALIGN,
            created_epoch=int(created_epoch),
            weights_offset=weights_offset,
            weights_size=weights_size,
            latest_footer_offset=footer_off,
        )
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
        os.fsync(f.fileno())

    if verify:
        verify_omni(target, verify_weights=False, verify_hats_sections=True)
    return target


def read_omni_index(path: str | Path, *, verify_directory_hash: bool = True) -> OmniIndex:
    """Read and validate the header, footer, section directory, and JSON manifest (O(KB) I/O)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"OMNI file not found: {p}")
    file_size = p.stat().st_size
    if file_size < OMNI_SECTION_ALIGN + OMNI_FOOTER_SIZE:
        raise ValueError(f"OMNI file '{p}' too small ({file_size} bytes)")

    with p.open("rb") as f:
        hdr_raw = f.read(OMNI_HEADER_SIZE)
        (
            magic,
            h_major,
            h_minor,
            h_art_ver,
            h_flags,
            sec_align,
            created_epoch,
            w_off,
            w_size,
            latest_footer_off,
            h_crc,
            _h_res,
        ) = OMNI_HEADER_STRUCT.unpack(hdr_raw)

        if magic != OMNI_MAGIC:
            raise ValueError(f"{p}: invalid OMNI header magic {magic!r}")
        if h_major != OMNI_FORMAT_MAJOR:
            raise ValueError(f"{p}: unsupported OMNI header format_major {h_major}")
        if h_art_ver < 1:
            raise ValueError(f"{p}: invalid OMNI header artifact_version {h_art_ver}")
        if sec_align < OMNI_SECTION_ALIGN or (sec_align & (sec_align - 1)) != 0:
            raise ValueError(f"{p}: invalid OMNI section_align {sec_align}")
        expected_crc = zlib.crc32(hdr_raw[:56]) & 0xFFFFFFFF
        if h_crc != expected_crc:
            raise ValueError(f"{p}: OMNI header CRC32 mismatch (stored={h_crc:#010x}, actual={expected_crc:#010x})")

        footer_off = file_size - OMNI_FOOTER_SIZE
        f.seek(footer_off)
        ftr_raw = f.read(OMNI_FOOTER_SIZE)
        f_magic, f_major, f_minor, f_art_ver, dir_off, dir_size, sec_count, dir_sha = (
            OMNI_FOOTER_STRUCT.unpack(ftr_raw)
        )
        if f_magic != OMNI_FOOTER_MAGIC:
            raise ValueError(f"{p}: invalid OMNI footer magic {f_magic!r}")
        if f_major != OMNI_FORMAT_MAJOR:
            raise ValueError(f"{p}: unsupported OMNI footer format_major {f_major}")
        if f_art_ver < 1:
            raise ValueError(f"{p}: invalid OMNI footer artifact_version {f_art_ver}")

        footer_only = bool(h_flags & OMNI_FLAG_FOOTER_ONLY)
        if not footer_only:
            if latest_footer_off != footer_off:
                raise ValueError(
                    f"{p}: OMNI header latest_footer_offset ({latest_footer_off}) != EOF-64 ({footer_off})"
                )
            if h_art_ver != f_art_ver:
                raise ValueError(
                    f"{p}: OMNI header/footer artifact_version mismatch ({h_art_ver} vs {f_art_ver})"
                )
        elif f_art_ver < h_art_ver:
            raise ValueError(
                f"{p}: OMNI footer artifact_version ({f_art_ver}) < header ({h_art_ver})"
            )

        if dir_size != sec_count * OMNI_SECTION_SIZE:
            raise ValueError(
                f"{p}: OMNI directory_size ({dir_size}) != section_count * 128 ({sec_count * OMNI_SECTION_SIZE})"
            )
        if dir_off % sec_align != 0:
            raise ValueError(f"{p}: OMNI directory_offset ({dir_off}) not aligned to {sec_align}")
        if dir_off < sec_align or dir_off + dir_size > footer_off:
            raise ValueError(
                f"{p}: OMNI directory range [{dir_off}, {dir_off + dir_size}) out of bounds [{sec_align}, {footer_off})"
            )

        f.seek(dir_off)
        dir_raw = f.read(dir_size)
        if verify_directory_hash:
            actual_dir_sha = hashlib.sha256(ftr_raw[:32] + dir_raw).digest()
            if actual_dir_sha != dir_sha:
                raise ValueError(
                    f"{p}: OMNI Merkle directory_sha256 mismatch "
                    f"(expected {dir_sha.hex()}, got {actual_dir_sha.hex()})"
                )

        sections: List[OmniSectionEntry] = []
        seen_keys: set[Tuple[int, str]] = set()
        ranges: List[Tuple[int, int, str]] = []
        for i in range(sec_count):
            stype, sflags, raw_name, s_art_ver, _sres, soff, ssize, spadded, sgen, ssha = (
                OMNI_SECTION_STRUCT.unpack_from(dir_raw, i * OMNI_SECTION_SIZE)
            )
            nul = raw_name.find(b"\x00")
            if nul <= 0:
                raise ValueError(f"{p}: section[{i}] has empty/unterminated name")
            sname = raw_name[:nul].decode("utf-8")
            key = (stype, sname)
            if key in seen_keys:
                raise ValueError(f"{p}: duplicate OMNI section ({stype}, {sname!r})")
            seen_keys.add(key)

            if soff % sec_align != 0:
                raise ValueError(f"{p}: section '{sname}' offset {soff} not {sec_align}-byte aligned")
            if spadded != align_up(ssize, sec_align):
                raise ValueError(f"{p}: section '{sname}' padded_size {spadded} != align_up({ssize}, {sec_align})")
            if soff < sec_align or soff + ssize > dir_off:
                raise ValueError(
                    f"{p}: section '{sname}' range [{soff}, {soff + ssize}) out of bounds [{sec_align}, {dir_off})"
                )
            ranges.append((soff, soff + ssize, sname))
            sections.append(
                OmniSectionEntry(
                    section_type=stype,
                    flags=sflags,
                    name=sname,
                    section_artifact_version=s_art_ver,
                    offset=soff,
                    size=ssize,
                    padded_size=spadded,
                    generation=sgen,
                    sha256=ssha,
                )
            )

        ranges.sort(key=lambda x: x[0])
        for idx in range(1, len(ranges)):
            p_start, p_end, p_name = ranges[idx - 1]
            c_start, _c_end, c_name = ranges[idx]
            if c_start < p_end:
                raise ValueError(
                    f"{p}: overlapping OMNI sections '{p_name}' [{p_start}, {p_end}) vs '{c_name}' at {c_start}"
                )

        # Read active MANIFEST section and verify its SHA-256
        manifest_sec = next((s for s in sections if s.section_type == OMNI_SEC_MANIFEST), None)
        if manifest_sec is None:
            raise ValueError(f"{p}: OMNI container missing required MANIFEST section")
        f.seek(manifest_sec.offset)
        manifest_raw = f.read(manifest_sec.size)
        if verify_directory_hash:
            m_sha = hashlib.sha256(manifest_raw).digest()
            if m_sha != manifest_sec.sha256:
                raise ValueError(
                    f"{p}: OMNI MANIFEST SHA-256 mismatch "
                    f"(expected {manifest_sec.sha256_hex}, got {m_sha.hex()})"
                )
        try:
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{p}: invalid OMNI MANIFEST JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"{p}: OMNI MANIFEST root must be a JSON object")
        if int(manifest.get("artifact_version", -1)) != f_art_ver:
            raise ValueError(
                f"{p}: OMNI MANIFEST artifact_version ({manifest.get('artifact_version')!r}) "
                f"!= footer artifact_version ({f_art_ver})"
            )

    header = OmniHeader(
        format_major=h_major,
        format_minor=h_minor,
        artifact_version=h_art_ver,
        flags=h_flags,
        section_align=sec_align,
        created_epoch=created_epoch,
        weights_offset=w_off,
        weights_size=w_size,
        latest_footer_offset=latest_footer_off,
        header_crc32=h_crc,
    )
    footer = OmniFooter(
        format_major=f_major,
        format_minor=f_minor,
        artifact_version=f_art_ver,
        directory_offset=dir_off,
        directory_size=dir_size,
        section_count=sec_count,
        directory_sha256=dir_sha,
    )
    return OmniIndex(
        path=p,
        file_size=file_size,
        header=header,
        footer=footer,
        sections=tuple(sections),
        manifest=manifest,
    )


def _hash_file_slice(f: Any, offset: int, size: int) -> bytes:
    f.seek(offset)
    h = hashlib.sha256()
    rem = size
    while rem > 0:
        chunk = f.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise ValueError(f"Unexpected EOF while hashing slice at {offset} (remaining {rem} bytes)")
        h.update(chunk)
        rem -= len(chunk)
    return h.digest()


def verify_omni(
    path: str | Path,
    *,
    verify_weights: bool = True,
    verify_hats_sections: bool = True,
    check_filename_version: bool = False,
) -> Dict[str, Any]:
    """Cryptographically & structurally verify an ``.omni`` v1.0 file.

    Streams multi-GB sections in 4 MiB chunks so memory usage stays constant (~4 MiB).
    Set ``verify_weights=False`` for a sub-5 ms metadata + HATS integrity check.
    """
    idx = read_omni_index(path, verify_directory_hash=True)

    if check_filename_version:
        _stem, fname_ver, _ext = parse_versioned_filename(idx.path)
        if fname_ver is not None and fname_ver != idx.footer.artifact_version:
            raise ValueError(
                f"{idx.path.name}: filename version (-v{fname_ver}) disagrees with embedded "
                f"artifact_version ({idx.footer.artifact_version})"
            )

    hats_defaults = [s.name for s in idx.hats_sections() if s.is_default]
    if len(hats_defaults) > 1:
        raise ValueError(f"{idx.path}: multiple default HATS sections marked: {hats_defaults}")
    expected_def = idx.manifest.get("default_hats")
    actual_def = hats_defaults[0] if hats_defaults else None
    if expected_def != actual_def:
        raise ValueError(
            f"{idx.path}: manifest default_hats ({expected_def!r}) != directory default ({actual_def!r})"
        )

    verified_sections: List[str] = []
    verified_hats: Dict[str, Dict[str, Any]] = {}
    with idx.path.open("rb") as f:
        for sec in idx.sections:
            if sec.section_type == OMNI_SEC_WEIGHTS and not verify_weights:
                continue
            actual_sha = _hash_file_slice(f, sec.offset, sec.size)
            if actual_sha != sec.sha256:
                raise ValueError(
                    f"{idx.path}: SHA-256 mismatch in section '{sec.name}' ({sec.type_name}): "
                    f"expected {sec.sha256_hex}, got {actual_sha.hex()}"
                )
            verified_sections.append(sec.name)

            if sec.section_type == OMNI_SEC_HATS and verify_hats_sections:
                f.seek(sec.offset)
                raw_hats = f.read(sec.size)
                h_summary = verify_hats_bytes(
                    raw_hats,
                    expected_artifact_version=sec.section_artifact_version or None,
                )
                verified_hats[sec.name] = h_summary

    summary = _index_summary(idx)
    summary["verified_sections"] = verified_sections
    summary["verified_weights"] = bool(verify_weights)
    summary["verified_hats"] = sorted(verified_hats.keys())
    return summary


def _index_summary(idx: OmniIndex) -> Dict[str, Any]:
    return {
        "path": str(idx.path),
        "format": "omni",
        "format_version": idx.footer.format_version,
        "artifact_version": idx.footer.artifact_version,
        "header_artifact_version": idx.header.artifact_version,
        "artifact_semver": idx.manifest.get("artifact_semver"),
        "model_id": idx.manifest.get("model_id"),
        "arch_hint": idx.manifest.get("arch_hint"),
        "file_size": idx.file_size,
        "section_align": idx.header.section_align,
        "weights_offset": idx.header.weights_offset,
        "weights_size": idx.header.weights_size,
        "directory_offset": idx.footer.directory_offset,
        "directory_sha256": idx.footer.sha256_hex,
        "default_hats": idx.manifest.get("default_hats"),
        "hardware": idx.manifest.get("hardware"),
        "sections": [
            {
                "name": s.name,
                "type": s.type_name,
                "offset": s.offset,
                "size": s.size,
                "padded_size": s.padded_size,
                "aligned_4096": (s.offset % OMNI_SECTION_ALIGN == 0),
                "is_default": s.is_default,
                "is_rad_container": s.is_rad_container,
                "section_artifact_version": s.section_artifact_version,
                "generation": s.generation,
                "sha256": s.sha256_hex,
            }
            for s in idx.sections
        ],
        "history": idx.manifest.get("history", []),
    }


def inspect_omni(path: str | Path, *, verify_fast: bool = True) -> Dict[str, Any]:
    """Inspect an ``.omni`` container without reading multi-GB weights."""
    idx = read_omni_index(path, verify_directory_hash=verify_fast)
    return _index_summary(idx)


def omni_list_hats(path: str | Path) -> List[Dict[str, Any]]:
    """List all embedded ``.hats`` profiles inside an ``.omni`` container."""
    idx = read_omni_index(path, verify_directory_hash=True)
    profiles_meta = idx.manifest.get("hats_profiles") or {}
    out: List[Dict[str, Any]] = []
    for sec in idx.hats_sections():
        meta = profiles_meta.get(sec.name, {})
        out.append(
            {
                "name": sec.name,
                "is_default": sec.is_default,
                "hats_artifact_version": sec.section_artifact_version,
                "omni_generation": sec.generation,
                "offset": sec.offset,
                "size": sec.size,
                "sha256": sec.sha256_hex,
                "mode": meta.get("mode"),
                "model_hint": meta.get("model_hint"),
                "layer_range": meta.get("layer_range"),
            }
        )
    return out


def _prepare_target_for_append(
    omni_path: Path,
    out_path: Optional[str | Path],
) -> Tuple[Path, bool]:
    """Return ``(working_file, is_in_place_source)``.

    When ``out_path`` is None (or points to ``omni_path``), mutates in-place in O(MB)
    without copying multi-GB weights! When ``out_path`` is a distinct path, streams a
    copy to ``out_path`` first so the original source remains untouched.
    """
    if out_path is None:
        return omni_path, True
    target = Path(out_path)
    if target.resolve() == omni_path.resolve():
        return omni_path, True
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(omni_path, target)
    return target, False


def omni_add_hats(
    omni_path: str | Path,
    hats_path: str | Path | bytes,
    *,
    profile_name: str = "auto",
    set_default: bool = False,
    out_path: Optional[str | Path] = None,
    bump_filename: bool = True,
    artifact_semver: Optional[str] = None,
    verify: bool = True,
) -> Path:
    """Append a ``.hats`` bundle verbatim to ``.omni`` in O(MB) time WITHOUT rewriting weights.

    Appends the 4 KiB-aligned ``.hats`` payload + new ``MANIFEST`` + new ``DIRECTORY`` +
    new 64-byte Merkle ``OmniFooter`` at EOF, updates ONLY the 64-byte ``OmniHeader`` at
    offset 0 (never touching bytes ``[4096 .. weights_end)``), increments
    ``artifact_version`` by +1 in header + footer + manifest, and (when ``out_path is None``
    and ``bump_filename=True``) performs an O(1) POSIX ``os.rename`` from
    ``<stem>-v<N>.omni`` -> ``<stem>-v<N+1>.omni``.
    """
    src_omni = Path(omni_path)
    idx = read_omni_index(src_omni, verify_directory_hash=True)

    if not profile_name or len(profile_name.encode("utf-8")) > 47 or "\x00" in profile_name:
        raise ValueError(f"Invalid HATS profile name: {profile_name!r}")

    if isinstance(hats_path, (bytes, bytearray, memoryview)):
        raw_hats = bytes(hats_path)
    else:
        hp = Path(hats_path)
        if not hp.is_file():
            raise ValueError(f"HATS file not found: {hp}")
        raw_hats = hp.read_bytes()

    new_ver = idx.footer.artifact_version + 1
    if new_ver > 0xFFFFFFFF:
        raise ValueError("OMNI artifact_version overflow (> uint32)")

    hats_art_ver, hats_meta = _hats_profile_meta(raw_hats, generation=new_ver)

    work_path, is_in_place = _prepare_target_for_append(src_omni, out_path)

    existing_default = idx.manifest.get("default_hats")
    make_default = bool(set_default or existing_default is None or existing_default == profile_name)
    new_default = profile_name if make_default else existing_default

    # Carry forward all unchanged sections (weights, tokenizer, drafter, other HATS!)
    carried_sections: List[OmniSectionEntry] = []
    for sec in idx.sections:
        if sec.section_type == OMNI_SEC_MANIFEST:
            continue  # superseded by new manifest
        if sec.section_type == OMNI_SEC_HATS and sec.name == profile_name:
            continue  # superseded by newly appended HATS profile
        if sec.section_type == OMNI_SEC_HATS and make_default and sec.is_default:
            sec = sec.with_flags(sec.flags & ~OMNI_SEC_FLAG_DEFAULT)
        carried_sections.append(sec)

    new_manifest: Dict[str, Any] = copy.deepcopy(idx.manifest)
    new_manifest["artifact_version"] = new_ver
    if artifact_semver is not None:
        new_manifest["artifact_semver"] = str(artifact_semver)
    new_manifest["default_hats"] = new_default
    profiles_dict = dict(new_manifest.get("hats_profiles") or {})
    profiles_dict[profile_name] = hats_meta
    new_manifest["hats_profiles"] = profiles_dict
    history = list(new_manifest.get("history") or [])
    history.append(
        {
            "artifact_version": new_ver,
            "action": "add_hats",
            "profile": profile_name,
            "hats_artifact_version": hats_art_ver,
            "set_default": make_default,
        }
    )
    new_manifest["history"] = history
    manifest_bytes = (json.dumps(new_manifest, indent=2) + "\n").encode("utf-8")

    # Append strictly at EOF (never touching [4096 .. old_eof))
    with work_path.open("r+b") as f:
        f.seek(0, os.SEEK_END)
        h_flags = OMNI_SEC_FLAG_DEFAULT if make_default else 0
        h_entry, _ = _write_bytes_section(
            f,
            raw_hats,
            section_type=OMNI_SEC_HATS,
            name=profile_name,
            flags=h_flags,
            section_artifact_version=hats_art_ver,
            generation=new_ver,
            align=idx.header.section_align,
        )
        m_entry, _ = _write_bytes_section(
            f,
            manifest_bytes,
            section_type=OMNI_SEC_MANIFEST,
            name="manifest",
            flags=0,
            section_artifact_version=new_ver,
            generation=new_ver,
            align=idx.header.section_align,
        )
        new_sections = carried_sections + [h_entry, m_entry]

        dir_off = align_up(f.tell(), idx.header.section_align)
        _write_zero_pad(f, f.tell(), dir_off)
        dir_bytes = b"".join(_pack_section(sec) for sec in new_sections)
        f.write(dir_bytes)

        footer_off = f.tell()
        footer_bytes = _pack_footer(
            artifact_version=new_ver,
            directory_offset=dir_off,
            directory_bytes=dir_bytes,
            section_count=len(new_sections),
        )
        f.write(footer_bytes)
        f.flush()
        os.fsync(f.fileno())

        # Patch ONLY the 64-byte OmniHeader at offset 0 (0 weight bytes touched!)
        hdr_bytes = _pack_header(
            artifact_version=new_ver,
            flags=_compute_header_flags(new_sections),
            section_align=idx.header.section_align,
            created_epoch=idx.header.created_epoch,
            weights_offset=idx.header.weights_offset,
            weights_size=idx.header.weights_size,
            latest_footer_offset=footer_off,
        )
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
        os.fsync(f.fileno())

    final_path = work_path
    if is_in_place and bump_filename:
        bumped = bump_version_filename(work_path, new_version=new_ver, default_ext=".omni")
        if bumped != work_path:
            os.replace(work_path, bumped)
            final_path = bumped

    if verify:
        verify_omni(final_path, verify_weights=False, verify_hats_sections=True)
    return final_path


def omni_set_default_hats(
    omni_path: str | Path,
    profile_name: str,
    *,
    out_path: Optional[str | Path] = None,
    bump_filename: bool = True,
    artifact_semver: Optional[str] = None,
    verify: bool = True,
) -> Path:
    """Switch the active default ``.hats`` profile via O(KB) append-only directory update."""
    src_omni = Path(omni_path)
    idx = read_omni_index(src_omni, verify_directory_hash=True)

    target_sec = idx.find_section(OMNI_SEC_HATS, profile_name)
    if target_sec is None:
        available = [s.name for s in idx.hats_sections()]
        raise ValueError(
            f"{src_omni}: HATS profile {profile_name!r} not found (available: {available})"
        )

    new_ver = idx.footer.artifact_version + 1
    work_path, is_in_place = _prepare_target_for_append(src_omni, out_path)

    carried_sections: List[OmniSectionEntry] = []
    for sec in idx.sections:
        if sec.section_type == OMNI_SEC_MANIFEST:
            continue
        if sec.section_type == OMNI_SEC_HATS:
            if sec.name == profile_name:
                sec = sec.with_flags(sec.flags | OMNI_SEC_FLAG_DEFAULT)
            else:
                sec = sec.with_flags(sec.flags & ~OMNI_SEC_FLAG_DEFAULT)
        carried_sections.append(sec)

    new_manifest: Dict[str, Any] = copy.deepcopy(idx.manifest)
    new_manifest["artifact_version"] = new_ver
    if artifact_semver is not None:
        new_manifest["artifact_semver"] = str(artifact_semver)
    new_manifest["default_hats"] = profile_name
    history = list(new_manifest.get("history") or [])
    history.append(
        {
            "artifact_version": new_ver,
            "action": "set_default_hats",
            "profile": profile_name,
        }
    )
    new_manifest["history"] = history
    manifest_bytes = (json.dumps(new_manifest, indent=2) + "\n").encode("utf-8")

    with work_path.open("r+b") as f:
        f.seek(0, os.SEEK_END)
        m_entry, _ = _write_bytes_section(
            f,
            manifest_bytes,
            section_type=OMNI_SEC_MANIFEST,
            name="manifest",
            flags=0,
            section_artifact_version=new_ver,
            generation=new_ver,
            align=idx.header.section_align,
        )
        new_sections = carried_sections + [m_entry]

        dir_off = align_up(f.tell(), idx.header.section_align)
        _write_zero_pad(f, f.tell(), dir_off)
        dir_bytes = b"".join(_pack_section(sec) for sec in new_sections)
        f.write(dir_bytes)

        footer_off = f.tell()
        footer_bytes = _pack_footer(
            artifact_version=new_ver,
            directory_offset=dir_off,
            directory_bytes=dir_bytes,
            section_count=len(new_sections),
        )
        f.write(footer_bytes)
        f.flush()
        os.fsync(f.fileno())

        hdr_bytes = _pack_header(
            artifact_version=new_ver,
            flags=_compute_header_flags(new_sections),
            section_align=idx.header.section_align,
            created_epoch=idx.header.created_epoch,
            weights_offset=idx.header.weights_offset,
            weights_size=idx.header.weights_size,
            latest_footer_offset=footer_off,
        )
        f.seek(0)
        f.write(hdr_bytes)
        f.flush()
        os.fsync(f.fileno())

    final_path = work_path
    if is_in_place and bump_filename:
        bumped = bump_version_filename(work_path, new_version=new_ver, default_ext=".omni")
        if bumped != work_path:
            os.replace(work_path, bumped)
            final_path = bumped

    if verify:
        verify_omni(final_path, verify_weights=False, verify_hats_sections=True)
    return final_path


def omni_extract_hats(
    omni_path: str | Path,
    profile_name: Optional[str] = None,
    out_path: Optional[str | Path] = None,
    *,
    verify: bool = True,
) -> Path:
    """Slice an embedded ``.hats`` section straight out of ``.omni`` byte-for-byte verbatim."""
    idx = read_omni_index(omni_path, verify_directory_hash=True)
    if profile_name is None:
        sec = idx.default_hats_section()
        if sec is None:
            raise ValueError(f"{omni_path}: no default HATS profile embedded")
    else:
        sec = idx.find_section(OMNI_SEC_HATS, profile_name)
        if sec is None:
            available = [s.name for s in idx.hats_sections()]
            raise ValueError(
                f"{omni_path}: HATS profile {profile_name!r} not found (available: {available})"
            )

    with idx.path.open("rb") as f:
        f.seek(sec.offset)
        raw_hats = f.read(sec.size)

    actual_sha = hashlib.sha256(raw_hats).digest()
    if actual_sha != sec.sha256:
        raise ValueError(
            f"{omni_path}: HATS section '{sec.name}' SHA-256 mismatch "
            f"(expected {sec.sha256_hex}, got {actual_sha.hex()})"
        )
    if verify:
        verify_hats_bytes(raw_hats, expected_artifact_version=sec.section_artifact_version or None)

    hats_ver = sec.section_artifact_version or 1
    if out_path is None:
        target = idx.path.parent / canonical_hats_filename(sec.name, version=hats_ver)
    else:
        target = Path(out_path)
        if target.is_dir():
            target = target / canonical_hats_filename(sec.name, version=hats_ver)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw_hats)
    return target
