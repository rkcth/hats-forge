"""Comprehensive unit & CLI tests for ``.hats`` v1.0, ``.omni`` v1.0, and VRAM/RAM IQR quant tiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from hats_forge.cli import ForgeConfig, main, run_forge
from hats_forge.gguf_io import GgufWriter
from hats_forge.hats_format import (
    HATS_DTYPE_BF16,
    HATS_DTYPE_F16,
    HATS_DTYPE_F32,
    HATS_FLAG_HAS_CONDITIONAL,
    HATS_FLAG_HAS_OOD,
    HATS_FLAG_HAS_THINK_EXIT,
    HATS_FLAG_HAS_TOKEN_GATES,
    HATS_FLAG_HAS_TTC_ROUTE_N,
    HATS_FLAG_PER_STREAM,
    HATS_FOOTER_SIZE,
    HATS_HEADER_SIZE,
    HATS_MAGIC,
    HATS_TENSOR_ALIGN,
    bump_version_filename,
    canonical_hats_filename,
    convert_gguf_json_to_hats,
    inspect_hats,
    parse_versioned_filename,
    read_hats,
    read_hats_bytes,
    serialize_hats,
    verify_hats,
    write_hats,
)
from hats_forge.omni_format import (
    OMNI_FOOTER_SIZE,
    OMNI_HEADER_SIZE,
    OMNI_MAGIC,
    OMNI_SECTION_ALIGN,
    canonical_omni_filename,
    inspect_omni,
    omni_add_hats,
    omni_extract_hats,
    omni_list_hats,
    omni_set_default_hats,
    pack_omni,
    read_omni_index,
    verify_omni,
)
from hats_forge.quant_tiers import (
    ModelMemorySpec,
    model_spec_from_config,
    plan_quant_tiers,
)
from tests.conftest import SyntheticCausalLM, SyntheticTokenizer


def _sample_cast_manifest_and_tensors(
    *,
    D: int = 32,
    hc: int = 4,
    R: int = 3,
    E: int = 2,
    K: int = 1,
    layers: tuple[int, ...] = (4, 5, 6),
    seed: int = 7,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rw = hc * D
    manifest: Dict[str, Any] = {
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [layers[0], layers[-1]],
        "model_hint": "qwen3next",
        "hc_streams": hc,
        "per_stream": hc > 1,
        "layout": "code000",
        "cast": {
            "router_layer": layers[0] - 1,
            "n_routes": R,
            "n_experts": E,
            "route_names": ["neutral", "deep_reasoning", "code_rigor"][:R],
            "expert_names": ["deep_reasoning", "code_rigor"][:E],
            "router_bias": [0.0] * R,
            "route_map": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]][:R],
            "inject_mode": "clamped_norm_preserving",
            "expert_target_cos": [[0.18, 0.20, 0.19], [0.15, 0.16, 0.15]][:E],
            "ood_max_dist": 0.62,
            "ood_whiten_mode": "diag_inv_std",
            "prefill_suffix_k": 32,
            "think_exit": {
                "enabled": True,
                "min_think_tokens": 1024,
                "reserve_output_tokens": 2048,
                "ramp_tokens": 512,
                "bias_start": 2.0,
                "bias_max": 15.0,
            },
            "think_exit_by_effort": {
                "low": {"enabled": True, "min_think_tokens": 256, "max_think_tokens": 768},
                "medium": {"enabled": True, "min_think_tokens": 1024, "max_think_tokens": 2048},
                "high": {"enabled": True, "min_think_tokens": 2048, "max_think_tokens": 6144},
                "xhigh": {"enabled": True, "min_think_tokens": 2048, "max_think_tokens": 0},
            },
            "ttc_route_n": [1, 3, 1][:R],
        },
        "condition_layer": layers[0],
    }
    tensors: Dict[str, Any] = {
        "router.mu": rng.standard_normal((hc, D)).astype(np.float32),
        "router.w": rng.standard_normal((R * hc, D)).astype(np.float32),
        "router.ood_basis": rng.standard_normal((4 * hc, D)).astype(np.float16),
        "router.ood_whiten": (np.abs(rng.standard_normal((hc, D))) + 0.25).astype(np.float32),
        "tgate.mu": rng.standard_normal((K, rw)).astype(np.float32),
        "tgate.c": rng.standard_normal((K, rw)).astype(np.float32),
        "condition.w": rng.standard_normal((D,)).astype(np.float32),
        "condition.mu": rng.standard_normal((D,)).astype(np.float32),
    }
    for l in layers:
        tensors[f"direction.{l}"] = rng.standard_normal((E * hc, D)).astype(np.float32)
        tensors[f"target_proj.{l}"] = rng.uniform(0.1, 0.3, size=(E, hc)).astype(np.float32)
        tensors[f"tgate.dir.{l}"] = rng.standard_normal((K, rw)).astype(np.float32)
    return manifest, tensors


def test_canonical_filename_versioning_and_bump_helpers() -> None:
    assert canonical_hats_filename("gemma-4-12b-it", 1) == "gemma-4-12b-it-v1.hats"
    assert canonical_hats_filename("gemma-4-12b-it-v1.hats", 2) == "gemma-4-12b-it-v2.hats"
    assert canonical_hats_filename("gemma-4-12b-it.control-vector.gguf", 3) == "gemma-4-12b-it-v3.hats"
    assert canonical_omni_filename("ripple-65b-iq4r-df2.rad", 1) == "ripple-65b-iq4r-df2-v1.omni"
    assert canonical_omni_filename("ripple-65b-iq4r-df2-v1.omni", 2) == "ripple-65b-iq4r-df2-v2.omni"

    assert parse_versioned_filename("gemma-4-12b-it-v12.hats") == ("gemma-4-12b-it", 12, ".hats")
    assert parse_versioned_filename("ripple-65b-v2.omni") == ("ripple-65b", 2, ".omni")
    assert parse_versioned_filename("plain.hats") == ("plain", None, ".hats")

    assert bump_version_filename(Path("/tmp/a/model-v1.hats")) == Path("/tmp/a/model-v2.hats")
    assert bump_version_filename(Path("/tmp/a/model-v2.omni"), new_version=5) == Path("/tmp/a/model-v5.omni")

    with pytest.raises(ValueError, match="artifact_version"):
        canonical_hats_filename("model", 0)
    with pytest.raises(ValueError, match="artifact_version"):
        canonical_omni_filename("model", -1)


def test_hats_roundtrip_alignment_flags_dtypes_and_corruption(tmp_path: Path) -> None:
    manifest, tensors = _sample_cast_manifest_and_tensors()
    # Include a BF16 tensor too (finite raw uint16 bits for 1.0f -> 0x3F80)
    tensors["custom.bf16"] = (np.full((4, 8), 0x3F80, dtype=np.uint16), HATS_DTYPE_BF16)

    v1_path = tmp_path / canonical_hats_filename("qwen3next-test", 1)
    write_hats(v1_path, manifest, tensors, artifact_version=1, artifact_semver="1.0.0")

    raw = v1_path.read_bytes()
    assert raw[:8] == HATS_MAGIC
    assert len(raw) % HATS_TENSOR_ALIGN == 0

    bundle = read_hats(v1_path)
    assert bundle.header.format_version == "1.0"
    assert bundle.header.artifact_version == 1
    assert bundle.footer.artifact_version == 1
    assert bundle.manifest["format"] == "hats"
    assert bundle.manifest["format_version"] == "1.0"
    assert bundle.manifest["artifact_version"] == 1
    assert bundle.manifest["artifact_semver"] == "1.0.0"
    assert bundle.manifest["cast"]["ttc_route_n"] == [1, 3, 1]
    assert bundle.manifest["cast"]["prefill_suffix_k"] == 32
    assert set(bundle.manifest["cast"]["think_exit_by_effort"].keys()) == {"low", "medium", "high", "xhigh"}

    expected_flags = (
        HATS_FLAG_PER_STREAM
        | HATS_FLAG_HAS_OOD
        | HATS_FLAG_HAS_TOKEN_GATES
        | HATS_FLAG_HAS_CONDITIONAL
        | HATS_FLAG_HAS_THINK_EXIT
        | HATS_FLAG_HAS_TTC_ROUTE_N
    )
    assert bundle.header.flags == expected_flags

    # Verify exact bytes, dtypes, shapes, and 64-byte alignment of EVERY tensor
    for name, orig in tensors.items():
        orig_arr = orig[0] if isinstance(orig, tuple) else orig
        rec = bundle.tensors[name]
        assert rec.data_offset % HATS_TENSOR_ALIGN == 0
        assert rec.shape == orig_arr.shape
        assert np.array_equal(rec.data, orig_arr)
        assert rec.data.tobytes() == orig_arr.tobytes()
    assert bundle.tensors["router.ood_basis"].dtype == HATS_DTYPE_F16
    assert bundle.tensors["router.mu"].dtype == HATS_DTYPE_F32
    assert bundle.tensors["custom.bf16"].dtype == HATS_DTYPE_BF16

    summary = verify_hats(v1_path, expected_artifact_version=1, expected_model_hint="qwen3next")
    assert summary["artifact_version"] == 1
    assert all(t["aligned_64"] for t in summary["tensors"])

    # Version 2 bump
    v2_path = bump_version_filename(v1_path)
    write_hats(v2_path, manifest, tensors, artifact_version=2, artifact_semver="1.1.0")
    assert verify_hats(v2_path)["artifact_version"] == 2

    # Filename version mismatch must fail when check_filename_version=True
    mismatched = tmp_path / "qwen3next-test-v9.hats"
    mismatched.write_bytes(v2_path.read_bytes())
    with pytest.raises(ValueError, match="filename version"):
        verify_hats(mismatched, check_filename_version=True)

    # Corruption detection: header, manifest, tensor payload, and footer bit flips
    for label, pos in (
        ("header", 12),
        ("manifest", HATS_HEADER_SIZE + 5),
        ("tensor_data", bundle.header.data_offset + 3),
        ("footer_sha", len(raw) - HATS_FOOTER_SIZE + 20),
    ):
        corrupted = bytearray(raw)
        corrupted[pos] ^= 0x01
        with pytest.raises(ValueError, match="SHA-256|mismatch|magic|Invalid"):
            read_hats_bytes(corrupted)

    # Reject non-finite values and non-positive router.ood_whiten
    bad_tensors = dict(tensors)
    bad_dir = tensors["direction.4"].copy()
    bad_dir[0, 0] = np.nan
    bad_tensors["direction.4"] = bad_dir
    with pytest.raises(ValueError, match="non-finite"):
        serialize_hats(manifest, bad_tensors)

    bad_wh = dict(tensors)
    bad_wh["router.ood_whiten"] = np.zeros_like(tensors["router.ood_whiten"])
    with pytest.raises(ValueError, match="strictly positive"):
        serialize_hats(manifest, bad_wh)


def test_convert_gguf_json_to_hats_lossless(tmp_path: Path) -> None:
    manifest, tensors = _sample_cast_manifest_and_tensors(D=16, hc=4, R=3, E=2, K=1, layers=(2, 3))
    gguf_p = tmp_path / "gemma-4-12b-it.control-vector.gguf"
    json_p = tmp_path / "gemma-4-12b-it.control-vector.json"

    w = GgufWriter()
    w.add_kv("general.architecture", "controlvector")
    w.add_kv("controlvector.model_hint", "gemma4")
    w.add_kv("controlvector.layer_count", 2)
    w.add_int64("controlvector.per_stream", 1)
    for name, arr in tensors.items():
        w.add_tensor(name, arr, dtype=arr.dtype)
    w.write(gguf_p)

    sidecar = {k: v for k, v in manifest.items() if k not in ("model_hint", "hc_streams", "per_stream")}
    json_p.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    out_hats = convert_gguf_json_to_hats(gguf_p, json_p, artifact_version=2, artifact_semver="2.0.0")
    assert out_hats.name == "gemma-4-12b-it-v2.hats"
    bundle = read_hats(out_hats)
    assert bundle.header.artifact_version == 2
    assert bundle.manifest["model_hint"] == "gemma4"
    assert bundle.manifest["per_stream"] is True
    for name, orig in tensors.items():
        assert np.array_equal(bundle.tensors[name].data, orig)


def test_omni_pack_append_only_no_weight_rewrite_extract_and_corruption(tmp_path: Path) -> None:
    # Create synthetic .rad-magic weights payload (not a multiple of 4096 to test padding!)
    rng = np.random.default_rng(123)
    weights_payload = b"RAD1" + rng.bytes(131_072 + 377)  # ~128 KiB + odd tail
    weights_file = tmp_path / "ripple-65b-iq4r.rad"
    weights_file.write_bytes(weights_payload)

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text('{"vocab_size": 256}\n', encoding="utf-8")

    drafter_file = tmp_path / "drafter.rad"
    drafter_file.write_bytes(b"RAD1" + rng.bytes(16_384))

    man1, tens1 = _sample_cast_manifest_and_tensors(D=16, hc=1, R=3, E=2, layers=(2, 3), seed=10)
    hats1_path = write_hats(tmp_path / "auto-v1.hats", man1, tens1, artifact_version=1)
    hats1_bytes = hats1_path.read_bytes()

    man2, tens2 = _sample_cast_manifest_and_tensors(D=16, hc=1, R=3, E=2, layers=(2, 3), seed=99)
    hats2_path = write_hats(tmp_path / "creative-v1.hats", man2, tens2, artifact_version=1)
    hats2_bytes = hats2_path.read_bytes()

    hw_block = {
        "min_vram_gb": 16.0,
        "min_system_ram_gb": 48.0,
        "target_tier_gb": 32,
        "recommended_context_tokens": 16384,
        "unified_memory_gb": 48,
        "profiles": [
            {
                "name": "full_vram_48gb",
                "min_vram_gb": 44.5,
                "min_system_ram_gb": 16.0,
                "mode": "gpu_resident",
                "recommended_context_tokens": 16384,
                "notes": "All weights in VRAM",
            },
            {
                "name": "expert_tiered_16gb_vram",
                "min_vram_gb": 14.2,
                "min_system_ram_gb": 52.0,
                "mode": "expert_tiered",
                "recommended_context_tokens": 16384,
                "notes": "Hot experts in 16GB VRAM, cold slabs in System RAM",
            },
        ],
    }

    v1_omni = tmp_path / canonical_omni_filename("ripple-65b-iq4r-df2", 1)
    pack_omni(
        v1_omni,
        weights_path=weights_file,
        tokenizer_path=tok_file,
        drafter_path=drafter_file,
        hats_bundles={"auto": hats1_path},
        default_hats="auto",
        model_id="ripple-65b-iq4r-df2",
        arch_hint="qwen3next",
        artifact_version=1,
        artifact_semver="1.0.0",
        hardware=hw_block,
        verify=True,
    )

    raw_v1 = v1_omni.read_bytes()
    assert raw_v1[:8] == OMNI_MAGIC
    # Weights MUST start at exact byte offset 4096 and match byte-for-byte
    assert raw_v1[4096 : 4096 + len(weights_payload)] == weights_payload

    v1_summary = verify_omni(v1_omni, verify_weights=True, check_filename_version=True)
    assert v1_summary["artifact_version"] == 1
    assert v1_summary["header_artifact_version"] == 1
    assert v1_summary["weights_offset"] == 4096
    assert v1_summary["weights_size"] == len(weights_payload)
    assert v1_summary["default_hats"] == "auto"
    assert v1_summary["hardware"]["min_vram_gb"] == 16.0
    assert v1_summary["hardware"]["min_system_ram_gb"] == 48.0
    assert len(v1_summary["hardware"]["profiles"]) == 2
    assert all(s["aligned_4096"] for s in v1_summary["sections"])
    weights_sec = next(s for s in v1_summary["sections"] if s["name"] == "weights")
    assert weights_sec["is_rad_container"] is True

    # ---- Append-only omni_add_hats: MUST NOT touch a single byte in [64 .. old_eof)! ----
    old_body_prefix = raw_v1[OMNI_HEADER_SIZE:]
    v2_omni = omni_add_hats(v1_omni, hats2_path, profile_name="creative", set_default=False, bump_filename=True)
    assert v2_omni.name == "ripple-65b-iq4r-df2-v2.omni"
    assert not v1_omni.exists()  # O(1) POSIX rename in-place!

    raw_v2 = v2_omni.read_bytes()
    # Proof that weights at offset 4096 (and EVERY byte of [64 .. len(raw_v1))) were NEVER rewritten!
    assert raw_v2[OMNI_HEADER_SIZE : len(raw_v1)] == old_body_prefix
    assert raw_v2[4096 : 4096 + len(weights_payload)] == weights_payload

    v2_summary = verify_omni(v2_omni, verify_weights=True, check_filename_version=True)
    assert v2_summary["artifact_version"] == 2
    assert v2_summary["header_artifact_version"] == 2
    assert v2_summary["default_hats"] == "auto"

    profiles = omni_list_hats(v2_omni)
    assert {p["name"] for p in profiles} == {"auto", "creative"}

    # ---- Byte-exact extraction proof ----
    ext_auto = omni_extract_hats(v2_omni, "auto", tmp_path / "extracted_auto.hats")
    ext_creative = omni_extract_hats(v2_omni, "creative", tmp_path / "extracted_creative.hats")
    assert ext_auto.read_bytes() == hats1_bytes
    assert ext_creative.read_bytes() == hats2_bytes

    # ---- Append-only set-default (v2 -> v3), still never touching weights ----
    v3_omni = omni_set_default_hats(v2_omni, "creative", bump_filename=True)
    assert v3_omni.name == "ripple-65b-iq4r-df2-v3.omni"
    v3_summary = verify_omni(v3_omni, verify_weights=True, check_filename_version=True)
    assert v3_summary["artifact_version"] == 3
    assert v3_summary["header_artifact_version"] == 3
    assert v3_summary["default_hats"] == "creative"
    # Default extraction now extracts "creative" byte-for-byte
    ext_def = omni_extract_hats(v3_omni, None, tmp_path / "extracted_default.hats")
    assert ext_def.read_bytes() == hats2_bytes

    # ---- Corruption detection ----
    v3_bytes = v3_omni.read_bytes()
    idx = read_omni_index(v3_omni)

    # 1. Corrupt weight byte -> verify_weights=True catches it
    bad_w = tmp_path / "bad_w.omni"
    bw = bytearray(v3_bytes)
    bw[4096 + 100] ^= 0xFF
    bad_w.write_bytes(bw)
    with pytest.raises(ValueError, match="SHA-256 mismatch in section 'weights'"):
        verify_omni(bad_w, verify_weights=True)

    # 2. Corrupt embedded .hats section byte -> verify_omni catches it even with verify_weights=False
    bad_h = tmp_path / "bad_h.omni"
    bh = bytearray(v3_bytes)
    h_sec = idx.find_section(4, "creative")
    assert h_sec is not None
    bh[h_sec.offset + 80] ^= 0x01
    bad_h.write_bytes(bh)
    with pytest.raises(ValueError, match="SHA-256 mismatch in section 'creative'"):
        verify_omni(bad_h, verify_weights=False)

    # 3. Corrupt header byte -> CRC32 mismatch
    bad_hdr = tmp_path / "bad_hdr.omni"
    bhdr = bytearray(v3_bytes)
    bhdr[16] ^= 0x01
    bad_hdr.write_bytes(bhdr)
    with pytest.raises(ValueError, match="CRC32 mismatch"):
        verify_omni(bad_hdr)

    # 4. Corrupt directory byte -> Merkle directory_sha256 mismatch
    bad_dir = tmp_path / "bad_dir.omni"
    bdir = bytearray(v3_bytes)
    bdir[idx.footer.directory_offset + 12] ^= 0x01
    bad_dir.write_bytes(bdir)
    with pytest.raises(ValueError, match="Merkle directory_sha256 mismatch"):
        verify_omni(bad_dir)


def test_quant_tiers_planner_dense_moe_and_impossible_tiers(tmp_path: Path) -> None:
    # 1. Gemma 4 12B hybrid-SWA dense config
    cfg_dir = tmp_path / "gemma-4-12b-it"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 48,
                    "hidden_size": 3840,
                    "intermediate_size": 15360,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 256,
                    "vocab_size": 262144,
                    "tie_word_embeddings": True,
                    "sliding_window": 1024,
                    "full_attention_interval": 6,
                    "attention_k_eq_v": True,
                },
            }
        ),
        encoding="utf-8",
    )
    spec_12b = model_spec_from_config(cfg_dir, total_params_b=12.0)
    plan_12b = plan_quant_tiers(spec_12b, context_tokens=16384, kv_dtype="q8", artifact_version=1)

    assert len(plan_12b["feasible_tiers"]) == 5  # fits 16, 24, 32, 48, 64 GB!
    assert len(plan_12b["skipped_tiers"]) == 0
    by_tier = {r["target_tier_gb"]: r for r in plan_12b["feasible_tiers"]}
    assert by_tier[16]["quant"] in ("IQ6R", "IQ8R", "IQ4R")
    assert by_tier[64]["quant"] == "IQ8R"
    assert by_tier[16]["vram_headroom_gb"] >= 0.0
    assert by_tier[16]["min_vram_gb"] > 0.0 and by_tier[16]["min_system_ram_gb"] >= 12.0
    assert by_tier[16]["filename"].endswith("-16gb-v1.omni")
    assert "*norm* f16" in by_tier[16]["recipe"]
    assert "*embed*" in by_tier[16]["recipe"]
    assert "*lm_head*" in by_tier[16]["recipe"]
    assert "## Supported Hardware Configurations" in plan_12b["markdown_table"]
    assert any(p["mode"] == "unified_memory" for p in by_tier[16]["hardware"]["profiles"])

    # 2. Large 65B MoE: should produce BOTH gpu_resident AND expert_tiered combos
    spec_65b = ModelMemorySpec(
        model_id="ripple-65b",
        total_params_b=65.0,
        active_params_b=6.5,
        is_moe=True,
        num_layers=48,
        hidden_size=4096,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
    )
    plan_65b = plan_quant_tiers(spec_65b, context_tokens=16384, kv_dtype="q8", allow_expert_tiered=True)
    by_tier_65 = {r["target_tier_gb"]: r for r in plan_65b["feasible_tiers"]}
    assert by_tier_65[16]["mode"] == "expert_tiered"
    assert by_tier_65[16]["min_system_ram_gb"] > by_tier_65[16]["min_vram_gb"]
    assert by_tier_65[64]["mode"] == "gpu_resident"
    # Every quant must enumerate multiple valid (VRAM, System RAM, mode) profiles!
    prof_modes_64 = {p["mode"] for p in by_tier_65[64]["hardware"]["profiles"]}
    assert {"gpu_resident", "expert_tiered", "unified_memory"}.issubset(prof_modes_64)

    # 3. Huge 220B dense model: impossible lower tiers MUST be skipped cleanly!
    spec_220b = ModelMemorySpec(model_id="giant-220b", total_params_b=220.0, is_moe=False, num_layers=96)
    plan_220b = plan_quant_tiers(spec_220b, context_tokens=16384, kv_dtype="q8")
    assert len(plan_220b["feasible_tiers"]) == 0
    assert {s["target_tier_gb"] for s in plan_220b["skipped_tiers"]} == {16, 24, 32, 48, 64}


def test_cli_subcommands_pack_inspect_omni_cvec_and_plan_quants(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build legacy GGUF + JSON, convert via `pack-hats`, inspect via `inspect-hats`
    man, tens = _sample_cast_manifest_and_tensors(D=16, hc=1, R=3, E=2, layers=(2, 3), seed=42)
    gguf_p = tmp_path / "demo-model.control-vector.gguf"
    json_p = tmp_path / "demo-model.control-vector.json"
    w = GgufWriter()
    w.add_kv("general.architecture", "controlvector")
    w.add_kv("controlvector.model_hint", "gemma4")
    for k, v in tens.items():
        w.add_tensor(k, v, dtype=v.dtype)
    w.write(gguf_p)
    json_p.write_text(json.dumps(man, indent=2), encoding="utf-8")

    assert main(["pack-hats", str(gguf_p), "--version", "1", "--semver", "1.0.0"]) == 0
    pack_out = json.loads(capsys.readouterr().out)
    hats_v1 = Path(pack_out["hats_path"])
    assert hats_v1.name == "demo-model-v1.hats"

    assert main(["inspect-hats", str(hats_v1)]) == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert ins_out["artifact_version"] == 1
    assert ins_out["format_version"] == "1.0"

    # plan-quants CLI (JSON + markdown + recipes)
    recipes_dir = tmp_path / "recipes"
    assert (
        main(
            [
                "plan-quants",
                "--model-id",
                "demo-12b",
                "--params-b",
                "12",
                "--tiers",
                "16,32,64",
                "--write-recipes-dir",
                str(recipes_dir),
            ]
        )
        == 0
    )
    pq_out = json.loads(capsys.readouterr().out)
    assert len(pq_out["feasible_tiers"]) == 3
    assert len(list(recipes_dir.glob("*.recipe"))) == 3

    assert main(["plan-quants", "--model-id", "demo-12b", "--params-b", "12", "--markdown"]) == 0
    md_out = capsys.readouterr().out
    assert "## Supported Hardware Configurations" in md_out

    # pack-omni + omni-cvec lifecycle via CLI
    hw_file = tmp_path / "hw.json"
    hw_file.write_text(json.dumps(pq_out["feasible_tiers"][0]["hardware"]), encoding="utf-8")
    weights_p = tmp_path / "demo.rad"
    weights_p.write_bytes(b"RAD1" + b"\xAB" * 8192)
    omni_v1 = tmp_path / "demo-12b-v1.omni"

    assert (
        main(
            [
                "pack-omni",
                "--weights",
                str(weights_p),
                "--hats",
                f"auto={hats_v1}",
                "--hardware-json",
                str(hw_file),
                "--version",
                "1",
                "-o",
                str(omni_v1),
            ]
        )
        == 0
    )
    po_out = json.loads(capsys.readouterr().out)
    assert po_out["summary"]["artifact_version"] == 1
    assert po_out["summary"]["hardware"]["min_vram_gb"] > 0

    # Add a second profile via omni-cvec add (bumps v1 -> v2)
    hats_alt = write_hats(tmp_path / "alt-v1.hats", man, tens, artifact_version=1)
    assert main(["omni-cvec", "add", str(omni_v1), str(hats_alt), "--name", "alt", "--default"]) == 0
    add_out = json.loads(capsys.readouterr().out)
    omni_v2 = Path(add_out["omni_path"])
    assert omni_v2.name == "demo-12b-v2.omni"
    assert add_out["summary"]["default_hats"] == "alt"

    assert main(["omni-cvec", "list", str(omni_v2)]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert {p["name"] for p in list_out["profiles"]} == {"auto", "alt"}

    ext_path = tmp_path / "roundtrip_alt.hats"
    assert main(["omni-cvec", "extract", str(omni_v2), "alt", "-o", str(ext_path)]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert ext_path.read_bytes() == hats_alt.read_bytes()

    assert main(["omni-cvec", "verify", str(omni_v2), "--check-filename-version"]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["verification"]["artifact_version"] == 2


def test_run_forge_emits_versioned_single_file_hats_alongside_legacy(tmp_path: Path) -> None:
    from tests.test_forge_e2e import _write_mini_preset

    preset_path = _write_mini_preset(tmp_path / "mini.yaml")
    model = SyntheticCausalLM(num_layers=4, hidden_size=32, vocab_size=256, hc_streams=1, seed=11)
    tok = SyntheticTokenizer(vocab_size=256)

    out_dir = tmp_path / "forge_v2"
    res = run_forge(
        ForgeConfig(
            model="org/demo-4L",
            out_dir=str(out_dir),
            method="caa",
            routes=str(preset_path),
            router_layer="1",
            steer_layers="1:2",
            hc_streams="1",
            dtype="float32",
            artifact_version=2,
            artifact_semver="2.0.0",
            output_format="both",
            verify=True,
        ),
        model=model,
        tokenizer=tok,
    )
    hats_p = Path(res["hats_path"])
    assert hats_p.is_file()
    assert hats_p.name == "demo-4L-v2.hats"
    assert Path(res["gguf_path"]).is_file()
    assert verify_hats(hats_p, expected_artifact_version=2)["artifact_semver"] == "2.0.0"

    # Pure single-file --format hats mode (no legacy GGUF/JSON emitted)
    out_hats_only = tmp_path / "forge_hats_only"
    res_only = run_forge(
        ForgeConfig(
            model="org/demo-4L",
            out_dir=str(out_hats_only),
            method="caa",
            routes=str(preset_path),
            router_layer="1",
            steer_layers="1:2",
            hc_streams="1",
            dtype="float32",
            artifact_version=3,
            output_format="hats",
            verify=True,
            skip_eval=True,
        ),
        model=model,
        tokenizer=tok,
    )
    assert res_only["gguf_path"] is None
    assert res_only["json_path"] is None
    assert Path(res_only["hats_path"]).name == "demo-4L-v3.hats"
    ver_only = verify_hats(res_only["hats_path"], expected_artifact_version=3)
    assert ver_only["artifact_version"] == 3
    # Default embed_auto_refusal=True embeds refusal.condition.w / .mu / refusal.dir.<l> inside .hats!
    assert ver_only["auto_refusal_embedded"] is True
    b_only = read_hats(res_only["hats_path"])
    assert "refusal.condition.w" in b_only.tensors
    assert "refusal.condition.mu" in b_only.tensors
    assert b_only.manifest["auto_refusal"]["enabled"] is True

    # Opt-out embed_auto_refusal=False omits built-in refusal tensors
    out_no_ref = tmp_path / "forge_no_ref"
    res_no_ref = run_forge(
        ForgeConfig(
            model="org/demo-4L",
            out_dir=str(out_no_ref),
            method="caa",
            routes=str(preset_path),
            router_layer="1",
            steer_layers="1:2",
            hc_streams="1",
            dtype="float32",
            embed_auto_refusal=False,
            output_format="hats",
            verify=True,
            skip_eval=True,
        ),
        model=model,
        tokenizer=tok,
    )
    assert verify_hats(res_no_ref["hats_path"])["auto_refusal_embedded"] is False


def test_embedded_auto_refusal_merge_lazy_torch_cli_and_cloudrun_script(tmp_path: Path) -> None:
    import subprocess
    import sys

    # 1. Merge legacy CAST GGUF+JSON + standalone auto-refusal GGUF+JSON into ONE .hats file
    D = 16
    man, tens = _sample_cast_manifest_and_tensors(D=D, hc=1, R=3, E=2, layers=(2, 3), seed=21)
    cast_gguf = tmp_path / "model.control-vector.gguf"
    cast_json = tmp_path / "model.control-vector.json"
    w = GgufWriter()
    w.add_kv("general.architecture", "controlvector")
    w.add_kv("controlvector.model_hint", "gemma4")
    for k, v in tens.items():
        if not k.startswith("condition."):
            w.add_tensor(k, v, dtype=v.dtype)
    w.write(cast_gguf)
    man_clean = {k: v for k, v in man.items() if k != "condition_layer"}
    cast_json.write_text(json.dumps(man_clean), encoding="utf-8")

    rng = np.random.default_rng(77)
    ref_gguf = tmp_path / "model-auto-refusal.control-vector.gguf"
    ref_json = tmp_path / "model-auto-refusal.control-vector.json"
    rw = GgufWriter()
    rw.add_kv("general.architecture", "controlvector")
    rw.add_kv("controlvector.model_hint", "gemma4")
    cw = rng.standard_normal(D).astype(np.float32)
    cw /= np.linalg.norm(cw)
    cmu = rng.standard_normal(D).astype(np.float32)
    d2 = rng.standard_normal(D).astype(np.float32)
    d2 /= np.linalg.norm(d2)
    d3 = rng.standard_normal(D).astype(np.float32)
    d3 /= np.linalg.norm(d3)
    rw.add_tensor("condition.w", cw)
    rw.add_tensor("condition.mu", cmu)
    rw.add_tensor("direction.2", d2)
    rw.add_tensor("direction.3", d3)
    rw.write(ref_gguf)
    ref_json.write_text(
        json.dumps(
            {
                "mode": "project",
                "scale": 1.0,
                "layer_range": [2, 3],
                "condition_layer": 2,
                "condition_threshold": 0.25,
                "condition_invert": False,
            }
        ),
        encoding="utf-8",
    )

    merged_hats = convert_gguf_json_to_hats(
        cast_gguf,
        cast_json,
        tmp_path / "merged-v1.hats",
        refusal_gguf_path=ref_gguf,
        refusal_json_path=ref_json,
        artifact_version=1,
    )
    ver = verify_hats(merged_hats)
    assert ver["auto_refusal_embedded"] is True
    assert ver["auto_refusal"]["condition_layer"] == 2
    assert ver["auto_refusal"]["threshold"] == pytest.approx(0.25)
    mb = read_hats(merged_hats)
    assert mb.header.flags & HATS_FLAG_HAS_CONDITIONAL
    assert np.allclose(mb.tensors["refusal.condition.w"].data, cw)
    assert np.allclose(mb.tensors["refusal.condition.mu"].data, cmu)
    assert np.allclose(mb.tensors["refusal.dir.2"].data, d2)
    assert np.allclose(mb.tensors["refusal.dir.3"].data, d3)

    # 2. Prove `hats-forge pack-hats`, `inspect-hats`, and `plan-quants` run cleanly WITHOUT PyTorch!
    repo_root = Path(__file__).resolve().parent.parent
    out_no_torch = tmp_path / "no-torch-v1.hats"
    py_code = (
        "import sys; sys.modules['torch'] = None; sys.modules['torch.nn'] = None; "
        "from hats_forge.cli import main; "
        f"rc1 = main(['pack-hats', {str(cast_gguf)!r}, '--refusal-gguf', {str(ref_gguf)!r}, '-o', {str(out_no_torch)!r}]); "
        f"rc2 = main(['inspect-hats', {str(out_no_torch)!r}]); "
        "rc3 = main(['plan-quants', '--model-id', 'gemma-4-12b-it', '--params-b', '12', '--tiers', '16,32']); "
        "assert rc1 == 0 and rc2 == 0 and rc3 == 0 and sys.modules['torch'] is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", py_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy-torch CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert verify_hats(out_no_torch)["auto_refusal_embedded"] is True

    # 3. Verify deploy_cloudrun.sh --dry-run uses --quiet & HF_HOME=/tmp/hf-cache (keeping /mnt/gcs output)
    cr = subprocess.run(
        [str(repo_root / "deploy_cloudrun.sh"), "--dry-run", "--skip-build"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cr.returncode == 0, cr.stderr
    assert "gcloud beta run jobs deploy hats-forge-job --quiet" in cr.stdout
    assert "HF_HOME=/tmp/hf-cache" in cr.stdout
    assert "HATS_FORGE_OUT_DIR=/mnt/gcs/hats-forge/" in cr.stdout
    assert "HATS_FORGE_EMBED_AUTO_REFUSAL=true" in cr.stdout

