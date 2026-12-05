"""Unit & CLI round-trip tests for add-only expert insertion (`hats-forge add-expert`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest

from hats_forge.cli import main
from hats_forge.gguf_io import GgufWriter
from hats_forge.hats_format import (
    HATS_DTYPE_F16,
    HATS_DTYPE_F32,
    HATS_FLAG_HAS_CONDITIONAL,
    HATS_TENSOR_ALIGN,
    ExpertSpec,
    add_expert_to_hats,
    add_experts_to_hats,
    load_expert_spec_from_file,
    parse_phase_list,
    read_hats,
    verify_hats,
    write_hats,
)


def _make_cast_bundle(
    tmp_path: Path,
    *,
    filename: str = "qwen3.8-27b-v2.hats",
    artifact_version: int = 2,
    D: int = 24,
    hc: int = 1,
    layout: str = "code000",
    R: int = 3,
    E: int = 2,
    layers: Tuple[int, ...] = (4, 5, 6),
    include_refusal: bool = True,
    strict_code000: bool = False,
    seed: int = 17,
) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rw = hc * D
    per_layer_norm = {str(l): round(1.5 + 0.25 * i, 4) for i, l in enumerate(layers)}

    manifest: Dict[str, Any] = {
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [layers[0], layers[-1]],
        "model_hint": "qwen35" if hc == 1 else "qwen3next",
        "hc_streams": hc,
        "per_stream": hc > 1,
        "layout": layout,
        "cast": {
            "router_layer": layers[0] - 1,
            "n_routes": R,
            "n_experts": E,
            "route_names": ["neutral", "reasoning", "coding"][:R] + [f"route_{i}" for i in range(3, R)],
            "expert_names": ["reasoning", "coding"][:E] + [f"expert_{i}" for i in range(2, E)],
            "router_bias": [round(float(0.1 * i), 4) for i in range(R)],
            "route_map": ([[-1, -1, -1], [0, 0, 0], [1, 1, 1]] + [[0, 0, 0]] * max(0, R - 3))[:R],
            "inject_mode": "clamped_norm_preserving",
            "expert_target_cos": [[round(0.16 + 0.01 * ei, 4)] * len(layers) for ei in range(E)],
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
            "ttc_route_n": [1, 3, 1][:R] + [1] * max(0, R - 3),
        },
        "hats_forge": {
            "version": "0.1.0",
            "arch_hint": "qwen35" if hc == 1 else "qwen3next",
            "hc_streams": hc,
            "layout": layout,
            "strict_code000": strict_code000,
            "per_layer_v_norm": per_layer_norm,
        },
    }

    tensors: Dict[str, Any] = {}
    if hc == 1:
        tensors["router.mu"] = rng.standard_normal((D,)).astype(np.float32)
        tensors["router.w"] = rng.standard_normal((R, D)).astype(np.float32)
        if not strict_code000:
            tensors["router.ood_basis"] = rng.standard_normal((4, D)).astype(np.float16)
            tensors["router.ood_whiten"] = (np.abs(rng.standard_normal((D,))) + 0.3).astype(np.float32)
    elif layout == "code000":
        tensors["router.mu"] = rng.standard_normal((hc, D)).astype(np.float32)
        tensors["router.w"] = rng.standard_normal((R * hc, D)).astype(np.float32)
        if not strict_code000:
            tensors["router.ood_basis"] = rng.standard_normal((4 * hc, D)).astype(np.float16)
            tensors["router.ood_whiten"] = (np.abs(rng.standard_normal((hc, D))) + 0.3).astype(np.float32)
    else:
        tensors["router.mu"] = rng.standard_normal((rw,)).astype(np.float32)
        tensors["router.w"] = rng.standard_normal((R, rw)).astype(np.float32)
        if not strict_code000:
            tensors["router.ood_basis"] = rng.standard_normal((4, rw)).astype(np.float16)
            tensors["router.ood_whiten"] = (np.abs(rng.standard_normal((rw,))) + 0.3).astype(np.float32)

    for l in layers:
        raw_d = rng.standard_normal((E, hc, D)).astype(np.float32)
        raw_d /= np.linalg.norm(raw_d, axis=-1, keepdims=True)
        raw_d *= per_layer_norm[str(l)]
        if hc == 1:
            tensors[f"direction.{l}"] = raw_d[:, 0, :].astype(np.float32)
        elif layout == "code000":
            tensors[f"direction.{l}"] = raw_d.reshape(E * hc, D).astype(np.float32)
        else:
            tensors[f"direction.{l}"] = raw_d.reshape(E, hc * D).astype(np.float32)
        if hc > 1 and not strict_code000:
            tensors[f"target_proj.{l}"] = rng.uniform(0.12, 0.28, size=(E, hc)).astype(np.float32)

    if include_refusal:
        cw = rng.standard_normal((D,)).astype(np.float32)
        cw /= np.linalg.norm(cw)
        tensors["refusal.condition.w"] = cw
        tensors["refusal.condition.mu"] = rng.standard_normal((D,)).astype(np.float32)
        for l in layers:
            rd = rng.standard_normal((D,) if hc == 1 else (hc, D)).astype(np.float32)
            rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
            tensors[f"refusal.dir.{l}"] = rd
        manifest["auto_refusal"] = {
            "enabled": True,
            "condition_layer": layers[0],
            "threshold": 0.22,
            "invert": False,
            "scale": 1.0,
            "first_layer": layers[0],
            "last_layer": layers[-1],
            "has_mu": True,
        }

    path = write_hats(tmp_path / filename, manifest, tensors, artifact_version=artifact_version, artifact_semver=f"{artifact_version}.0.0")
    return path, manifest, tensors


def _random_unit_dirs(layers: Tuple[int, ...], hc: int, D: int, seed: int) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: Dict[int, np.ndarray] = {}
    for l in layers:
        arr = rng.standard_normal((D,) if hc == 1 else (hc, D)).astype(np.float32)
        arr /= np.linalg.norm(arr, axis=-1, keepdims=True)
        out[l] = arr
    return out


def test_parse_phase_list() -> None:
    assert parse_phase_list("all") == (0, 1, 2)
    assert parse_phase_list("output") == (2,)
    assert parse_phase_list("early, output") == (0, 2)
    assert parse_phase_list(["think_late", "early"]) == (0, 1)
    assert parse_phase_list((2, 0, 2)) == (0, 2)
    with pytest.raises(ValueError, match="Unknown phase"):
        parse_phase_list("bogus")
    with pytest.raises(ValueError, match="Phase index"):
        parse_phase_list([3])


def test_add_only_batch_workstream_e_dense_preserves_existing_bit_exact(tmp_path: Path) -> None:
    layers = (4, 5, 6)
    base_path, _man, _tens = _make_cast_bundle(tmp_path, D=24, hc=1, R=3, E=2, layers=layers)
    base_bytes_before = base_path.read_bytes()
    base_bundle = read_hats(base_path)

    new_names = ["prose_eng", "prose_ger", "prose_sparring_eng", "prose_sparring_ger"]
    specs = [
        ExpertSpec(
            name=nm,
            directions=_random_unit_dirs(layers, hc=1, D=24, seed=100 + idx),
            target_cos=0.19 + 0.01 * idx,
            match_layer_norms=True,
        )
        for idx, nm in enumerate(new_names)
    ]

    v3_path = add_experts_to_hats(base_path, specs, artifact_semver="3.0.0")
    # Default output bumps v2 -> v3 and NEVER modifies base_path
    assert v3_path.name == "qwen3.8-27b-v3.hats"
    assert base_path.read_bytes() == base_bytes_before

    ver = verify_hats(v3_path, expected_artifact_version=3, check_filename_version=True)
    assert ver["n_experts"] == 6
    assert ver["n_routes"] == 3
    assert ver["expert_names"] == ["reasoning", "coding", *new_names]
    assert ver["auto_refusal_embedded"] is True
    assert all(t["aligned_64"] for t in ver["tensors"])

    v3 = read_hats(v3_path)
    assert v3.header.flags & HATS_FLAG_HAS_CONDITIONAL
    assert v3.manifest["artifact_semver"] == "3.0.0"
    assert len(v3.manifest["added_experts"]) == 4

    # Every untouched tensor (router, OOD, auto-refusal) and original dtype stays BIT-EXACT!
    for key in ("router.mu", "router.w", "router.ood_basis", "router.ood_whiten", "refusal.condition.w", "refusal.condition.mu"):
        assert v3.tensors[key].dtype == base_bundle.tensors[key].dtype
        assert v3.tensors[key].data.tobytes() == base_bundle.tensors[key].data.tobytes()
    assert v3.tensors["router.ood_basis"].dtype == HATS_DTYPE_F16

    # Existing experts [0:2] are BIT-EXACT, and appended experts [2:6] match target per-layer step norms!
    per_layer_norm = base_bundle.manifest["hats_forge"]["per_layer_v_norm"]
    for l in layers:
        old_d = base_bundle.tensors[f"direction.{l}"].data
        new_d = v3.tensors[f"direction.{l}"].data
        assert new_d.shape == (6, 24)
        assert new_d[:2].tobytes() == old_d.tobytes()
        expected_norm = float(per_layer_norm[str(l)])
        for ei in range(2, 6):
            assert float(np.linalg.norm(new_d[ei])) == pytest.approx(expected_norm, rel=1e-4)
            # Cosine similarity with original unit direction == 1.0
            orig_u = specs[ei - 2].directions[l]
            cos = float(np.dot(new_d[ei], orig_u) / (np.linalg.norm(new_d[ei]) * np.linalg.norm(orig_u)))
            assert cos == pytest.approx(1.0, abs=1e-5)

    # Original route_map and router_bias untouched in expert-only mode
    assert v3.manifest["cast"]["route_map"] == base_bundle.manifest["cast"]["route_map"]
    assert v3.manifest["cast"]["router_bias"] == base_bundle.manifest["cast"]["router_bias"]


@pytest.mark.parametrize("layout", ["code000", "flat"])
def test_add_expert_multistream_hc4_and_route_append(tmp_path: Path, layout: str) -> None:
    layers = (3, 4)
    D, hc = 16, 4
    base_path, _, _ = _make_cast_bundle(
        tmp_path,
        filename=f"qfn-{layout}-v1.hats",
        artifact_version=1,
        D=D,
        hc=hc,
        layout=layout,
        R=3,
        E=2,
        layers=layers,
    )
    base_b = read_hats(base_path)

    rng = np.random.default_rng(55)
    new_dirs = _random_unit_dirs(layers, hc=hc, D=D, seed=77)
    new_tp = {l: np.array([0.14, 0.17, 0.21, 0.19], dtype=np.float32) for l in layers}
    new_rw = rng.standard_normal((hc, D)).astype(np.float32)

    spec = ExpertSpec(
        name="prose_ger",
        directions=new_dirs,
        target_cos=0.21,
        target_proj=new_tp,
        route_name="prose_ger_route",
        phases=(0, 2),  # early + output only; think_late = -1
        router_weight=new_rw,
        router_bias=-0.125,
        ttc_n=2,
        match_layer_norms=False,
    )
    out_path = add_expert_to_hats(base_path, spec)
    assert out_path.name == f"qfn-{layout}-v2.hats"
    ver = verify_hats(out_path, expected_artifact_version=2, check_filename_version=True)
    assert ver["n_experts"] == 3
    assert ver["n_routes"] == 4
    assert ver["expert_names"] == ["reasoning", "coding", "prose_ger"]
    assert ver["route_names"] == ["neutral", "reasoning", "coding", "prose_ger_route"]

    b2 = read_hats(out_path)
    assert b2.manifest["cast"]["route_map"][-1] == [2, -1, 2]
    assert b2.manifest["cast"]["router_bias"][-1] == pytest.approx(-0.125)
    assert b2.manifest["cast"]["ttc_route_n"] == [1, 3, 1, 2]

    # Verify direction.<l>, target_proj.<l>, and router.w exact layout & bit-exact existing slices
    for l in layers:
        old_d = base_b.tensors[f"direction.{l}"].data
        new_d = b2.tensors[f"direction.{l}"].data
        if layout == "code000":
            assert new_d.shape == (3 * hc, D)
            assert new_d[: 2 * hc].tobytes() == old_d.tobytes()
            assert np.array_equal(new_d[2 * hc :], new_dirs[l])
        else:
            assert new_d.shape == (3, hc * D)
            assert new_d[:2].tobytes() == old_d.tobytes()
            assert np.array_equal(new_d[2].reshape(hc, D), new_dirs[l])

        old_tp = base_b.tensors[f"target_proj.{l}"].data
        new_tp_t = b2.tensors[f"target_proj.{l}"].data
        assert new_tp_t.shape == (3, hc)
        assert new_tp_t[:2].tobytes() == old_tp.tobytes()
        assert np.array_equal(new_tp_t[2], new_tp[l])

    old_rw = base_b.tensors["router.w"].data
    cur_rw = b2.tensors["router.w"].data
    if layout == "code000":
        assert cur_rw.shape == (4 * hc, D)
        assert cur_rw[: 3 * hc].tobytes() == old_rw.tobytes()
        assert np.array_equal(cur_rw[3 * hc :], new_rw)
    else:
        assert cur_rw.shape == (4, hc * D)
        assert cur_rw[:3].tobytes() == old_rw.tobytes()
        assert np.array_equal(cur_rw[3].reshape(hc, D), new_rw)


def test_bind_route_phase_selective_and_file_loaders_npz_hats_gguf(tmp_path: Path) -> None:
    layers = (4, 5, 6)
    D = 20
    base_path, _, _ = _make_cast_bundle(tmp_path, D=D, hc=1, R=3, E=2, layers=layers)
    base_b = read_hats(base_path)

    # 1. Load from .npz and bind ONLY output phase of existing 'coding' route
    dirs_npz = _random_unit_dirs(layers, hc=1, D=D, seed=201)
    npz_path = tmp_path / "prose_eng.npz"
    np.savez(
        npz_path,
        **{f"direction.{l}": dirs_npz[l] for l in layers},
        target_cos=np.array([0.22], dtype=np.float32),
    )
    spec_npz = load_expert_spec_from_file(npz_path, bind_route="coding", phases="output")
    v3 = add_expert_to_hats(base_path, spec_npz)
    b3 = read_hats(v3)
    assert b3.manifest["cast"]["n_experts"] == 3
    assert b3.manifest["cast"]["n_routes"] == 3
    # Route 2 ('coding') changed ONLY phase 2 (output) from 1 -> 2; phases 0 & 1 unchanged!
    assert b3.manifest["cast"]["route_map"][2] == [1, 1, 2]
    assert b3.manifest["cast"]["route_map"][0] == [-1, -1, -1]
    assert b3.manifest["cast"]["route_map"][1] == [0, 0, 0]
    assert b3.tensors["router.w"].data.tobytes() == base_b.tensors["router.w"].data.tobytes()

    # 2. Load from standalone single-expert .hats (mode='add')
    dirs_hats = _random_unit_dirs(layers, hc=1, D=D, seed=202)
    single_hats = write_hats(
        tmp_path / "prose_ger-v1.hats",
        {"mode": "add", "scale": 1.0, "layer_range": [4, 6], "model_hint": "qwen35", "hc_streams": 1},
        {f"direction.{l}": dirs_hats[l] for l in layers},
        artifact_version=1,
    )
    spec_hats = load_expert_spec_from_file(single_hats)
    assert spec_hats.name == "prose_ger"
    v4 = add_expert_to_hats(v3, spec_hats)
    assert v4.name == "qwen3.8-27b-v4.hats"
    b4 = read_hats(v4)
    assert b4.manifest["cast"]["expert_names"] == ["reasoning", "coding", "prose_eng", "prose_ger"]
    for l in layers:
        assert np.array_equal(b4.tensors[f"direction.{l}"].data[3], dirs_hats[l])

    # 3. Extract one named expert from another multi-expert CAST .hats bundle
    other_cast, _, _ = _make_cast_bundle(
        tmp_path,
        filename="donor-v1.hats",
        artifact_version=1,
        D=D,
        hc=1,
        R=3,
        E=2,
        layers=layers,
        seed=999,
    )
    donor_b = read_hats(other_cast)
    spec_donor = load_expert_spec_from_file(other_cast, name="prose_sparring_eng", source_expert="coding")
    v5 = add_expert_to_hats(v4, spec_donor)
    b5 = read_hats(v5)
    assert b5.manifest["cast"]["expert_names"][-1] == "prose_sparring_eng"
    for l in layers:
        assert np.array_equal(b5.tensors[f"direction.{l}"].data[4], donor_b.tensors[f"direction.{l}"].data[1])

    # 4. Load from legacy .gguf
    dirs_gguf = _random_unit_dirs(layers, hc=1, D=D, seed=203)
    gguf_path = tmp_path / "prose_sparring_ger.control-vector.gguf"
    gw = GgufWriter()
    gw.add_kv("general.architecture", "controlvector")
    gw.add_kv("controlvector.model_hint", "qwen35")
    for l in layers:
        gw.add_tensor(f"direction.{l}", dirs_gguf[l], dtype=np.float32)
    gw.write(gguf_path)
    spec_gguf = load_expert_spec_from_file(gguf_path)
    assert spec_gguf.name == "prose_sparring_ger"
    v6 = add_expert_to_hats(v5, spec_gguf)
    b6 = read_hats(v6)
    assert b6.manifest["cast"]["n_experts"] == 6
    for l in layers:
        assert np.array_equal(b6.tensors[f"direction.{l}"].data[5], dirs_gguf[l])


def test_add_expert_fail_closed_validation(tmp_path: Path) -> None:
    layers = (4, 5)
    D = 16
    base_path, _, _ = _make_cast_bundle(tmp_path, D=D, hc=1, R=3, E=2, layers=layers)
    valid_dirs = _random_unit_dirs(layers, hc=1, D=D, seed=301)

    # Duplicate expert name rejected (strictly add-only)
    with pytest.raises(ValueError, match="already exists"):
        add_expert_to_hats(base_path, ExpertSpec(name="coding", directions=valid_dirs))

    # Duplicate route name rejected
    with pytest.raises(ValueError, match="already exists"):
        add_expert_to_hats(
            base_path,
            ExpertSpec(
                name="new_exp",
                directions=valid_dirs,
                route_name="coding",
                router_weight=np.ones(D, dtype=np.float32),
            ),
        )

    # bind_route and route_name mutually exclusive
    with pytest.raises(ValueError, match="mutually exclusive"):
        add_expert_to_hats(
            base_path,
            ExpertSpec(
                name="new_exp",
                directions=valid_dirs,
                bind_route="coding",
                route_name="new_route",
                router_weight=np.ones(D, dtype=np.float32),
            ),
        )

    # Unknown bind_route rejected
    with pytest.raises(ValueError, match="not found"):
        add_expert_to_hats(base_path, ExpertSpec(name="new_exp", directions=valid_dirs, bind_route="nonexistent"))

    # Missing router_weight when adding route
    with pytest.raises(ValueError, match="requires router_weight"):
        add_expert_to_hats(base_path, ExpertSpec(name="new_exp", directions=valid_dirs, route_name="new_route"))

    # Missing layer rejected
    with pytest.raises(ValueError, match="missing direction tensors"):
        add_expert_to_hats(base_path, ExpertSpec(name="new_exp", directions={4: valid_dirs[4]}))

    # Shape mismatch rejected
    with pytest.raises(ValueError, match="shape"):
        add_expert_to_hats(
            base_path,
            ExpertSpec(name="new_exp", directions={4: np.ones(D + 4, dtype=np.float32), 5: valid_dirs[5]}),
        )

    # Non-finite values rejected
    bad_nan = valid_dirs[4].copy()
    bad_nan[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        add_expert_to_hats(base_path, ExpertSpec(name="new_exp", directions={4: bad_nan, 5: valid_dirs[5]}))

    # Invalid target_cos rejected
    with pytest.raises(ValueError, match="target_cos"):
        add_expert_to_hats(base_path, ExpertSpec(name="new_exp", directions=valid_dirs, target_cos=1.5))

    # Exceeding kCastMaxExperts (16) rejected
    full_e_path, _, _ = _make_cast_bundle(tmp_path, filename="full16-v1.hats", artifact_version=1, D=D, hc=1, R=3, E=16, layers=layers)
    with pytest.raises(ValueError, match="exceeding max 16"):
        add_expert_to_hats(full_e_path, ExpertSpec(name="overflow_exp", directions=valid_dirs))

    # Exceeding strict_code000 limit (8) rejected
    strict_path, _, _ = _make_cast_bundle(
        tmp_path, filename="strict8-v1.hats", artifact_version=1, D=D, hc=1, R=3, E=8, layers=layers, strict_code000=True
    )
    with pytest.raises(ValueError, match="exceeding max 8"):
        add_expert_to_hats(strict_path, ExpertSpec(name="overflow_c0", directions=valid_dirs))

    # Non-CAST base bundle rejected
    add_only_hats = write_hats(
        tmp_path / "plain-v1.hats",
        {"mode": "add", "scale": 1.0, "layer_range": [4, 5], "model_hint": "qwen35", "hc_streams": 1},
        {f"direction.{l}": valid_dirs[l] for l in layers},
        artifact_version=1,
    )
    with pytest.raises(ValueError, match="mode='cast'"):
        add_expert_to_hats(add_only_hats, ExpertSpec(name="new_exp", directions=valid_dirs))


def test_cli_add_expert_single_batch_and_zero_torch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layers = (4, 5, 6)
    D = 16
    base_path, _, _ = _make_cast_bundle(tmp_path, filename="demo-27b-v2.hats", artifact_version=2, D=D, hc=1, R=3, E=2, layers=layers)

    npz_files: Dict[str, Path] = {}
    for idx, nm in enumerate(("prose_eng", "prose_ger", "prose_sparring_eng", "prose_sparring_ger")):
        p = tmp_path / f"{nm}.npz"
        dmap = _random_unit_dirs(layers, hc=1, D=D, seed=400 + idx)
        np.savez(p, **{f"direction.{l}": dmap[l] for l in layers})
        npz_files[nm] = p

    # 1. Batch CLI mode (--expert NAME=PATH repeated)
    v3_out = tmp_path / "demo-27b-v3.hats"
    rc = main(
        [
            "add-expert",
            str(base_path),
            "--expert",
            f"prose_eng={npz_files['prose_eng']}",
            "--expert",
            f"prose_ger={npz_files['prose_ger']}",
            "--expert",
            f"prose_sparring_eng={npz_files['prose_sparring_eng']}",
            "--expert",
            f"prose_sparring_ger={npz_files['prose_sparring_ger']}",
            "--match-layer-norms",
            "--target-cos",
            "0.20",
            "--semver",
            "3.0.0",
            "-o",
            str(v3_out),
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["status"] == "ok"
    assert Path(out_json["hats_path"]) == v3_out
    assert out_json["added_experts"] == ["prose_eng", "prose_ger", "prose_sparring_eng", "prose_sparring_ger"]
    assert out_json["summary"]["n_experts"] == 6
    assert out_json["summary"]["artifact_version"] == 3

    # 2. Single-expert CLI mode adding a new route with --router-weight
    rw_npy = tmp_path / "rw_prose_ger.npy"
    np.save(rw_npy, np.ones(D, dtype=np.float32) * 0.25)
    extra_npz = tmp_path / "prose_formal_ger.npz"
    d_extra = _random_unit_dirs(layers, hc=1, D=D, seed=500)
    np.savez(extra_npz, **{f"direction.{l}": d_extra[l] for l in layers})

    rc2 = main(
        [
            "add-expert",
            str(v3_out),
            "--expert-file",
            str(extra_npz),
            "--name",
            "prose_formal_ger",
            "--route-name",
            "prose_formal_ger",
            "--router-weight",
            str(rw_npy),
            "--router-bias",
            "0.05",
            "--phases",
            "early,output",
            "--ttc-n",
            "1",
        ]
    )
    assert rc2 == 0
    out_json2 = json.loads(capsys.readouterr().out)
    v4_out = Path(out_json2["hats_path"])
    assert v4_out.name == "demo-27b-v4.hats"
    assert out_json2["summary"]["n_experts"] == 7
    assert out_json2["summary"]["n_routes"] == 4
    b4 = read_hats(v4_out)
    assert b4.manifest["cast"]["route_map"][-1] == [6, -1, 6]
    assert b4.tensors["direction.4"].data_offset % HATS_TENSOR_ALIGN == 0
    assert b4.tensors["direction.4"].dtype == HATS_DTYPE_F32

    # 3. Prove `hats-forge add-expert` runs cleanly WITHOUT PyTorch installed/imported!
    repo_root = Path(__file__).resolve().parent.parent
    no_torch_out = tmp_path / "demo-27b-notorch-v3.hats"
    prose_ger_spec = f"prose_ger={npz_files['prose_ger']}"
    py_code = (
        "import sys; sys.modules['torch'] = None; sys.modules['torch.nn'] = None; "
        "from hats_forge.cli import main; "
        f"rc = main(['add-expert', {str(base_path)!r}, '--expert', {prose_ger_spec!r}, "
        f"'--match-layer-norms', '-o', {str(no_torch_out)!r}]); "
        "assert rc == 0 and sys.modules['torch'] is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", py_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-torch add-expert failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert verify_hats(no_torch_out)["n_experts"] == 3
