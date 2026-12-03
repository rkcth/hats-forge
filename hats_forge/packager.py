"""Radiance HATS / CAST v3 control-vector packager & hardened round-trip verifier.

Key R2 P0/P1 invariants:
  - Bakes exact per-layer step budget ``v_norm[l] = c_cap * residual_norm_p90[l]`` into
    ``direction.<l>`` norms and ships ``"scale": 1.0`` — simultaneously honoring Gemma 4's
    per-layer ``layer_scalar`` AND staying safely within Radiance's ``kCvecMaxStrength = 16.0f``
    hot slot-upload cap!
  - Validates ``controlvector.model_hint`` against ``RADIANCE_ARCH_ID_ALLOWLIST`` (never just
    self-checking ``profile.arch_hint``).
  - Validates exact GGUF tensor dimensions for ALL tensors: ``router.mu``, ``router.w``,
    ``router.ood_basis``, ``router.ood_whiten`` (> 0), ``direction.<l>`` (finite & matching
    expected per-layer norm), ``target_proj.<l>``, and optional ``auto-refusal`` sidecar.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hats_forge import __version__
from hats_forge.datasets import ForgeDataset
from hats_forge.extract_caa import CaaExtractionResult
from hats_forge.gguf_io import GgufDocument, GgufWriter, read_gguf
from hats_forge.hats_format import (
    canonical_hats_filename,
    convert_gguf_json_to_hats,
    verify_hats,
    write_hats,
)
from hats_forge.model_inspector import RADIANCE_ARCH_ID_ALLOWLIST, ModelProfile
from hats_forge.postprocess import AutoRefusalSidecar, PostprocessResult
from hats_forge.router import RouterFitResult
from hats_forge.train_bipo import BipoResult

RADIANCE_MAX_SLOT_SCALE = 16.0


@dataclass(frozen=True)
class PackagedArtifacts:
    """Paths to all files produced by :func:`package_bundle`."""

    out_dir: Path
    gguf_path: Optional[Path]
    json_path: Optional[Path]
    auto_refusal_gguf_path: Optional[Path]
    auto_refusal_json_path: Optional[Path]
    report_path: Path
    sha256_path: Path
    hats_path: Optional[Path] = None
    auto_refusal_hats_path: Optional[Path] = None


def sanitize_stem(model_id: str) -> str:
    base = model_id.rstrip("/").split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-._")
    return cleaned or "model"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_norm_matrix(
    arr: np.ndarray,
    *,
    expected_norm: float,
    label: str,
    rel_tol: float = 1e-2,
) -> None:
    """Fail closed if any row vector in ``arr`` is non-finite or deviates from ``expected_norm``."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite value in {label}")
    norms = np.linalg.norm(arr.astype(np.float64), axis=-1)
    tol = max(1e-3, rel_tol * expected_norm)
    bad = np.abs(norms - expected_norm) > tol
    if np.any(bad):
        raise ValueError(
            f"Direction tensor '{label}' failed norm assertion (expected {expected_norm:.4f} ± {tol:.4f}): "
            f"min={float(norms.min()):.6f}, max={float(norms.max()):.6f}"
        )


def _write_auto_refusal_sidecar(
    sidecar: AutoRefusalSidecar,
    profile: ModelProfile,
    out_dir: Path,
    stem: str,
    *,
    layout: str,
) -> Tuple[Path, Path]:
    """Write standalone ``mode: "project"`` conditional-projection auto-refusal bundle."""
    gguf_path = out_dir / f"{stem}-auto-refusal.control-vector.gguf"
    json_path = out_dir / f"{stem}-auto-refusal.control-vector.json"

    hc = profile.hc_streams
    D = profile.hidden_size
    sorted_layers = sorted(sidecar.directions.keys())

    if sidecar.condition_w.shape != (D,) or sidecar.condition_mu.shape != (D,):
        raise ValueError(
            f"auto-refusal condition.w/mu must have shape ({D},), got "
            f"{sidecar.condition_w.shape} and {sidecar.condition_mu.shape}"
        )
    _assert_norm_matrix(sidecar.condition_w, expected_norm=1.0, label="auto_refusal.condition.w", rel_tol=1e-3)

    writer = GgufWriter()
    writer.add_kv("general.architecture", "controlvector")
    writer.add_kv("controlvector.model_hint", profile.arch_hint)
    writer.add_kv("controlvector.layer_count", int(len(sorted_layers)))
    writer.add_kv("hats_forge.version", __version__)
    if hc > 1:
        writer.add_int64("controlvector.per_stream", 1)

    writer.add_tensor("condition.w", sidecar.condition_w.astype(np.float32))
    writer.add_tensor("condition.mu", sidecar.condition_mu.astype(np.float32))

    for l in sorted_layers:
        d_l = sidecar.directions[l].astype(np.float32)
        _assert_norm_matrix(d_l, expected_norm=1.0, label=f"auto_refusal.direction.{l}", rel_tol=1e-3)
        if hc == 1:
            writer.add_tensor(f"direction.{l}", d_l[0])
        else:
            writer.add_tensor(f"direction.{l}", d_l.reshape(hc * D))

    writer.write(gguf_path)

    payload = {
        "mode": "project",
        "scale": 1.0,
        "layer_range": [int(sorted_layers[0]), int(sorted_layers[-1])],
        "condition_layer": int(sidecar.condition_layer),
        "condition_threshold": round(float(sidecar.condition_threshold), 6),
        "condition_invert": bool(sidecar.condition_invert),
        "metadata": {
            "generator": f"hats-forge {__version__}",
            "layout": layout,
            "benign_mean_cos": round(float(sidecar.benign_mean_cos), 6),
            "refusal_mean_cos": round(float(sidecar.refusal_mean_cos), 6),
        },
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return gguf_path, json_path


def package_bundle(
    *,
    out_dir: str | Path,
    profile: ModelProfile,
    dataset: ForgeDataset,
    caa_result: CaaExtractionResult,
    train_result: BipoResult,
    post_result: PostprocessResult,
    router_result: RouterFitResult,
    layout: str = "code000",
    strict_code000: bool = False,
    embed_auto_refusal: bool = True,
    emit_auto_refusal: bool = False,
    prefill_suffix_k: int = 32,
    stem: Optional[str] = None,
    eval_summary: Optional[Dict[str, Any]] = None,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = None,
    output_format: str = "both",
) -> PackagedArtifacts:
    """Write ``.hats`` v1.0 single-file bundle and/or legacy ``.control-vector.gguf`` + ``.json``, report & SHA256SUMS."""
    layout_norm = layout.strip().lower()
    if layout_norm not in ("code000", "flat"):
        raise ValueError(f"Unsupported layout '{layout}'; expected 'code000' or 'flat'")
    fmt_norm = output_format.strip().lower()
    if fmt_norm not in ("both", "hats", "legacy"):
        raise ValueError(f"Unsupported output_format '{output_format}'; expected 'both', 'hats', or 'legacy'")
    art_ver = int(artifact_version)
    if art_ver < 1:
        raise ValueError(f"artifact_version must be >= 1, got {artifact_version}")
    emit_legacy = fmt_norm in ("both", "legacy")
    emit_hats = fmt_norm in ("both", "hats")

    hc = profile.hc_streams
    D = profile.hidden_size
    E = len(dataset.expert_names)
    R = len(dataset.route_names)

    if strict_code000:
        if R > 8 or E > 8:
            raise ValueError(
                f"--strict-code000 enforces n_routes <= 8 and n_experts <= 8 (got n_routes={R}, n_experts={E}). "
                "Provide a <=8-route YAML preset when using --strict-code000."
            )
        layout_norm = "code000"

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_stem = stem or sanitize_stem(profile.model_id)

    gguf_path: Optional[Path] = (out_path / f"{file_stem}.control-vector.gguf") if emit_legacy else None
    json_path: Optional[Path] = (out_path / f"{file_stem}.control-vector.json") if emit_legacy else None
    hats_path: Optional[Path] = (
        out_path / canonical_hats_filename(file_stem, version=art_ver) if emit_hats else None
    )
    report_path = out_path / "forge_report.json"
    sha256_path = out_path / "SHA256SUMS.txt"

    steer_layers = sorted(post_result.steer_layers)
    first_l, last_l = steer_layers[0], steer_layers[-1]
    if router_result.router_layer > first_l:
        raise ValueError(
            f"router_layer ({router_result.router_layer}) must be <= first steer layer ({first_l})"
        )

    per_stream = hc > 1
    full_stream_router = router_result.full_stream and hc > 1
    include_ood = not strict_code000

    writer = GgufWriter()
    hats_tensors: Dict[str, np.ndarray] = {}

    def _add_t(tname: str, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr, dtype=np.float32)
        if emit_legacy:
            writer.add_tensor(tname, c_arr)
        if emit_hats:
            hats_tensors[tname] = c_arr

    writer.add_kv("general.architecture", "controlvector")
    writer.add_kv("controlvector.model_hint", profile.arch_hint)
    writer.add_kv("controlvector.layer_count", int(len(steer_layers)))
    writer.add_kv("hats_forge.version", __version__)
    writer.add_kv("hats_forge.layout", layout_norm)
    writer.add_kv("hats_forge.method", train_result.method_used)
    writer.add_kv("hats_forge.strict_code000", bool(strict_code000))
    if per_stream:
        writer.add_int64("controlvector.per_stream", 1)

    # ---- Router tensors ----
    if full_stream_router:
        if layout_norm == "code000":
            _add_t("router.mu", router_result.mu.reshape(hc, D))
            _add_t("router.w", router_result.weights.reshape(R * hc, D))
            if include_ood:
                _add_t(
                    "router.ood_basis",
                    router_result.ood_basis.reshape(router_result.ood_rank * hc, D),
                )
                if router_result.ood_whiten is not None and router_result.ood_whiten_mode != "none":
                    _add_t("router.ood_whiten", router_result.ood_whiten.reshape(hc, D))
        else:
            _add_t("router.mu", router_result.mu.reshape(hc * D))
            _add_t("router.w", router_result.weights.reshape(R, hc * D))
            if include_ood:
                _add_t(
                    "router.ood_basis",
                    router_result.ood_basis.reshape(router_result.ood_rank, hc * D),
                )
                if router_result.ood_whiten is not None and router_result.ood_whiten_mode != "none":
                    _add_t("router.ood_whiten", router_result.ood_whiten.reshape(hc * D))
    else:
        _add_t("router.mu", router_result.mu.reshape(D))
        _add_t("router.w", router_result.weights.reshape(R, D))
        if include_ood:
            _add_t("router.ood_basis", router_result.ood_basis.reshape(router_result.ood_rank, D))
            if router_result.ood_whiten is not None and router_result.ood_whiten_mode != "none":
                _add_t("router.ood_whiten", router_result.ood_whiten.reshape(D))

    # ---- Per-layer expert direction tensors (with baked per-layer v_norm[l] step budget, scale=1.0!) ----
    for l in steer_layers:
        v_budget_l = float(post_result.per_layer_v_norm.get(l, 1.0))
        unit_stacked = np.stack(
            [post_result.directions[e][l] for e in dataset.expert_names],
            axis=0,
        ).astype(np.float32)  # [E, hc, D]
        _assert_norm_matrix(unit_stacked, expected_norm=1.0, label=f"unit_direction.{l}", rel_tol=1e-3)
        scaled_stacked = (unit_stacked * v_budget_l).astype(np.float32)
        _assert_norm_matrix(scaled_stacked, expected_norm=v_budget_l, label=f"direction.{l}", rel_tol=1e-2)

        if not per_stream:
            _add_t(f"direction.{l}", scaled_stacked[:, 0, :])
        elif layout_norm == "code000":
            _add_t(f"direction.{l}", scaled_stacked.reshape(E * hc, D))
        else:
            _add_t(f"direction.{l}", scaled_stacked.reshape(E, hc * D))

        if per_stream and not strict_code000:
            tp_mat = np.array(
                [post_result.expert_target_cos_per_stream[e][l] for e in dataset.expert_names],
                dtype=np.float32,
            )  # (E, hc) -> GGUF ne=[hc, E]
            _add_t(f"target_proj.{l}", tp_mat)

    if emit_legacy and gguf_path is not None:
        writer.write(gguf_path)

    # ---- Radiance CAST v3+ JSON sidecar (scale=1.0 keeps hot slot uploads <= kCvecMaxStrength=16.0!) ----
    expert_target_cos_list = [post_result.expert_target_cos[e] for e in dataset.expert_names]

    cast_obj: Dict[str, Any] = {
        "router_layer": int(router_result.router_layer),
        "n_routes": int(R),
        "n_experts": int(E),
        "route_names": list(dataset.route_names),
        "expert_names": list(dataset.expert_names),
        "router_bias": [round(float(x), 6) for x in router_result.bias.tolist()],
        "route_map": dataset.route_map(),
        "inject_mode": "clamped_norm_preserving",
        "expert_target_cos": expert_target_cos_list,
        "think_after": 24,
        "prefill_out_boost": 1.0,
        "prefill_suffix_k": int(prefill_suffix_k),
        "min_margin": round(float(router_result.min_margin), 6),
        "soft_margin": round(float(router_result.soft_margin), 6),
        "top2_min_score": round(float(router_result.top2_min_score), 6),
        "top2_compat": [],
    }
    if include_ood:
        cast_obj["ood_max_dist"] = round(float(router_result.ood_max_dist), 6)
        cast_obj["ood_whiten_mode"] = str(router_result.ood_whiten_mode)
    if router_result.ttc_route_n is not None:
        cast_obj["ttc_route_n"] = [int(x) for x in router_result.ttc_route_n]
    if router_result.think_exit is not None:
        cast_obj["think_exit"] = router_result.think_exit.to_json_dict()
        cast_obj["think_exit_by_effort"] = router_result.think_exit.default_by_effort()

    sidecar_json = {
        "mode": "cast",
        "scale": 1.0,
        "layer_range": [int(first_l), int(last_l)],
        "cast": cast_obj,
        "hats_forge": {
            "version": __version__,
            "model_id": profile.model_id,
            "arch_hint": profile.arch_hint,
            "layout": layout_norm,
            "strict_code000": bool(strict_code000),
            "method": train_result.method_used,
            "hc_streams": int(hc),
            "router_full_stream": bool(full_stream_router),
            "v_norm_cap_ratio": float(post_result.v_norm_cap_ratio),
            "per_layer_v_norm": {str(l): round(float(post_result.per_layer_v_norm[l]), 4) for l in steer_layers},
            "preset": dataset.preset_name,
        },
    }
    if emit_legacy and json_path is not None:
        json_path.write_text(json.dumps(sidecar_json, indent=2) + "\n", encoding="utf-8")

    embedded_auto_refusal = False
    if emit_hats and hats_path is not None:
        hats_manifest: Dict[str, Any] = {
            **sidecar_json,
            "model_hint": profile.arch_hint,
            "hc_streams": int(hc),
            "per_stream": bool(per_stream),
            "layout": layout_norm,
        }
        # Default ON: embed conditional refusal probe + per-layer directions directly inside .hats!
        if embed_auto_refusal and post_result.auto_refusal is not None:
            sc = post_result.auto_refusal
            sorted_ref_layers = sorted(sc.directions.keys())
            if sc.condition_w.shape != (D,) or sc.condition_mu.shape != (D,):
                raise ValueError(
                    f"embedded auto_refusal condition.w/mu must have shape ({D},), got "
                    f"{sc.condition_w.shape} and {sc.condition_mu.shape}"
                )
            _assert_norm_matrix(sc.condition_w, expected_norm=1.0, label="refusal.condition.w", rel_tol=1e-3)
            hats_tensors["refusal.condition.w"] = np.ascontiguousarray(sc.condition_w, dtype=np.float32)
            hats_tensors["refusal.condition.mu"] = np.ascontiguousarray(sc.condition_mu, dtype=np.float32)
            for rl in sorted_ref_layers:
                d_l = np.ascontiguousarray(sc.directions[rl], dtype=np.float32)
                _assert_norm_matrix(d_l, expected_norm=1.0, label=f"refusal.dir.{rl}", rel_tol=1e-3)
                hats_tensors[f"refusal.dir.{rl}"] = d_l[0] if hc == 1 else d_l  # [D] or [hc, D]
            hats_manifest["auto_refusal"] = {
                "enabled": True,
                "condition_layer": int(sc.condition_layer),
                "threshold": round(float(sc.condition_threshold), 6),
                "invert": bool(sc.condition_invert),
                "scale": 1.0,
                "first_layer": int(sorted_ref_layers[0]),
                "last_layer": int(sorted_ref_layers[-1]),
                "has_mu": True,
                "benign_mean_cos": round(float(sc.benign_mean_cos), 6),
                "refusal_mean_cos": round(float(sc.refusal_mean_cos), 6),
            }
            embedded_auto_refusal = True

        write_hats(
            hats_path,
            hats_manifest,
            hats_tensors,
            artifact_version=art_ver,
            artifact_semver=artifact_semver,
        )

    # ---- Opt-in standalone auto-refusal sidecar ----
    auto_ref_gguf: Optional[Path] = None
    auto_ref_json: Optional[Path] = None
    auto_ref_hats: Optional[Path] = None
    if emit_auto_refusal and post_result.auto_refusal is not None:
        if emit_legacy:
            auto_ref_gguf, auto_ref_json = _write_auto_refusal_sidecar(
                post_result.auto_refusal,
                profile,
                out_path,
                file_stem,
                layout=layout_norm,
            )
            if emit_hats:
                auto_ref_hats = convert_gguf_json_to_hats(
                    auto_ref_gguf,
                    auto_ref_json,
                    out_path / canonical_hats_filename(f"{file_stem}-auto-refusal", version=art_ver),
                    artifact_version=art_ver,
                    artifact_semver=artifact_semver,
                    verify=True,
                )
        elif emit_hats:
            sc = post_result.auto_refusal
            sorted_ref_layers = sorted(sc.directions.keys())
            ref_tensors: Dict[str, np.ndarray] = {
                "condition.w": sc.condition_w.astype(np.float32),
                "condition.mu": sc.condition_mu.astype(np.float32),
            }
            for rl in sorted_ref_layers:
                d_l = sc.directions[rl].astype(np.float32)
                ref_tensors[f"direction.{rl}"] = d_l[0] if hc == 1 else d_l.reshape(hc * D)
            ref_manifest = {
                "mode": "project",
                "scale": 1.0,
                "layer_range": [int(sorted_ref_layers[0]), int(sorted_ref_layers[-1])],
                "condition_layer": int(sc.condition_layer),
                "condition_threshold": round(float(sc.condition_threshold), 6),
                "condition_invert": bool(sc.condition_invert),
                "model_hint": profile.arch_hint,
                "hc_streams": int(hc),
                "per_stream": bool(hc > 1),
                "layout": layout_norm,
            }
            auto_ref_hats = write_hats(
                out_path / canonical_hats_filename(f"{file_stem}-auto-refusal", version=art_ver),
                ref_manifest,
                ref_tensors,
                artifact_version=art_ver,
                artifact_semver=artifact_semver,
            )

    # ---- Structured forge report ----
    report = {
        "hats_forge_version": __version__,
        "profile": profile.to_dict(),
        "sample_rendered_prompt": caa_result.sample_rendered_prompt,
        "dataset": {
            "preset_name": dataset.preset_name,
            "n_routes": R,
            "n_experts": E,
            "route_names": dataset.route_names,
            "expert_names": dataset.expert_names,
            "n_aux_experts": len(dataset.aux_experts),
            "n_cjk_triplets": len(dataset.cjk_triplets),
            "n_refusal_pairs": len(dataset.refusal_pairs),
            "n_ood_probes": len(dataset.ood_probes),
            "n_trap_probes": len(dataset.trap_probes),
        },
        "training": {
            "method": train_result.method_used,
            "winsor_q": caa_result.winsor_q,
            "residual_norm_p50": {str(k): round(v, 4) for k, v in caa_result.residual_norm_p50.items()},
            "residual_norm_p90": {str(k): round(v, 4) for k, v in caa_result.residual_norm_p90.items()},
            "layer_reliability": {
                e: {str(l): round(v, 4) for l, v in lmap.items()}
                for e, lmap in caa_result.layer_reliability.items()
            },
            "bipo_metrics": {
                k: {
                    "steps": v.steps,
                    "initial_loss": round(v.initial_loss, 6),
                    "final_loss": round(v.final_loss, 6),
                    "mean_kl": round(v.mean_kl, 6),
                    "mean_margin": round(v.mean_margin, 6),
                    "val_margin_init": round(v.val_margin_init, 6),
                    "val_margin_final": round(v.val_margin_final, 6),
                    "cos_init_final": round(v.cos_init_final, 6),
                    "used_fallback_caa": bool(v.used_fallback_caa),
                }
                for k, v in train_result.metrics.items()
            },
        },
        "postprocess": {
            "steer_layers": steer_layers,
            "per_layer_v_norm": {str(k): round(v, 4) for k, v in post_result.per_layer_v_norm.items()},
            "v_norm_scale": round(float(post_result.v_norm_scale), 4),
            "v_norm_cap_ratio": float(post_result.v_norm_cap_ratio),
            "kl_backoff_steps": post_result.kl_backoff_steps,
            "layer_mean_snr": {str(k): round(v, 6) for k, v in post_result.layer_mean_snr.items()},
            "biprojection": {
                "refusal_max_cos_before": round(post_result.biprojection.refusal_max_cos_before, 8),
                "refusal_max_cos_after": round(post_result.biprojection.refusal_max_cos_after, 8),
                "cjk_max_cos_before": round(post_result.biprojection.cjk_max_cos_before, 8),
                "cjk_max_cos_after": round(post_result.biprojection.cjk_max_cos_after, 8),
                "refusal_rank": post_result.biprojection.refusal_rank,
                "cjk_rank": post_result.biprojection.cjk_rank,
                "per_expert_rho2": {
                    e: {str(l): val for l, val in lmap.items()}
                    for e, lmap in post_result.biprojection.per_expert_rho2.items()
                },
            },
            "expert_target_cos_summary": post_result.expert_target_cos_summary,
            "expert_target_cos": post_result.expert_target_cos,
        },
        "router": {
            "router_layer": router_result.router_layer,
            "full_stream": bool(full_stream_router),
            "router_width": router_result.router_width,
            "ridge_alpha": router_result.ridge_alpha,
            "cv_folds": router_result.cv_folds,
            "cv_accuracy": round(router_result.cv_accuracy, 6),
            "train_accuracy": round(router_result.train_accuracy, 6),
            "trap_accuracy": (
                round(router_result.trap_accuracy, 6)
                if router_result.trap_accuracy is not None
                else None
            ),
            "trap_total": router_result.trap_total,
            "min_margin": round(router_result.min_margin, 6),
            "soft_margin": round(router_result.soft_margin, 6),
            "top2_min_score": round(router_result.top2_min_score, 6),
            "ood_included": include_ood,
            "ood_rank": router_result.ood_rank if include_ood else 0,
            "ood_max_dist": round(router_result.ood_max_dist, 6) if include_ood else 0.0,
            "ood_whiten_mode": router_result.ood_whiten_mode if include_ood else "none",
            "ood_id_p95": round(router_result.ood_id_p95, 6),
            "oof_id_abstain_rate": round(router_result.oof_id_abstain_rate, 6),
            "ood_probe_mean_dist": (
                round(router_result.ood_probe_mean_dist, 6)
                if router_result.ood_probe_mean_dist is not None
                else None
            ),
            "ood_probe_abstain_rate": (
                round(router_result.ood_probe_abstain_rate, 6)
                if router_result.ood_probe_abstain_rate is not None
                else None
            ),
            "ttc_route_n": router_result.ttc_route_n,
            "think_exit": (
                router_result.think_exit.to_json_dict()
                if router_result.think_exit is not None
                else None
            ),
        },
        "eval_gate": eval_summary,
        "artifacts": {
            "layout": layout_norm,
            "strict_code000": bool(strict_code000),
            "output_format": fmt_norm,
            "artifact_version": art_ver,
            "artifact_semver": artifact_semver,
            "hats": hats_path.name if hats_path else None,
            "auto_refusal_embedded": bool(embedded_auto_refusal),
            "gguf": gguf_path.name if gguf_path else None,
            "json": json_path.name if json_path else None,
            "auto_refusal_hats": auto_ref_hats.name if auto_ref_hats else None,
            "auto_refusal_gguf": auto_ref_gguf.name if auto_ref_gguf else None,
            "auto_refusal_json": auto_ref_json.name if auto_ref_json else None,
            "sha256sums": sha256_path.name,
        },
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # ---- SHA256SUMS.txt ----
    sum_files: List[Path] = [report_path]
    for cand in (hats_path, gguf_path, json_path, auto_ref_hats, auto_ref_gguf, auto_ref_json):
        if cand is not None:
            sum_files.append(cand)

    lines = [f"{_sha256_file(p)}  {p.name}" for p in sorted(sum_files, key=lambda x: x.name)]
    sha256_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return PackagedArtifacts(
        out_dir=out_path,
        gguf_path=gguf_path,
        json_path=json_path,
        auto_refusal_gguf_path=auto_ref_gguf,
        auto_refusal_json_path=auto_ref_json,
        report_path=report_path,
        sha256_path=sha256_path,
        hats_path=hats_path,
        auto_refusal_hats_path=auto_ref_hats,
    )


def update_report_and_checksums(artifacts: PackagedArtifacts, eval_summary: Dict[str, Any]) -> None:
    """Attach post-forge dry-eval gate results to ``forge_report.json`` and refresh ``SHA256SUMS.txt``."""
    report = json.loads(artifacts.report_path.read_text(encoding="utf-8"))
    report["eval_gate"] = eval_summary
    artifacts.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sum_files: List[Path] = [artifacts.report_path]
    for cand in (
        artifacts.hats_path,
        artifacts.gguf_path,
        artifacts.json_path,
        artifacts.auto_refusal_hats_path,
        artifacts.auto_refusal_gguf_path,
        artifacts.auto_refusal_json_path,
    ):
        if cand is not None:
            sum_files.append(cand)
    lines = [f"{_sha256_file(p)}  {p.name}" for p in sorted(sum_files, key=lambda x: x.name)]
    artifacts.sha256_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_bundle(
    gguf_path: str | Path,
    *,
    expected_hidden_size: Optional[int] = None,
    expected_hc_streams: Optional[int] = None,
    expected_arch_hint: Optional[str] = None,
    allow_custom_arch_hint: bool = False,
) -> Dict[str, Any]:
    """Verify packaged ``.control-vector.gguf`` + ``.json`` + ``SHA256SUMS.txt`` against Radiance rules.

    Validates:
      - ``controlvector.model_hint`` against ``RADIANCE_ARCH_ID_ALLOWLIST``
      - ``scale <= 16.0`` (slot-upload safe)
      - exact dims for ``router.mu``, ``router.w``, ``router.ood_basis``, ``router.ood_whiten`` (> 0),
        ``direction.<l>`` (finite & matching expected per-layer budget norm), ``target_proj.<l>``,
        and optional ``auto-refusal`` sidecar (stream-mean ``[n_embd]``)
      - ``SHA256SUMS.txt`` digests
    """
    gp = Path(gguf_path)
    if not gp.is_file():
        raise ValueError(f"GGUF file not found: {gp}")
    jp = gp.with_suffix(".json")
    if not jp.is_file():
        raise ValueError(f"JSON sidecar not found: {jp}")

    doc: GgufDocument = read_gguf(gp)
    if doc.metadata.get("general.architecture") != "controlvector":
        raise ValueError(
            f"general.architecture must be 'controlvector', got {doc.metadata.get('general.architecture')!r}"
        )

    model_hint = str(doc.metadata.get("controlvector.model_hint", ""))
    if not allow_custom_arch_hint and model_hint not in RADIANCE_ARCH_ID_ALLOWLIST:
        raise ValueError(
            f"controlvector.model_hint {model_hint!r} is not in Radiance rad_arch_id() allowlist "
            f"{sorted(RADIANCE_ARCH_ID_ALLOWLIST)}"
        )
    if expected_arch_hint and model_hint != expected_arch_hint:
        raise ValueError(
            f"controlvector.model_hint mismatch: got {model_hint!r}, expected {expected_arch_hint!r}"
        )

    sidecar = json.loads(jp.read_text(encoding="utf-8"))
    if sidecar.get("mode") != "cast":
        raise ValueError(f"Expected sidecar mode='cast', got {sidecar.get('mode')!r}")
    scale = float(sidecar.get("scale", 0.0))
    if not np.isfinite(scale) or scale <= 0.0 or scale > RADIANCE_MAX_SLOT_SCALE:
        raise ValueError(
            f"Sidecar scale must be in (0, {RADIANCE_MAX_SLOT_SCALE}] for Radiance slot-upload parity, got {scale}"
        )

    cast = sidecar.get("cast")
    if not isinstance(cast, dict):
        raise ValueError("Missing 'cast' object in JSON sidecar")

    R = int(cast["n_routes"])
    E = int(cast["n_experts"])
    router_layer = int(cast["router_layer"])
    first_l, last_l = [int(x) for x in sidecar["layer_range"]]
    span = last_l - first_l + 1
    if router_layer > first_l:
        raise ValueError(f"cast.router_layer ({router_layer}) must be <= layer_range[0] ({first_l})")

    hf_meta = sidecar.get("hats_forge", {})
    strict_code000 = bool(hf_meta.get("strict_code000", False))
    per_layer_v_norm: Dict[str, float] = hf_meta.get("per_layer_v_norm") or {}
    if strict_code000 and (R > 8 or E > 8):
        raise ValueError(f"strict_code000 bundle has R={R}, E={E} (max 8)")

    if len(cast["router_bias"]) != R:
        raise ValueError("cast.router_bias length != n_routes")
    if len(cast["route_map"]) != R:
        raise ValueError("cast.route_map length != n_routes")
    for row in cast["route_map"]:
        if len(row) != 3 or any(int(e) < -1 or int(e) >= E for e in row):
            raise ValueError(f"Invalid cast.route_map row: {row}")

    etc = cast.get("expert_target_cos")
    if etc is not None:
        if not isinstance(etc, list) or len(etc) != E:
            raise ValueError("cast.expert_target_cos must be a list of length n_experts")
        for ei, entry in enumerate(etc):
            vals = entry if isinstance(entry, list) else [entry]
            if len(vals) not in (1, span):
                raise ValueError(f"expert_target_cos[{ei}] length {len(vals)} not in {{1, {span}}}")
            for v in vals:
                if not np.isfinite(float(v)) or not (0.0 < float(v) < 1.0):
                    raise ValueError(f"expert_target_cos[{ei}] value out of (0, 1): {v}")

    if "ttc_route_n" in cast:
        trn = cast["ttc_route_n"]
        if not isinstance(trn, list) or len(trn) != R or any(not (1 <= int(x) <= 16) for x in trn):
            raise ValueError(f"Invalid cast.ttc_route_n: {trn}")

    # Verify required router tensors
    for req in ("router.mu", "router.w"):
        if req not in doc.tensors:
            raise ValueError(f"Missing required tensor '{req}' in {gp.name}")
        if not np.all(np.isfinite(doc.tensors[req].data)):
            raise ValueError(f"Non-finite value detected in tensor '{req}'")

    hc = expected_hc_streams or int(hf_meta.get("hc_streams", 1))
    if hc > 1 and int(doc.metadata.get("controlvector.per_stream", 0)) != 1:
        raise ValueError("hc_streams > 1 requires GGUF KV controlvector.per_stream = 1")

    if strict_code000:
        for forbidden in ("router.ood_basis", "router.ood_whiten"):
            if forbidden in doc.tensors:
                raise ValueError(f"strict_code000 bundle must not contain '{forbidden}'")
    else:
        if "router.ood_basis" not in doc.tensors:
            raise ValueError(f"Missing required tensor 'router.ood_basis' in {gp.name}")
        if not np.all(np.isfinite(doc.tensors["router.ood_basis"].data)):
            raise ValueError("Non-finite value detected in 'router.ood_basis'")

    if "router.ood_whiten" in doc.tensors:
        wdata = doc.tensors["router.ood_whiten"].data
        if not np.all(np.isfinite(wdata)) or np.any(wdata <= 0.0):
            raise ValueError("router.ood_whiten must be strictly finite and > 0")

    # Determine router width & validate router.mu / router.w / router.ood_basis / router.ood_whiten dims
    mu_dims = doc.tensors["router.mu"].gguf_dims
    w_dims = doc.tensors["router.w"].gguf_dims
    D_infer = expected_hidden_size
    if D_infer is None:
        D_infer = int(mu_dims[0]) if (hc == 1 or len(mu_dims) == 2) else int(mu_dims[0] // hc if mu_dims[0] % hc == 0 else mu_dims[0])

    valid_mu = {(D_infer,)}
    valid_w = {(D_infer, R)}
    if hc > 1:
        valid_mu |= {(D_infer, hc), (hc * D_infer,)}
        valid_w |= {(D_infer, hc * R), (hc * D_infer, R)}
    if mu_dims not in valid_mu:
        raise ValueError(f"router.mu dims {mu_dims} not in {sorted(valid_mu)}")
    if w_dims not in valid_w:
        raise ValueError(f"router.w dims {w_dims} not in {sorted(valid_w)}")

    router_full = (hc > 1) and (mu_dims in {(D_infer, hc), (hc * D_infer,)})
    router_w = (hc * D_infer) if router_full else D_infer

    if "router.ood_basis" in doc.tensors:
        ood_dims = doc.tensors["router.ood_basis"].gguf_dims
        ok_flat = (len(ood_dims) == 2 and ood_dims[0] == router_w and 1 <= ood_dims[1] <= 128)
        ok_c0 = (
            router_full
            and len(ood_dims) == 2
            and ood_dims[0] == D_infer
            and ood_dims[1] >= hc
            and (ood_dims[1] % hc) == 0
            and (ood_dims[1] // hc) <= 128
        )
        if not (ok_flat or ok_c0):
            raise ValueError(
                f"router.ood_basis dims {ood_dims} invalid for router_w={router_w}, D={D_infer}, hc={hc}"
            )

    if "router.ood_whiten" in doc.tensors:
        wh_dims = doc.tensors["router.ood_whiten"].gguf_dims
        ok_wh_1d = (len(wh_dims) == 1 and wh_dims[0] == router_w)
        ok_wh_2d = (router_full and len(wh_dims) == 2 and wh_dims == (D_infer, hc))
        if not (ok_wh_1d or ok_wh_2d):
            raise ValueError(f"router.ood_whiten dims {wh_dims} invalid for router_w={router_w}, hc={hc}")

    # Verify per-layer direction.<l> and optional target_proj.<l> tensors
    for l in range(first_l, last_l + 1):
        tname = f"direction.{l}"
        if tname not in doc.tensors:
            raise ValueError(f"Missing tensor '{tname}' for layer_range [{first_l}, {last_l}]")
        rec = doc.tensors[tname]
        if not np.all(np.isfinite(rec.data)):
            raise ValueError(f"Non-finite value detected in '{tname}'")
        if len(rec.gguf_dims) != 2:
            raise ValueError(f"'{tname}' must be 2D, got dims {rec.gguf_dims}")

        valid_dims = {(D_infer, E)}
        if hc > 1:
            valid_dims.add((D_infer, hc * E))
            valid_dims.add((hc * D_infer, E))
        if rec.gguf_dims not in valid_dims:
            raise ValueError(f"'{tname}' has GGUF dims {rec.gguf_dims}, expected one of {sorted(valid_dims)}")

        exp_norm = float(per_layer_v_norm.get(str(l), 1.0))
        if hc > 1 and rec.gguf_dims == (hc * D_infer, E):
            _assert_norm_matrix(rec.data.reshape(E, hc, D_infer), expected_norm=exp_norm, label=tname)
        else:
            _assert_norm_matrix(rec.data, expected_norm=exp_norm, label=tname)

        tp_name = f"target_proj.{l}"
        if tp_name in doc.tensors:
            tp_rec = doc.tensors[tp_name]
            if not np.all(np.isfinite(tp_rec.data)):
                raise ValueError(f"Non-finite value in '{tp_name}'")
            ok_1d = (len(tp_rec.gguf_dims) == 1 and tp_rec.gguf_dims[0] == E)
            ok_2d = (
                len(tp_rec.gguf_dims) == 2
                and tp_rec.gguf_dims[1] == E
                and tp_rec.gguf_dims[0] in ({1, hc} if hc > 1 else {1})
            )
            if not (ok_1d or ok_2d):
                raise ValueError(
                    f"'{tp_name}' has invalid GGUF dims {tp_rec.gguf_dims} (expected ({E},) or (1|{hc}, {E}))"
                )

    # Verify standalone auto-refusal sidecar if present
    stem_base = gp.name.replace(".control-vector.gguf", "")
    ref_gguf = gp.parent / f"{stem_base}-auto-refusal.control-vector.gguf"
    if ref_gguf.is_file():
        ref_doc = read_gguf(ref_gguf)
        for req in ("condition.w", "condition.mu"):
            if req not in ref_doc.tensors:
                raise ValueError(f"auto-refusal GGUF missing '{req}'")
            if ref_doc.tensors[req].gguf_dims != (D_infer,):
                raise ValueError(
                    f"auto-refusal '{req}' dims {ref_doc.tensors[req].gguf_dims} != ({D_infer},) "
                    "(must always be stream-averaged [n_embd] per Radiance cvec.cpp:1851)"
                )

    # Verify SHA256SUMS.txt if present alongside GGUF
    sha_path = gp.parent / "SHA256SUMS.txt"
    checked_sums = 0
    if sha_path.is_file():
        for line in sha_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            digest, fname = line.split(None, 1)
            fpath = gp.parent / fname.strip()
            if not fpath.is_file():
                raise ValueError(f"SHA256SUMS references missing file: {fname}")
            actual = _sha256_file(fpath)
            if actual != digest:
                raise ValueError(f"SHA256 mismatch for {fname}: expected {digest}, got {actual}")
            checked_sums += 1

    return {
        "gguf_path": str(gp),
        "json_path": str(jp),
        "model_hint": model_hint,
        "n_tensors": len(doc.tensors),
        "layer_range": [first_l, last_l],
        "scale": scale,
        "n_routes": R,
        "n_experts": E,
        "hc_streams": hc,
        "strict_code000": strict_code000,
        "sha256_verified_files": checked_sums,
    }
