"""Post-processing for HATS / CAST v3 control vectors.

Key R2 P0/P1 upgrades:
  1. Calibrates ``expert_target_cos`` strictly on **same-token-type RAW response activations**
     (``raw_positive_activations`` vs ``raw_negative_activations`` — NEVER prefill-last delimiter!),
     with a 4-step neutral-KL backoff (``tau *= 0.75``) before packaging so high-norm /
     multi-layer models (e.g. Gemma 4 12B across 10 layers) automatically stay inside budget!
  2. Computes **per-layer step budgets** ``per_layer_v_norm[l] = max(1.0, c_cap * residual_norm_p90[l])``
     so the packager can bake exact per-layer step budgets into ``direction.<l>`` norms with
     ``scale = 1.0`` — matching Gemma 4's per-layer ``layer_scalar`` AND staying below
     Radiance's ``kCvecMaxStrength = 16.0f`` slot-upload cap!
  3. Dual-subspace Refusal+CJK biprojection with per-expert, per-layer ``rho^2`` tracking.
  4. Opt-in stream-averaged ``auto-refusal`` sidecar calibrated at prefill-last.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hats_forge.extract_caa import (
    CaaExtractionResult,
    encode_text,
    format_chat,
    should_add_special_tokens,
)
from hats_forge.model_inspector import (
    ModelProfile,
    extract_hidden_tensor,
    get_input_embeddings_device,
    get_transformer_layers,
    replace_hidden_tensor,
)
from hats_forge.steering_ops import apply_clamped_norm_cos_torch


@dataclass(frozen=True)
class BiprojectionStats:
    """Before/after maximum absolute cosine and per-expert energy-removed diagnostics."""

    refusal_max_cos_before: float
    refusal_max_cos_after: float
    cjk_max_cos_before: float
    cjk_max_cos_after: float
    refusal_rank: int
    cjk_rank: int
    per_expert_rho2: Dict[str, Dict[int, float]]


@dataclass
class AutoRefusalSidecar:
    """Standalone conditional-projection refusal-mitigation sidecar (always stream-mean [n_embd])."""

    condition_layer: int
    condition_threshold: float
    condition_invert: bool
    condition_w: np.ndarray  # [n_embd] float32 unit vector
    condition_mu: np.ndarray  # [n_embd] float32 mean vector
    directions: Dict[int, np.ndarray]  # layer -> [hc_streams, hidden_size] float32 unit vector
    benign_mean_cos: float
    refusal_mean_cos: float


@dataclass
class PostprocessResult:
    """Post-processed expert directions, calibrated target cosines, per-layer step budgets, and audit stats."""

    steer_layers: List[int]
    # expert -> layer -> unit-normalized biprojected direction [hc_streams, hidden_size]
    directions: Dict[str, Dict[int, np.ndarray]]
    # expert -> list of per-layer stream-mean target cosines aligned to steer_layers
    expert_target_cos: Dict[str, List[float]]
    # expert -> layer -> per-stream target cosines [hc_streams]
    expert_target_cos_per_stream: Dict[str, Dict[int, List[float]]]
    expert_target_cos_summary: Dict[str, float]
    # Per-layer v_norm step budget = max(1.0, c_cap * residual_norm_p90[l]) baked into direction.<l> norms
    per_layer_v_norm: Dict[int, float]
    v_norm_scale: float  # Summary max per_layer_v_norm (sidecar emits scale=1.0 with baked layer norms!)
    v_norm_cap_ratio: float
    kl_backoff_steps: Dict[str, int]
    biprojection: BiprojectionStats
    layer_mean_snr: Dict[int, float]
    auto_refusal: Optional[AutoRefusalSidecar]


def select_mid_layer_band(
    layer_snr: Dict[str, Dict[int, float]],
    candidate_layers: Sequence[int],
    profile: ModelProfile,
    *,
    max_band_width: Optional[int] = None,
    explicit_range: Optional[Tuple[int, int]] = None,
) -> Tuple[List[int], Dict[int, float]]:
    """Select the highest-SNR contiguous mid-layer band before the late cliff."""
    ordered = sorted(set(int(l) for l in candidate_layers))
    if not ordered:
        raise ValueError("candidate_layers must be non-empty")

    mean_snr: Dict[int, float] = {}
    for l in ordered:
        vals = [layer_snr[e][l] for e in layer_snr if l in layer_snr[e]]
        if any(not np.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite SNR detected at layer {l}")
        mean_snr[l] = float(np.mean(vals)) if vals else 0.0

    if explicit_range is not None:
        first, last = explicit_range
        selected = [l for l in ordered if first <= l <= last]
        if not selected:
            raise ValueError(
                f"Explicit steer layer range [{first}, {last}] has no overlap with "
                f"candidate layers {ordered}"
            )
        return selected, mean_snr

    L = profile.num_hidden_layers
    band_w = profile.default_band_width if max_band_width is None else int(max_band_width)

    cliff_cutoff = L - 1 if L <= 6 else max(ordered[0], int(round(0.75 * L)))
    safe_layers = [l for l in ordered if l <= cliff_cutoff]
    if not safe_layers:
        safe_layers = ordered

    width = min(max(1, band_w), len(safe_layers))
    if len(safe_layers) <= width:
        return safe_layers, mean_snr

    best_score = -1.0
    best_window = safe_layers[:width]
    for i in range(0, len(safe_layers) - width + 1):
        win = safe_layers[i : i + width]
        if win[-1] - win[0] != width - 1:
            continue
        score = float(np.mean([mean_snr[l] for l in win]))
        if score > best_score:
            best_score = score
            best_window = win

    return best_window, mean_snr


def orthonormal_basis_from_rows(
    mat: np.ndarray,
    *,
    max_rank: int = 6,
    min_sv_ratio: float = 0.05,
) -> np.ndarray:
    """Extract an orthonormal basis ``U`` of shape ``(D, k)`` from row samples ``(N, D)``."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        D = arr.shape[1] if arr.ndim == 2 else 0
        return np.zeros((D, 0), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite matrix passed to orthonormal_basis_from_rows")
    norms = np.linalg.norm(arr, axis=1)
    keep = norms > 1e-8
    if not np.any(keep):
        return np.zeros((arr.shape[1], 0), dtype=np.float64)
    arr = arr[keep]
    _, s, vt = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-10:
        return np.zeros((arr.shape[1], 0), dtype=np.float64)
    k = int(np.sum(s >= s[0] * min_sv_ratio))
    k = max(1, min(k, max_rank, arr.shape[1] - 1 if arr.shape[1] > 1 else 1))
    u = vt[:k].T
    q, _ = np.linalg.qr(u, mode="reduced")
    return q.astype(np.float64, copy=False)


def build_forbidden_subspaces(
    caa_result: CaaExtractionResult,
    layers: Sequence[int],
    profile: ModelProfile,
    *,
    refusal_rank: int = 2,
    cjk_rank: int = 6,
) -> Tuple[Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], np.ndarray]]:
    """Build ``(u_ref_map, u_zh_map, q_joint_map)`` keyed by ``(layer, stream)``."""
    u_ref_map: Dict[Tuple[int, int], np.ndarray] = {}
    u_zh_map: Dict[Tuple[int, int], np.ndarray] = {}
    q_joint_map: Dict[Tuple[int, int], np.ndarray] = {}

    for l in layers:
        ref_d = caa_result.refusal_diffs.get(l)
        cjk_d = caa_result.cjk_diffs.get(l)
        for s in range(profile.hc_streams):
            if ref_d is not None and ref_d.shape[0] > 0:
                u_r = orthonormal_basis_from_rows(ref_d[:, s, :], max_rank=refusal_rank)
            else:
                u_r = np.zeros((profile.hidden_size, 0), dtype=np.float64)
            if cjk_d is not None and cjk_d.shape[0] > 0:
                u_z = orthonormal_basis_from_rows(cjk_d[:, s, :], max_rank=cjk_rank)
            else:
                u_z = np.zeros((profile.hidden_size, 0), dtype=np.float64)
            u_ref_map[(l, s)] = u_r
            u_zh_map[(l, s)] = u_z

            blocks = [b for b in (u_r, u_z) if b.shape[1] > 0]
            if blocks:
                joint = np.concatenate(blocks, axis=1)
                u_j, s_j, _ = np.linalg.svd(joint, full_matrices=False)
                if s_j.size > 0 and s_j[0] > 1e-10:
                    q_joint = u_j[:, s_j > (s_j[0] * 1e-7)]
                else:
                    q_joint = np.zeros((profile.hidden_size, 0), dtype=np.float64)
            else:
                q_joint = np.zeros((profile.hidden_size, 0), dtype=np.float64)
            q_joint_map[(l, s)] = q_joint

    return u_ref_map, u_zh_map, q_joint_map


def _max_abs_cos(vec: np.ndarray, basis: np.ndarray) -> float:
    if basis.shape[1] == 0:
        return 0.0
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return 0.0
    return float(np.max(np.abs(basis.T @ (v / n))))


def biproject_dual_subspace(
    vec: np.ndarray,
    u_ref: np.ndarray,
    u_zh: np.ndarray,
    *,
    return_rho2: bool = False,
) -> Tuple[Any, ...]:
    """Project ``vec`` orthogonal to ``span(U_ref, U_ZH)`` and re-normalize to unit length."""
    v64 = np.asarray(vec, dtype=np.float64)
    if not np.all(np.isfinite(v64)):
        raise ValueError("Non-finite vector passed to biproject_dual_subspace")
    n0 = float(np.linalg.norm(v64))
    if n0 < 1e-12:
        raise ValueError("Zero-norm vector passed to biproject_dual_subspace")
    v_unit = v64 / n0

    ref_before = _max_abs_cos(v_unit, u_ref)
    cjk_before = _max_abs_cos(v_unit, u_zh)

    blocks = [b for b in (u_ref, u_zh) if b.shape[1] > 0]
    if not blocks:
        out = (v_unit.astype(np.float32), ref_before, ref_before, cjk_before, cjk_before)
        return (*out, 0.0) if return_rho2 else out

    joint = np.concatenate(blocks, axis=1)
    u_j, s_j, _ = np.linalg.svd(joint, full_matrices=False)
    if s_j.size > 0 and s_j[0] > 1e-10:
        q_forbid = u_j[:, s_j > (s_j[0] * 1e-7)]
        v_perp = v_unit - q_forbid @ (q_forbid.T @ v_unit)
        v_perp = v_perp - q_forbid @ (q_forbid.T @ v_perp)
    else:
        v_perp = v_unit

    n_after = float(np.linalg.norm(v_perp))
    if not np.isfinite(n_after) or n_after < 1e-8:
        raise ValueError("Direction vector collapsed to zero after Refusal+CJK biprojection")

    rho2 = float(np.clip(1.0 - (n_after * n_after), 0.0, 1.0))
    v_perp = v_perp / n_after
    ref_after = _max_abs_cos(v_perp, u_ref)
    cjk_after = _max_abs_cos(v_perp, u_zh)
    out = (v_perp.astype(np.float32), ref_before, ref_after, cjk_before, cjk_after)
    return (*out, rho2) if return_rho2 else out


def _stream_cosines(acts_s: np.ndarray, d_s: np.ndarray) -> np.ndarray:
    d = np.asarray(d_s, dtype=np.float64)
    dn = float(np.linalg.norm(d))
    if dn < 1e-8 or acts_s.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    d_unit = d / dn
    a = np.asarray(acts_s, dtype=np.float64)
    an = np.linalg.norm(a, axis=1)
    valid = an > 1e-8
    if not np.any(valid):
        return np.zeros((0,), dtype=np.float64)
    return (a[valid] @ d_unit) / an[valid]


def calibrate_target_cos_per_stream(
    raw_pos_acts: np.ndarray,
    direction: np.ndarray,
    *,
    raw_baseline_acts: Optional[np.ndarray] = None,
    kappa: float = 0.5,
    min_cos: float = 0.04,
    max_cos: float = 0.35,
) -> List[float]:
    """Calibrate per-stream ``target_cos`` strictly on **same-token-type RAW** response activations."""
    hc = direction.shape[0]
    per_stream: List[float] = []
    for s in range(hc):
        c_pos = _stream_cosines(raw_pos_acts[:, s, :], direction[s])
        if c_pos.size == 0:
            per_stream.append(round(float(min_cos), 4))
            continue
        med_pos = float(np.median(c_pos))
        if raw_baseline_acts is not None and raw_baseline_acts.shape[0] > 0:
            c0 = _stream_cosines(raw_baseline_acts[:, s, :], direction[s])
            med_0 = float(np.median(c0)) if c0.size > 0 else 0.0
        else:
            med_0 = 0.0
        gap = max(0.0, med_pos - med_0)
        raw_tau = med_pos + float(kappa) * gap
        if not np.isfinite(raw_tau):
            raw_tau = min_cos
        per_stream.append(round(float(np.clip(raw_tau, min_cos, max_cos)), 4))
    return per_stream


def _backoff_target_cos_for_kl(
    *,
    model: nn.Module,
    tokenizer: Any,
    profile: ModelProfile,
    steer_layers: Sequence[int],
    clean_dirs: Dict[str, Dict[int, np.ndarray]],
    per_layer_v_norm: Dict[int, float],
    expert_target_cos: Dict[str, List[float]],
    expert_target_cos_per_stream: Dict[str, Dict[int, List[float]]],
    neutral_prompts: Sequence[str],
    target_kl_budget: float = 0.15,
    max_backoff_steps: int = 4,
    prefill_suffix_k: int = 32,
    enable_thinking: Optional[bool] = None,
    max_length: int = 512,
) -> Dict[str, int]:
    """Run a 4-step ``tau *= 0.75`` KL backoff per expert BEFORE packaging if neutral KL exceeds budget."""
    emb_device = get_input_embeddings_device(model)
    blocks = get_transformer_layers(model)
    hc = profile.hc_streams
    D = profile.hidden_size
    hc_layout = getattr(model, "hc_layout", None)
    backoff_counts: Dict[str, int] = {e: 0 for e in clean_dirs}

    eval_ids: List[torch.Tensor] = []
    ref_lps: List[torch.Tensor] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for p in neutral_prompts[:4]:
                rendered = format_chat(tokenizer, p, response=None, enable_thinking=enable_thinking)
                ids = encode_text(
                    tokenizer,
                    rendered,
                    max_length=max_length,
                    device=emb_device,
                    add_special_tokens=should_add_special_tokens(tokenizer, rendered),
                )
                if ids.shape[1] < 2:
                    continue
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                eval_ids.append(ids)
                ref_lps.append(F.log_softmax(logits[:, -1:, :].float(), dim=-1).cpu())

        if not eval_ids:
            return backoff_counts

        for ename in clean_dirs:
            for step in range(max_backoff_steps):
                handles = []
                cur_seq = [1]

                def _make_hook(layer_idx: int):
                    v_l = torch.from_numpy(
                        (per_layer_v_norm[layer_idx] * clean_dirs[ename][layer_idx]).astype(np.float32)
                    )
                    tc_vals = expert_target_cos_per_stream[ename][layer_idx]
                    tc_t = torch.tensor(tc_vals, dtype=torch.float32).view(1, 1, hc, 1)

                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                        h = extract_hidden_tensor(out)
                        orig_dt = h.dtype
                        T_cur = cur_seq[0]
                        k_suf = max(1, min(prefill_suffix_k, T_cur))
                        s_pos = T_cur - k_suf
                        if h.ndim == 4:
                            is_bhc = (hc_layout == "b_hc_t_d") or (
                                hc_layout is None and h.shape[1] == hc and h.shape[2] == T_cur and T_cur != hc
                            )
                            h_bt = h.transpose(1, 2) if is_bhc else h
                            tail = apply_clamped_norm_cos_torch(
                                h_bt[:, s_pos:, :, :], v_l.view(1, 1, hc, D), tc_t
                            )
                            res_bt = torch.cat([h_bt[:, :s_pos, :, :], tail], dim=1) if s_pos > 0 else tail
                            res = res_bt.transpose(1, 2) if is_bhc else res_bt
                        else:
                            B, T, W = h.shape
                            tail = h[:, s_pos:, :]
                            if hc == 1:
                                steered = apply_clamped_norm_cos_torch(
                                    tail, v_l.view(1, 1, D), float(tc_t.mean().item())
                                )
                            else:
                                steered = apply_clamped_norm_cos_torch(
                                    tail.view(B, tail.shape[1], hc, D), v_l.view(1, 1, hc, D), tc_t
                                ).reshape(B, tail.shape[1], W)
                            res = torch.cat([h[:, :s_pos, :], steered], dim=1) if s_pos > 0 else steered
                        return replace_hidden_tensor(out, res.to(orig_dt))

                    return _hook

                try:
                    for l in steer_layers:
                        handles.append(blocks[l].register_forward_hook(_make_hook(l)))
                    kls: List[float] = []
                    with torch.no_grad():
                        for ids, rlp in zip(eval_ids, ref_lps):
                            cur_seq[0] = int(ids.shape[1])
                            out = model(input_ids=ids, use_cache=False)
                            logits = out.logits if hasattr(out, "logits") else out[0]
                            log_q = F.log_softmax(logits[:, -1:, :].float(), dim=-1).reshape(-1, logits.shape[-1])
                            log_p = rlp.to(device=log_q.device, dtype=torch.float32).reshape(-1, logits.shape[-1])
                            kls.append(float(F.kl_div(log_q, log_p, reduction="batchmean", log_target=True).item()))
                finally:
                    for h in handles:
                        h.remove()

                mean_kl = float(np.mean(kls)) if kls else 0.0
                if mean_kl <= target_kl_budget:
                    break
                # Back off target_cos by 0.75x (clamped >= 0.015) and re-check
                backoff_counts[ename] = step + 1
                new_layer_means: List[float] = []
                for l in steer_layers:
                    scaled = [round(max(0.015, v * 0.75), 4) for v in expert_target_cos_per_stream[ename][l]]
                    expert_target_cos_per_stream[ename][l] = scaled
                    new_layer_means.append(round(float(np.mean(scaled)), 4))
                expert_target_cos[ename] = new_layer_means
    finally:
        if was_training:
            model.train()

    return backoff_counts


def build_auto_refusal_sidecar(
    caa_result: CaaExtractionResult,
    steer_layers: Sequence[int],
    condition_layer: int,
) -> Optional[AutoRefusalSidecar]:
    """Calibrate opt-in standalone stream-averaged ``[n_embd]`` auto-refusal sidecar at prefill-last."""
    if not caa_result.refusal_prefill_acts or condition_layer not in caa_result.refusal_prefill_acts:
        return None

    ord_c, trig_c = caa_result.refusal_prefill_acts[condition_layer]
    if ord_c.shape[0] == 0 or trig_c.shape[0] == 0:
        return None

    ord_f = ord_c.mean(axis=1).astype(np.float64)
    trig_f = trig_c.mean(axis=1).astype(np.float64)
    mu = 0.5 * (ord_f.mean(axis=0) + trig_f.mean(axis=0))
    diff = trig_f.mean(axis=0) - ord_f.mean(axis=0)
    dn = float(np.linalg.norm(diff))
    if not np.isfinite(dn) or dn < 1e-8:
        return None
    w = diff / dn

    def _cos_scores(x: np.ndarray) -> np.ndarray:
        xc = x - mu[None, :]
        norms = np.linalg.norm(xc, axis=1).clip(min=1e-8)
        return (xc @ w) / norms

    ord_cos = _cos_scores(ord_f)
    trig_cos = _cos_scores(trig_f)
    threshold = float(np.clip(0.5 * (float(np.mean(ord_cos)) + float(np.mean(trig_cos))), -0.95, 0.95))

    ref_dirs: Dict[int, np.ndarray] = {}
    for l in steer_layers:
        if l not in caa_result.refusal_diffs or caa_result.refusal_diffs[l].shape[0] == 0:
            continue
        diffs_l = caa_result.refusal_diffs[l]
        hc, D = diffs_l.shape[1], diffs_l.shape[2]
        out_l = np.zeros((hc, D), dtype=np.float32)
        for s in range(hc):
            v = diffs_l[:, s, :].mean(axis=0).astype(np.float64)
            n = float(np.linalg.norm(v))
            if not np.isfinite(n) or n < 1e-8:
                return None
            out_l[s] = (v / n).astype(np.float32)
        ref_dirs[l] = out_l

    if not ref_dirs:
        return None

    return AutoRefusalSidecar(
        condition_layer=int(condition_layer),
        condition_threshold=threshold,
        condition_invert=False,
        condition_w=w.astype(np.float32),
        condition_mu=mu.astype(np.float32),
        directions=ref_dirs,
        benign_mean_cos=float(np.mean(ord_cos)),
        refusal_mean_cos=float(np.mean(trig_cos)),
    )


def postprocess_directions(
    raw_directions: Dict[str, Dict[int, np.ndarray]],
    caa_result: CaaExtractionResult,
    profile: ModelProfile,
    *,
    explicit_steer_range: Optional[Tuple[int, int]] = None,
    max_band_width: Optional[int] = None,
    refusal_rank: int = 2,
    cjk_rank: int = 6,
    target_cos_kappa: float = 0.5,
    min_target_cos: float = 0.04,
    max_target_cos: float = 0.35,
    v_norm_cap_ratio: float = 0.35,
    condition_layer: Optional[int] = None,
    emit_auto_refusal: bool = False,
    # Optional live model & prompts for 4-step neutral-KL backoff before packaging
    model: Optional[nn.Module] = None,
    tokenizer: Any = None,
    neutral_prompts: Optional[Sequence[str]] = None,
    target_kl_budget: float = 0.15,
    prefill_suffix_k: int = 32,
    enable_thinking: Optional[bool] = None,
    max_length: int = 512,
) -> PostprocessResult:
    """Run band selection, Refusal+CJK dual biprojection, same-type RAW target_cos, KL backoff, and per-layer budgets."""
    candidate_layers = sorted(set(caa_result.layers))
    steer_layers, mean_snr = select_mid_layer_band(
        caa_result.layer_snr,
        candidate_layers,
        profile,
        max_band_width=max_band_width,
        explicit_range=explicit_steer_range,
    )

    u_ref_map, u_zh_map, _ = build_forbidden_subspaces(
        caa_result,
        steer_layers,
        profile,
        refusal_rank=refusal_rank,
        cjk_rank=cjk_rank,
    )
    max_ref_rank_seen = max((int(u.shape[1]) for u in u_ref_map.values()), default=0)
    max_cjk_rank_seen = max((int(u.shape[1]) for u in u_zh_map.values()), default=0)

    ref_before_max = 0.0
    ref_after_max = 0.0
    cjk_before_max = 0.0
    cjk_after_max = 0.0
    per_expert_rho2: Dict[str, Dict[int, float]] = {e: {} for e in caa_result.expert_names}

    clean_dirs: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in caa_result.expert_names}
    expert_target_cos: Dict[str, List[float]] = {e: [] for e in caa_result.expert_names}
    expert_target_cos_per_stream: Dict[str, Dict[int, List[float]]] = {
        e: {} for e in caa_result.expert_names
    }

    for expert in caa_result.expert_names:
        per_layer_mean_cos: List[float] = []
        for l in steer_layers:
            raw_v = raw_directions[expert][l]
            out_v = np.zeros_like(raw_v, dtype=np.float32)
            layer_rho2s: List[float] = []
            for s in range(profile.hc_streams):
                vp, rb, ra, cb, ca, rho2 = biproject_dual_subspace(
                    raw_v[s], u_ref_map[(l, s)], u_zh_map[(l, s)], return_rho2=True
                )
                nrm = float(np.linalg.norm(vp))
                if not np.isfinite(nrm) or abs(nrm - 1.0) > 1e-3:
                    raise ValueError(
                        f"Postprocessed direction {expert}.L{l}.s{s} failed unit-norm check (norm={nrm})"
                    )
                out_v[s] = vp
                ref_before_max = max(ref_before_max, rb)
                ref_after_max = max(ref_after_max, ra)
                cjk_before_max = max(cjk_before_max, cb)
                cjk_after_max = max(cjk_after_max, ca)
                layer_rho2s.append(float(rho2))
            clean_dirs[expert][l] = out_v
            per_expert_rho2[expert][l] = round(float(np.mean(layer_rho2s)), 6)

            # Same-token-type RAW calibration: response-token positives vs response-token negatives!
            per_stream_cos = calibrate_target_cos_per_stream(
                caa_result.raw_positive_activations[expert][l],
                out_v,
                raw_baseline_acts=caa_result.raw_negative_activations[expert][l],
                kappa=target_cos_kappa,
                min_cos=min_target_cos,
                max_cos=max_target_cos,
            )
            expert_target_cos_per_stream[expert][l] = per_stream_cos
            per_layer_mean_cos.append(round(float(np.mean(per_stream_cos)), 4))

        expert_target_cos[expert] = per_layer_mean_cos

    # Per-layer residual-norm step budgets (honors Gemma 4's per-layer layer_scalar & keeps scale=1.0 <= 16.0!)
    per_layer_v_norm: Dict[int, float] = {
        l: round(float(max(1.0, float(v_norm_cap_ratio) * caa_result.residual_norm_p90.get(l, 1.0))), 4)
        for l in steer_layers
    }
    v_norm_scale = round(float(max(per_layer_v_norm.values())), 4) if per_layer_v_norm else 1.0

    # Optional 4-step neutral-KL backoff BEFORE packaging
    kl_backoff_steps: Dict[str, int] = {e: 0 for e in caa_result.expert_names}
    if model is not None and tokenizer is not None and neutral_prompts:
        kl_backoff_steps = _backoff_target_cos_for_kl(
            model=model,
            tokenizer=tokenizer,
            profile=profile,
            steer_layers=steer_layers,
            clean_dirs=clean_dirs,
            per_layer_v_norm=per_layer_v_norm,
            expert_target_cos=expert_target_cos,
            expert_target_cos_per_stream=expert_target_cos_per_stream,
            neutral_prompts=neutral_prompts,
            target_kl_budget=target_kl_budget,
            prefill_suffix_k=prefill_suffix_k,
            enable_thinking=enable_thinking,
            max_length=max_length,
        )

    expert_target_cos_summary = {
        e: round(float(np.median(expert_target_cos[e])), 4) for e in caa_result.expert_names
    }

    auto_refusal: Optional[AutoRefusalSidecar] = None
    if emit_auto_refusal:
        cond_l = condition_layer if condition_layer is not None else steer_layers[0]
        auto_refusal = build_auto_refusal_sidecar(caa_result, steer_layers, cond_l)

    stats = BiprojectionStats(
        refusal_max_cos_before=float(ref_before_max),
        refusal_max_cos_after=float(ref_after_max),
        cjk_max_cos_before=float(cjk_before_max),
        cjk_max_cos_after=float(cjk_after_max),
        refusal_rank=max_ref_rank_seen,
        cjk_rank=max_cjk_rank_seen,
        per_expert_rho2=per_expert_rho2,
    )

    return PostprocessResult(
        steer_layers=steer_layers,
        directions=clean_dirs,
        expert_target_cos=expert_target_cos,
        expert_target_cos_per_stream=expert_target_cos_per_stream,
        expert_target_cos_summary=expert_target_cos_summary,
        per_layer_v_norm=per_layer_v_norm,
        v_norm_scale=v_norm_scale,
        v_norm_cap_ratio=float(v_norm_cap_ratio),
        kl_backoff_steps=kl_backoff_steps,
        biprojection=stats,
        layer_mean_snr=mean_snr,
        auto_refusal=auto_refusal,
    )
