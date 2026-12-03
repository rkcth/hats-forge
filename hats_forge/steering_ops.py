"""Runtime-exact PyTorch & NumPy mirrors of Radiance CAST v3 kernels.

Implements bit-exact Python equivalents of:
  - ``RAD_STEER_CLAMPED_NORM_COS`` (``mode == 3``) from Radiance's
    ``r4d_hc_bf16.hip`` / ``ref_hc.cpp``:
      proj   = <h, v> / ||v||
      t_star = target_cos * ||h||
      delta  = clamp(t_star - proj, 0.0, ||v||)
      step   = delta / ||v||
      h'     = (h + step * v) * (||h|| / ||h + step * v||)
    Always computed in FP32 before casting back to ``h.dtype``.
  - ``hc_cast_route_kernel``: centered unit-normalized Ridge scoring +
    optional Rank-R SVD OOD subspace & diagonal whitening abstention on
    **raw (un-Winsorized)** hidden states.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


def apply_clamped_norm_cos_torch(
    hidden: torch.Tensor,
    direction_v: torch.Tensor,
    target_cos: torch.Tensor | float,
    *,
    eps: float = 1e-24,
) -> torch.Tensor:
    """Differentiable FP32 implementation of Radiance ``RAD_STEER_CLAMPED_NORM_COS``.

    Args:
        hidden: Residual tensor of shape ``(..., D)`` (any floating dtype, e.g. BF16/FP32).
        direction_v: Steering vector ``v = scale * d_unit`` broadcastable to ``hidden``
            (``||v||_2`` acts as the maximum step budget ``v_norm``).
        target_cos: Scalar or tensor broadcastable to ``hidden[..., :1]`` giving desired
            cosine similarity ``<h', d> / ||h'||``.
        eps: Numerical floor matching Radiance ``1e-24f``.

    Returns:
        Steered tensor with identical shape and dtype to ``hidden``, preserving ``||h||_2``.
    """
    orig_dtype = hidden.dtype
    h = hidden.float()
    v = direction_v.to(device=h.device, dtype=torch.float32)

    h_sq = (h * h).sum(dim=-1, keepdim=True)
    v_sq = (v * v).sum(dim=-1, keepdim=True)
    hv = (h * v).sum(dim=-1, keepdim=True)

    valid = (h_sq > eps) & (v_sq > eps)
    h_norm = torch.sqrt(torch.clamp(h_sq, min=eps))
    v_norm = torch.sqrt(torch.clamp(v_sq, min=eps))

    proj = hv / v_norm
    if isinstance(target_cos, torch.Tensor):
        t_cos = target_cos.to(device=h.device, dtype=torch.float32)
        while t_cos.ndim < h_norm.ndim:
            t_cos = t_cos.unsqueeze(-1)
    else:
        t_cos = float(target_cos)

    t_star = t_cos * h_norm
    # One-sided clamped step budget: 0 <= delta <= ||v||_2
    delta = torch.clamp(t_star - proj, min=0.0)
    delta = torch.minimum(delta, v_norm)
    step = torch.where(valid, delta / v_norm, torch.zeros_like(delta))

    post_sq = torch.clamp(h_sq + 2.0 * delta * proj + delta * delta, min=eps)
    renorm = torch.where(valid & (delta > 0.0), h_norm * torch.rsqrt(post_sq), torch.ones_like(h_norm))

    steered = (h + step * v) * renorm
    return steered.to(dtype=orig_dtype)


def apply_clamped_norm_cos_np(
    hidden: np.ndarray,
    direction_v: np.ndarray,
    target_cos: np.ndarray | float,
    *,
    simulate_bf16: bool = False,
    eps: float = 1e-24,
) -> np.ndarray:
    """Exact NumPy mirror of Radiance ``RAD_STEER_CLAMPED_NORM_COS`` (``mode == 3``)."""
    h_t = torch.from_numpy(np.asarray(hidden, dtype=np.float32))
    v_t = torch.from_numpy(np.asarray(direction_v, dtype=np.float32))
    if simulate_bf16:
        h_t = h_t.to(torch.bfloat16)
    tc = (
        torch.from_numpy(np.asarray(target_cos, dtype=np.float32))
        if isinstance(target_cos, np.ndarray)
        else float(target_cos)
    )
    out = apply_clamped_norm_cos_torch(h_t, v_t, tc, eps=eps)
    return out.float().numpy()


@dataclass(frozen=True)
class RuntimeRouteDecision:
    """Exact result of Radiance ``hc_cast_route_kernel`` on a batch of raw states."""

    route_ids: np.ndarray       # [N] int64 (-1 if abstained via OOD or min_margin)
    top1_ids: np.ndarray        # [N] int64 (argmax before abstention)
    scores: np.ndarray          # [N, R] float32
    margins: np.ndarray         # [N] float32 (top1 - top2)
    ood_distances: np.ndarray   # [N] float32
    ood_abstained: np.ndarray   # [N] bool
    margin_abstained: np.ndarray  # [N] bool


def route_and_ood_np(
    h_raw: np.ndarray,
    mu: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    ood_basis: Optional[np.ndarray] = None,
    ood_max_dist: float = 0.0,
    ood_whiten: Optional[np.ndarray] = None,
    ood_whiten_mode: str = "none",
    min_margin: float = 0.0,
) -> RuntimeRouteDecision:
    """Bit-exact mirror of Radiance ``hc_cast_route_kernel`` on raw (un-Winsorized) ``h``.

    Args:
        h_raw: Raw activations of shape ``(N, router_w)`` (float32).
        mu: Router mean ``(router_w,)``.
        weights: Router projection matrix ``(R, router_w)``.
        bias: Router biases ``(R,)``.
        ood_basis: Optional orthonormal OOD rows ``(ood_rank, router_w)``.
        ood_max_dist: Abstention threshold ``tau_ood`` (active when ``> 0``).
        ood_whiten: Optional positive whitening weights ``(router_w,)``.
        ood_whiten_mode: ``"none"``, ``"diag_inv_std"``, or ``"diag_mahalanobis"``.
        min_margin: Optional top1-top2 margin abstention threshold.
    """
    X = np.asarray(h_raw, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    mu32 = np.asarray(mu, dtype=np.float32).reshape(-1)
    W32 = np.asarray(weights, dtype=np.float32)
    b32 = np.asarray(bias, dtype=np.float32).reshape(-1)

    diff = X - mu32[None, :]
    ss = np.sum(diff * diff, axis=1, dtype=np.float64)
    inv_norm = (1.0 / np.sqrt(ss + 1e-12)).astype(np.float32)
    z = diff * inv_norm[:, None]

    scores = (z @ W32.T + b32[None, :]).astype(np.float32)
    top1 = np.argmax(scores, axis=1).astype(np.int64)
    if scores.shape[1] >= 2:
        part = np.partition(scores, -2, axis=1)
        margins = (part[:, -1] - part[:, -2]).astype(np.float32)
    else:
        margins = np.full((X.shape[0],), np.inf, dtype=np.float32)

    # OOD subspace / whitening distance matching r4d_hc_bf16.hip
    ood_dists = np.zeros((X.shape[0],), dtype=np.float32)
    ood_abstained = np.zeros((X.shape[0],), dtype=bool)
    has_basis = ood_basis is not None and ood_basis.shape[0] > 0
    whiten_active = (ood_whiten is not None) and (ood_whiten_mode != "none")

    if (has_basis or whiten_active) and ood_max_dist > 0.0:
        if whiten_active:
            ws = np.asarray(ood_whiten, dtype=np.float32).reshape(-1)
            wd = diff * ws[None, :]
            ss_w = np.sum(wd * wd, axis=1, dtype=np.float64)
            if ood_whiten_mode == "diag_mahalanobis":
                z_ood = wd
                z_sq = ss_w
            else:
                # diag_inv_std: normalize whitened vector to unit length
                sc = (1.0 / np.sqrt(ss_w + 1e-12)).astype(np.float32)
                z_ood = wd * sc[:, None]
                z_sq = ss_w * (sc.astype(np.float64) ** 2)
        else:
            z_ood = z
            z_sq = ss * (inv_norm.astype(np.float64) ** 2)

        if has_basis:
            U = np.asarray(ood_basis, dtype=np.float32)
            proj = z_ood.astype(np.float64) @ U.T.astype(np.float64)
            proj_sq = np.sum(proj * proj, axis=1)
            resid_sq = np.maximum(z_sq - proj_sq, 0.0)
            ood_dists = np.sqrt(resid_sq).astype(np.float32)
        else:
            ood_dists = np.sqrt(np.maximum(z_sq, 0.0)).astype(np.float32)

        ood_abstained = ood_dists > float(ood_max_dist)

    margin_abstained = (margins < float(min_margin)) if min_margin > 0.0 else np.zeros((X.shape[0],), dtype=bool)
    route_ids = np.where(ood_abstained | margin_abstained, -1, top1).astype(np.int64)

    return RuntimeRouteDecision(
        route_ids=route_ids,
        top1_ids=top1,
        scores=scores,
        margins=margins,
        ood_distances=ood_dists,
        ood_abstained=ood_abstained,
        margin_abstained=margin_abstained,
    )
