"""Layer-r Ridge router, cross-fitted OOF OOD abstention, TTC routing, and Stage-2 think_exit.

Key R2 P0/P1 upgrades:
  - Supports ``enable_thinking_mode`` (``"both" | "auto" | "true" | "false"``): when ``"both"``,
    harvests router & OOD features across BOTH thinking-off and thinking-on templates
    (deduplicated if identical) so Gemma 4 / Qwen route cleanly in both serving modes!
  - Calibrates ``min_margin``, ``soft_margin``, ``top2_min_score`` strictly from **OOF CV scores**
    (not inflated in-sample ``train_scores``!).
  - Scores ``trap_accuracy`` on **`trap_dec.route_ids == trap_gold`** (respecting OOD & ``min_margin``
    abstention instead of ignoring abstention via ``top1_ids``!).
  - ZERO Winsorization on router/OOD features — strictly RAW prefill-last ``h``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch.nn as nn

from hats_forge.datasets import ForgeDataset
from hats_forge.extract_caa import format_chat, harvest_last_token_activations
from hats_forge.model_inspector import ModelProfile
from hats_forge.steering_ops import route_and_ood_np


@dataclass
class ThinkExitSpec:
    """Stage-2 zero-KV ``</think>`` / ``<channel|>`` sampler logit-exit configuration."""

    enabled: bool
    think_close_token: int
    min_think_tokens: int = 2048
    max_think_tokens: int = 0
    reserve_output_tokens: int = 2560
    ramp_tokens: int = 512
    bias_start: float = 2.0
    bias_max: float = 15.0
    pid_gate_index: int = -1

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "think_close_token": int(self.think_close_token),
            "min_think_tokens": int(self.min_think_tokens),
            "max_think_tokens": int(self.max_think_tokens),
            "reserve_output_tokens": int(self.reserve_output_tokens),
            "ramp_tokens": int(self.ramp_tokens),
            "bias_start": float(self.bias_start),
            "bias_max": float(self.bias_max),
            "pid_gate_index": int(self.pid_gate_index),
        }

    def default_by_effort(self) -> Dict[str, Dict[str, Any]]:
        """Validated per-effort overrides for Radiance ``cast.think_exit_by_effort``."""
        return {
            "low": {
                "enabled": True,
                "min_think_tokens": 512,
                "max_think_tokens": 2048,
                "reserve_output_tokens": 1024,
                "ramp_tokens": 256,
                "bias_start": 2.0,
                "bias_max": 15.0,
            },
            "medium": {
                "enabled": True,
                "min_think_tokens": 1024,
                "max_think_tokens": 0,
                "reserve_output_tokens": 2048,
                "ramp_tokens": 512,
                "bias_start": 2.0,
                "bias_max": 15.0,
            },
            "high": {
                "enabled": True,
                "min_think_tokens": 2048,
                "max_think_tokens": 0,
                "reserve_output_tokens": 2560,
                "ramp_tokens": 512,
                "bias_start": 2.0,
                "bias_max": 15.0,
            },
            "xhigh": {
                "enabled": True,
                "min_think_tokens": 4096,
                "max_think_tokens": 0,
                "reserve_output_tokens": 2560,
                "ramp_tokens": 768,
                "bias_start": 2.0,
                "bias_max": 15.0,
            },
        }


@dataclass
class RouterFitResult:
    """Fitted Layer-r router weights, cross-fitted OOF OOD subspace, CV/trap metrics, TTC & think_exit."""

    router_layer: int
    full_stream: bool
    router_width: int
    route_names: List[str]
    mu: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    ridge_alpha: float
    cv_accuracy: float
    cv_folds: int
    train_accuracy: float
    trap_accuracy: Optional[float]
    trap_total: int
    min_margin: float
    soft_margin: float
    top2_min_score: float
    ood_basis: np.ndarray
    ood_rank: int
    ood_max_dist: float
    ood_whiten: Optional[np.ndarray]
    ood_whiten_mode: str
    ood_id_p95: float
    oof_id_abstain_rate: float
    ood_probe_mean_dist: Optional[float]
    ood_probe_abstain_rate: Optional[float]
    ttc_route_n: Optional[List[int]]
    think_exit: Optional[ThinkExitSpec]
    raw_train_features: Optional[np.ndarray] = None
    raw_train_labels: Optional[np.ndarray] = None
    raw_ood_features: Optional[np.ndarray] = None


def _flatten_router_features(acts: np.ndarray, *, full_stream: bool) -> np.ndarray:
    if full_stream and acts.shape[1] > 1:
        return acts.reshape(acts.shape[0], -1).astype(np.float64)
    return acts.mean(axis=1).astype(np.float64)


def _normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    ss = np.sum(x * x, axis=1, keepdims=True)
    return x / np.sqrt(ss + eps)


def _fit_ridge_closed_form(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    alpha: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit inverse-frequency class-weighted L2 Ridge classifier on centered, unit-normalized RAW features."""
    N, D = X.shape
    mu = X.mean(axis=0)
    Z = _normalize_rows(X - mu[None, :])

    Y = np.full((N, n_classes), -1.0 / max(1, n_classes - 1), dtype=np.float64)
    counts = np.zeros(n_classes, dtype=np.float64)
    for i, cls in enumerate(y):
        c = int(cls)
        Y[i, c] = 1.0
        counts[c] += 1.0

    sample_w = np.ones(N, dtype=np.float64)
    for i, cls in enumerate(y):
        c = int(cls)
        if counts[c] > 0.0:
            sample_w[i] = float(N) / (float(n_classes) * counts[c])
    sample_w = sample_w / max(float(np.mean(sample_w)), 1e-8)

    w_sum = float(np.sum(sample_w))
    z_mean = (sample_w[:, None] * Z).sum(axis=0) / w_sum
    y_mean = (sample_w[:, None] * Y).sum(axis=0) / w_sum

    sw_sqrt = np.sqrt(sample_w)[:, None]
    Zc = (Z - z_mean[None, :]) * sw_sqrt
    Yc = (Y - y_mean[None, :]) * sw_sqrt

    if N <= D:
        gram = Zc @ Zc.T + alpha * np.eye(N, dtype=np.float64)
        dual = np.linalg.solve(gram, Yc)
        W = (Zc.T @ dual).T
    else:
        cov = Zc.T @ Zc + alpha * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(cov, Zc.T @ Yc).T

    b = y_mean - W @ z_mean
    return mu, W, b


def _predict_ridge(
    X: np.ndarray,
    mu: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    Z = _normalize_rows(X - mu[None, :])
    scores = Z @ W.T + b[None, :]
    preds = np.argmax(scores, axis=1)
    return preds, scores


def _build_stratified_folds(
    y: np.ndarray,
    n_classes: int,
    *,
    max_folds: int = 5,
    seed: int = 42,
) -> Tuple[List[List[int]], int]:
    rng = np.random.default_rng(seed)
    class_indices: Dict[int, List[int]] = {c: [] for c in range(n_classes)}
    for idx, cls in enumerate(y):
        class_indices[int(cls)].append(idx)

    min_per_class = min((len(v) for v in class_indices.values() if len(v) > 0), default=0)
    n_folds = min(max_folds, min_per_class)
    if n_folds < 2:
        return [], 1

    folds: List[List[int]] = [[] for _ in range(n_folds)]
    for c in range(n_classes):
        idxs = list(class_indices[c])
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            folds[k % n_folds].append(idx)
    return folds, n_folds


def _stratified_kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    alpha_grid: Sequence[float] = (0.1, 1.0, 5.0, 10.0, 25.0, 100.0),
    max_folds: int = 5,
    seed: int = 42,
) -> Tuple[float, float, int, List[List[int]], np.ndarray]:
    """Select best Ridge ``alpha`` via stratified k-fold CV; ties favor LARGER ``alpha``.

    Also returns out-of-fold score matrix ``oof_scores [N, C]`` for unbiased margin calibration!
    """
    folds, n_folds = _build_stratified_folds(y, n_classes, max_folds=max_folds, seed=seed)
    if n_folds < 2:
        mu, W, b = _fit_ridge_closed_form(X, y, n_classes, alpha=10.0)
        preds, scores = _predict_ridge(X, mu, W, b)
        return 10.0, float(np.mean(preds == y)), 1, [], scores

    best_alpha = float(alpha_grid[-1])
    best_acc = -1.0
    best_oof_scores = np.zeros((X.shape[0], n_classes), dtype=np.float64)

    for alpha in sorted(float(a) for a in alpha_grid):
        correct = 0
        total = 0
        oof_scores = np.zeros((X.shape[0], n_classes), dtype=np.float64)
        for f_idx in range(n_folds):
            val_idx = np.array(folds[f_idx], dtype=np.int64)
            tr_idx = np.array(
                [i for k, f in enumerate(folds) if k != f_idx for i in f],
                dtype=np.int64,
            )
            mu_f, W_f, b_f = _fit_ridge_closed_form(X[tr_idx], y[tr_idx], n_classes, alpha=alpha)
            preds_f, scores_f = _predict_ridge(X[val_idx], mu_f, W_f, b_f)
            oof_scores[val_idx] = scores_f
            correct += int(np.sum(preds_f == y[val_idx]))
            total += int(val_idx.size)
        acc = float(correct / max(1, total))
        if acc >= best_acc - 1e-12:
            best_acc = acc
            best_alpha = alpha
            best_oof_scores = oof_scores

    return best_alpha, best_acc, n_folds, folds, best_oof_scores


def _ood_distance(
    X: np.ndarray,
    mu: np.ndarray,
    basis_rows: np.ndarray,
    whiten: Optional[np.ndarray] = None,
) -> np.ndarray:
    xc = X - mu[None, :]
    if whiten is not None:
        xc = xc * whiten[None, :]
    z = _normalize_rows(xc)
    if basis_rows.shape[0] == 0:
        return np.linalg.norm(z, axis=1)
    proj = z @ basis_rows.T
    z_sq = np.sum(z * z, axis=1)
    proj_sq = np.sum(proj * proj, axis=1)
    return np.sqrt(np.maximum(z_sq - proj_sq, 0.0))


def _fit_ood_params_single(
    X_fit: np.ndarray,
    *,
    max_rank: int = 32,
    use_whiten: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    N, D = X_fit.shape
    mu = X_fit.mean(axis=0)
    xc = X_fit - mu[None, :]

    whiten: Optional[np.ndarray] = None
    whiten_mode = "none"
    if use_whiten:
        var = np.var(xc, axis=0)
        med_var = float(np.median(var)) if var.size > 0 else 1.0
        shrunk_std = np.sqrt(np.maximum(0.5 * var + 0.5 * med_var, 1e-8))
        inv_std = 1.0 / shrunk_std
        rms = float(np.sqrt(np.mean(inv_std * inv_std)))
        whiten = (inv_std / max(rms, 1e-8)).astype(np.float64)
        whiten_mode = "diag_inv_std"
        xc_proc = xc * whiten[None, :]
    else:
        xc_proc = xc

    z_id = _normalize_rows(xc_proc)
    _, s, vt = np.linalg.svd(z_id, full_matrices=False)
    eff_rank = min(int(max_rank), int(vt.shape[0]), max(1, D - 1), max(1, N - 2))
    if s.size > 0:
        nonzero = int(np.sum(s > s[0] * 1e-5))
        eff_rank = max(1, min(eff_rank, nonzero))

    basis_cols, _ = np.linalg.qr(vt[:eff_rank].T, mode="reduced")
    basis_rows = basis_cols.T
    return mu, basis_rows, whiten, whiten_mode


def fit_ood_subspace(
    X_id: np.ndarray,
    mu: np.ndarray,
    *,
    max_rank: int = 32,
    use_whiten: Optional[bool] = None,
    folds: Optional[Sequence[Sequence[int]]] = None,
    id_quantile: float = 0.98,
    margin_scale: float = 1.05,
    seed: int = 42,
) -> Tuple[np.ndarray, float, Optional[np.ndarray], str, float, float]:
    """Fit Rank-<=32 SVD OOD subspace with cross-fitted K-fold OOF threshold calibration."""
    N, D = X_id.shape
    whiten_flag = (N >= 500) if use_whiten is None else bool(use_whiten)

    if folds is None or len(folds) < 2:
        k = min(5, max(2, N // 4)) if N >= 6 else 1
        if k >= 2:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(N).tolist()
            eval_folds = [perm[i::k] for i in range(k)]
        else:
            eval_folds = []
    else:
        eval_folds = [list(f) for f in folds]

    if len(eval_folds) >= 2:
        oof_dists = np.zeros(N, dtype=np.float64)
        for f_idx, val_list in enumerate(eval_folds):
            val_idx = np.array(val_list, dtype=np.int64)
            tr_idx = np.array(
                [i for k, f in enumerate(eval_folds) if k != f_idx for i in f],
                dtype=np.int64,
            )
            mu_f, basis_f, wh_f, _ = _fit_ood_params_single(
                X_id[tr_idx], max_rank=max_rank, use_whiten=whiten_flag
            )
            oof_dists[val_idx] = _ood_distance(X_id[val_idx], mu_f, basis_f, whiten=wh_f)
    else:
        mu_s, basis_s, wh_s, _ = _fit_ood_params_single(
            X_id, max_rank=max_rank, use_whiten=whiten_flag
        )
        oof_dists = _ood_distance(X_id, mu_s, basis_s, whiten=wh_s)

    _, basis_rows, whiten, whiten_mode = _fit_ood_params_single(
        X_id, max_rank=max_rank, use_whiten=whiten_flag
    )
    if np.max(np.abs(mu - X_id.mean(axis=0))) > 1e-6:
        xc = X_id - mu[None, :]
        if whiten is not None:
            xc = xc * whiten[None, :]
        z_id = _normalize_rows(xc)
        _, s, vt = np.linalg.svd(z_id, full_matrices=False)
        eff_rank = min(int(max_rank), int(vt.shape[0]), max(1, D - 1), max(1, N - 2))
        if s.size > 0:
            eff_rank = max(1, min(eff_rank, int(np.sum(s > s[0] * 1e-5))))
        basis_cols, _ = np.linalg.qr(vt[:eff_rank].T, mode="reduced")
        basis_rows = basis_cols.T

    oof_p95 = float(np.quantile(oof_dists, 0.95))
    oof_q = float(np.quantile(oof_dists, id_quantile))
    tau = float(np.clip(max(oof_q * margin_scale, oof_p95 + 0.02), 0.15, 0.9995))
    oof_abstain_rate = float(np.mean(oof_dists > tau))

    return (
        basis_rows.astype(np.float32),
        tau,
        whiten.astype(np.float32) if whiten is not None else None,
        whiten_mode,
        oof_p95,
        oof_abstain_rate,
    )


def resolve_ttc_route_n(ttc_arg: str, dataset: ForgeDataset) -> Optional[List[int]]:
    val = ttc_arg.strip().lower()
    if val in ("off", "none", "false", "0", ""):
        return None
    if val == "auto":
        counts = [int(r.ttc_n) for r in dataset.routes]
        return counts if any(c > 1 for c in counts) else None
    parts = [p.strip() for p in ttc_arg.split(",") if p.strip()]
    if len(parts) != len(dataset.routes):
        raise ValueError(
            f"--ttc-route-n CSV has {len(parts)} entries, expected {len(dataset.routes)} "
            f"(routes: {dataset.route_names})"
        )
    out: List[int] = []
    for p in parts:
        n = int(p)
        if n < 1 or n > 16:
            raise ValueError(f"--ttc-route-n entries must be in [1, 16], got {n}")
        out.append(n)
    return out


def resolve_think_exit(enable_arg: str, profile: ModelProfile) -> Optional[ThinkExitSpec]:
    mode = enable_arg.strip().lower()
    if mode in ("false", "off", "0", "no"):
        return None
    tok_id = profile.think_close_token_id
    if mode == "auto":
        if tok_id is None:
            return None
        return ThinkExitSpec(enabled=True, think_close_token=int(tok_id))
    if mode in ("true", "on", "1", "yes"):
        return ThinkExitSpec(
            enabled=True,
            think_close_token=int(tok_id) if tok_id is not None else -1,
        )
    raise ValueError(f"Unsupported --enable-think-exit '{enable_arg}'; expected false, auto, or true")


def _thinking_modes_for_router(enable_thinking_arg: str) -> List[Optional[bool]]:
    mode = enable_thinking_arg.strip().lower()
    if mode == "both":
        return [False, True]
    if mode == "auto":
        return [None]
    if mode in ("true", "on", "1", "yes"):
        return [True]
    if mode in ("false", "off", "0", "no"):
        return [False]
    raise ValueError(f"Unsupported --enable-thinking '{enable_thinking_arg}'; expected both, auto, true, or false")


def fit_router(
    model: nn.Module,
    tokenizer: Any,
    dataset: ForgeDataset,
    profile: ModelProfile,
    router_layer: int,
    *,
    full_stream: Optional[bool] = None,
    ood_max_rank: int = 32,
    use_ood_whiten: Optional[bool] = None,
    ttc_route_n_arg: str = "off",
    enable_think_exit_arg: str = "false",
    enable_thinking_arg: str = "both",
    max_length: int = 512,
    seed: int = 42,
    progress_cb: Optional[Callable[[], None]] = None,
) -> RouterFitResult:
    """Harvest RAW prefill-last Layer-r activations, fit class-weighted Ridge + OOF OOD + OOF margins."""
    use_full = (profile.hc_streams > 1) if full_stream is None else (bool(full_stream) and profile.hc_streams > 1)
    think_modes = _thinking_modes_for_router(enable_thinking_arg)

    texts: List[str] = []
    labels: List[int] = []
    for r_idx, route in enumerate(dataset.routes):
        seen_raw: set[str] = set()
        seen_rendered: set[str] = set()
        for p in list(route.router_prompts) + [cp.prompt for cp in route.contrastive_pairs]:
            if p in seen_raw:
                continue
            seen_raw.add(p)
            for tm in think_modes:
                rendered = format_chat(tokenizer, p, response=None, enable_thinking=tm)
                if rendered not in seen_rendered:
                    seen_rendered.add(rendered)
                    texts.append(rendered)
                    labels.append(r_idx)

    harvested = harvest_last_token_activations(
        model,
        tokenizer,
        texts,
        [router_layer],
        profile,
        max_length=max_length,
        suffix_tokens=1,
        progress_cb=progress_cb,
    )
    X = _flatten_router_features(harvested[router_layer], full_stream=use_full)
    y = np.asarray(labels, dtype=np.int64)
    n_routes = len(dataset.routes)

    best_alpha, cv_acc, n_folds, folds, oof_scores = _stratified_kfold_cv(X, y, n_routes, seed=seed)
    mu, W, b = _fit_ridge_closed_form(X, y, n_routes, alpha=best_alpha)
    train_preds, _ = _predict_ridge(X, mu, W, b)
    train_acc = float(np.mean(train_preds == y))

    # Calibrate min_margin / soft_margin / top2_min_score strictly from OOF CV scores!
    if oof_scores.shape[1] >= 2:
        part = np.partition(oof_scores, -2, axis=1)
        oof_margins = part[:, -1] - part[:, -2]
        med_margin = max(0.0, float(np.median(oof_margins)))
        min_margin = round(float(np.clip(0.05 * med_margin, 0.0, 0.05)), 4)
        soft_margin = round(float(np.clip(0.20 * med_margin, 0.02, 0.25)), 4)
        top2_min_score = round(float(np.clip(0.25 * max(0.0, float(np.median(part[:, -1]))), 0.05, 0.35)), 4)
    else:
        min_margin = 0.0
        soft_margin = 0.0
        top2_min_score = 0.0

    ood_basis, ood_tau, ood_whiten, whiten_mode, oof_p95, oof_abstain_rate = fit_ood_subspace(
        X,
        mu,
        max_rank=ood_max_rank,
        use_whiten=use_ood_whiten,
        folds=folds,
        seed=seed,
    )

    # Evaluate trap probes respecting OOD & min_margin abstention (route_ids == trap_gold!)
    trap_acc: Optional[float] = None
    trap_total = len(dataset.trap_probes)
    if dataset.trap_probes:
        route_to_idx = {r.name: i for i, r in enumerate(dataset.routes)}
        trap_mode = think_modes[0]
        trap_texts = [
            format_chat(tokenizer, tp.prompt, response=None, enable_thinking=trap_mode)
            for tp in dataset.trap_probes
        ]
        trap_raw = harvest_last_token_activations(
            model,
            tokenizer,
            trap_texts,
            [router_layer],
            profile,
            max_length=max_length,
            suffix_tokens=1,
            progress_cb=progress_cb,
        )
        X_trap = _flatten_router_features(trap_raw[router_layer], full_stream=use_full)
        trap_dec = route_and_ood_np(
            X_trap,
            mu,
            W,
            b,
            ood_basis=ood_basis,
            ood_max_dist=ood_tau,
            ood_whiten=ood_whiten,
            ood_whiten_mode=whiten_mode,
            min_margin=min_margin,
        )
        trap_gold = np.array([route_to_idx[tp.expected_route] for tp in dataset.trap_probes], dtype=np.int64)
        trap_acc = float(np.mean(trap_dec.route_ids == trap_gold))

    ood_probe_mean: Optional[float] = None
    ood_probe_abstain: Optional[float] = None
    X_ood_saved: Optional[np.ndarray] = None
    if dataset.ood_probes:
        ood_mode = think_modes[0]
        ood_texts = [
            format_chat(tokenizer, p, response=None, enable_thinking=ood_mode)
            for p in dataset.ood_probes
        ]
        ood_raw = harvest_last_token_activations(
            model,
            tokenizer,
            ood_texts,
            [router_layer],
            profile,
            max_length=max_length,
            suffix_tokens=1,
            progress_cb=progress_cb,
        )
        X_ood = _flatten_router_features(ood_raw[router_layer], full_stream=use_full)
        X_ood_saved = X_ood.astype(np.float32)
        ood_dec = route_and_ood_np(
            X_ood,
            mu,
            W,
            b,
            ood_basis=ood_basis,
            ood_max_dist=ood_tau,
            ood_whiten=ood_whiten,
            ood_whiten_mode=whiten_mode,
        )
        ood_probe_mean = float(np.mean(ood_dec.ood_distances))
        ood_probe_abstain = float(np.mean(ood_dec.ood_abstained))

    ttc_route_n = resolve_ttc_route_n(ttc_route_n_arg, dataset)
    think_exit = resolve_think_exit(enable_think_exit_arg, profile)

    return RouterFitResult(
        router_layer=int(router_layer),
        full_stream=bool(use_full),
        router_width=int(X.shape[1]),
        route_names=dataset.route_names,
        mu=mu.astype(np.float32),
        weights=W.astype(np.float32),
        bias=b.astype(np.float32),
        ridge_alpha=float(best_alpha),
        cv_accuracy=float(cv_acc),
        cv_folds=int(n_folds),
        train_accuracy=float(train_acc),
        trap_accuracy=trap_acc,
        trap_total=int(trap_total),
        min_margin=float(min_margin),
        soft_margin=float(soft_margin),
        top2_min_score=float(top2_min_score),
        ood_basis=ood_basis,
        ood_rank=int(ood_basis.shape[0]),
        ood_max_dist=float(ood_tau),
        ood_whiten=ood_whiten,
        ood_whiten_mode=whiten_mode,
        ood_id_p95=float(oof_p95),
        oof_id_abstain_rate=float(oof_abstain_rate),
        ood_probe_mean_dist=ood_probe_mean,
        ood_probe_abstain_rate=ood_probe_abstain,
        ttc_route_n=ttc_route_n,
        think_exit=think_exit,
        raw_train_features=X.astype(np.float32),
        raw_train_labels=y,
        raw_ood_features=X_ood_saved,
    )
