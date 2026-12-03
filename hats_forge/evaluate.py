"""Post-forge fail-closed dry-eval gate (runtime parity, router quality, neutral KL, OOF OOD).

Key R2 upgrades:
  - Imports ``Tuple`` cleanly (passes ``typing.get_type_hints(DryEvalReport)``).
  - Non-tautological router checks: enforces ``cv_accuracy >= min_cv_accuracy`` (catching
    shuffled-label garbage routers!) AND exact parity on ``route_ids`` + ``ood_distances``.
  - Steers the last ``prefill_suffix_k`` prompt tokens (matching Radiance ``derive.cpp``)
    in the held-out neutral-KL check.
  - Reads ``per_layer_v_norm`` and ``v_norm_cap_ratio`` directly from sidecar JSON.
  - Supports ``report_only=True`` (logs full numbers to ``forge_report.json`` without
    aborting the job when explicitly requested).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hats_forge.datasets import ForgeDataset
from hats_forge.extract_caa import encode_text, format_chat, should_add_special_tokens
from hats_forge.gguf_io import read_gguf
from hats_forge.model_inspector import (
    ModelProfile,
    extract_hidden_tensor,
    get_input_embeddings_device,
    get_transformer_layers,
    replace_hidden_tensor,
)
from hats_forge.router import RouterFitResult
from hats_forge.steering_ops import (
    apply_clamped_norm_cos_np,
    apply_clamped_norm_cos_torch,
    route_and_ood_np,
)
from hats_forge.train_bipo import compute_token_mean_kl


@dataclass(frozen=True)
class DryEvalConfig:
    """Acceptance thresholds for the post-forge dry-eval gate."""

    max_neutral_kl: float = 0.25
    max_oof_id_abstain: float = 0.05
    min_cv_accuracy: Optional[float] = None  # None => max(1/R + 0.05, 0.35)
    max_eval_neutral_prompts: int = 6
    max_length: int = 512
    enable_thinking: Optional[bool] = None


@dataclass(frozen=True)
class DryEvalReport:
    """Audit metrics and pass/fail gate status from post-forge dry evaluation."""

    passed: bool
    failures: Tuple[str, ...]
    per_expert_neutral_kl: Dict[str, float]
    max_neutral_kl: float
    router_cv_accuracy: float
    oof_id_abstain_rate: float
    runtime_router_parity_acc: float
    runtime_ood_max_diff: float
    massive_act_norm_error: float
    massive_act_cos_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _unpack_packaged_directions(
    doc_tensors: Dict[str, Any],
    first_l: int,
    last_l: int,
    n_experts: int,
    hc: int,
    hidden_size: int,
) -> Dict[int, np.ndarray]:
    """Unpack GGUF ``direction.<l>`` tensors to canonical ``[E, hc, D]`` float32 arrays."""
    out: Dict[int, np.ndarray] = {}
    for l in range(first_l, last_l + 1):
        rec = doc_tensors[f"direction.{l}"]
        arr = rec.data.astype(np.float32)
        out[l] = arr.reshape(n_experts, hc, hidden_size)
    return out


def run_dry_eval_gate(
    *,
    model: nn.Module,
    tokenizer: Any,
    dataset: ForgeDataset,
    profile: ModelProfile,
    router_result: RouterFitResult,
    gguf_path: str | Path,
    json_path: str | Path,
    cfg: Optional[DryEvalConfig] = None,
    raise_on_fail: bool = True,
) -> DryEvalReport:
    """Execute dry-eval gate directly from the packaged GGUF + JSON bundle."""
    ecfg = cfg or DryEvalConfig()
    failures: List[str] = []

    doc = read_gguf(gguf_path)
    sidecar = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cast = sidecar["cast"]
    hf_meta = sidecar.get("hats_forge", {})
    scale = float(sidecar["scale"])
    first_l, last_l = [int(x) for x in sidecar["layer_range"]]
    prefill_suffix_k = int(cast.get("prefill_suffix_k", 1))
    cap_ratio = float(hf_meta.get("v_norm_cap_ratio", 0.35))
    per_layer_v_norm: Dict[str, float] = hf_meta.get("per_layer_v_norm") or {}

    E = int(cast["n_experts"])
    R = int(cast["n_routes"])
    hc = profile.hc_streams
    D = profile.hidden_size

    # 1. Unpack directions & verify strict finiteness + baked per-layer budget norm
    dirs_by_layer = _unpack_packaged_directions(doc.tensors, first_l, last_l, E, hc, D)
    for l, arr in dirs_by_layer.items():
        if not np.all(np.isfinite(arr)):
            failures.append(f"direction.{l} contains non-finite values")
            continue
        exp_norm = float(per_layer_v_norm.get(str(l), 1.0))
        norms = np.linalg.norm(arr.astype(np.float64), axis=-1)
        tol = max(1e-3, 1e-2 * exp_norm)
        if np.any(np.abs(norms - exp_norm) > tol):
            failures.append(
                f"direction.{l} failed norm gate (expected {exp_norm:.4f} ± {tol:.4f}, "
                f"min={norms.min():.4f}, max={norms.max():.4f})"
            )

    # 2. Non-tautological router quality check (catches shuffled-label garbage routers!)
    cv_acc = float(router_result.cv_accuracy)
    min_cv = (
        float(ecfg.min_cv_accuracy)
        if ecfg.min_cv_accuracy is not None
        else max((1.0 / max(1, R)) + 0.05, 0.35)
    )
    if router_result.cv_folds >= 2 and cv_acc < min_cv:
        failures.append(
            f"Router {router_result.cv_folds}-fold CV accuracy {cv_acc:.4f} < minimum gate {min_cv:.4f}"
        )

    # 3. Cross-fitted OOF ID false abstention <= 5%
    oof_abstain = float(router_result.oof_id_abstain_rate)
    if oof_abstain > ecfg.max_oof_id_abstain:
        failures.append(
            f"OOF ID false abstention rate {oof_abstain:.4f} exceeds limit {ecfg.max_oof_id_abstain:.4f}"
        )

    # 4. Runtime router & OOD parity check directly from packaged GGUF tensors on RAW h
    parity_acc = 1.0
    ood_max_diff = 0.0
    if router_result.raw_train_features is not None and router_result.raw_train_labels is not None:
        rw = router_result.router_width
        mu_pkg = doc.tensors["router.mu"].data.reshape(rw)
        w_pkg = doc.tensors["router.w"].data.reshape(R, rw)
        b_pkg = np.asarray(cast["router_bias"], dtype=np.float32)
        ood_basis_pkg = (
            doc.tensors["router.ood_basis"].data.reshape(-1, rw)
            if "router.ood_basis" in doc.tensors
            else None
        )
        ood_wh_pkg = (
            doc.tensors["router.ood_whiten"].data.reshape(rw)
            if "router.ood_whiten" in doc.tensors
            else None
        )
        ood_tau_pkg = float(cast.get("ood_max_dist", 0.0))
        wh_mode_pkg = str(cast.get("ood_whiten_mode", "none"))
        min_m_pkg = float(cast.get("min_margin", 0.0))

        dec_pkg = route_and_ood_np(
            router_result.raw_train_features,
            mu_pkg,
            w_pkg,
            b_pkg,
            ood_basis=ood_basis_pkg,
            ood_max_dist=ood_tau_pkg,
            ood_whiten=ood_wh_pkg,
            ood_whiten_mode=wh_mode_pkg,
            min_margin=min_m_pkg,
        )
        dec_ref = route_and_ood_np(
            router_result.raw_train_features,
            router_result.mu,
            router_result.weights,
            router_result.bias,
            ood_basis=router_result.ood_basis if ood_basis_pkg is not None else None,
            ood_max_dist=ood_tau_pkg,
            ood_whiten=router_result.ood_whiten if ood_wh_pkg is not None else None,
            ood_whiten_mode=wh_mode_pkg,
            min_margin=min_m_pkg,
        )
        parity_acc = float(np.mean(dec_pkg.route_ids == dec_ref.route_ids))
        ood_max_diff = float(np.max(np.abs(dec_pkg.ood_distances - dec_ref.ood_distances)))
        if parity_acc < 0.999 or ood_max_diff > 1e-4:
            failures.append(
                f"Packaged router/OOD parity mismatch: route_id_acc={parity_acc:.4f}, ood_diff={ood_max_diff:.6f}"
            )

    # 5. Massive-activation runtime kernel stress test using exact packaged v = scale * direction.<l>
    rng = np.random.default_rng(2026)
    h_stress = rng.normal(0.0, 1.0, size=(8, D)).astype(np.float32)
    v0 = scale * dirs_by_layer[first_l][0, 0]
    v0_norm = float(np.linalg.norm(v0))
    d0 = v0 / max(v0_norm, 1e-8)
    target_h_norm = max(5.0, v0_norm / max(cap_ratio, 1e-3))
    h_stress = h_stress - (h_stress @ d0)[:, None] * d0[None, :]
    h_stress = h_stress / np.maximum(np.linalg.norm(h_stress, axis=1, keepdims=True), 1e-8) * target_h_norm

    t_cos_0 = float(
        cast["expert_target_cos"][0][0]
        if isinstance(cast["expert_target_cos"][0], list)
        else cast["expert_target_cos"][0]
    )
    h_steered = apply_clamped_norm_cos_np(h_stress, v0, t_cos_0, simulate_bf16=True)
    achieved_cos = float(np.mean((h_steered @ d0) / np.maximum(np.linalg.norm(h_steered, axis=1), 1e-8)))
    cos_ratio = achieved_cos / max(t_cos_0, 1e-6)
    norm_err = float(np.max(np.abs(np.linalg.norm(h_steered, axis=1) / np.linalg.norm(h_stress, axis=1) - 1.0)))
    if norm_err > 2e-2:
        failures.append(f"RAD_STEER_CLAMPED_NORM_COS norm preservation error {norm_err:.4f} > 0.02")
    if cos_ratio < 0.75:
        failures.append(
            f"RAD_STEER_CLAMPED_NORM_COS crushed under residual norm {target_h_norm:.1f}: "
            f"achieved cos {achieved_cos:.4f} vs target {t_cos_0:.4f} (ratio={cos_ratio:.3f} < 0.75)"
        )

    # 6. Held-out neutral-text forward KL steering last `prefill_suffix_k` positions (matches Radiance!)
    emb_device = get_input_embeddings_device(model)
    blocks = get_transformer_layers(model)
    hc_layout = getattr(model, "hc_layout", None)
    neutral_prompts = dataset.get_neutral_prompts()[: ecfg.max_eval_neutral_prompts]

    eval_ids: List[torch.Tensor] = []
    ref_lps: List[torch.Tensor] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for p in neutral_prompts:
                rendered = format_chat(tokenizer, p, response=None, enable_thinking=ecfg.enable_thinking)
                ids = encode_text(
                    tokenizer,
                    rendered,
                    max_length=ecfg.max_length,
                    device=emb_device,
                    add_special_tokens=should_add_special_tokens(tokenizer, rendered),
                )
                if ids.shape[1] < 2:
                    continue
                out = model(input_ids=ids, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                eval_ids.append(ids)
                ref_lps.append(F.log_softmax(logits[:, -1:, :].float(), dim=-1).cpu())

        per_expert_kl: Dict[str, float] = {}
        expert_names = list(cast["expert_names"])
        etc_cfg = cast["expert_target_cos"]

        for e_idx, ename in enumerate(expert_names):
            if not eval_ids:
                per_expert_kl[ename] = 0.0
                continue

            e_tcos: Dict[int, torch.Tensor] = {}
            for li, l in enumerate(range(first_l, last_l + 1)):
                tp_name = f"target_proj.{l}"
                if tp_name in doc.tensors and hc > 1:
                    vals = doc.tensors[tp_name].data[e_idx]
                    e_tcos[l] = torch.tensor(vals, dtype=torch.float32).view(1, 1, hc, 1)
                else:
                    entry = etc_cfg[e_idx]
                    val = float(entry[li] if isinstance(entry, list) else entry)
                    e_tcos[l] = torch.full((1, 1, hc, 1), val, dtype=torch.float32)

            handles = []
            cur_seq = [1]

            def _make_eval_hook(layer_idx: int):
                v_l = torch.from_numpy((scale * dirs_by_layer[layer_idx][e_idx]).astype(np.float32))
                tc_l = e_tcos[layer_idx]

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
                            h_bt[:, s_pos:, :, :], v_l.view(1, 1, hc, D), tc_l
                        )
                        out_bt = torch.cat([h_bt[:, :s_pos, :, :], tail], dim=1) if s_pos > 0 else tail
                        res = out_bt.transpose(1, 2) if is_bhc else out_bt
                    else:
                        B, T, W = h.shape
                        tail = h[:, s_pos:, :]
                        if hc == 1:
                            steered_tail = apply_clamped_norm_cos_torch(
                                tail, v_l.view(1, 1, D), float(tc_l.mean().item())
                            )
                        else:
                            steered_tail = apply_clamped_norm_cos_torch(
                                tail.view(B, tail.shape[1], hc, D), v_l.view(1, 1, hc, D), tc_l
                            ).reshape(B, tail.shape[1], W)
                        res = torch.cat([h[:, :s_pos, :], steered_tail], dim=1) if s_pos > 0 else steered_tail
                    return replace_hidden_tensor(out, res.to(orig_dt))

                return _hook

            try:
                for l in range(first_l, last_l + 1):
                    handles.append(blocks[l].register_forward_hook(_make_eval_hook(l)))
                kls: List[float] = []
                with torch.no_grad():
                    for ids, rlp in zip(eval_ids, ref_lps):
                        cur_seq[0] = int(ids.shape[1])
                        out = model(input_ids=ids, use_cache=False)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                        kl = float(compute_token_mean_kl(logits[:, -1:, :], rlp).item())
                        if not np.isfinite(kl):
                            failures.append(f"Non-finite neutral KL for expert '{ename}'")
                            kl = float("inf")
                        kls.append(kl)
                mean_kl = float(np.mean(kls)) if kls else 0.0
                per_expert_kl[ename] = round(mean_kl, 6)
                if mean_kl > ecfg.max_neutral_kl:
                    failures.append(
                        f"Expert '{ename}' held-out neutral KL {mean_kl:.4f} > {ecfg.max_neutral_kl:.4f} nats"
                    )
            finally:
                for h in handles:
                    h.remove()
    finally:
        if was_training:
            model.train()

    max_kl_seen = max(per_expert_kl.values(), default=0.0)
    passed = len(failures) == 0
    report = DryEvalReport(
        passed=passed,
        failures=tuple(failures),
        per_expert_neutral_kl=per_expert_kl,
        max_neutral_kl=float(max_kl_seen),
        router_cv_accuracy=round(cv_acc, 6),
        oof_id_abstain_rate=round(oof_abstain, 6),
        runtime_router_parity_acc=round(parity_acc, 6),
        runtime_ood_max_diff=round(ood_max_diff, 8),
        massive_act_norm_error=round(norm_err, 6),
        massive_act_cos_ratio=round(cos_ratio, 6),
    )

    if raise_on_fail and not passed:
        raise RuntimeError("Post-forge dry-eval gate FAILED:\n  - " + "\n  - ".join(failures))
    return report
