"""Rebuilt KL-anchored Projected-BiPO control-vector trainer (checkpoint-safe, runtime-exact).

Key R2 P0/P1 invariants:
  1. **Chain-rule decoupled `lp_pos` / `lp_neg` backward**: ONLY ONE forward graph is live
     during `.backward()`, so `active_state` is NEVER mutated while a `use_reentrant=False`
     checkpointed graph is live (`CheckpointError` impossible + 2x lower peak VRAM).
  2. **Removable boundary hook on `blocks[ordered_layers[0] - 1]`**: no leaking
     `model.enable_input_require_grads()`, skipping backward through layers `0..steer_first-1`.
  3. **Neutral-text per-token KL includes assistant-start token `-1`**:
     slices `logits_n[:, -k_tail:, :]` with `logits_to_keep=k_tail` stored in CPU `float32`
     (exact over 262K vocab with minimal RAM).
  4. **CAA-initialized per-expert `target_cos`**: avoids dead-clamp zero gradients on
     positive tokens when `cos(h_pos, d_caa) >= 0.15`.
  5. **Strict validation improvement**: keeps BiPO over CAA only when `val_margin_final > val_margin_init`.
  6. **Guard `T < 2`** in `_response_logprob` (fail closed instead of NaN).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hats_forge.datasets import ContrastivePair, ForgeDataset, split_train_val_pairs
from hats_forge.extract_caa import (
    CaaExtractionResult,
    encode_text,
    format_chat,
    should_add_special_tokens,
    tokenize_prompt_and_response,
)
from hats_forge.model_inspector import (
    ModelProfile,
    extract_hidden_tensor,
    get_input_embeddings_device,
    get_transformer_layers,
    replace_hidden_tensor,
)
from hats_forge.postprocess import build_forbidden_subspaces, calibrate_target_cos_per_stream
from hats_forge.steering_ops import apply_clamped_norm_cos_torch


@dataclass(frozen=True)
class BipoConfig:
    """Hyperparameters for runtime-exact Projected KL-anchored BiPO."""

    epochs: int = 3
    lr: float = 1e-3  # Automatically capped to 0.02 / sqrt(D)
    beta: float = 2.0
    kl_weight: float = 0.20
    use_sequence_sum: bool = False
    target_cos: Optional[float] = None  # None => auto-init from raw CAA cosines per (expert, layer)
    v_norm_cap_ratio: float = 0.35
    micro_batch_size: int = 4
    max_length: int = 512
    gradient_checkpointing: bool = True
    seed: int = 42


@dataclass
class BipoTrainingMetrics:
    """Per-expert BiPO optimization and held-out validation summary."""

    expert: str
    steps: int
    initial_loss: float
    final_loss: float
    mean_kl: float
    mean_margin: float
    val_margin_init: float
    val_margin_final: float
    cos_init_final: float
    used_fallback_caa: bool


@dataclass
class BipoResult:
    """Trained per-expert unit-normalized directions plus optimization telemetry."""

    method_used: str  # "bipo" or "caa"
    directions: Dict[str, Dict[int, np.ndarray]]
    metrics: Dict[str, BipoTrainingMetrics]


def resolve_method(requested: str, profile: ModelProfile) -> str:
    """Resolve ``auto|bipo|caa`` into ``bipo`` or ``caa`` based on model architecture."""
    req = requested.strip().lower()
    if req in ("caa", "bipo"):
        return req
    if req == "auto":
        return "caa" if profile.is_moe else "bipo"
    raise ValueError(f"Unsupported --method '{requested}'; expected auto, bipo, or caa")


def _model_supports_logits_to_keep(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return "logits_to_keep" in sig.parameters
    except (TypeError, ValueError):
        return False


def compute_token_mean_kl(
    steered_logits: torch.Tensor,
    ref_log_probs_cpu: torch.Tensor,
) -> torch.Tensor:
    """Exact per-token mean forward KL ``1/(B*T) sum_{b,t} KL(p_ref || p_steered)``."""
    V = steered_logits.shape[-1]
    log_q = F.log_softmax(steered_logits.float(), dim=-1).reshape(-1, V)
    log_p = ref_log_probs_cpu.to(device=log_q.device, dtype=torch.float32).reshape(-1, V)
    return F.kl_div(log_q, log_p, reduction="batchmean", log_target=True)


def _response_logprob(
    model: nn.Module,
    full_ids: torch.Tensor,
    resp_start: int,
    *,
    use_sequence_sum: bool = False,
    supports_ltk: bool = False,
) -> torch.Tensor:
    """Compute response log-probability (mean or sum over ``t >= resp_start``) on ``logits.device``."""
    T = int(full_ids.shape[1])
    if T < 2:
        raise ValueError(f"_response_logprob requires sequence length >= 2, got T={T}")
    start_pos = max(0, min(resp_start - 1, T - 2))
    n_pred = (T - 1) - start_pos
    if n_pred < 1:
        raise ValueError(f"_response_logprob has 0 response tokens (T={T}, resp_start={resp_start})")

    fwd_kwargs: Dict[str, Any] = {"input_ids": full_ids, "use_cache": False}
    if supports_ltk:
        fwd_kwargs["logits_to_keep"] = n_pred + 1

    out = model(**fwd_kwargs)
    logits = out.logits if hasattr(out, "logits") else out[0]
    if supports_ltk and logits.shape[1] == n_pred + 1:
        resp_logits = logits[:, :-1, :].float()
    else:
        resp_logits = logits[:, start_pos : T - 1, :].float()

    labels = full_ids[:, start_pos + 1 : T].to(device=resp_logits.device)
    log_probs = F.log_softmax(resp_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum() if use_sequence_sum else tok_lp.mean()


def _apply_runtime_steer_to_hidden(
    hidden: torch.Tensor,
    raw_dir_l: torch.Tensor,
    *,
    sign: float,
    v_norm_budget: float,
    target_cos: float,
    steer_start_pos: int,
    seq_len: int,
    hc_streams: int,
    hidden_size: int,
    hc_layout: Optional[str] = None,
) -> torch.Tensor:
    """Apply exact ``RAD_STEER_CLAMPED_NORM_COS`` in FP32 strictly on ``t >= steer_start_pos``."""
    d_unit = F.normalize(raw_dir_l.float(), dim=-1, eps=1e-8)
    v_scaled = (float(sign) * float(v_norm_budget)) * d_unit  # [hc, D]

    orig_dtype = hidden.dtype
    if hidden.ndim == 4:
        is_bhc_t = (hc_layout == "b_hc_t_d") or (
            hc_layout is None
            and hidden.shape[1] == hc_streams
            and hidden.shape[2] == seq_len
            and seq_len != hc_streams
        )
        h_bt = hidden.transpose(1, 2) if is_bhc_t else hidden
        s_pos = max(0, min(steer_start_pos, h_bt.shape[1] - 1))
        steered_tail = apply_clamped_norm_cos_torch(
            h_bt[:, s_pos:, :, :],
            v_scaled.view(1, 1, hc_streams, hidden_size),
            target_cos,
        )
        out_bt = torch.cat([h_bt[:, :s_pos, :, :], steered_tail], dim=1) if s_pos > 0 else steered_tail
        return out_bt.transpose(1, 2).to(orig_dtype) if is_bhc_t else out_bt.to(orig_dtype)

    if hidden.ndim == 3:
        B, T, W = hidden.shape
        s_pos = max(0, min(steer_start_pos, T - 1))
        tail = hidden[:, s_pos:, :]
        if hc_streams == 1 and W == hidden_size:
            steered_tail = apply_clamped_norm_cos_torch(
                tail,
                v_scaled.view(1, 1, hidden_size),
                target_cos,
            )
        elif W == hc_streams * hidden_size:
            tail_4d = tail.view(B, tail.shape[1], hc_streams, hidden_size)
            steered_4d = apply_clamped_norm_cos_torch(
                tail_4d,
                v_scaled.view(1, 1, hc_streams, hidden_size),
                target_cos,
            )
            steered_tail = steered_4d.reshape(B, tail.shape[1], W)
        else:
            raise ValueError(
                f"BiPO hook shape mismatch: hidden={tuple(hidden.shape)} for hc={hc_streams}, D={hidden_size}"
            )
        return (torch.cat([hidden[:, :s_pos, :], steered_tail], dim=1) if s_pos > 0 else steered_tail).to(orig_dtype)

    raise ValueError(f"Unsupported hidden ndim={hidden.ndim} in BiPO steering hook")


def _project_and_normalize_deltas(
    deltas: torch.Tensor,
    ordered_layers: Sequence[int],
    q_forbid_map: Dict[Tuple[int, int], np.ndarray],
) -> None:
    """In-place Projected Gradient Descent: project orthogonal to ``Q = orth([U_ref, U_ZH])`` & unit-norm."""
    with torch.no_grad():
        for idx_l, l in enumerate(ordered_layers):
            for s in range(deltas.shape[1]):
                v = deltas[idx_l, s].float()
                q_np = q_forbid_map.get((l, s))
                if q_np is not None and q_np.shape[1] > 0:
                    q_t = torch.from_numpy(q_np).to(device=v.device, dtype=torch.float32)
                    v = v - q_t @ (q_t.T @ v)
                    v = v - q_t @ (q_t.T @ v)
                nrm = v.norm().clamp(min=1e-8)
                deltas[idx_l, s].copy_(v / nrm)


def _enable_frozen_checkpointing(
    model: nn.Module,
    blocks: nn.ModuleList,
    first_steer_layer: int,
) -> Tuple[bool, List[Any], List[Tuple[nn.Module, bool]]]:
    """Enable ``use_reentrant=False`` gradient checkpointing cleanly on a frozen-weight model.

    Installs ONE removable forward hook on ``blocks[first_steer_layer - 1]`` (or embeddings
    only if ``first_steer_layer == 0``), avoiding permanent hook leaks from
    ``model.enable_input_require_grads()`` AND skipping backward through layers ``0..first_steer_layer-1``!
    """
    ckpt_enabled = False
    extra_handles: List[Any] = []
    saved_modes: List[Tuple[nn.Module, bool]] = [(m, m.training) for m in model.modules()]

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            ckpt_enabled = True
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
                ckpt_enabled = True
            except Exception:
                ckpt_enabled = False
        except Exception:
            ckpt_enabled = False

    if ckpt_enabled:
        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

        def _req_grad_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = extract_hidden_tensor(out)
            if h.is_floating_point() and not h.requires_grad:
                return replace_hidden_tensor(out, h.detach().requires_grad_(True))
            return out

        if first_steer_layer > 0:
            extra_handles.append(blocks[first_steer_layer - 1].register_forward_hook(_req_grad_hook))
        elif hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None:
                extra_handles.append(emb.register_forward_hook(_req_grad_hook))

    return ckpt_enabled, extra_handles, saved_modes


def _restore_checkpointing(
    model: nn.Module,
    ckpt_enabled: bool,
    extra_handles: Sequence[Any],
    saved_modes: Sequence[Tuple[nn.Module, bool]],
) -> None:
    for h in extra_handles:
        h.remove()
    if ckpt_enabled and hasattr(model, "gradient_checkpointing_disable"):
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
    for mod, was_tr in saved_modes:
        mod.train(was_tr)


def _eval_validation_margin(
    model: nn.Module,
    val_encoded: Sequence[Tuple[torch.Tensor, int, torch.Tensor, int, float, float]],
    active_state: Dict[str, Any],
    *,
    use_sequence_sum: bool,
    supports_ltk: bool,
) -> float:
    """Evaluate mean symmetric BiPO margin on held-out validation pairs (no grad)."""
    if not val_encoded:
        return 0.0
    margins: List[float] = []
    with torch.no_grad():
        for pos_ids, pos_start, neg_ids, neg_start, lp_pos_ref, lp_neg_ref in val_encoded:
            for sign_val in (1.0, -1.0):
                active_state["sign"] = sign_val
                active_state["start"] = max(0, pos_start - 1)
                active_state["seq_len"] = int(pos_ids.shape[1])
                lp_pos = float(
                    _response_logprob(
                        model, pos_ids, pos_start, use_sequence_sum=use_sequence_sum, supports_ltk=supports_ltk
                    ).item()
                )
                active_state["start"] = max(0, neg_start - 1)
                active_state["seq_len"] = int(neg_ids.shape[1])
                lp_neg = float(
                    _response_logprob(
                        model, neg_ids, neg_start, use_sequence_sum=use_sequence_sum, supports_ltk=supports_ltk
                    ).item()
                )
                margins.append(sign_val * ((lp_pos - lp_pos_ref) - (lp_neg - lp_neg_ref)))
    active_state["sign"] = 0.0
    return float(np.mean(margins)) if margins else 0.0


def _train_single_expert_bipo(
    model: nn.Module,
    tokenizer: Any,
    pairs: Sequence[ContrastivePair],
    neutral_prompts: Sequence[str],
    init_dirs: Dict[int, np.ndarray],
    layers: Sequence[int],
    residual_norm_p90: Dict[int, float],
    q_forbid_map: Dict[Tuple[int, int], np.ndarray],
    profile: ModelProfile,
    cfg: BipoConfig,
    *,
    per_layer_target_cos: Optional[Dict[int, float]] = None,
    enable_thinking: Optional[bool] = None,
    progress_cb: Optional[Callable[[], None]] = None,
) -> Tuple[Dict[int, np.ndarray], BipoTrainingMetrics]:
    """Run checkpoint-safe, chain-rule-decoupled Projected KL-anchored BiPO for one expert."""
    emb_device = get_input_embeddings_device(model)
    blocks = get_transformer_layers(model)
    ordered_layers = sorted(set(int(l) for l in layers))
    supports_ltk = _model_supports_logits_to_keep(model)
    hc_layout = getattr(model, "hc_layout", None)

    train_pairs, val_pairs = split_train_val_pairs(pairs, val_fraction=0.20)

    def _encode_pair_list(plist: Sequence[ContrastivePair]):
        encoded = []
        for p in plist:
            _, pos_ids, pos_start = tokenize_prompt_and_response(
                tokenizer,
                p.prompt,
                p.positive,
                max_length=cfg.max_length,
                device=emb_device,
                enable_thinking=enable_thinking,
                phase=p.phase,
            )
            _, neg_ids, neg_start = tokenize_prompt_and_response(
                tokenizer,
                p.prompt,
                p.negative,
                max_length=cfg.max_length,
                device=emb_device,
                enable_thinking=enable_thinking,
                phase=p.phase,
            )
            encoded.append((pos_ids, pos_start, neg_ids, neg_start))
        return encoded

    train_raw_enc = _encode_pair_list(train_pairs)
    val_raw_enc = _encode_pair_list(val_pairs)

    # Encode neutral prompts for KL anchor (CPU float32 log-probs including position -1!)
    neutral_ids_list: List[torch.Tensor] = []
    for np_str in neutral_prompts[: min(len(neutral_prompts), max(4, len(train_pairs)))]:
        rendered = format_chat(tokenizer, np_str, response=None, enable_thinking=enable_thinking)
        ids = encode_text(
            tokenizer,
            rendered,
            max_length=cfg.max_length,
            device=emb_device,
            add_special_tokens=should_add_special_tokens(tokenizer, rendered),
        )
        if ids.shape[1] >= 2:
            neutral_ids_list.append(ids)

    train_encoded: List[Tuple[torch.Tensor, int, torch.Tensor, int, float, float]] = []
    val_encoded: List[Tuple[torch.Tensor, int, torch.Tensor, int, float, float]] = []
    neutral_ref_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []

    model.eval()
    with torch.no_grad():
        for pos_ids, pos_start, neg_ids, neg_start in train_raw_enc:
            lp_pos_ref = float(
                _response_logprob(
                    model, pos_ids, pos_start, use_sequence_sum=cfg.use_sequence_sum, supports_ltk=supports_ltk
                ).item()
            )
            lp_neg_ref = float(
                _response_logprob(
                    model, neg_ids, neg_start, use_sequence_sum=cfg.use_sequence_sum, supports_ltk=supports_ltk
                ).item()
            )
            train_encoded.append((pos_ids, pos_start, neg_ids, neg_start, lp_pos_ref, lp_neg_ref))

        for pos_ids, pos_start, neg_ids, neg_start in val_raw_enc:
            lp_pos_ref = float(
                _response_logprob(
                    model, pos_ids, pos_start, use_sequence_sum=cfg.use_sequence_sum, supports_ltk=supports_ltk
                ).item()
            )
            lp_neg_ref = float(
                _response_logprob(
                    model, neg_ids, neg_start, use_sequence_sum=cfg.use_sequence_sum, supports_ltk=supports_ltk
                ).item()
            )
            val_encoded.append((pos_ids, pos_start, neg_ids, neg_start, lp_pos_ref, lp_neg_ref))

        for n_ids in neutral_ids_list:
            # Anchor last k_tail positions INCLUDING assistant-start token -1 in CPU float32!
            k_tail = min(4, int(n_ids.shape[1]))
            fwd_kw: Dict[str, Any] = {"input_ids": n_ids, "use_cache": False}
            if supports_ltk:
                fwd_kw["logits_to_keep"] = k_tail
            out_n = model(**fwd_kw)
            logits_n = out_n.logits if hasattr(out_n, "logits") else out_n[0]
            tail_logits = logits_n[:, -k_tail:, :].float()
            ref_lp = F.log_softmax(tail_logits, dim=-1).to(device="cpu", dtype=torch.float32)
            neutral_ref_cache.append((n_ids, ref_lp))

    orig_req_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt_enabled = False
    extra_handles: List[Any] = []
    saved_modes: List[Tuple[nn.Module, bool]] = []
    if cfg.gradient_checkpointing:
        ckpt_enabled, extra_handles, saved_modes = _enable_frozen_checkpointing(
            model, blocks, ordered_layers[0]
        )

    v_budgets = [max(1.0, cfg.v_norm_cap_ratio * residual_norm_p90.get(l, 1.0)) for l in ordered_layers]
    layer_tcos = [
        float(
            cfg.target_cos
            if cfg.target_cos is not None
            else (per_layer_target_cos.get(l, 0.20) if per_layer_target_cos else 0.20)
        )
        for l in ordered_layers
    ]

    init_stack = np.stack([init_dirs[l] for l in ordered_layers], axis=0)
    deltas = nn.Parameter(
        torch.tensor(init_stack, dtype=torch.float32, device=emb_device)
    )
    _project_and_normalize_deltas(deltas, ordered_layers, q_forbid_map)
    init_projected_np = deltas.detach().cpu().numpy().copy()

    lr_eff = min(float(cfg.lr), 0.02 / float(np.sqrt(max(1, profile.hidden_size))))
    optimizer = torch.optim.AdamW([deltas], lr=lr_eff, weight_decay=0.0)

    active_state: Dict[str, Any] = {"sign": 0.0, "start": 0, "seq_len": 1}
    handles = []

    def _make_steer_hook(idx_in_stack: int):
        v_budget_l = v_budgets[idx_in_stack]
        tcos_l = layer_tcos[idx_in_stack]

        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            s = float(active_state["sign"])
            if s == 0.0:
                return out
            h = extract_hidden_tensor(out)
            h_new = _apply_runtime_steer_to_hidden(
                h,
                deltas[idx_in_stack],
                sign=s,
                v_norm_budget=v_budget_l,
                target_cos=tcos_l,
                steer_start_pos=int(active_state["start"]),
                seq_len=int(active_state["seq_len"]),
                hc_streams=profile.hc_streams,
                hidden_size=profile.hidden_size,
                hc_layout=hc_layout,
            )
            return replace_hidden_tensor(out, h_new)

        return _hook

    rng = np.random.default_rng(cfg.seed)
    loss_history: List[float] = []
    kl_history: List[float] = []
    margin_history: List[float] = []
    n_pairs = len(train_encoded)
    micro_bs = max(1, min(int(cfg.micro_batch_size), n_pairs))

    try:
        for idx_s, l in enumerate(ordered_layers):
            handles.append(blocks[l].register_forward_hook(_make_steer_hook(idx_s)))

        val_margin_init = _eval_validation_margin(
            model,
            val_encoded,
            active_state,
            use_sequence_sum=cfg.use_sequence_sum,
            supports_ltk=supports_ltk,
        )

        neutral_cursor = 0
        for _epoch in range(max(1, cfg.epochs)):
            order = rng.permutation(n_pairs).tolist()
            for b_start in range(0, n_pairs, micro_bs):
                batch_indices = order[b_start : b_start + micro_bs]
                actual_bs = float(len(batch_indices))
                optimizer.zero_grad(set_to_none=True)

                for pair_idx in batch_indices:
                    pos_ids, pos_start, neg_ids, neg_start, lp_pos_ref, lp_neg_ref = train_encoded[pair_idx]
                    pair_loss_val = 0.0
                    pair_margin_val = 0.0

                    # Chain-rule decoupled backward: ONLY ONE forward graph is live at a time!
                    # Guarantees active_state NEVER mutates during use_reentrant=False recomputation!
                    for sign_val in (1.0, -1.0):
                        with torch.no_grad():
                            active_state["sign"] = sign_val
                            active_state["start"] = max(0, pos_start - 1)
                            active_state["seq_len"] = int(pos_ids.shape[1])
                            lp_pos_v = float(
                                _response_logprob(
                                    model,
                                    pos_ids,
                                    pos_start,
                                    use_sequence_sum=cfg.use_sequence_sum,
                                    supports_ltk=supports_ltk,
                                ).item()
                            )
                            active_state["start"] = max(0, neg_start - 1)
                            active_state["seq_len"] = int(neg_ids.shape[1])
                            lp_neg_v = float(
                                _response_logprob(
                                    model,
                                    neg_ids,
                                    neg_start,
                                    use_sequence_sum=cfg.use_sequence_sum,
                                    supports_ltk=supports_ltk,
                                ).item()
                            )

                        margin_v = sign_val * ((lp_pos_v - lp_pos_ref) - (lp_neg_v - lp_neg_ref))
                        bm = float(cfg.beta) * margin_v
                        # Numerically stable -logsigmoid(bm) and sigmoid(-bm)
                        pref_loss_v = math.log1p(math.exp(-bm)) if bm >= 0.0 else (-bm + math.log1p(math.exp(bm)))
                        sig_neg_bm = 1.0 / (1.0 + math.exp(min(bm, 60.0))) if bm >= -60.0 else 1.0
                        # d(0.5 * (-logsigmoid(beta * margin)) / actual_bs) / d(margin)
                        g_margin = -0.5 * float(cfg.beta) * sig_neg_bm / actual_bs

                        # Pass 1: pos backward alone (active_state stays fixed through recomputation)
                        active_state["sign"] = sign_val
                        active_state["start"] = max(0, pos_start - 1)
                        active_state["seq_len"] = int(pos_ids.shape[1])
                        lp_pos = _response_logprob(
                            model,
                            pos_ids,
                            pos_start,
                            use_sequence_sum=cfg.use_sequence_sum,
                            supports_ltk=supports_ltk,
                        )
                        ((g_margin * sign_val) * lp_pos).backward()

                        # Pass 2: neg backward alone (active_state stays fixed through recomputation)
                        active_state["sign"] = sign_val
                        active_state["start"] = max(0, neg_start - 1)
                        active_state["seq_len"] = int(neg_ids.shape[1])
                        lp_neg = _response_logprob(
                            model,
                            neg_ids,
                            neg_start,
                            use_sequence_sum=cfg.use_sequence_sum,
                            supports_ltk=supports_ltk,
                        )
                        ((-g_margin * sign_val) * lp_neg).backward()

                        pair_loss_val += 0.5 * pref_loss_v
                        pair_margin_val += 0.5 * margin_v

                    # Separate forward/backward pass for neutral-text KL anchor (including token -1!)
                    kl_val = 0.0
                    if cfg.kl_weight > 0.0 and neutral_ref_cache:
                        n_ids, ref_lp_cpu = neutral_ref_cache[neutral_cursor % len(neutral_ref_cache)]
                        neutral_cursor += 1
                        k_tail = int(ref_lp_cpu.shape[1])
                        active_state["sign"] = 1.0
                        active_state["start"] = max(0, int(n_ids.shape[1]) - k_tail)
                        active_state["seq_len"] = int(n_ids.shape[1])
                        fwd_kw = {"input_ids": n_ids, "use_cache": False}
                        if supports_ltk:
                            fwd_kw["logits_to_keep"] = k_tail
                        out_n = model(**fwd_kw)
                        logits_n = out_n.logits if hasattr(out_n, "logits") else out_n[0]
                        steered_tail = logits_n[:, -k_tail:, :]
                        kl_term = compute_token_mean_kl(steered_tail, ref_lp_cpu)
                        ((cfg.kl_weight * kl_term) / actual_bs).backward()
                        kl_val = float(kl_term.detach().item())

                    active_state["sign"] = 0.0
                    loss_history.append(pair_loss_val + cfg.kl_weight * kl_val)
                    kl_history.append(kl_val)
                    margin_history.append(pair_margin_val)

                torch.nn.utils.clip_grad_norm_([deltas], max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                _project_and_normalize_deltas(deltas, ordered_layers, q_forbid_map)
                if progress_cb is not None:
                    progress_cb()

        val_margin_final = _eval_validation_margin(
            model,
            val_encoded,
            active_state,
            use_sequence_sum=cfg.use_sequence_sum,
            supports_ltk=supports_ltk,
        )
    finally:
        active_state["sign"] = 0.0
        for h in handles:
            h.remove()
        if cfg.gradient_checkpointing:
            _restore_checkpointing(model, ckpt_enabled, extra_handles, saved_modes)
        for name, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(name, False))

    trained_np = deltas.detach().cpu().numpy().astype(np.float32)
    cos_vals: List[float] = []
    for idx_s in range(len(ordered_layers)):
        for s in range(profile.hc_streams):
            a = init_projected_np[idx_s, s].astype(np.float64)
            b = trained_np[idx_s, s].astype(np.float64)
            cos_vals.append(float(np.dot(a, b) / (max(np.linalg.norm(a), 1e-8) * max(np.linalg.norm(b), 1e-8))))
    cos_init_final = float(np.mean(cos_vals)) if cos_vals else 1.0

    if not np.all(np.isfinite(trained_np)):
        raise ValueError("BiPO produced non-finite steering directions")

    # Strictly require BiPO to beat CAA on held-out validation pairs (otherwise keep CAA init!)
    used_fallback = False
    chosen_np = trained_np
    if val_encoded and (val_margin_final <= val_margin_init):
        chosen_np = init_projected_np.astype(np.float32)
        used_fallback = True

    out_dirs: Dict[int, np.ndarray] = {}
    for idx_s, l in enumerate(ordered_layers):
        arr = chosen_np[idx_s]
        unit = np.zeros_like(arr, dtype=np.float32)
        for s in range(profile.hc_streams):
            nrm = float(np.linalg.norm(arr[s]))
            if not np.isfinite(nrm) or nrm < 1e-8:
                raise ValueError(f"Zero-norm direction after BiPO at layer {l} stream {s}")
            unit[s] = arr[s] / nrm
        out_dirs[l] = unit

    metrics = BipoTrainingMetrics(
        expert="",
        steps=len(loss_history),
        initial_loss=loss_history[0] if loss_history else 0.0,
        final_loss=loss_history[-1] if loss_history else 0.0,
        mean_kl=float(np.mean(kl_history)) if kl_history else 0.0,
        mean_margin=float(np.mean(margin_history)) if margin_history else 0.0,
        val_margin_init=float(val_margin_init),
        val_margin_final=float(val_margin_final),
        cos_init_final=float(cos_init_final),
        used_fallback_caa=bool(used_fallback),
    )
    return out_dirs, metrics


def train_control_vectors(
    model: nn.Module,
    tokenizer: Any,
    dataset: ForgeDataset,
    caa_result: CaaExtractionResult,
    profile: ModelProfile,
    layers: Sequence[int],
    *,
    method: str = "auto",
    bipo_cfg: Optional[BipoConfig] = None,
    refusal_rank: int = 2,
    cjk_rank: int = 6,
    enable_thinking: Optional[bool] = None,
    progress_cb: Optional[Callable[[], None]] = None,
) -> BipoResult:
    """Train or refine expert directions via ``caa`` or checkpoint-safe Projected KL-anchored ``bipo``."""
    resolved = resolve_method(method, profile)
    ordered_layers = sorted(set(int(l) for l in layers))

    if resolved == "caa":
        out_dirs = {
            e: {l: caa_result.directions[e][l].copy() for l in ordered_layers}
            for e in caa_result.expert_names
        }
        return BipoResult(method_used="caa", directions=out_dirs, metrics={})

    cfg = bipo_cfg or BipoConfig()
    expert_pairs = dataset.expert_pairs()
    neutral_prompts = dataset.get_neutral_prompts()
    _, _, q_forbid_map = build_forbidden_subspaces(
        caa_result,
        ordered_layers,
        profile,
        refusal_rank=refusal_rank,
        cjk_rank=cjk_rank,
    )

    out_dirs: Dict[str, Dict[int, np.ndarray]] = {}
    metrics_map: Dict[str, BipoTrainingMetrics] = {}

    for i, expert in enumerate(caa_result.expert_names):
        # Initialize per-layer BiPO target_cos from raw CAA cosines (avoiding dead-clamp zero gradients!)
        per_layer_tc: Dict[int, float] = {}
        for l in ordered_layers:
            c_list = calibrate_target_cos_per_stream(
                caa_result.raw_positive_activations[expert][l],
                caa_result.directions[expert][l],
                raw_baseline_acts=caa_result.raw_negative_activations[expert][l],
                kappa=0.5,
                min_cos=0.06,
                max_cos=0.35,
            )
            # Nudge slightly above empirical median so positive tokens stay inside the active clamp gradient zone
            per_layer_tc[l] = float(min(0.40, max(0.08, float(np.mean(c_list)) + 0.04)))

        exp_cfg = BipoConfig(
            epochs=cfg.epochs,
            lr=cfg.lr,
            beta=cfg.beta,
            kl_weight=cfg.kl_weight,
            use_sequence_sum=cfg.use_sequence_sum,
            target_cos=cfg.target_cos,
            v_norm_cap_ratio=cfg.v_norm_cap_ratio,
            micro_batch_size=cfg.micro_batch_size,
            max_length=cfg.max_length,
            gradient_checkpointing=cfg.gradient_checkpointing,
            seed=cfg.seed + i * 17,
        )
        dirs_e, m_e = _train_single_expert_bipo(
            model=model,
            tokenizer=tokenizer,
            pairs=expert_pairs[expert],
            neutral_prompts=neutral_prompts,
            init_dirs=caa_result.directions[expert],
            layers=ordered_layers,
            residual_norm_p90=caa_result.residual_norm_p90,
            q_forbid_map=q_forbid_map,
            profile=profile,
            cfg=exp_cfg,
            per_layer_target_cos=per_layer_tc,
            enable_thinking=enable_thinking,
            progress_cb=progress_cb,
        )
        out_dirs[expert] = dirs_e
        metrics_map[expert] = BipoTrainingMetrics(
            expert=expert,
            steps=m_e.steps,
            initial_loss=m_e.initial_loss,
            final_loss=m_e.final_loss,
            mean_kl=m_e.mean_kl,
            mean_margin=m_e.mean_margin,
            val_margin_init=m_e.val_margin_init,
            val_margin_final=m_e.val_margin_final,
            cos_init_final=m_e.cos_init_final,
            used_fallback_caa=m_e.used_fallback_caa,
        )

    return BipoResult(method_used="bipo", directions=out_dirs, metrics=metrics_map)
