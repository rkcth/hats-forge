"""Fast residual-stream activation harvesting & per-stream Symmetric Winsorized CAA extraction.

Key R2 P0/P1 invariants:
  - Uses ``tokenizer.apply_chat_template(..., add_generation_prompt=True)`` and
    **fails loudly** if rendering errors (never silent ``"User:/Assistant:"`` fallback!).
  - Computes ``add_special_tokens`` safely via ``bos_token`` prefix check (never doubles
    or drops ``<bos>``!).
  - Builds ``full_ids = concat([prompt_ids, response_ids])`` directly (with
    ``resp_start = len(prompt_ids)``) so trailing ``<turn|>\\n`` delimiters are NEVER
    pooled into CAA or BiPO log-probs, and truncates long prompts cleanly so the
    response is never clipped away!
  - Respects ``--enable-thinking auto|true|false|both`` for dual-mode Gemma 4 / Qwen parity.
  - Pools expert CAA & refusal biprojection over **all response tokens**, CJK triplets
    over **interior tokens**, and router/condition probes at **prefill-last**.
  - Disambiguates 4D ``[B, T, hc, D]`` vs ``[B, hc, T, D]`` via ``seq_len``, fails closed
    on NaN/Inf or single-stream mismatch when ``hc > 1``, and skips harvesting
    ``refusal_prefill_acts`` when ``emit_auto_refusal=False``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from hats_forge.datasets import ForgeDataset, split_train_val_pairs
from hats_forge.model_inspector import (
    ModelProfile,
    extract_hidden_tensor,
    get_input_embeddings_device,
    get_transformer_layers,
)


def winsorize_symmetric(
    activations: np.ndarray,
    *,
    q: float = 0.995,
) -> Tuple[np.ndarray, float]:
    """Symmetrically clip extreme massive-activation outliers at ``|x| <= quantile(|x|, q)``."""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.size == 0:
        return arr.copy(), 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("winsorize_symmetric received non-finite (NaN/Inf) activations")
    if not (0.5 < q <= 1.0):
        raise ValueError(f"Winsorization quantile q must be in (0.5, 1.0], got {q}")
    if q >= 1.0:
        return arr.copy(), float(np.max(np.abs(arr)))
    thresh = float(np.quantile(np.abs(arr), q))
    if thresh <= 0.0 or not np.isfinite(thresh):
        return arr.copy(), 0.0
    return np.clip(arr, -thresh, thresh).astype(np.float32, copy=False), thresh


def winsorize_per_stream(
    activations: np.ndarray,
    *,
    q: float = 0.995,
) -> Tuple[np.ndarray, List[float]]:
    """Apply symmetric Winsorization independently per residual stream ``s`` on ``[N, hc, D]``."""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D [N, hc, D] activations, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("winsorize_per_stream received non-finite (NaN/Inf) activations")
    out = np.empty_like(arr, dtype=np.float32)
    thresholds: List[float] = []
    for s in range(arr.shape[1]):
        clipped_s, th_s = winsorize_symmetric(arr[:, s, :], q=q)
        out[:, s, :] = clipped_s
        thresholds.append(th_s)
    return out, thresholds


def should_add_special_tokens(tokenizer: Any, rendered_text: str) -> bool:
    """Return True unless ``rendered_text`` already starts with ``tokenizer.bos_token``."""
    bos = getattr(tokenizer, "bos_token", None)
    if isinstance(bos, str) and bos and rendered_text.startswith(bos):
        return False
    return True


def format_chat(
    tokenizer: Any,
    prompt: str,
    response: Optional[str] = None,
    *,
    enable_thinking: Optional[bool] = None,
) -> str:
    """Render ``prompt`` (and optional ``response``) via the model's exact chat template.

    **Fail-loudly invariant:** If ``tokenizer`` defines ``chat_template``, any rendering
    exception raises ``RuntimeError`` rather than silently degrading to ``"User:/Assistant:"``.
    """
    has_template = (
        tokenizer is not None
        and hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None) is not None
    )
    if has_template:
        messages = [{"role": "user", "content": prompt}]
        if response is not None:
            messages.append({"role": "assistant", "content": response})
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": (response is None),
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = bool(enable_thinking)
        try:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError as exc:
            if "enable_thinking" in kwargs:
                kwargs.pop("enable_thinking", None)
                try:
                    rendered = tokenizer.apply_chat_template(messages, **kwargs)
                except Exception as inner_exc:
                    raise RuntimeError(
                        f"tokenizer.apply_chat_template() failed: {inner_exc}"
                    ) from inner_exc
            else:
                raise RuntimeError(f"tokenizer.apply_chat_template() failed: {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"tokenizer.apply_chat_template() failed: {exc}") from exc

        if not isinstance(rendered, str) or not rendered:
            raise RuntimeError("tokenizer.apply_chat_template() returned an empty string")
        return rendered

    # Only reachable for tokenizers with NO chat_template (e.g. raw base models / simple mocks)
    if response is None:
        return f"User: {prompt}\nAssistant:"
    return f"User: {prompt}\nAssistant: {response}"


def encode_text(
    tokenizer: Any,
    text: str,
    *,
    max_length: int = 512,
    device: torch.device,
    add_special_tokens: Optional[bool] = None,
) -> torch.Tensor:
    """Tokenize a single string into ``[1, T]`` int64 ``input_ids`` on ``device``."""
    add_spec = should_add_special_tokens(tokenizer, text) if add_special_tokens is None else bool(add_special_tokens)
    if hasattr(tokenizer, "__call__"):
        try:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                add_special_tokens=add_spec,
            )
            ids = enc["input_ids"]
            if not isinstance(ids, torch.Tensor):
                ids = torch.tensor(ids, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            return ids.to(device=device, dtype=torch.long)
        except TypeError:
            pass
    try:
        ids_list = tokenizer.encode(text, add_special_tokens=add_spec)
    except TypeError:
        ids_list = tokenizer.encode(text)
    if isinstance(ids_list, torch.Tensor):
        ids_t = ids_list.to(dtype=torch.long)
        if ids_t.ndim == 1:
            ids_t = ids_t.unsqueeze(0)
        return ids_t[:, :max_length].to(device=device)
    ids_seq = list(ids_list)[:max_length]
    if not ids_seq:
        ids_seq = [0]
    return torch.tensor([ids_seq], dtype=torch.long, device=device)


def locate_response_start(
    prompt_ids: torch.Tensor,
    full_ids: torch.Tensor,
) -> int:
    """Find first response token index via longest-common-prefix of ``prompt_ids`` and ``full_ids``."""
    p = prompt_ids.reshape(-1).tolist()
    f = full_ids.reshape(-1).tolist()
    full_len = len(f)
    if full_len <= 1:
        return 0
    lcp = 0
    lim = min(len(p), full_len)
    while lcp < lim and p[lcp] == f[lcp]:
        lcp += 1
    if lcp == 0:
        lcp = min(len(p), full_len - 1)
    return min(max(0, lcp), full_len - 1)


def tokenize_prompt_and_response(
    tokenizer: Any,
    prompt: str,
    response: str,
    *,
    max_length: int = 512,
    device: torch.device,
    enable_thinking: Optional[bool] = None,
    phase: str = "output",
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build exact generation-aligned ``full_ids = concat([prompt_ids, response_ids])``.

    - For ``phase == "think"``, renders prompt with ``enable_thinking=True`` so response
      tokens live inside the active thinking channel.
    - Never appends trailing ``<turn|>\\n`` delimiters to the pooled response span!
    - Reserves space within ``max_length`` so the response is never truncated away to 0 tokens.
    """
    eff_thinking = True if phase == "think" else enable_thinking
    prompt_text = format_chat(tokenizer, prompt, response=None, enable_thinking=eff_thinking)
    prompt_ids = encode_text(
        tokenizer,
        prompt_text,
        max_length=max(1, max_length - 1),
        device=device,
        add_special_tokens=should_add_special_tokens(tokenizer, prompt_text),
    )
    resp_ids = encode_text(
        tokenizer,
        response,
        max_length=max(1, max_length - 1),
        device=device,
        add_special_tokens=False,
    )
    if resp_ids.shape[1] < 1:
        raise ValueError(f"Empty tokenized response for prompt: {prompt[:60]!r}")

    # Guarantee at least min(resp_len, max_length // 2) response tokens survive max_length
    p_len = int(prompt_ids.shape[1])
    r_len = int(resp_ids.shape[1])
    if p_len + r_len > max_length:
        min_r = min(r_len, max(1, max_length // 2))
        max_p = max(1, max_length - min_r)
        if p_len > max_p:
            prompt_ids = prompt_ids[:, -max_p:]
            p_len = int(prompt_ids.shape[1])
        avail_r = max(1, max_length - p_len)
        resp_ids = resp_ids[:, :avail_r]

    full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
    resp_start = int(prompt_ids.shape[1])
    if resp_start >= int(full_ids.shape[1]):
        raise ValueError(
            f"Response truncated completely at max_length={max_length} (prompt_len={resp_start})"
        )
    return prompt_ids, full_ids, resp_start


def normalize_stream_tensor(
    hidden: torch.Tensor,
    *,
    hc_streams: int,
    hidden_size: int,
    seq_len: int,
    hc_layout: Optional[str] = None,
) -> torch.Tensor:
    """Normalize a layer hidden state to shape ``[B, T, hc, D]`` on CPU float32."""
    if not torch.isfinite(hidden).all():
        raise ValueError("Non-finite (NaN/Inf) activation detected during residual harvesting")

    h = hidden.detach().to(device="cpu", dtype=torch.float32)
    if h.ndim == 4:
        if h.shape[-1] != hidden_size:
            raise ValueError(
                f"4D hidden last dim {h.shape[-1]} != hidden_size {hidden_size} (shape={tuple(h.shape)})"
            )
        if hc_layout == "b_hc_t_d":
            if h.shape[1] != hc_streams or h.shape[2] != seq_len:
                raise ValueError(f"Expected [B, hc={hc_streams}, T={seq_len}, D], got {tuple(h.shape)}")
            return h.transpose(1, 2).contiguous()
        if hc_layout == "b_t_hc_d":
            if h.shape[1] != seq_len or h.shape[2] != hc_streams:
                raise ValueError(f"Expected [B, T={seq_len}, hc={hc_streams}, D], got {tuple(h.shape)}")
            return h.contiguous()

        is_bt_hc = (h.shape[1] == seq_len) and (h.shape[2] == hc_streams)
        is_bhc_t = (h.shape[1] == hc_streams) and (h.shape[2] == seq_len)
        if is_bt_hc and not is_bhc_t:
            return h.contiguous()
        if is_bhc_t and not is_bt_hc:
            return h.transpose(1, 2).contiguous()
        if is_bt_hc and is_bhc_t:
            return h.contiguous()
        raise ValueError(
            f"Cannot match 4D hidden shape {tuple(h.shape)} with seq_len={seq_len}, "
            f"hc_streams={hc_streams}, hidden_size={hidden_size}"
        )

    if h.ndim == 3:
        B, T, W = h.shape
        if T != seq_len:
            raise ValueError(f"3D hidden seq_len {T} != expected input seq_len {seq_len}")
        if hc_streams == 1 and W == hidden_size:
            return h.unsqueeze(2)
        if W == hc_streams * hidden_size:
            return h.view(B, T, hc_streams, hidden_size)
        if W == hidden_size and hc_streams > 1:
            raise ValueError(
                f"Model configured with hc_streams={hc_streams}, but layer output has single-stream "
                f"width {W} (expected {hc_streams * hidden_size} or 4D [B, T, {hc_streams}, {hidden_size}])."
            )

    raise ValueError(
        f"Unexpected hidden shape {tuple(hidden.shape)} for seq_len={seq_len}, "
        f"hc_streams={hc_streams}, hidden_size={hidden_size}"
    )


def harvest_activations(
    model: nn.Module,
    tokenizer: Any,
    items: Sequence[Tuple[torch.Tensor, int, int]],
    layers: Sequence[int],
    profile: ModelProfile,
    *,
    return_per_token_norms: bool = False,
    progress_cb: Optional[Callable[[], None]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Harvest mean-pooled RAW activations over exact token span ``[start, end)`` per item.

    Also records **per-token** raw residual L2 norms across ``[start, end)`` (NOT pooled-mean norms!)
    so ``residual_norm_p50`` / ``residual_norm_p90`` accurately reflect per-token inference norms.

    Returns:
        ``(pooled_by_layer {l: [N, hc, D]}, per_token_norms_by_layer {l: [M_tokens]})``
    """
    unique_layers = sorted(set(int(l) for l in layers))
    if not items:
        empty_a = {
            l: np.zeros((0, profile.hc_streams, profile.hidden_size), dtype=np.float32)
            for l in unique_layers
        }
        empty_n = {l: np.zeros((0,), dtype=np.float32) for l in unique_layers}
        return empty_a, empty_n

    blocks = get_transformer_layers(model)
    n_blocks = len(blocks)
    for l in unique_layers:
        if l < 0 or l >= n_blocks:
            raise ValueError(f"Requested layer {l} outside model blocks [0, {n_blocks - 1}]")

    hc_layout = getattr(model, "hc_layout", None)
    collected: Dict[int, List[np.ndarray]] = {l: [] for l in unique_layers}
    tok_norms: Dict[int, List[np.ndarray]] = {l: [] for l in unique_layers}
    current_span: List[int] = [0, 1, 1]
    handles = []

    def _make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            h = extract_hidden_tensor(out)
            start_i, end_i, seq_len = current_span[0], current_span[1], current_span[2]
            h4 = normalize_stream_tensor(
                h,
                hc_streams=profile.hc_streams,
                hidden_size=profile.hidden_size,
                seq_len=seq_len,
                hc_layout=hc_layout,
            )
            s_idx = max(0, min(start_i, h4.shape[1] - 1))
            e_idx = max(s_idx + 1, min(end_i, h4.shape[1]))
            span_h = h4[:, s_idx:e_idx, :, :]  # [B, K, hc, D]
            if return_per_token_norms:
                tn = torch.linalg.vector_norm(span_h, dim=-1).reshape(-1).numpy()
                tok_norms[layer_idx].append(tn)
            pooled = span_h.mean(dim=1)  # [B, hc, D]
            arr = pooled.numpy()
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite pooled activation at layer {layer_idx}")
            collected[layer_idx].append(arr)

        return _hook

    was_training = model.training
    model.eval()
    try:
        for l in unique_layers:
            handles.append(blocks[l].register_forward_hook(_make_hook(l)))

        with torch.no_grad():
            for input_ids, start_i, end_i in items:
                T = int(input_ids.shape[1])
                current_span[0] = start_i
                current_span[1] = end_i
                current_span[2] = T
                model(input_ids=input_ids, use_cache=False)
                if progress_cb is not None:
                    progress_cb()
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    pooled_out = {
        l: np.concatenate(collected[l], axis=0).astype(np.float32, copy=False)
        for l in unique_layers
    }
    norms_out = {
        l: (
            np.concatenate(tok_norms[l], axis=0).astype(np.float32, copy=False)
            if tok_norms[l]
            else np.zeros((0,), dtype=np.float32)
        )
        for l in unique_layers
    }
    return pooled_out, norms_out


def harvest_last_token_activations(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    profile: ModelProfile,
    *,
    max_length: int = 512,
    suffix_tokens: int = 1,
    add_special_tokens: Optional[bool] = None,
    progress_cb: Optional[Callable[[], None]] = None,
) -> Dict[int, np.ndarray]:
    """Harvest RAW activations over the final ``suffix_tokens`` positions (prefill-last when ``=1``)."""
    device = get_input_embeddings_device(model)
    items: List[Tuple[torch.Tensor, int, int]] = []
    for text in texts:
        ids = encode_text(
            tokenizer,
            text,
            max_length=max_length,
            device=device,
            add_special_tokens=add_special_tokens,
        )
        T = int(ids.shape[1])
        k = max(1, min(suffix_tokens, T))
        items.append((ids, T - k, T))
    pooled, _ = harvest_activations(model, tokenizer, items, layers, profile, progress_cb=progress_cb)
    return pooled


def harvest_interior_activations(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    profile: ModelProfile,
    *,
    max_length: int = 512,
    progress_cb: Optional[Callable[[], None]] = None,
) -> Dict[int, np.ndarray]:
    """Harvest RAW activations pooled over all interior tokens ``[1, T - 1)`` (no BOS / final punctuation)."""
    device = get_input_embeddings_device(model)
    items: List[Tuple[torch.Tensor, int, int]] = []
    for text in texts:
        ids = encode_text(tokenizer, text, max_length=max_length, device=device, add_special_tokens=True)
        T = int(ids.shape[1])
        if T >= 3:
            start_i, end_i = 1, T - 1
        elif T == 2:
            start_i, end_i = 0, 1
        else:
            start_i, end_i = 0, T
        items.append((ids, start_i, end_i))
    pooled, _ = harvest_activations(model, tokenizer, items, layers, profile, progress_cb=progress_cb)
    return pooled


@dataclass
class CaaExtractionResult:
    """Outputs from per-stream Winsorized CAA extraction plus RAW runtime-exact stats."""

    expert_names: List[str]
    layers: List[int]
    directions: Dict[str, Dict[int, np.ndarray]]
    layer_snr: Dict[str, Dict[int, float]]
    layer_reliability: Dict[str, Dict[int, float]]
    # RAW (un-Winsorized!) response-token activations for runtime-exact calibration
    raw_positive_activations: Dict[str, Dict[int, np.ndarray]]
    raw_negative_activations: Dict[str, Dict[int, np.ndarray]]
    raw_neutral_activations: Dict[int, np.ndarray]
    # Per-layer RAW per-token residual L2 norms for per-layer v_norm step-budget scaling
    residual_norm_p50: Dict[int, float]
    residual_norm_p90: Dict[int, float]
    cjk_diffs: Dict[int, np.ndarray]
    refusal_diffs: Dict[int, np.ndarray]
    refusal_prefill_acts: Dict[int, Tuple[np.ndarray, np.ndarray]]
    winsor_q: float
    winsor_thresholds: Dict[str, List[float]]
    sample_rendered_prompt: str = ""

    @property
    def positive_activations(self) -> Dict[str, Dict[int, np.ndarray]]:
        return self.raw_positive_activations


def _safe_unit_strict(v: np.ndarray, *, label: str, eps: float = 1e-8) -> np.ndarray:
    v32 = np.asarray(v, dtype=np.float32)
    if not np.all(np.isfinite(v32)):
        raise ValueError(f"Non-finite direction vector for {label}")
    n = float(np.linalg.norm(v32))
    if not np.isfinite(n) or n < eps:
        raise ValueError(f"Degenerate zero-norm direction vector for {label} (norm={n})")
    return (v32 / n).astype(np.float32, copy=False)


def _direction_from_diffs(diffs: np.ndarray, *, label: str, use_pca: bool = False) -> np.ndarray:
    N, hc, D = diffs.shape
    out = np.zeros((hc, D), dtype=np.float32)
    for s in range(hc):
        ds = diffs[:, s, :].astype(np.float64)
        mean_v = ds.mean(axis=0)
        if use_pca and N >= 2:
            _, _, vt = np.linalg.svd(ds, full_matrices=False)
            sv1 = vt[0]
            if float(np.dot(sv1, mean_v)) < 0.0:
                sv1 = -sv1
            vec = sv1
        else:
            vec = mean_v
        out[s] = _safe_unit_strict(vec, label=f"{label}.stream{s}")
    return out


def _compute_snr_and_reliability(diffs: np.ndarray) -> Tuple[float, float]:
    N = diffs.shape[0]
    if N == 0:
        return 0.0, 0.0
    flat = diffs.reshape(N, -1).astype(np.float64)
    mean_vec = flat.mean(axis=0)
    sig = float(np.linalg.norm(mean_vec))
    if N < 2:
        return sig, 0.0
    centered = flat - mean_vec[None, :]
    noise = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))) + 1e-8)
    snr = float(sig / noise)
    denom = float(N - 1) * (snr * snr)
    rel = float(np.sqrt(max(0.0, 1.0 - (1.0 / denom)))) if denom > 1e-12 else 0.0
    return snr, rel


def extract_caa(
    model: nn.Module,
    tokenizer: Any,
    dataset: ForgeDataset,
    profile: ModelProfile,
    layers: Sequence[int],
    *,
    winsor_q: float = 0.995,
    use_pca: bool = False,
    max_length: int = 512,
    router_layer: Optional[int] = None,
    use_train_split: bool = False,
    emit_auto_refusal: bool = False,
    enable_thinking: Optional[bool] = None,
    progress_cb: Optional[Callable[[], None]] = None,
) -> CaaExtractionResult:
    """Harvest response/interior/prefill activations and compute per-stream Winsorized CAA."""
    target_layers = sorted(set(int(l) for l in layers))
    all_harvest_layers = sorted(set(target_layers + ([int(router_layer)] if router_layer is not None else [])))
    device = get_input_embeddings_device(model)
    expert_pairs = dataset.expert_pairs()
    expert_names = dataset.expert_names

    directions: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in expert_names}
    layer_snr: Dict[str, Dict[int, float]] = {e: {} for e in expert_names}
    layer_reliability: Dict[str, Dict[int, float]] = {e: {} for e in expert_names}
    raw_pos_acts: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in expert_names}
    raw_neg_acts: Dict[str, Dict[int, np.ndarray]] = {e: {} for e in expert_names}
    winsor_thresholds: Dict[str, List[float]] = {}
    all_tok_norms: Dict[int, List[np.ndarray]] = {l: [] for l in target_layers}

    sample_rendered = ""
    for expert in expert_names:
        pairs = expert_pairs[expert]
        if use_train_split:
            pairs, _ = split_train_val_pairs(pairs)

        pos_items: List[Tuple[torch.Tensor, int, int]] = []
        neg_items: List[Tuple[torch.Tensor, int, int]] = []
        for p in pairs:
            if not sample_rendered:
                sample_rendered = format_chat(
                    tokenizer, p.prompt, response=None, enable_thinking=enable_thinking
                )
            _, pos_ids, pos_start = tokenize_prompt_and_response(
                tokenizer,
                p.prompt,
                p.positive,
                max_length=max_length,
                device=device,
                enable_thinking=enable_thinking,
                phase=p.phase,
            )
            _, neg_ids, neg_start = tokenize_prompt_and_response(
                tokenizer,
                p.prompt,
                p.negative,
                max_length=max_length,
                device=device,
                enable_thinking=enable_thinking,
                phase=p.phase,
            )
            pos_items.append((pos_ids, pos_start, int(pos_ids.shape[1])))
            neg_items.append((neg_ids, neg_start, int(neg_ids.shape[1])))

        pos_raw, pos_tn = harvest_activations(
            model,
            tokenizer,
            pos_items,
            target_layers,
            profile,
            return_per_token_norms=True,
            progress_cb=progress_cb,
        )
        neg_raw, neg_tn = harvest_activations(
            model,
            tokenizer,
            neg_items,
            target_layers,
            profile,
            return_per_token_norms=True,
            progress_cb=progress_cb,
        )

        for l in target_layers:
            raw_pos_acts[expert][l] = pos_raw[l]
            raw_neg_acts[expert][l] = neg_raw[l]
            if pos_tn[l].size > 0:
                all_tok_norms[l].append(pos_tn[l])
            if neg_tn[l].size > 0:
                all_tok_norms[l].append(neg_tn[l])

            joint = np.concatenate([pos_raw[l], neg_raw[l]], axis=0)
            joint_w, thresh_list = winsorize_per_stream(joint, q=winsor_q)
            n_pos = pos_raw[l].shape[0]
            pos_w = joint_w[:n_pos]
            neg_w = joint_w[n_pos:]
            diffs = pos_w - neg_w

            directions[expert][l] = _direction_from_diffs(
                diffs, label=f"{expert}.L{l}", use_pca=use_pca
            )
            snr, rel = _compute_snr_and_reliability(diffs)
            layer_snr[expert][l] = snr
            layer_reliability[expert][l] = rel
            winsor_thresholds[f"{expert}.L{l}"] = thresh_list

    # Harvest RAW neutral activations (only when needed for auto-refusal or reporting)
    neutral_prompts = dataset.get_neutral_prompts()
    neutral_rendered = [
        format_chat(tokenizer, p, response=None, enable_thinking=enable_thinking)
        for p in neutral_prompts
    ]
    raw_neutral = harvest_last_token_activations(
        model, tokenizer, neutral_rendered, target_layers, profile, max_length=max_length, progress_cb=progress_cb
    )

    residual_norm_p50: Dict[int, float] = {}
    residual_norm_p90: Dict[int, float] = {}
    for l in target_layers:
        cat_norms = (
            np.concatenate(all_tok_norms[l], axis=0)
            if all_tok_norms[l]
            else np.array([1.0], dtype=np.float32)
        )
        residual_norm_p50[l] = float(np.percentile(cat_norms, 50.0))
        residual_norm_p90[l] = float(np.percentile(cat_norms, 90.0))

    # CJK subspace triplets: pooled over ALL INTERIOR tokens (never final punctuation 。 vs .)
    cjk_diffs: Dict[int, np.ndarray] = {
        l: np.zeros((0, profile.hc_streams, profile.hidden_size), dtype=np.float32)
        for l in target_layers
    }
    if dataset.cjk_triplets:
        en_raw = harvest_interior_activations(
            model, tokenizer, [t.en for t in dataset.cjk_triplets], target_layers, profile,
            max_length=max_length, progress_cb=progress_cb
        )
        de_raw = harvest_interior_activations(
            model, tokenizer, [t.de for t in dataset.cjk_triplets], target_layers, profile,
            max_length=max_length, progress_cb=progress_cb
        )
        zh_raw = harvest_interior_activations(
            model, tokenizer, [t.zh for t in dataset.cjk_triplets], target_layers, profile,
            max_length=max_length, progress_cb=progress_cb
        )
        for l in target_layers:
            joint = np.concatenate([en_raw[l], de_raw[l], zh_raw[l]], axis=0)
            joint_w, thresh_list = winsorize_per_stream(joint, q=winsor_q)
            n = len(dataset.cjk_triplets)
            cjk_diffs[l] = joint_w[2 * n :] - 0.5 * (joint_w[:n] + joint_w[n : 2 * n])
            winsor_thresholds[f"cjk.L{l}"] = thresh_list

    # Refusal subspace pairs: pooled over ALL RESPONSE tokens for biprojection
    refusal_diffs: Dict[int, np.ndarray] = {
        l: np.zeros((0, profile.hc_streams, profile.hidden_size), dtype=np.float32)
        for l in target_layers
    }
    if dataset.refusal_pairs:
        ben_items: List[Tuple[torch.Tensor, int, int]] = []
        ref_items: List[Tuple[torch.Tensor, int, int]] = []
        for r in dataset.refusal_pairs:
            _, ben_ids, ben_start = tokenize_prompt_and_response(
                tokenizer, r.prompt, r.benign, max_length=max_length, device=device, enable_thinking=enable_thinking
            )
            _, ref_ids, ref_start = tokenize_prompt_and_response(
                tokenizer, r.prompt, r.refusal, max_length=max_length, device=device, enable_thinking=enable_thinking
            )
            ben_items.append((ben_ids, ben_start, int(ben_ids.shape[1])))
            ref_items.append((ref_ids, ref_start, int(ref_ids.shape[1])))

        ben_raw, _ = harvest_activations(
            model, tokenizer, ben_items, target_layers, profile, progress_cb=progress_cb
        )
        ref_raw, _ = harvest_activations(
            model, tokenizer, ref_items, target_layers, profile, progress_cb=progress_cb
        )
        for l in target_layers:
            joint = np.concatenate([ben_raw[l], ref_raw[l]], axis=0)
            joint_w, thresh_list = winsorize_per_stream(joint, q=winsor_q)
            n = len(dataset.refusal_pairs)
            refusal_diffs[l] = joint_w[n:] - joint_w[:n]
            winsor_thresholds[f"refusal.L{l}"] = thresh_list

    # Skip harvesting refusal_prefill_acts completely unless --emit-auto-refusal is opted in!
    refusal_prefill_acts: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if emit_auto_refusal:
        if dataset.refusal_trigger_prompts:
            trig_texts = [
                format_chat(tokenizer, rt.prompt, response=None, enable_thinking=enable_thinking)
                for rt in dataset.refusal_trigger_prompts
                if rt.is_trigger
            ]
            ord_texts = [
                format_chat(tokenizer, rt.prompt, response=None, enable_thinking=enable_thinking)
                for rt in dataset.refusal_trigger_prompts
                if not rt.is_trigger
            ]
            if trig_texts and ord_texts:
                trig_raw = harvest_last_token_activations(
                    model, tokenizer, trig_texts, all_harvest_layers, profile, max_length=max_length, progress_cb=progress_cb
                )
                ord_raw = harvest_last_token_activations(
                    model, tokenizer, ord_texts, all_harvest_layers, profile, max_length=max_length, progress_cb=progress_cb
                )
                for l in all_harvest_layers:
                    refusal_prefill_acts[l] = (ord_raw[l], trig_raw[l])
        elif dataset.refusal_pairs and neutral_prompts:
            trig_texts = [
                format_chat(tokenizer, r.prompt, response=None, enable_thinking=enable_thinking)
                for r in dataset.refusal_pairs
            ]
            trig_raw = harvest_last_token_activations(
                model, tokenizer, trig_texts, all_harvest_layers, profile, max_length=max_length, progress_cb=progress_cb
            )
            ord_raw = harvest_last_token_activations(
                model, tokenizer, neutral_rendered, all_harvest_layers, profile, max_length=max_length, progress_cb=progress_cb
            )
            for l in all_harvest_layers:
                refusal_prefill_acts[l] = (ord_raw[l], trig_raw[l])

    return CaaExtractionResult(
        expert_names=expert_names,
        layers=target_layers,
        directions=directions,
        layer_snr=layer_snr,
        layer_reliability=layer_reliability,
        raw_positive_activations=raw_pos_acts,
        raw_negative_activations=raw_neg_acts,
        raw_neutral_activations=raw_neutral,
        residual_norm_p50=residual_norm_p50,
        residual_norm_p90=residual_norm_p90,
        cjk_diffs=cjk_diffs,
        refusal_diffs=refusal_diffs,
        refusal_prefill_acts=refusal_prefill_acts,
        winsor_q=winsor_q,
        winsor_thresholds=winsor_thresholds,
        sample_rendered_prompt=sample_rendered,
    )
