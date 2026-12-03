"""Model architecture inspector for model-agnostic HATS / CAST v3 training.

Auto-detects:
  - exact Radiance ``rad_arch_id()`` / ``controlvector.model_hint``
  - ``num_hidden_layers``, ``hidden_size``, ``vocab_size``
  - ``is_moe`` (sparse Mixture-of-Experts vs dense transformer)
  - ``hc_streams`` (hyper-connection residual stream count, e.g. 1 or 4)
  - multimodal wrappers (e.g. ``Gemma4UnifiedForConditionalGeneration`` -> ``text_config``)
  - hybrid SWA ``layer_types`` (snapping router layer to nearest ``full_attention`` layer)
  - think-close token ID (``</think>``, ``<channel|>``, ``<|end_of_thought|>``, ``<|/think|>``)
  - proportional mid-layer steering band (dense: ``max(8, round(0.20*L))``; MoE: tight ``<= 6``)
  - transformer block list accessor for PyTorch forward/backward hooks
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# Exact Hugging Face config.model_type (lowercase) -> Radiance rad_arch_id() mapping
_ARCH_FAMILY_MAP: Dict[str, str] = {
    "qwen2": "qwen2",
    "qwen2_moe": "qwen2moe",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_next": "qwen3next",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen35": "qwen35",
    "qwen4exp": "qwen4exp",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma4": "gemma4",
    "gemma4_text": "gemma4",
    "gemma4_unified": "gemma4",
    "gemma4_unified_text": "gemma4",
    "gemma4unified": "gemma4",
    "gemma4unifiedtext": "gemma4",
    "llama": "llama",
    "llama4": "llama4",
    "llama4_text": "llama4",
    "mistral": "mistral",
    "mixtral": "llama",
    "deepseek_v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "ricursive": "ricursive",
    "ripple": "ricursive",
    "hy_v4_flash": "hyv4flash",
    "hyv4flash": "hyv4flash",
    "hunyuan": "hyv4flash",
    "hunyuan_v1_moe": "hyv4flash",
    "phi3": "phi3",
    "command-r": "command-r",
    "synthetic_hc": "synthetic_hc",
    "synthetic": "synthetic",
}

# Authoritative allowlist of Radiance rad_arch_id() strings checked by packager.verify_bundle()
RADIANCE_ARCH_ID_ALLOWLIST = frozenset(_ARCH_FAMILY_MAP.values())

# Supported think-close markers across Qwen, Ripple, DeepSeek, and Gemma 4 (<|channel>thought\n...<channel|>)
_THINK_CLOSE_CANDIDATES: Tuple[str, ...] = (
    "</think>",
    "<channel|>",
    "<|end_of_thought|>",
    "<|/think|>",
)


@dataclass(frozen=True)
class ModelProfile:
    """Normalized structural metadata for any CausalLM or Multimodal-Text LM."""

    model_id: str
    model_type: str
    arch_hint: str
    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    is_moe: bool
    is_multimodal: bool
    num_experts_total: int
    hc_streams: int
    think_close_token_id: Optional[int]
    think_close_token_str: Optional[str]
    default_router_layer: int
    default_steer_first: int
    default_steer_last: int
    default_band_width: int
    recommended_method: str  # "bipo" for dense, "caa" for sparse MoE
    layer_types: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_default_layers(
    num_hidden_layers: int,
    *,
    is_moe: bool = False,
    layer_types: Optional[Sequence[str]] = None,
) -> Tuple[int, int, int, int]:
    """Return ``(router_layer, steer_first, steer_last, band_width)``.

    - Router layer defaults to ``~0.35 * L`` (clamped to ``[1, L - 2]``).
      On hybrid SWA models where ``layer_types`` marks ``"full_attention"`` layers
      (e.g. Gemma 4 12B, Ripple-65B), snaps ``router_layer`` to the nearest
      ``full_attention`` layer in ``[1, L - 2]`` so routing sees the full prefix!
    - Steering band width scales proportionally for dense models
      (``max(8, round(0.20 * L))``, clamped to safe mid-layers) and stays tight
      (``<= 6`` layers) for sparse MoE models.
    - Guarantees ``1 <= router_layer <= steer_first <= steer_last <= L - 1``.
    """
    L = int(num_hidden_layers)
    if L < 3:
        raise ValueError(f"Model must have at least 3 layers, got {L}")

    if L <= 6:
        router_layer = 1
        steer_first = max(1, min(L - 2, 1 if L <= 4 else 2))
        steer_last = max(steer_first, min(L - 1, L - 2 if L >= 5 else 2))
        return router_layer, steer_first, steer_last, steer_last - steer_first + 1

    target_router = max(1, min(L - 2, int(round(0.35 * L))))
    router_layer = target_router
    if layer_types and len(layer_types) == L:
        full_indices = [
            idx
            for idx, lt in enumerate(layer_types)
            if 1 <= idx <= L - 2 and ("full" in str(lt).lower() or "global" in str(lt).lower())
        ]
        if full_indices:
            # Prefer nearest full_attention layer (breaking ties toward slightly deeper layer)
            router_layer = min(full_indices, key=lambda idx: (abs(idx - target_router), -idx))

    if is_moe:
        band_width = min(6, max(1, L - 2))
        mid = int(round(0.50 * L))
        steer_first = max(1, mid - (band_width // 2))
        steer_last = min(L - 2, steer_first + band_width - 1)
    else:
        min_dense_w = 8 if L >= 24 else max(2, int(round(0.25 * L)))
        band_width = min(max(min_dense_w, int(round(0.20 * L))), max(1, L - 2))
        # Center around ~0.50L (spanning ~0.40L..0.60L, well before late unembedding cliff)
        mid = int(round(0.50 * L))
        steer_first = max(1, mid - (band_width // 2))
        steer_last = min(L - 2, steer_first + band_width - 1)
        if steer_last - steer_first + 1 < band_width:
            steer_first = max(1, steer_last - band_width + 1)

    if router_layer > steer_first:
        # Keep router at or before steering band start
        if layer_types and len(layer_types) == L:
            earlier_full = [
                idx
                for idx, lt in enumerate(layer_types)
                if 1 <= idx <= steer_first and ("full" in str(lt).lower() or "global" in str(lt).lower())
            ]
            router_layer = max(earlier_full) if earlier_full else max(1, steer_first - 1)
        else:
            router_layer = max(1, steer_first - 1)

    return router_layer, steer_first, steer_last, steer_last - steer_first + 1


def _extract_config_dict(config: Any) -> Tuple[Dict[str, Any], bool]:
    """Flatten config + nested ``text_config`` (for multimodal VLMs like Gemma 4 / Gemma 3)."""
    if isinstance(config, dict):
        d = dict(config)
    elif hasattr(config, "to_dict"):
        d = dict(config.to_dict())
    else:
        d = {k: getattr(config, k) for k in dir(config) if not k.startswith("_")}

    is_multimodal = False
    archs = [str(a) for a in (d.get("architectures") or [])]
    if any("ConditionalGeneration" in a or "Unified" in a or "Vision" in a for a in archs):
        is_multimodal = True

    text_cfg = d.get("text_config")
    if text_cfg is not None and not isinstance(text_cfg, dict) and hasattr(text_cfg, "to_dict"):
        text_cfg = text_cfg.to_dict()
    if isinstance(text_cfg, dict):
        is_multimodal = True
        merged = dict(d)
        # Preserve existing _top_model_type across idempotent calls and drop nested text_config
        top_model_type = d.get("_top_model_type") or d.get("model_type")
        merged.pop("text_config", None)
        merged.update(text_cfg)
        if top_model_type and not text_cfg.get("model_type"):
            merged["model_type"] = top_model_type
        if top_model_type:
            merged["_top_model_type"] = top_model_type
        return merged, is_multimodal

    return d, is_multimodal


def detect_think_close_token(tokenizer: Any) -> Tuple[Optional[int], Optional[str]]:
    """Probe tokenizer for ``</think>`` or Gemma 4 ``<channel|>`` think-close token."""
    if tokenizer is None:
        return None, None

    # 1. Explicit attribute on custom/synthetic tokenizers
    explicit = getattr(tokenizer, "think_close_token_id", None)
    if isinstance(explicit, int) and explicit >= 0:
        tok_str = getattr(tokenizer, "think_close_token_str", "</think>")
        return explicit, str(tok_str)

    # 2. Direct vocabulary lookup (exact single token, no BPE split)
    vocab: Optional[Dict[str, int]] = None
    if hasattr(tokenizer, "get_vocab"):
        try:
            vocab = tokenizer.get_vocab()
        except Exception:
            vocab = None
    if isinstance(vocab, dict):
        for cand in _THINK_CLOSE_CANDIDATES:
            if cand in vocab and isinstance(vocab[cand], int) and vocab[cand] >= 0:
                return int(vocab[cand]), cand

    # 3. convert_tokens_to_ids fallback
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for cand in _THINK_CLOSE_CANDIDATES:
            try:
                tid = tokenizer.convert_tokens_to_ids(cand)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                return int(tid), cand

    # 4. Single-token encode check (only accept if decode round-trips exact token string)
    if hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
        for cand in _THINK_CLOSE_CANDIDATES:
            try:
                ids = tokenizer.encode(cand, add_special_tokens=False)
            except TypeError:
                try:
                    ids = tokenizer.encode(cand)
                except Exception:
                    continue
            except Exception:
                continue
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int) and ids[0] >= 0:
                try:
                    decoded = str(tokenizer.decode(ids)).strip()
                except Exception:
                    continue
                if decoded == cand:
                    return int(ids[0]), cand

    return None, None


def detect_think_close_token_id(tokenizer: Any) -> Optional[int]:
    """Backwards-compatible wrapper returning only the think-close token ID."""
    tid, _ = detect_think_close_token(tokenizer)
    return tid


def resolve_arch_hint(
    model_type: str,
    *,
    top_model_type: Optional[str] = None,
    arch_hint_override: Optional[str] = None,
) -> str:
    """Resolve exact Radiance ``rad_arch_id()`` string."""
    if arch_hint_override and arch_hint_override.strip():
        return arch_hint_override.strip()
    mt = model_type.strip().lower()
    if mt in _ARCH_FAMILY_MAP:
        return _ARCH_FAMILY_MAP[mt]
    if top_model_type:
        tmt = top_model_type.strip().lower()
        if tmt in _ARCH_FAMILY_MAP:
            return _ARCH_FAMILY_MAP[tmt]
    return mt.replace("-", "_")


def inspect_config_dict(
    config_dict: Dict[str, Any],
    *,
    model_id: str = "unknown",
    tokenizer: Any = None,
    hc_streams_override: Optional[int] = None,
    arch_hint_override: Optional[str] = None,
) -> ModelProfile:
    """Build a :class:`ModelProfile` from a raw Hugging Face ``config.json`` dict."""
    cfg, is_multimodal = _extract_config_dict(config_dict)
    raw_archs = cfg.get("architectures") or ["unknown"]
    model_type = str(cfg.get("model_type") or raw_archs[0]).lower()
    top_model_type = cfg.get("_top_model_type")
    arch_hint = resolve_arch_hint(
        model_type,
        top_model_type=str(top_model_type) if top_model_type else None,
        arch_hint_override=arch_hint_override,
    )

    num_layers = int(
        cfg.get("num_hidden_layers")
        or cfg.get("n_layer")
        or cfg.get("num_layers")
        or 0
    )
    hidden_size = int(
        cfg.get("hidden_size")
        or cfg.get("n_embd")
        or cfg.get("d_model")
        or 0
    )
    vocab_size = int(cfg.get("vocab_size") or 0)
    if num_layers <= 0 or hidden_size <= 0:
        raise ValueError(
            f"Could not determine num_hidden_layers ({num_layers}) and hidden_size ({hidden_size}) "
            f"for model '{model_id}'"
        )

    # Detect sparse Mixture-of-Experts
    moe_keys = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")
    num_experts_total = 0
    for k in moe_keys:
        val = cfg.get(k)
        if isinstance(val, int) and val > 1:
            num_experts_total = max(num_experts_total, val)
    is_moe = (
        num_experts_total > 1
        or "moe" in model_type
        or "mixtral" in model_type
        or bool(cfg.get("is_moe", False))
    )

    # Detect hyper-connection multi-stream width (e.g. hc=4)
    detected_hc = int(
        cfg.get("hc_streams")
        or cfg.get("hc_count")
        or cfg.get("n_streams")
        or cfg.get("n_hc")
        or cfg.get("num_hyper_streams")
        or cfg.get("hyper_connection_streams")
        or cfg.get("mhc_streams")
        or 1
    )
    if detected_hc < 1:
        detected_hc = 1
    hc_streams = int(hc_streams_override) if hc_streams_override is not None else detected_hc

    raw_lt = cfg.get("layer_types") or cfg.get("hybrid_layer_pattern") or ()
    layer_types: Tuple[str, ...] = (
        tuple(str(x) for x in raw_lt) if isinstance(raw_lt, (list, tuple)) else ()
    )
    if len(layer_types) != num_layers:
        # Synthesize hybrid SWA/full pattern from full_attention_interval (e.g. Gemma 4)
        fai = cfg.get("full_attention_interval") or cfg.get("sliding_window_pattern")
        if isinstance(fai, int) and fai > 1:
            layer_types = tuple(
                "full_attention" if ((i + 1) % fai == 0) else "sliding_attention"
                for i in range(num_layers)
            )

    router_layer, steer_first, steer_last, band_width = compute_default_layers(
        num_layers,
        is_moe=is_moe,
        layer_types=layer_types if len(layer_types) == num_layers else None,
    )
    think_close_id, think_close_str = detect_think_close_token(tokenizer)
    recommended_method = "caa" if is_moe else "bipo"

    return ModelProfile(
        model_id=model_id,
        model_type=model_type,
        arch_hint=arch_hint,
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        is_moe=is_moe,
        is_multimodal=is_multimodal,
        num_experts_total=num_experts_total,
        hc_streams=hc_streams,
        think_close_token_id=think_close_id,
        think_close_token_str=think_close_str,
        default_router_layer=router_layer,
        default_steer_first=steer_first,
        default_steer_last=steer_last,
        default_band_width=band_width,
        recommended_method=recommended_method,
        layer_types=layer_types,
    )


def inspect_model(
    model_or_path: Any,
    *,
    tokenizer: Any = None,
    model_id: Optional[str] = None,
    hc_streams_override: Optional[int] = None,
    arch_hint_override: Optional[str] = None,
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
) -> ModelProfile:
    """Inspect either a live PyTorch model, a local directory, or a HF repo ID."""
    if isinstance(model_or_path, nn.Module):
        cfg = getattr(model_or_path, "config", None)
        if cfg is None:
            raise ValueError("PyTorch model is missing a `.config` attribute")
        mid = model_id or getattr(cfg, "_name_or_path", None) or model_or_path.__class__.__name__
        return inspect_config_dict(
            cfg,
            model_id=str(mid),
            tokenizer=tokenizer,
            hc_streams_override=hc_streams_override,
            arch_hint_override=arch_hint_override,
        )

    path_str = str(model_or_path)
    p = Path(path_str)
    if p.is_dir() and (p / "config.json").is_file():
        cfg_dict = json.loads((p / "config.json").read_text(encoding="utf-8"))
        tok = tokenizer
        if tok is None and (p / "tokenizer.json").is_file():
            try:
                tj = json.loads((p / "tokenizer.json").read_text(encoding="utf-8"))
                added = tj.get("added_tokens", [])
                vocab = {t["content"]: int(t["id"]) for t in added if "content" in t and "id" in t}
                model_vocab = tj.get("model", {}).get("vocab", {})
                if isinstance(model_vocab, dict):
                    vocab.update({k: int(v) for k, v in model_vocab.items() if isinstance(v, int)})

                class _StaticVocabTokenizer:
                    def get_vocab(self) -> Dict[str, int]:
                        return vocab

                tok = _StaticVocabTokenizer()
            except Exception:
                tok = None
        return inspect_config_dict(
            cfg_dict,
            model_id=model_id or path_str,
            tokenizer=tok,
            hc_streams_override=hc_streams_override,
            arch_hint_override=arch_hint_override,
        )

    # Hugging Face Hub lookup via transformers
    try:
        from transformers import AutoConfig, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Inspecting a remote Hugging Face model requires `transformers`. "
            "Install with `pip install 'hats-forge[hf]'`."
        ) from exc

    hf_kwargs: Dict[str, Any] = {"trust_remote_code": bool(trust_remote_code)}
    if revision:
        hf_kwargs["revision"] = revision

    cfg = AutoConfig.from_pretrained(path_str, **hf_kwargs)
    tok = tokenizer
    if tok is None:
        try:
            tok = AutoTokenizer.from_pretrained(path_str, **hf_kwargs)
        except Exception:
            tok = None
    return inspect_config_dict(
        cfg,
        model_id=model_id or path_str,
        tokenizer=tok,
        hc_streams_override=hc_streams_override,
        arch_hint_override=arch_hint_override,
    )


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the ordered transformer decoder block list on any CausalLM or multimodal VLM."""
    candidates = [
        ("model", "language_model", "layers"),  # Gemma 4 / Gemma 3 multimodal ConditionalGeneration
        ("language_model", "model", "layers"),  # VLM wrappers
        ("language_model", "layers"),           # Direct language_model sub-module
        ("model", "layers"),                    # Qwen2/3/3.5, Llama, Gemma2/3/4 text, Mistral, DeepSeek, Ricursive
        ("model", "decoder", "layers"),         # OPT-like
        ("transformer", "h"),                   # GPT-2 / GPT-NeoX / Qwen1
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("layers",),                            # Direct / synthetic models
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return obj  # type: ignore[return-value]
    raise ValueError(
        f"Could not locate transformer block list on {model.__class__.__name__}. "
        "Expected one of `.model.language_model.layers`, `.language_model.model.layers`, "
        "`.model.layers`, `.transformer.h`, or `.layers`."
    )


def get_input_embeddings_device(model: nn.Module) -> torch.device:
    """Return the device of the model's input embedding layer (safe for multi-device models)."""
    if hasattr(model, "get_input_embeddings"):
        try:
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and isinstance(emb.weight, torch.Tensor):
                return emb.weight.device
        except Exception:
            pass
    return next(model.parameters()).device


def extract_hidden_tensor(layer_output: Any) -> torch.Tensor:
    """Unpack the hidden-state tensor from a decoder layer forward output."""
    if isinstance(layer_output, torch.Tensor):
        return layer_output
    if isinstance(layer_output, (tuple, list)) and len(layer_output) > 0 and isinstance(layer_output[0], torch.Tensor):
        return layer_output[0]
    raise TypeError(f"Unsupported layer output type: {type(layer_output).__name__}")


def replace_hidden_tensor(layer_output: Any, new_hidden: torch.Tensor) -> Any:
    """Return a layer output structure with its hidden-state tensor replaced."""
    if isinstance(layer_output, torch.Tensor):
        return new_hidden
    if isinstance(layer_output, tuple):
        return (new_hidden,) + layer_output[1:]
    if isinstance(layer_output, list):
        out = list(layer_output)
        out[0] = new_hidden
        return out
    raise TypeError(f"Unsupported layer output type: {type(layer_output).__name__}")
