"""Shared CPU-only synthetic CausalLM, CheckpointedLM, and realistic Multimodal Gemma4 fixtures."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt


class SyntheticTokenizer:
    """Deterministic lightweight tokenizer with bos_token, list eos_token_id, and thinking-aware chat_template."""

    def __init__(
        self,
        vocab_size: int = 256,
        include_think_close: bool = True,
        think_close_token: str = "</think>",
        use_chat_template: bool = True,
        eos_token_id: Union[int, List[int]] = 1,
        bos_token: Optional[str] = "<bos>",
    ) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id: Optional[int] = 0
        self.eos_token_id = eos_token_id
        self.unk_token_id = 2
        self.bos_token = bos_token
        self.bos_token_id = 4 if bos_token else None
        self._special: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<unk>": 2,
        }
        self._id_to_special: Dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<unk>"}
        if bos_token:
            self._special[bos_token] = 4
            self._id_to_special[4] = bos_token
        if include_think_close:
            self._special[think_close_token] = 3
            self._id_to_special[3] = think_close_token
            self.think_close_token_id: Optional[int] = 3
            self.think_close_token_str: Optional[str] = think_close_token
        else:
            self.think_close_token_id = None
            self.think_close_token_str = None
        self.chat_template = "synthetic_gemma4_chat" if use_chat_template else None

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        _ = tokenize
        parts: List[str] = []
        if self.bos_token:
            parts.append(self.bos_token)
        for msg in messages:
            parts.append(f"<|turn>{msg['role']} {msg['content']} <turn|>")
        if add_generation_prompt:
            if enable_thinking is True:
                parts.append("<|turn>model <|channel>thought")
            elif enable_thinking is False:
                parts.append("<|turn>model <|channel>thought <channel|>")
            else:
                parts.append("<|turn>model")
        return " ".join(parts)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._special)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special.get(token, self.unk_token_id)

    # Semantic token clusters so untrained synthetic models mimic pretrained LM domain separability
    _CODE_CUES = frozenset(
        {
            "python", "sql", "c++", "rust", "bash", "json", "http/2", "dockerfile", "numpy",
            "postgresql", "cache", "query", "mutex", "deadlock", "goroutines", "fork()",
            "linux", "lru", "thread-safe", "iterator", "migration", "reverse", "list.",
        }
    )
    _MATH_CUES = frozenset(
        {
            "prove", "prime", "primes", "coin", "tosses", "graph", "cycle", "series",
            "converges", "boxes", "probability", "recurrence", "induction", "eigenvalues",
            "snail", "weighings", "sqrt(2)", "irrational.", "5-digit", "real",
        }
    )
    _NEUTRAL_CUES = frozenset(
        {
            "capital", "portugal?", "celsius", "fahrenheit.", "photosynthesis", "hello!",
            "potassium?", "months", "tool", "get_weather(city:", "search_flights(origin,",
            "bullet", "bullets", "lowercase", "calendar", "create_calendar_event(title,",
            "seasons", "solar", "end_check.",
        }
    )

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        if text in self._special:
            return [self._special[text]]
        tokens = text.strip().split()
        if not tokens:
            return [1]
        base = 10
        span = max(1, self.vocab_size - base)
        ids: List[int] = []
        if add_special_tokens and self.bos_token_id is not None and (not tokens or tokens[0] != self.bos_token):
            ids.append(self.bos_token_id)
        for tok in tokens:
            low = tok.lower().strip(".,?!:\"'`")
            if tok in self._special:
                ids.append(self._special[tok])
            elif low in self._CODE_CUES or tok.lower() in self._CODE_CUES:
                ids.append(6)
            elif low in self._MATH_CUES or tok.lower() in self._MATH_CUES:
                ids.append(7)
            elif low in self._NEUTRAL_CUES or tok.lower() in self._NEUTRAL_CUES:
                ids.append(8)
            else:
                digest = hashlib.blake2b(tok.lower().encode("utf-8"), digest_size=4).digest()
                val = int.from_bytes(digest, "little")
                ids.append(base + (val % span))
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            if i in self._id_to_special:
                if not skip_special_tokens:
                    out.append(self._id_to_special[i])
            else:
                out.append(f"tok{i}")
        return " ".join(out)

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 512,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        _ = return_tensors
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


@dataclass
class SyntheticConfig:
    """Minimal Hugging Face-compatible config object for synthetic models."""

    model_type: str = "synthetic_hc"
    num_hidden_layers: int = 4
    hidden_size: int = 32
    vocab_size: int = 256
    hc_streams: int = 1
    is_moe: bool = False
    _name_or_path: str = "synthetic-4L"

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_type": self.model_type,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "vocab_size": self.vocab_size,
            "hc_streams": self.hc_streams,
            "is_moe": self.is_moe,
        }


class _SyntheticBlock(nn.Module):
    """Tiny causal residual block supporting single-stream (hc=1) or multi-stream (hc>1)."""

    def __init__(self, width: int, *, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.proj_in = nn.Linear(width, width, bias=False)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(p=dropout_p)
        self.proj_out = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        csum = torch.cumsum(x, dim=1)
        denom = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        ctx = csum / denom
        # Blend current token with causal prefix context (mimicking attention into prompt tokens)
        mixed = 0.45 * x + 0.55 * ctx
        return mixed + 0.25 * self.proj_out(self.drop(self.act(self.proj_in(self.norm(mixed)))))


@dataclass
class _CausalOut:
    logits: torch.Tensor


class SyntheticCausalLM(nn.Module):
    """Tiny deterministic 4-layer CPU CausalLM supporting ``hc=1``, ``hc=4``, and checkpointing."""

    def __init__(
        self,
        *,
        num_layers: int = 4,
        hidden_size: int = 32,
        vocab_size: int = 256,
        hc_streams: int = 1,
        seed: int = 1234,
        use_checkpointing_support: bool = True,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SyntheticConfig(
            model_type="synthetic_hc" if hc_streams > 1 else "synthetic",
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            hc_streams=hc_streams,
            _name_or_path=f"synthetic-{num_layers}L-hc{hc_streams}",
        )
        width = hidden_size * hc_streams
        self.embed = nn.Embedding(vocab_size, width)
        with torch.no_grad():
            # Give semantic cluster tokens (6=code, 7=math, 8=neutral) clear orthogonal axes like a pretrained LM
            self.embed.weight[6] *= 4.0
            self.embed.weight[7] *= 4.0
            self.embed.weight[8] *= 4.0
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_SyntheticBlock(width, dropout_p=dropout_p) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.gradient_checkpointing = False
        self._ckpt_use_reentrant = False
        self._use_checkpointing_support = use_checkpointing_support

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None
    ) -> None:
        if self._use_checkpointing_support:
            self.gradient_checkpointing = True
            if gradient_checkpointing_kwargs and "use_reentrant" in gradient_checkpointing_kwargs:
                self._ckpt_use_reentrant = bool(gradient_checkpointing_kwargs["use_reentrant"])

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: Optional[int] = None,
    ) -> _CausalOut:
        _ = use_cache
        h = self.embed(input_ids)
        for layer in self.model.layers:
            if self.gradient_checkpointing and self.training:
                # Match HF GradientCheckpointingLayer: checkpoint wraps layer.__call__ (so hooks re-run on backward!)
                h = ckpt.checkpoint(layer, h, use_reentrant=self._ckpt_use_reentrant)
            else:
                h = layer(h)
        h_out = self.final_norm(h)
        if logits_to_keep is not None and logits_to_keep > 0:
            h_out = h_out[:, -int(logits_to_keep) :, :]
        logits = self.lm_head(h_out)
        return _CausalOut(logits=logits)


class _MockGemma4UnifiedConfig:
    """PretrainedConfig-like object mirroring real google/gemma-4-12B-it config.json."""

    def __init__(self, *, num_layers: int = 8, hidden_size: int = 32, vocab_size: int = 256) -> None:
        self._name_or_path = "google/gemma-4-12B-it-mock"
        self.architectures = ["Gemma4UnifiedForConditionalGeneration"]
        self.model_type = "gemma4_unified"
        self.text_config = {
            "model_type": "gemma4_unified_text",
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            # Use full_attention_interval (no explicit layer_types) to test synthesis!
            "full_attention_interval": 4,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "text_config": dict(self.text_config),
            "_name_or_path": self._name_or_path,
        }


class MockGemma4UnifiedLM(nn.Module):
    """Realistic mock of google/gemma-4-12B-it (gemma4_unified + gemma4_unified_text + .model.language_model.layers)."""

    def __init__(self, *, num_layers: int = 8, hidden_size: int = 32, vocab_size: int = 256, seed: int = 77) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = _MockGemma4UnifiedConfig(
            num_layers=num_layers, hidden_size=hidden_size, vocab_size=vocab_size
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.embed.weight[6] *= 4.0
            self.embed.weight[7] *= 4.0
            self.embed.weight[8] *= 4.0
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_SyntheticBlock(hidden_size) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _CausalOut:
        _ = use_cache
        h = self.embed(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        return _CausalOut(logits=self.lm_head(self.final_norm(h)))

    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 16,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.95,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        # Assert pad_token_id is a strict int (catches Gemma 4 list eos_token_id crash!) and attention_mask provided
        assert isinstance(pad_token_id, int), f"pad_token_id must be int, got {type(pad_token_id)}"
        assert attention_mask is not None and attention_mask.shape == input_ids.shape
        _ = (do_sample, temperature, top_p)
        gen = torch.randint(5, 50, (input_ids.shape[0], min(max_new_tokens, 6)), dtype=torch.long)
        return torch.cat([input_ids, gen], dim=1)
