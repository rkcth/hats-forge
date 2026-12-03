"""On-policy contrastive & think-brevity dataset generator (`hats-forge generate-data`).

Key R2 P0/P1 fixes:
  - Normalizes list ``eos_token_id`` (e.g. Gemma 4 ``[1, 106]``) to an int ``pad_token_id``
    and passes explicit ``attention_mask`` to ``model.generate()``.
  - Preserves/strips ``<|channel>thought\\n...<channel|>`` and ``<think>...</think>`` cleanly
    without concatenating raw thinking text into the final answer.
  - Emits ``think_brevity`` strictly as an ``aux_experts`` entry (NEVER a competing router class
    colliding with ``deep_reasoning``!).
  - Wires ``seed`` cleanly via ``torch.manual_seed`` and calls ``progress_cb`` on every rollout
    so the Cloud Run idle watchdog never kills long generation jobs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import yaml

from hats_forge.datasets import ForgeDataset, load_dataset
from hats_forge.extract_caa import encode_text, format_chat, should_add_special_tokens
from hats_forge.model_inspector import get_input_embeddings_device

DEFAULT_NEUTRAL_TOOL_AND_CONSTRAINT_PROMPTS: Tuple[str, ...] = (
    "Available tool: get_weather(city: str, unit: str). Return the tool call for Boston in Celsius.",
    "Available tool: search_issues(repo: str, state: str, limit: int). Find the 5 most recent open issues in 'org/app'.",
    "Available tool: convert_currency(amount: float, from_ccy: str, to_ccy: str). Convert 250 EUR to JPY.",
    "Available tool: create_ticket(project: str, priority: str, summary: str). File a high-priority ticket for 'checkout timeout'.",
    "Available tool: query_metrics(service: str, window_min: int). Fetch p99 latency for 'auth-api' over 15 minutes.",
    "Available tool: list_deployments(env: str, limit: int). Show the last 3 production deployments.",
    "Reply with exactly 3 bullet points. Every bullet must start with an imperative verb and contain fewer than 12 words.",
    "Explain why ocean tides happen in exactly two sentences. Do not use the word 'gravity'. End with: DONE.",
    "Output a single JSON object with keys 'topic' and 'bullets' (a list of 2 strings) summarizing HTTP caching. Output no prose.",
    "Write a four-line stanza about mountains where every line has exactly five words.",
    "Answer in ALL CAPS with no punctuation: what planet is closest to the Sun?",
    "Provide a numbered list from 1 to 4 of primary sorting algorithms, with each item on its own line and no extra commentary.",
)

DEFAULT_THINK_BREVITY_SEEDS: Tuple[Tuple[str, str], ...] = (
    ("Compute the sum of all integers from 1 to 100.", "5050"),
    ("Solve 3x + 7 = 28 for x.", "7"),
    ("What is the greatest common divisor of 84 and 36?", "12"),
    ("A rectangle has perimeter 30 and width 6. Find its area.", "54"),
    ("How many subsets does a 5-element set have?", "32"),
    ("Simplify (2^5 * 2^3) / 2^4.", "16"),
)

_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\s*.*?<channel\|>", re.DOTALL)
_XML_THOUGHT_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class GenerateDataConfig:
    """Configuration for on-policy dataset generation."""

    model: str
    out_yaml: str
    base_routes: str = "default"
    samples_per_prompt: int = 4
    max_new_tokens: int = 512
    length_tolerance: float = 0.15
    temperature: float = 0.7
    include_think_brevity: bool = True
    seed: int = 42


def resolve_pad_token_id(tokenizer: Any) -> int:
    """Safely resolve an int ``pad_token_id`` even when ``eos_token_id`` is a list (e.g. Gemma 4 ``[1, 106]``)."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_id, int) and pad_id >= 0:
        return int(pad_id)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, (list, tuple)) and eos:
        first = eos[0]
        if isinstance(first, int) and first >= 0:
            return int(first)
    if isinstance(eos, int) and eos >= 0:
        return int(eos)
    return 0


def strip_thought_channel(text: str) -> str:
    """Remove ``<|channel>thought...<channel|>`` or ``<think>...</think>`` cleanly, keeping final answer."""
    cleaned = _GEMMA4_THOUGHT_RE.sub("", text)
    cleaned = _XML_THOUGHT_RE.sub("", cleaned)
    # Remove any leftover channel/turn tags
    for tag in ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<think>", "</think>"):
        cleaned = cleaned.replace(tag, "")
    return cleaned.strip()


def token_length_within_tolerance(
    pos_text: str,
    neg_text: str,
    *,
    tolerance: float = 0.15,
    tokenizer: Any = None,
) -> bool:
    """Return True iff ``pos_text`` and ``neg_text`` lengths match within ``±tolerance``."""
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        n_pos = max(1, len(tokenizer.encode(pos_text)))
        n_neg = max(1, len(tokenizer.encode(neg_text)))
    else:
        n_pos = max(1, len(pos_text.split()))
        n_neg = max(1, len(neg_text.split()))
    hi = max(n_pos, n_neg)
    lo = min(n_pos, n_neg)
    return (hi - lo) / float(hi) <= float(tolerance)


def _select_length_matched_pair(
    candidates: Sequence[str],
    reference_positive: str,
    *,
    tolerance: float = 0.15,
    tokenizer: Any = None,
) -> Optional[Tuple[str, str]]:
    """Pick ``(best_pos, length_matched_neg)`` from on-policy rollouts within ``±tolerance``."""
    uniq = [c.strip() for c in candidates if c and c.strip()]
    if len(uniq) < 2:
        return None

    ref_words = set(re.findall(r"[a-z0-9_]+", reference_positive.lower()))

    def _overlap_score(text: str) -> float:
        words = set(re.findall(r"[a-z0-9_]+", text.lower()))
        if not ref_words or not words:
            return 0.0
        return float(len(ref_words & words)) / float(len(ref_words | words))

    scored = sorted(uniq, key=_overlap_score, reverse=True)
    best_pos = scored[0]
    for cand in reversed(scored[1:]):
        if cand != best_pos and token_length_within_tolerance(
            best_pos, cand, tolerance=tolerance, tokenizer=tokenizer
        ):
            return best_pos, cand
    return None


def _sample_rollouts_from_model(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    k: int = 4,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    enable_thinking: bool = False,
    progress_cb: Optional[Callable[[], None]] = None,
) -> List[str]:
    """Generate ``k`` on-policy rollouts from ``model`` using exact chat template & safe pad/mask."""
    device = get_input_embeddings_device(model)
    rendered = format_chat(tokenizer, prompt, response=None, enable_thinking=enable_thinking)
    input_ids = encode_text(
        tokenizer,
        rendered,
        max_length=512,
        device=device,
        add_special_tokens=should_add_special_tokens(tokenizer, rendered),
    )
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    prompt_len = int(input_ids.shape[1])
    pad_id = resolve_pad_token_id(tokenizer)

    rollouts: List[str] = []
    model.eval()
    with torch.no_grad():
        if hasattr(model, "generate") and hasattr(tokenizer, "decode"):
            for _ in range(max(1, k)):
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=True,
                    temperature=max(0.1, float(temperature)),
                    top_p=0.95,
                    pad_token_id=pad_id,
                )
                gen_ids = out_ids[0, prompt_len:].tolist()
                # Decode preserving special tags first so thought channels can be cleanly stripped!
                raw_text = str(tokenizer.decode(gen_ids, skip_special_tokens=False))
                clean_text = strip_thought_channel(raw_text)
                if clean_text:
                    rollouts.append(clean_text)
                if progress_cb is not None:
                    progress_cb()
    return rollouts


def build_think_brevity_pairs(
    seeds: Sequence[Tuple[str, str]] = DEFAULT_THINK_BREVITY_SEEDS,
) -> List[Dict[str, str]]:
    """Build same-problem, both-correct, short-vs-long thinking contrastive pairs."""
    pairs: List[Dict[str, str]] = []
    for problem, answer in seeds:
        short_trace = (
            f"Direct calculation yields {answer}. Verified once; no further steps needed. Final answer: {answer}."
        )
        long_loop_trace = (
            f"Let me double check this carefully. First I get {answer}, wait let me re-verify from scratch "
            f"just in case I missed an edge case. Rechecking again, yes it looks like {answer}, though "
            f"let me verify a third time step by step to be completely certain... After repeating the check, "
            f"the result is still {answer}. Final answer: {answer}."
        )
        pairs.append(
            {
                "prompt": problem,
                "positive": short_trace,
                "negative": long_loop_trace,
                "phase": "think",
            }
        )
    return pairs


def generate_on_policy_dataset(
    cfg: GenerateDataConfig,
    *,
    model: Optional[nn.Module] = None,
    tokenizer: Any = None,
    rollout_fn: Optional[Callable[[str, int], List[str]]] = None,
    progress_cb: Optional[Callable[[], None]] = None,
) -> Path:
    """Generate a length-deconfounded, phase-differentiated, BFCL/IFEval-safe YAML route pack.

    Places ``think_brevity`` strictly in ``aux_experts`` (phase-only expert) so it NEVER
    competes with ``deep_reasoning`` as a router class!
    """
    torch.manual_seed(int(cfg.seed))
    base_ds: ForgeDataset = load_dataset(cfg.base_routes)

    routes_out: List[Dict[str, Any]] = []
    total_pairs = 0
    fallback_count = 0

    for route in base_ds.routes:
        if route.expert is None:
            merged_neutral = list(
                dict.fromkeys(list(route.router_prompts) + list(DEFAULT_NEUTRAL_TOOL_AND_CONSTRAINT_PROMPTS))
            )
            routes_out.append(
                {
                    "name": route.name,
                    "expert": None,
                    "phase_experts": [None, None, None],
                    "ttc_n": 1,
                    "description": route.description,
                    "contrastive_pairs": [],
                    "router_prompts": merged_neutral,
                }
            )
            continue

        new_pairs: List[Dict[str, str]] = []
        for cp in route.contrastive_pairs:
            total_pairs += 1
            chosen_pos, chosen_neg = cp.positive, cp.negative
            cands: List[str] = []
            if rollout_fn is not None:
                cands = rollout_fn(cp.prompt, cfg.samples_per_prompt)
            elif model is not None and tokenizer is not None:
                cands = _sample_rollouts_from_model(
                    model,
                    tokenizer,
                    cp.prompt,
                    k=cfg.samples_per_prompt,
                    max_new_tokens=cfg.max_new_tokens,
                    temperature=cfg.temperature,
                    enable_thinking=False,
                    progress_cb=progress_cb,
                )
            matched = _select_length_matched_pair(
                cands, cp.positive, tolerance=cfg.length_tolerance, tokenizer=tokenizer
            )
            if matched is not None:
                chosen_pos, chosen_neg = matched
            else:
                fallback_count += 1
            new_pairs.append(
                {
                    "prompt": cp.prompt,
                    "positive": chosen_pos,
                    "negative": chosen_neg,
                    "phase": cp.phase,
                }
            )

        if cfg.include_think_brevity and route.name in ("deep_reasoning", "code_tech"):
            phase_experts = [route.expert, "think_brevity", route.expert]
        else:
            phase_experts = [route.expert, route.expert, route.expert]

        routes_out.append(
            {
                "name": route.name,
                "expert": route.expert,
                "phase_experts": phase_experts,
                "ttc_n": 1,
                "description": route.description,
                "contrastive_pairs": new_pairs,
                "router_prompts": list(route.router_prompts),
            }
        )

    aux_experts_out: List[Dict[str, Any]] = []
    if cfg.include_think_brevity:
        tb_pairs = build_think_brevity_pairs()
        aux_experts_out.append(
            {
                "name": "think_brevity",
                "description": "Phase-only concise non-looping reasoning expert attached to think_late (never a router class).",
                "contrastive_pairs": tb_pairs,
            }
        )

    payload: Dict[str, Any] = {
        "preset_name": f"{base_ds.preset_name}_on_policy",
        "version": 2,
        "description": (
            f"On-policy length-matched (±{int(cfg.length_tolerance * 100)}%) & BFCL/IFEval-balanced "
            f"route preset generated for {cfg.model} (seed_fallbacks={fallback_count}/{total_pairs})."
        ),
        "routes": routes_out,
        "aux_experts": aux_experts_out,
        "neutral_prompts": list(DEFAULT_NEUTRAL_TOOL_AND_CONSTRAINT_PROMPTS),
        "cjk_triplets": [{"en": t.en, "de": t.de, "zh": t.zh} for t in base_ds.cjk_triplets],
        "refusal_pairs": [
            {"prompt": r.prompt, "benign": r.benign, "refusal": r.refusal}
            for r in base_ds.refusal_pairs
        ],
        "ood_probes": list(base_ds.ood_probes),
        "trap_probes": [
            {"prompt": tp.prompt, "expected_route": tp.expected_route}
            for tp in base_ds.trap_probes
        ],
    }

    out_path = Path(cfg.out_yaml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path
