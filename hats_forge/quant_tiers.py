"""VRAM-tier & System-RAM IQR quantization planner for Radiance Omni (``.omni``).

Targets standard hardware VRAM tiers (``16GB, 24GB, 32GB, 48GB, 64GB``) with
guaranteed context/KV headroom and computes:
  - Highest-quality feasible Radiance IQR scheme (``IQ8R -> IQ6R -> IQ4R -> IQ3R -> IQ2R``)
  - Sensitive-layer precision protection (norms & router gates in ``f16``; embeddings &
    ``lm_head`` kept at higher precision)
  - BOTH ``min_vram_gb`` AND ``min_system_ram_gb`` (accounting for host pinned staging,
    OS headroom, and ``expert_tiered`` MoE spillover)
  - Full ``hardware.profiles[]`` list enumerating ALL valid ``(VRAM, System RAM, mode)``
    configurations (including full-VRAM, ``expert_tiered`` spillover, and Apple Silicon
    Unified Memory equivalents)
  - Ready-to-use Radiance IQR conversion recipes (first-match glob rule order)
  - Clean versioned filenames (e.g. ``<model>-iq3r-32gb-v1.omni``)
  - Ready-to-paste Markdown **Supported Hardware Configurations** table for model pages

Pure Python + NumPy (zero extra dependencies).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from hats_forge.hats_format import strip_artifact_stem
from hats_forge.omni_format import canonical_omni_filename

DEFAULT_VRAM_TIERS_GB: Tuple[int, ...] = (16, 24, 32, 48, 64)
APPLE_UNIFIED_TIERS_GB: Tuple[int, ...] = (16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
SYSTEM_RAM_TIERS_GB: Tuple[int, ...] = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)

KV_DTYPE_BYTES: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "f16": 2.0,
    "q8": 1.0,
    "fp8": 1.0,
    "int8": 1.0,
    "q4": 0.55,
}

# Bytes per GiB (1024^3)
_GIB = float(1024**3)


@dataclass(frozen=True)
class IqrScheme:
    """Radiance IQR quantization preset with effective bits-per-weight."""

    name: str  # e.g. "IQ4R"
    slug: str  # e.g. "iq4r"
    matrix_quantizer: str  # e.g. "iq4r"
    matrix_bpw: float  # effective bits/param including scales/superblocks
    embed_quantizer: str  # higher-precision quantizer for embed_tokens & lm_head
    embed_bpw: float
    attn_quantizer: str  # optional elevated precision for attention on low-bit MoE
    attn_bpw: float


# Ordered strictly from highest quality to most compact
IQR_SCHEMES: Tuple[IqrScheme, ...] = (
    IqrScheme(
        name="IQ8R",
        slug="iq8r",
        matrix_quantizer="iq8r",
        matrix_bpw=8.30,
        embed_quantizer="iq8r",
        embed_bpw=8.30,
        attn_quantizer="iq8r",
        attn_bpw=8.30,
    ),
    IqrScheme(
        name="IQ6R",
        slug="iq6r",
        matrix_quantizer="iq6r",
        matrix_bpw=6.35,
        embed_quantizer="iq8r",
        embed_bpw=8.30,
        attn_quantizer="iq6r",
        attn_bpw=6.35,
    ),
    IqrScheme(
        name="IQ4R",
        slug="iq4r",
        matrix_quantizer="iq4r",
        matrix_bpw=4.35,
        embed_quantizer="iq6r",
        embed_bpw=6.35,
        attn_quantizer="iq4r",
        attn_bpw=4.35,
    ),
    IqrScheme(
        name="IQ3R",
        slug="iq3r",
        matrix_quantizer="iq3r",
        matrix_bpw=3.35,
        embed_quantizer="iq6r",
        embed_bpw=6.35,
        attn_quantizer="iq4r",
        attn_bpw=4.35,
    ),
    IqrScheme(
        name="IQ2R",
        slug="iq2r",
        matrix_quantizer="iq2r",
        matrix_bpw=2.45,
        embed_quantizer="iq4r",
        embed_bpw=4.35,
        attn_quantizer="iq4r",
        attn_bpw=4.35,
    ),
)


@dataclass(frozen=True)
class ModelMemorySpec:
    """Architecture & parameter geometry used to plan safe VRAM / System RAM tiers."""

    model_id: str
    total_params_b: float
    active_params_b: Optional[float] = None
    is_moe: bool = False
    num_layers: int = 40
    hidden_size: int = 4096
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 128256
    tie_word_embeddings: bool = False
    sliding_window: int = 0
    full_attention_interval: int = 1  # 6 for Gemma 4 5:1 hybrid SWA
    k_eq_v_full_layers: bool = False  # True for Gemma 4 full-attention layers
    drafter_gb: float = 0.0
    hats_gb: float = 0.02

    @property
    def stem(self) -> str:
        return strip_artifact_stem(self.model_id)

    @property
    def effective_active_params_b(self) -> float:
        if self.active_params_b is not None:
            return float(self.active_params_b)
        return float(self.total_params_b)

    @property
    def embed_params_b(self) -> float:
        mult = 1.0 if self.tie_word_embeddings else 2.0
        est = (float(self.vocab_size) * float(self.hidden_size) * mult) / 1e9
        # Cap at 25% of total parameters for tiny synthetic specs
        return min(est, 0.25 * float(self.total_params_b))

    @property
    def norm_router_params_b(self) -> float:
        # Layer norms + layer_scalars + MoE router gates (< 0.5% of total params)
        return min(0.01 * float(self.total_params_b), max(0.002, (self.num_layers * self.hidden_size * 4.0) / 1e9))

    @property
    def attn_shared_params_b(self) -> float:
        if not self.is_moe:
            return 0.0
        # For MoE: attention + shared experts scale closely with active non-embedding params
        non_emb = max(0.0, self.total_params_b - self.embed_params_b - self.norm_router_params_b)
        active_non_emb = max(0.0, self.effective_active_params_b - self.embed_params_b)
        # Roughly 45% of active non-embed params are dense attention + shared core
        return min(non_emb * 0.5, max(0.08 * non_emb, 0.45 * active_non_emb))


def model_spec_from_config(
    config_path_or_dir: str | Path,
    *,
    model_id: Optional[str] = None,
    total_params_b: Optional[float] = None,
    active_params_b: Optional[float] = None,
    drafter_gb: float = 0.0,
) -> ModelMemorySpec:
    """Build a :class:`ModelMemorySpec` from a Hugging Face ``config.json`` or directory."""
    p = Path(config_path_or_dir)
    cfg_file = (p / "config.json") if p.is_dir() else p
    if not cfg_file.is_file():
        raise ValueError(f"config.json not found at {cfg_file}")
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw

    num_layers = int(text_cfg.get("num_hidden_layers", 32))
    hidden_size = int(text_cfg.get("hidden_size", 4096))
    intermediate = int(text_cfg.get("intermediate_size", hidden_size * 4))
    num_heads = int(text_cfg.get("num_attention_heads", max(1, hidden_size // 128)))
    num_kv_heads = int(text_cfg.get("num_key_value_heads", num_heads))
    head_dim = int(text_cfg.get("head_dim", hidden_size // max(1, num_heads)))
    vocab_size = int(text_cfg.get("vocab_size", 128256))
    tie_emb = bool(text_cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))
    sliding_window = int(text_cfg.get("sliding_window") or 0)
    full_interval = int(text_cfg.get("full_attention_interval") or 1)
    k_eq_v = bool(text_cfg.get("attention_k_eq_v", False))

    n_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or 0
    )
    n_active = int(
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("num_selected_experts")
        or (2 if n_experts > 1 else 0)
    )
    is_moe = n_experts > 1
    moe_inter = int(text_cfg.get("moe_intermediate_size", intermediate))

    if total_params_b is None:
        # Analytic parameter estimate directly from transformer geometry
        emb_mult = 1 if tie_emb else 2
        emb_p = vocab_size * hidden_size * emb_mult
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        attn_p_per_layer = hidden_size * (q_dim + 2 * kv_dim + q_dim)
        if is_moe:
            ffn_p_per_layer = n_experts * 3 * hidden_size * moe_inter
            act_ffn_per_layer = n_active * 3 * hidden_size * moe_inter
        else:
            ffn_p_per_layer = 3 * hidden_size * intermediate
            act_ffn_per_layer = ffn_p_per_layer
        total_p = emb_p + num_layers * (attn_p_per_layer + ffn_p_per_layer)
        total_params_b = round(total_p / 1e9, 3)
        if active_params_b is None and is_moe:
            active_p = emb_p + num_layers * (attn_p_per_layer + act_ffn_per_layer)
            active_params_b = round(active_p / 1e9, 3)

    resolved_id = model_id or (p.name if p.is_dir() else p.parent.name) or "model"
    return ModelMemorySpec(
        model_id=resolved_id,
        total_params_b=float(total_params_b),
        active_params_b=float(active_params_b) if active_params_b is not None else None,
        is_moe=is_moe,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        sliding_window=sliding_window,
        full_attention_interval=full_interval,
        k_eq_v_full_layers=k_eq_v,
        drafter_gb=float(drafter_gb),
    )


def estimate_kv_cache_gb(
    spec: ModelMemorySpec,
    *,
    context_tokens: int = 16384,
    kv_dtype: str = "q8",
    batch_concurrency: int = 1,
) -> float:
    """Compute exact KV cache footprint in GiB (respecting hybrid SWA and ``k_eq_v``)."""
    dt_key = kv_dtype.strip().lower()
    if dt_key not in KV_DTYPE_BYTES:
        raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}; expected one of {sorted(KV_DTYPE_BYTES)}")
    bpe = KV_DTYPE_BYTES[dt_key]

    total_bytes = 0.0
    for l in range(spec.num_layers):
        is_full = (spec.full_attention_interval <= 1) or (((l + 1) % spec.full_attention_interval) == 0)
        eff_ctx = context_tokens if (is_full or spec.sliding_window <= 0) else min(context_tokens, spec.sliding_window)
        kv_tensors = 1 if (is_full and spec.k_eq_v_full_layers) else 2
        total_bytes += kv_tensors * spec.num_kv_heads * spec.head_dim * eff_ctx * bpe

    total_bytes *= max(1, int(batch_concurrency))
    # Add 10% KV allocator/block-table overhead
    return round((total_bytes * 1.10) / _GIB, 3)


def estimate_weights_gb(spec: ModelMemorySpec, scheme: IqrScheme) -> Tuple[float, float]:
    """Return ``(total_weights_gb, non_routed_core_gb)`` for ``scheme``."""
    emb_b = spec.embed_params_b
    norm_b = spec.norm_router_params_b
    attn_b = spec.attn_shared_params_b
    routed_or_dense_b = max(0.0, spec.total_params_b - emb_b - norm_b - attn_b)

    emb_bytes = emb_b * 1e9 * (scheme.embed_bpw / 8.0)
    norm_bytes = norm_b * 1e9 * (16.0 / 8.0)
    attn_bytes = attn_b * 1e9 * (scheme.attn_bpw / 8.0)
    body_bytes = routed_or_dense_b * 1e9 * (scheme.matrix_bpw / 8.0)

    # 3% container metadata / 4 KiB alignment padding allowance
    total_gb = ((emb_bytes + norm_bytes + attn_bytes + body_bytes) * 1.03) / _GIB
    core_gb = ((emb_bytes + norm_bytes + attn_bytes) * 1.05) / _GIB if spec.is_moe else total_gb
    return round(total_gb, 3), round(core_gb, 3)


def _ceil_tier(value_gb: float, tiers: Sequence[int]) -> int:
    for t in tiers:
        if t >= value_gb:
            return int(t)
    return int(math.ceil(value_gb / 64.0) * 64)


def _runtime_overhead_gb(tier_gb: int) -> float:
    """GPU activation scratch + allocator/CUDA/HIP/Metal driver overhead."""
    return round(min(2.5, max(1.0, 0.06 * float(tier_gb))), 2)


def build_radiance_iqr_recipe(spec: ModelMemorySpec, scheme: IqrScheme, tier_gb: int) -> str:
    """Emit a ready-to-use Radiance ``rad-convert`` IQR recipe (first-match glob order)."""
    lines = [
        f"# Radiance Omni IQR Recipe — {spec.stem} ({scheme.name}, {tier_gb}GB VRAM tier)",
        "# First-match glob rule order (core/format/recipe.cpp)",
        "*norm* f16",
        "*layernorm* f16",
        "*layer_scalar* f16",
        "*gate.weight f16",
        "*router* f16",
        f"*embed* {scheme.embed_quantizer}",
        f"*lm_head* {scheme.embed_quantizer}",
        f"*output.weight {scheme.embed_quantizer}",
    ]
    if spec.is_moe and scheme.attn_quantizer != scheme.matrix_quantizer:
        lines += [
            f"*q_proj* {scheme.attn_quantizer}",
            f"*k_proj* {scheme.attn_quantizer}",
            f"*v_proj* {scheme.attn_quantizer}",
            f"*o_proj* {scheme.attn_quantizer}",
            f"*shared_expert* {scheme.attn_quantizer}",
        ]
    lines.append(f"* {scheme.matrix_quantizer}")
    return "\n".join(lines) + "\n"


def _build_hardware_profiles_for_quant(
    spec: ModelMemorySpec,
    scheme: IqrScheme,
    *,
    weights_gb: float,
    core_gb: float,
    kv_gb: float,
    context_tokens: int,
    vram_tiers_gb: Sequence[int],
    allow_expert_tiered: bool,
) -> Dict[str, Any]:
    """Enumerate ALL valid ``(VRAM, System RAM, mode)`` hardware configurations for one quant."""
    profiles: List[Dict[str, Any]] = []

    base_fixed_gb = kv_gb + spec.drafter_gb + spec.hats_gb
    full_vram_exact = round(weights_gb + base_fixed_gb + _runtime_overhead_gb(int(math.ceil(weights_gb))), 2)
    full_vram_tier = _ceil_tier(full_vram_exact, (8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 192, 256))
    full_sys_ram_exact = round(max(12.0, 4.0 + 0.25 * weights_gb + 2.0), 2)
    full_sys_ram_tier = _ceil_tier(full_sys_ram_exact, SYSTEM_RAM_TIERS_GB)

    profiles.append(
        {
            "name": f"full_vram_{full_vram_tier}gb",
            "min_vram_gb": full_vram_exact,
            "recommended_vram_gb": full_vram_tier,
            "min_system_ram_gb": full_sys_ram_exact,
            "recommended_system_ram_gb": full_sys_ram_tier,
            "mode": "gpu_resident",
            "recommended_context_tokens": int(context_tokens),
            "notes": f"All {weights_gb:.2f} GB weights + {kv_gb:.2f} GB KV resident in VRAM",
        }
    )

    # Enumerate MoE expert_tiered spillover combos for lower discrete VRAM tiers
    if spec.is_moe and allow_expert_tiered:
        for t_vram in sorted(set(vram_tiers_gb)):
            if t_vram >= full_vram_exact:
                continue  # already fits fully resident in VRAM!
            rt_ovh = _runtime_overhead_gb(t_vram)
            # Minimum hot expert cache: at least 20% of cold experts or 2 GB
            cold_pool_gb = max(0.0, weights_gb - core_gb)
            min_hot_cache_gb = min(cold_pool_gb, max(2.0, 0.15 * cold_pool_gb))
            min_tiered_vram = round(core_gb + min_hot_cache_gb + base_fixed_gb + rt_ovh, 2)
            if min_tiered_vram <= float(t_vram):
                # Fill remaining VRAM budget with hot expert cache; spill remainder to System RAM
                hot_in_vram_gb = min(cold_pool_gb, max(min_hot_cache_gb, float(t_vram) - core_gb - base_fixed_gb - rt_ovh))
                spill_ram_gb = max(0.0, weights_gb - (core_gb + hot_in_vram_gb))
                # System RAM holds cold expert slabs + OS (4 GB) + pinned DMA staging (2 GB + 10% weights)
                req_sys_ram = round(4.0 + 2.0 + 0.10 * weights_gb + spill_ram_gb, 2)
                rec_sys_ram = _ceil_tier(req_sys_ram, SYSTEM_RAM_TIERS_GB)
                profiles.append(
                    {
                        "name": f"expert_tiered_{t_vram}gb_vram",
                        "min_vram_gb": min_tiered_vram,
                        "recommended_vram_gb": int(t_vram),
                        "min_system_ram_gb": req_sys_ram,
                        "recommended_system_ram_gb": rec_sys_ram,
                        "mode": "expert_tiered",
                        "recommended_context_tokens": int(context_tokens),
                        "notes": (
                            f"Core ({core_gb:.1f} GB) + {hot_in_vram_gb:.1f} GB hot experts + "
                            f"{kv_gb:.1f} GB KV in {t_vram} GB VRAM; {spill_ram_gb:.1f} GB cold experts in System RAM"
                        ),
                    }
                )

    # Apple Silicon Unified Memory equivalent (~75% Metal GPU wired limit + macOS headroom)
    um_needed_exact = round((weights_gb + base_fixed_gb + 1.5) / 0.75, 2)
    um_tier = _ceil_tier(um_needed_exact, APPLE_UNIFIED_TIERS_GB)
    profiles.append(
        {
            "name": f"apple_silicon_{um_tier}gb_unified",
            "min_vram_gb": 0.0,
            "recommended_vram_gb": 0,
            "min_system_ram_gb": um_needed_exact,
            "recommended_system_ram_gb": um_tier,
            "unified_memory_gb": um_tier,
            "mode": "unified_memory",
            "recommended_context_tokens": int(context_tokens),
            "notes": f"Zero-copy mmap on Apple Silicon ({um_tier} GB Unified Memory, ~75% Metal wired limit)",
        }
    )

    # Summary hardware floor across discrete GPU profiles
    gpu_profiles = [p for p in profiles if p["mode"] in ("gpu_resident", "expert_tiered")]
    lowest_vram_prof = min(gpu_profiles, key=lambda x: x["min_vram_gb"])
    return {
        "min_vram_gb": lowest_vram_prof["min_vram_gb"],
        "min_system_ram_gb": lowest_vram_prof["min_system_ram_gb"],
        "full_vram_min_gb": full_vram_exact,
        "full_vram_system_ram_gb": full_sys_ram_exact,
        "recommended_context_tokens": int(context_tokens),
        "unified_memory_gb": um_tier,
        "profiles": profiles,
    }


def plan_quant_tiers(
    spec: ModelMemorySpec,
    *,
    tiers_gb: Sequence[int] = DEFAULT_VRAM_TIERS_GB,
    context_tokens: int = 16384,
    kv_dtype: str = "q8",
    batch_concurrency: int = 1,
    artifact_version: int = 1,
    allow_expert_tiered: bool = True,
) -> Dict[str, Any]:
    """Plan highest-quality feasible Radiance IQR quants across ``16/24/32/48/64 GB`` VRAM tiers.

    Automatically guarantees context/KV headroom + runtime overhead, keeps sensitive
    layers (norms, gates, embeddings, ``lm_head``) at higher precision, skips impossible
    tiers with explicit reasons, and emits ``hardware.profiles[]``, versioned ``.omni``
    filenames, Radiance IQR recipes, and a ready-to-paste Markdown table.
    """
    kv_gb = estimate_kv_cache_gb(
        spec,
        context_tokens=context_tokens,
        kv_dtype=kv_dtype,
        batch_concurrency=batch_concurrency,
    )
    sorted_tiers = sorted({int(t) for t in tiers_gb if int(t) > 0})
    feasible_tiers: List[Dict[str, Any]] = []
    skipped_tiers: List[Dict[str, Any]] = []

    for tier_gb in sorted_tiers:
        rt_ovh = _runtime_overhead_gb(tier_gb)
        base_fixed = kv_gb + spec.drafter_gb + spec.hats_gb + rt_ovh

        chosen_scheme: Optional[IqrScheme] = None
        chosen_mode: Optional[str] = None
        chosen_weights_gb = 0.0
        chosen_core_gb = 0.0
        chosen_req_vram = 0.0
        chosen_req_ram = 0.0

        # Pass 1: Prefer highest-quality full gpu_resident scheme that fits cleanly in tier_gb
        for scheme in IQR_SCHEMES:
            w_gb, core_gb = estimate_weights_gb(spec, scheme)
            req_vram = round(w_gb + base_fixed, 2)
            if req_vram <= float(tier_gb):
                chosen_scheme = scheme
                chosen_mode = "gpu_resident"
                chosen_weights_gb = w_gb
                chosen_core_gb = core_gb
                chosen_req_vram = req_vram
                chosen_req_ram = round(max(12.0, 4.0 + 0.25 * w_gb + 2.0), 2)
                break

        # Pass 2: For MoE models that can't fit fully in VRAM, try highest-quality expert_tiered
        if chosen_scheme is None and spec.is_moe and allow_expert_tiered:
            for scheme in IQR_SCHEMES:
                w_gb, core_gb = estimate_weights_gb(spec, scheme)
                cold_pool = max(0.0, w_gb - core_gb)
                min_hot = min(cold_pool, max(2.0, 0.15 * cold_pool))
                req_vram = round(core_gb + min_hot + base_fixed, 2)
                if req_vram <= float(tier_gb):
                    hot_in_vram = min(cold_pool, max(min_hot, float(tier_gb) - core_gb - base_fixed))
                    spill_ram = max(0.0, w_gb - (core_gb + hot_in_vram))
                    chosen_scheme = scheme
                    chosen_mode = "expert_tiered"
                    chosen_weights_gb = w_gb
                    chosen_core_gb = core_gb
                    chosen_req_vram = req_vram
                    chosen_req_ram = round(4.0 + 2.0 + 0.10 * w_gb + spill_ram, 2)
                    break

        if chosen_scheme is None or chosen_mode is None:
            smallest_w, smallest_core = estimate_weights_gb(spec, IQR_SCHEMES[-1])
            min_needed = round(smallest_w + base_fixed, 2)
            if spec.is_moe and allow_expert_tiered:
                cold_min = max(0.0, smallest_w - smallest_core)
                min_needed = round(smallest_core + min(cold_min, max(2.0, 0.15 * cold_min)) + base_fixed, 2)
            skipped_tiers.append(
                {
                    "target_tier_gb": tier_gb,
                    "reason": (
                        f"Even IQ2R requires >= {min_needed:.2f} GB VRAM with {context_tokens:,}-tok "
                        f"{kv_dtype} KV ({kv_gb:.2f} GB) + runtime overhead ({rt_ovh:.2f} GB) > {tier_gb} GB tier"
                    ),
                }
            )
            continue

        hw_block = _build_hardware_profiles_for_quant(
            spec,
            chosen_scheme,
            weights_gb=chosen_weights_gb,
            core_gb=chosen_core_gb,
            kv_gb=kv_gb,
            context_tokens=context_tokens,
            vram_tiers_gb=sorted_tiers,
            allow_expert_tiered=allow_expert_tiered,
        )
        hw_block["target_tier_gb"] = tier_gb

        filename = canonical_omni_filename(
            f"{spec.stem}-{chosen_scheme.slug}-{tier_gb}gb",
            version=artifact_version,
        )
        recipe = build_radiance_iqr_recipe(spec, chosen_scheme, tier_gb)

        feasible_tiers.append(
            {
                "target_tier_gb": tier_gb,
                "quant": chosen_scheme.name,
                "quant_slug": chosen_scheme.slug,
                "mode": chosen_mode,
                "filename": filename,
                "artifact_version": int(artifact_version),
                "weights_gb": chosen_weights_gb,
                "kv_cache_gb": kv_gb,
                "drafter_gb": round(spec.drafter_gb, 3),
                "hats_gb": round(spec.hats_gb, 3),
                "runtime_overhead_gb": rt_ovh,
                "vram_headroom_gb": round(float(tier_gb) - chosen_req_vram, 2),
                "min_vram_gb": chosen_req_vram,
                "min_system_ram_gb": chosen_req_ram,
                "recommended_system_ram_gb": _ceil_tier(chosen_req_ram, SYSTEM_RAM_TIERS_GB),
                "unified_memory_gb": hw_block["unified_memory_gb"],
                "recommended_context_tokens": int(context_tokens),
                "kv_dtype": kv_dtype,
                "hardware": hw_block,
                "recipe": recipe,
            }
        )

    plan: Dict[str, Any] = {
        "model_id": spec.model_id,
        "stem": spec.stem,
        "total_params_b": spec.total_params_b,
        "active_params_b": spec.effective_active_params_b,
        "is_moe": spec.is_moe,
        "context_tokens": int(context_tokens),
        "kv_dtype": kv_dtype,
        "kv_cache_gb": kv_gb,
        "artifact_version": int(artifact_version),
        "feasible_tiers": feasible_tiers,
        "skipped_tiers": skipped_tiers,
    }
    plan["markdown_table"] = render_hardware_markdown_table(plan)
    return plan


def render_hardware_markdown_table(plan: Mapping[str, Any]) -> str:
    """Render a ready-to-paste Markdown **Supported Hardware Configurations** table."""
    lines: List[str] = [
        f"## Supported Hardware Configurations — `{plan['model_id']}`",
        "",
        f"Guaranteed context headroom: **{int(plan['context_tokens']):,} tokens** "
        f"(`{plan['kv_dtype']}` KV = `{float(plan['kv_cache_gb']):.2f} GB`).",
        "",
        "| Tier | Artifact (`.omni`) | Quant | Mode | Weights | Min VRAM | Min System RAM | Unified Memory (Apple Silicon) | Context |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]

    feasible = plan.get("feasible_tiers") or []
    for row in feasible:
        lines.append(
            f"| **{row['target_tier_gb']} GB** | `{row['filename']}` | `{row['quant']}` | "
            f"`{row['mode']}` | {row['weights_gb']:.2f} GB | {row['min_vram_gb']:.2f} GB | "
            f"{row['min_system_ram_gb']:.2f} GB ({row['recommended_system_ram_gb']} GB rec) | "
            f"{row['unified_memory_gb']} GB | {int(row['recommended_context_tokens']):,} |"
        )

    if not feasible:
        lines.append("| — | *(no tier feasible)* | — | — | — | — | — | — | — |")

    # Also list all valid (VRAM, System RAM, mode) combos per unique quant for model cards
    seen_quants: set[str] = set()
    profile_rows: List[str] = []
    for row in feasible:
        q = str(row["quant"])
        if q in seen_quants:
            continue
        seen_quants.add(q)
        hw = row.get("hardware") or {}
        for prof in hw.get("profiles") or []:
            vram_txt = "Unified" if prof["mode"] == "unified_memory" else f"{prof['recommended_vram_gb']} GB (`>={prof['min_vram_gb']:.1f}`)"
            ram_txt = f"{prof['recommended_system_ram_gb']} GB (`>={prof['min_system_ram_gb']:.1f}`)"
            profile_rows.append(
                f"| `{q}` | `{prof['name']}` | `{prof['mode']}` | {vram_txt} | {ram_txt} | {prof.get('notes', '')} |"
            )

    if profile_rows:
        lines += [
            "",
            "### Valid `(VRAM, System RAM, Mode)` Hardware Profiles",
            "",
            "| Quant | Profile | Mode | VRAM | System / Unified RAM | Notes |",
            "|---|---|---|---|---|---|",
            *profile_rows,
        ]

    skipped = plan.get("skipped_tiers") or []
    if skipped:
        lines += ["", "### Skipped Tiers (Insufficient Safe Headroom)", ""]
        for s in skipped:
            lines.append(f"- **{s['target_tier_gb']} GB:** {s['reason']}")

    return "\n".join(lines) + "\n"
