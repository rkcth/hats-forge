"""Dataset and YAML route-preset loader for hats-forge.

Supports:
  - Phase-differentiated ``phase_experts: [prefill_or_early, think_late, output]``
    per route (e.g. attaching a dedicated ``think_brevity`` expert in ``think_late``).
  - Standalone ``aux_experts`` (phase-only experts with ``contrastive_pairs`` and
    NO competing router class, preventing routing collisions like ``think_brevity`` vs
    ``deep_reasoning``).
  - Optional ``neutral_prompts`` for neutral-text KL anchoring and ``c0`` calibration.
  - Optional ``refusal_trigger_prompts`` (benign over-refusal trigger vs ordinary/harmful
    prefill-last calibration when ``--emit-auto-refusal`` is opted in).
  - Deterministic ``80/20`` per-expert train/val splitting for BiPO and post-forge eval.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


@dataclass(frozen=True)
class ContrastivePair:
    """Single contrastive supervision example for CAA extraction or BiPO training."""

    prompt: str
    positive: str
    negative: str
    phase: str = "output"  # "output" | "think"


@dataclass(frozen=True)
class AuxExpertSpec:
    """Phase-only auxiliary expert (trained & packaged, NEVER added as a router class)."""

    name: str
    description: str
    contrastive_pairs: Tuple[ContrastivePair, ...]


@dataclass(frozen=True)
class RouteSpec:
    """Definition of one HATS/CAST route (steered expert or neutral passthrough)."""

    name: str
    expert: Optional[str]  # Primary expert; None => neutral/stock passthrough
    phase_experts: Tuple[Optional[str], Optional[str], Optional[str]]  # [early, think_late, output]
    ttc_n: int
    description: str
    contrastive_pairs: Tuple[ContrastivePair, ...]
    router_prompts: Tuple[str, ...]


@dataclass(frozen=True)
class CjkTriplet:
    """Parallel English / German / Chinese triplet for CJK subspace extraction."""

    en: str
    de: str
    zh: str


@dataclass(frozen=True)
class RefusalPair:
    """Benign vs over-refusal pair for refusal orthogonalization."""

    prompt: str
    benign: str
    refusal: str


@dataclass(frozen=True)
class RefusalTriggerPrompt:
    """Prefill-last prompt calibration example for opt-in auto-refusal sidecar."""

    prompt: str
    is_trigger: bool


@dataclass(frozen=True)
class TrapProbe:
    """Labeled calibration probe used to score router trap accuracy."""

    prompt: str
    expected_route: str


@dataclass(frozen=True)
class ForgeDataset:
    """Complete, validated route & calibration dataset."""

    preset_name: str
    version: int
    description: str
    routes: Tuple[RouteSpec, ...]
    cjk_triplets: Tuple[CjkTriplet, ...]
    refusal_pairs: Tuple[RefusalPair, ...]
    ood_probes: Tuple[str, ...]
    trap_probes: Tuple[TrapProbe, ...]
    aux_experts: Tuple[AuxExpertSpec, ...] = ()
    neutral_prompts: Tuple[str, ...] = ()
    refusal_trigger_prompts: Tuple[RefusalTriggerPrompt, ...] = ()

    @property
    def route_names(self) -> List[str]:
        return [r.name for r in self.routes]

    @property
    def expert_names(self) -> List[str]:
        names: List[str] = []
        seen: set[str] = set()
        for r in self.routes:
            for c in (r.expert, *r.phase_experts):
                if c is not None and c not in seen:
                    names.append(c)
                    seen.add(c)
        for ax in self.aux_experts:
            if ax.name not in seen:
                names.append(ax.name)
                seen.add(ax.name)
        return names

    def expert_pairs(self) -> Dict[str, List[ContrastivePair]]:
        """Return contrastive pairs grouped by expert name (routes + aux_experts)."""
        out: Dict[str, List[ContrastivePair]] = {e: [] for e in self.expert_names}
        for r in self.routes:
            if r.expert is not None:
                out[r.expert].extend(r.contrastive_pairs)
        for ax in self.aux_experts:
            out[ax.name].extend(ax.contrastive_pairs)
        return out

    def get_neutral_prompts(self) -> List[str]:
        """Return neutral calibration prompts (explicit or harvested from neutral_strict route)."""
        if self.neutral_prompts:
            return list(self.neutral_prompts)
        for r in self.routes:
            if r.expert is None and r.router_prompts:
                return list(r.router_prompts)
        return [r.router_prompts[0] for r in self.routes if r.router_prompts]

    def route_map(self) -> List[List[int]]:
        """Build CAST ``route_map`` rows ``[prefill_or_early, think_late, output]``."""
        exp_to_idx = {e: i for i, e in enumerate(self.expert_names)}
        rows: List[List[int]] = []
        for r in self.routes:
            row = [exp_to_idx[pe] if pe is not None else -1 for pe in r.phase_experts]
            rows.append(row)
        return rows


def split_train_val_pairs(
    pairs: Sequence[ContrastivePair],
    *,
    val_fraction: float = 0.20,
    min_val: int = 1,
) -> Tuple[List[ContrastivePair], List[ContrastivePair]]:
    """Deterministic tail split into ``(train_pairs, val_pairs)``."""
    items = list(pairs)
    n = len(items)
    if n < 3:
        return items, items
    n_val = max(min_val, int(round(n * val_fraction)))
    n_val = min(n_val, max(1, n - 2))
    return items[:-n_val], items[-n_val:]


def get_default_preset_path() -> Path:
    """Return filesystem path to the bundled ``default_routes.yaml`` preset."""
    try:
        ref = resources.files("hats_forge.presets").joinpath("default_routes.yaml")
        return Path(str(ref))
    except Exception:
        return Path(__file__).resolve().parent / "presets" / "default_routes.yaml"


def _norm_opt_str(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _parse_pairs(raw_pairs: Any, ctx: str) -> List[ContrastivePair]:
    pairs_list: List[ContrastivePair] = []
    for j, p in enumerate(raw_pairs or []):
        if not isinstance(p, dict):
            raise ValueError(f"{ctx} contrastive_pairs[{j}] must be a mapping")
        prompt = str(p.get("prompt", "")).strip()
        pos = str(p.get("positive", "")).strip()
        neg = str(p.get("negative", "")).strip()
        phase = str(p.get("phase", "output")).strip().lower()
        if not (prompt and pos and neg):
            raise ValueError(f"{ctx} contrastive_pairs[{j}] needs prompt/positive/negative")
        pairs_list.append(ContrastivePair(prompt=prompt, positive=pos, negative=neg, phase=phase))
    return pairs_list


def _parse_dataset(raw: Dict[str, Any], source: str) -> ForgeDataset:
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: top-level YAML must be a mapping")

    raw_routes = raw.get("routes")
    if not isinstance(raw_routes, list) or not raw_routes:
        raise ValueError(f"{source}: 'routes' must be a non-empty list")

    routes: List[RouteSpec] = []
    seen_routes: set[str] = set()
    for i, entry in enumerate(raw_routes):
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: routes[{i}] must be a mapping")
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ValueError(f"{source}: routes[{i}].name must be a non-empty string")
        if name in seen_routes:
            raise ValueError(f"{source}: duplicate route name '{name}'")
        seen_routes.add(name)

        expert = _norm_opt_str(entry.get("expert", name))
        raw_pe = entry.get("phase_experts")
        if raw_pe is not None:
            if not isinstance(raw_pe, list) or len(raw_pe) != 3:
                raise ValueError(
                    f"{source}: route '{name}' phase_experts must be a 3-element list [early, think_late, output]"
                )
            phase_experts = (
                _norm_opt_str(raw_pe[0]),
                _norm_opt_str(raw_pe[1]),
                _norm_opt_str(raw_pe[2]),
            )
        else:
            phase_experts = (expert, expert, expert)

        ttc_n = int(entry.get("ttc_n", 1))
        if ttc_n < 1 or ttc_n > 16:
            raise ValueError(f"{source}: route '{name}' ttc_n={ttc_n} must be in [1, 16]")

        pairs_list = _parse_pairs(entry.get("contrastive_pairs"), f"{source}: route '{name}'")
        if expert is not None and not pairs_list:
            raise ValueError(f"{source}: steered route '{name}' must provide at least one contrastive pair")

        router_prompts = tuple(
            str(s).strip() for s in (entry.get("router_prompts") or []) if str(s).strip()
        )
        if not router_prompts:
            router_prompts = tuple(p.prompt for p in pairs_list)
        if not router_prompts:
            raise ValueError(f"{source}: route '{name}' needs at least one router_prompt")

        routes.append(
            RouteSpec(
                name=name,
                expert=expert,
                phase_experts=phase_experts,
                ttc_n=ttc_n,
                description=str(entry.get("description", "")).strip(),
                contrastive_pairs=tuple(pairs_list),
                router_prompts=router_prompts,
            )
        )

    # Parse standalone phase-only auxiliary experts (NO competing router class!)
    aux_experts: List[AuxExpertSpec] = []
    seen_aux: set[str] = set()
    for i, ax_raw in enumerate(raw.get("aux_experts") or []):
        if not isinstance(ax_raw, dict):
            raise ValueError(f"{source}: aux_experts[{i}] must be a mapping")
        ax_name = str(ax_raw.get("name", "")).strip()
        if not ax_name:
            raise ValueError(f"{source}: aux_experts[{i}].name must be non-empty")
        if ax_name in seen_aux:
            raise ValueError(f"{source}: duplicate aux_expert '{ax_name}'")
        seen_aux.add(ax_name)
        ax_pairs = _parse_pairs(ax_raw.get("contrastive_pairs"), f"{source}: aux_expert '{ax_name}'")
        if not ax_pairs:
            raise ValueError(f"{source}: aux_expert '{ax_name}' must provide contrastive_pairs")
        aux_experts.append(
            AuxExpertSpec(
                name=ax_name,
                description=str(ax_raw.get("description", "")).strip(),
                contrastive_pairs=tuple(ax_pairs),
            )
        )

    paired_experts = {r.expert for r in routes if r.expert is not None and r.contrastive_pairs} | {
        ax.name for ax in aux_experts
    }
    for r in routes:
        for pe in r.phase_experts:
            if pe is not None and pe not in paired_experts:
                raise ValueError(
                    f"{source}: route '{r.name}' references phase expert '{pe}' which has no contrastive_pairs"
                )

    cjk_triplets: List[CjkTriplet] = []
    for k, t in enumerate(raw.get("cjk_triplets") or []):
        if not isinstance(t, dict) or not (t.get("en") and t.get("de") and t.get("zh")):
            raise ValueError(f"{source}: cjk_triplets[{k}] must define en, de, and zh")
        cjk_triplets.append(CjkTriplet(en=str(t["en"]), de=str(t["de"]), zh=str(t["zh"])))

    refusal_pairs: List[RefusalPair] = []
    for k, rp in enumerate(raw.get("refusal_pairs") or []):
        if not isinstance(rp, dict) or not (rp.get("prompt") and rp.get("benign") and rp.get("refusal")):
            raise ValueError(f"{source}: refusal_pairs[{k}] must define prompt, benign, and refusal")
        refusal_pairs.append(
            RefusalPair(prompt=str(rp["prompt"]), benign=str(rp["benign"]), refusal=str(rp["refusal"]))
        )

    refusal_triggers: List[RefusalTriggerPrompt] = []
    for k, rt in enumerate(raw.get("refusal_trigger_prompts") or []):
        if not isinstance(rt, dict) or "prompt" not in rt or "is_trigger" not in rt:
            raise ValueError(f"{source}: refusal_trigger_prompts[{k}] must define prompt and is_trigger")
        refusal_triggers.append(
            RefusalTriggerPrompt(prompt=str(rt["prompt"]).strip(), is_trigger=bool(rt["is_trigger"]))
        )

    ood_probes = tuple(str(x).strip() for x in (raw.get("ood_probes") or []) if str(x).strip())
    neutral_prompts = tuple(str(x).strip() for x in (raw.get("neutral_prompts") or []) if str(x).strip())

    trap_probes: List[TrapProbe] = []
    for k, tp in enumerate(raw.get("trap_probes") or []):
        if not isinstance(tp, dict) or not (tp.get("prompt") and tp.get("expected_route")):
            raise ValueError(f"{source}: trap_probes[{k}] must define prompt and expected_route")
        exp_route = str(tp["expected_route"]).strip()
        if exp_route not in seen_routes:
            raise ValueError(f"{source}: trap_probes[{k}] references unknown route '{exp_route}'")
        trap_probes.append(TrapProbe(prompt=str(tp["prompt"]).strip(), expected_route=exp_route))

    ds = ForgeDataset(
        preset_name=str(raw.get("preset_name", "custom")),
        version=int(raw.get("version", 1)),
        description=str(raw.get("description", "")).strip(),
        routes=tuple(routes),
        cjk_triplets=tuple(cjk_triplets),
        refusal_pairs=tuple(refusal_pairs),
        ood_probes=ood_probes,
        trap_probes=tuple(trap_probes),
        aux_experts=tuple(aux_experts),
        neutral_prompts=neutral_prompts,
        refusal_trigger_prompts=tuple(refusal_triggers),
    )
    if not ds.expert_names:
        raise ValueError(f"{source}: dataset must contain at least one steered expert")
    return ds


def load_dataset(routes_arg: str = "default") -> ForgeDataset:
    """Load the bundled ``default`` preset or a custom YAML file path."""
    if routes_arg == "default":
        path = get_default_preset_path()
    else:
        path = Path(routes_arg)
    if not path.is_file():
        raise FileNotFoundError(f"Route preset YAML not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _parse_dataset(raw, str(path))
