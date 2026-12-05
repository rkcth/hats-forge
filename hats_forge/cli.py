"""Single turnkey CLI entrypoint (`hats-forge` + `hats-forge generate-data`) and forge pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from hats_forge import __version__
from hats_forge.hats_format import (
    add_experts_to_hats,
    convert_gguf_json_to_hats,
    inspect_hats,
    load_expert_spec_from_file,
    verify_hats,
)
from hats_forge.omni_format import (
    inspect_omni,
    omni_add_hats,
    omni_extract_hats,
    omni_list_hats,
    omni_set_default_hats,
    pack_omni,
    verify_omni,
)
from hats_forge.quant_tiers import (
    DEFAULT_VRAM_TIERS_GB,
    ModelMemorySpec,
    model_spec_from_config,
    plan_quant_tiers,
)

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from hats_forge.model_inspector import ModelProfile


@dataclass
class ForgeConfig:
    """Normalized configuration for a full hats-forge run."""

    model: str
    out_dir: str
    method: str = "auto"
    routes: str = "default"
    router_layer: str = "auto"
    steer_layers: str = "auto"
    hc_streams: str = "auto"
    layout: str = "code000"
    strict_code000: bool = False
    arch_hint: Optional[str] = None
    trust_remote_code: bool = False
    revision: Optional[str] = None
    enable_think_exit: str = "false"  # Opt-in by default; uses validated Sealed Vault values when enabled
    enable_thinking: str = "both"     # both | auto | true | false (dual-mode router/OOD parity on Gemma 4!)
    ttc_route_n: str = "off"          # Opt-in by default
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    router_mode: str = "auto"         # auto | full | mean
    ood_whiten: str = "auto"          # auto (off when N<500) | on | off
    embed_auto_refusal: bool = True   # Default ON: embed conditional refusal probe + dirs directly in .hats
    emit_auto_refusal: bool = False   # Opt-in legacy standalone sidecar export
    prefill_suffix_k: int = 32
    winsor_q: float = 0.995
    use_pca: bool = False
    bipo_epochs: int = 3
    bipo_lr: float = 1e-3
    bipo_beta: float = 2.0
    bipo_kl_weight: float = 0.20
    bipo_micro_batch_size: int = 4
    v_norm_cap_ratio: float = 0.35
    max_length: int = 512
    seed: int = 42
    dry_run: bool = False
    verify: bool = True
    skip_eval: bool = False
    eval_report_only: bool = False
    eval_max_neutral_kl: float = 0.25
    eval_max_oof_abstain: float = 0.05
    stem: Optional[str] = None
    artifact_version: int = 1
    artifact_semver: Optional[str] = None
    output_format: str = "both"  # both | hats | legacy


def _parse_int_or_auto(val: str, name: str) -> Optional[int]:
    s = val.strip().lower()
    if s == "auto":
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise ValueError(f"--{name} must be 'auto' or an integer, got '{val}'") from exc


def _parse_layer_range(val: str) -> Optional[Tuple[int, int]]:
    s = val.strip().lower()
    if s == "auto":
        return None
    if ":" not in s:
        raise ValueError(f"--steer-layers must be 'auto' or 'first:last', got '{val}'")
    a, b = s.split(":", 1)
    first, last = int(a.strip()), int(b.strip())
    if first < 1 or last < first:
        raise ValueError(f"--steer-layers invalid range '{val}' (require 1 <= first <= last)")
    return first, last


def _resolve_torch_dtype(name: str) -> Any:
    import torch

    key = name.strip().lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported --dtype '{name}'; expected bfloat16, float16, or float32")
    return mapping[key]


def _resolve_ood_whiten(val: str) -> Optional[bool]:
    s = val.strip().lower()
    if s == "auto":
        return None
    if s in ("on", "true", "1", "yes"):
        return True
    if s in ("off", "false", "0", "no"):
        return False
    raise ValueError(f"Unsupported --ood-whiten '{val}'; expected auto, on, or off")


def _resolve_single_thinking_flag(enable_thinking_arg: str) -> Optional[bool]:
    s = enable_thinking_arg.strip().lower()
    if s in ("true", "on", "1", "yes"):
        return True
    if s in ("false", "off", "0", "no"):
        return False
    return None  # auto or both -> default template behavior for CAA/BiPO output pairs


def _touch_heartbeat(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except OSError:
        pass


class _HeartbeatPumper:
    """Background daemon keeping WATCHDOG heartbeat fresh during long HF downloads/loads/generation."""

    def __init__(self, path: Optional[Path], interval_s: float = 30.0) -> None:
        self._path = path
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "_HeartbeatPumper":
        if self._path is not None:
            _touch_heartbeat(self._path)

            def _run() -> None:
                while not self._stop.wait(self._interval):
                    _touch_heartbeat(self._path)

            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def build_hf_load_kwargs(
    cfg: ForgeConfig,
    *,
    bnb_config_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """Construct exact ``from_pretrained`` kwargs (preserving BF16 ``torch_dtype`` even under 4-bit!)."""
    import torch

    token = os.environ.get("HF_TOKEN") or None
    torch_dtype = _resolve_torch_dtype(cfg.dtype)

    load_kwargs: Dict[str, Any] = {
        "token": token,
        "trust_remote_code": bool(cfg.trust_remote_code),
        "low_cpu_mem_usage": True,
        "torch_dtype": torch_dtype,
    }
    if cfg.revision:
        load_kwargs["revision"] = cfg.revision
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"

    if cfg.load_in_4bit:
        cls = bnb_config_cls
        if cls is None:
            try:
                from transformers import BitsAndBytesConfig as cls  # type: ignore[assignment]
            except ImportError as exc:
                raise RuntimeError(
                    "--load-in-4bit requires `bitsandbytes` and `transformers`. "
                    "Install with `pip install 'hats-forge[hf,quant]'`."
                ) from exc
        load_kwargs["quantization_config"] = cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
    return load_kwargs


def _load_hf_model_and_tokenizer(
    cfg: ForgeConfig,
    profile: Optional[ModelProfile] = None,
    *,
    heartbeat_path: Optional[Path] = None,
) -> Tuple[nn.Module, Any]:
    """Load any Hugging Face CausalLM or multimodal ConditionalGeneration model (e.g. Gemma 4).

    Loader order for multimodal models:
      ``AutoModelForMultimodalLM`` -> ``AutoModelForImageTextToText`` -> ``AutoModelForCausalLM``.
    Only falls back on ``ValueError`` (unsupported architecture mapping); never swallows auth/OOM/import errors!
    """
    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Loading Hugging Face checkpoints requires `transformers` and `accelerate`. "
            "Install with `pip install 'hats-forge[hf]'`."
        ) from exc

    token = os.environ.get("HF_TOKEN") or None
    tok_kwargs: Dict[str, Any] = {
        "token": token,
        "trust_remote_code": bool(cfg.trust_remote_code),
    }
    if cfg.revision:
        tok_kwargs["revision"] = cfg.revision

    load_kwargs = build_hf_load_kwargs(cfg)
    is_mm = bool(profile.is_multimodal) if profile is not None else False

    with _HeartbeatPumper(heartbeat_path):
        tokenizer = AutoTokenizer.from_pretrained(cfg.model, **tok_kwargs)
        # On multimodal repos (e.g. Gemma 3/4), copy chat_template from AutoProcessor if tokenizer lacks one
        if getattr(tokenizer, "chat_template", None) is None and is_mm:
            auto_proc = getattr(transformers, "AutoProcessor", None)
            if auto_proc is not None:
                try:
                    proc = auto_proc.from_pretrained(cfg.model, **tok_kwargs)
                    tpl = getattr(proc, "chat_template", None) or getattr(
                        getattr(proc, "tokenizer", None), "chat_template", None
                    )
                    if tpl:
                        tokenizer.chat_template = tpl
                except Exception:
                    pass

        if getattr(tokenizer, "pad_token_id", None) is None:
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, (list, tuple)) and eos:
                tokenizer.pad_token_id = int(eos[0])
            elif getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token

        candidate_classes: List[Any] = []
        if is_mm:
            for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
                c = getattr(transformers, cls_name, None)
                if c is not None:
                    candidate_classes.append(c)
            candidate_classes.append(AutoModelForCausalLM)
        else:
            candidate_classes.append(AutoModelForCausalLM)
            for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
                c = getattr(transformers, cls_name, None)
                if c is not None:
                    candidate_classes.append(c)

        model: Optional[nn.Module] = None
        last_val_err: Optional[ValueError] = None
        for cls in candidate_classes:
            try:
                model = cls.from_pretrained(cfg.model, **load_kwargs)
                break
            except ValueError as err:
                # Only fall through when this AutoModel mapping doesn't support the config class
                last_val_err = err
                continue

        if model is None:
            if last_val_err is not None:
                raise last_val_err
            raise RuntimeError(f"Failed to load model '{cfg.model}' with available AutoModel classes")

    model.eval()
    return model, tokenizer


def run_forge(
    cfg: ForgeConfig,
    *,
    model: Optional[Any] = None,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Execute the complete HATS / CAST v3 forge pipeline (or dry-run plan)."""
    from hats_forge.datasets import ForgeDataset, load_dataset
    from hats_forge.evaluate import DryEvalConfig, run_dry_eval_gate
    from hats_forge.extract_caa import extract_caa
    from hats_forge.model_inspector import ModelProfile, inspect_model
    from hats_forge.packager import (
        PackagedArtifacts,
        package_bundle,
        update_report_and_checksums,
        verify_bundle,
    )
    from hats_forge.postprocess import postprocess_directions, select_mid_layer_band
    from hats_forge.router import fit_router
    from hats_forge.train_bipo import BipoConfig, resolve_method, train_control_vectors

    t0 = time.monotonic()
    heartbeat_env = os.environ.get("HATS_FORGE_HEARTBEAT_FILE")
    heartbeat_path = Path(heartbeat_env) if heartbeat_env else None
    progress_cb: Optional[Callable[[], None]] = (
        (lambda: _touch_heartbeat(heartbeat_path)) if heartbeat_path else None
    )

    dataset: ForgeDataset = load_dataset(cfg.routes)
    hc_override = _parse_int_or_auto(cfg.hc_streams, "hc-streams")
    explicit_router = _parse_int_or_auto(cfg.router_layer, "router-layer")
    explicit_steer = _parse_layer_range(cfg.steer_layers)
    ood_whiten_flag = _resolve_ood_whiten(cfg.ood_whiten)
    caa_thinking_flag = _resolve_single_thinking_flag(cfg.enable_thinking)

    if model is not None:
        profile: ModelProfile = inspect_model(
            model,
            tokenizer=tokenizer,
            model_id=cfg.model,
            hc_streams_override=hc_override,
            arch_hint_override=cfg.arch_hint,
        )
    else:
        profile = inspect_model(
            cfg.model,
            tokenizer=tokenizer,
            model_id=cfg.model,
            hc_streams_override=hc_override,
            arch_hint_override=cfg.arch_hint,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.revision,
        )

    resolved_method = resolve_method(cfg.method, profile)
    router_layer = explicit_router if explicit_router is not None else profile.default_router_layer
    if router_layer < 1 or router_layer >= profile.num_hidden_layers:
        raise ValueError(
            f"router_layer={router_layer} outside valid model layers [1, {profile.num_hidden_layers - 1}]"
        )

    if explicit_steer is not None:
        cand_first, cand_last = explicit_steer
        if cand_last >= profile.num_hidden_layers:
            raise ValueError(
                f"steer_layers={explicit_steer} exceeds model layers [1, {profile.num_hidden_layers - 1}]"
            )
        candidate_layers = list(range(cand_first, cand_last + 1))
    else:
        lo = (
            max(router_layer, profile.default_steer_first - 1)
            if profile.num_hidden_layers > 6
            else profile.default_steer_first
        )
        hi = (
            min(profile.num_hidden_layers - 2, profile.default_steer_last + 1)
            if profile.num_hidden_layers > 6
            else profile.default_steer_last
        )
        candidate_layers = list(range(lo, hi + 1))

    if cfg.dry_run:
        return {
            "status": "dry_run",
            "hats_forge_version": __version__,
            "profile": profile.to_dict(),
            "resolved_method": resolved_method,
            "router_layer": router_layer,
            "candidate_steer_layers": candidate_layers,
            "default_band_width": profile.default_band_width,
            "layout": "code000" if cfg.strict_code000 else cfg.layout,
            "strict_code000": cfg.strict_code000,
            "trust_remote_code": cfg.trust_remote_code,
            "revision": cfg.revision,
            "dtype": cfg.dtype,
            "load_in_4bit": cfg.load_in_4bit,
            "enable_think_exit": cfg.enable_think_exit,
            "enable_thinking": cfg.enable_thinking,
            "ttc_route_n": cfg.ttc_route_n,
            "embed_auto_refusal": cfg.embed_auto_refusal,
            "emit_auto_refusal": cfg.emit_auto_refusal,
            "dataset_preset": dataset.preset_name,
            "n_routes": len(dataset.routes),
            "n_experts": len(dataset.expert_names),
            "out_dir": str(cfg.out_dir),
        }

    if model is None or tokenizer is None:
        model, tokenizer = _load_hf_model_and_tokenizer(cfg, profile, heartbeat_path=heartbeat_path)
        profile = inspect_model(
            model,
            tokenizer=tokenizer,
            model_id=cfg.model,
            hc_streams_override=hc_override,
            arch_hint_override=cfg.arch_hint,
        )

    _touch_heartbeat(heartbeat_path)

    need_auto_refusal = bool(cfg.embed_auto_refusal or cfg.emit_auto_refusal)

    # 1. Per-stream Winsorized CAA extraction (preserving RAW activations & per-token norms!)
    caa_result = extract_caa(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        profile=profile,
        layers=candidate_layers,
        winsor_q=cfg.winsor_q,
        use_pca=cfg.use_pca,
        max_length=cfg.max_length,
        router_layer=router_layer,
        use_train_split=(resolved_method == "bipo"),
        emit_auto_refusal=need_auto_refusal,
        enable_thinking=caa_thinking_flag,
        progress_cb=progress_cb,
    )
    if caa_result.sample_rendered_prompt:
        print(f"[hats-forge] sample rendered prompt: {caa_result.sample_rendered_prompt!r}", file=sys.stderr)

    # 2. Pick proportional mid-layer band before BiPO
    active_layers, _ = select_mid_layer_band(
        caa_result.layer_snr,
        candidate_layers,
        profile,
        max_band_width=profile.default_band_width,
        explicit_range=explicit_steer,
    )
    if router_layer > active_layers[0]:
        router_layer = active_layers[0]

    # 3. Train / refine via checkpoint-safe Projected KL-anchored BiPO (dense) or CAA (MoE/caa)
    bipo_cfg = BipoConfig(
        epochs=cfg.bipo_epochs,
        lr=cfg.bipo_lr,
        beta=cfg.bipo_beta,
        kl_weight=cfg.bipo_kl_weight,
        v_norm_cap_ratio=cfg.v_norm_cap_ratio,
        micro_batch_size=cfg.bipo_micro_batch_size,
        max_length=cfg.max_length,
        seed=cfg.seed,
    )
    train_result = train_control_vectors(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        caa_result=caa_result,
        profile=profile,
        layers=active_layers,
        method=resolved_method,
        bipo_cfg=bipo_cfg,
        enable_thinking=caa_thinking_flag,
        progress_cb=progress_cb,
    )

    # 4. Dual-subspace Refusal+CJK biprojection, same-type RAW target_cos + 4-step KL backoff, per-layer budgets
    post_result = postprocess_directions(
        raw_directions=train_result.directions,
        caa_result=caa_result,
        profile=profile,
        explicit_steer_range=(active_layers[0], active_layers[-1]),
        v_norm_cap_ratio=cfg.v_norm_cap_ratio,
        condition_layer=router_layer if router_layer in caa_result.refusal_prefill_acts else active_layers[0],
        emit_auto_refusal=need_auto_refusal,
        model=model,
        tokenizer=tokenizer,
        neutral_prompts=dataset.get_neutral_prompts(),
        target_kl_budget=min(0.15, cfg.eval_max_neutral_kl * 0.75),
        prefill_suffix_k=cfg.prefill_suffix_k,
        enable_thinking=caa_thinking_flag,
        max_length=cfg.max_length,
    )

    # 5. Layer-r RAW Ridge router (dual-mode thinking support!) + OOF OOD + OOF margins
    router_mode = cfg.router_mode.strip().lower()
    if router_mode == "auto":
        full_stream_flag: Optional[bool] = None
    elif router_mode == "full":
        full_stream_flag = True
    elif router_mode == "mean":
        full_stream_flag = False
    else:
        raise ValueError(f"Unsupported --router-mode '{cfg.router_mode}'; expected auto, full, or mean")

    router_result = fit_router(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        profile=profile,
        router_layer=router_layer,
        full_stream=full_stream_flag,
        use_ood_whiten=ood_whiten_flag,
        ttc_route_n_arg=cfg.ttc_route_n,
        enable_think_exit_arg=cfg.enable_think_exit,
        enable_thinking_arg=cfg.enable_thinking,
        max_length=cfg.max_length,
        seed=cfg.seed,
        progress_cb=progress_cb,
    )

    # 6. Package single-file .hats and/or legacy .control-vector.gguf + .json + SHA256SUMS + report
    artifacts: PackagedArtifacts = package_bundle(
        out_dir=cfg.out_dir,
        profile=profile,
        dataset=dataset,
        caa_result=caa_result,
        train_result=train_result,
        post_result=post_result,
        router_result=router_result,
        layout=cfg.layout,
        strict_code000=cfg.strict_code000,
        embed_auto_refusal=cfg.embed_auto_refusal,
        emit_auto_refusal=cfg.emit_auto_refusal,
        prefill_suffix_k=cfg.prefill_suffix_k,
        stem=cfg.stem,
        artifact_version=cfg.artifact_version,
        artifact_semver=cfg.artifact_semver,
        output_format=cfg.output_format,
    )

    # 7. Post-forge dry-eval gate: ALWAYS write eval_gate into forge_report.json BEFORE raising!
    eval_summary: Optional[Dict[str, Any]] = None
    if not cfg.skip_eval and artifacts.gguf_path is not None and artifacts.json_path is not None:
        eval_report = run_dry_eval_gate(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            profile=profile,
            router_result=router_result,
            gguf_path=artifacts.gguf_path,
            json_path=artifacts.json_path,
            cfg=DryEvalConfig(
                max_neutral_kl=cfg.eval_max_neutral_kl,
                max_oof_id_abstain=cfg.eval_max_oof_abstain,
                max_length=cfg.max_length,
                enable_thinking=caa_thinking_flag,
            ),
            raise_on_fail=False,
        )
        eval_summary = eval_report.to_dict()
        update_report_and_checksums(artifacts, eval_summary)
        if not eval_report.passed and not cfg.eval_report_only:
            raise RuntimeError(
                "Post-forge dry-eval gate FAILED (full report written to "
                f"{artifacts.report_path}):\n  - " + "\n  - ".join(eval_report.failures)
            )

    verification: Optional[Dict[str, Any]] = None
    if cfg.verify:
        if artifacts.gguf_path is not None:
            verification = verify_bundle(
                artifacts.gguf_path,
                expected_hidden_size=profile.hidden_size,
                expected_hc_streams=profile.hc_streams,
                expected_arch_hint=profile.arch_hint,
                allow_custom_arch_hint=bool(cfg.arch_hint),
            )
        if artifacts.hats_path is not None:
            hats_ver = verify_hats(
                artifacts.hats_path,
                expected_artifact_version=cfg.artifact_version,
                expected_model_hint=profile.arch_hint,
                check_filename_version=True,
                check_allowlist=not bool(cfg.arch_hint),
            )
            if verification is None:
                verification = hats_ver
            else:
                verification["hats_verified"] = True
                verification["hats_path"] = str(artifacts.hats_path)
                verification["hats_artifact_version"] = hats_ver["artifact_version"]

    _touch_heartbeat(heartbeat_path)
    elapsed = time.monotonic() - t0
    return {
        "status": "ok",
        "elapsed_seconds": round(elapsed, 3),
        "method": train_result.method_used,
        "layout": "code000" if cfg.strict_code000 else cfg.layout,
        "strict_code000": cfg.strict_code000,
        "arch_hint": profile.arch_hint,
        "artifact_version": cfg.artifact_version,
        "artifact_semver": cfg.artifact_semver,
        "output_format": cfg.output_format,
        "v_norm_scale": post_result.v_norm_scale,
        "per_layer_v_norm": post_result.per_layer_v_norm,
        "kl_backoff_steps": post_result.kl_backoff_steps,
        "hats_path": str(artifacts.hats_path) if artifacts.hats_path else None,
        "auto_refusal_hats_path": str(artifacts.auto_refusal_hats_path) if artifacts.auto_refusal_hats_path else None,
        "gguf_path": str(artifacts.gguf_path) if artifacts.gguf_path else None,
        "json_path": str(artifacts.json_path) if artifacts.json_path else None,
        "auto_refusal_gguf_path": str(artifacts.auto_refusal_gguf_path) if artifacts.auto_refusal_gguf_path else None,
        "report_path": str(artifacts.report_path),
        "sha256_path": str(artifacts.sha256_path),
        "biprojection": {
            "refusal_max_cos_before": post_result.biprojection.refusal_max_cos_before,
            "refusal_max_cos_after": post_result.biprojection.refusal_max_cos_after,
            "cjk_max_cos_before": post_result.biprojection.cjk_max_cos_before,
            "cjk_max_cos_after": post_result.biprojection.cjk_max_cos_after,
            "per_expert_rho2": post_result.biprojection.per_expert_rho2,
        },
        "router_cv_accuracy": router_result.cv_accuracy,
        "router_trap_accuracy": router_result.trap_accuracy,
        "oof_id_abstain_rate": router_result.oof_id_abstain_rate,
        "ood_max_dist": router_result.ood_max_dist,
        "eval_gate": eval_summary,
        "verification": verification,
    }


def build_generate_data_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge generate-data",
        description="Generate on-policy length-matched & BFCL/IFEval-balanced route YAML presets.",
    )
    p.add_argument("--model", required=True, help="Target Hugging Face repo ID or local model directory.")
    p.add_argument("--out-yaml", required=True, help="Output YAML path for generated route preset.")
    p.add_argument("--base-routes", default="default", help="Base YAML preset to expand (default: 'default').")
    p.add_argument("--samples-per-prompt", type=int, default=4, help="On-policy rollouts sampled per prompt.")
    p.add_argument("--max-new-tokens", type=int, default=512, help="Max tokens generated per rollout.")
    p.add_argument("--length-tolerance", type=float, default=0.15, help="Max relative length delta (±15%% default).")
    p.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature.")
    p.add_argument("--no-think-brevity", action="store_true", help="Omit think_brevity aux_expert.")
    p.add_argument("--trust-remote-code", action="store_true", help="Opt-in remote code loading for custom models.")
    p.add_argument("--revision", default=None, help="Optional Hugging Face git revision/commit.")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--offline-seed-only", action="store_true", help="Build YAML from seeds without loading model weights.")
    p.add_argument("--seed", type=int, default=42)
    return p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge",
        description="Model-agnostic HATS / CAST v3 control-vector trainer & packager for Radiance.",
    )
    p.add_argument("--version", action="version", version=f"hats-forge {__version__}")
    p.add_argument("--model", required=True, help="Hugging Face repo ID or local model directory.")
    p.add_argument("--out-dir", required=True, help="Directory to write .control-vector.gguf/.json/report/SHA256SUMS.")
    p.add_argument("--method", default="auto", choices=["auto", "bipo", "caa"], help="Training method (auto: bipo for dense, caa for sparse MoE).")
    p.add_argument("--routes", default="default", help="Preset name ('default') or path to custom YAML route file.")
    p.add_argument("--router-layer", default="auto", help="Router probe layer index or 'auto' (snaps to full_attention on hybrid SWA).")
    p.add_argument("--steer-layers", default="auto", help="Steering layer band 'first:last' or 'auto'.")
    p.add_argument("--hc-streams", default="auto", choices=["auto", "1", "4"], help="Hyper-connection stream count ('auto', '1', or '4').")
    p.add_argument("--layout", default="code000", choices=["code000", "flat"], help="Per-stream GGUF tensor layout for Radiance.")
    p.add_argument("--strict-code000", action="store_true", help="Strict Code000 binary parity (R,E<=8, omit OOD tensors).")
    p.add_argument("--arch-hint", default=None, help="Explicit Radiance rad_arch_id() override for controlvector.model_hint.")
    p.add_argument("--trust-remote-code", action="store_true", help="Opt-in trust_remote_code for custom HF architectures.")
    p.add_argument("--revision", default=None, help="Optional HF repo git revision/commit hash.")
    p.add_argument("--enable-think-exit", default="false", choices=["false", "auto", "true"], help="Opt-in Stage-2 zero-KV think_exit (default: false).")
    p.add_argument("--enable-thinking", default="both", choices=["both", "auto", "true", "false"], help="Chat template thinking mode for router/OOD parity (default: both).")
    p.add_argument("--ttc-route-n", default="off", help="Opt-in per-route TTC branch counts: 'off', 'auto', or CSV (default: off).")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"], help="Model compute & non-4bit-layer dtype (default: bfloat16).")
    p.add_argument("--load-in-4bit", action="store_true", help="Load base weights in NF4 4-bit quantization (keeping norms/embeddings BF16).")
    p.add_argument("--router-mode", default="auto", choices=["auto", "full", "mean"], help="Router feature width (full=hc*n_embd, mean=n_embd).")
    p.add_argument("--ood-whiten", default="auto", choices=["auto", "on", "off"], help="OOD diagonal whitening (auto: off when N<500).")
    p.add_argument("--no-ood-whiten", action="store_true", help="Alias for --ood-whiten off.")
    p.add_argument("--embed-auto-refusal", dest="embed_auto_refusal", action="store_true", default=True, help="Embed conditional auto-refusal probe + directions directly inside .hats (default: on).")
    p.add_argument("--no-embed-auto-refusal", dest="embed_auto_refusal", action="store_false", help="Disable built-in conditional auto-refusal inside .hats.")
    p.add_argument("--emit-auto-refusal", action="store_true", help="Opt-in legacy standalone stream-mean auto-refusal sidecar (default: off).")
    p.add_argument("--prefill-suffix-k", type=int, default=32, help="Radiance cast.prefill_suffix_k (default: 32).")
    p.add_argument("--winsor-q", type=float, default=0.995, help="Symmetric Winsorization quantile inside CAA only (default: 0.995).")
    p.add_argument("--use-pca", action="store_true", help="Use uncentered SVD direction during CAA.")
    p.add_argument("--bipo-epochs", type=int, default=3, help="Projected KL-anchored BiPO epochs per expert (default: 3).")
    p.add_argument("--bipo-lr", type=float, default=1e-3, help="BiPO AdamW LR ceiling (auto-capped to 0.02/sqrt(D)).")
    p.add_argument("--bipo-beta", type=float, default=2.0, help="BiPO preference beta (default: 2.0 for token-mean).")
    p.add_argument("--bipo-kl-weight", type=float, default=0.20, help="Neutral-text per-token KL anchor weight (default: 0.20).")
    p.add_argument("--bipo-micro-batch-size", type=int, default=4, help="BiPO gradient accumulation micro-batch size.")
    p.add_argument("--v-norm-cap-ratio", type=float, default=0.35, help="Per-layer step budget ratio c_cap * residual_norm_p90 (default: 0.35).")
    p.add_argument("--max-length", type=int, default=512, help="Maximum tokenized sequence length.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    p.add_argument("--stem", default=None, help="Optional output filename stem override.")
    p.add_argument("--artifact-version", type=int, default=1, help="Monotonic artifact version N for <stem>-v<N>.hats (default: 1).")
    p.add_argument("--artifact-semver", default=None, help="Optional human semantic version string (e.g. '1.0.0').")
    p.add_argument("--format", dest="output_format", default="both", choices=["both", "hats", "legacy"], help="Artifact packaging format: 'both' (.hats + legacy .gguf/.json), 'hats', or 'legacy'.")
    p.add_argument("--dry-run", action="store_true", help="Inspect model & dataset and print execution plan without loading weights.")
    p.add_argument("--verify", action="store_true", default=True, help="Round-trip verify GGUF, JSON sidecar, and SHA256SUMS after packaging.")
    p.add_argument("--skip-eval", action="store_true", help="Skip post-forge dry-eval gate.")
    p.add_argument("--eval-report-only", action="store_true", help="Run dry-eval and write report without aborting on threshold failures.")
    p.add_argument("--eval-max-neutral-kl", type=float, default=0.25, help="Dry-eval max held-out neutral KL in nats (default: 0.25).")
    return p


def build_pack_hats_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge pack-hats",
        description="Convert a legacy .control-vector.gguf + .json pair into a single versioned .hats v1.0 file.",
    )
    p.add_argument("gguf", help="Input .control-vector.gguf file.")
    p.add_argument("--json", dest="json_path", default=None, help="Optional explicit .control-vector.json path.")
    p.add_argument("--refusal-gguf", default=None, help="Optional legacy auto-refusal .control-vector.gguf to merge into the single .hats file.")
    p.add_argument("--refusal-json", default=None, help="Optional explicit auto-refusal .control-vector.json path.")
    p.add_argument("-o", "--out", default=None, help="Output .hats file path or directory (defaults to <stem>-v<N>.hats).")
    p.add_argument("--version", "--artifact-version", dest="artifact_version", type=int, default=1, help="Monotonic artifact version N >= 1 (default: 1).")
    p.add_argument("--semver", dest="artifact_semver", default=None, help="Optional semantic version string (e.g. '1.0.0').")
    p.add_argument("--no-verify", action="store_true", help="Skip round-trip verification after writing.")
    return p


def build_inspect_hats_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge inspect-hats",
        description="Inspect and verify a single-file .hats v1.0 control-vector bundle.",
    )
    p.add_argument("hats_file", help="Path to .hats file.")
    p.add_argument("--no-verify", action="store_true", help="Skip SHA-256 and semantic checks.")
    return p


def build_add_expert_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge add-expert",
        description=(
            "Add-only insertion of one or more new experts into an existing CAST .hats v1.0 bundle "
            "without regenerating existing experts."
        ),
    )
    p.add_argument("base_hats", help="Existing CAST .hats v1.0 bundle to extend (left untouched).")
    p.add_argument(
        "--expert-file",
        default=None,
        help="Single expert source file (.npz, .hats, or .gguf) containing direction.<l> tensors.",
    )
    p.add_argument(
        "--name",
        default=None,
        help="Name for the inserted expert when using --expert-file (defaults to source expert/file stem).",
    )
    p.add_argument(
        "--source-expert",
        default=None,
        help="Optional expert name or 0-based index to extract when --expert-file is a multi-expert .hats/.gguf.",
    )
    p.add_argument(
        "--expert",
        action="append",
        default=[],
        help="Batch add-only expert spec as NAME=PATH or PATH (.npz/.hats/.gguf). Repeatable.",
    )
    p.add_argument(
        "--target-cos",
        default=None,
        help="Optional expert target cosine scalar (e.g. '0.18') or comma-separated per-layer values.",
    )
    p.add_argument(
        "--bind-route",
        default=None,
        help="Optional existing route name in base_hats whose phase slots should bind to the new expert (single expert mode).",
    )
    p.add_argument(
        "--route-name",
        default=None,
        help="Optional new route name to append (mutually exclusive with --bind-route; requires router weight).",
    )
    p.add_argument(
        "--phases",
        default="all",
        help="Active phases when using --bind-route or --route-name: 'all' or CSV of early,think_late,output (default: all).",
    )
    p.add_argument(
        "--router-weight",
        default=None,
        help="Optional .npy file containing the new route's router weight vector when using --route-name.",
    )
    p.add_argument(
        "--router-bias",
        type=float,
        default=None,
        help="Optional scalar router bias when using --route-name (default: 0.0 or router.bias from .npz).",
    )
    p.add_argument(
        "--ttc-n",
        type=int,
        default=1,
        help="TTC branch count appended to ttc_route_n when using --route-name (default: 1).",
    )
    p.add_argument(
        "--match-layer-norms",
        action="store_true",
        help="Rescale each layer's inserted direction to match the base bundle's per-layer step norm.",
    )
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output .hats path or directory (defaults to bumped sibling <stem>-v<N+1>.hats).",
    )
    p.add_argument(
        "--version",
        "--artifact-version",
        dest="artifact_version",
        type=int,
        default=None,
        help="Explicit monotonic artifact version N >= 1 (default: base version + 1).",
    )
    p.add_argument("--semver", dest="artifact_semver", default=None, help="Optional updated semantic version string.")
    p.add_argument("--no-verify", action="store_true", help="Skip round-trip verification after writing.")
    return p


def _parse_target_cos_arg(val: Optional[str]) -> Optional[float | List[float]]:
    if val is None:
        return None
    parts = [p.strip() for p in val.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid --target-cos value: {val!r}")
    nums = [float(p) for p in parts]
    return nums[0] if len(nums) == 1 else nums


def build_pack_omni_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge pack-omni",
        description="Zero-re-quant streaming pack of weights + optional tokenizer/drafter/.hats into a versioned .omni v1.0 file.",
    )
    p.add_argument("--weights", default=None, help="Primary model weights file (e.g. .rad container or raw blob).")
    p.add_argument("--tokenizer", default=None, help="Optional standalone tokenizer file.")
    p.add_argument("--drafter", default=None, help="Optional speculative drafter file.")
    p.add_argument("--config", default=None, help="Optional model config / chat template JSON.")
    p.add_argument(
        "--hats",
        action="append",
        default=[],
        help="Embed a .hats bundle as NAME=PATH or PATH (profile name defaults to 'auto' or stem). Repeatable.",
    )
    p.add_argument("--default-hats", default=None, help="Default embedded HATS profile name.")
    p.add_argument("--model-id", default=None, help="Model identifier stored in .omni manifest.")
    p.add_argument("--arch-hint", default=None, help="Radiance architecture hint stored in .omni manifest.")
    p.add_argument("--version", "--artifact-version", dest="artifact_version", type=int, default=1, help="Monotonic artifact version N >= 1 (default: 1).")
    p.add_argument("--semver", dest="artifact_semver", default=None, help="Optional semantic version string.")
    p.add_argument("--hardware-json", default=None, help="Optional JSON file containing hardware requirements & profiles[].")
    p.add_argument("--align-weights-2m", action="store_true", help="Align primary WEIGHTS section to 2 MiB instead of 4 KiB.")
    p.add_argument("-o", "--out", required=True, help="Output .omni file path or directory.")
    p.add_argument("--no-verify", action="store_true", help="Skip post-pack verification.")
    return p


def build_omni_cvec_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge omni-cvec",
        description="Append-only O(MB) .hats control-vector management for .omni v1.0 containers.",
    )
    sub = p.add_subparsers(dest="action", required=True)

    p_add = sub.add_parser("add", help="Append a .hats bundle verbatim at EOF without rewriting weights.")
    p_add.add_argument("omni", help="Target .omni file.")
    p_add.add_argument("hats", help="Standalone .hats bundle to embed verbatim.")
    p_add.add_argument("--name", default="auto", help="Profile name inside .omni (default: 'auto').")
    p_add.add_argument("--default", dest="set_default", action="store_true", help="Mark added profile as default.")
    p_add.add_argument("-o", "--out", default=None, help="Optional separate output path (leaves source untouched).")
    p_add.add_argument("--no-bump-filename", action="store_true", help="Keep original filename on in-place append.")
    p_add.add_argument("--semver", default=None, help="Optional updated semantic version.")

    p_list = sub.add_parser("list", help="List embedded .hats profiles inside an .omni file.")
    p_list.add_argument("omni", help="Path to .omni file.")

    p_ext = sub.add_parser("extract", help="Slice an embedded .hats profile byte-for-byte back to disk.")
    p_ext.add_argument("omni", help="Path to .omni file.")
    p_ext.add_argument("profile", nargs="?", default=None, help="Profile name (defaults to active default HATS).")
    p_ext.add_argument("-o", "--out", default=None, help="Output .hats path or directory.")

    p_def = sub.add_parser("set-default", help="Switch the default embedded .hats profile (append-only).")
    p_def.add_argument("omni", help="Path to .omni file.")
    p_def.add_argument("profile", help="Existing HATS profile name.")
    p_def.add_argument("-o", "--out", default=None, help="Optional separate output path.")
    p_def.add_argument("--no-bump-filename", action="store_true", help="Keep original filename on in-place update.")

    p_ver = sub.add_parser("verify", help="Verify .omni header, Merkle footer, sections, and embedded .hats.")
    p_ver.add_argument("omni", help="Path to .omni file.")
    p_ver.add_argument("--fast", action="store_true", help="Skip streaming SHA-256 over WEIGHTS section.")
    p_ver.add_argument("--check-filename-version", action="store_true", help="Fail if -v<N> filename != embedded version.")

    p_ins = sub.add_parser("inspect", help="Inspect .omni header, sections, hardware profiles, and history.")
    p_ins.add_argument("omni", help="Path to .omni file.")
    return p


def build_plan_quants_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hats-forge plan-quants",
        description="Plan 16GB/24GB/32GB/48GB/64GB VRAM-tier Radiance IQR quants with guaranteed KV headroom & System RAM profiles.",
    )
    p.add_argument("--model", default=None, help="Local model directory or config.json path.")
    p.add_argument("--model-id", default=None, help="Model identifier/stem override.")
    p.add_argument("--params-b", type=float, default=None, help="Total parameters in billions (inferred if --model config given).")
    p.add_argument("--active-params-b", type=float, default=None, help="Active parameters in billions for MoE models.")
    p.add_argument("--moe", action="store_true", help="Treat model as sparse MoE (enables expert_tiered spillover profiles).")
    p.add_argument("--num-layers", type=int, default=40)
    p.add_argument("--hidden-size", type=int, default=4096)
    p.add_argument("--num-kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--drafter-gb", type=float, default=0.0, help="Optional speculative drafter weight size in GiB.")
    p.add_argument("--tiers", default="16,24,32,48,64", help="Comma-separated VRAM tiers in GB (default: 16,24,32,48,64).")
    p.add_argument("--context", type=int, default=16384, help="Guaranteed context length in tokens (default: 16384).")
    p.add_argument("--kv-dtype", default="q8", choices=["fp16", "bf16", "f16", "q8", "fp8", "int8", "q4"], help="KV cache precision (default: q8).")
    p.add_argument("--concurrency", type=int, default=1, help="Concurrent KV slots reserved (default: 1).")
    p.add_argument("--version", "--artifact-version", dest="artifact_version", type=int, default=1, help="Artifact version N for generated filenames.")
    p.add_argument("--no-expert-tiered", action="store_true", help="Disable MoE expert_tiered spillover profiles.")
    p.add_argument("--markdown", action="store_true", help="Print ready-to-paste Markdown Supported Hardware Configurations table.")
    p.add_argument("--write-recipes-dir", default=None, help="Optional directory to write .recipe files for every feasible tier.")
    return p


def _parse_hats_kv_args(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for idx, spec in enumerate(items):
        if "=" in spec:
            name, path_str = spec.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
        else:
            path_str = spec.strip()
            name = "auto" if (idx == 0 and "auto" not in out) else Path(path_str).stem
        if not name or not path_str:
            raise ValueError(f"Invalid --hats specification {spec!r}; expected NAME=PATH or PATH")
        out[name] = path_str
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    subcmd = arg_list[0] if arg_list else ""

    if subcmd == "generate-data":
        from hats_forge.generate_data import GenerateDataConfig, generate_on_policy_dataset
        from hats_forge.model_inspector import inspect_model

        sub_argv = arg_list[1:]
        gparser = build_generate_data_parser()
        gargs = gparser.parse_args(sub_argv)
        heartbeat_env = os.environ.get("HATS_FORGE_HEARTBEAT_FILE")
        heartbeat_path = Path(heartbeat_env) if heartbeat_env else None
        progress_cb = (lambda: _touch_heartbeat(heartbeat_path)) if heartbeat_path else None

        gcfg = GenerateDataConfig(
            model=gargs.model,
            out_yaml=gargs.out_yaml,
            base_routes=gargs.base_routes,
            samples_per_prompt=int(gargs.samples_per_prompt),
            max_new_tokens=int(gargs.max_new_tokens),
            length_tolerance=float(gargs.length_tolerance),
            temperature=float(gargs.temperature),
            include_think_brevity=not bool(gargs.no_think_brevity),
            seed=int(gargs.seed),
        )
        mdl, tok = None, None
        with _HeartbeatPumper(heartbeat_path):
            if not gargs.offline_seed_only:
                tmp_cfg = ForgeConfig(
                    model=gargs.model,
                    out_dir=str(Path(gargs.out_yaml).parent),
                    trust_remote_code=bool(gargs.trust_remote_code),
                    revision=gargs.revision,
                    dtype=gargs.dtype,
                    load_in_4bit=bool(gargs.load_in_4bit),
                )
                prof = inspect_model(
                    gargs.model,
                    trust_remote_code=bool(gargs.trust_remote_code),
                    revision=gargs.revision,
                )
                mdl, tok = _load_hf_model_and_tokenizer(tmp_cfg, prof, heartbeat_path=heartbeat_path)
            out_path = generate_on_policy_dataset(gcfg, model=mdl, tokenizer=tok, progress_cb=progress_cb)
        print(json.dumps({"status": "ok", "out_yaml": str(out_path)}, indent=2))
        return 0

    if subcmd == "pack-hats":
        pargs = build_pack_hats_parser().parse_args(arg_list[1:])
        written = convert_gguf_json_to_hats(
            pargs.gguf,
            json_path=pargs.json_path,
            out_path=pargs.out,
            refusal_gguf_path=pargs.refusal_gguf,
            refusal_json_path=pargs.refusal_json,
            artifact_version=int(pargs.artifact_version),
            artifact_semver=pargs.artifact_semver,
            verify=not bool(pargs.no_verify),
        )
        info = inspect_hats(written, verify=not bool(pargs.no_verify))
        print(json.dumps({"status": "ok", "hats_path": str(written), "summary": info}, indent=2))
        return 0

    if subcmd == "inspect-hats":
        iargs = build_inspect_hats_parser().parse_args(arg_list[1:])
        info = inspect_hats(iargs.hats_file, verify=not bool(iargs.no_verify))
        print(json.dumps(info, indent=2))
        return 0

    if subcmd == "add-expert":
        import numpy as np

        aargs = build_add_expert_parser().parse_args(arg_list[1:])
        if aargs.expert_file and aargs.expert:
            raise ValueError("Specify either --expert-file (single) or --expert NAME=PATH (batch), not both")
        if not aargs.expert_file and not aargs.expert:
            raise ValueError("add-expert requires either --expert-file PATH or at least one --expert NAME=PATH")

        parsed_tcos = _parse_target_cos_arg(aargs.target_cos)
        specs = []
        if aargs.expert_file:
            rw_arr = np.load(aargs.router_weight, allow_pickle=False) if aargs.router_weight else None
            specs.append(
                load_expert_spec_from_file(
                    aargs.expert_file,
                    name=aargs.name,
                    source_expert=aargs.source_expert,
                    target_cos=parsed_tcos,
                    bind_route=aargs.bind_route,
                    route_name=aargs.route_name,
                    phases=aargs.phases,
                    router_weight=rw_arr,
                    router_bias=aargs.router_bias,
                    ttc_n=int(aargs.ttc_n),
                    match_layer_norms=bool(aargs.match_layer_norms),
                )
            )
        else:
            if aargs.bind_route or aargs.route_name or aargs.router_weight:
                raise ValueError(
                    "--bind-route, --route-name, and --router-weight apply only to single-expert --expert-file mode"
                )
            for item in aargs.expert:
                if "=" in item:
                    ename, epath = item.split("=", 1)
                    ename = ename.strip()
                    epath = epath.strip()
                    if not ename or not epath:
                        raise ValueError(f"Invalid --expert specification {item!r}; expected NAME=PATH")
                else:
                    ename = None
                    epath = item.strip()
                specs.append(
                    load_expert_spec_from_file(
                        epath,
                        name=ename,
                        source_expert=aargs.source_expert,
                        target_cos=parsed_tcos,
                        match_layer_norms=bool(aargs.match_layer_norms),
                    )
                )

        written = add_experts_to_hats(
            aargs.base_hats,
            specs,
            out_path=aargs.out,
            artifact_version=aargs.artifact_version,
            artifact_semver=aargs.artifact_semver,
            verify=not bool(aargs.no_verify),
        )
        info = inspect_hats(written, verify=not bool(aargs.no_verify))
        print(
            json.dumps(
                {
                    "status": "ok",
                    "hats_path": str(written),
                    "added_experts": [s.name for s in specs],
                    "summary": info,
                },
                indent=2,
            )
        )
        return 0

    if subcmd == "pack-omni":
        oargs = build_pack_omni_parser().parse_args(arg_list[1:])
        hats_map = _parse_hats_kv_args(oargs.hats)
        hw_obj = None
        if oargs.hardware_json:
            hw_obj = json.loads(Path(oargs.hardware_json).read_text(encoding="utf-8"))
        written = pack_omni(
            oargs.out,
            weights_path=oargs.weights,
            tokenizer_path=oargs.tokenizer,
            drafter_path=oargs.drafter,
            config_path=oargs.config,
            hats_bundles=hats_map or None,
            default_hats=oargs.default_hats,
            model_id=oargs.model_id,
            arch_hint=oargs.arch_hint,
            artifact_version=int(oargs.artifact_version),
            artifact_semver=oargs.artifact_semver,
            hardware=hw_obj,
            align_weights_2m=bool(oargs.align_weights_2m),
            verify=not bool(oargs.no_verify),
        )
        info = inspect_omni(written, verify_fast=True)
        print(json.dumps({"status": "ok", "omni_path": str(written), "summary": info}, indent=2))
        return 0

    if subcmd == "omni-cvec":
        cargs = build_omni_cvec_parser().parse_args(arg_list[1:])
        if cargs.action == "add":
            res_path = omni_add_hats(
                cargs.omni,
                cargs.hats,
                profile_name=cargs.name,
                set_default=bool(cargs.set_default),
                out_path=cargs.out,
                bump_filename=not bool(cargs.no_bump_filename),
                artifact_semver=cargs.semver,
                verify=True,
            )
            print(json.dumps({"status": "ok", "omni_path": str(res_path), "summary": inspect_omni(res_path)}, indent=2))
            return 0
        if cargs.action == "list":
            print(json.dumps({"status": "ok", "profiles": omni_list_hats(cargs.omni)}, indent=2))
            return 0
        if cargs.action == "extract":
            ext_path = omni_extract_hats(cargs.omni, cargs.profile, out_path=cargs.out, verify=True)
            print(json.dumps({"status": "ok", "hats_path": str(ext_path), "summary": inspect_hats(ext_path)}, indent=2))
            return 0
        if cargs.action == "set-default":
            res_path = omni_set_default_hats(
                cargs.omni,
                cargs.profile,
                out_path=cargs.out,
                bump_filename=not bool(cargs.no_bump_filename),
                verify=True,
            )
            print(json.dumps({"status": "ok", "omni_path": str(res_path), "summary": inspect_omni(res_path)}, indent=2))
            return 0
        if cargs.action == "verify":
            res = verify_omni(
                cargs.omni,
                verify_weights=not bool(cargs.fast),
                verify_hats_sections=True,
                check_filename_version=bool(cargs.check_filename_version),
            )
            print(json.dumps({"status": "ok", "verification": res}, indent=2))
            return 0
        if cargs.action == "inspect":
            print(json.dumps(inspect_omni(cargs.omni), indent=2))
            return 0

    if subcmd == "plan-quants":
        qargs = build_plan_quants_parser().parse_args(arg_list[1:])
        tiers = [int(x.strip()) for x in qargs.tiers.split(",") if x.strip()] or list(DEFAULT_VRAM_TIERS_GB)
        if qargs.model is not None:
            spec = model_spec_from_config(
                qargs.model,
                model_id=qargs.model_id,
                total_params_b=qargs.params_b,
                active_params_b=qargs.active_params_b,
                drafter_gb=float(qargs.drafter_gb),
            )
        else:
            if qargs.params_b is None:
                raise ValueError("plan-quants requires either --model <config_dir> or --params-b <billions>")
            spec = ModelMemorySpec(
                model_id=qargs.model_id or f"model-{qargs.params_b:g}b",
                total_params_b=float(qargs.params_b),
                active_params_b=qargs.active_params_b,
                is_moe=bool(qargs.moe or (qargs.active_params_b is not None and qargs.active_params_b < qargs.params_b)),
                num_layers=int(qargs.num_layers),
                hidden_size=int(qargs.hidden_size),
                num_kv_heads=int(qargs.num_kv_heads),
                head_dim=int(qargs.head_dim),
                drafter_gb=float(qargs.drafter_gb),
            )
        plan = plan_quant_tiers(
            spec,
            tiers_gb=tiers,
            context_tokens=int(qargs.context),
            kv_dtype=qargs.kv_dtype,
            batch_concurrency=int(qargs.concurrency),
            artifact_version=int(qargs.artifact_version),
            allow_expert_tiered=not bool(qargs.no_expert_tiered),
        )
        if qargs.write_recipes_dir:
            rdir = Path(qargs.write_recipes_dir)
            rdir.mkdir(parents=True, exist_ok=True)
            for row in plan["feasible_tiers"]:
                rpath = rdir / (Path(row["filename"]).stem + ".recipe")
                rpath.write_text(row["recipe"], encoding="utf-8")
        if qargs.markdown:
            print(plan["markdown_table"])
        else:
            print(json.dumps(plan, indent=2))
        return 0

    parser = build_arg_parser()
    args = parser.parse_args(arg_list)
    ood_whiten_arg = "off" if args.no_ood_whiten else args.ood_whiten

    cfg = ForgeConfig(
        model=args.model,
        out_dir=args.out_dir,
        method=args.method,
        routes=args.routes,
        router_layer=args.router_layer,
        steer_layers=args.steer_layers,
        hc_streams=args.hc_streams,
        layout=args.layout,
        strict_code000=bool(args.strict_code000),
        arch_hint=args.arch_hint,
        trust_remote_code=bool(args.trust_remote_code),
        revision=args.revision,
        enable_think_exit=args.enable_think_exit,
        enable_thinking=args.enable_thinking,
        ttc_route_n=args.ttc_route_n,
        dtype=args.dtype,
        load_in_4bit=bool(args.load_in_4bit),
        router_mode=args.router_mode,
        ood_whiten=ood_whiten_arg,
        embed_auto_refusal=bool(args.embed_auto_refusal),
        emit_auto_refusal=bool(args.emit_auto_refusal),
        prefill_suffix_k=int(args.prefill_suffix_k),
        winsor_q=float(args.winsor_q),
        use_pca=bool(args.use_pca),
        bipo_epochs=int(args.bipo_epochs),
        bipo_lr=float(args.bipo_lr),
        bipo_beta=float(args.bipo_beta),
        bipo_kl_weight=float(args.bipo_kl_weight),
        bipo_micro_batch_size=int(args.bipo_micro_batch_size),
        v_norm_cap_ratio=float(args.v_norm_cap_ratio),
        max_length=int(args.max_length),
        seed=int(args.seed),
        dry_run=bool(args.dry_run),
        verify=bool(args.verify),
        skip_eval=bool(args.skip_eval),
        eval_report_only=bool(args.eval_report_only),
        eval_max_neutral_kl=float(args.eval_max_neutral_kl),
        stem=args.stem,
        artifact_version=int(args.artifact_version),
        artifact_semver=args.artifact_semver,
        output_format=args.output_format,
    )
    summary = run_forge(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
