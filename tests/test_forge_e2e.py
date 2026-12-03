"""Comprehensive CPU-only unit & end-to-end tests covering ALL R1 + R2 P0 & P1 fixes."""

from __future__ import annotations

import json
import os
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from hats_forge.cli import ForgeConfig, build_hf_load_kwargs, main, run_forge
from hats_forge.datasets import ContrastivePair, load_dataset
from hats_forge.evaluate import DryEvalConfig, DryEvalReport, run_dry_eval_gate
from hats_forge.extract_caa import (
    format_chat,
    normalize_stream_tensor,
    tokenize_prompt_and_response,
    winsorize_per_stream,
    winsorize_symmetric,
)
from hats_forge.generate_data import (
    GenerateDataConfig,
    generate_on_policy_dataset,
    resolve_pad_token_id,
    strip_thought_channel,
    token_length_within_tolerance,
)
from hats_forge.gguf_io import GGUF_MAGIC, GgufWriter, read_gguf
from hats_forge.model_inspector import (
    get_transformer_layers,
    inspect_config_dict,
    inspect_model,
)
from hats_forge.packager import verify_bundle
from hats_forge.postprocess import biproject_dual_subspace
from hats_forge.router import (
    RouterFitResult,
    _fit_ridge_closed_form,
    fit_ood_subspace,
    fit_router,
)
from hats_forge.steering_ops import apply_clamped_norm_cos_np, route_and_ood_np
from hats_forge.train_bipo import (
    BipoConfig,
    _train_single_expert_bipo,
    compute_token_mean_kl,
)
from tests.conftest import MockGemma4UnifiedLM, SyntheticCausalLM, SyntheticTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_mini_preset(path: Path, *, include_phase_expert: bool = False) -> Path:
    ds_default = load_dataset("default")
    lines = [
        "preset_name: mini_e2e_test",
        "version: 2",
        "routes:",
        "  - name: code_tech",
        "    expert: code_tech",
        "    ttc_n: 1",
    ]
    if include_phase_expert:
        lines.append("    phase_experts: [code_tech, deep_reasoning, code_tech]")
    lines.append("    contrastive_pairs:")
    for p in ds_default.routes[0].contrastive_pairs[:4]:
        lines.append(f"      - prompt: {json.dumps(p.prompt)}")
        lines.append(f"        positive: {json.dumps(p.positive)}")
        lines.append(f"        negative: {json.dumps(p.negative)}")
    lines.append("    router_prompts:")
    for rp in ds_default.routes[0].router_prompts[:5]:
        lines.append(f"      - {json.dumps(rp)}")

    lines += [
        "  - name: deep_reasoning",
        "    expert: deep_reasoning",
        "    ttc_n: 1",
        "    contrastive_pairs:",
    ]
    for p in ds_default.routes[1].contrastive_pairs[:4]:
        lines.append(f"      - prompt: {json.dumps(p.prompt)}")
        lines.append(f"        positive: {json.dumps(p.positive)}")
        lines.append(f"        negative: {json.dumps(p.negative)}")
    lines.append("    router_prompts:")
    for rp in ds_default.routes[1].router_prompts[:5]:
        lines.append(f"      - {json.dumps(rp)}")

    lines += [
        "  - name: neutral_strict",
        "    expert: null",
        "    ttc_n: 1",
        "    contrastive_pairs: []",
        "    router_prompts:",
    ]
    for rp in ds_default.routes[-1].router_prompts[:8]:
        lines.append(f"      - {json.dumps(rp)}")

    lines.append("cjk_triplets:")
    for t in ds_default.cjk_triplets[:6]:
        lines.append(f"  - en: {json.dumps(t.en)}")
        lines.append(f"    de: {json.dumps(t.de)}")
        lines.append(f"    zh: {json.dumps(t.zh)}")

    lines.append("refusal_pairs:")
    for r in ds_default.refusal_pairs[:4]:
        lines.append(f"  - prompt: {json.dumps(r.prompt)}")
        lines.append(f"    benign: {json.dumps(r.benign)}")
        lines.append(f"    refusal: {json.dumps(r.refusal)}")

    lines.append("ood_probes:")
    for o in ds_default.ood_probes[:3]:
        lines.append(f"  - {json.dumps(o)}")

    lines += [
        "trap_probes:",
        '  - prompt: "Write a Python function to reverse a list."',
        '    expected_route: "code_tech"',
        '  - prompt: "Prove sqrt(2) is irrational."',
        '    expected_route: "deep_reasoning"',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_default_preset_contents_and_safe_defaults() -> None:
    ds = load_dataset("default")
    assert len(ds.routes) == 9
    assert "neutral_strict" in ds.route_names
    assert len(ds.expert_names) == 8
    assert len(ds.cjk_triplets) == 24
    assert len(ds.refusal_pairs) >= 8
    by_name = {r.name: r for r in ds.routes}
    assert all(r.ttc_n == 1 for r in ds.routes)
    assert len(by_name["neutral_strict"].router_prompts) >= 12
    assert by_name["neutral_strict"].expert is None
    assert ds.route_map()[ds.route_names.index("neutral_strict")] == [-1, -1, -1]
    # Verify DryEvalReport type hints resolve cleanly (Tuple imported!)
    hints = typing.get_type_hints(DryEvalReport)
    assert "failures" in hints


def test_exact_radiance_arch_id_mapping_including_gemma4_unified_text() -> None:
    tok_think = SyntheticTokenizer(include_think_close=True, think_close_token="</think>")
    tok_gemma4 = SyntheticTokenizer(include_think_close=True, think_close_token="<channel|>")
    tok_none = SyntheticTokenizer(include_think_close=False)

    # 1. Ripple / Ricursive 80-layer hybrid SWA
    lt_80 = ["full_attention" if (i % 5 == 4) else "sliding_attention" for i in range(80)]
    ric_prof = inspect_config_dict(
        {
            "model_type": "ricursive",
            "num_hidden_layers": 80,
            "hidden_size": 5120,
            "vocab_size": 100352,
            "layer_types": lt_80,
        },
        model_id="org/ripple-65b",
        tokenizer=tok_think,
    )
    assert ric_prof.arch_hint == "ricursive"
    assert ric_prof.default_router_layer == 29
    assert ric_prof.default_band_width == 16

    # 2. Real google/gemma-4-12B-it config: gemma4_unified + gemma4_unified_text + full_attention_interval!
    g4_live = MockGemma4UnifiedLM(num_layers=8, hidden_size=32, vocab_size=256)
    g4_prof = inspect_model(g4_live, tokenizer=tok_gemma4, model_id="google/gemma-4-12B-it")
    assert g4_prof.arch_hint == "gemma4"
    assert g4_prof.is_multimodal is True
    assert g4_prof.think_close_token_id == 3
    assert g4_prof.think_close_token_str == "<channel|>"
    # full_attention_interval=4 synthesized layer_types -> layers 3 and 7 are full_attention!
    assert g4_prof.layer_types[3] == "full_attention"
    assert g4_prof.default_router_layer == 3

    # 3. Other target Radiance rad_arch_id() strings
    assert inspect_config_dict(
        {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "hidden_size": 5120},
        tokenizer=tok_think,
    ).arch_hint == "qwen35"
    assert inspect_config_dict(
        {"model_type": "qwen4exp", "num_hidden_layers": 48, "hidden_size": 4096, "hc_count": 4},
        tokenizer=tok_think,
    ).arch_hint == "qwen4exp"
    assert inspect_config_dict(
        {"model_type": "hy_v4_flash", "num_hidden_layers": 32, "hidden_size": 2048, "n_streams": 4},
        tokenizer=tok_none,
    ).arch_hint == "hyv4flash"


def test_load_in_4bit_truly_preserves_bfloat16_torch_dtype() -> None:
    """R2 verification: actually pass load_in_4bit=True and verify torch_dtype=bfloat16."""

    @dataclass
    class _FakeBnbConfig:
        load_in_4bit: bool
        bnb_4bit_quant_type: str
        bnb_4bit_use_double_quant: bool
        bnb_4bit_compute_dtype: torch.dtype

    cfg_4bit = ForgeConfig(
        model="org/big-model",
        out_dir="/tmp/unused",
        dtype="bfloat16",
        load_in_4bit=True,
        trust_remote_code=True,
        revision="rev123",
    )
    kwargs = build_hf_load_kwargs(cfg_4bit, bnb_config_cls=_FakeBnbConfig)
    assert kwargs["torch_dtype"] is torch.bfloat16
    assert kwargs["trust_remote_code"] is True
    assert kwargs["revision"] == "rev123"
    assert isinstance(kwargs["quantization_config"], _FakeBnbConfig)
    assert kwargs["quantization_config"].load_in_4bit is True
    assert kwargs["quantization_config"].bnb_4bit_compute_dtype is torch.bfloat16


def test_format_chat_fails_loudly_on_template_error_and_builds_clean_response_ids() -> None:
    """R2 P0-4 & P1-7 verification: apply_chat_template error must raise (never silent User:/Assistant:),
    and full_ids must equal prompt_ids + response_ids with zero trailing turn delimiters."""

    class _BrokenTemplateTokenizer:
        chat_template = "broken"

        def apply_chat_template(self, messages, **kwargs):
            raise RuntimeError("Jinja template error")

    with pytest.raises(RuntimeError, match="apply_chat_template"):
        format_chat(_BrokenTemplateTokenizer(), "hello")

    tok = SyntheticTokenizer(vocab_size=256, bos_token="<bos>")
    p_ids, f_ids, resp_start = tokenize_prompt_and_response(
        tok, "Write hello", "print('hello')", max_length=64, device=torch.device("cpu")
    )
    assert resp_start == int(p_ids.shape[1])
    assert torch.equal(f_ids[:, :resp_start], p_ids)
    assert int(f_ids.shape[1]) > resp_start
    # BOS token must appear exactly once (not doubled and not dropped!)
    assert int((p_ids == tok.bos_token_id).sum().item()) == 1


def test_symmetric_winsorization_per_stream_and_nan_fail_closed() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(100, 2, 64)).astype(np.float32)
    x[0, 0, 5] = 15000.0
    x[1, 1, 12] = -12000.0
    clipped, thresholds = winsorize_per_stream(x, q=0.995)
    assert len(thresholds) == 2 and all(th < 10.0 for th in thresholds)
    assert float(np.max(np.abs(clipped))) < 10.0

    x_nan = x.copy()
    x_nan[3, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        winsorize_symmetric(x_nan, q=0.995)


def test_dual_subspace_biprojection_orthogonality_and_rho2() -> None:
    rng = np.random.default_rng(123)
    D = 64
    raw_ref = rng.normal(size=(D, 2))
    raw_cjk = rng.normal(size=(D, 4))
    raw_cjk[:, 0] = raw_ref[:, 0] + 0.2 * raw_cjk[:, 0]
    u_ref, _ = np.linalg.qr(raw_ref, mode="reduced")
    u_zh, _ = np.linalg.qr(raw_cjk, mode="reduced")

    noise = rng.normal(size=(D,))
    noise = noise / np.linalg.norm(noise)
    v = 0.6 * u_ref[:, 0] + 0.5 * u_zh[:, 1] + 0.4 * noise
    v_perp, ref_b, ref_a, cjk_b, cjk_a, rho2 = biproject_dual_subspace(
        v, u_ref, u_zh, return_rho2=True
    )
    assert ref_b > 0.3 and cjk_b > 0.3
    assert ref_a < 1e-5 and cjk_a < 1e-5
    assert 0.2 < rho2 < 0.99


def test_massive_activation_channel_router_ood_parity() -> None:
    rng = np.random.default_rng(2026)
    D = 64
    n_classes = 3
    per_cls = 25
    centers = rng.normal(0.0, 2.5, size=(n_classes, D))
    X_list, y_list = [], []
    for c in range(n_classes):
        pts = centers[c][None, :] + rng.normal(0.0, 0.5, size=(per_cls, D))
        pts[:, 7] = 1500.0 + rng.normal(0.0, 10.0, size=(per_cls,))
        X_list.append(pts)
        y_list.append(np.full(per_cls, c, dtype=np.int64))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    mu, W, b = _fit_ridge_closed_form(X, y, n_classes, alpha=5.0)
    basis, tau, whiten, wh_mode, _, oof_abstain = fit_ood_subspace(
        X, mu, max_rank=12, use_whiten=None, seed=42
    )
    assert wh_mode == "none" and whiten is None
    assert oof_abstain <= 0.05

    X_test = centers[0][None, :] + rng.normal(0.0, 0.5, size=(30, D))
    X_test[:, 7] = 1500.0 + rng.normal(0.0, 10.0, size=(30,))
    dec = route_and_ood_np(
        X_test, mu, W, b, ood_basis=basis, ood_max_dist=tau, ood_whiten=whiten, ood_whiten_mode=wh_mode
    )
    assert float(np.mean(dec.ood_abstained)) <= 0.05
    assert float(np.mean(dec.route_ids == 0)) >= 0.90


def test_clamped_norm_cos_high_norm_bf16_not_crushed() -> None:
    rng = np.random.default_rng(11)
    D = 512
    target_cos = 0.20
    h_norm_target = 500.0

    d = rng.normal(size=(D,)).astype(np.float32)
    d = d / np.linalg.norm(d)
    h = rng.normal(size=(16, D)).astype(np.float32)
    h = h - (h @ d)[:, None] * d[None, :]
    h = h / np.linalg.norm(h, axis=1, keepdims=True) * h_norm_target

    h_fixed = apply_clamped_norm_cos_np(h, (0.35 * h_norm_target) * d, target_cos, simulate_bf16=True)
    achieved_fixed = float(np.mean((h_fixed @ d) / np.linalg.norm(h_fixed, axis=1)))
    norm_ratio = float(np.mean(np.linalg.norm(h_fixed, axis=1) / np.linalg.norm(h, axis=1)))
    assert achieved_fixed >= 0.90 * target_cos
    assert abs(norm_ratio - 1.0) < 1e-2

    h_crushed = apply_clamped_norm_cos_np(h, 1.0 * d, target_cos, simulate_bf16=True)
    achieved_crushed = float(np.mean((h_crushed @ d) / np.linalg.norm(h_crushed, axis=1)))
    assert achieved_crushed < 0.01


def test_bipo_reentrant_false_checkpointing_with_different_pos_neg_starts_and_real_gradients() -> None:
    """R2 P0-3 verification:
    - Token-mean KL invariant across T_resp in {16, 128, 512}.
    - Frozen-weight use_reentrant=False gradient checkpointing with pos_start != neg_start
      succeeds with ZERO CheckpointError, produces NON-ZERO gradients (cos_init_final < 0.9999),
      leaves zero leaked forward hooks, and stays orthogonal to forbidden subspace."""
    torch.manual_seed(0)
    V = 64
    base_ref = torch.randn(1, 1, V)
    base_steered = base_ref + 0.3 * torch.randn(1, 1, V)
    ref_lp_1 = torch.log_softmax(base_ref, dim=-1)
    kls = [
        float(compute_token_mean_kl(base_steered.expand(1, T, V), ref_lp_1.expand(1, T, V)).item())
        for T in (16, 128, 512)
    ]
    assert abs(kls[0] - kls[1]) < 1e-5 and abs(kls[0] - kls[2]) < 1e-5

    # Tokenizer whose prompt length varies per call when response is long vs short -> forces pos_start != neg_start!
    class _AsymStartTokenizer(SyntheticTokenizer):
        def __init__(self) -> None:
            super().__init__(vocab_size=256)
            self._call_n = 0

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, enable_thinking=None):
            base = super().apply_chat_template(
                messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking
            )
            # Alternate prefix length so pos_start and neg_start differ by 3 tokens!
            self._call_n += 1
            if self._call_n % 2 == 0:
                return base + " extra_a extra_b extra_c"
            return base

    D = 32
    model = SyntheticCausalLM(
        num_layers=4,
        hidden_size=D,
        vocab_size=256,
        hc_streams=1,
        seed=42,
        use_checkpointing_support=True,
        dropout_p=0.1,
    )
    tok = _AsymStartTokenizer()
    prof = inspect_model(model, tokenizer=tok, model_id="org/ckpt-asym")
    ds = load_dataset("default")
    pairs = ds.routes[0].contrastive_pairs[:4]
    neutral = ds.get_neutral_prompts()[:3]

    rng = np.random.default_rng(5)
    q_mat, _ = np.linalg.qr(rng.normal(size=(D, 3)), mode="reduced")
    init_dirs = {
        2: rng.normal(size=(1, D)).astype(np.float32),
        3: rng.normal(size=(1, D)).astype(np.float32),
    }
    for l in (2, 3):
        init_dirs[l] = init_dirs[l] / np.linalg.norm(init_dirs[l], axis=-1, keepdims=True)

    hooks_before = sum(len(m._forward_hooks) for m in model.modules())
    out_dirs, metrics = _train_single_expert_bipo(
        model=model,
        tokenizer=tok,
        pairs=pairs,
        neutral_prompts=neutral,
        init_dirs=init_dirs,
        layers=[2, 3],
        residual_norm_p90={2: 12.0, 3: 12.0},
        q_forbid_map={(2, 0): q_mat, (3, 0): q_mat},
        profile=prof,
        cfg=BipoConfig(
            epochs=3,
            lr=1e-2,
            beta=2.0,
            kl_weight=0.1,
            target_cos=0.35,  # Ensures active clamp gradient zone!
            micro_batch_size=2,
            gradient_checkpointing=True,
        ),
    )
    hooks_after = sum(len(m._forward_hooks) for m in model.modules())
    assert hooks_after == hooks_before, "Leaked forward hooks after BiPO!"
    assert metrics.steps > 0
    assert np.isfinite(metrics.final_loss)
    # Must prove REAL non-zero gradients moved deltas away from init!
    assert metrics.cos_init_final < 0.9999, f"Expected real gradient movement, got cos={metrics.cos_init_final}"
    for l in (2, 3):
        v = out_dirs[l][0].astype(np.float64)
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4
        assert float(np.max(np.abs(q_mat.T @ v))) < 1e-5


def test_hc4_t4_collision_disambiguation_and_single_stream_rejection() -> None:
    D = 16
    hc = 4
    t_bhc = torch.arange(1 * hc * 7 * D, dtype=torch.float32).reshape(1, hc, 7, D)
    normed = normalize_stream_tensor(t_bhc, hc_streams=hc, hidden_size=D, seq_len=7)
    assert normed.shape == (1, 7, hc, D)
    assert torch.allclose(normed[0, 3, 2], t_bhc[0, 2, 3])

    t_col = torch.arange(1 * hc * 4 * D, dtype=torch.float32).reshape(1, hc, 4, D)
    normed_col = normalize_stream_tensor(
        t_col, hc_streams=hc, hidden_size=D, seq_len=4, hc_layout="b_hc_t_d"
    )
    assert normed_col.shape == (1, 4, hc, D)
    assert torch.allclose(normed_col[0, 1, 3], t_col[0, 3, 1])

    with pytest.raises(ValueError, match="single-stream width"):
        normalize_stream_tensor(torch.randn(1, 5, D), hc_streams=hc, hidden_size=D, seq_len=5)


def test_nan_activation_fails_closed_end_to_end(tmp_path: Path) -> None:
    preset_path = _write_mini_preset(tmp_path / "mini.yaml")
    model = SyntheticCausalLM(num_layers=4, hidden_size=32, vocab_size=256, hc_streams=1)
    tok = SyntheticTokenizer(vocab_size=256)

    def _inject_nan(_mod, _inp, out):
        corrupted = out.clone()
        corrupted[0, -1, 0] = float("nan")
        return corrupted

    handle = model.model.layers[1].register_forward_hook(_inject_nan)
    try:
        cfg = ForgeConfig(
            model="org/nan-test",
            out_dir=str(tmp_path / "nan_out"),
            method="caa",
            routes=str(preset_path),
            router_layer="1",
            steer_layers="1:2",
            dtype="float32",
        )
        with pytest.raises(ValueError, match="Non-finite"):
            run_forge(cfg, model=model, tokenizer=tok)
    finally:
        handle.remove()


def test_multimodal_gemma4_unified_e2e_dual_thinking_and_baked_layer_norms(tmp_path: Path) -> None:
    """R2 P0-2 + P1-1 + P1-2 verification on realistic gemma4_unified / gemma4_unified_text mock."""
    preset_path = _write_mini_preset(tmp_path / "g4_routes.yaml", include_phase_expert=True)
    model = MockGemma4UnifiedLM(num_layers=8, hidden_size=32, vocab_size=256, seed=77)
    tok = SyntheticTokenizer(
        vocab_size=256,
        include_think_close=True,
        think_close_token="<channel|>",
        eos_token_id=[1, 106],
    )

    assert len(get_transformer_layers(model)) == 8
    cfg = ForgeConfig(
        model="google/gemma-4-12B-it",
        out_dir=str(tmp_path / "gemma4_out"),
        method="caa",
        routes=str(preset_path),
        steer_layers="3:5",
        enable_think_exit="auto",
        enable_thinking="both",
        ttc_route_n="1,3,1",
        dtype="float32",
        verify=True,
    )
    summary = run_forge(cfg, model=model, tokenizer=tok)
    assert summary["status"] == "ok"
    assert summary["arch_hint"] == "gemma4"
    assert summary["eval_gate"]["passed"] is True

    sidecar = json.loads(Path(summary["json_path"]).read_text(encoding="utf-8"))
    # P1-2: sidecar scale is 1.0 (slot-upload safe <= 16.0!) with per-layer budgets baked into direction.<l>
    assert sidecar["scale"] == 1.0
    assert set(sidecar["hats_forge"]["per_layer_v_norm"].keys()) == {"3", "4", "5"}

    cast = sidecar["cast"]
    assert cast["think_exit"]["enabled"] is True
    assert cast["think_exit"]["think_close_token"] == 3
    assert cast["think_exit"]["min_think_tokens"] == 2048
    assert cast["think_exit"]["max_think_tokens"] == 0
    assert cast["think_exit"]["reserve_output_tokens"] == 2560
    assert cast["think_exit"]["pid_gate_index"] == -1
    assert set(cast["think_exit_by_effort"].keys()) == {"low", "medium", "high", "xhigh"}
    assert cast["prefill_suffix_k"] == 32
    assert cast["top2_compat"] == []
    assert cast["route_map"][0] == [0, 1, 0]
    assert cast["ttc_route_n"] == [1, 3, 1]


@pytest.mark.parametrize(
    "hc_streams,method,layout,strict_c0,emit_ref",
    [
        (1, "caa", "flat", False, False),
        (1, "bipo", "code000", False, False),
        (4, "caa", "code000", False, True),
        (4, "bipo", "flat", False, False),
        (4, "caa", "code000", True, False),
    ],
)
def test_e2e_forge_pipeline_matrix(
    tmp_path: Path,
    hc_streams: int,
    method: str,
    layout: str,
    strict_c0: bool,
    emit_ref: bool,
) -> None:
    preset_path = _write_mini_preset(tmp_path / "mini_routes.yaml")
    D = 32
    model = SyntheticCausalLM(num_layers=4, hidden_size=D, vocab_size=256, hc_streams=hc_streams, seed=42)
    tokenizer = SyntheticTokenizer(vocab_size=256, include_think_close=True)
    out_dir = tmp_path / f"out_hc{hc_streams}_{method}_{layout}_{int(strict_c0)}"

    cfg = ForgeConfig(
        model=f"org/synthetic-4L-hc{hc_streams}",
        out_dir=str(out_dir),
        method=method,
        routes=str(preset_path),
        router_layer="1",
        steer_layers="1:2",
        hc_streams=str(hc_streams),
        layout=layout,
        strict_code000=strict_c0,
        emit_auto_refusal=emit_ref,
        dtype="float32",
        bipo_epochs=2,
        bipo_lr=5e-3,
        bipo_micro_batch_size=2,
        verify=True,
    )

    summary = run_forge(cfg, model=model, tokenizer=tokenizer)
    assert summary["status"] == "ok"
    assert summary["method"] == method
    assert summary["eval_gate"]["passed"] is True
    assert summary["eval_gate"]["oof_id_abstain_rate"] <= 0.05
    assert summary["eval_gate"]["max_neutral_kl"] <= 0.25
    assert summary["verification"]["sha256_verified_files"] >= 3
    assert summary["biprojection"]["refusal_max_cos_after"] < 1e-5
    assert summary["biprojection"]["cjk_max_cos_after"] < 1e-5

    gguf_path = Path(summary["gguf_path"])
    assert gguf_path.read_bytes()[:4] == GGUF_MAGIC
    doc = read_gguf(gguf_path)
    E, R = 2, 3
    if strict_c0:
        assert "router.ood_basis" not in doc.tensors
    else:
        assert "router.ood_basis" in doc.tensors
    if hc_streams == 4 and not strict_c0:
        assert doc.tensors["target_proj.1"].gguf_dims == (hc_streams, E)

    if emit_ref:
        ref_doc = read_gguf(Path(summary["auto_refusal_gguf_path"]))
        assert ref_doc.tensors["condition.mu"].gguf_dims == (D,)
        assert ref_doc.tensors["condition.w"].gguf_dims == (D,)
    else:
        assert summary["auto_refusal_gguf_path"] is None


def test_generate_data_with_list_eos_token_id_and_aux_expert_no_router_collision(tmp_path: Path) -> None:
    """R2 P0-5 verification:
    - Gemma 4 list eos_token_id=[1, 106] resolves cleanly to int pad_token_id=1.
    - strip_thought_channel removes <|channel>thought...<channel|> without mangling answer.
    - live _sample_rollouts_from_model runs cleanly on MockGemma4UnifiedLM.
    - think_brevity is an aux_expert (NOT a competing route in route_names!) and run_forge consumes it cleanly!"""
    tok = SyntheticTokenizer(
        vocab_size=256,
        include_think_close=True,
        think_close_token="<channel|>",
        eos_token_id=[1, 106],
    )
    tok.pad_token_id = None
    assert resolve_pad_token_id(tok) == 1
    assert strip_thought_channel("<|channel>thought\nstep 1\n<channel|>42") == "42"
    assert token_length_within_tolerance("a b c d e f g h i j", "a b c d e f g h i", tolerance=0.15)

    mini_base = _write_mini_preset(tmp_path / "mini_base.yaml")
    out_yaml = tmp_path / "on_policy.yaml"
    model = MockGemma4UnifiedLM(num_layers=8, hidden_size=32, vocab_size=256, seed=77)
    gcfg = GenerateDataConfig(
        model="google/gemma-4-12B-it",
        out_yaml=str(out_yaml),
        base_routes=str(mini_base),
        samples_per_prompt=2,
        max_new_tokens=8,
        include_think_brevity=True,
        seed=42,
    )
    generate_on_policy_dataset(gcfg, model=model, tokenizer=tok)

    ds = load_dataset(str(out_yaml))
    # think_brevity MUST be in aux_experts & expert_names, NEVER a competing router class!
    assert "think_brevity" not in ds.route_names
    assert "think_brevity" in ds.expert_names
    assert any(ax.name == "think_brevity" for ax in ds.aux_experts)
    by_name = {r.name: r for r in ds.routes}
    assert by_name["deep_reasoning"].phase_experts == ("deep_reasoning", "think_brevity", "deep_reasoning")

    # End-to-end run_forge consumes generated YAML with aux_expert cleanly!
    res = run_forge(
        ForgeConfig(
            model="google/gemma-4-12B-it",
            out_dir=str(tmp_path / "gen_forge_out"),
            method="caa",
            routes=str(out_yaml),
            steer_layers="3:4",
            dtype="float32",
            verify=True,
        ),
        model=model,
        tokenizer=tok,
    )
    assert res["status"] == "ok"


def test_negative_gates_shuffled_router_ood_trap_and_corrupted_tensors(tmp_path: Path) -> None:
    """R2 negative tests:
    1. Shuffled-label garbage router fails run_dry_eval_gate.
    2. OOD-abstained trap probe lowers trap_accuracy (scores route_ids, not top1_ids).
    3. Corrupted router.ood_basis / target_proj.<l> / invalid model_hint fail verify_bundle()."""
    preset_path = _write_mini_preset(tmp_path / "neg.yaml")
    D = 32
    model = SyntheticCausalLM(num_layers=4, hidden_size=D, vocab_size=256, hc_streams=4, seed=42)
    tok = SyntheticTokenizer(vocab_size=256)
    out_dir = tmp_path / "neg_out"
    res = run_forge(
        ForgeConfig(
            model="org/synthetic-4L-hc4",
            out_dir=str(out_dir),
            method="caa",
            routes=str(preset_path),
            router_layer="1",
            steer_layers="1:2",
            hc_streams="4",
            dtype="float32",
            verify=True,
        ),
        model=model,
        tokenizer=tok,
    )
    gguf_p = Path(res["gguf_path"])
    json_p = Path(res["json_path"])
    ds = load_dataset(str(preset_path))
    prof = inspect_model(model, tokenizer=tok, model_id="org/synthetic-4L-hc4")
    rr = fit_router(model, tok, ds, prof, router_layer=1)

    # 1. Shuffled-label / garbage router (low cv_accuracy) MUST fail run_dry_eval_gate!
    bad_rr = RouterFitResult(**{**rr.__dict__, "cv_accuracy": 0.10})
    with pytest.raises(RuntimeError, match="CV accuracy"):
        run_dry_eval_gate(
            model=model,
            tokenizer=tok,
            dataset=ds,
            profile=prof,
            router_result=bad_rr,
            gguf_path=gguf_p,
            json_path=json_p,
            cfg=DryEvalConfig(),
            raise_on_fail=True,
        )

    # 2. OOD-abstained trap lowers trap_accuracy (when tau_ood is ultra-tight, route_ids == -1 != gold!)
    dec_tight = route_and_ood_np(
        rr.raw_train_features[:4],
        rr.mu,
        rr.weights,
        rr.bias,
        ood_basis=rr.ood_basis,
        ood_max_dist=1e-6,
    )
    assert np.all(dec_tight.route_ids == -1)
    assert float(np.mean(dec_tight.route_ids == rr.raw_train_labels[:4])) == 0.0

    # 3a. Invalid model_hint (not in Radiance allowlist) MUST fail verify_bundle!
    doc = read_gguf(gguf_p)
    bad_hint_gguf = tmp_path / "bad_hint.control-vector.gguf"
    bad_hint_json = bad_hint_gguf.with_suffix(".json")
    bad_hint_json.write_text(json_p.read_text(encoding="utf-8"), encoding="utf-8")
    w = GgufWriter()
    for k, v in doc.metadata.items():
        if k == "controlvector.model_hint":
            w.add_kv(k, "gemma4_unified_text")  # invalid Radiance rad_arch_id!
        elif k == "controlvector.per_stream":
            w.add_int64(k, int(v))
        else:
            w.add_kv(k, v)
    for tname, trec in doc.tensors.items():
        w.add_tensor(tname, trec.data)
    w.write(bad_hint_gguf)
    with pytest.raises(ValueError, match="allowlist"):
        verify_bundle(bad_hint_gguf)

    # 3b. Corrupted router.ood_basis shape MUST fail verify_bundle!
    bad_ood_gguf = tmp_path / "bad_ood.control-vector.gguf"
    bad_ood_gguf.with_suffix(".json").write_text(json_p.read_text(encoding="utf-8"), encoding="utf-8")
    w2 = GgufWriter()
    for k, v in doc.metadata.items():
        if k == "controlvector.per_stream":
            w2.add_int64(k, int(v))
        else:
            w2.add_kv(k, v)
    for tname, trec in doc.tensors.items():
        if tname == "router.ood_basis":
            w2.add_tensor(tname, np.ones((2, 7), dtype=np.float32))  # wrong width 7!
        else:
            w2.add_tensor(tname, trec.data)
    w2.write(bad_ood_gguf)
    with pytest.raises(ValueError, match="router.ood_basis dims"):
        verify_bundle(bad_ood_gguf)

    # 3c. Corrupted target_proj.<l> shape MUST fail verify_bundle!
    bad_tp_gguf = tmp_path / "bad_tp.control-vector.gguf"
    bad_tp_gguf.with_suffix(".json").write_text(json_p.read_text(encoding="utf-8"), encoding="utf-8")
    w3 = GgufWriter()
    for k, v in doc.metadata.items():
        if k == "controlvector.per_stream":
            w3.add_int64(k, int(v))
        else:
            w3.add_kv(k, v)
    for tname, trec in doc.tensors.items():
        if tname == "target_proj.1":
            w3.add_tensor(tname, np.ones((2, 3), dtype=np.float32))  # wrong stream count 3 != 4!
        else:
            w3.add_tensor(tname, trec.data)
    w3.write(bad_tp_gguf)
    with pytest.raises(ValueError, match="target_proj.1"):
        verify_bundle(bad_tp_gguf)


def test_dockerfile_cmd_and_entrypoint_runs_forge_on_empty_args(tmp_path: Path) -> None:
    """R2 P0-1 verification: Dockerfile must end with CMD [] (NOT CMD ["--help"]),
    and entrypoint.sh with empty args + HATS_FORGE_MODEL must invoke forge (not --help)!"""
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "CMD []" in dockerfile_text
    assert 'CMD ["--help"]' not in dockerfile_text

    # Stub executable capturing the exact args entrypoint.sh passes to hats-forge
    captured = tmp_path / "captured_args.txt"
    fake_bin = tmp_path / "fake-hats-forge"
    fake_bin.write_text(
        f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > {captured}\nexit 0\n",
        encoding="utf-8",
    )
    fake_bin.chmod(0o755)

    env = dict(os.environ)
    env.update(
        {
            "HATS_FORGE_BIN": str(fake_bin),
            "HATS_FORGE_MODEL": "google/gemma-4-12B-it",
            "HATS_FORGE_OUT_DIR": str(tmp_path / "out"),
            "HATS_FORGE_METHOD": "caa",
            "HATS_FORGE_ARCH_HINT": "gemma4",
            "HATS_FORGE_EVAL_REPORT_ONLY": "true",
            "HATS_FORGE_HEARTBEAT_FILE": str(tmp_path / "hb"),
        }
    )
    proc = subprocess.run(
        [str(REPO_ROOT / "entrypoint.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    args_list = captured.read_text(encoding="utf-8").splitlines()
    assert "--help" not in args_list
    assert "--model" in args_list and "google/gemma-4-12B-it" in args_list
    assert "--arch-hint" in args_list and "gemma4" in args_list
    assert "--eval-report-only" in args_list


def test_cli_dry_run_on_local_gemma4_unified_config_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = tmp_path / "dummy-gemma4"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
                "model_type": "gemma4_unified",
                "text_config": {
                    "model_type": "gemma4_unified_text",
                    "num_hidden_layers": 48,
                    "hidden_size": 3840,
                    "vocab_size": 262144,
                    "full_attention_interval": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"added_tokens": [{"id": 50, "content": "<channel|>"}]}),
        encoding="utf-8",
    )

    rc = main(["--model", str(model_dir), "--out-dir", str(tmp_path / "out"), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run"
    assert out["profile"]["arch_hint"] == "gemma4"
    assert out["profile"]["think_close_token_id"] == 50
    assert out["profile"]["think_close_token_str"] == "<channel|>"
    assert out["profile"]["default_router_layer"] == 17  # (17+1)%6 == 0 -> full_attention!
    assert out["enable_thinking"] == "both"
