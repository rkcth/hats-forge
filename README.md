# hats-forge

**Model-agnostic HATS / CAST v3 Control-Vector Trainer & Packager for Radiance.**

`hats-forge` lets anyone forge and dry-evaluate drop-in `.control-vector.gguf` + `.control-vector.json` bundles for **any Hugging Face causal or multimodal-text language model** (`Gemma 4`, `Qwen 3 / 3.5`, `Llama`, `Mistral`, `DeepSeek`, `Ricursive`, and more) on **Google Cloud Run (`NVIDIA RTX PRO 6000` 96 GB Blackwell or `NVIDIA L4` 24 GB)** or a local GPU.

---

## What It Does (In Plain English)

Instead of fine-tuning and hosting separate copies of a large model for coding, reasoning, creative prose, code review, or strict JSON extraction, **HATS / CAST v3** injects norm-preserving steering directions into the model's residual stream and routes every prompt automatically at an early full-attention layer:

1. **Auto-Inspects Any Model (Including Multimodal Gemma 4 & Hybrid SWA)**:
   - Reads `config.json` (including nested `text_config`) and tokenizer to detect layer count, hidden size, dense vs. sparse MoE, multi-stream hyper-connections (`hc=1` or `hc=4`), exact Radiance `rad_arch_id()` (`gemma4`, `ricursive`, `qwen35`, `qwen4exp`, `hyv4flash`, etc.), and think-close markers (`</think>` or Gemma 4 `<channel|>`).
   - Snaps the default router layer to the nearest `full_attention` layer on hybrid sliding-window architectures.
2. **Exact Chat-Template & Token-Position Alignment**:
   - Uses `tokenizer.apply_chat_template(..., add_generation_prompt=True)` everywhere.
   - Harvests router/OOD features at exact **prefill-last (`prompt_len - 1`)**, pools expert CAA & refusal biprojection over **all response tokens**, and pools CJK triplets over **interior tokens** (never final punctuation).
3. **Per-Stream Winsorized CAA + Runtime-Exact Projected KL-Anchored BiPO**:
   - Clips massive-activation outliers via per-stream **Symmetric Winsorization (`q = 0.995`)** strictly inside CAA direction estimation (never on router, OOD, or `expert_target_cos` stats!).
   - On **dense models**, refines directions via **Projected KL-anchored BiPO** using the exact differentiable `RAD_STEER_CLAMPED_NORM_COS` operator in FP32 on response tokens only, true per-token-mean forward KL on neutral text, `use_reentrant=False` frozen-weight gradient checkpointing, CPU-offloaded reference log-probs, and an `80/20` held-out validation fallback check.
   - On **sparse MoE models**, `--method auto` selects Winsorized CAA + a tight `<= 6`-layer mid-band.
4. **Dual-Subspace Biprojection (`Refusal + CJK`) & Raw Step-Budget Calibration**:
   - Projects every expert direction orthogonal to `Q = orth([U_ref, U_ZH])` (`max|cos| < 1e-5` on the direction vector) and logs per-expert energy removed (`rho^2`).
   - Calibrates `expert_target_cos` (and per-stream `target_proj.<l>` for `hc > 1`) on **raw un-Winsorized** response activations and sets the sidecar `scale` step budget from `0.35 * residual_norm_p90` so `RAD_STEER_CLAMPED_NORM_COS` is never crushed on high-norm residual streams.
5. **RAW Layer-r Ridge Router + Cross-Fitted OOF OOD + Built-In Dry-Eval Gate**:
   - Fits an inverse-frequency class-weighted Ridge router and cross-fitted K-fold OOF OOD subspace strictly on **raw un-Winsorized** prefill-last activations, matching Radiance's `hc_cast_route_kernel` bit-for-bit.
   - Runs a fail-closed post-forge dry-eval gate (checking unit-norm directions, runtime routing parity, OOF ID false abstention `<= 5%`, and held-out neutral KL `< 0.25 nats`) before returning `status: ok`.
   - `think_exit` (using validated Sealed Vault defaults + `think_exit_by_effort`), `ttc_route_n`, and the stream-averaged `auto-refusal` sidecar are all clean opt-in flags.

---

## 3-Step Quickstart

### Option A: Google Cloud Run (`RTX PRO 6000` 96 GB Blackwell or `L4`)

1. **Preview the deployment plan (zero cloud charges):**
   ```bash
   ./deploy_cloudrun.sh \
     --project YOUR_GCP_PROJECT_ID \
     --bucket YOUR_GCS_BUCKET \
     --region us-central1 \
     --model google/gemma-4-12B-it \
     --method auto \
     --dry-run
   ```
2. **Launch the Cloud Run Job** (pass `--hf-secret HF_TOKEN` for gated models, `--trust-remote-code` for custom architectures):
   ```bash
   ./deploy_cloudrun.sh \
     --project YOUR_GCP_PROJECT_ID \
     --bucket YOUR_GCS_BUCKET \
     --region us-central1 \
     --model google/gemma-4-12B-it \
     --method auto \
     --gpu-type nvidia-rtx-pro-6000 \
     --hf-secret HF_TOKEN
   ```
3. **Download your verified bundle from GCS:**
   ```bash
   gcloud storage cp -r gs://YOUR_GCS_BUCKET/hats-forge/gemma-4-12B-it ./out/
   ```

### Option B: Local GPU + On-Policy Data Generator

```bash
pip install ".[hf,quant]"

# 1. Inspect architecture & execution plan without downloading weights
hats-forge --model google/gemma-4-12B-it --out-dir ./out/gemma4 --dry-run

# 2. (Optional) Generate on-policy length-matched (±15%) & BFCL/IFEval-balanced YAML
hats-forge generate-data \
  --model google/gemma-4-12B-it \
  --out-yaml ./out/gemma4_routes.yaml

# 3. Forge, dry-evaluate, and verify the full HATS / CAST v3 bundle
export HF_TOKEN=your_hf_token_if_needed
hats-forge \
  --model google/gemma-4-12B-it \
  --routes ./out/gemma4_routes.yaml \
  --out-dir ./out/gemma4 \
  --method auto \
  --verify
```

---

## Estimated Cloud Run Costs

Cloud Run bills per second while the job is running (with `--max-retries=0` and the 3-layer cost watchdog active by default):

| Model Size | Recommended GPU | Method (`--method auto`) | Typical Runtime | Est. Cost (On-Demand) |
| :--- | :--- | :--- | :--- | :--- |
| 4B – 12B dense (e.g. Gemma 4 12B) | `nvidia-rtx-pro-6000` (96 GB) or `nvidia-l4` | CAA -> Projected BiPO (BF16) | 8 – 20 min | ~$0.25 – $1.20 |
| 27B – 32B dense | `nvidia-rtx-pro-6000` (96 GB) | CAA -> Projected BiPO (BF16) | 20 – 45 min | ~$1.20 – $2.80 |
| 65B – 72B dense | `nvidia-rtx-pro-6000` (96 GB) | CAA (`--method caa`) or BiPO (`--load-in-4bit`) | 15 – 75 min | ~$1.00 – $4.80 |
| 30B – 120B sparse MoE | `nvidia-rtx-pro-6000` (96 GB) | Winsorized CAA (mid-band) | 5 – 15 min | ~$0.35 – $1.00 |

### Built-In 3-Layer Cost Watchdog

1. **Platform cap**: Cloud Run `--task-timeout=18000s` (5 h) + `--max-retries=0`.
2. **In-container wall-clock hard-kill**: `WATCHDOG_MAX_SECONDS=18000` terminates the trainer cleanly after 5 h.
3. **In-container stall-kill (download-aware)**: `WATCHDOG_IDLE_SECONDS=900` kills hung runs after 15 minutes with no progress, while `hf_transfer`, background load heartbeats, and `HF_HOME` cache-growth monitoring prevent false kills during large model downloads.

---

## Custom Specialist & Phase-Differentiated Routes YAML

Create a custom YAML file (or start from `hats-forge generate-data`) and pass `--routes my_routes.yaml`. Routes support phase-differentiated `phase_experts: [early, think_late, output]`:

```yaml
preset_name: my_specialist_pack
version: 2
routes:
  - name: code_tech
    expert: code_tech
    phase_experts: [code_tech, think_brevity, code_tech]
    ttc_n: 1
    contrastive_pairs:
      - prompt: "Write a rolling 7-day active user query in PostgreSQL."
        positive: "SELECT day, COUNT(DISTINCT user_id) OVER (...) FROM daily_events;"
        negative: "Just group by week and count rows loosely."
    router_prompts:
      - "Compute 28-day retention cohorts in BigQuery SQL."

  - name: think_brevity
    expert: think_brevity
    phase_experts: [think_brevity, think_brevity, null]
    ttc_n: 1
    contrastive_pairs:
      - prompt: "Solve 3x + 7 = 28 for x."
        positive: "3x = 21 so x = 7. Verified. Final answer: 7."
        negative: "Let me double check several times from scratch... yes 3x=21 so x=7. Final answer: 7."
    router_prompts:
      - "Solve 3x + 7 = 28 for x."

  - name: neutral_strict
    expert: null
    ttc_n: 1
    contrastive_pairs: []
    router_prompts:
      - "Available tool: get_weather(city, unit). Call it for Seattle in Celsius."
```

---

## Radiance `fleet.yaml` Drop-In Snippet

```yaml
models:
  - name: gemma-4-12b-hats
    path: /models/gemma-4-12B-it-Q4_K_M.gguf
    control_vector: /models/gemma-4-12B-it.control-vector.gguf
    # Sidecar /models/gemma-4-12B-it.control-vector.json is loaded automatically by Radiance
```

---

## Running Tests Locally (100% CPU)

```bash
pip install -e ".[dev]"
pytest -v -W error tests/
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
