#!/usr/bin/env bash
# Generic, zero-hardcoded-ID launcher for hats-forge on Google Cloud Run Jobs
# (NVIDIA RTX PRO 6000 96 GB Blackwell or NVIDIA L4 24 GB).
#
# Usage:
#   ./deploy_cloudrun.sh \
#     --project YOUR_GCP_PROJECT_ID \
#     --bucket YOUR_GCS_BUCKET \
#     --region us-central1 \
#     --model google/gemma-4-12B-it \
#     --method caa
#
# Preview exact gcloud commands without executing:
#   ./deploy_cloudrun.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_ID="${GCP_PROJECT_ID:-YOUR_GCP_PROJECT_ID}"
BUCKET="${GCS_BUCKET:-YOUR_GCS_BUCKET}"
REGION="${GCP_REGION:-us-central1}"
MODEL="${HATS_FORGE_MODEL:-google/gemma-4-12B-it}"
METHOD="${HATS_FORGE_METHOD:-auto}"
ROUTES="${HATS_FORGE_ROUTES:-default}"
LAYOUT="${HATS_FORGE_LAYOUT:-code000}"
DTYPE="${HATS_FORGE_DTYPE:-bfloat16}"
HC_STREAMS="${HATS_FORGE_HC_STREAMS:-auto}"
ROUTER_LAYER="${HATS_FORGE_ROUTER_LAYER:-auto}"
STEER_LAYERS="${HATS_FORGE_STEER_LAYERS:-auto}"
ENABLE_THINK_EXIT="${HATS_FORGE_ENABLE_THINK_EXIT:-false}"
ENABLE_THINKING="${HATS_FORGE_ENABLE_THINKING:-both}"
TTC_ROUTE_N="${HATS_FORGE_TTC_ROUTE_N:-off}"
OOD_WHITEN="${HATS_FORGE_OOD_WHITEN:-auto}"
ARCH_HINT="${HATS_FORGE_ARCH_HINT:-}"
REVISION="${HATS_FORGE_REVISION:-}"
TRUST_REMOTE_CODE="${HATS_FORGE_TRUST_REMOTE_CODE:-false}"
STRICT_CODE000="${HATS_FORGE_STRICT_CODE000:-false}"
EMBED_AUTO_REFUSAL="${HATS_FORGE_EMBED_AUTO_REFUSAL:-true}"
EMIT_AUTO_REFUSAL="${HATS_FORGE_EMIT_AUTO_REFUSAL:-false}"
SKIP_EVAL="${HATS_FORGE_SKIP_EVAL:-false}"
EVAL_REPORT_ONLY="${HATS_FORGE_EVAL_REPORT_ONLY:-false}"
EVAL_MAX_NEUTRAL_KL="${HATS_FORGE_EVAL_MAX_NEUTRAL_KL:-}"
ARTIFACT_VERSION="${HATS_FORGE_ARTIFACT_VERSION:-1}"
ARTIFACT_SEMVER="${HATS_FORGE_ARTIFACT_SEMVER:-}"
STEM="${HATS_FORGE_STEM:-}"
OUTPUT_FORMAT="${HATS_FORGE_FORMAT:-both}"
HF_CACHE_DIR="${HATS_FORGE_HF_CACHE_DIR:-/tmp/hf-cache}"
HF_DISABLE_XET="${HATS_FORGE_HF_DISABLE_XET:-0}"
OFFLINE_MODE="${HATS_FORGE_OFFLINE:-false}"
CPU_OVERRIDE=""
MEMORY_OVERRIDE=""
GPU_TYPE="nvidia-rtx-pro-6000"
JOB_NAME="hats-forge-job"
REPO_NAME="hats-forge"
IMAGE_TAG="latest"
HF_SECRET=""
LOAD_IN_4BIT="false"
TASK_TIMEOUT="18000s"
WATCHDOG_MAX_SECONDS="18000"
WATCHDOG_IDLE_SECONDS="900"
SKIP_BUILD="false"
DRY_RUN="false"

usage() {
  cat <<'EOF'
hats-forge Cloud Run Job Launcher

Required for live runs:
  --project ID              Google Cloud Project ID (placeholder: YOUR_GCP_PROJECT_ID)
  --bucket NAME             GCS bucket name (without gs://) for outputs & HF cache
  --model HF_ID             Hugging Face model ID (e.g. google/gemma-4-12B-it, Qwen/Qwen3-32B)

Optional flags:
  --region REGION           Cloud Run region (default: us-central1)
  --gpu-type TYPE           GPU accelerator: nvidia-rtx-pro-6000 (default, 96 GB, 20 vCPU / 80Gi) or nvidia-l4 (24 GB)
  --method MODE             auto | bipo | caa (default: auto)
  --routes PATH_OR_DEFAULT  default or path inside container/GCS (default: default)
  --layout LAYOUT           code000 | flat (default: code000)
  --strict-code000          Strict Code000 binary parity (R,E<=8, omit OOD tensors)
  --arch-hint ARCH          Explicit Radiance rad_arch_id() override (e.g. gemma4, ricursive, qwen35)
  --trust-remote-code       Opt-in trust_remote_code for custom HF architectures
  --revision REV            Optional Hugging Face git commit/branch revision
  --dtype DTYPE             bfloat16 | float16 | float32 (default: bfloat16)
  --hc-streams N            auto | 1 | 4 (default: auto)
  --router-layer L          auto or integer layer index (default: auto)
  --steer-layers RANGE      auto or first:last (default: auto)
  --enable-think-exit MODE  false | auto | true (default: false — opt-in)
  --enable-thinking MODE    both | auto | true | false (default: both — dual-mode router parity)
  --ttc-route-n SPEC        off | auto | csv (default: off — opt-in)
  --ood-whiten MODE         auto | on | off (default: auto)
  --no-embed-auto-refusal   Disable built-in conditional auto-refusal inside .hats (default: embedded)
  --emit-auto-refusal       Opt-in legacy standalone stream-mean auto-refusal sidecar
  --artifact-version N      Monotonic artifact version N for <stem>-v<N>.hats (default: 1)
  --artifact-semver VER     Optional human semantic version string (e.g. 2.0.0)
  --stem NAME               Optional output filename stem override
  --format FMT              both | hats | legacy (default: both)
  --eval-max-neutral-kl X   Override post-forge dry-eval max neutral KL (default: 0.25)
  --eval-report-only        Log eval gate warnings to forge_report.json without aborting job
  --skip-eval               Skip post-forge dry-eval gate
  --load-in-4bit            Enable NF4 4-bit quantization (keeping norms/embeddings BF16)
  --hf-secret NAME          GCP Secret Manager secret name containing HF_TOKEN (optional)
  --hf-cache-dir PATH       Override HF_HOME inside container (default: /tmp/hf-cache)
  --disable-xet             Set HF_HUB_DISABLE_XET=1 (sequential HTTP downloads)
  --offline                 Set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 (for pre-staged GCS models)
  --cpu N                   Override Cloud Run vCPU count
  --memory SIZE             Override Cloud Run memory limit (e.g. 120Gi)
  --job-name NAME           Cloud Run Job name (default: hats-forge-job)
  --task-timeout DUR        Platform timeout cap <= 18000s (default: 18000s)
  --skip-build              Skip Cloud Build image build/push step
  --dry-run                 Print exact commands without calling gcloud
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="$2"; shift 2 ;;
    --bucket) BUCKET="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --routes) ROUTES="$2"; shift 2 ;;
    --layout) LAYOUT="$2"; shift 2 ;;
    --arch-hint) ARCH_HINT="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --hc-streams) HC_STREAMS="$2"; shift 2 ;;
    --router-layer) ROUTER_LAYER="$2"; shift 2 ;;
    --steer-layers) STEER_LAYERS="$2"; shift 2 ;;
    --enable-think-exit) ENABLE_THINK_EXIT="$2"; shift 2 ;;
    --enable-thinking) ENABLE_THINKING="$2"; shift 2 ;;
    --ttc-route-n) TTC_ROUTE_N="$2"; shift 2 ;;
    --ood-whiten) OOD_WHITEN="$2"; shift 2 ;;
    --eval-max-neutral-kl) EVAL_MAX_NEUTRAL_KL="$2"; shift 2 ;;
    --artifact-version) ARTIFACT_VERSION="$2"; shift 2 ;;
    --artifact-semver) ARTIFACT_SEMVER="$2"; shift 2 ;;
    --stem) STEM="$2"; shift 2 ;;
    --format) OUTPUT_FORMAT="$2"; shift 2 ;;
    --hf-cache-dir) HF_CACHE_DIR="$2"; shift 2 ;;
    --disable-xet) HF_DISABLE_XET="1"; shift ;;
    --offline) OFFLINE_MODE="true"; shift ;;
    --gpu-type) GPU_TYPE="$2"; shift 2 ;;
    --cpu) CPU_OVERRIDE="$2"; shift 2 ;;
    --memory) MEMORY_OVERRIDE="$2"; shift 2 ;;
    --job-name) JOB_NAME="$2"; shift 2 ;;
    --hf-secret) HF_SECRET="$2"; shift 2 ;;
    --task-timeout) TASK_TIMEOUT="$2"; shift 2 ;;
    --trust-remote-code) TRUST_REMOTE_CODE="true"; shift ;;
    --strict-code000) STRICT_CODE000="true"; shift ;;
    --no-embed-auto-refusal) EMBED_AUTO_REFUSAL="false"; shift ;;
    --emit-auto-refusal) EMIT_AUTO_REFUSAL="true"; shift ;;
    --eval-report-only) EVAL_REPORT_ONLY="true"; shift ;;
    --skip-eval) SKIP_EVAL="true"; shift ;;
    --load-in-4bit) LOAD_IN_4BIT="true"; shift ;;
    --skip-build) SKIP_BUILD="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${GPU_TYPE}" in
  nvidia-rtx-pro-6000)
    # Cloud Run hard minimums for 1x NVIDIA RTX PRO 6000 Blackwell: 20 vCPU / 80Gi RAM
    CPU_COUNT="20"
    MEMORY_SIZE="80Gi"
    ;;
  nvidia-l4)
    CPU_COUNT="8"
    MEMORY_SIZE="32Gi"
    ;;
  *)
    echo "Error: unsupported --gpu-type '${GPU_TYPE}'. Use 'nvidia-rtx-pro-6000' or 'nvidia-l4'." >&2
    exit 2
    ;;
esac
if [[ -n "${CPU_OVERRIDE}" ]]; then CPU_COUNT="${CPU_OVERRIDE}"; fi
if [[ -n "${MEMORY_OVERRIDE}" ]]; then MEMORY_SIZE="${MEMORY_OVERRIDE}"; fi

if [[ "${DRY_RUN}" != "true" ]]; then
  if [[ "${PROJECT_ID}" == "YOUR_GCP_PROJECT_ID" || -z "${PROJECT_ID}" ]]; then
    echo "Error: pass --project YOUR_GCP_PROJECT_ID (or use --dry-run to preview)." >&2
    exit 2
  fi
  if [[ "${BUCKET}" == "YOUR_GCS_BUCKET" || -z "${BUCKET}" ]]; then
    echo "Error: pass --bucket YOUR_GCS_BUCKET (or use --dry-run to preview)." >&2
    exit 2
  fi
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/hats-forge:${IMAGE_TAG}"
SAFE_STEM="$(echo "${MODEL##*/}" | tr -cs 'A-Za-z0-9._-' '-' | sed 's/^-//; s/-$//')"
OUT_DIR_IN_GCS="/mnt/gcs/hats-forge/${SAFE_STEM}"

ENV_VARS=(
  "HF_HOME=${HF_CACHE_DIR}"
  "HF_HUB_DISABLE_XET=${HF_DISABLE_XET}"
  "USE_HUB_KERNELS=0"
  "HATS_FORGE_MODEL=${MODEL}"
  "HATS_FORGE_OUT_DIR=${OUT_DIR_IN_GCS}"
  "HATS_FORGE_METHOD=${METHOD}"
  "HATS_FORGE_ROUTES=${ROUTES}"
  "HATS_FORGE_ROUTER_LAYER=${ROUTER_LAYER}"
  "HATS_FORGE_STEER_LAYERS=${STEER_LAYERS}"
  "HATS_FORGE_HC_STREAMS=${HC_STREAMS}"
  "HATS_FORGE_LAYOUT=${LAYOUT}"
  "HATS_FORGE_STRICT_CODE000=${STRICT_CODE000}"
  "HATS_FORGE_TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE}"
  "HATS_FORGE_ENABLE_THINK_EXIT=${ENABLE_THINK_EXIT}"
  "HATS_FORGE_ENABLE_THINKING=${ENABLE_THINKING}"
  "HATS_FORGE_TTC_ROUTE_N=${TTC_ROUTE_N}"
  "HATS_FORGE_OOD_WHITEN=${OOD_WHITEN}"
  "HATS_FORGE_EMBED_AUTO_REFUSAL=${EMBED_AUTO_REFUSAL}"
  "HATS_FORGE_EMIT_AUTO_REFUSAL=${EMIT_AUTO_REFUSAL}"
  "HATS_FORGE_SKIP_EVAL=${SKIP_EVAL}"
  "HATS_FORGE_EVAL_REPORT_ONLY=${EVAL_REPORT_ONLY}"
  "HATS_FORGE_ARTIFACT_VERSION=${ARTIFACT_VERSION}"
  "HATS_FORGE_FORMAT=${OUTPUT_FORMAT}"
  "HATS_FORGE_DTYPE=${DTYPE}"
  "HATS_FORGE_LOAD_IN_4BIT=${LOAD_IN_4BIT}"
  "WATCHDOG_MAX_SECONDS=${WATCHDOG_MAX_SECONDS}"
  "WATCHDOG_IDLE_SECONDS=${WATCHDOG_IDLE_SECONDS}"
)
if [[ -n "${ARCH_HINT}" ]]; then
  ENV_VARS+=("HATS_FORGE_ARCH_HINT=${ARCH_HINT}")
fi
if [[ -n "${REVISION}" ]]; then
  ENV_VARS+=("HATS_FORGE_REVISION=${REVISION}")
fi
if [[ -n "${EVAL_MAX_NEUTRAL_KL}" ]]; then
  ENV_VARS+=("HATS_FORGE_EVAL_MAX_NEUTRAL_KL=${EVAL_MAX_NEUTRAL_KL}")
fi
if [[ -n "${ARTIFACT_SEMVER}" ]]; then
  ENV_VARS+=("HATS_FORGE_ARTIFACT_SEMVER=${ARTIFACT_SEMVER}")
fi
if [[ -n "${STEM}" ]]; then
  ENV_VARS+=("HATS_FORGE_STEM=${STEM}")
fi
if [[ "${OFFLINE_MODE}" == "true" ]]; then
  ENV_VARS+=("HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1")
fi

# Use gcloud's ^@^ custom delimiter so comma-separated values (e.g. --ttc-route-n 1,3,1,...) never break parsing
ENV_JOINED="$(IFS=@; echo "${ENV_VARS[*]}")"
ENV_ARG="^@^${ENV_JOINED}"

run_cmd() {
  if [[ "${DRY_RUN}" == "true" ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

echo "=== hats-forge Cloud Run deployment plan ==="
echo "  Project:      ${PROJECT_ID}"
echo "  Region:       ${REGION}"
echo "  Bucket:       gs://${BUCKET}"
echo "  GPU:          1x ${GPU_TYPE} (${CPU_COUNT} vCPU, ${MEMORY_SIZE} RAM)"
echo "  Model:        ${MODEL} (method=${METHOD}, layout=${LAYOUT}, 4bit=${LOAD_IN_4BIT}, remote_code=${TRUST_REMOTE_CODE})"
echo "  Output path:  gs://${BUCKET}/hats-forge/${SAFE_STEM}"
echo "  Timeout cap:  ${TASK_TIMEOUT} (max-retries=0, watchdog=${WATCHDOG_MAX_SECONDS}s/${WATCHDOG_IDLE_SECONDS}s)"
echo ""

if [[ "${SKIP_BUILD}" != "true" ]]; then
  run_cmd gcloud artifacts repositories create "${REPO_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --repository-format=docker \
    --quiet || true

  run_cmd gcloud builds submit "${SCRIPT_DIR}" \
    --project="${PROJECT_ID}" \
    --region="${REGION}" \
    --machine-type=e2-highcpu-8 \
    --tag="${IMAGE_URI}"
fi

DEPLOY_CMD=(
  gcloud beta run jobs deploy "${JOB_NAME}"
  --quiet
  --project="${PROJECT_ID}"
  --region="${REGION}"
  --image="${IMAGE_URI}"
  --tasks=1
  --max-retries=0
  --task-timeout="${TASK_TIMEOUT}"
  --cpu="${CPU_COUNT}"
  --memory="${MEMORY_SIZE}"
  --gpu=1
  --gpu-type="${GPU_TYPE}"
  --no-gpu-zonal-redundancy
  --add-volume="name=gcs-out,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount="volume=gcs-out,mount-path=/mnt/gcs"
  --set-env-vars="${ENV_ARG}"
)

if [[ -n "${HF_SECRET}" ]]; then
  DEPLOY_CMD+=(--set-secrets="HF_TOKEN=${HF_SECRET}:latest")
fi

run_cmd "${DEPLOY_CMD[@]}"

run_cmd gcloud beta run jobs execute "${JOB_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --wait

# Verify expected output artifact exists in GCS before claiming success
run_cmd gcloud storage ls "gs://${BUCKET}/hats-forge/${SAFE_STEM}/forge_report.json"

echo "Done! Verified artifacts written to: gs://${BUCKET}/hats-forge/${SAFE_STEM}/"
