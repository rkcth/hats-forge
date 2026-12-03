#!/usr/bin/env bash
# hats-forge container entrypoint with 3-layer cost & stall protection.
#
# Layer 1 (platform):    Cloud Run Jobs --task-timeout=18000s & --max-retries=0
# Layer 2 (wall-clock):  WATCHDOG_MAX_SECONDS (default 18000s / 5 hours) hard-kill -> exit 124
# Layer 3 (stall-kill):  WATCHDOG_IDLE_SECONDS (default 900s / 15 min) idle heartbeat kill -> exit 125
#                        (Python _HeartbeatPumper keeps HEARTBEAT_FILE fresh during downloads & generation)
#
# Supports GCS FUSE mount at /mnt/gcs for persistent outputs & HF model cache.

set -euo pipefail

WATCHDOG_MAX_SECONDS="${WATCHDOG_MAX_SECONDS:-18000}"
WATCHDOG_IDLE_SECONDS="${WATCHDOG_IDLE_SECONDS:-900}"
WATCHDOG_POLL_SECONDS="${WATCHDOG_POLL_SECONDS:-15}"

# Default HF_HOME to fast local RAM tmpfs (/tmp/hf-cache) to avoid GCSFuse shard issues,
# while persistent outputs still write to /mnt/gcs/hats-forge/...
export HF_HOME="${HF_HOME:-/tmp/hf-cache}"
mkdir -p "${HF_HOME}"

HEARTBEAT_FILE="${HATS_FORGE_HEARTBEAT_FILE:-/tmp/hats-forge-heartbeat}"
WATCHDOG_RC_FILE="/tmp/hats-forge-watchdog-rc-$$"
export HATS_FORGE_HEARTBEAT_FILE="${HEARTBEAT_FILE}"
rm -f "${WATCHDOG_RC_FILE}"
date +%s > "${HEARTBEAT_FILE}"

# Build CLI arguments from explicit CLI args or HATS_FORGE_* env vars (Cloud Run friendly)
ARGS=("$@")
if [[ ${#ARGS[@]} -eq 0 && -n "${HATS_FORGE_MODEL:-}" ]]; then
  OUT_DEFAULT="/tmp/hats-forge-out"
  if [[ -d "/mnt/gcs" && -w "/mnt/gcs" ]]; then
    OUT_DEFAULT="/mnt/gcs/hats-forge-out"
  fi
  ARGS=(
    "--model" "${HATS_FORGE_MODEL}"
    "--out-dir" "${HATS_FORGE_OUT_DIR:-${OUT_DEFAULT}}"
    "--method" "${HATS_FORGE_METHOD:-auto}"
    "--routes" "${HATS_FORGE_ROUTES:-default}"
    "--router-layer" "${HATS_FORGE_ROUTER_LAYER:-auto}"
    "--steer-layers" "${HATS_FORGE_STEER_LAYERS:-auto}"
    "--hc-streams" "${HATS_FORGE_HC_STREAMS:-auto}"
    "--layout" "${HATS_FORGE_LAYOUT:-code000}"
    "--enable-think-exit" "${HATS_FORGE_ENABLE_THINK_EXIT:-false}"
    "--enable-thinking" "${HATS_FORGE_ENABLE_THINKING:-both}"
    "--ttc-route-n" "${HATS_FORGE_TTC_ROUTE_N:-off}"
    "--ood-whiten" "${HATS_FORGE_OOD_WHITEN:-auto}"
    "--dtype" "${HATS_FORGE_DTYPE:-bfloat16}"
    "--artifact-version" "${HATS_FORGE_ARTIFACT_VERSION:-1}"
    "--format" "${HATS_FORGE_FORMAT:-both}"
    "--verify"
  )
  if [[ -n "${HATS_FORGE_ARTIFACT_SEMVER:-}" ]]; then
    ARGS+=("--artifact-semver" "${HATS_FORGE_ARTIFACT_SEMVER}")
  fi
  if [[ -n "${HATS_FORGE_STEM:-}" ]]; then
    ARGS+=("--stem" "${HATS_FORGE_STEM}")
  fi
  if [[ -n "${HATS_FORGE_ARCH_HINT:-}" ]]; then
    ARGS+=("--arch-hint" "${HATS_FORGE_ARCH_HINT}")
  fi
  if [[ -n "${HATS_FORGE_REVISION:-}" ]]; then
    ARGS+=("--revision" "${HATS_FORGE_REVISION}")
  fi
  if [[ -n "${HATS_FORGE_EVAL_MAX_NEUTRAL_KL:-}" ]]; then
    ARGS+=("--eval-max-neutral-kl" "${HATS_FORGE_EVAL_MAX_NEUTRAL_KL}")
  fi
  if [[ "${HATS_FORGE_TRUST_REMOTE_CODE:-false}" == "true" ]]; then
    ARGS+=("--trust-remote-code")
  fi
  if [[ "${HATS_FORGE_STRICT_CODE000:-false}" == "true" ]]; then
    ARGS+=("--strict-code000")
  fi
  if [[ "${HATS_FORGE_EMBED_AUTO_REFUSAL:-true}" == "false" ]]; then
    ARGS+=("--no-embed-auto-refusal")
  fi
  if [[ "${HATS_FORGE_EMIT_AUTO_REFUSAL:-false}" == "true" ]]; then
    ARGS+=("--emit-auto-refusal")
  fi
  if [[ "${HATS_FORGE_LOAD_IN_4BIT:-false}" == "true" ]]; then
    ARGS+=("--load-in-4bit")
  fi
  if [[ "${HATS_FORGE_SKIP_EVAL:-false}" == "true" ]]; then
    ARGS+=("--skip-eval")
  fi
  if [[ "${HATS_FORGE_EVAL_REPORT_ONLY:-false}" == "true" ]]; then
    ARGS+=("--eval-report-only")
  fi
  if [[ "${HATS_FORGE_DRY_RUN:-false}" == "true" ]]; then
    ARGS+=("--dry-run")
  fi
fi

# Show help if neither CLI args nor HATS_FORGE_MODEL were provided
if [[ ${#ARGS[@]} -eq 0 ]]; then
  exec hats-forge --help
fi

# Fast path for --help / --version without launching watchdog
for arg in "${ARGS[@]}"; do
  if [[ "${arg}" == "--help" || "${arg}" == "-h" || "${arg}" == "--version" ]]; then
    exec hats-forge "${ARGS[@]}"
  fi
done

HATS_FORGE_BIN="${HATS_FORGE_BIN:-hats-forge}"

echo "[hats-forge] starting job (watchdog max=${WATCHDOG_MAX_SECONDS}s, idle=${WATCHDOG_IDLE_SECONDS}s)"
echo "[hats-forge] HF_HOME=${HF_HOME}"

START_EPOCH="$(date +%s)"
"${HATS_FORGE_BIN}" "${ARGS[@]}" &
CHILD_PID=$!

WATCHDOG_PID=""
cleanup() {
  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  rm -f "${WATCHDOG_RC_FILE}"
}
trap cleanup EXIT

(
  while kill -0 "${CHILD_PID}" 2>/dev/null; do
    sleep "${WATCHDOG_POLL_SECONDS}"
    if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
      break
    fi
    NOW_EPOCH="$(date +%s)"
    ELAPSED=$(( NOW_EPOCH - START_EPOCH ))
    if (( ELAPSED >= WATCHDOG_MAX_SECONDS )); then
      echo "[hats-forge][WATCHDOG] Hard wall-clock limit reached (${ELAPSED}s >= ${WATCHDOG_MAX_SECONDS}s); terminating pid=${CHILD_PID}" >&2
      echo "124" > "${WATCHDOG_RC_FILE}"
      kill -TERM "${CHILD_PID}" 2>/dev/null || true
      sleep 5
      kill -KILL "${CHILD_PID}" 2>/dev/null || true
      exit 124
    fi
    if [[ -f "${HEARTBEAT_FILE}" ]]; then
      HB_MTIME="$(stat -c %Y "${HEARTBEAT_FILE}" 2>/dev/null || echo "${START_EPOCH}")"
      IDLE=$(( NOW_EPOCH - HB_MTIME ))
      if (( IDLE >= WATCHDOG_IDLE_SECONDS )); then
        echo "[hats-forge][WATCHDOG] Stall detected (${IDLE}s >= ${WATCHDOG_IDLE_SECONDS}s without progress); terminating pid=${CHILD_PID}" >&2
        echo "125" > "${WATCHDOG_RC_FILE}"
        kill -TERM "${CHILD_PID}" 2>/dev/null || true
        sleep 5
        kill -KILL "${CHILD_PID}" 2>/dev/null || true
        exit 125
      fi
    fi
  done
) &
WATCHDOG_PID=$!

set +e
wait "${CHILD_PID}"
RC=$?
set -e

# Propagate explicit watchdog kill code (124 or 125) over generic SIGTERM/SIGKILL exit codes
if [[ -f "${WATCHDOG_RC_FILE}" ]]; then
  WD_RC="$(cat "${WATCHDOG_RC_FILE}" 2>/dev/null || echo "")"
  if [[ "${WD_RC}" == "124" || "${WD_RC}" == "125" ]]; then
    RC="${WD_RC}"
  fi
fi

cleanup
sync || true

if [[ ${RC} -ne 0 ]]; then
  echo "[hats-forge] job exited with code ${RC}" >&2
  exit "${RC}"
fi

echo "[hats-forge] job completed cleanly (exit 0)"
exit 0
