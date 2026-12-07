#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env.local"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

if [[ "${TUNELM_MODAL_KEY:-}" == ak-* ]]; then
  export MODAL_TOKEN_ID="${MODAL_TOKEN_ID:-${TUNELM_MODAL_KEY}}"
fi
if [[ "${TUNELM_MODAL_SECRET:-}" == as-* ]]; then
  export MODAL_TOKEN_SECRET="${MODAL_TOKEN_SECRET:-${TUNELM_MODAL_SECRET}}"
fi
export WANDB_PROJECT="${WANDB_PROJECT:-scentlm}"

exec uv run --project "${ROOT_DIR}" modal "$@"
