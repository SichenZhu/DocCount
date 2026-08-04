#!/usr/bin/env bash
# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${MODEL:?Set MODEL to the model served by vLLM.}"
: "${RUN_NAME:?Set RUN_NAME to a unique experiment name.}"

RUN_ROOT="${RUN_ROOT:-runs/${RUN_NAME}}"
BASE_URL="${MODEL_API_BASE_URL:-http://127.0.0.1:8000/v1}"

doccount-evaluate \
  --backend vllm \
  --model "${MODEL}" \
  --base-url "${BASE_URL}" \
  --run-name "${RUN_NAME}" \
  --run-root "${RUN_ROOT}" \
  --concurrency "${CONCURRENCY:-8}" \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --temperature "${TEMPERATURE:-1}" \
  --top-p "${TOP_P:-0.95}" \
  "$@"
