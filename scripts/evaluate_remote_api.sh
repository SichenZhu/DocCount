#!/usr/bin/env bash
# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${MODEL:?Set MODEL to the endpoint model identifier.}"
: "${MODEL_API_BASE_URL:?Set MODEL_API_BASE_URL to the API base URL ending in /v1.}"
: "${MODEL_API_KEY:?Set MODEL_API_KEY in the environment.}"
: "${RUN_NAME:?Set RUN_NAME to a unique experiment name.}"

RUN_ROOT="${RUN_ROOT:-runs/${RUN_NAME}}"

doccount-evaluate \
  --backend api \
  --model "${MODEL}" \
  --base-url "${MODEL_API_BASE_URL}" \
  --run-name "${RUN_NAME}" \
  --run-root "${RUN_ROOT}" \
  --concurrency "${CONCURRENCY:-16}" \
  --max-tokens "${MAX_TOKENS:-32768}" \
  --temperature "${TEMPERATURE:-1}" \
  --top-p "${TOP_P:-0.95}" \
  "$@"
