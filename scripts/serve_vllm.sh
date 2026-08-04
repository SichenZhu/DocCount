#!/usr/bin/env bash
# Copyright 2026 DocCount Authors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${MODEL:?Set MODEL to a Hugging Face model identifier or local checkpoint path.}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "$@"
