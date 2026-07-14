#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_BIN="${1:-/tmp/hm_ld1_frame_mixed_test.bin}"

"${ROOT_DIR}/scripts/run_headless.sh" \
    --input-bin "${INPUT_BIN}" \
    --max-frames 1 \
    --print-every 1

