#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
        PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
    elif command -v python3.10 >/dev/null 2>&1; then
        PYTHON_BIN="python3.10"
    else
        PYTHON_BIN="python3"
    fi
fi

exec "${PYTHON_BIN}" -m hm_ld1_gesture.cli \
    --streamer "${ROOT_DIR}/build/hm_ld1_frame_stream" \
    --model "${ROOT_DIR}/models/mediapipe/hand_landmarker.task" \
    "$@"
