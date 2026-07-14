#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${ROOT_DIR}/models/mediapipe"
MODEL_PATH="${MODEL_DIR}/hand_landmarker.task"
MODEL_URL="${MEDIAPIPE_HAND_LANDMARKER_URL:-https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task}"

mkdir -p "${MODEL_DIR}"

if [[ -s "${MODEL_PATH}" ]]; then
    echo "Model already exists: ${MODEL_PATH}"
    exit 0
fi

echo "Downloading MediaPipe HandLandmarker model..."
if command -v curl >/dev/null 2>&1; then
    curl -L "${MODEL_URL}" -o "${MODEL_PATH}"
elif command -v wget >/dev/null 2>&1; then
    wget -O "${MODEL_PATH}" "${MODEL_URL}"
else
    echo "curl or wget is required to download the model" >&2
    exit 1
fi

echo "Model saved to: ${MODEL_PATH}"

