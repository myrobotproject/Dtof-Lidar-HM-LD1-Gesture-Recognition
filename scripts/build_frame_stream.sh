#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_ROOT="${HM_LD1_SDK_ROOT:-${ROOT_DIR}/../Dtof-SSL-HM-LD1-sdk}"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DHM_LD1_SDK_ROOT="${SDK_ROOT}"
cmake --build "${BUILD_DIR}" --config "${BUILD_TYPE}" -j

echo "Frame streamer built: ${BUILD_DIR}/hm_ld1_frame_stream"

