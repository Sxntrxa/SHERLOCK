#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_DIR="${SHERLOCK_MODEL_DIR:-${PROJECT_DIR}/models}"

mkdir -p "${MODEL_DIR}"

download_model() {
  local filename="$1"
  local url="$2"
  local min_bytes="$3"
  local target="${MODEL_DIR}/${filename}"

  if [[ -f "${target}" ]]; then
    local existing_size
    existing_size="$(stat -c%s "${target}" 2>/dev/null || echo 0)"
    if (( existing_size >= min_bytes )); then
      echo "[OK] ${filename} already present (${existing_size} bytes)"
      return 0
    fi
    echo "[WARN] ${filename} looks incomplete (${existing_size} bytes), re-downloading..."
  fi

  local tmp="${target}.part"
  echo "[GET] Downloading ${filename}..."
  curl -fL --retry 3 --connect-timeout 15 -o "${tmp}" "${url}"

  local size
  size="$(stat -c%s "${tmp}" 2>/dev/null || echo 0)"
  if (( size < min_bytes )); then
    rm -f "${tmp}"
    echo "[ERR] Downloaded ${filename} is unexpectedly small (${size} bytes)." >&2
    return 1
  fi

  mv -f "${tmp}" "${target}"
  echo "[OK] Saved ${target} (${size} bytes)"
}

download_model \
  "face_detection_yunet_2023mar.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
  200000

download_model \
  "palm_detection_mediapipe_2023feb.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
  3000000

download_model \
  "handpose_estimation_mediapipe_2023feb.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
  3000000

echo ""
echo "All SHERLOCK ONNX models are ready in: ${MODEL_DIR}"
