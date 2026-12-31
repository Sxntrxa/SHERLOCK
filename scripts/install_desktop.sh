#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPS_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
DESKTOP_FILE="${APPS_DIR}/sherlock.desktop"
ICON_FILE="${ICON_DIR}/sherlock.svg"
BINARY_PATH="${PROJECT_DIR}/target/release/sherlock"

echo "[1/3] Building SHERLOCK release binary..."
(cd "${PROJECT_DIR}" && cargo build --release)

if [[ ! -x "${BINARY_PATH}" ]]; then
  echo "[ERR] Release binary not found at ${BINARY_PATH}" >&2
  exit 1
fi

echo "[2/3] Installing geometric astrolabe icon to ${ICON_FILE}..."
mkdir -p "${ICON_DIR}" "${APPS_DIR}"

cat > "${ICON_FILE}" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
  <rect width="128" height="128" rx="16" fill="#050508"/>
  <circle cx="64" cy="64" r="48" fill="none" stroke="#F4F1EA" stroke-width="2.5" opacity="0.9"/>
  <ellipse cx="64" cy="64" rx="40" ry="18" transform="rotate(-24 64 64)" fill="none" stroke="#C5A059" stroke-width="2.5"/>
  <ellipse cx="64" cy="64" rx="36" ry="16" transform="rotate(24 64 64)" fill="none" stroke="#7CC7E8" stroke-width="2"/>
  <polygon points="64,34 86,64 64,94 42,64" fill="none" stroke="#C5A059" stroke-width="2.5"/>
  <circle cx="64" cy="64" r="6" fill="#7CC7E8"/>
</svg>
EOF

echo "[3/3] Writing desktop launcher to ${DESKTOP_FILE}..."
cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=SHERLOCK
GenericName=3D Hologram & WATSON Console
Comment=Local Native 3D Astrolabe Hologram with V4L2 ONNX Vision and WATSON Core
Exec=${BINARY_PATH}
Path=${PROJECT_DIR}
Icon=${ICON_FILE}
Terminal=false
Categories=Graphics;3DGraphics;Science;
StartupWMClass=sherlock
EOF

chmod +x "${DESKTOP_FILE}"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APPS_DIR}" >/dev/null 2>&1 || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo ""
echo "Installed SHERLOCK desktop launcher:"
echo "  Binary:  ${BINARY_PATH}"
echo "  Desktop: ${DESKTOP_FILE}"
echo "  Icon:    ${ICON_FILE}"
echo "You can now launch SHERLOCK from your application menu or pin it to Plank Dock."
