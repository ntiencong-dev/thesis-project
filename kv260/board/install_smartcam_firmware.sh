#!/usr/bin/env bash
# Install kv260-smartcam PL firmware from Xilinx kria-apps-firmware (manual path).
#
# Use when: xmutil listapps has no kv260-smartcam and dnf has no packagegroup.
# Trade-off: loading smartcam replaces kv260-benchmark-b4096 DPU overlay.
#
# Usage (on board, needs network + sudo):
#   bash kv260/board/install_smartcam_firmware.sh
#   sudo xmutil unloadapp
#   sudo xmutil loadapp kv260-smartcam
#   bash kv260/board/probe_allegro_vcu.sh /path/to/video.mp4
#
# Restore Route A DPU after VCU test:
#   sudo xmutil unloadapp
#   sudo xmutil loadapp kv260-benchmark-b4096

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

FW_REPO="${FW_REPO:-/tmp/kria-apps-firmware}"
FW_BRANCH="${FW_BRANCH:-xlnx_rel_v2022.2}"
APP="smartcam"
BOARD="kv260"
APP_DIR="${FW_REPO}/boards/${BOARD}/${APP}"
DEST="/lib/firmware/xilinx/${BOARD}-${APP}"

echo "============================================================"
echo "  Install ${BOARD}-${APP} firmware (kria-apps-firmware)"
echo "============================================================"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Re-run with sudo: sudo bash $0" >&2
  exit 1
fi

echo "[1] Dependencies"
if ! command -v dtc >/dev/null; then
  echo "ERROR: dtc missing" >&2
  exit 1
fi
if ! command -v bootgen >/dev/null; then
  echo "  Installing bootgen via dnf..."
  dnf install -y bootgen.cortexa72_cortexa53 2>&1 || {
    echo "ERROR: bootgen not available in dnf feed" >&2
    exit 1
  }
fi

echo "[2] Clone kria-apps-firmware (${FW_BRANCH})"
if [[ ! -d "${FW_REPO}/.git" ]]; then
  rm -rf "${FW_REPO}"
  git clone --depth 1 -b "${FW_BRANCH}" \
    https://github.com/Xilinx/kria-apps-firmware.git "${FW_REPO}"
else
  git -C "${FW_REPO}" fetch --depth 1 origin "${FW_BRANCH}" 2>/dev/null || true
  git -C "${FW_REPO}" checkout "${FW_BRANCH}" 2>/dev/null || true
fi

if [[ ! -f "${APP_DIR}/${BOARD}-${APP}.bit" ]]; then
  echo "ERROR: missing ${APP_DIR}/${BOARD}-${APP}.bit" >&2
  exit 1
fi

echo "[3] Build .bin + .dtbo for ${BOARD}-${APP}"
make -C "${FW_REPO}/boards" \
  "${BOARD}/${APP}/${BOARD}-${APP}.bin" \
  "${BOARD}/${APP}/${BOARD}-${APP}.dtbo"

echo "[4] Install to ${DEST}"
install -d "${DEST}"
install -m 644 "${APP_DIR}/${BOARD}-${APP}.bin" "${DEST}/${BOARD}-${APP}.bit.bin"
install -m 644 "${APP_DIR}/${BOARD}-${APP}.dtbo" "${DEST}/${BOARD}-${APP}.dtbo"
install -m 644 "${APP_DIR}/shell.json" "${DEST}/shell.json"
if [[ -f "${APP_DIR}/${BOARD}-${APP}.xclbin" ]]; then
  install -m 644 "${APP_DIR}/${BOARD}-${APP}.xclbin" "${DEST}/${BOARD}-${APP}.xclbin"
fi

echo "[5] Register dfx-mgrd"
echo "${BOARD}-${APP}" > "/etc/dfx-mgrd/${BOARD}-${APP}"

echo "[6] Rescan apps"
if command -v xmutil >/dev/null; then
  xmutil listapps || true
fi

echo ""
echo "Done. Next:"
echo "  sudo xmutil unloadapp"
echo "  sudo xmutil loadapp ${BOARD}-${APP}"
echo "  bash kv260/board/probe_allegro_vcu.sh"
echo ""
echo "WARNING: smartcam DPU is B3136 — Route A RN50 B4096 xmodel will NOT work until"
echo "  you load kv260-benchmark-b4096 again."
echo "============================================================"
