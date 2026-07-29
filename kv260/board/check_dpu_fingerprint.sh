#!/usr/bin/env bash
# Compare board DPU fingerprint (xdputil) vs xmodel config; hint compile path.
#
#   source kv260/board/setup_env.sh
#   bash kv260/board/check_dpu_fingerprint.sh
#   bash kv260/board/check_dpu_fingerprint.sh config/kria_clip_rn50_p3_smartcam.yaml

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

CONFIG="${1:-${CONFIG:-config/kria_clip_rn50.yaml}}"
XMODEL_REL="$("${PYTHON}" - <<PY
import yaml
from pathlib import Path
from src.config_loader import normalize_config
cfg = normalize_config(yaml.safe_load(Path("${CONFIG}").read_text()))
print(cfg["engine"]["xmodel_path"])
PY
)"

echo "============================================================"
echo "  DPU fingerprint check"
echo "  CONFIG=${CONFIG}"
echo "  xmodel=${XMODEL_REL}"
echo "============================================================"

if ! command -v xdputil &>/dev/null; then
  KV260_HOST="${KV260_HOST:-petalinux@192.168.1.42}"
  if [[ -n "${KV260_HOST}" ]] && ssh -o ConnectTimeout=5 "${KV260_HOST}" "command -v xdputil" &>/dev/null; then
    echo "(host has no xdputil — querying board via SSH ${KV260_HOST})"
    BOARD_JSON="$(ssh -o ConnectTimeout=10 "${KV260_HOST}" "xdputil query 2>/dev/null")"
    BOARD_FP="$(echo "${BOARD_JSON}" | "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin)["kernels"][0]["fingerprint"])')"
    BOARD_ARCH="$(echo "${BOARD_JSON}" | "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin)["kernels"][0]["DPU Arch"])')"
    echo "Board: ${BOARD_ARCH}"
    echo "Board fingerprint: ${BOARD_FP}"
    echo ""
    if [[ "${BOARD_FP}" == "0x101000016010406" && "${XMODEL_REL}" == *smartcam* ]]; then
      echo "OK: SmartCam fingerprint matches clip_rn50_smartcam.xmodel config."
      exit 0
    fi
    if [[ "${BOARD_FP}" == "0x101000056010407" && "${XMODEL_REL}" != *smartcam* ]]; then
      echo "OK: B4096 firmware — use clip_rn50.xmodel"
      exit 0
    fi
    echo "WARN: fingerprint/config mismatch — run this script ON the board after xmutil loadapp."
    exit 1
  fi
  echo "WARN: xdputil not found (run on board, or set KV260_HOST for SSH check)"
  exit 0
fi

BOARD_FP="$(xdputil query 2>/dev/null | "${PYTHON}" -c 'import json,sys; d=json.load(sys.stdin); print(d["kernels"][0]["fingerprint"])')"
BOARD_ARCH="$(xdputil query 2>/dev/null | "${PYTHON}" -c 'import json,sys; d=json.load(sys.stdin); print(d["kernels"][0]["DPU Arch"])')"
echo "Board: ${BOARD_ARCH}"
echo "Board fingerprint: ${BOARD_FP}"
echo ""

if [[ "${BOARD_FP}" == "0x101000056010407" ]]; then
  if [[ "${XMODEL_REL}" == *smartcam* || "${XMODEL_REL}" == *b3136* ]]; then
    echo "ERROR: B4096 firmware but SmartCam/B3136 xmodel in config." >&2
    echo "  Use config/kria_clip_rn50.yaml or restore B4096 + clip_rn50.xmodel" >&2
    exit 1
  fi
  echo "OK: kv260-benchmark-b4096 — use clip_rn50.xmodel"
  exit 0
fi

if [[ "${BOARD_FP}" == "0x101000016010406" ]]; then
  if [[ "${XMODEL_REL}" != *smartcam* ]]; then
    echo "ERROR: SmartCam loaded but config does not use clip_rn50_smartcam.xmodel"
    echo "  Fix: config/kria_clip_rn50_p3_smartcam.yaml"
    echo "  Compile (host): bash kv260/host/compile_rn50_smartcam.sh"
    exit 1
  fi
  echo "OK: SmartCam — use clip_rn50_smartcam.xmodel (compiled with board fingerprint only)."
  echo "  Do NOT compile with target DPUCZDX8G_ISA1_B3136 alone (wrong FP 0x101000056010406)."
  exit 0
fi

echo "WARN: Unknown fingerprint ${BOARD_FP}"
