#!/usr/bin/env bash
# Probe KV260 for P1 (VCU/GStreamer OMX) and P2 (VVAS/HLS preprocess libs).
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/probe_vcu_hls.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

echo "============================================================"
echo "  NLVS P1/P2 probe — VCU + HLS/VVAS"
echo "============================================================"

echo ""
echo "[1] Firmware / overlays"
echo "  XLNX_VART_FIRMWARE=${XLNX_VART_FIRMWARE:-unset}"
ls /lib/firmware/xilinx/ 2>/dev/null | head -20 || echo "  (no /lib/firmware/xilinx)"
command -v xmutil >/dev/null 2>&1 && xmutil listapps 2>/dev/null | head -20 || echo "  xmutil not available"

echo ""
echo "[2] Kernel / VCU nodes"
ls /dev/video* 2>/dev/null || echo "  no /dev/video*"
lsmod 2>/dev/null | grep -iE 'vcu|allegro|omx' || echo "  no vcu-related modules listed"

echo ""
echo "[3] GStreamer plugins"
if command -v gst-inspect-1.0 >/dev/null 2>&1; then
  for el in omxh264dec omxh265dec vvas_xvcudec vvas_xdec vvas_xmultisrc vvas_xfilter qtdemux h264parse; do
    if gst-inspect-1.0 "$el" >/dev/null 2>&1; then
      echo "  OK  $el"
    else
      echo "  MISS $el"
    fi
  done
else
  echo "  gst-inspect-1.0 not found"
fi

echo ""
echo "[4] Python GStreamer + NLVS probe"
"${PYTHON}" - <<'PY'
from src.gst_pipeline import probe_gstreamer_elements, gst_available
from src.preprocess_accel import probe_preprocess_accel
import json
print("  gst_available:", gst_available())
print(json.dumps(probe_gstreamer_elements(), indent=2))
print(json.dumps(probe_preprocess_accel(), indent=2))
PY

echo ""
echo "[5] Interpretation"
echo "  P1 ready if omxh264dec (or omxh265dec) OK + gst Python OK"
echo "  P2 SoftCam lib may exist but needs custom overlay for true HLS"
echo "  If MISS omx: install gst-omx / use Petalinux VCU image; keep opencv for P0"
echo "============================================================"
