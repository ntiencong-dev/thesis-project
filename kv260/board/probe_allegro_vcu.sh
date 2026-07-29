#!/usr/bin/env bash
# Deep probe: Allegro VCU runtime vs gst-omx plugin presence (KV260).
#
# Usage (on board):
#   source kv260/board/setup_env.sh
#   bash kv260/board/probe_allegro_vcu.sh
#   bash kv260/board/probe_allegro_vcu.sh /path/to/video.mp4

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

VIDEO="${1:-}"
if [[ -z "${VIDEO}" ]]; then
  for c in \
    "${NLVS_ROOT}/data/indoor_03.mp4" \
    /home/petalinux/thesis-project/data/indoor_03.mp4
  do
    [[ -f "${c}" ]] && VIDEO="${c}" && break
  done
fi

echo "============================================================"
echo "  NLVS Allegro VCU runtime probe"
echo "============================================================"

echo ""
echo "[1] Device nodes"
ls -la /dev/allegro* 2>/dev/null || echo "  MISSING /dev/allegro*"
ls -la /dev/video* 2>/dev/null || echo "  (no /dev/video*)"
ls -la /dev/dri/renderD* /dev/dri/card* 2>/dev/null || true

echo ""
echo "[2] Kernel modules (loaded)"
lsmod | grep -iE 'allegro|vcu|al5|omx' || echo "  none loaded"

echo ""
echo "[3] Module files on disk"
find "/lib/modules/$(uname -r)" \( -iname '*allegro*' -o -iname '*al5*' -o -iname '*vcu*' \) 2>/dev/null | head -20 || true

echo ""
echo "[4] Platform / DT hints"
ls /sys/bus/platform/devices 2>/dev/null | grep -iE 'vcu|allegro|al5' || echo "  no platform vcu/allegro devices"

echo ""
echo "[5] CMA"
grep -iE 'cma|MemTotal|MemAvailable' /proc/meminfo || true
echo "  cmdline: $(cat /proc/cmdline)"

echo ""
echo "[6] Firmware / XLNX_VART_FIRMWARE"
echo "  XLNX_VART_FIRMWARE=${XLNX_VART_FIRMWARE:-unset}"
ls /lib/firmware/xilinx/ 2>/dev/null || true

echo ""
echo "[7] Python probe_vcu_runtime()"
"${PYTHON}" - <<'PY'
from src.gst_pipeline import probe_vcu_runtime, probe_gstreamer_elements
import json
print(json.dumps(probe_vcu_runtime(), indent=2))
print("--- gst elements (abbrev) ---")
g = probe_gstreamer_elements()
print(json.dumps({k: g[k] for k in ("gst_python", "vcu_omx", "vvas") if k in g}, indent=2))
PY

echo ""
echo "[8] gst-launch omxh264dec smoke"
if [[ -n "${VIDEO}" && -f "${VIDEO}" ]]; then
  echo "  VIDEO=${VIDEO}"
  set +e
  timeout 12 gst-launch-1.0 filesrc location="${VIDEO}" ! qtdemux ! h264parse ! omxh264dec ! fakesink sync=false
  rc=$?
  set -e
  echo "  gst-launch exit=${rc}"
else
  echo "  skip (pass video path as \$1)"
fi

echo ""
echo "[9] Interpretation"
echo "  hw_ready=true  → can claim VCU decode in thesis/P3"
echo "  hw_ready=false → OMX plugin may exist but Allegro IP/driver missing;"
echo "                   P3 falls back to OpenCV; only hls preprocess gains count."
echo "  Do NOT xmutil-load SmartCam over kv260-benchmark-b4096 without accepting DPU loss."
echo "============================================================"
