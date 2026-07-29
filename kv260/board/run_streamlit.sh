#!/usr/bin/env bash
# Launch Streamlit UI on KV260.
#
# Usage (ON BOARD via SSH — not WSL):
#   bash kv260/board/run_streamlit.sh filip
#   bash kv260/board/run_streamlit.sh p3_smartcam
#
# Smoke test (no NLVS imports):
#   bash kv260/board/run_streamlit.sh smoke
#
# Diagnose:
#   bash kv260/board/check_streamlit.sh

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

PROFILE="${1:-filip}"
PORT="${STREAMLIT_PORT:-8501}"
APP_PY="${NLVS_ROOT}/app.py"
CONFIG_FILE=""

case "${PROFILE}" in
  smoke|test)
    APP_PY="${NLVS_ROOT}/streamlit_smoke.py"
    CONFIG_FILE=""
    ;;
  filip)           CONFIG_FILE="config/kria_filip_rn50.yaml" ;;
  route_a_itm|itm) CONFIG_FILE="config/kria_clip_blip1_safe.yaml" ;;
  rn50_only|rn50)  CONFIG_FILE="config/kria_clip_rn50.yaml" ;;
  p3|p3_peak|peak) CONFIG_FILE="config/kria_clip_rn50_p3.yaml" ;;
  p3_smartcam|smartcam|p3_filip) CONFIG_FILE="config/kria_filip_rn50_p3_smartcam.yaml" ;;
  p3_smartcam_stage1|p3_smartcam_rn50) CONFIG_FILE="config/kria_clip_rn50_p3_smartcam.yaml" ;;
  p3_hls|opencv_hls) CONFIG_FILE="config/kria_clip_rn50_p3_hls.yaml" ;;
  *)
    echo "Unknown profile: ${PROFILE}" >&2
    echo "Use: filip | p3_smartcam | smoke | …" >&2
    exit 1
    ;;
esac

[[ -n "${CONFIG_FILE}" ]] && export CONFIG="${CONFIG_FILE}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: run on KV260 board (ssh petalinux@192.168.1.42)" >&2
  exit 1
fi

if [[ ! -f "${APP_PY}" ]]; then
  echo "ERROR: missing ${APP_PY} — rsync from WSL: bash kv260/rsync_to_board.sh" >&2
  exit 1
fi

if [[ -n "${CONFIG_FILE}" && ! -f "${NLVS_ROOT}/${CONFIG_FILE}" ]]; then
  echo "ERROR: missing ${NLVS_ROOT}/${CONFIG_FILE}" >&2
  exit 1
fi

_pick_python() {
  local cand
  for cand in "${PYTHON:-}" "${NLVS_ROOT}/venv/bin/python3" python3; do
    [[ -z "${cand}" ]] && continue
    command -v "${cand}" &>/dev/null || continue
    if "${cand}" -c "import streamlit" 2>/dev/null; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

if ! PY="$(_pick_python)"; then
  echo "Installing streamlit…" >&2
  pip3 install --user 'streamlit>=1.28.0' opencv-python-headless pyyaml numpy
  PY="$(_pick_python)" || { echo "ERROR: streamlit not available" >&2; exit 1; }
fi

echo "python:    ${PY} ($(${PY} --version 2>&1))"
echo "streamlit: $(${PY} -m streamlit --version 2>&1)"
echo "app:       ${APP_PY}"
[[ -n "${CONFIG_FILE}" ]] && echo "config:    ${CONFIG}"

_board_ip="$(ip -4 addr show scope global 2>/dev/null \
  | awk '/inet / {print $2}' | cut -d/ -f1 | head -1)"
[[ -z "${_board_ip}" ]] && _board_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
[[ -z "${_board_ip}" ]] && _board_ip="192.168.1.42"

echo ""
echo ">>> Open in browser: http://${_board_ip}:${PORT}"
echo ">>> Keep this SSH session open (Ctrl+C to stop)"
echo ""

if [[ "${PROFILE}" == "p3_smartcam" || "${PROFILE}" == "smartcam" || "${PROFILE}" == "p3_filip" ]]; then
  if [[ ! -e /dev/allegroDecodeIP ]]; then
    echo "WARN: /dev/allegroDecodeIP missing — load kv260-smartcam for VCU" >&2
  fi
  echo "stage-2: FILIP (config/kria_filip_rn50_p3_smartcam.yaml)"
fi

# Free port if stale process
if command -v ss &>/dev/null && ss -tln 2>/dev/null | grep -q ":${PORT} "; then
  echo "WARN: freeing port ${PORT}…" >&2
  pkill -f "streamlit run.*${PORT}" 2>/dev/null || pkill -f "streamlit run" 2>/dev/null || true
  sleep 2
fi

mkdir -p "${NLVS_ROOT}/logs"

export STREAMLIT_SERVER_ADDRESS="0.0.0.0"
export STREAMLIT_SERVER_PORT="${PORT}"
export STREAMLIT_SERVER_HEADLESS="true"
export STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"

echo "Starting Streamlit…"
echo "------------------------------------------------------------"

"${PY}" -m streamlit run "${APP_PY}" \
  --server.address 0.0.0.0 \
  --server.port "${PORT}" \
  --server.headless true \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false
