#!/usr/bin/env bash
# Launch Streamlit UI on KV260.
#
# Usage:
#   source kv260/board/setup_env.sh
#   bash kv260/board/run_streamlit.sh              # default: filip profile
#   bash kv260/board/run_streamlit.sh route_a_itm
#   bash kv260/board/run_streamlit.sh rn50_only

set -euo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"

# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

PROFILE="${1:-filip}"
PORT="${STREAMLIT_PORT:-8501}"

case "${PROFILE}" in
  filip)           CONFIG_FILE="config/kria_filip_rn50.yaml" ;;
  route_a_itm|itm) CONFIG_FILE="config/kria_clip_blip1_safe.yaml" ;;
  rn50_only|rn50)  CONFIG_FILE="config/kria_clip_rn50.yaml" ;;
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Use: filip | route_a_itm | rn50_only"
    exit 1
    ;;
esac

export CONFIG="${CONFIG_FILE}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "NLVS Streamlit — profile=${PROFILE} CONFIG=${CONFIG} port=${PORT}"
_board_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
[[ -z "${_board_ip}" ]] && _board_ip="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1); exit}')"
[[ -z "${_board_ip}" ]] && _board_ip="192.168.1.42"
echo "Open: http://${_board_ip}:${PORT}"

exec "${PYTHON:-python3}" -m streamlit run "${NLVS_ROOT}/app.py" \
  --server.address 0.0.0.0 \
  --server.port "${PORT}" \
  --server.headless true \
  --browser.gatherUsageStats false
