#!/usr/bin/env bash
# Source on KV260 before running benchmarks or smoke tests.
#
#   cd /home/petalinux/nlvs
#   source kv260/board/setup_env.sh

KV260_KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NLVS_ROOT="$(cd "${KV260_KIT}/.." && pwd)"
export NLVS_ROOT
export PYTHONPATH="${NLVS_ROOT}:${PYTHONPATH:-}"
export CONFIG="${CONFIG:-config/kria_blip1.yaml}"

# Prefer project venv (thesis-project/venv) over system or an unrelated venv.
if [[ -x "${NLVS_ROOT}/venv/bin/python3" ]]; then
  export PYTHON="${NLVS_ROOT}/venv/bin/python3"
else
  export PYTHON="${PYTHON:-python3}"
fi

# Optional board profile (synced by rsync_to_board.sh)
if [[ -f "${KV260_KIT}/board.env" ]]; then
  # shellcheck disable=SC1091
  source "${KV260_KIT}/board.env"
fi

# VART / DPU — prefer /etc/vart.conf (Petalinux benchmark image), then common paths
if [[ -z "${XLNX_VART_FIRMWARE:-}" ]] && [[ -f /etc/vart.conf ]]; then
  _vart_fw="$(awk -F': *' '/^[[:space:]]*firmware:/ {print $2; exit}' /etc/vart.conf)"
  if [[ -n "${_vart_fw}" ]] && [[ -f "${_vart_fw}" ]]; then
    export XLNX_VART_FIRMWARE="${_vart_fw}"
  fi
fi
if [[ -z "${XLNX_VART_FIRMWARE:-}" ]]; then
  for fw in \
    "${KV260_XCLBIN:-}" \
    /lib/firmware/xilinx/kv260-benchmark-b4096/kv260-benchmark-b4096.xclbin \
    /opt/xilinx/kv260-smartcam/kv260-smartcam.xclbin \
    /usr/lib/firmware/xilinx/kv260-smartcam/kv260-smartcam.xclbin \
    "${HOME}/kv260-smartcam.xclbin"; do
    if [[ -n "${fw}" ]] && [[ -f "${fw}" ]]; then
      export XLNX_VART_FIRMWARE="${fw}"
      break
    fi
  done
fi

# Vitis AI runtime libraries (Petalinux 2022.2 starter image)
for libdir in /usr/lib /usr/local/lib; do
  if [[ -d "${libdir}" ]]; then
    export LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH:-}"
  fi
done
if [[ -d /opt/vitis_ai/lib ]]; then
  export LD_LIBRARY_PATH="/opt/vitis_ai/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ -f /etc/vitis_ai.conf ]]; then
  # shellcheck disable=SC1091
  source /etc/vitis_ai.conf 2>/dev/null || true
fi

# OpenBLAS — use all A53 cores for RN50 AttentionPool GEMM
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "${NLVS_ROOT}/results"

echo "NLVS_ROOT=${NLVS_ROOT}"
echo "KV260 board profile: ${KV260_HOST:-local} → ${KV260_DIR:-${NLVS_ROOT}}"
if [[ -n "${XLNX_VART_FIRMWARE:-}" ]]; then
  echo "XLNX_VART_FIRMWARE=${XLNX_VART_FIRMWARE}"
else
  echo "WARN: XLNX_VART_FIRMWARE not set — DPU inference may fail"
  echo "      Expected: /opt/xilinx/kv260-smartcam/kv260-smartcam.xclbin"
fi
echo "Default CONFIG=${CONFIG}"
