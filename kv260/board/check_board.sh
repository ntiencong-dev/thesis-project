#!/usr/bin/env bash
# Quick connectivity + DPU sanity check on KV260 (run on board).
#
#   bash kv260/board/check_board.sh

set -euo pipefail

KV260_KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${KV260_KIT}/board.env" ]]; then
  # shellcheck disable=SC1091
  source "${KV260_KIT}/board.env"
fi

echo "=== KV260 board check ==="
echo "hostname : $(hostname)"
echo "user     : $(whoami)"
echo "pwd      : $(pwd)"

if command -v ifconfig &>/dev/null; then
  echo "eth0 ip  : $(ifconfig eth0 2>/dev/null | awk '/inet /{print $2}' | head -1)"
fi

ARCH="${HOME}/smartcam_arch.json"
[[ -f "${ARCH}" ]] || ARCH="${KV260_KIT}/arch.json"
if [[ -f "${ARCH}" ]]; then
  echo "arch     : ${ARCH}"
  grep -m1 fingerprint "${ARCH}" || true
else
  echo "WARN     : no smartcam_arch.json found"
fi

for fw in \
  "${KV260_XCLBIN:-/opt/xilinx/kv260-smartcam/kv260-smartcam.xclbin}" \
  /opt/xilinx/kv260-smartcam/kv260-smartcam.xclbin; do
  if [[ -f "${fw}" ]]; then
    echo "xclbin   : ${fw}"
    break
  fi
done

if command -v xdputil &>/dev/null; then
  echo "--- xdputil query ---"
  xdputil query 2>/dev/null | head -20 || true
fi

if python3 -c "import vart, xir" 2>/dev/null; then
  echo "vart     : OK"
else
  echo "vart     : NOT FOUND (source kv260/board/setup_env.sh)"
fi

echo "=== done ==="
