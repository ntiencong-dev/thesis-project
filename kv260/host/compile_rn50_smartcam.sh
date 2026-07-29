#!/usr/bin/env bash
# Fetch SmartCam DPU fingerprint from board and compile RN50 for P3.
#
#   export KV260_HOST=petalinux@192.168.1.42
#   bash kv260/host/compile_rn50_smartcam.sh
#
# Board must have kv260-smartcam loaded:
#   sudo xmutil loadapp kv260-smartcam

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CURSOR="${CLIP_RN50_CURSOR:-/home/tienc/clip_rn50_diag/cursor}"
HOST="${KV260_HOST:-petalinux@192.168.1.42}"
ARCH_JSON="${REPO_ROOT}/arch/kv260_smartcam_board.json"
DOCKER="${VITIS_DOCKER:-blip1_compile}"

mkdir -p "${REPO_ROOT}/arch"

echo "[1] xdputil query from ${HOST} (SmartCam must be loaded)"
FP="$(ssh -o ConnectTimeout=10 "${HOST}" 'xdputil query 2>/dev/null' | python3 -c 'import json,sys; print(json.load(sys.stdin)["kernels"][0]["fingerprint"])')"
echo "    fingerprint=${FP}"
printf '%s\n' "{\"fingerprint\": \"${FP}\"}" > "${ARCH_JSON}"

echo "[2] compile in Docker ${DOCKER}"
docker cp "${ARCH_JSON}" "${DOCKER}:/tmp/smartcam_board_arch.json"
docker exec "${DOCKER}" bash -lc \
  "source /opt/vitis_ai/conda/etc/profile.d/conda.sh && conda activate vitis-ai-pytorch && \
   cd /workspace/clip_rn50_diag/cursor && \
   bash compile_smartcam_from_board_arch.sh /tmp/smartcam_board_arch.json"

echo "[3] sync to thesis-project"
docker cp "${DOCKER}:/workspace/clip_rn50_diag/cursor/compiled_trunk_smartcam/clip_rn50_smartcam.xmodel" \
  "${REPO_ROOT}/quantized/rn50/compiled/clip_rn50_smartcam.xmodel"
docker cp "${DOCKER}:/workspace/clip_rn50_diag/cursor/compiled_trunk_smartcam/meta.json" \
  "${REPO_ROOT}/quantized/rn50/compiled/clip_rn50_smartcam.meta.json" 2>/dev/null || true

echo "OK: ${REPO_ROOT}/quantized/rn50/compiled/clip_rn50_smartcam.xmodel"
echo "Board: bash kv260/rsync_to_board.sh && bash kv260/board/run_e2e_p3_bench.sh data/indoor_03.mp4 config/kria_clip_rn50_p3_smartcam.yaml"
