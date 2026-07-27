#!/usr/bin/env bash
# Sync clip_rn50_diag to forai.cloud and start BLIP vision PTQ pipeline.
# Usage (WSL):
#   export CLOUD_HOST=root@hn1.forai.cloud
#   export CLOUD_PORT=20101
#   bash scripts/cloud_blip1_run.sh

set -eo pipefail

CLOUD_HOST="${CLOUD_HOST:-root@hn1.forai.cloud}"
CLOUD_PORT="${CLOUD_PORT:-20101}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -p "${CLOUD_PORT}")
[[ -n "${CLOUD_SSH_KEY:-}" ]] && SSH_OPTS+=(-i "${CLOUD_SSH_KEY}" -o IdentitiesOnly=yes)

DIAG="/home/tienc/clip_rn50_diag"
REMOTE_ROOT="/root/clip_rn50_diag"

echo "=== SSH test ==="
ssh "${SSH_OPTS[@]}" "${CLOUD_HOST}" 'nvidia-smi -L; free -h; df -h /'

echo "=== Rsync clip_rn50_diag (exclude large logs) ==="
rsync -avz --progress -e "ssh ${SSH_OPTS[*]}" \
  --exclude='.git/' \
  --exclude='results/logs/*.log' \
  --exclude='results/quantize_vision/deploy_check_data_int/' \
  "${DIAG}/" "${CLOUD_HOST}:${REMOTE_ROOT}/"

echo "=== Rsync HF cache (optional, skip if exists) ==="
rsync -avz --progress -e "ssh ${SSH_OPTS[*]}" \
  /home/tienc/.cache/huggingface/ "${CLOUD_HOST}:/root/.cache/huggingface/" || true

echo "=== Start pipeline on cloud ==="
ssh "${SSH_OPTS[@]}" "${CLOUD_HOST}" bash -s <<'REMOTE'
set -eo pipefail
cd /root/clip_rn50_diag/blip1_itm
chmod +x scripts/cloud_bootstrap.sh
export CALIB_SUBSET=5000 FAST_FINETUNE_SUBSET=1000 FROM_STEP=build_calib
nohup bash scripts/cloud_bootstrap.sh > results/logs/cloud_launcher.log 2>&1 &
echo "Started PID=$!"
sleep 2
tail -20 results/logs/cloud_launcher.log 2>/dev/null || true
cat results/pipeline_status.json 2>/dev/null || true
REMOTE

echo ""
echo "Monitor: ssh -p ${CLOUD_PORT} ${CLOUD_HOST} 'tail -f /root/clip_rn50_diag/blip1_itm/results/logs/cloud_launcher.log'"
