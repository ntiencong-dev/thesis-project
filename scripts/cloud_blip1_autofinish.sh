#!/usr/bin/env bash
# Poll cloud BLIP-1 pipeline until compile.done, then rsync artifacts to WSL + thesis-project.
#
# Usage:
#   bash scripts/cloud_blip1_autofinish.sh
#
# Requires SSH_ASKPASS for password auth (see /tmp/ssh_askpass_blip.sh).

set -euo pipefail

export SSH_ASKPASS="${SSH_ASKPASS:-/tmp/ssh_askpass_blip.sh}"
export SSH_ASKPASS_REQUIRE=force
export DISPLAY="${DISPLAY:-:0}"

CLOUD_HOST="${CLOUD_HOST:-root@hn1.forai.cloud}"
CLOUD_PORT="${CLOUD_PORT:-20101}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -p "${CLOUD_PORT}")
RSYNC_SSH="ssh ${SSH_OPTS[*]}"

REMOTE_ROOT="/root/clip_rn50_diag/blip1_itm"
LOCAL_BLIP="/home/tienc/clip_rn50_diag/blip1_itm"
THESIS="/home/tienc/thesis-project"
LOG="${THESIS}/logs/sessions/autofinish_blip1_$(date +%Y%m%d_%H%M%S).log"
POLL_SEC="${POLL_SEC:-120}"
MAX_POLLS="${MAX_POLLS:-720}"  # 24h @ 2min

mkdir -p "${THESIS}/logs/sessions"
mkdir -p "${LOCAL_BLIP}/compiled_vision" "${LOCAL_BLIP}/results/quantize_vision"

log() { echo "[$(date -Iseconds)] $*" | tee -a "${LOG}"; }

ssh_cloud() {
  ssh "${SSH_OPTS[@]}" "${CLOUD_HOST}" "$@"
}

remote_status() {
  ssh_cloud bash -s <<'REMOTE'
set -euo pipefail
R=/root/clip_rn50_diag/blip1_itm
date '+%Y-%m-%d %H:%M:%S'
for s in adaquant_test vision_deploy compile; do
  [[ -f "${R}/results/checkpoints/${s}.done" ]] && echo "${s}=DONE" || echo "${s}=PENDING"
done
if [[ -f "${R}/results/pipeline_status.json" ]]; then
  python3 -c "import json; d=json.load(open('${R}/results/pipeline_status.json')); print('phase='+d.get('phase','?'), 'detail='+d.get('detail',''))"
fi
ps aux | grep -E 'quant_vision|vai_c_xir|run_pipeline|run_monitored' | grep -v grep | awk '{print "proc:",$11,$12,$13,$14,$15,$16,$17}' | head -2 || echo "proc: idle"
REMOTE
}

maybe_resume_pipeline() {
  local adaquant_test vision_deploy compile
  adaquant_test="$(ssh_cloud "test -f ${REMOTE_ROOT}/results/checkpoints/adaquant_test.done && echo yes || echo no")"
  vision_deploy="$(ssh_cloud "test -f ${REMOTE_ROOT}/results/checkpoints/vision_deploy.done && echo yes || echo no")"
  compile="$(ssh_cloud "test -f ${REMOTE_ROOT}/results/checkpoints/compile.done && echo yes || echo no")"

  if [[ "${adaquant_test}" == "yes" && "${compile}" == "no" ]]; then
    local running
    running="$(ssh_cloud "ps aux | grep -E 'quant_vision|vai_c_xir|run_pipeline' | grep -v grep | wc -l" || echo 0)"
    if [[ "${running}" -eq 0 ]]; then
      log "Pipeline idle after adaquant_test — resuming from vision_deploy on cloud"
      ssh_cloud bash -s <<'REMOTE'
set -eo pipefail
cd /root/clip_rn50_diag/blip1_itm
export CALIB_SUBSET=5000 FAST_FINETUNE_SUBSET=1000 FROM_STEP=vision_deploy
export BLIP_DEVICE=cuda OMP_NUM_THREADS=16 DOCKER_SHM_SIZE=16g
nohup bash scripts/cloud_bootstrap.sh >> results/logs/autofinish_resume.log 2>&1 &
echo "resume_pid=$!"
REMOTE
    fi
  fi
}

pull_artifacts() {
  log "Rsync BLIP vision artifacts cloud -> WSL"
  rsync -avz --progress -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/compiled_vision/" \
    "${LOCAL_BLIP}/compiled_vision/"

  rsync -avz --progress -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/quantize_vision/"*_int.xmodel \
    "${LOCAL_BLIP}/results/quantize_vision/" 2>/dev/null || true

  for f in blip1_vision_proj.pt bias_corr.pth quant_info.json BlipVisionModel.py param.pth; do
    rsync -avz -e "${RSYNC_SSH}" \
      "${CLOUD_HOST}:${REMOTE_ROOT}/results/quantize_vision/${f}" \
      "${LOCAL_BLIP}/results/quantize_vision/" 2>/dev/null || true
  done

  rsync -avz -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/metrics.json" \
    "${LOCAL_BLIP}/results/metrics.json" 2>/dev/null || true

  rsync -avz -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/logs/04c_adaquant_test_"*.log \
    "${LOCAL_BLIP}/results/logs/" 2>/dev/null || true

  rsync -avz -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/logs/05_vision_deploy_"*.log \
    "${LOCAL_BLIP}/results/logs/" 2>/dev/null || true

  rsync -avz -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/logs/07_compile_"*.log \
    "${LOCAL_BLIP}/results/logs/" 2>/dev/null || true

  # AWQ BERT (if present on cloud)
  rsync -avz -e "${RSYNC_SSH}" \
    "${CLOUD_HOST}:${REMOTE_ROOT}/results/awq_bert/" \
    "${LOCAL_BLIP}/results/awq_bert/" 2>/dev/null || true

  log "sync_to_thesis.sh"
  bash "${LOCAL_BLIP}/sync_to_thesis.sh" "${THESIS}"

  # Copy AWQ to exported_models if available
  if [[ -f "${LOCAL_BLIP}/results/awq_bert/blip1_bert_awq.pt" ]]; then
    mkdir -p "${THESIS}/exported_models/blip1_bert_awq_int4"
    cp -f "${LOCAL_BLIP}/results/awq_bert/blip1_bert_awq.pt" \
      "${THESIS}/exported_models/blip1_bert_awq_int4/"
    log "Copied blip1_bert_awq.pt -> exported_models/"
  fi
}

verify_local() {
  log "=== Local artifact verification ==="
  ls -lah "${LOCAL_BLIP}/compiled_vision/"*.xmodel 2>/dev/null | tee -a "${LOG}" || log "WARN: no compiled xmodel"
  ls -lah "${THESIS}/quantized/blip1/compiled/"*.xmodel 2>/dev/null | tee -a "${LOG}" || log "WARN: thesis compiled missing"
  ls -lah "${THESIS}/quantized/blip1/blip1_vision_proj.pt" 2>/dev/null | tee -a "${LOG}" || true
  if [[ -f "${THESIS}/quantized/blip1/pipeline_metrics.json" ]]; then
    python3 - <<'PY' | tee -a "${LOG}"
import json
d = json.load(open("/home/tienc/thesis-project/quantized/blip1/pipeline_metrics.json"))
for k in ("vision_test", "adaquant_test"):
    if k in d:
        print(f"{k}: {d[k]}")
PY
  fi
}

log "=== cloud_blip1_autofinish start ==="
log "Poll every ${POLL_SEC}s (max ${MAX_POLLS} polls)"

for i in $(seq 1 "${MAX_POLLS}"); do
  STATUS="$(remote_status 2>/dev/null || echo SSH_FAIL)"
  log "poll#${i}"
  echo "${STATUS}" | tee -a "${LOG}"

  if echo "${STATUS}" | grep -q "compile=DONE"; then
    log "compile.done detected — pulling artifacts"
    pull_artifacts
    verify_local
    log "=== SUCCESS: BLIP-1 compiled xmodel ready for KV260 ==="
    log "Config: blip1_xmodel_path: quantized/blip1/compiled/blip1_vision.xmodel"
    exit 0
  fi

  if echo "${STATUS}" | grep -q "adaquant_test=DONE"; then
    maybe_resume_pipeline
  fi

  if echo "${STATUS}" | grep -q "phase=failed"; then
    log "ERROR: pipeline failed on cloud — check ${REMOTE_ROOT}/results/logs/"
    exit 1
  fi

  sleep "${POLL_SEC}"
done

log "ERROR: timeout waiting for compile.done"
exit 1
