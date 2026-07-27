#!/usr/bin/env bash
# Sync quantization artifacts, configs, and board scripts to Kria KV260.
#
# Usage (defaults from kv260/board.env):
#   bash kv260/rsync_to_board.sh
#
# Override:
#   KV260_HOST=petalinux@192.168.1.42 KV260_DIR=/home/petalinux/nlvs bash kv260/rsync_to_board.sh
#
# Optional:
#   DRY_RUN=1 bash kv260/rsync_to_board.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/board.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/board.env"
fi

KV260_HOST="${KV260_HOST:-petalinux@192.168.1.42}"
KV260_DIR="${KV260_DIR:-/home/petalinux/nlvs}"
RSYNC_OPTS=(-avz --progress)
[[ "${DRY_RUN:-0}" == "1" ]] && RSYNC_OPTS+=(-n --verbose)

echo "============================================================"
echo "  Rsync NLVS artifacts → KV260"
echo "  Host : ${KV260_HOST}"
echo "  Dest : ${KV260_DIR}"
echo "  From : ${REPO_ROOT}"
echo "============================================================"

ssh -o ConnectTimeout=5 "${KV260_HOST}" "mkdir -p ${KV260_DIR}/{quantized,exported_models,model_cache,results,config,scripts,kv260,src,api,logs}"

# --- Quantized xmodels + CPU weights ----------------------------------------
for sub in rn50 blip1; do
  if [[ -d "${REPO_ROOT}/quantized/${sub}" ]]; then
    echo "[rsync] quantized/${sub}/"
    rsync "${RSYNC_OPTS[@]}" \
      "${REPO_ROOT}/quantized/${sub}/" \
      "${KV260_HOST}:${KV260_DIR}/quantized/${sub}/"
  else
    echo "[skip] quantized/${sub}/ not found locally"
  fi
done

# --- CLIP RN50 text weights (FP32 until AWQ exported) ------------------------
if [[ -f "${REPO_ROOT}/model_cache/RN50.pt" ]]; then
  echo "[rsync] model_cache/RN50.pt"
  rsync "${RSYNC_OPTS[@]}" \
    "${REPO_ROOT}/model_cache/RN50.pt" \
    "${KV260_HOST}:${KV260_DIR}/model_cache/"
else
  echo "[skip] model_cache/RN50.pt — text encoder will download on first run"
fi

# --- AWQ / projection / reference embeddings --------------------------------
if [[ -d "${REPO_ROOT}/exported_models" ]]; then
  echo "[rsync] exported_models/"
  rsync "${RSYNC_OPTS[@]}" \
    "${REPO_ROOT}/exported_models/" \
    "${KV260_HOST}:${KV260_DIR}/exported_models/"
fi

# --- Scripts (benchmark Route A, memory profile, index) ---------------------
if [[ -d "${REPO_ROOT}/scripts" ]]; then
  echo "[rsync] scripts/"
  rsync "${RSYNC_OPTS[@]}" \
    --exclude '__pycache__' --exclude '*.pyc' \
    "${REPO_ROOT}/scripts/" \
    "${KV260_HOST}:${KV260_DIR}/scripts/"
fi

for f in index_video.py requirements.txt; do
  if [[ -f "${REPO_ROOT}/${f}" ]]; then
    echo "[rsync] ${f}"
    rsync "${RSYNC_OPTS[@]}" "${REPO_ROOT}/${f}" "${KV260_HOST}:${KV260_DIR}/"
  fi
done

# --- KV260 kit (board scripts + benchmark) ------------------------------------
echo "[rsync] kv260/"
rsync "${RSYNC_OPTS[@]}" \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "${SCRIPT_DIR}/" \
  "${KV260_HOST}:${KV260_DIR}/kv260/"

# --- Config (Route A safe + all kria_*.yaml) ---------------------------------
if [[ -d "${REPO_ROOT}/config" ]]; then
  echo "[rsync] config/kria_*.yaml"
  rsync "${RSYNC_OPTS[@]}" \
    "${REPO_ROOT}/config/kria_"*.yaml \
    "${KV260_HOST}:${KV260_DIR}/config/"
fi
# Legacy kv260/config copies (if present)
for f in kria_blip1.yaml kria_clip_rn50.yaml kria_clip_blip1.yaml; do
  if [[ -f "${SCRIPT_DIR}/config/${f}" ]]; then
    echo "[rsync] kv260/config/${f}"
    rsync "${RSYNC_OPTS[@]}" \
      "${SCRIPT_DIR}/config/${f}" \
      "${KV260_HOST}:${KV260_DIR}/config/${f}"
  fi
done

# --- NLVS runtime (KriaEngine + API for on-board benchmarks) ------------------
for d in src api; do
  if [[ -d "${REPO_ROOT}/${d}" ]]; then
    echo "[rsync] ${d}/"
    rsync "${RSYNC_OPTS[@]}" \
      --exclude '__pycache__' --exclude '*.pyc' \
      "${REPO_ROOT}/${d}/" \
      "${KV260_HOST}:${KV260_DIR}/${d}/"
  fi
done

# --- DPU arch (prefer full smartcam_arch.json from xdputil on this board) -----
ARCH_SRC="${REPO_ROOT}/${KV260_COMPILE_ARCH:-arch/kv260_arch.json}"
if [[ ! -f "${ARCH_SRC}" ]]; then
  ARCH_SRC="${SCRIPT_DIR}/arch.json"
fi
if [[ -f "${ARCH_SRC}" ]] && grep -q '"kernels"' "${ARCH_SRC}"; then
  echo "[WARN] ${ARCH_SRC} is xdputil format — using kv260/arch.json for rsync reference only"
  ARCH_SRC="${SCRIPT_DIR}/arch.json"
fi
echo "[rsync] arch → kv260/arch.json  (from $(basename "${ARCH_SRC}"))"
rsync "${RSYNC_OPTS[@]}" \
  "${ARCH_SRC}" \
  "${KV260_HOST}:${KV260_DIR}/kv260/arch.json"

# --- board.env (reference on target) ------------------------------------------
rsync "${RSYNC_OPTS[@]}" \
  "${SCRIPT_DIR}/board.env" \
  "${KV260_HOST}:${KV260_DIR}/kv260/board.env" 2>/dev/null || true

echo ""
echo "Done. On board:"
echo "  ssh ${KV260_HOST}"
echo "  cd ${KV260_DIR} && source kv260/board/setup_env.sh"
echo "  python3 kv260/board/smoke_test_dpu.py"
echo "  bash kv260/board/run_benchmark.sh route_a"
