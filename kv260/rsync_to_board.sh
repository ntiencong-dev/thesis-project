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
#
# SSH password: prompted once per run (ControlMaster multiplexing).
# Zero prompts: ssh-copy-id petalinux@192.168.1.42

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

# --- SSH multiplexing: one password prompt for the whole script ----------------
_SSH_CTL_DIR="${TMPDIR:-/tmp}/nlvs-rsync-$$"
mkdir -p "${_SSH_CTL_DIR}"
_SSH_CTL="${_SSH_CTL_DIR}/master"

_SSH_OPTS=(
  -o ConnectTimeout=10
  -o ControlMaster=auto
  -o "ControlPath=${_SSH_CTL}"
  -o ControlPersist=120
)

_RSYNC_SSH="ssh ${_SSH_OPTS[*]}"

_ssh_close() {
  ssh "${_SSH_OPTS[@]}" -O exit "${KV260_HOST}" 2>/dev/null || true
  rm -rf "${_SSH_CTL_DIR}"
}
trap _ssh_close EXIT INT TERM

_remote() {
  ssh "${_SSH_OPTS[@]}" "${KV260_HOST}" "$@"
}

_rsync() {
  rsync "${RSYNC_OPTS[@]}" -e "${_RSYNC_SSH}" "$@"
}

echo "============================================================"
echo "  Rsync NLVS artifacts → KV260"
echo "  Host : ${KV260_HOST}"
echo "  Dest : ${KV260_DIR}"
echo "  From : ${REPO_ROOT}"
echo "  SSH  : single password prompt (ControlMaster)"
echo "============================================================"

# First connection — password asked here only
_remote "mkdir -p ${KV260_DIR}/{quantized,exported_models,model_cache,results,config,scripts,kv260,src,api,logs,.streamlit}"

# --- Quantized xmodels + CPU weights ----------------------------------------
for sub in rn50 blip1; do
  if [[ -d "${REPO_ROOT}/quantized/${sub}" ]]; then
    echo "[rsync] quantized/${sub}/"
    _rsync \
      "${REPO_ROOT}/quantized/${sub}/" \
      "${KV260_HOST}:${KV260_DIR}/quantized/${sub}/"
  else
    echo "[skip] quantized/${sub}/ not found locally"
  fi
done

# --- CLIP RN50 text weights (FP32 until AWQ exported) ------------------------
if [[ -f "${REPO_ROOT}/model_cache/RN50.pt" ]]; then
  echo "[rsync] model_cache/RN50.pt"
  _rsync \
    "${REPO_ROOT}/model_cache/RN50.pt" \
    "${KV260_HOST}:${KV260_DIR}/model_cache/"
else
  echo "[skip] model_cache/RN50.pt — text encoder will download on first run"
fi

# --- AWQ / projection / reference embeddings --------------------------------
if [[ -d "${REPO_ROOT}/exported_models" ]]; then
  echo "[rsync] exported_models/"
  _rsync \
    "${REPO_ROOT}/exported_models/" \
    "${KV260_HOST}:${KV260_DIR}/exported_models/"
fi

# --- Scripts (benchmark Route A, memory profile, index) ---------------------
if [[ -d "${REPO_ROOT}/scripts" ]]; then
  echo "[rsync] scripts/"
  _rsync \
    --exclude '__pycache__' --exclude '*.pyc' \
    "${REPO_ROOT}/scripts/" \
    "${KV260_HOST}:${KV260_DIR}/scripts/"
fi

for f in index_video.py app.py streamlit_smoke.py requirements.txt; do
  if [[ -f "${REPO_ROOT}/${f}" ]]; then
    echo "[rsync] ${f}"
    _rsync "${REPO_ROOT}/${f}" "${KV260_HOST}:${KV260_DIR}/"
  fi
done

if [[ -f "${REPO_ROOT}/.streamlit/config.toml" ]]; then
  echo "[rsync] .streamlit/config.toml"
  _rsync \
    "${REPO_ROOT}/.streamlit/config.toml" \
    "${KV260_HOST}:${KV260_DIR}/.streamlit/"
fi

# --- KV260 kit (board scripts + benchmark) ------------------------------------
echo "[rsync] kv260/"
_rsync \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "${SCRIPT_DIR}/" \
  "${KV260_HOST}:${KV260_DIR}/kv260/"

# --- Config (Route A safe + all kria_*.yaml) ---------------------------------
if [[ -d "${REPO_ROOT}/config" ]]; then
  echo "[rsync] config/kria_*.yaml"
  # shellcheck disable=SC2086
  _rsync \
    "${REPO_ROOT}/config/kria_"*.yaml \
    "${KV260_HOST}:${KV260_DIR}/config/"
fi
# Legacy kv260/config copies (if present)
for f in kria_blip1.yaml kria_clip_rn50.yaml kria_clip_blip1.yaml; do
  if [[ -f "${SCRIPT_DIR}/config/${f}" ]]; then
    echo "[rsync] kv260/config/${f}"
    _rsync \
      "${SCRIPT_DIR}/config/${f}" \
      "${KV260_HOST}:${KV260_DIR}/config/${f}"
  fi
done

# --- NLVS runtime (KriaEngine + API for on-board benchmarks) ------------------
for d in src api; do
  if [[ -d "${REPO_ROOT}/${d}" ]]; then
    echo "[rsync] ${d}/"
    _rsync \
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
_rsync \
  "${ARCH_SRC}" \
  "${KV260_HOST}:${KV260_DIR}/kv260/arch.json"

# --- board.env (reference on target) ------------------------------------------
if [[ -f "${SCRIPT_DIR}/board.env" ]]; then
  echo "[rsync] kv260/board.env"
  _rsync \
    "${SCRIPT_DIR}/board.env" \
    "${KV260_HOST}:${KV260_DIR}/kv260/board.env"
fi

echo ""
echo "Done. On board:"
echo "  ssh ${KV260_HOST}"
echo "  cd ${KV260_DIR} && source kv260/board/setup_env.sh"
echo "  python3 kv260/board/smoke_test_dpu.py"
echo "  bash kv260/board/run_benchmark.sh route_a"
echo "  bash kv260/board/run_streamlit.sh filip   # UI on board → http://<board-ip>:8501"
