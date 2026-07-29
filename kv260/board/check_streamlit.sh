#!/usr/bin/env bash
# Diagnose Streamlit UI on KV260 (run ON board after: source kv260/board/setup_env.sh)
set -uo pipefail

NLVS_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${NLVS_ROOT}"
# shellcheck disable=SC1091
source "${NLVS_ROOT}/kv260/board/setup_env.sh"

PORT="${STREAMLIT_PORT:-8501}"
echo "=== Streamlit preflight (KV260) ==="
echo "arch:     $(uname -m)"
echo "NLVS_ROOT: ${NLVS_ROOT}"
echo "PORT:     ${PORT}"
echo ""

_fail=0
_check() {
  if "$@"; then
    echo "  OK   $*"
  else
    echo "  FAIL $*"
    _fail=1
  fi
}

_check test -f "${NLVS_ROOT}/app.py"
_check test -d "${NLVS_ROOT}/src"

PY=""
for cand in "${PYTHON:-}" "${NLVS_ROOT}/venv/bin/python3" python3; do
  [[ -z "${cand}" ]] && continue
  if command -v "${cand}" &>/dev/null && "${cand}" -c "import streamlit" 2>/dev/null; then
    PY="${cand}"
    break
  fi
done

if [[ -z "${PY}" ]]; then
  echo "  FAIL no python with streamlit (try: pip3 install --user 'streamlit>=1.28')"
  _fail=1
else
  echo "  OK   python=${PY} ($(${PY} --version 2>&1))"
  echo "  OK   streamlit=$(${PY} -m streamlit --version 2>&1)"
fi

for mod in cv2 yaml numpy streamlit; do
  if [[ -n "${PY}" ]] && "${PY}" -c "import ${mod}" 2>/dev/null; then
    echo "  OK   import ${mod}"
  else
    echo "  FAIL import ${mod}"
    _fail=1
  fi
done

if [[ -n "${PY}" ]]; then
  if "${PY}" -c "
import sys
sys.path.insert(0, '${NLVS_ROOT}')
from src.config_loader import normalize_config
from src.searcher import NLVideoSearcher
print('searcher import OK')
" 2>/dev/null; then
    echo "  OK   import src.searcher"
  else
    echo "  FAIL import src.searcher (see traceback below)"
    _fail=1
    "${PY}" -c "
import sys
sys.path.insert(0, '${NLVS_ROOT}')
from src.searcher import NLVideoSearcher
" 2>&1 | tail -5
  fi
fi

if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
  echo "  WARN port ${PORT} already in use:"
  ss -tlnp 2>/dev/null | grep ":${PORT} " || true
else
  echo "  OK   port ${PORT} free"
fi

echo ""
if [[ "${_fail}" -ne 0 ]]; then
  echo "Fix failures above, then:"
  echo "  bash kv260/board/run_streamlit.sh filip"
  exit 1
fi
echo "Preflight passed. Start UI:"
echo "  bash kv260/board/run_streamlit.sh filip"
exit 0
