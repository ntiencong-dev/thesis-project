#!/usr/bin/env bash
# Install open_clip into project-local .pydeps without shadowing conda torch/numpy.
set -eo pipefail
source /opt/vitis_ai/conda/etc/profile.d/conda.sh
conda activate vitis-ai-pytorch
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEPS="${ROOT}/.pydeps"
export PYTHONPATH="${DEPS}:${PYTHONPATH:-}"
python -c "import open_clip" 2>/dev/null && exit 0
mkdir -p "${DEPS}"
# Only pure-python / safe wheels — never install torch/numpy into .pydeps (breaks nndct).
pip install -q -t "${DEPS}" --no-deps ftfy "regex==2022.10.31" wcwidth
pip install -q -t "${DEPS}" --no-deps open_clip_torch==2.10.1
PYTHONPATH="${DEPS}:${PYTHONPATH}" python -c "import open_clip; open_clip.create_model('RN50'); print('[setup_gpu_deps] open_clip OK')"
