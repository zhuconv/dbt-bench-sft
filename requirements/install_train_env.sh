#!/bin/bash
# Create the training venv the way lora-rs-v1's was made (uv, Python 3.12, torch 2.10.0+cu128).
#   VENV=<dir>        venv to create (default: ./.venv-train)
#   PYTHON=<python>   interpreter or version for `uv venv --python` (default: 3.12; lora-rs-v1 used 3.12.12)
# Writes the resolved set to $VENV/requirements.freeze.txt; compare it with
# requirements/train-freeze-aarch64.txt, the venv that trained lora-rs-v1.
set -x
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV=${VENV:-$PWD/.venv-train}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-900} UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4} UV_LINK_MODE=${UV_LINK_MODE:-copy}
set -e
uv venv --python ${PYTHON:-3.12} $VENV
V=$VENV/bin/python
uv pip install --python $V --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0+cu128"
echo "torch==2.10.0+cu128" > $VENV/torch-constraint.txt
uv pip install --python $V -c $VENV/torch-constraint.txt \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r $HERE/train.txt
$V -c "import torch,transformers,peft,fla;print('VERS',torch.__version__,transformers.__version__,peft.__version__,fla.__version__)"
uv pip freeze --python $V > $VENV/requirements.freeze.txt
echo INSTALL_DONE
