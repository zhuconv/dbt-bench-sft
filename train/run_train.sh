#!/bin/bash
# usage: run_train.sh <run-name> [extra train.py args...]
# Runs 4-way data parallel on the local node (lora-rs-v1: one node with 4x GB200).
#   RUNS_DIR=<dir>   <run-name>/ is created here (default: ./runs)
#   NPROC=4          GPUs on this node
#   TORCHRUN=<path>  torchrun of the training venv (default: torchrun on PATH)
# Sources train/env.sh, which needs MODEL_SNAPSHOT.
set -x
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source $HERE/env.sh || exit 1
RUN=$1; shift
OUT=${RUNS_DIR:-$PWD/runs}/$RUN
mkdir -p $OUT
exec ${TORCHRUN:-torchrun} --standalone --nproc_per_node ${NPROC:-4} \
  --log-dir $OUT/torchrun-logs --redirects 3 --tee 3 \
  $HERE/train.py --out $OUT "$@"
