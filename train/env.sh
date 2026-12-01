# shellcheck shell=bash
# Source this before training (bash). These are the settings lora-rs-v1 ran with
# (4x GB200, aarch64, torch 2.10.0+cu128); the paths are yours to set.
#   MODEL_SNAPSHOT  local snapshot of Qwen/Qwen3.6-35B-A3B at revision
#                   995ad96eacd98c81ed38be0c5b274b04031597b0 (required)
#   CUDA_HOME       a CUDA toolkit, only for kernels compiled at run time (optional)
#   DBT_SFT_CACHE   Triton and inductor caches (default: ${TMPDIR:-/tmp}/dbt-sft-cache)
#   PY              python of the training venv (default: python)
if [ -z "${MODEL_SNAPSHOT:-}" ]; then
  echo "set MODEL_SNAPSHOT to a local snapshot of Qwen/Qwen3.6-35B-A3B" \
       "(revision 995ad96eacd98c81ed38be0c5b274b04031597b0)" >&2
  return 1 2>/dev/null || exit 1
fi
export MODEL_SNAPSHOT
if [ -n "${CUDA_HOME:-}" ]; then
  export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
fi
# NOTE: do NOT put $CUDA_HOME/lib64 on LD_LIBRARY_PATH when it is a newer CUDA than torch's
# (lora-rs-v1: a CUDA 12.9 toolkit next to torch cu128) -- it shadows the cublas 12.8 that
# torch ships and every (strided-batched) GEMM then fails with CUBLAS_STATUS_INVALID_VALUE.
# nvcc only needs CUDA_HOME/PATH.
DBT_SFT_CACHE=${DBT_SFT_CACHE:-${TMPDIR:-/tmp}/dbt-sft-cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$DBT_SFT_CACHE/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$DBT_SFT_CACHE/inductor}
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR 2>/dev/null
PY=${PY:-python}
