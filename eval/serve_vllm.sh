#!/usr/bin/env bash
# Serve Qwen3.6-35B-A3B with this adapter applied by vLLM at run time, with the flags used in
# the dbt-bench evaluation (vLLM 0.19.0, one GPU with at least 80 GB).
#
# One server exposes two model names:
#   qwen3.6-35b-a3b        the base model plus this adapter
#   qwen3.6-35b-a3b-base   the base model alone
# The adapter takes the name the Qwen Code agent requests; dbt-bench checks that name.
#
# Usage:
#   hf download lanczos/Qwen3.6-35B-A3B-dbt-bench-LoRA vllm/adapter_config.json \
#     vllm/adapter_model.safetensors --local-dir lora
#   ADAPTER_DIR=lora/vllm bash eval/serve_vllm.sh [extra vllm serve flags]
#   python eval/check_vllm_adapter.py --port 8000     # in another shell, once it is up
# Extra arguments go to `vllm serve`, e.g. `--seed <server seed>` to repeat an evaluation batch's
# server (eval/README.md lists the seeds); the evaluation also ran with --enable-log-requests.
#
# ADAPTER_DIR must be the vllm/ folder. The root folder of the adapter repo has the same weights
# under peft's tensor names, which match no vLLM module: vLLM would load it without a warning and
# serve the base model unchanged.
set -euo pipefail

ADAPTER_DIR=${ADAPTER_DIR:?set ADAPTER_DIR to the vllm/ folder of the adapter repo}
BASE=${BASE:-Qwen/Qwen3.6-35B-A3B}
REVISION=${REVISION:-995ad96eacd98c81ed38be0c5b274b04031597b0}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
# 1 reproduces the evaluation (one request at a time). Raise it for throughput.
MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}

case $(python3 - "$ADAPTER_DIR" <<'EOF'
import json, struct, sys, os
p = os.path.join(sys.argv[1], "adapter_model.safetensors")
with open(p, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
print("ok" if keys and all(k.startswith("base_model.model.language_model.model.layers.") for k in keys) else "bad")
EOF
) in
  ok) ;;
  *) echo "ADAPTER_DIR=$ADAPTER_DIR does not hold the vLLM tensor names; use the vllm/ folder" >&2; exit 2 ;;
esac

# vLLM's compile step runs `ninja`, which pip installs next to the vllm executable.
export PATH="$(dirname "$(command -v vllm)"):$PATH"

exec vllm serve "$BASE" \
  --revision "$REVISION" --tokenizer-revision "$REVISION" \
  --served-model-name qwen3.6-35b-a3b-base \
  --host "$HOST" --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --language-model-only \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --generation-config vllm \
  --enable-lora --max-lora-rank 32 --max-loras 1 \
  --lora-modules "qwen3.6-35b-a3b=$ADAPTER_DIR" \
  --override-generation-config '{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}' \
  "$@"
