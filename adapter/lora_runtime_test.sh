#!/bin/bash
# Serve the BASE weights in vLLM 0.19.0 with the LoRA adapter applied at run time, then score the
# same fixed token window with and without the adapter (docs/merge-precision.md, second part).
#
# One server exposes BOTH model names (base and the lora module), so base and base+LoRA
# log-probs come from the same process and the same kernels. One GPU.
#   BASE=<dir>      local base snapshot, revision 995ad96eacd98c81ed38be0c5b274b04031597b0 (required)
#   ADAPTER=<dir>   adapter folder (required). The vLLM-named copy from rename_adapter_for_vllm.py;
#                   the peft-named original reproduces the silent no-op (identical log-probs).
#   WINDOW=<json>   token window from pick_window.py (default: work/logprob-window.json)
#   OUT_DIR=<dir>   server log and log-probs (default: logs)
#   VLLM=<path>     vllm executable (default: vllm on PATH); PORT=8112 GPU=0 PY=python
set -u
BASE=${BASE:?set BASE to the local base model snapshot}
ADAPTER=${ADAPTER:?set ADAPTER to the adapter folder}
WINDOW=${WINDOW:-work/logprob-window.json}
OUT_DIR=${OUT_DIR:-logs}
PORT=${PORT:-8112}
GPU=${GPU:-0}
PY=${PY:-python}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p $OUT_DIR
LOG=$OUT_DIR/vllm-lora.log
VLLM=${VLLM:-$(command -v vllm)}
[ -x "$VLLM" ] || { echo "vllm not found: set VLLM to the vllm executable"; exit 1; }
export PATH="$(dirname "$VLLM")":$PATH     # vLLM's inductor shells out to `ninja`
echo "base: $BASE"; echo "adapter: $ADAPTER"; echo "ninja: $(command -v ninja)"

CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$VLLM" serve "$BASE" \
  --host 127.0.0.1 --port $PORT \
  --served-model-name qwen3.6-35b-a3b \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --max-num-seqs 1 \
  --language-model-only --generation-config vllm \
  --enable-lora --max-lora-rank 32 --max-loras 1 \
  --lora-modules "lora-rs-v1=$ADAPTER" \
  > $LOG 2>&1 < /dev/null &
SPID=$!
echo "server pid $SPID, log $LOG"

ok=0
for i in $(seq 1 90); do
  curl -sf -m 5 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ok=1; break; }
  if ! kill -0 $SPID 2>/dev/null; then
    echo "=== SERVER DIED (LoRA not supported?) ==="
    grep -nE "LoRA|lora|Error|error|Unsupported|not supported|raise " $LOG | tail -30
    exit 1
  fi
  sleep 10
done
[ $ok = 1 ] || { echo "=== NOT READY in 900s ==="; tail -30 $LOG; kill -TERM -$SPID; exit 1; }
echo "=== ready after ~$((i*10))s; models: ==="
curl -s http://127.0.0.1:$PORT/v1/models | head -c 800; echo

echo "=== what the log says about LoRA module coverage ==="
grep -niE "lora" $LOG | grep -viE "cudagraph_specialize_lora|max_lora|lora_dtype|fully_sharded|lora_extra|enable_lora=|lora_config" | tail -40

echo "=== scoring the fixed window with and without the adapter ==="
$PY -I $HERE/vllm_logprobs.py --port $PORT \
  --window $WINDOW \
  --models qwen3.6-35b-a3b lora-rs-v1 \
  --out $OUT_DIR/vllm-lora-logprobs.json

echo "=== shutting down ==="
kill -TERM -$SPID 2>/dev/null || kill -TERM $SPID 2>/dev/null
for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
kill -0 $SPID 2>/dev/null && { echo "SIGKILL"; kill -KILL -$SPID 2>/dev/null; sleep 3; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "LORA_RUNTIME_TEST_DONE $(date +%H:%M:%S)"
