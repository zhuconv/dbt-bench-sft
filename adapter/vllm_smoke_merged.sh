#!/bin/bash
# Load the merged checkpoint (merge_lora.py) in vLLM 0.19.0 on ONE GPU, send one chat request,
# then shut the server down.
#
# Flags mirror dbt-bench's inference/qwen3.6-35b-a3b.json server_args, except:
#   --port 8111            (the benchmark server uses 8000; never collide with it)
#   --max-model-len 8192   (a smoke test, not a benchmark; keeps it to one GPU)
#   --gpu-memory-utilization 0.85
# usage: vllm_smoke_merged.sh <merged dir>
#   VLLM=<path> (default: vllm on PATH)  PORT=8111  GPU=0  LOG=logs/vllm-smoke.log
#   RESP=<dir of LOG>/vllm-smoke-response.json  SERVED / CHATMODEL (served name)  EXTRA (more serve flags)
set -u
MODEL=${1:?usage: vllm_smoke_merged.sh <merged checkpoint dir>}
PORT=${PORT:-8111}
GPU=${GPU:-0}
LOG=${LOG:-logs/vllm-smoke.log}
RESP=${RESP:-$(dirname "$LOG")/vllm-smoke-response.json}
mkdir -p "$(dirname "$LOG")" "$(dirname "$RESP")"
VLLM=${VLLM:-$(command -v vllm)}
[ -x "$VLLM" ] || { echo "vllm not found: set VLLM to the vllm executable"; exit 1; }
# vLLM's inductor compile shells out to `ninja`, which pip installs next to the vllm executable;
# without it on PATH the engine dies with FileNotFoundError: 'ninja'.
export PATH="$(dirname "$VLLM"):$PATH"
echo "vllm: $VLLM"; echo "ninja: $(command -v ninja)"
echo "model: $MODEL"; echo "gpu: $GPU port: $PORT"
EXTRA=${EXTRA:-}
echo "extra args: $EXTRA"

CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$VLLM" serve "$MODEL" \
  --host 127.0.0.1 --port $PORT \
  --served-model-name ${SERVED:-qwen3.6-35b-a3b-lora-rs-v1} \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --max-num-seqs 1 \
  --language-model-only --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --generation-config vllm $EXTRA \
  > $LOG 2>&1 < /dev/null &
SPID=$!
echo "server pid (setsid leader) $SPID, log $LOG"

ok=0
for i in $(seq 1 90); do
  if curl -sf -m 5 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 $SPID 2>/dev/null; then echo "SERVER DIED after ${i}0s"; tail -40 $LOG; exit 1; fi
  sleep 10
done
[ $ok = 1 ] || { echo "SERVER DID NOT BECOME READY"; tail -40 $LOG; kill -TERM -$SPID 2>/dev/null; exit 1; }
echo "=== server ready after ~$((i*10))s ==="
curl -s http://127.0.0.1:$PORT/v1/models | head -c 600; echo

echo "=== chat request ==="
curl -s -m 180 http://127.0.0.1:$PORT/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"${CHATMODEL:-qwen3.6-35b-a3b-lora-rs-v1}"'","max_tokens":200,"temperature":0.6,"top_p":0.95,
       "messages":[{"role":"user","content":"In dbt, what is the difference between a seed and a source? Answer in two sentences."}]}' \
  | tee "$RESP" | head -c 3000
echo; echo

echo "=== shutting down ==="
kill -TERM -$SPID 2>/dev/null || kill -TERM $SPID 2>/dev/null
for i in $(seq 1 30); do
  kill -0 $SPID 2>/dev/null || break
  sleep 2
done
kill -0 $SPID 2>/dev/null && { echo "still alive, SIGKILL"; kill -KILL -$SPID 2>/dev/null; sleep 3; }
echo "remaining compute procs on this node:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo "VLLM_SMOKE_DONE $(date +%H:%M:%S)"
