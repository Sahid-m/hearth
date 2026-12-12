#!/usr/bin/env bash
set -euo pipefail

HEARTH_RT=${HEARTH_RT:-$HOME/hearth-rt}
if [ ! -f "$HEARTH_RT/env.sh" ]; then
  echo "Missing $HEARTH_RT/env.sh; run setup.sh first" >&2
  exit 1
fi
# shellcheck source=/dev/null
. "$HEARTH_RT/env.sh"

REQUESTED_PORT=${HEARTH_VLLM_PORT:-}
STORED_PORT=$(cat "$HEARTH_RT/config/vllm-port" 2>/dev/null || true)
if [ -n "$REQUESTED_PORT" ]; then
  PORT=$REQUESTED_PORT
elif [ -n "$STORED_PORT" ]; then
  PORT=$STORED_PORT
else
  PORT=8000
fi
SESSION=${HEARTH_VLLM_TMUX_SESSION:-hearth-vllm}
MODEL=${HEARTH_BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
MAX_LEN=${HEARTH_MAX_MODEL_LEN:-32768}
GPU_UTIL=${HEARTH_GPU_MEMORY_UTILIZATION:-0.85}

port_in_use() {
  ss -ltnH "sport = :$1" 2>/dev/null | grep -q .
}

write_vllm_env() {
  cat > "$HEARTH_RT/config/vllm.env" <<EOFENV
export HEARTH_VLLM_PORT="$PORT"
export HEARTH_VLLM_URL="http://127.0.0.1:$PORT"
export HEARTH_VLLM_BASE_URL="http://127.0.0.1:$PORT"
EOFENV
}

mkdir -p "$HEARTH_RT/config"
if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "vLLM already healthy on 127.0.0.1:$PORT"
  printf '%s\n' "$PORT" > "$HEARTH_RT/config/vllm-port"
  write_vllm_env
  exit 0
fi

if port_in_use "$PORT"; then
  if [ -n "$REQUESTED_PORT" ]; then
    echo "Requested vLLM port $PORT is already occupied" >&2
    exit 1
  fi
  echo "Port $PORT is occupied; selecting a high loopback port" >&2
  PORT=18000
  while port_in_use "$PORT" && [ "$PORT" -lt 18020 ]; do
    PORT=$((PORT + 1))
  done
  if port_in_use "$PORT"; then
    echo "No free fallback vLLM port in 18000-18020" >&2
    exit 1
  fi
fi
printf '%s\n' "$PORT" > "$HEARTH_RT/config/vllm-port"
write_vllm_env

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Existing $SESSION tmux session is unhealthy; restarting it"
  tmux kill-session -t "$SESSION"
fi

mkdir -p "$HEARTH_RT/logs" "$HEARTH_RT/tmp/tmux"
cat > "$HEARTH_RT/run-vllm.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
. "$HEARTH_RT/env.sh"
export CUDA_VISIBLE_DEVICES=0
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
exec "$HEARTH_RT/.venv/bin/python" -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port "$PORT" \
  --model "$MODEL" --served-model-name helper \
  --enable-lora --max-lora-rank 32 --max-loras 4 \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" \
  >> "$HEARTH_RT/logs/vllm.log" 2>&1
EOF
chmod +x "$HEARTH_RT/run-vllm.sh"
tmux new-session -d -s "$SESSION" "$HEARTH_RT/run-vllm.sh"
echo "Started $SESSION; waiting for health on 127.0.0.1:$PORT"

deadline=$((SECONDS + ${HEARTH_VLLM_START_TIMEOUT:-900}))
while [ "$SECONDS" -lt "$deadline" ]; do
  if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "vLLM healthy on 127.0.0.1:$PORT"
    exit 0
  fi
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "vLLM tmux session exited; last log lines:" >&2
    tail -80 "$HEARTH_RT/logs/vllm.log" >&2 || true
    exit 1
  fi
  sleep 5
done

echo "Timed out waiting for vLLM; last log lines:" >&2
tail -80 "$HEARTH_RT/logs/vllm.log" >&2 || true
exit 1
