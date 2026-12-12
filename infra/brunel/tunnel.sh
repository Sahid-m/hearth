#!/usr/bin/env bash
set -euo pipefail

HOST=${HOST:-brunel-gpu}
if [ -z "${REMOTE_VLLM_PORT:-}" ]; then
  REMOTE_VLLM_PORT=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOST" 'cat "$HOME/hearth-rt/config/vllm-port" 2>/dev/null || printf 8000')
fi
exec ssh -N \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L "8000:127.0.0.1:$REMOTE_VLLM_PORT" \
  -L 8787:127.0.0.1:8787 \
  -L 8789:127.0.0.1:8789 \
  -L 8790:127.0.0.1:8790 \
  -L 8080:127.0.0.1:8080 \
  "$HOST"
