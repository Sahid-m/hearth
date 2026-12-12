#!/usr/bin/env bash
set -euo pipefail

HEARTH_RT=${HEARTH_RT:-$HOME/hearth-rt}
SERVICES=(vllm api gateway engine dash)

usage() {
  echo "Usage: $0 {start|stop|status} [vllm|api|gateway|engine|dash|all]" >&2
  exit 2
}

load_env() {
  if [ ! -f "$HEARTH_RT/env.sh" ]; then
    echo "Missing $HEARTH_RT/env.sh; run setup.sh first" >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  . "$HEARTH_RT/env.sh"
  mkdir -p "$HEARTH_RT/logs" "$HEARTH_RT/tmp/tmux"
}

service_module() {
  case "$1" in
    api) echo "hearth.api" ;;
    gateway) echo "hearth.gateway" ;;
    engine) echo "hearth.engine" ;;
    dash) echo "hearth.dashboard" ;;
    *) return 1 ;;
  esac
}

start_one() {
  local svc=$1 session module
  session="hearth-$svc"
  if [ "$svc" = vllm ]; then
    "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start_vllm.sh"
    return
  fi
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session already running"
    return
  fi
  module=$(service_module "$svc")
  cat > "$HEARTH_RT/run-$svc.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
. "$HEARTH_RT/env.sh"
cd "$HEARTH_RT/app"
exec "$HEARTH_RT/.venv/bin/python" -m "$module" >> "$HEARTH_RT/logs/$svc.log" 2>&1
EOF
  chmod +x "$HEARTH_RT/run-$svc.sh"
  tmux new-session -d -s "$session" "$HEARTH_RT/run-$svc.sh"
  echo "started $session"
}

stop_one() {
  local svc=$1 session="hearth-$1"
  if tmux has-session -t "$session" 2>/dev/null; then
    tmux kill-session -t "$session"
    echo "stopped $session"
  else
    echo "$session not running"
  fi
}

status_one() {
  local svc=$1 session="hearth-$1"
  if tmux has-session -t "$session" 2>/dev/null; then
    printf '%-14s tmux=running' "$session"
  else
    printf '%-14s tmux=stopped' "$session"
  fi
  case "$svc" in
    vllm) port=$(cat "$HEARTH_RT/config/vllm-port" 2>/dev/null || echo 8000) ;;
    gateway) port=8787 ;;
    api) port=8789 ;;
    engine) port=8790 ;;
    dash) port=8080 ;;
  esac
  health_path=/health
  if [ "$svc" = gateway ]; then
    health_path=/_hearth/health
  fi
  if curl -fsS -m 2 "http://127.0.0.1:$port$health_path" >/dev/null 2>&1 || curl -fsS -m 2 "http://127.0.0.1:$port/" >/dev/null 2>&1; then
    echo " http=up"
  else
    echo " http=down"
  fi
}

[ $# -ge 1 ] || usage
action=$1
target=${2:-all}
load_env

case "$target" in
  all) selected=("${SERVICES[@]}") ;;
  vllm|api|gateway|engine|dash) selected=("$target") ;;
  *) usage ;;
esac

for svc in "${selected[@]}"; do
  case "$action" in
    start) start_one "$svc" ;;
    stop) stop_one "$svc" ;;
    status) status_one "$svc" ;;
    *) usage ;;
  esac
done
