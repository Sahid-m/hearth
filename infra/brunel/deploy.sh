#!/usr/bin/env bash
set -euo pipefail

HOST=${HOST:-brunel-gpu}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
REMOTE_ROOT='~/hearth-rt'
REMOTE_APP="$REMOTE_ROOT/app"

ssh -o BatchMode=yes "$HOST" "mkdir -p $REMOTE_APP $REMOTE_ROOT/tmp"
rsync -az \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='*/__pycache__/' \
  --exclude='*.pyc' \
  --exclude='*.db' \
  --exclude='*.db-*' \
  --exclude='data/' \
  --exclude='bench/workdir/' \
  --exclude='*.log' \
  "$REPO_ROOT/" "$HOST:$REMOTE_APP/"

ssh -o BatchMode=yes "$HOST" 'set -euo pipefail; . "$HOME/hearth-rt/env.sh"; cd "$HOME/hearth-rt/app"; if [ -f pyproject.toml ]; then "$HOME/hearth-rt/bin/uv" pip install --python "$HOME/hearth-rt/.venv/bin/python" --no-deps -e .; fi'
echo "Deployed $REPO_ROOT to $HOST:$REMOTE_APP"
