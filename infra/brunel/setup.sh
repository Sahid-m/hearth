#!/usr/bin/env bash
set -euo pipefail

HEARTH_RT=${HEARTH_RT:-$HOME/hearth-rt}
UV_VERSION=${UV_VERSION:-0.13.10}
PYTHON_VERSION=${PYTHON_VERSION:-3.11.13}
MODEL_DEFAULT='Qwen/Qwen3-4B-Instruct-2507'

mkdir -p "$HEARTH_RT"
cat > "$HEARTH_RT/env.sh" <<'ENVEOF'
# Hearth runtime environment. Source this before running any Hearth command on brunel.
export HEARTH_RT="$HOME/hearth-rt"
export HEARTH_RUNTIME_DIR="$HEARTH_RT"
export PATH="$HEARTH_RT/bin:$HEARTH_RT/.venv/bin:$PATH"
export UV_CACHE_DIR="$HEARTH_RT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$HEARTH_RT/python"
export UV_PYTHON_PREFERENCE="only-managed"
export PIP_CACHE_DIR="$HEARTH_RT/cache/pip"
export XDG_CACHE_HOME="$HEARTH_RT/cache/xdg"
export XDG_CONFIG_HOME="$HEARTH_RT/config"
export XDG_DATA_HOME="$HEARTH_RT/data-home"
export HF_HOME="$HEARTH_RT/hf"
export HF_HUB_CACHE="$HEARTH_RT/hf/hub"
export HF_XET_CACHE="$HEARTH_RT/cache/hf-xet"
export HF_DATASETS_CACHE="$HEARTH_RT/hf/datasets"
export VLLM_CACHE_ROOT="$HEARTH_RT/cache/vllm"
export TRITON_CACHE_DIR="$HEARTH_RT/cache/triton"
export TORCH_EXTENSIONS_DIR="$HEARTH_RT/cache/torch-extensions"
export NUMBA_CACHE_DIR="$HEARTH_RT/cache/numba"
export MPLCONFIGDIR="$HEARTH_RT/cache/matplotlib"
export TORCHINDUCTOR_CACHE_DIR="$HEARTH_RT/cache/torchinductor"
export FLASHINFER_CACHE_DIR="$HEARTH_RT/cache/flashinfer"
export CUDA_CACHE_PATH="$HEARTH_RT/cache/cuda"
export TMPDIR="$HEARTH_RT/tmp"
export TMUX_TMPDIR="$HEARTH_RT/tmp/tmux"
export HEARTH_BASE_MODEL="${HEARTH_BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
if [ -f "$HEARTH_RT/config/vllm.env" ]; then
  . "$HEARTH_RT/config/vllm.env"
fi
if [ -f "$HEARTH_RT/.hearth.env" ]; then
  chmod 600 "$HEARTH_RT/.hearth.env" 2>/dev/null || true
  . "$HEARTH_RT/.hearth.env"
fi
ENVEOF
# shellcheck source=/dev/null
. "$HEARTH_RT/env.sh"

mkdir -p "$HEARTH_RT"/{bin,tmp,logs,cache/uv,cache/pip,cache/xdg,cache/vllm,cache/triton,cache/torchinductor,cache/flashinfer,cache/cuda,cache/hf-xet,cache/torch-extensions,cache/numba,cache/matplotlib,python,hf,config,data-home,tmp/tmux}

if [ ! -x "$HEARTH_RT/bin/uv" ] || ! "$HEARTH_RT/bin/uv" --version 2>/dev/null | grep -q "uv $UV_VERSION"; then
  echo "Installing uv $UV_VERSION under $HEARTH_RT/bin"
  archive="$HEARTH_RT/tmp/uv-$UV_VERSION.tar.gz"
  curl -fLsS "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" -o "$archive"
  mkdir -p "$HEARTH_RT/bin"
  tar -xzf "$archive" -C "$HEARTH_RT/bin" --strip-components=1
  rm -f "$archive"
fi

"$HEARTH_RT/bin/uv" python install --no-bin "$PYTHON_VERSION"
if [ ! -x "$HEARTH_RT/.venv/bin/python" ]; then
  "$HEARTH_RT/bin/uv" venv --python "$PYTHON_VERSION" "$HEARTH_RT/.venv"
fi

"$HEARTH_RT/bin/uv" pip install --python "$HEARTH_RT/.venv/bin/python" \
  'vllm==0.10.2' \
  'torch==2.8.0' 'torchvision==0.23.0' 'torchaudio==2.8.0' \
  'transformers==4.55.2' 'tokenizers==0.21.4' 'huggingface-hub==0.34.4' 'numpy==2.2.6' \
  'peft==0.17.0' 'trl==0.21.0' 'datasets==4.0.0' 'accelerate==1.10.1' \
  'fastapi==0.116.1' 'uvicorn==0.35.0' 'httpx==0.28.1' 'pydantic==2.11.7' \
  'nvidia-ml-py==12.570.86' 'openai==1.99.9'

echo 'Verifying CUDA visibility on GPU0 only'
CUDA_VISIBLE_DEVICES=0 "$HEARTH_RT/.venv/bin/python" - <<'PY'
import torch
print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} devices={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit('CUDA is not available to torch')
PY

echo "Downloading ${HEARTH_BASE_MODEL:-$MODEL_DEFAULT} into HF_HOME=$HF_HOME"
"$HEARTH_RT/.venv/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
model = os.environ.get('HEARTH_BASE_MODEL', 'Qwen/Qwen3-4B-Instruct-2507')
path = snapshot_download(model)
print(f'model_path={path}')
PY

echo "Setup complete. Runtime root: $HEARTH_RT"
