"""Ports, URLs and env-driven settings shared by every Hearth component.

All brunel services bind 127.0.0.1. The Mac reaches the same ports through infra/brunel/tunnel.sh,
so the URLs below are valid on both machines.
"""
import os
from pathlib import Path

HOST = "127.0.0.1"

VLLM_PORT = 8000
GATEWAY_PORT = 8787
API_PORT = 8789
ENGINE_PORT = 8790
DASHBOARD_PORT = 8080


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


VLLM_URL = _env("HEARTH_VLLM_URL", f"http://{HOST}:{VLLM_PORT}")
API_URL = _env("HEARTH_API_URL", f"http://{HOST}:{API_PORT}")
ENGINE_URL = _env("HEARTH_ENGINE_URL", f"http://{HOST}:{ENGINE_PORT}")
GATEWAY_URL = _env("HEARTH_GATEWAY_URL", f"http://{HOST}:{GATEWAY_PORT}")
ANTHROPIC_UPSTREAM = _env("HEARTH_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")

HELPER_MODEL = _env("HEARTH_HELPER_MODEL", "helper")  # vLLM --served-model-name for the base model
BASE_MODEL = _env("HEARTH_BASE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
TEACHER_MODEL = _env("HEARTH_TEACHER_MODEL", "gpt-5.4-mini")
JUDGE_MODEL = _env("HEARTH_JUDGE_MODEL", "gpt-5.4-mini")

RUNTIME_DIR = Path(_env("HEARTH_RUNTIME_DIR", str(Path.home() / "hearth-rt")))
DB_PATH = Path(_env("HEARTH_DB", str(RUNTIME_DIR / "data" / "hearth.db")))
ADAPTER_DIR = Path(_env("HEARTH_ADAPTER_DIR", str(RUNTIME_DIR / "adapters")))
DATA_DIR = Path(_env("HEARTH_DATA_DIR", str(RUNTIME_DIR / "data")))

SERVE_GPU = int(_env("HEARTH_SERVE_GPU", "0"))
TRAIN_GPU = int(_env("HEARTH_TRAIN_GPU", "1"))
ALLOWED_GPUS = (SERVE_GPU, TRAIN_GPU)  # never touch any other GPU on the shared box

MAX_DELEGATE_BYTES = int(_env("HEARTH_MAX_DELEGATE_BYTES", str(400_000)))
MAX_DELEGATE_TOTAL_BYTES = int(_env("HEARTH_MAX_DELEGATE_TOTAL_BYTES", str(2_000_000)))
HELPER_MAX_INPUT_TOKENS = int(_env("HEARTH_HELPER_MAX_INPUT_TOKENS", "28000"))


def adapter_lora_name(kind: str) -> str:
    """Name a live specialist is registered under in vLLM (POST /v1/load_lora_adapter)."""
    return f"spec-{kind}"
