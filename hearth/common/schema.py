"""Single source of truth for Hearth's data: SQLite DDL + pydantic wire models.

Any component that writes or reads the DB or calls the Hearth API uses these definitions.
Change them only through the lead.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Optional

from pydantic import BaseModel, Field


class Kind(StrEnum):
    summarize = "summarize"
    explain = "explain"
    locate = "locate"
    commit_msg = "commit_msg"
    docstring = "docstring"
    test_stub = "test_stub"
    boilerplate = "boilerplate"
    review = "review"
    convert = "convert"
    component = "component"
    other = "other"


class Client(StrEnum):
    claude_code = "claude-code"
    codex = "codex"
    opencode = "opencode"
    bench = "bench"
    gateway = "gateway"
    unknown = "unknown"


class AdapterStatus(StrEnum):
    candidate = "candidate"
    passed = "passed"
    failed = "failed"
    live = "live"
    retired = "retired"


class Route(StrEnum):
    passthrough = "passthrough"  # gateway forwarded to the frontier
    local = "local"              # gateway answered with a live specialist (REPLACE)
    fallback = "fallback"        # local attempt failed, forwarded to the frontier


DDL = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  client TEXT NOT NULL,
  repo_hash TEXT,
  kind TEXT NOT NULL,
  instruction TEXT NOT NULL,
  content TEXT,
  content_sha TEXT,
  content_tokens INTEGER DEFAULT 0,
  answer TEXT,
  model TEXT,
  adapter_id TEXT,
  latency_ms INTEGER,
  gpu_seconds REAL DEFAULT 0,
  feedback_ok INTEGER,
  feedback_note TEXT,
  est_frontier_tokens_saved INTEGER DEFAULT 0,
  est_usd_saved REAL DEFAULT 0,
  error TEXT
);
CREATE INDEX IF NOT EXISTS tasks_kind ON tasks(kind);
CREATE INDEX IF NOT EXISTS tasks_ts ON tasks(ts);

CREATE TABLE IF NOT EXISTS gateway_calls (
  id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  client TEXT NOT NULL,
  model TEXT,
  kind TEXT,
  route TEXT NOT NULL,
  streamed INTEGER DEFAULT 0,
  status INTEGER,
  input_tokens INTEGER DEFAULT 0,
  output_tokens INTEGER DEFAULT 0,
  cache_read_tokens INTEGER DEFAULT 0,
  cache_write_tokens INTEGER DEFAULT 0,
  usd REAL DEFAULT 0,
  est_usd_saved REAL DEFAULT 0,
  latency_ms INTEGER,
  adapter_id TEXT,
  prompt_sha TEXT,
  request_json TEXT,
  response_text TEXT
);
CREATE INDEX IF NOT EXISTS gw_ts ON gateway_calls(ts);

CREATE TABLE IF NOT EXISTS adapters (
  id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  kind TEXT NOT NULL,
  base TEXT NOT NULL,
  path TEXT NOT NULL,
  n_train INTEGER DEFAULT 0,
  n_test INTEGER DEFAULT 0,
  exam_pass_rate REAL,
  teacher_pass_rate REAL,
  base_pass_rate REAL,
  threshold REAL,
  status TEXT NOT NULL,
  exam_json TEXT
);

CREATE TABLE IF NOT EXISTS gpu_samples (
  ts REAL NOT NULL,
  idx INTEGER NOT NULL,
  util INTEGER,
  mem_used_mb INTEGER,
  mem_total_mb INTEGER,
  foreign_procs INTEGER DEFAULT 0,
  hearth_procs INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS gpu_ts ON gpu_samples(ts);

CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  gpu INTEGER,
  status TEXT NOT NULL,   -- queued|running|yielded|done|failed
  pid INTEGER,
  ckpt TEXT,
  args_json TEXT,
  started REAL,
  ended REAL,
  gpu_seconds REAL DEFAULT 0,
  log_path TEXT,
  message TEXT
);

CREATE TABLE IF NOT EXISTS bench_runs (
  id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  run_group TEXT NOT NULL,
  agent TEXT NOT NULL,      -- claude-code|codex|opencode
  task TEXT NOT NULL,
  mode TEXT NOT NULL,       -- baseline|hearth
  frontier_input_tokens INTEGER DEFAULT 0,
  frontier_output_tokens INTEGER DEFAULT 0,
  cache_read_tokens INTEGER DEFAULT 0,
  cache_write_tokens INTEGER DEFAULT 0,
  usd REAL DEFAULT 0,
  wall_s REAL,
  success INTEGER,
  delegations INTEGER DEFAULT 0,
  helper_gpu_seconds REAL DEFAULT 0,
  raw_json TEXT
);
"""


# ---------- Hearth API wire models (brunel :8789) ----------

class TaskRequest(BaseModel):
    instruction: str
    content: str = ""                 # file contents / text gathered by the shim; may be empty
    kind: Optional[Kind] = None       # server classifies if omitted
    client: Client = Client.unknown
    repo_hash: Optional[str] = None
    max_tokens: int = 1024
    frontier_model: Optional[str] = None  # main agent's model, for savings pricing


class TaskResponse(BaseModel):
    task_id: str
    kind: Kind
    answer: str
    model: str                        # "helper" or "spec-<kind>"
    adapter_id: Optional[str] = None
    latency_ms: int
    content_tokens: int
    est_frontier_tokens_saved: int
    est_usd_saved: float


class FeedbackRequest(BaseModel):
    task_id: str
    ok: bool
    note: Optional[str] = None


class LedgerSummary(BaseModel):
    since_ts: float
    delegated_tasks: int = 0
    delegated_tokens_saved: int = 0
    delegated_usd_saved: float = 0.0
    gateway_calls: int = 0
    gateway_local: int = 0
    gateway_fallback: int = 0
    gateway_usd_spent: float = 0.0
    gateway_usd_saved: float = 0.0
    gpu_seconds: float = 0.0
    gpu_usd_cost: float = 0.0
    net_usd_saved: float = 0.0
    by_kind: dict[str, dict] = Field(default_factory=dict)
    by_client: dict[str, dict] = Field(default_factory=dict)


class AdapterInfo(BaseModel):
    id: str
    kind: Kind
    base: str
    path: str
    n_train: int = 0
    n_test: int = 0
    exam_pass_rate: Optional[float] = None
    teacher_pass_rate: Optional[float] = None
    base_pass_rate: Optional[float] = None
    threshold: Optional[float] = None
    status: AdapterStatus


class GpuState(BaseModel):
    idx: int
    util: int
    mem_used_mb: int
    mem_total_mb: int
    foreign_procs: int
    hearth_procs: int
    idle: bool
    allowed: bool                     # only SERVE_GPU and TRAIN_GPU are ever used


class JobInfo(BaseModel):
    id: str
    kind: str                         # e.g. "train:commit_msg"
    gpu: Optional[int] = None
    status: str
    started: Optional[float] = None
    ended: Optional[float] = None
    gpu_seconds: float = 0.0
    message: Optional[str] = None
