# Hearth

**Helper agents on your own GPUs for Claude Code, Codex and OpenCode. Delegate today, replace tomorrow.**

ComputeWorks hackathon · Track 1: Stop Wasting Compute.

Coding agents spend frontier tokens on grunt work: reading big files, logs and test output, writing commit
messages. Meanwhile the GPUs a company already owns sit idle (our demo box: 8× RTX A6000, all at 0% when we
measured). Hearth puts those GPUs to work for the agent.

| Path | What happens | When it saves |
|---|---|---|
| **Delegate** | The agent calls Hearth MCP tools with file **paths**. The shim reads the files locally, a helper model on your GPU reads them and returns a short answer. The content never enters the frontier context. | From day one |
| **Learn** | Every delegated job and every metered call is logged. On idle GPU time Hearth trains a LoRA specialist per job kind, and steps aside the moment someone else's job lands on that GPU. | Overnight / idle time |
| **Exam** | A specialist goes live only if it passes a held-out exam (OpenAI judge vs teacher reference), scores ≥ 85% and beats the base model. Fail-closed. | Safety gate |
| **Replace** | The gateway answers calls of a passed job kind entirely on your GPU, in the provider's own wire format. Anything else, or any local failure, falls back to the frontier. | Grows over time |

## Architecture

```
Mac (dev machine)                                       GPU box (brunel), every service on 127.0.0.1 only
  OpenCode / Claude Code / Codex                          vLLM :18001  Qwen3-4B-Instruct "helper" + LoRA specialists   GPU0
     │ MCP (stdio)                                        Hearth API :8789   task router, logbook, ledger, adapters
  hearth-mcp shim ── reads files, runs tests locally ──▶  Gateway :8787      Anthropic + OpenAI proxy: meter, replace, fallback
     │                     (SSH tunnel)                   Engine :8790       GPU monitor, idle-only trainer, yield/resume  GPU1
  agent model traffic ──▶ :8787 ─────────────────────────▶ Dashboard :8080   ops view
  browser ──▶ :8080                                       trainer: teacher labels → LoRA SFT → exam → registry
```

Nothing listens on the network: the Mac reaches the box through one SSH tunnel (`infra/brunel/tunnel.sh`).
Everything on the box lives in `~/hearth-rt` (venv, models, caches, DB, adapters, logs).

## Quickstart

```bash
uv venv --python 3.12 .venv && uv pip install -e '.[server,mcp]'
bash infra/brunel/setup.sh            # on the GPU box: contained runtime + model
bash infra/brunel/start_vllm.sh       # on the GPU box
bash infra/brunel/deploy.sh           # from the Mac: sync code, then services.sh start api|gateway|engine|dash
bash infra/brunel/tunnel.sh &         # from the Mac

hearth init opencode --project ~/my-repo     # or: claude | codex | all   (--dry-run, --uninstall)
open http://localhost:8080                   # dashboard
```

Route the agent's model traffic through the gateway (REPLACE + metering):
OpenCode `providers.openai.settings.baseURL = "http://127.0.0.1:8787/v1"` (with `"transport": "http"`),
Claude Code `ANTHROPIC_BASE_URL=http://127.0.0.1:8787`, Codex a `model_providers` entry with the same base URL.

Train a specialist (runs on the idle GPU via the engine, or directly):

```bash
curl -X POST localhost:8790/v1/jobs -d '{"kind":"train:commit_msg","args":{"n":1600}}' -H 'content-type: application/json'
python -m hearth.train.pipeline --kind commit_msg --promote      # data → LoRA → exam → registry
```

Measure before/after:

```bash
python -m bench.run --agents opencode --modes baseline,hearth --tasks all --repeat 2
python -m bench.report
```

## Results

Measured on brunel today (numbers are filled in from `bench/results/` and the engine's exam reports).

- One real delegation: the agent asked for every HTTP endpoint in `hearth/api/app.py`; the helper on GPU0 read
  6,279 tokens and returned 13 correct lines with line numbers in 4.1 s.
- Commit-message specialist v1 (480 train / 120 held-out, 15 min on one A6000): **69%** exam pass vs **34%** for the
  base model and **90%** for the teacher. Below the 85% gate, so it never served a request.
- Bench (OpenCode, more-itertools v10, 8 tasks × 2 repeats): see `bench/results/` and the dashboard's Bench page.

## Repo map

| Path | What |
|---|---|
| `hearth/common/` | schema (SQLite + wire models), config, pricing, prompts, delegation policy |
| `hearth/mcp/`, `hearth/init/`, `hearth/cli.py` | MCP shim (delegate, run_and_summarize, feedback) and `hearth init` |
| `hearth/api/` | Hearth API: routes tasks to the helper or a live specialist, ledger, adapters, bench |
| `hearth/gateway/` | Anthropic + OpenAI reverse proxy with metering, REPLACE and shadow mode |
| `hearth/engine/` | GPU monitor, idle-only scheduler, yield/resume, demo occupier |
| `hearth/train/` | teacher-labelled datasets, LoRA SFT, exam, registry, pipeline |
| `hearth/dashboard/` | ops dashboard |
| `bench/` | A/B runner for OpenCode, Claude Code and Codex with deterministic checkers |
| `site/` | landing page + waitlist |
| `infra/brunel/` | contained GPU-box setup, services, deploy, tunnel |

Tests: `.venv/bin/python -m pytest tests -q`.
