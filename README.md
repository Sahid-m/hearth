# Hearth

**Helper agents on your own GPUs for Claude Code, Codex and OpenCode. Delegate today, replace tomorrow.**

ComputeWorks hackathon · Track 1: Stop Wasting Compute.

Launch video: [`media/hearth-launch.mp4`](media/hearth-launch.mp4) · Dashboard screenshots: [`docs/screens/`](docs/screens/)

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

All measured on brunel today. Raw data: `bench/results/`, `evals/results/`, adapter `exam.json` files.

**Delegation, one real call.** The agent asked for every HTTP endpoint in `hearth/api/app.py`; the helper on GPU0
read 6,279 tokens and returned 13 correct lines with line numbers in 4.1 s. ~6,400 tokens never entered the agent's
context.

**Bench: OpenCode, more-itertools v10, 8 tasks × 2 runs, every task checked deterministically.**

| Frontier model | Cost | Uncached frontier tokens | Correct |
|---|---|---|---|
| gpt-5.4-mini | **−26%** ($0.323 → $0.238) | −36% | 16/16 → 16/16 |
| gpt-5.5 | −7% | −17% | 16/16 → 16/16 |

Biggest single wins (every run still correct): CI log triage −84% cost / −88% tokens (r2); summarising a module −65% cost, commit messages −41%, whole-package overview −39% (r3, after the `diff_staged` and map-reduce fixes; r3 overall −35% cost). Where Hearth doesn't help yet: tiny targeted lookups,
where the agent's own grep + 50-line read is already cheap, and runs where the agent re-reads delegated files to
verify (fixed in the policy since).

**Specialists and the exam gate.**

| Specialist | Exam | Base 4B | Specialist | Teacher | Verdict |
|---|---|---|---|---|---|
| Commit messages (1,280 train, LoRA r=32) | 120 held-out real commits, blind judge | 23% | 68% | 80% | Failed: 85% of teacher, bar is 90%. Never served. |
| Next.js + shadcn components | 60 held-out specs: compiles (tsc) · renders (Playwright) · a11y (axe) · vision judge | 3% | pending | 50% | pending |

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
