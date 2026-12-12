"""How to run each agent non-interactively in baseline vs hearth mode, and how to read its usage back.

baseline = the agent with no Hearth MCP server and no delegation policy.
hearth   = the agent with the `hearth-mcp` server (env HEARTH_CLIENT, HEARTH_RUN_TAG) and the policy
           from hearth.common.instructions.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from hearth.common import config, pricing
from hearth.common.instructions import POLICY, block

from . import workdir as wd

CLAUDE_TOOLS = "Bash,Read,Edit,Write,Glob,Grep,mcp__hearth"
CODEX_PRICING_MODEL = os.environ.get("HEARTH_BENCH_CODEX_PRICE_AS", "gpt-5")


@dataclass
class Usage:
    input_tokens: int = 0          # uncached frontier input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd: float = 0.0
    answer: str = ""
    model: str | None = None
    tool_calls_hearth: int | None = None   # seen in the agent's own output, when it reports tool calls
    is_error: bool = False
    extra: dict = field(default_factory=dict)


@dataclass
class Invocation:
    argv: list[str]
    env: dict[str, str]
    cwd: Path
    stdin: str | None = None
    files: dict[str, str] = field(default_factory=dict)  # written before the run (absolute path -> text)


def hearth_mcp_command() -> str:
    """The hearth-mcp script from this venv (falls back to PATH)."""
    local = Path(sys.executable).parent / "hearth-mcp"
    return str(local) if local.exists() else (shutil.which("hearth-mcp") or "hearth-mcp")


def hearth_env(client: str, run_tag: str) -> dict[str, str]:
    return {"HEARTH_CLIENT": client, "HEARTH_RUN_TAG": run_tag, "HEARTH_API_URL": config.API_URL}


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------- Claude Code

class Claude:
    name = "claude-code"
    binary = "claude"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def invocation(self, prompt: str, cwd: Path, mode: str, run_tag: str, tmp: Path, model: str | None = None) -> Invocation:
        servers = {}
        if mode == "hearth":
            servers["hearth"] = {"command": hearth_mcp_command(), "args": [], "env": hearth_env(self.name, run_tag)}
        mcp_file = tmp / f"{run_tag}.mcp.json"
        argv = [self.binary, "-p", prompt, "--output-format", "json", "--no-session-persistence",
                "--strict-mcp-config", "--mcp-config", str(mcp_file),
                "--permission-mode", "acceptEdits", "--allowedTools", CLAUDE_TOOLS]
        if mode == "hearth":
            argv += ["--append-system-prompt", POLICY]
        if model:
            argv += ["--model", model]
        return Invocation(argv=argv, env={}, cwd=cwd, files={str(mcp_file): json.dumps({"mcpServers": servers})})

    @staticmethod
    def parse(stdout: str, model: str | None = None) -> Usage:
        data = None
        for line in reversed([ln for ln in stdout.strip().splitlines() if ln.strip()]):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("type") == "result":
                data = obj
                break
        if data is None:
            try:
                data = json.loads(stdout)
            except ValueError:
                return Usage(is_error=True, extra={"parse_error": "no JSON result in claude output"})
        u = data.get("usage") or {}
        mu = data.get("modelUsage") or {}
        if mu:  # per-model totals include any sub-agent / small-model calls
            inp = sum(_int(m.get("inputTokens")) for m in mu.values())
            out = sum(_int(m.get("outputTokens")) for m in mu.values())
            cr = sum(_int(m.get("cacheReadInputTokens")) for m in mu.values())
            cw = sum(_int(m.get("cacheCreationInputTokens")) for m in mu.values())
            model = max(mu, key=lambda k: _num(mu[k].get("costUSD")))
        else:
            inp, out = _int(u.get("input_tokens")), _int(u.get("output_tokens"))
            cr, cw = _int(u.get("cache_read_input_tokens")), _int(u.get("cache_creation_input_tokens"))
            model = None
        usd = data.get("total_cost_usd")
        if usd is None:
            usd = pricing.usd(model, inp, out, cr, cw)
        return Usage(input_tokens=inp, output_tokens=out, cache_read_tokens=cr, cache_write_tokens=cw,
                     usd=float(usd), answer=str(data.get("result") or ""), model=model,
                     is_error=bool(data.get("is_error")),
                     extra={"num_turns": data.get("num_turns"), "duration_ms": data.get("duration_ms"),
                            "subtype": data.get("subtype"), "permission_denials": data.get("permission_denials")})


def _num(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------- Codex

def _toml_str(s: str) -> str:
    return json.dumps(s)  # a JSON string literal is a valid TOML basic string


class Codex:
    name = "codex"
    binary = "codex"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def invocation(self, prompt: str, cwd: Path, mode: str, run_tag: str, tmp: Path, model: str | None = None) -> Invocation:
        # --ignore-user-config in BOTH modes, so the only difference between them is the MCP server + policy
        # (and a user-level [mcp_servers.hearth] from `hearth init codex` can't leak into the baseline).
        argv = [self.binary, "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                "--sandbox", "workspace-write", "--cd", str(cwd)]
        files = {}
        if mode == "hearth":
            env = ",".join(f"{k}={_toml_str(v)}" for k, v in hearth_env(self.name, run_tag).items())
            argv += ["-c", f"mcp_servers.hearth.command={_toml_str(hearth_mcp_command())}",
                     "-c", "mcp_servers.hearth.args=[]",
                     "-c", f"mcp_servers.hearth.env={{{env}}}",
                     "-c", "mcp_servers.hearth.startup_timeout_sec=30",
                     "-c", "mcp_servers.hearth.tool_timeout_sec=600"]
            files[str(cwd / "AGENTS.md")] = block()  # how `hearth init codex` delivers the policy
        if model:
            argv += ["--model", model]
        argv.append(prompt)
        return Invocation(argv=argv, env={}, cwd=cwd, files=files)

    @staticmethod
    def parse(stdout: str, model: str | None = None) -> Usage:
        inp = cached = out = reasoning = cw = 0
        answer = ""
        mcp_calls = 0
        errors = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            t = ev.get("type")
            if t == "turn.completed":
                u = ev.get("usage") or {}
                inp += _int(u.get("input_tokens"))
                cached += _int(u.get("cached_input_tokens"))
                cw += _int(u.get("cache_write_input_tokens"))
                out += _int(u.get("output_tokens"))
                reasoning += _int(u.get("reasoning_output_tokens"))
            elif t in ("item.completed", "item.started") and isinstance(ev.get("item"), dict):
                item = ev["item"]
                if t == "item.completed" and item.get("type") == "agent_message":
                    answer = item.get("text") or answer
                if t == "item.completed" and item.get("type") == "mcp_tool_call" and item.get("server") == "hearth":
                    mcp_calls += 1
            elif t in ("error", "turn.failed"):
                errors.append(ev.get("message") or (ev.get("error") or {}).get("message") or t)
        uncached = max(0, inp - cached)  # OpenAI input_tokens include the cached part
        price_model = model or CODEX_PRICING_MODEL
        usd = pricing.usd(price_model, uncached, out, cached, cw)
        return Usage(input_tokens=uncached, output_tokens=out, cache_read_tokens=cached, cache_write_tokens=cw,
                     usd=usd, answer=answer, model=model, tool_calls_hearth=mcp_calls, is_error=bool(errors),
                     extra={"reasoning_output_tokens": reasoning, "priced_as": price_model, "errors": errors[:5]})


# ---------------------------------------------------------------- OpenCode

class OpenCode:
    name = "opencode"
    binary = "opencode"

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def _supports_json(self) -> bool:
        try:
            h = subprocess.run([self.binary, "run", "--help"], capture_output=True, text=True, timeout=20)
            return "--format" in (h.stdout + h.stderr)
        except (OSError, subprocess.SubprocessError):
            return False

    def invocation(self, prompt: str, cwd: Path, mode: str, run_tag: str, tmp: Path, model: str | None = None) -> Invocation:
        # OpenCode v2 ignores OPENCODE_CONFIG, so write a project config into the temporary workdir.
        # Route the frontier model through the gateway in both modes; only the MCP server/policy differ.
        cfg: dict = {
            "$schema": "https://opencode.ai/config.json",
            # Keep user-level skills out of both benchmark modes; they add unrelated prompt tokens.
            "permissions": [{"action": "skill", "resource": "*", "effect": "deny"}],
            "providers": {"openai": {"env": ["OPENAI_API_KEY"], "settings": {
                "baseURL": config.GATEWAY_URL.rstrip("/") + "/v1", "transport": "http", "encoding": "none"}}},
        }
        files = {}
        if mode == "hearth":
            cfg["mcp"] = {"servers": {"hearth": {
                "type": "local", "command": [hearth_mcp_command()], "environment": hearth_env(self.name, run_tag),
                "disabled": False, "codemode": False,
                "timeout": {"startup": 20_000, "catalog": 20_000, "execution": 300_000},
            }}}
            files[str(cwd / "AGENTS.md")] = block()
        else:
            # Mask any same-named server inherited from an outer config without connecting to it.
            cfg["mcp"] = {"servers": {"hearth": {"type": "local", "command": ["true"], "disabled": True}}}
        files[str(cwd / "opencode.json")] = json.dumps(cfg, indent=2)
        argv = [self.binary, "run", "--standalone", "--auto", "--title", run_tag]
        if self._supports_json():
            argv += ["--format", "json"]
        if model:
            argv += ["--model", model]
        argv.append(prompt)
        return Invocation(argv=argv, env={}, cwd=cwd, files=files)

    @staticmethod
    def parse(stdout: str, model: str | None = None) -> Usage:
        inp = out = cr = cw = 0
        usd = 0.0
        texts: list[str] = []
        calls = 0
        model = None
        events = 0
        for line in stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            events += 1
            part = ev.get("part") if isinstance(ev.get("part"), dict) else ev
            tok = part.get("tokens")
            if isinstance(tok, dict):
                inp += _int(tok.get("input"))
                out += _int(tok.get("output")) + _int(tok.get("reasoning"))
                cache = tok.get("cache") or {}
                cr += _int(cache.get("read"))
                cw += _int(cache.get("write"))
                usd += _num(part.get("cost"))
            if part.get("type") == "text" and part.get("text"):
                texts.append(part["text"])
            tool = str(part.get("tool") or "")
            if part.get("type") == "tool":
                if tool.startswith("hearth"):
                    calls += 1
                metadata = part.get("metadata") if isinstance(part.get("metadata"), dict) else {}
                meta = metadata.get("metadata") if isinstance(metadata.get("metadata"), dict) else {}
                for call in meta.get("toolCalls") or []:
                    if isinstance(call, dict) and str(call.get("tool") or "").startswith("hearth"):
                        calls += 1
            model = part.get("modelID") or model
        if not events:  # plain-text output (no --format json): the whole stdout is the answer
            return Usage(answer=stdout.strip(), extra={"note": "no JSON events; usage unknown"})
        if not usd and (inp or out):
            usd = pricing.usd(model, inp, out, cr, cw)
        return Usage(input_tokens=inp, output_tokens=out, cache_read_tokens=cr, cache_write_tokens=cw, usd=usd,
                     answer=texts[-1] if texts else "", model=model, tool_calls_hearth=calls)


AGENTS = {"claude": Claude, "claude-code": Claude, "codex": Codex, "opencode": OpenCode}


def get(name: str):
    try:
        return AGENTS[name.strip().lower()]()
    except KeyError:
        raise SystemExit(f"unknown agent {name!r}; choose from claude, codex, opencode") from None


def write_files(inv: Invocation) -> None:
    for path, text in inv.files.items():
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        if p.name in ("AGENTS.md", "opencode.json") and (inv.cwd / ".git").exists():
            wd.exclude(inv.cwd, "/" + p.name)
