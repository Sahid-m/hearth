"""Tool logic, independent of the MCP SDK so it is easy to test and reuse (`hearth status`)."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime

from hearth.common import config
from hearth.common.kinds import classify_kind
from hearth.common.schema import Kind, TaskResponse

from . import client, commands, files

# Helper input budget is ~28k tokens. Line-numbered code tokenizes at ~3-3.5 chars/token, not 4, so take 70% of
# the 4 chars/token figure (~78k chars) to leave room for the system prompt, instruction and line-number overhead.
CHUNK_CHARS = int(os.environ.get("HEARTH_CHUNK_CHARS", str(int(config.HELPER_MAX_INPUT_TOKENS * 4 * 0.7))))
MAP_CONCURRENCY = 8
DEFAULT_RUN_INSTRUCTION = (
    "Summarize this command output: did it pass? list each failure/error with file:line and the root-cause message."
)
FALLBACK_TAIL_LINES = 60


class ToolFailure(Exception):
    """A failure whose message is meant for the calling agent verbatim."""


def unavailable(reason: str) -> ToolFailure:
    return ToolFailure(f"Hearth helper unavailable ({reason}). Do this task yourself.")


@dataclass
class DelegateResult:
    answer: str
    task_id: str
    kind: str
    model: str
    input_tokens_saved: int
    latency_ms: int
    chunks: int = 1
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "answer": self.answer, "task_id": self.task_id, "kind": self.kind, "model": self.model,
            "input_tokens_saved": self.input_tokens_saved, "latency_ms": self.latency_ms,
            "chunks": self.chunks, "notes": self.notes,
        }

    def render(self) -> str:
        meta = (
            f"hearth: task_id={self.task_id} kind={self.kind} model={self.model} "
            f"input_tokens_saved={self.input_tokens_saved} latency_ms={self.latency_ms}"
        )
        if self.chunks > 1:
            meta += f" chunks={self.chunks}"
        out = f"{self.answer.strip()}\n\n---\n{meta}"
        if self.notes:
            out += "\nnotes: " + " | ".join(self.notes)
        return out


def _normalize_paths(paths: list[str] | str | None) -> list[str]:
    if paths is None:
        return []
    if isinstance(paths, str):
        s = paths.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(p) for p in parsed if str(p).strip()]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return [str(p) for p in paths if str(p).strip()]


def _coerce_kind(kind: Kind | str | None) -> Kind | None:
    if kind is None or kind == "":
        return None
    try:
        return Kind(kind)
    except ValueError:
        return None


async def _one(instruction: str, content: str, kind: Kind | None, repo_hash: str) -> TaskResponse:
    return await client.post_task(instruction, content, kind, repo_hash)


async def _run_content(
    instruction: str, gathered: list[tuple[str, str]], text: str | None, kind: Kind | None, repo_hash: str,
    notes: list[str],
) -> DelegateResult:
    t0 = time.monotonic()
    content = files.pack(gathered, text)
    limit = CHUNK_CHARS
    if len(content) <= limit:
        try:
            r = await _one(instruction, content, kind, repo_hash)
        except client.HearthUnavailable as e:
            raise unavailable(str(e)) from e
        return DelegateResult(
            r.answer, r.task_id, str(r.kind), r.model, r.est_frontier_tokens_saved,
            int((time.monotonic() - t0) * 1000), 1, notes,
        )

    # Map-reduce: the content does not fit the helper's context.
    kind = kind or classify_kind(instruction)
    chunks = files.chunk(files.segments(gathered, text, limit), limit)
    n = len(chunks)
    sem = asyncio.Semaphore(MAP_CONCURRENCY)

    async def mapper(i: int, body: str) -> TaskResponse | Exception:
        locate_note = " Prefer definitions in source files over usages, tests or documentation; list every candidate implementation, not just the first." if kind == Kind.locate else ""
        part = (
            f"Extract information from chunk {i}/{n} that is relevant to the instruction below. You only see part "
            "of the content; do not try to answer the whole instruction, and do not invent missing facts. If this "
            "chunk is part of a file or directory named in the instruction, its contents are relevant. Report only "
            "what this chunk shows, citing file paths and line numbers exactly as shown. Say 'nothing relevant "
            f"in this chunk' if none.{locate_note}\n\nInstruction:\n{instruction}"
        )
        async with sem:
            try:
                return await _one(part, body, kind, repo_hash)
            except client.HearthUnavailable as e:
                return e

    results = await asyncio.gather(*(mapper(i, c) for i, c in enumerate(chunks, 1)))
    ok = [(i, r) for i, r in enumerate(results, 1) if isinstance(r, TaskResponse)]
    failed = [i for i, r in enumerate(results, 1) if not isinstance(r, TaskResponse)]
    if not ok:
        raise unavailable(str(results[0]))
    if failed:
        notes.append(f"chunk(s) {', '.join(map(str, failed))} of {n} failed; their content was not covered")
    saved = sum(r.est_frontier_tokens_saved for _, r in ok)
    partials = "\n".join(f"=== partial answer {i}/{n} ===\n{r.answer.strip()}\n" for i, r in ok)
    locate_note = " Prefer definitions in source files over usages, tests or documentation." if kind == Kind.locate else ""
    combine = (
        f"{instruction}\n\n(The content was too large and was split into {n} chunks. Below are extraction notes, "
        "one per chunk. Combine them into one final answer to the instruction: use only facts present in the notes, "
        "merge duplicates, drop 'nothing relevant' parts, keep file paths and line numbers, and say if something "
        f"important is missing or contradictory.{locate_note})"
    )
    try:
        final = await _one(combine, partials[: limit], kind, repo_hash)
        answer, task_id, model, kind_s = final.answer, final.task_id, final.model, str(final.kind)
    except client.HearthUnavailable as e:
        notes.append(f"combine step failed ({e}); returning the raw partial answers")
        last = ok[-1][1]
        answer, task_id, model, kind_s = partials, last.task_id, last.model, str(last.kind)
    return DelegateResult(answer, task_id, kind_s, model, saved, int((time.monotonic() - t0) * 1000), n, notes)


async def delegate(
    instruction: str, paths: list[str] | str | None = None, text: str | None = None,
    kind: Kind | str | None = None, cwd: str | None = None, diff_staged: bool = False,
) -> DelegateResult:
    if not instruction or not instruction.strip():
        raise ToolFailure("instruction is required: say exactly what the helper should produce.")
    root = files.repo_root(cwd)
    path_list = _normalize_paths(paths)
    notes: list[str] = []
    max_bytes = config.MAX_DELEGATE_TOTAL_BYTES
    if diff_staged:
        if path_list or text:
            raise ToolFailure("diff_staged=true cannot be combined with paths or text.")
        try:
            proc = subprocess.run(
                ["git", "diff", "--cached"], cwd=root, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise ToolFailure(f"could not read the staged git diff: {e}") from e
        if proc.returncode != 0:
            raise ToolFailure(f"could not read the staged git diff: {proc.stderr.decode('utf-8', 'replace').strip()}")
        text = proc.stdout.decode("utf-8", "replace")
        if not text.strip():
            raise ToolFailure("there are no staged changes to summarize.")
        kind = kind or Kind.commit_msg
    if text:
        tb = text.encode("utf-8", "replace")
        if len(tb) > max_bytes:
            text = tb[:max_bytes].decode("utf-8", "ignore")
            notes.append(f"text truncated to the {max_bytes // 1000} KB total input cap")
    used = len(text.encode("utf-8", "replace")) if text else 0
    g = files.gather(path_list, root, max_bytes=max_bytes, used_bytes=used)
    notes.extend(g.notes)
    if path_list and not g.files and not text:
        raise ToolFailure(
            "No readable files to send. " + " | ".join(g.notes or ["nothing matched"])
            + f" (paths are relative to the repo root {root})."
        )
    return await _run_content(instruction.strip(), g.files, text or None, _coerce_kind(kind), files.repo_hash(root), notes)


@dataclass
class RunSummary:
    summary: str
    exit_code: int | None
    task_id: str | None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"summary": self.summary, "exit_code": self.exit_code, "task_id": self.task_id, "notes": self.notes}

    def render(self) -> str:
        status = "PASSED" if self.exit_code == 0 else ("TIMED OUT" if self.exit_code is None else "FAILED")
        out = f"exit_code: {self.exit_code} ({status})\n\n{self.summary.strip()}\n\n---\nhearth: task_id={self.task_id}"
        if self.notes:
            out += "\nnotes: " + " | ".join(self.notes)
        return out


async def run_and_summarize(command: str, instruction: str | None = None, cwd: str | None = None) -> RunSummary:
    argv, reason = commands.check(command or "")
    if argv is None:
        raise ToolFailure(f"Refused: {reason}.")
    root = files.repo_root(cwd)
    res = await asyncio.to_thread(commands.run, argv, root)
    if res.error:
        raise ToolFailure(res.error)
    notes: list[str] = []
    if res.timed_out:
        notes.append(f"command timed out after {commands.TIMEOUT_S}s (partial output summarized)")
    if res.truncated:
        notes.append(f"output over {commands.MAX_OUTPUT_BYTES // 1000} KB; only the tail was summarized")
    if not res.output.strip():
        return RunSummary("(the command produced no output)", res.exit_code, None, notes)
    header = f"$ {command}\nexit code: {res.exit_code}{' (timed out)' if res.timed_out else ''}\n\n"
    try:
        r = await _run_content(
            (instruction or DEFAULT_RUN_INSTRUCTION).strip(), [], header + res.output, Kind.summarize,
            files.repo_hash(root), notes,
        )
    except ToolFailure as e:
        tail = "\n".join(res.output.rstrip().splitlines()[-FALLBACK_TAIL_LINES:])
        notes.append(str(e))
        return RunSummary(f"Helper unavailable; last {FALLBACK_TAIL_LINES} lines of output:\n{tail}", res.exit_code, None, notes)
    return RunSummary(r.answer, res.exit_code, r.task_id, r.notes)


async def feedback(task_id: str, ok: bool, note: str | None = None) -> str:
    if not task_id:
        raise ToolFailure("task_id is required (it is in the 'hearth:' line of the delegate result).")
    try:
        await client.post_feedback(task_id, ok, note)
    except client.HearthUnavailable as e:
        raise ToolFailure(f"Feedback not recorded ({e}).") from e
    return json.dumps({"recorded": True})


def _midnight_ts() -> float:
    now = datetime.now()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


async def status() -> str:
    lines: list[str] = []
    try:
        health = await client.get_json("/health")
        bits = []
        for k, v in health.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                bits.append(f"{k}={v}")
            elif isinstance(v, list):
                bits.append(f"{k}=[{', '.join(map(str, v[:6]))}{', ...' if len(v) > 6 else ''}]")
            elif isinstance(v, dict):
                bits.append(f"{k}={{" + ", ".join(f"{a}={b}" for a, b in list(v.items())[:6]) + "}")
        lines.append(f"Hearth API {client.api_url()}: UP" + (f" ({'; '.join(bits)})" if bits else ""))
    except client.HearthUnavailable as e:
        return f"Hearth API {client.api_url()}: DOWN ({e}). Do not delegate; do the work yourself."
    try:
        led = await client.get_json("/v1/ledger", params={"since": _midnight_ts()})
        def g(key: str, default: float = 0):
            v = led.get(key)
            return v if isinstance(v, (int, float)) else default

        lines.append(
            f"Today: {g('delegated_tasks', 0)} delegated tasks, {g('delegated_tokens_saved', 0):,} frontier tokens saved "
            f"(~${g('delegated_usd_saved', 0.0):.2f}); gateway {g('gateway_calls', 0)} calls, "
            f"{g('gateway_local', 0)} answered locally; GPU cost ${g('gpu_usd_cost', 0.0):.2f}; "
            f"net saved ${g('net_usd_saved', 0.0):.2f}"
        )
        by_kind = led.get("by_kind") or {}
        if by_kind:
            lines.append("By kind: " + ", ".join(
                f"{k}={v.get('tasks', v.get('n', v.get('count', '?')))}" if isinstance(v, dict) else f"{k}={v}"
                for k, v in sorted(by_kind.items())
            ))
    except client.HearthUnavailable as e:
        lines.append(f"Ledger unavailable ({e}).")
    return "\n".join(lines)

