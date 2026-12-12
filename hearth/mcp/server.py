"""Hearth MCP shim (stdio). Runs on the dev machine: reads files and runs commands locally, sends the content to
the Hearth API on our GPUs, and returns only the helper's answer to the frontier agent."""
from __future__ import annotations

import logging
from typing import Annotated

from pydantic import Field

from hearth.common.schema import Kind

from . import tools

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]

try:
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover
    ToolAnnotations = None  # type: ignore[assignment,misc]

INSTRUCTIONS = (
    "Hearth = helper agents on our own GPUs: free and private, unlike your own tokens. Hand them bounded grunt work "
    "so file contents and logs never enter your context: call hearth_delegate with file PATHS (not pasted contents) "
    "before reading big files, logs or several files; call hearth_run_and_summarize instead of running tests/lint/"
    "build yourself. Keep planning, design, edits and the final answer for yourself. Check the helper's answer; "
    "report bad ones with hearth_feedback(ok=false) and then do the work yourself."
)

DELEGATE_DESC = """Delegate a bounded task to a Hearth helper agent running on our own GPUs. Free and private: use it instead of reading files yourself, so their contents never enter your context.

Pass PATHS, not contents: the shim reads the files locally (files, directories, or globs like "src/**/*.py", relative to the repo root) and sends them to the helper with line numbers, so answers cite file:line. Up to 400 KB per call; bigger inputs are split and combined automatically.

Use it FIRST when you would otherwise read a file over ~200 lines, any log, or more than 2 files just to understand them. Good tasks: summarize a file/module/log, explain how code works, locate where something is implemented (returns paths + line numbers), write a commit message (pass the diff as `text`), docstrings, test stubs, boilerplate, format conversions, first-pass code review.
Keep for yourself: planning, design decisions, multi-file edits, security-sensitive work, the final answer.

Write a precise instruction saying exactly what to return (e.g. "List every function that writes to the cache, with file:line and one line on why"). The result is the helper's answer plus a 'hearth:' line with task_id. Verify before acting; if wrong, call hearth_feedback(ok=false) and do it yourself."""

RUN_DESC = """Run a test, lint, type-check or build command locally and get back a short summary (pass/fail, each failure with file:line and root-cause message) instead of the raw output. Free and private, runs on our GPUs: use it instead of running these commands yourself and reading their output.

Allowed (one plain command, no pipes/&&/redirects): pytest, python -m pytest, uv run pytest, npm/pnpm/yarn test | run test | run lint | run build, npx tsc/eslint/vitest/jest, cargo test/build/check/clippy, go test/build/vet, make test/lint/build, ruff check, mypy, and similar. Runs from the repo root, 300 s timeout.

Optional `instruction` focuses the summary (e.g. "only the failures in tests/api, with the assertion values")."""

FEEDBACK_DESC = """Tell Hearth whether a helper answer was useful. ok=false (with a short note on what was wrong) when the answer was wrong or unhelpful, then do the work yourself; ok=true when you used it. This trains the helpers, so call it after checking a hearth_delegate or hearth_run_and_summarize result. task_id is in the result's 'hearth:' line."""

STATUS_DESC = """Check whether the Hearth helpers are up and see today's savings (tasks delegated, frontier tokens and $ saved). Call it if a Hearth tool failed, or when asked about Hearth."""


def _annotations(read_only: bool, title: str):
    if ToolAnnotations is None:
        return None
    return ToolAnnotations(title=title, readOnlyHint=read_only, destructiveHint=False, idempotentHint=read_only, openWorldHint=False)


def build_server() -> _Server:
    mcp = _Server("hearth", instructions=INSTRUCTIONS)

    @mcp.tool(name="hearth_delegate", description=DELEGATE_DESC, annotations=_annotations(True, "Delegate to a Hearth helper"), structured_output=False)
    async def hearth_delegate(
        instruction: Annotated[str, Field(description="Exactly what the helper should produce.")],
        paths: Annotated[
            list[str] | str | None,
            Field(description="Files, directories or globs to read locally, relative to the repo root. Preferred over `text`."),
        ] = None,
        text: Annotated[
            str | None,
            Field(description="Extra content you already have (e.g. a git diff for a commit message). Don't paste files you could pass as paths."),
        ] = None,
        kind: Annotated[
            Kind | None,
            Field(description="Task type; omit to auto-detect."),
        ] = None,
    ) -> str:
        try:
            return (await tools.delegate(instruction, paths, text, kind)).render()
        except tools.ToolFailure as e:
            raise ToolError(str(e)) from e

    @mcp.tool(name="hearth_run_and_summarize", description=RUN_DESC, annotations=_annotations(False, "Run tests/lint/build and summarize"), structured_output=False)
    async def hearth_run_and_summarize(
        command: Annotated[str, Field(description="One allowlisted command, e.g. 'pytest -x tests/api' or 'npm test'.")],
        instruction: Annotated[str | None, Field(description="Optional focus for the summary.")] = None,
    ) -> str:
        try:
            return (await tools.run_and_summarize(command, instruction)).render()
        except tools.ToolFailure as e:
            raise ToolError(str(e)) from e

    @mcp.tool(name="hearth_feedback", description=FEEDBACK_DESC, annotations=_annotations(False, "Rate a Hearth answer"), structured_output=False)
    async def hearth_feedback(
        task_id: Annotated[str, Field(description="task_id from the 'hearth:' line of the result.")],
        ok: Annotated[bool, Field(description="true if the answer was correct and useful.")],
        note: Annotated[str | None, Field(description="What was wrong or missing (short).")] = None,
    ) -> str:
        try:
            return await tools.feedback(task_id, ok, note)
        except tools.ToolFailure as e:
            raise ToolError(str(e)) from e

    @mcp.tool(name="hearth_status", description=STATUS_DESC, annotations=_annotations(True, "Hearth status"), structured_output=False)
    async def hearth_status() -> str:
        return await tools.status()

    return mcp


def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep per-request INFO lines out of the agent's MCP log
    build_server().run()


if __name__ == "__main__":
    main()
