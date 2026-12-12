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
    "Hearth helpers run on our own GPUs: free and private, unlike your own tokens. "
    "Use them for bounded file, log and test grunt work as directed by the project's delegation policy."
)

DELEGATE_DESC = """Delegate a bounded coding task to a free, private Hearth helper on our GPUs. Pass file paths rather than contents whenever possible, with a precise instruction for exactly what to return. Inputs up to 2 MB are split across helper chunks automatically; beyond that, omitted files are listed in the notes."""

RUN_DESC = """Run an allowlisted test, lint, type-check or build command locally and return a short pass/fail summary with root causes. Use this instead of reading raw command output yourself."""

FEEDBACK_DESC = """Report a wrong or unhelpful Hearth helper answer. Call this only when the answer was wrong, always with ok=false and a short note."""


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
        diff_staged: Annotated[
            bool,
            Field(description="Read the repository's staged git diff locally and use it as the content. Use for commit messages."),
        ] = False,
    ) -> str:
        try:
            return (await tools.delegate(instruction, paths, text, kind, diff_staged=diff_staged)).render()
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

    return mcp


def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep per-request INFO lines out of the agent's MCP log
    build_server().run()


if __name__ == "__main__":
    main()
