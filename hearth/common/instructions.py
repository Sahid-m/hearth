"""The delegation policy block `hearth init` writes into CLAUDE.md / AGENTS.md. Owned by the lead."""

BEGIN = "<!-- hearth:begin -->"
END = "<!-- hearth:end -->"

POLICY = """## Delegation policy (Hearth)

You have helper agents running on our own GPUs, exposed as the `hearth` MCP tools. They are free and private;
your own tokens are not. Use them for bounded grunt work so file contents never enter your context.

Delegate (call `hearth_delegate` with **paths**, not pasted contents, plus a precise instruction):
- Before reading any file over ~200 lines, any log, or more than 2 files just to understand them.
- Summaries, explaining code, finding where something is implemented, commit messages, docstrings,
  test stubs, boilerplate, format conversions, first-pass code review.
- Running tests/lint/build: call `hearth_run_and_summarize` instead of running them yourself and reading raw output.

Keep for yourself: planning, design decisions, multi-file edits, anything security-sensitive, and the final answer.

Check helper output before acting on it. If it is wrong or unhelpful, call `hearth_feedback` with `ok=false`
and a short note, then do the work yourself. If it was useful, call `hearth_feedback` with `ok=true`.
"""


def block() -> str:
    return f"{BEGIN}\n{POLICY}{END}\n"
