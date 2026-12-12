"""The delegation policy block `hearth init` writes into CLAUDE.md / AGENTS.md. Owned by the lead."""

BEGIN = "<!-- hearth:begin -->"
END = "<!-- hearth:end -->"

POLICY = """## Delegation policy (Hearth)

You have helper agents running on our own GPUs, exposed as the `hearth` MCP tools. They are free and private;
your own tokens are not. When a task depends on file, diff, log or test-output content, delegate before inspecting
that content yourself.

Delegate first:
- Call `hearth_delegate` with **paths**, not pasted contents, plus a precise instruction before opening any file
  over ~200 lines, any log, or more than 2 files to understand them. Do not grep/read first merely to scope the call.
- Summaries, architecture overviews, explaining code, locating behaviour, commit messages, docstrings, test stubs,
  boilerplate, UI components, format conversions, first-pass review.
- Tests/lint/build: call `hearth_run_and_summarize` instead of running them yourself. Do not re-read raw output after.
- Commit messages: don't read the diff. Write it to a file (`git diff --cached --output=.hearth-staged.diff`), pass
  `.hearth-staged.diff` as the only path, then delete it.

Keep for yourself: planning, design decisions, multi-file edits, anything security-sensitive, and the final answer.

Treat helper output as the evidence of record for delegated content. Sanity-check that it answers the question, but
don't re-read delegated files, diffs or logs to verify it; ask a focused follow-up delegation instead. If Hearth
reports skipped or truncated input, delegate the missing paths. Only if an answer is wrong, call `hearth_feedback`
with `ok=false` and a short note, then do the work yourself.
"""


def block() -> str:
    return f"{BEGIN}\n{POLICY}{END}\n"
