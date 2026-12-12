"""Verified generation for the component specialist: generate, compile-check, feed the errors back, repeat.

The served system is "model + local verifier": a .tsx answer that fails the static import check or `tsc --strict`
goes back to the SAME model with its errors for up to `rounds` repair turns. The loop is pure orchestration: the
caller supplies `check` (batched: {key: code} -> {key: [problem lines]}) and `ask` (batched: {key: messages} ->
{key: new code}), so the exam (one tsc per round over the sandbox) and, later, the MCP shim can share it.
"""
from __future__ import annotations

from typing import Callable, Hashable

MAX_ERROR_LINES = 12
MAX_ERROR_CHARS = 2500

REPAIR_INSTRUCTION = ("This file fails to type-check under strict mode with these errors:\n{errors}\n"
                      "Return the complete corrected file only.")


def format_errors(problems: list[str]) -> str:
    """Trim a file's problem list to something a small model can act on."""
    lines = [p.strip() for p in problems if p and p.strip()][:MAX_ERROR_LINES]
    more = len([p for p in problems if p and p.strip()]) - len(lines)
    text = "\n".join(lines)
    if len(text) > MAX_ERROR_CHARS:
        text = text[:MAX_ERROR_CHARS] + "\n..."
    if more > 0:
        text += f"\n(+{more} more errors)"
    return text


def repair_messages(messages: list[dict], answer: str, problems: list[str]) -> list[dict]:
    """Original conversation + the failing answer + one user turn with its errors."""
    return list(messages) + [{"role": "assistant", "content": answer},
                             {"role": "user", "content": REPAIR_INSTRUCTION.format(errors=format_errors(problems))}]


def verify_and_repair(codes: dict[Hashable, str | None], messages: dict[Hashable, list[dict]],
                      check: Callable[[dict[Hashable, str]], dict[Hashable, list[str]]],
                      ask: Callable[[dict[Hashable, list[dict]]], dict[Hashable, str | None]],
                      rounds: int = 2) -> dict:
    """-> {"codes": final codes, "rounds": {key: repair rounds used}, "ok_before": {key: bool}, "ok_after": {...}}.

    Each round checks every still-failing file in ONE `check` call and asks for all repairs in ONE `ask` call.
    A repair that comes back empty keeps the previous answer. Keys whose code is None (generation failed) are
    never repaired and stay failing."""
    codes = dict(codes)
    used = {k: 0 for k in codes}
    live = {k: c for k, c in codes.items() if c}
    problems = check(live) if live else {}
    ok_before = {k: bool(codes[k]) and not problems.get(k) for k in codes}
    failing = [k for k in live if problems.get(k)]
    for _ in range(rounds):
        if not failing:
            break
        fixed = ask({k: repair_messages(messages[k], codes[k], problems[k]) for k in failing})
        changed = {}
        for k in failing:
            used[k] += 1
            if fixed.get(k):
                codes[k] = fixed[k]
                changed[k] = fixed[k]
        if not changed:
            break
        new_problems = check(changed)
        for k in changed:
            problems[k] = new_problems.get(k, [])
        failing = [k for k in failing if problems.get(k)]
    ok_after = {k: bool(codes[k]) and not problems.get(k) for k in codes}
    return {"codes": codes, "rounds": used, "ok_before": ok_before, "ok_after": ok_after, "problems": problems}
