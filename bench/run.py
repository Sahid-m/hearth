"""Track 1 before/after: run the bench suite per agent, with and without Hearth.

    python -m bench.run --agents claude,codex,opencode --modes baseline,hearth --tasks all [--dry-run]

Every run gets a fresh copy of the pinned repo. Results go to bench/results/<run_group>.json (written after each
run) and are POSTed to {API_URL}/v1/bench at the end. Real runs spend the agents' own quota.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

from hearth.common import config

from . import agents as ag
from . import tasks as tk
from . import workdir as wd

RESULTS = Path(__file__).parent / "results"
MODES = ("baseline", "hearth")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def new_group() -> str:
    return time.strftime("bench-%Y%m%d-%H%M%S")


def run_tag_for(group: str, agent: str, task: str, mode: str) -> str:
    return f"{group}.{agent}.{task}.{mode}.{uuid.uuid4().hex[:6]}"


def count_delegations(run_tag: str, api_url: str | None = None, timeout: float = 5.0) -> tuple[int | None, float]:
    """(delegated tasks tagged with this run, their helper GPU seconds). (None, 0) if the API is unreachable."""
    base = (api_url or config.API_URL).rstrip("/")
    try:
        r = httpx.get(f"{base}/v1/tasks", params={"limit": 200, "repo_hash": run_tag}, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError):
        return None, 0.0
    rows = data if isinstance(data, list) else (data.get("items") or data.get("tasks") or [])
    mine = [t for t in rows if isinstance(t, dict) and t.get("repo_hash") == run_tag]
    return len(mine), float(sum(float(t.get("gpu_seconds") or 0) for t in mine))


def post_rows(rows: list[dict], api_url: str | None = None) -> tuple[bool, str]:
    base = (api_url or config.API_URL).rstrip("/")
    try:
        r = httpx.post(f"{base}/v1/bench", json=rows, timeout=15)
        r.raise_for_status()
        return True, f"posted {len(rows)} rows to {base}/v1/bench"
    except httpx.HTTPError as e:
        return False, f"could not POST to {base}/v1/bench ({type(e).__name__}); results are in the JSON file"


def save(group: str, rows: list[dict], meta: dict, results_dir: Path = RESULTS) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{group}.json"
    path.write_text(json.dumps({"run_group": group, "meta": meta, "rows": rows}, indent=1))
    return path


def make_row(group: str, agent_name: str, task: tk.Task, mode: str, usage: ag.Usage, wall_s: float,
             check: tk.Check, delegations: int | None, helper_gpu_s: float, raw: dict) -> dict:
    return {
        "id": f"b_{uuid.uuid4().hex[:12]}",
        "ts": time.time(),
        "run_group": group,
        "agent": agent_name,
        "task": task.id,
        "mode": mode,
        "frontier_input_tokens": usage.input_tokens,
        "frontier_output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "usd": round(usage.usd, 6),
        "wall_s": round(wall_s, 2),
        "success": int(check.ok),
        "delegations": delegations,
        "helper_gpu_seconds": round(helper_gpu_s, 2),
        "raw_json": json.dumps(raw),
    }


def run_one(agent, task: tk.Task, mode: str, group: str, base: Path, tmp: Path, timeout: int,
            model: str | None, keep: bool, dry_run: bool) -> dict | None:
    tag = run_tag_for(group, agent.name, task.id, mode)
    copy = wd.fresh_copy(tag.replace(".", "_"), base=base)
    try:
        task.setup(copy)
        inv = agent.invocation(task.prompt, copy, mode, tag, tmp, model=model)
        ag.write_files(inv)
        if dry_run:
            shown = [(a if len(a) < 120 else a[:117] + "...").replace("\n", " ") for a in inv.argv]
            log(f"  [dry-run] {agent.name:<11} {mode:<8} {task.id:<17} cwd={copy.name}")
            log(f"            $ {shlex.join(shown)}")
            return None
        bench_bin = str(Path(sys.executable).parent)
        env = {**os.environ, "PATH": bench_bin + os.pathsep + os.environ.get("PATH", ""), **inv.env}
        t0 = time.time()
        try:
            p = subprocess.run(inv.argv, cwd=inv.cwd, env=env, capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
            stdout, stderr, code, timed_out = p.stdout, p.stderr, p.returncode, False
        except subprocess.TimeoutExpired as e:
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
            code, timed_out = None, True
        wall = time.time() - t0
        usage = agent.parse(stdout, model)
        check = tk.Check(False, "agent timed out") if timed_out else task.check(usage.answer, copy)
        delegations, gpu_s = (0, 0.0) if mode == "baseline" else count_delegations(tag)
        if delegations is None and usage.tool_calls_hearth is not None and mode == "hearth":
            log(f"    (API unreachable: delegations unknown; agent output shows {usage.tool_calls_hearth} hearth tool calls)")
        raw = {"run_tag": tag, "exit_code": code, "timed_out": timed_out, "answer": usage.answer,
               "check": check.detail, "model": usage.model, "tool_calls_hearth": usage.tool_calls_hearth,
               "extra": usage.extra, "stderr_tail": stderr[-2000:], "stdout": stdout[-200_000:],
               "argv": [a if len(a) < 300 else a[:300] + "..." for a in inv.argv]}
        row = make_row(group, agent.name, task, mode, usage, wall, check, delegations, gpu_s, raw)
        mark = "ok " if check.ok else "FAIL"
        log(f"  {mark} {agent.name:<11} {mode:<8} {task.id:<17} {usage.usd:>8.4f}$ "
            f"in={usage.input_tokens} out={usage.output_tokens} cache_r={usage.cache_read_tokens} "
            f"cache_w={usage.cache_write_tokens} {wall:5.1f}s deleg={delegations}  {check.detail}")
        return row
    finally:
        if not keep:
            wd.remove(copy)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__.split("\n")[0])
    ap.add_argument("--agents", default="claude,codex,opencode")
    ap.add_argument("--modes", default="baseline,hearth")
    ap.add_argument("--tasks", default="all", help="all, or comma list of ids / 1-based numbers")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--group", default=None, help="run group name (default bench-<timestamp>)")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per agent run")
    ap.add_argument("--claude-model", default=None)
    ap.add_argument("--codex-model", default=None)
    ap.add_argument("--opencode-model", default=None)
    ap.add_argument("--keep", action="store_true", help="keep each run's workdir copy")
    ap.add_argument("--no-post", action="store_true", help="don't POST results to the Hearth API")
    ap.add_argument("--dry-run", action="store_true", help="prepare workdirs and print commands; no agent calls")
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            raise SystemExit(f"unknown mode {m!r}; choose from {', '.join(MODES)}")
    suite = tk.select(args.tasks)
    selected = []
    for name in [a for a in args.agents.split(",") if a.strip()]:
        agent = ag.get(name)
        if not agent.available():
            log(f"skip {agent.name}: `{agent.binary}` is not installed on this machine")
            continue
        selected.append(agent)
    if not selected:
        log("no agents available; nothing to run")
        return 1
    if "hearth" in modes and not Path(ag.hearth_mcp_command()).exists() and not args.dry_run:
        log(f"warning: hearth-mcp not found at {ag.hearth_mcp_command()}; hearth mode will have no helpers")

    group = args.group or new_group()
    base = wd.ensure_base()
    models = {"claude-code": args.claude_model, "codex": args.codex_model, "opencode": args.opencode_model}
    total = len(selected) * len(suite) * len(modes) * args.repeat
    log(f"{'DRY RUN · ' if args.dry_run else ''}group {group}: {len(selected)} agent(s) × {len(suite)} task(s) × "
        f"{len(modes)} mode(s) × {args.repeat} = {total} runs on {tk.REPO_NAME}@{tk.REPO_REF}")
    meta = {"repo": tk.REPO_URL, "ref": tk.REPO_REF, "agents": [a.name for a in selected], "modes": modes,
            "tasks": [t.id for t in suite], "repeat": args.repeat, "api_url": config.API_URL, "started": time.time()}
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="hearth-bench-") as tmpd:
        tmp = Path(tmpd)
        for agent in selected:
            for task in suite:
                for _ in range(args.repeat):
                    for mode in modes:
                        row = run_one(agent, task, mode, group, base, tmp, args.timeout, models[agent.name],
                                      args.keep, args.dry_run)
                        if row:
                            rows.append(row)
                            save(group, rows, meta)
    if args.dry_run:
        log("dry run complete: workdirs and patches OK, nothing executed, nothing posted")
        return 0
    path = save(group, rows, meta)
    log(f"wrote {path}")
    if not args.no_post and rows:
        ok, msg = post_rows(rows)
        log(msg)
    from .report import render
    print(render(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
