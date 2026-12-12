import json
import subprocess
from pathlib import Path

import pytest

from bench import agents as ag
from bench import report, run
from bench import tasks as tk
from bench import workdir as wd

FIX = Path(__file__).parent / "fixtures"
REAL_BASE = wd.base_path()
needs_real = pytest.mark.skipif(not (REAL_BASE / ".git").exists(), reason="target repo not cloned (bench/workdir)")


# ---------------------------------------------------------------- parsers

def test_parse_claude_real_fixture():
    u = ag.Claude.parse((FIX / "claude_ok.json").read_text())
    assert u.answer == "ok"
    assert u.usd == pytest.approx(0.1524162)
    assert (u.input_tokens, u.output_tokens) == (2, 4)
    assert u.cache_read_tokens == 12481 and u.cache_write_tokens == 18729
    assert u.model and u.model.startswith("claude-") and not u.is_error


def test_parse_claude_stream_last_result_line_and_garbage():
    lines = ['{"type":"system"}', 'not json',
             json.dumps({"type": "result", "result": "hi", "total_cost_usd": 0.5,
                         "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 7,
                                   "cache_creation_input_tokens": 1}})]
    u = ag.Claude.parse("\n".join(lines))
    assert (u.answer, u.usd, u.input_tokens, u.cache_read_tokens, u.cache_write_tokens) == ("hi", 0.5, 10, 7, 1)
    bad = ag.Claude.parse("boom")
    assert bad.is_error and bad.usd == 0


def test_parse_codex_real_fixture():
    u = ag.Codex.parse((FIX / "codex_ok.jsonl").read_text())
    assert u.answer == "ok"
    assert u.input_tokens == 17900 - 7296 and u.cache_read_tokens == 7296 and u.output_tokens == 5
    assert u.usd > 0 and u.extra["priced_as"] == ag.CODEX_PRICING_MODEL
    assert u.tool_calls_hearth == 0


def test_parse_codex_sums_turns_and_counts_hearth_calls():
    evs = [
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "hearth", "tool": "hearth_delegate"}},
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "other", "tool": "x"}},
        {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 10}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "first"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "final"}},
        {"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 50, "output_tokens": 5}},
    ]
    u = ag.Codex.parse("\n".join(json.dumps(e) for e in evs), model="gpt-5-mini")
    assert u.answer == "final" and u.tool_calls_hearth == 1
    assert (u.input_tokens, u.cache_read_tokens, u.output_tokens) == (60, 90, 15)
    from hearth.common import pricing
    assert u.usd == pytest.approx(pricing.usd("gpt-5-mini", 60, 15, 90))


def test_parse_opencode_events_and_plain_text():
    evs = [{"type": "step_finish", "part": {"tokens": {"input": 10, "output": 4, "reasoning": 1,
                                                        "cache": {"read": 5, "write": 2}}, "cost": 0.01}},
           {"type": "text", "part": {"type": "text", "text": "answer"}},
           {"type": "tool_use", "part": {"type": "tool", "tool": "hearth_hearth_delegate"}}]
    u = ag.OpenCode.parse("\n".join(json.dumps(e) for e in evs))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (10, 5, 5, 2)
    assert u.usd == pytest.approx(0.01) and u.answer == "answer" and u.tool_calls_hearth == 1
    assert ag.OpenCode.parse("just text\n").answer == "just text"


def test_parse_opencode_counts_codemode_hearth_calls():
    ev = {"type": "tool_use", "part": {"type": "tool", "tool": "execute", "metadata": {"metadata": {
        "toolCalls": [{"tool": "hearth.hearth_delegate"}, {"tool": "other"}]}}}}
    assert ag.OpenCode.parse(json.dumps(ev)).tool_calls_hearth == 1


# ---------------------------------------------------------------- invocations

def test_claude_invocation_modes(tmp_path):
    c = ag.Claude()
    base = c.invocation("do it", tmp_path, "baseline", "tag1", tmp_path)
    assert "--strict-mcp-config" in base.argv and "--append-system-prompt" not in base.argv
    cfg = json.loads(base.files[base.argv[base.argv.index("--mcp-config") + 1]])
    assert cfg == {"mcpServers": {}}
    h = c.invocation("do it", tmp_path, "hearth", "tag2", tmp_path, model="sonnet")
    cfg = json.loads(h.files[h.argv[h.argv.index("--mcp-config") + 1]])
    srv = cfg["mcpServers"]["hearth"]
    assert srv["env"]["HEARTH_RUN_TAG"] == "tag2" and srv["env"]["HEARTH_CLIENT"] == "claude-code"
    assert srv["command"].endswith("hearth-mcp")
    assert "--append-system-prompt" in h.argv and h.argv[h.argv.index("--model") + 1] == "sonnet"
    assert h.argv[1:3] == ["-p", "do it"]


def test_codex_invocation_modes(tmp_path):
    c = ag.Codex()
    base = c.invocation("task", tmp_path, "baseline", "t", tmp_path)
    assert "--ignore-user-config" in base.argv and not any("mcp_servers" in a for a in base.argv)
    assert base.argv[-1] == "task" and not base.files
    h = c.invocation("task", tmp_path, "hearth", "t9", tmp_path)
    joined = " ".join(h.argv)
    assert "--ignore-user-config" in h.argv and "mcp_servers.hearth.command=" in joined
    assert 'HEARTH_RUN_TAG="t9"' in joined and 'HEARTH_CLIENT="codex"' in joined
    assert "<!-- hearth:begin -->" in h.files[str(tmp_path / "AGENTS.md")]


def test_opencode_invocation_modes(tmp_path):
    c = ag.OpenCode()
    base = c.invocation("task", tmp_path, "baseline", "tb", tmp_path, model="openai/gpt-5.4-mini")
    cfg = json.loads(base.files[str(tmp_path / "opencode.json")])
    assert cfg["mcp"]["servers"]["hearth"]["disabled"] is True
    assert cfg["providers"]["openai"]["settings"]["baseURL"].endswith(":8787/v1")
    assert "OPENCODE_CONFIG" not in base.env and "--standalone" in base.argv and "--auto" in base.argv
    assert "--title" in base.argv and cfg["permissions"] == [{"action": "skill", "resource": "*", "effect": "deny"}]

    h = c.invocation("task", tmp_path, "hearth", "th", tmp_path)
    cfg = json.loads(h.files[str(tmp_path / "opencode.json")])
    srv = cfg["mcp"]["servers"]["hearth"]
    assert srv["disabled"] is False and srv["codemode"] is False and "enabled" not in srv
    assert srv["timeout"]["execution"] == 300000
    assert srv["environment"]["HEARTH_RUN_TAG"] == "th" and srv["environment"]["HEARTH_CLIENT"] == "opencode"
    assert srv["command"][0].endswith("hearth-mcp")
    assert "<!-- hearth:begin -->" in h.files[str(tmp_path / "AGENTS.md")]


def test_write_files_excludes_agents_md(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    inv = ag.Invocation(argv=[], env={}, cwd=tmp_path, files={str(tmp_path / "AGENTS.md"): "policy"})
    ag.write_files(inv)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=tmp_path, capture_output=True, text=True).stdout
    assert "AGENTS.md" not in st


# ---------------------------------------------------------------- checkers

def test_check_commit_message():
    ok = tk.check_commit_message("feat(first): add optional pred argument\n\n- filter before taking", Path("."))
    assert ok.ok
    assert tk.check_commit_message("```\nAdd pred argument to first()\n```", Path(".")).ok
    assert not tk.check_commit_message("", Path(".")).ok
    assert not tk.check_commit_message("Here is the commit message: feat: x", Path(".")).ok
    assert not tk.check_commit_message("feat: " + "x" * 80, Path(".")).ok


def test_check_failing_test_and_locate_and_explain():
    assert tk.check_failing_test("`test_nonseq_reversed` fails: always_reversible returns iter()", Path(".")).ok
    assert not tk.check_failing_test("some test fails", Path(".")).ok
    assert tk.check_locate("It's the `peekable` class in more_itertools/more.py.", Path(".")).ok
    assert not tk.check_locate("Look in recipes.py", Path(".")).ok
    good = "windowed yields tuples: a sliding window of width n; step moves it; fillvalue pads the last one"
    assert tk.check_explain(good, Path(".")).ok
    assert not tk.check_explain("windowed is a function", Path(".")).ok


def test_new_heavy_task_checkers():
    ci = ("- CountCycleTests::test_basic\n- MarkEndsTests::test_basic\n"
          "- AlwaysReversibleTests::test_nonseq_reversed\n")
    assert tk.check_ci_log_triage(ci, Path(".")).ok
    assert not tk.check_ci_log_triage("CountCycleTests::test_basic only", Path(".")).ok
    overview = ("more.py has peekable, chunked and windowed; recipes.py has take and grouper; "
                "__init__.py re-exports them; test_more.py and test_recipes.py mirror the modules")
    assert tk.check_package_overview(overview, Path(".")).ok
    assert not tk.check_package_overview("more.py and recipes.py", Path(".")).ok


def test_strip_fences_and_mentions():
    assert tk.strip_fences("```text\nfix: a\n```") == "fix: a"
    assert tk.mentions("use take() and nth", "take") and not tk.mentions("intake", "take")


def test_select_tasks():
    assert len(tk.select("all")) == 8
    assert [t.id for t in tk.select("1,commit_message")] == ["summarize_module", "commit_message"]
    with pytest.raises(SystemExit):
        tk.select("nope")


# ---------------------------------------------------------------- workdir (tiny local repo)

@pytest.fixture
def tiny_repo(tmp_path):
    repo = tmp_path / "base"
    repo.mkdir()
    g = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    g("init", "-q")
    g("config", "user.email", "t@t"); g("config", "user.name", "t")
    (repo / "a.txt").write_text("v1\n")
    g("add", "."); g("commit", "-qm", "one"); g("tag", "v1")
    (repo / "a.txt").write_text("v2\n")
    g("commit", "-qam", "two")
    return repo


def test_fresh_copy_and_reset(tiny_repo, tmp_path):
    runs = tmp_path / "runs"
    copy = wd.fresh_copy("r1", base=tiny_repo, runs=runs, ref="v1")
    assert (copy / "a.txt").read_text() == "v1\n"
    (copy / "a.txt").write_text("dirty\n")
    (copy / "junk.pyc").write_text("x")
    (copy / "new").mkdir(); (copy / "new" / "f").write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=copy, check=True)
    wd.reset(copy, "v1")
    assert (copy / "a.txt").read_text() == "v1\n"
    assert not (copy / "junk.pyc").exists() and not (copy / "new").exists()
    assert subprocess.run(["git", "status", "--porcelain"], cwd=copy, capture_output=True, text=True).stdout == ""
    # a second fresh copy with the same name replaces the first
    (copy / "marker").write_text("x")
    copy2 = wd.fresh_copy("r1", base=tiny_repo, runs=runs, ref="v1")
    assert copy2 == copy and not (copy2 / "marker").exists()
    assert (tiny_repo / "a.txt").read_text() == "v2\n"  # base untouched


# ---------------------------------------------------------------- real target repo (if cloned)

@needs_real
def test_real_task_setups_and_checkers(tmp_path):
    copy = wd.fresh_copy("t_setup", base=REAL_BASE, runs=tmp_path)
    assert tk.check_summary("take tabulate consume nth all_equal quantify pad_none ncycles dotproduct flatten "
                            "repeatfunc grouper roundrobin partition powerset", copy).ok
    assert not tk.check_summary("take and nth", copy).ok
    # docstring task: fails before, passes once a docstring is added
    assert not tk.check_docstring("", copy).ok
    more = copy / "more_itertools" / "more.py"
    more.write_text(more.read_text().replace(
        "def _ichunk(iterator, n):\n", 'def _ichunk(iterator, n):\n    """Return a lazy chunk of up to n items and a materialiser."""\n', 1))
    assert tk.check_docstring("", copy).ok
    wd.reset(copy)
    # failing-test task: the bug patch applies and breaks exactly the expected test
    tk.BY_ID["failing_test"].setup(copy)
    ok, tail = tk.run_tests(copy)
    assert not ok and "FAILED" in tail
    wd.reset(copy)
    # commit-message task: patch is staged
    tk.BY_ID["commit_message"].setup(copy)
    staged = subprocess.run(["git", "diff", "--cached", "--stat"], cwd=copy, capture_output=True, text=True).stdout
    assert "more.py" in staged and "test_more.py" in staged
    wd.reset(copy)
    # CI-triage task: all three bug patches apply together
    tk.BY_ID["ci_log_triage"].setup(copy)
    diff = subprocess.run(["git", "diff"], cwd=copy, capture_output=True, text=True).stdout
    assert "always_reversible" in diff and "count_cycle" in diff and "mark_ends" in diff


@needs_real
def test_dry_run_prepares_everything_without_calling_agents(monkeypatch, capsys):
    calls = []
    real_run = subprocess.run

    def guarded(argv, *a, **k):
        if argv and argv[0] in ("claude", "codex", "opencode"):
            calls.append(argv)
            raise AssertionError("no agent calls in a dry run")
        return real_run(argv, *a, **k)
    monkeypatch.setattr(subprocess, "run", guarded)
    monkeypatch.setattr(ag.Claude, "available", lambda self: True)
    monkeypatch.setattr(ag.Codex, "available", lambda self: True)
    monkeypatch.setattr(ag.OpenCode, "available", lambda self: False)
    posted = []
    monkeypatch.setattr(run, "post_rows", lambda rows, api_url=None: posted.append(rows) or (True, ""))
    rc = run.main(["--agents", "claude,codex,opencode", "--tasks", "all", "--dry-run", "--group", "pytest-dry"])
    assert rc == 0 and not calls and not posted
    err = capsys.readouterr().err
    assert "skip opencode" in err and err.count("[dry-run]") == 32
    assert not (run.RESULTS / "pytest-dry.json").exists()
    assert not list(wd.RUNS.glob("pytest-dry*"))


# ---------------------------------------------------------------- delegations, results, report

def test_count_delegations(monkeypatch):
    class R:
        def __init__(self, data): self.data = data
        def raise_for_status(self): pass
        def json(self): return self.data
    rows = [{"repo_hash": "tagA", "gpu_seconds": 1.5}, {"repo_hash": "tagA", "gpu_seconds": 2}, {"repo_hash": "other"}]
    monkeypatch.setattr(run.httpx, "get", lambda *a, **k: R(rows))
    assert run.count_delegations("tagA") == (2, 3.5)

    def boom(*a, **k):
        raise run.httpx.ConnectError("down")
    monkeypatch.setattr(run.httpx, "get", boom)
    assert run.count_delegations("tagA") == (None, 0.0)


def _row(agent, task, mode, usd, tok, ok=1, deleg=0):
    return {"run_group": "g", "agent": agent, "task": task, "mode": mode, "usd": usd,
            "frontier_input_tokens": tok, "frontier_output_tokens": 0, "cache_read_tokens": 0,
            "cache_write_tokens": 0, "success": ok, "delegations": deleg, "wall_s": 10}


def test_make_row_matches_schema_columns():
    from hearth.common.schema import DDL
    import re
    cols = set(re.search(r"CREATE TABLE IF NOT EXISTS bench_runs \((.*?)\);", DDL, re.S).group(1).split("\n"))
    names = {c.strip().split()[0] for c in cols if c.strip()}
    row = run.make_row("g", "codex", tk.TASKS[0], "hearth", ag.Usage(usd=0.1), 3.0, tk.Check(True, "ok"), 2, 1.0, {})
    assert set(row) <= names and row["success"] == 1


def test_save_and_report(tmp_path):
    rows = [_row("codex", "t1", "baseline", 1.0, 1000), _row("codex", "t1", "hearth", 0.4, 300, deleg=2),
            _row("codex", "t2", "baseline", 0.5, 500, ok=0), _row("codex", "t2", "hearth", 0.5, 500, deleg=None)]
    path = run.save("g", rows, {"x": 1}, results_dir=tmp_path)
    group, loaded = report.load_rows(None, results_dir=tmp_path)
    assert group == "g" and len(loaded) == 4 and path.exists()
    out = report.render(loaded)
    assert "TOTAL (paired)" in out and "−40%" in out  # 1.5 -> 0.9 dollars
    s = report.summarise(loaded)
    assert s["codex"]["t2"]["hearth"]["delegations"] is None
    assert report.render([]) == "no bench rows"
