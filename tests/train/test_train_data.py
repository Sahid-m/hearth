import json

from hearth.common import db
from hearth.common.prompts import SYSTEM
from hearth.common.schema import Kind
from hearth.train import data as D

from .conftest import FakeLLM


def test_skip_path_rules():
    for p in ["package-lock.json", "web/pnpm-lock.yaml", "go.sum", "vendor/x.go", "a/node_modules/b.js",
              "static/app.min.js", "api_pb2.py", "docs/zh/docs/index.md", "x/__snapshots__/a.snap"]:
        assert D.skip_path(p), p
    for p in ["src/flask/app.py", "docs/en/docs/index.md", "cmd/root.go", "packages/vite/src/node/config.ts"]:
        assert not D.skip_path(p), p


def test_commit_filtering(local_repo):
    repo, shas = local_repo
    commits = {c.sha: c for c in D.list_commits(repo)}
    eligible = {s for s, c in commits.items() if D.eligible(c)}
    assert shas["root"] not in eligible          # no parent (root / shallow boundary)
    assert shas["lock"] not in eligible          # lockfile
    assert shas["many"] not in eligible          # > 6 files
    assert shas["bot"] not in eligible           # bot author
    assert shas["vendor"] not in eligible        # vendored path
    assert shas["ok3"] in eligible

    picked = D.select_commits(repo, "me/repo", quota=100)
    got = {p["sha"] for p in picked}
    assert shas["tiny"] not in got and shas["huge"] not in got  # diff size window
    assert got == {shas[f"ok{i}"] for i in range(12)}
    for p in picked:
        assert D.MIN_DIFF_CHARS <= len(p["diff"]) <= D.MAX_DIFF_CHARS
        assert p["diff"].lstrip().startswith("pkg/")  # --stat header comes first
        assert "diff --git" in p["diff"]


def test_select_is_deterministic(local_repo):
    repo, _ = local_repo
    a = [p["sha"] for p in D.select_commits(repo, "me/repo", quota=5)]
    b = [p["sha"] for p in D.select_commits(repo, "me/repo", quota=5)]
    assert a == b and len(a) == 5


def _rec(repo, sha, group=None):
    meta = {"repo": repo, "sha": sha, "source": "oss"}
    if group:
        meta["group"] = group
    return {"messages": [], "meta": meta}


def test_split_deterministic_and_disjoint():
    recs = [_rec(f"r{i % 5}", f"sha{i}") for i in range(200)]
    train, test = D.split_records(recs)
    train2, test2 = D.split_records(list(reversed(recs)))
    key = lambda r: (r["meta"]["repo"], r["meta"]["sha"])  # noqa: E731
    assert sorted(map(key, test)) == sorted(map(key, test2))
    assert not set(map(key, train)) & set(map(key, test))
    assert len(test) == 40 and len(train) == 160


def test_split_keeps_groups_together():
    recs = [_rec("r", f"file{i % 10}#{i}", group=f"r:file{i % 10}") for i in range(100)]
    train, test = D.split_records(recs)
    g_train = {r["meta"]["group"] for r in train}
    g_test = {r["meta"]["group"] for r in test}
    assert g_test and not g_train & g_test


def _teacher_reply(messages, **kw):
    user = messages[-1]["content"]
    if "pkg/mod5.py" in user:
        return "Here is your commit message: added stuff"  # fails the format check -> dropped
    return "feat(pkg): add module helpers"


def test_build_commit_msg_end_to_end(tmp_path, local_repo, monkeypatch):
    repo, shas = local_repo
    monkeypatch.setattr(D, "clone_repo", lambda slug, repos_dir, depth=0: repo)
    # Logbook: one good task, one negative-feedback task (excluded).
    dbp = tmp_path / "hearth.db"
    conn = db.connect(dbp)
    good_diff = "diff --git a/x.py b/x.py\n" + "+print('logbook change')\n" * 10
    for tid, fb in (("t_good", None), ("t_bad", 0)):
        db.insert(conn, "tasks", {"id": tid, "ts": 1.0, "client": "claude-code", "kind": "commit_msg",
                                  "instruction": "Write a commit message", "content": good_diff + tid,
                                  "answer": "update", "feedback_ok": fb})
    conn.close()
    teacher = FakeLLM(_teacher_reply)
    out = tmp_path / "ds"
    stats = D.build(Kind.commit_msg, n=10, out_dir=out, repos_dir=tmp_path / "repos", teacher=teacher, db_path=dbp,
                    repos=[("me/repo", "python")])

    train = D.read_jsonl(out / "train.jsonl")
    test = D.read_jsonl(out / "test.jsonl")
    allr = train + test
    assert stats["n_train"] == len(train) and stats["n_test"] == len(test)
    assert json.loads((out / "stats.json").read_text())["kind"] == "commit_msg"
    assert stats["dropped"]  # the bad teacher answer was dropped
    assert not {r["meta"]["sha"] for r in train} & {r["meta"]["sha"] for r in test}
    sources = {r["meta"]["source"] for r in allr}
    assert sources == {"oss", "logbook"}
    assert not any(r["meta"]["sha"] == "t_bad" for r in allr)
    for r in allr:
        sys_m, user_m, asst = r["messages"]
        assert sys_m == {"role": "system", "content": SYSTEM[Kind.commit_msg]}
        assert user_m["role"] == "user" and "Content:\n" in user_m["content"]
        assert asst["role"] == "assistant" and asst["content"].startswith("feat(pkg):")
    oss = [r for r in allr if r["meta"]["source"] == "oss"]
    assert all(r["meta"]["human"].startswith("Add module") for r in oss)
    assert all("mod5.py" not in r["messages"][1]["content"] for r in allr)
    # teacher saw exactly the serving prompt (system + user)
    assert teacher.calls[0][0]["content"] == SYSTEM[Kind.commit_msg]


def test_logbook_missing_db_is_fine(tmp_path):
    assert D.logbook_rows(Kind.commit_msg, tmp_path / "nope.db") == []


def test_logbook_filters(tmp_path):
    dbp = tmp_path / "h.db"
    conn = db.connect(dbp)
    rows = [("a", "commit_msg", None, "x" * 100), ("b", "commit_msg", 1, "y" * 100), ("c", "commit_msg", 0, "z" * 100),
            ("d", "summarize", 1, "w" * 100), ("e", "commit_msg", 1, "short")]
    for tid, kind, fb, content in rows:
        db.insert(conn, "tasks", {"id": tid, "ts": 1.0, "client": "codex", "kind": kind, "instruction": "i",
                                  "content": content, "answer": "a", "feedback_ok": fb})
    conn.close()
    got = {r["sha"] for r in D.logbook_rows(Kind.commit_msg, dbp)}
    assert got == {"a", "b"}


def test_relabel_keeps_rows_and_split(tmp_path):
    from hearth.common.prompts import messages_for
    rows = {}
    for split, shas in (("train", ["a", "b", "c"]), ("test", ["d"])):
        rows[split] = []
        for sha in shas:
            m = messages_for(Kind.commit_msg, "Write a commit message for this diff.", f"diff {sha}")
            m[0]["content"] = "OLD PROMPT"
            m.append({"role": "assistant", "content": "feat: old\n\n- body"})
            rows[split].append({"messages": m, "meta": {"repo": "r", "sha": sha, "source": "oss", "human": "h"}})
        D.write_jsonl(tmp_path / f"{split}.jsonl", rows[split])

    def teacher(messages, **kw):
        assert messages[0]["content"] == SYSTEM[Kind.commit_msg]
        return "fix: x\n\nbody" if "diff c" in messages[1]["content"] else "feat(core): new subject"

    stats = D.relabel(Kind.commit_msg, tmp_path, FakeLLM(teacher))
    train, test = D.read_jsonl(tmp_path / "train.jsonl"), D.read_jsonl(tmp_path / "test.jsonl")
    assert [r["meta"]["sha"] for r in train] == ["a", "b"] and [r["meta"]["sha"] for r in test] == ["d"]
    assert stats["n_train"] == 2 and sum(stats["dropped_train"].values()) == 1
    for r in train + test:
        assert r["messages"][0]["content"] == SYSTEM[Kind.commit_msg]
        assert r["messages"][2]["content"] == "feat(core): new subject"
        assert r["meta"]["prev_label"] == "feat: old\n\n- body"
    assert (tmp_path / "train.prev.jsonl").exists()
