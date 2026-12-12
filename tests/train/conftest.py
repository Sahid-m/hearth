import subprocess
from pathlib import Path

import pytest


class FakeLLM:
    """Stands in for hearth.train.llm.LLM: `fn(messages, **kw) -> str` decides the reply."""

    def __init__(self, fn, model="fake-model"):
        self.fn = fn
        self.model = model
        self.calls = []

    def chat(self, messages, max_tokens=2000, json_mode=False):
        self.calls.append(messages)
        return self.fn(messages, max_tokens=max_tokens, json_mode=json_mode)

    def stats(self):
        return {"model": self.model, "calls": len(self.calls)}


def _git(repo, *args, env=None):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env)


def make_commit(repo: Path, files: dict[str, str], msg: str, author="Dev <dev@example.com>"):
    for path, text in files.items():
        p = repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        _git(repo, "add", path)
    _git(repo, "-c", "user.name=x", "-c", "user.email=x@example.com", "commit", "-q", "-m", msg,
         f"--author={author}")
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def body(n_lines: int, tag: str) -> str:
    return "".join(f"def {tag}_{i}(x):\n    return x + {i}  # some realistic code line\n" for i in range(n_lines))


@pytest.fixture
def local_repo(tmp_path):
    """A small local git repo with a mix of eligible and ineligible commits."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    shas = {}
    shas["root"] = make_commit(repo, {"README.md": "hello\n"}, "initial")  # root: no parent -> ineligible
    for i in range(12):
        shas[f"ok{i}"] = make_commit(repo, {f"pkg/mod{i}.py": body(8, f"f{i}")}, f"Add module {i}")
    shas["tiny"] = make_commit(repo, {"pkg/t.py": "x=1\n"}, "Tiny change")                    # < 300 chars
    shas["huge"] = make_commit(repo, {"pkg/huge.py": body(200, "h")}, "Huge change")          # > 8000 chars
    shas["lock"] = make_commit(repo, {"pkg/a.py": body(8, "a"), "package-lock.json": "{}\n" * 50}, "Bump deps")
    shas["many"] = make_commit(repo, {f"pkg/m{i}.py": body(2, f"m{i}") for i in range(7)}, "Touch 7 files")
    shas["bot"] = make_commit(repo, {"pkg/b.py": body(8, "b")}, "chore: update",
                              author="dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>")
    shas["vendor"] = make_commit(repo, {"vendor/lib.py": body(8, "v")}, "Vendor lib")
    return repo, shas
