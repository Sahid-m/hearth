import pytest

from hearth.train.formats import check_commit_msg, check_format, clean_output


@pytest.mark.parametrize("msg", [
    "feat(api): add adapter registry endpoint",
    "fix: handle empty diff",
    "refactor(core)!: drop python 3.8 support",
])
def test_good_commit_messages(msg):
    ok, problems = check_commit_msg(msg)
    assert ok, problems


@pytest.mark.parametrize("msg,problem", [
    ("", "empty"),
    ("Here is the commit message:\n\nfeat: add x", "preamble"),
    ("Sure! feat: add x", "preamble"),
    ("feat: " + "x" * 80, "subject"),
    ("Add a thing", "Conventional"),
    ("feature: add x", "Conventional"),
    ("feat:add x", "Conventional"),
    ("feat: add x\n- no blank line", "more than one line"),
    ("docs(readme): explain tunnel setup\n\n- list the ports", "more than one line"),
    ("feat: add x.", "period"),
    ("```\nfeat: add x\n```", "code fence"),
])
def test_bad_commit_messages(msg, problem):
    ok, problems = check_commit_msg(msg)
    assert not ok
    assert any(problem.lower() in p.lower() for p in problems), problems


def test_clean_output_strips_one_fence():
    assert clean_output("```\nfeat: add x\n```") == "feat: add x"
    assert clean_output("  fix: y \n") == "fix: y"


def test_summarize_format():
    assert check_format("summarize", "2 tests failed:\n- tests/test_a.py:10 AssertionError")[0]
    assert not check_format("summarize", "Here is a summary: all good")[0]
    assert not check_format("summarize", "")[0]
