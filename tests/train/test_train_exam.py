import json

import pytest

from hearth.common.prompts import messages_for
from hearth.common.schema import Kind
from hearth.train import exam as E
from hearth.train.data import write_jsonl

from .conftest import FakeLLM

GOOD = "feat(core): add retry helper\n\n- wrap calls in exponential backoff"


def test_parse_verdict_strict():
    assert E.parse_verdict('{"acceptable": true, "score": 4, "reason": "ok"}')["acceptable"] is True
    assert E.parse_verdict('```json\n{"acceptable": false, "score": 2, "reason": "x"}\n```')["score"] == 2
    for bad in ['', 'yes', '{"acceptable": "true", "score": 4}', '{"acceptable": true, "score": 9}',
                '{"acceptable": true}', '{"acceptable": true, "score": true}']:
        with pytest.raises(ValueError):
            E.parse_verdict(bad)


def test_judge_one_fails_closed():
    def boom(messages, **kw):
        raise RuntimeError("judge down")

    v = E.judge_one(FakeLLM(boom), Kind.commit_msg, "diff", "ref", "feat: x")
    assert v["acceptable"] is False and v["judge_error"] is True
    v = E.judge_one(FakeLLM(lambda m, **kw: "not json"), Kind.commit_msg, "diff", "ref", "feat: x")
    assert v["acceptable"] is False and v["judge_error"] is True
    v = E.judge_one(FakeLLM(lambda m, **kw: "{}"), Kind.commit_msg, "diff", "ref", None)
    assert v["acceptable"] is False


def test_grade_requires_format_and_acceptable():
    ok = {"acceptable": True, "score": 5, "reason": ""}
    assert E.grade(Kind.commit_msg, GOOD, ok)["pass"] is True
    assert E.grade(Kind.commit_msg, "Added a retry helper", ok)["pass"] is False  # format fail
    assert E.grade(Kind.commit_msg, GOOD, {"acceptable": False, "score": 2})["pass"] is False
    assert E.grade(Kind.commit_msg, None, ok)["pass"] is False


def test_grade_unjudgeable_rows_are_conservative():
    err = {"acceptable": False, "score": 0, "judge_error": True}
    assert E.grade(Kind.commit_msg, GOOD, err, judge_error_counts_as=False)["pass"] is False  # candidate
    assert E.grade(Kind.commit_msg, GOOD, err, judge_error_counts_as=True)["pass"] is True    # teacher / base
    no_answer = {"acceptable": False, "score": 0, "judge_error": False}
    assert E.grade(Kind.commit_msg, None, no_answer, judge_error_counts_as=True)["pass"] is True


@pytest.mark.parametrize("cand,base,teacher,want", [
    (0.80, 0.30, 0.85, True),    # 0.80 >= 0.9 * 0.85 = 0.765
    (0.765, 0.30, 0.85, True),   # exactly at the bar
    (0.70, 0.30, 0.85, False),   # below 90% of teacher
    (0.80, 0.80, 0.85, False),   # not strictly above base
    (0.80, 0.85, 0.85, False),   # worse than base
    (0.80, 0.30, None, False),   # no teacher rate -> fail closed
])
def test_relative_gate(cand, base, teacher, want):
    g = E.gate(cand, base, teacher, rel_threshold=0.90)
    assert g["passed"] is want, g
    if teacher:
        assert g["mode"] == "relative"
        assert g["threshold_abs"] == pytest.approx(0.9 * teacher)
        assert g["ratio"] == pytest.approx(cand / teacher, abs=1e-4)


def test_absolute_override_gate():
    assert E.gate(0.80, 0.30, 0.85, abs_threshold=0.85)["passed"] is False
    g = E.gate(0.86, 0.30, 0.85, abs_threshold=0.85)
    assert g["passed"] is True and g["mode"] == "absolute" and g["threshold_abs"] == 0.85
    assert E.gate(0.86, 0.30, None, abs_threshold=0.85)["passed"] is True  # absolute needs no teacher


def test_judge_prompt_is_blind_and_frames_human_as_example():
    m = E.judge_messages(Kind.commit_msg, "diff --git a/x", "Fix the thing", "fix: x")
    assert "merge this commit message as-is" in m[0]["content"]
    assert "one example of an acceptable message" in m[0]["content"]
    user = m[1]["content"]
    assert "AUTHOR'S ORIGINAL MESSAGE (one acceptable example)" in user and "Fix the thing" in user
    assert "MESSAGE UNDER REVIEW" in user and "REFERENCE" not in user and "CANDIDATE" not in user
    assert "AUTHOR'S" not in E.judge_messages(Kind.commit_msg, "d", None, "fix: x")[1]["content"]


class FakeVLLM:
    def __init__(self, answers: dict, fail_load=False):
        self.answers = answers  # model -> fn(i) -> text
        self.loaded, self.unloaded = [], []
        self.fail_load = fail_load

    def load_lora(self, name, path):
        if self.fail_load:
            raise RuntimeError("vllm refused")
        self.loaded.append((name, path))

    def unload_lora(self, name):
        self.unloaded.append(name)

    def chat(self, model, messages, max_tokens):
        assert [m["role"] for m in messages] == ["system", "user"]
        key = "cand" if model.startswith("cand-") else model
        return self.answers[key](messages[1]["content"]), 42.0


@pytest.fixture
def exam_env(tmp_path):
    data = tmp_path / "ds"
    rows = []
    for i in range(20):
        msgs = messages_for(Kind.commit_msg, "Write a commit message for this diff.", f"diff --git a/f{i}.py\n+x={i}\n")
        msgs.append({"role": "assistant", "content": GOOD})
        rows.append({"messages": msgs, "meta": {"repo": "r", "sha": str(i), "source": "oss", "human": "Add retry"}})
    write_jsonl(data / "test.jsonl", rows)
    adapter = tmp_path / "adapters" / "ad_test123" / "final"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    return data, adapter


def accept_all(messages, **kw):
    return json.dumps({"acceptable": True, "score": 5, "reason": "fine"})


def answer_of(messages):
    return messages[1]["content"].split("=== MESSAGE UNDER REVIEW ===\n", 1)[1].rsplit("\n\nWould", 1)[0]


def test_run_exam_relative_pass_same_rows_same_reference(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: "Sure! Here is a message: add retry"})
    judge = FakeLLM(accept_all)
    r = E.run_exam(Kind.commit_msg, adapter.parent, n=20, data_dir=data, vllm=vllm, judge=judge,
                   base_model="helper")
    assert r["passed"] is True and r["gate_mode"] == "relative"
    assert r["pass_rate"] == 1.0 and r["base_pass_rate"] == 0.0 and r["teacher_pass_rate"] == 1.0
    assert r["teacher"]["n"] == r["candidate"]["n"] == r["base"]["n"] == 20  # same rows for all three
    assert r["threshold_abs"] == pytest.approx(0.9) and r["ratio_to_teacher"] == 1.0
    # 3 judge calls per row, every one shown the human message as the example (never the teacher answer)
    assert len(judge.calls) == 60
    assert all("Add retry" in c[1]["content"] for c in judge.calls)
    assert vllm.loaded == [("cand-ad_test123", str(adapter.resolve()))]
    assert vllm.unloaded == ["cand-ad_test123"]
    saved = json.loads((adapter.parent / "exam.json").read_text())
    assert saved["passed"] is True and len(saved["examples"]) == 8
    assert saved["latency_p50_ms"] == {"candidate": 42, "base": 42}
    assert "= 100.0% of teacher" in E.headline(saved)


TEACHER = "feat(core): add retry helper with backoff"


def test_run_exam_teacher_sets_the_bar(exam_env):
    """Candidate 15/20 = 75%. Teacher 17/20 = 85% -> bar 76.5% -> fail; teacher 16/20 = 80% -> bar 72% -> pass."""
    data, adapter = exam_env
    rows = [json.loads(ln) for ln in (data / "test.jsonl").read_text().splitlines()]
    for r in rows:
        r["messages"][2]["content"] = TEACHER  # the label is the teacher's answer
    write_jsonl(data / "test.jsonl", rows)
    cand_good = {f"f{i}.py" for i in range(15)}

    def judge_with(teacher_good):
        def judge(messages, **kw):
            ans = answer_of(messages)
            fname = messages[1]["content"].split("diff --git a/", 1)[1].split("\n", 1)[0]
            ok = (ans == TEACHER and fname in teacher_good) or (ans == GOOD and fname in cand_good)
            return json.dumps({"acceptable": ok, "score": 4 if ok else 2, "reason": "r"})
        return FakeLLM(judge)

    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: "nope"})
    r = E.run_exam(Kind.commit_msg, adapter, n=20, data_dir=data, vllm=vllm, base_model="helper",
                   judge=judge_with({f"f{i}.py" for i in range(17)}))
    assert r["pass_rate"] == 0.75 and r["teacher_pass_rate"] == 0.85 and r["base_pass_rate"] == 0.0
    assert r["threshold_abs"] == pytest.approx(0.765) and r["passed"] is False
    assert "of teacher" in r["reason"]
    r = E.run_exam(Kind.commit_msg, adapter, n=20, data_dir=data, vllm=vllm, base_model="helper",
                   judge=judge_with({f"f{i}.py" for i in range(16)}))
    assert r["teacher_pass_rate"] == 0.8 and r["threshold_abs"] == pytest.approx(0.72) and r["passed"] is True
    assert r["ratio_to_teacher"] == pytest.approx(0.9375)
    # --threshold absolute override still works
    r = E.run_exam(Kind.commit_msg, adapter, n=20, data_dir=data, vllm=vllm, base_model="helper", threshold=0.85,
                   judge=judge_with({f"f{i}.py" for i in range(16)}))
    assert r["gate_mode"] == "absolute" and r["passed"] is False


def test_run_exam_judge_errors_fail_closed(exam_env):
    data, adapter = exam_env

    def flaky(messages, **kw):
        if any(f"f{i}.py\n" in messages[1]["content"] for i in (1, 2, 3)):
            raise RuntimeError("rate limited forever")
        return json.dumps({"acceptable": True, "score": 5, "reason": "ok"})

    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: "nope"})
    r = E.run_exam(Kind.commit_msg, adapter, n=20, data_dir=data, vllm=vllm, judge=FakeLLM(flaky),
                   base_model="helper")
    # same 3 rows unjudgeable for every side: candidate FAILS them (17/20), teacher PASSES them (20/20)
    # -> bar 0.90 > 0.85 -> exam fails although every candidate answer was good
    assert r["candidate"]["judge_errors"] == 3 and r["teacher"]["judge_errors"] == 3
    assert r["pass_rate"] == pytest.approx(17 / 20) and r["teacher_pass_rate"] == 1.0
    assert r["base_pass_rate"] == pytest.approx(3 / 20)  # base gets the benefit of the doubt too
    assert r["passed"] is False


def test_run_exam_candidate_load_failure_fails(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: GOOD}, fail_load=True)
    r = E.run_exam(Kind.commit_msg, adapter, n=20, threshold=0.5, data_dir=data, vllm=vllm,
                   judge=FakeLLM(accept_all), base_model="helper")
    assert r["passed"] is False and r["pass_rate"] == 0.0 and "candidate generation failed" in r["reason"]
    assert r["error"]


def test_run_exam_not_above_base_fails(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: GOOD})
    r = E.run_exam(Kind.commit_msg, adapter, n=20, data_dir=data, vllm=vllm,
                   judge=FakeLLM(accept_all), base_model="helper")
    assert r["pass_rate"] == r["base_pass_rate"] == 1.0
    assert r["passed"] is False and "base" in r["reason"]


def test_select_rows_prefers_human_reference():
    rows = [{"meta": {"sha": "a"}}, {"meta": {"sha": "b", "human": "x"}}, {"meta": {"sha": "c", "human": "y"}}]
    assert [r["meta"]["sha"] for r in E.select_rows(rows, 2)] == ["b", "c"]
    assert [r["meta"]["sha"] for r in E.select_rows(rows, 5)] == ["b", "c", "a"]
