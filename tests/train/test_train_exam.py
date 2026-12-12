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


@pytest.mark.parametrize("cand,base,thr,want", [
    (0.90, 0.50, 0.85, True),
    (0.85, 0.85, 0.85, True),
    (0.84, 0.10, 0.85, False),   # below threshold
    (0.90, 0.95, 0.85, False),   # worse than base
])
def test_gate(cand, base, thr, want):
    assert E.gate(cand, base, thr)[0] is want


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


def test_run_exam_pass(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: "Sure! Here is a message: add retry"})
    r = E.run_exam(Kind.commit_msg, adapter.parent, n=20, threshold=0.85, data_dir=data, vllm=vllm,
                   judge=FakeLLM(accept_all), base_model="helper")
    assert r["passed"] is True
    assert r["pass_rate"] == 1.0 and r["base_pass_rate"] == 0.0
    assert r["teacher_pass_rate"] == 1.0
    assert vllm.loaded == [("cand-ad_test123", str(adapter.resolve()))]
    assert vllm.unloaded == ["cand-ad_test123"]
    saved = json.loads((adapter.parent / "exam.json").read_text())
    assert saved["passed"] is True and len(saved["examples"]) == 8
    assert saved["latency_p50_ms"] == {"candidate": 42, "base": 42}


def test_run_exam_judge_errors_fail_closed(exam_env):
    data, adapter = exam_env
    def flaky(messages, **kw):
        if "f1.py" in messages[1]["content"] or "f2.py" in messages[1]["content"] or "f3.py" in messages[1]["content"]:
            raise RuntimeError("rate limited forever")
        return json.dumps({"acceptable": True, "score": 5, "reason": "ok"})

    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: "nope"})
    r = E.run_exam(Kind.commit_msg, adapter, n=20, threshold=0.9, data_dir=data, vllm=vllm, judge=FakeLLM(flaky),
                   base_model="helper")
    # judge errors on 3 of 20 count as fails: 17/20 = 0.85 < 0.9 -> exam fails although every answer was good
    assert r["candidate"]["judge_errors"] == 3
    assert r["pass_rate"] == pytest.approx(17 / 20)
    assert r["passed"] is False


def test_run_exam_candidate_load_failure_fails(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD, "helper": lambda c: GOOD}, fail_load=True)
    r = E.run_exam(Kind.commit_msg, adapter, n=20, threshold=0.5, data_dir=data, vllm=vllm,
                   judge=FakeLLM(accept_all), base_model="helper")
    assert r["passed"] is False and r["pass_rate"] == 0.0 and "candidate generation failed" in r["reason"]


def test_run_exam_worse_than_base_fails(exam_env):
    data, adapter = exam_env
    vllm = FakeVLLM({"cand": lambda c: GOOD if "f1" in c else "bad message", "helper": lambda c: GOOD})
    r = E.run_exam(Kind.commit_msg, adapter, n=20, threshold=0.1, data_dir=data, vllm=vllm,
                   judge=FakeLLM(accept_all), base_model="helper")
    assert r["passed"] is False and "base" in r["reason"]
