from types import SimpleNamespace

import pytest

from hearth.train import llm as M


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item), finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


def fake_client(script):
    comp = FakeCompletions(script)
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


class RateLimitError(Exception):
    pass


class BadRequestError(Exception):
    pass


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(M.time, "sleep", lambda s: None)


def test_cache_makes_reruns_free(tmp_path):
    cl, comp = fake_client(["feat: a"])
    llm = M.LLM("gpt-x", cache_dir=tmp_path, client=cl)
    msgs = [{"role": "user", "content": "hi"}]
    assert llm.chat(msgs) == "feat: a"
    assert llm.chat(msgs) == "feat: a"
    assert len(comp.calls) == 1 and llm.cache_hits == 1
    # a fresh client instance (new process) also hits the disk cache
    cl2, comp2 = fake_client([])
    assert M.LLM("gpt-x", cache_dir=tmp_path, client=cl2).chat(msgs) == "feat: a"
    assert comp2.calls == []


def test_retries_transient_errors(tmp_path):
    cl, comp = fake_client([RateLimitError("429"), RateLimitError("429"), "ok"])
    assert M.LLM("gpt-x", cache_dir=tmp_path, client=cl).chat([{"role": "user", "content": "x"}]) == "ok"
    assert len(comp.calls) == 3


def test_drops_reasoning_effort_if_unsupported(tmp_path):
    cl, comp = fake_client([BadRequestError("Unsupported parameter: 'reasoning_effort'"), "ok"])
    assert M.LLM("gpt-4o", cache_dir=tmp_path, client=cl).chat([{"role": "user", "content": "x"}]) == "ok"
    assert "reasoning_effort" in comp.calls[0] and "reasoning_effort" not in comp.calls[1]


def test_gives_up_and_never_caches_errors(tmp_path):
    cl, comp = fake_client([RateLimitError("429")] * 3)
    llm = M.LLM("gpt-x", cache_dir=tmp_path, client=cl, max_attempts=3)
    with pytest.raises(M.LLMError):
        llm.chat([{"role": "user", "content": "x"}])
    assert not list(tmp_path.rglob("*.json"))


def test_pmap_keeps_order():
    assert M.pmap(lambda x: x * 2, range(50), workers=8) == [x * 2 for x in range(50)]
