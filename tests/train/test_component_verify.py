"""Repair loop orchestration (no model, no tsc)."""
from hearth.train import component_verify as cv


def test_repair_messages_and_trim():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "spec"}]
    out = cv.repair_messages(msgs, "code", [f"line {i}: TS2322 bad" for i in range(20)])
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[2]["content"] == "code"
    assert "line 11:" in out[3]["content"] and "line 12:" not in out[3]["content"]
    assert "(+8 more errors)" in out[3]["content"]
    assert out[3]["content"].endswith("Return the complete corrected file only.")
    assert msgs == [{"role": "system", "content": "s"}, {"role": "user", "content": "spec"}]  # not mutated


def test_verify_and_repair_rounds_and_batching():
    checks, asks = [], []

    def check(codes):
        checks.append(sorted(codes))
        return {k: ([] if c.endswith("ok") else ["err"]) for k, c in codes.items()}

    attempts = {"b": 0}

    def ask(batch):
        asks.append(sorted(batch))
        out = {}
        for k in batch:
            if k == "a":
                out[k] = "fixed ok"
            elif k == "b":
                attempts["b"] += 1
                out[k] = "still bad" if attempts["b"] < 2 else "now ok"
            else:
                out[k] = None  # empty repair keeps the old answer
        return out

    codes = {"a": "bad", "b": "bad", "c": "bad", "d": "good ok", "e": None}
    msgs = {k: [{"role": "user", "content": k}] for k in codes}
    v = cv.verify_and_repair(codes, msgs, check, ask, rounds=2)
    assert v["ok_before"] == {"a": False, "b": False, "c": False, "d": True, "e": False}
    assert v["ok_after"] == {"a": True, "b": True, "c": False, "d": True, "e": False}
    assert v["rounds"] == {"a": 1, "b": 2, "c": 2, "d": 0, "e": 0}
    assert v["codes"]["c"] == "bad" and v["codes"]["b"] == "now ok"
    assert asks == [["a", "b", "c"], ["b", "c"]]         # one batched ask per round, only failing files
    assert checks[0] == ["a", "b", "c", "d"]             # one batched check up front, None skipped


def test_verify_zero_rounds_is_raw():
    v = cv.verify_and_repair({"a": "bad"}, {"a": []}, lambda c: {"a": ["e"]}, lambda b: {"a": "x ok"}, rounds=0)
    assert v["ok_after"] == {"a": False} and v["rounds"] == {"a": 0}
