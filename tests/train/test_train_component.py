import json

from hearth.common.prompts import COMPONENT_SYSTEM
from hearth.train import component_data as C
from hearth.train.data import read_jsonl

from .conftest import FakeLLM

GOOD = '''"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Check } from "lucide-react"
import { cn } from "@/lib/utils"

export default function Pricing() {
  const [yearly, setYearly] = useState(false)
  return (
    <Card>
      <CardContent className={cn("p-4")}>
        <Button onClick={() => setYearly(!yearly)}><Check aria-hidden /> {yearly ? "Yearly" : "Monthly"}</Button>
      </CardContent>
    </Card>
  )
}
'''


def test_static_filter():
    assert C.check_component(GOOD) == []
    assert C.imports_of(GOOD) == ["react", "@/components/ui/button", "@/components/ui/card", "lucide-react",
                                  "@/lib/utils"]
    assert "disallowed imports" in C.check_component(GOOD.replace("ui/card", "ui/carousel"))[0]
    assert "disallowed imports" in C.check_component('import Link from "next/link"\n' + GOOD)[0]
    assert "no export default" in C.check_component(GOOD.replace("export default function", "export function"))
    assert any("truncated" in p for p in C.check_component(GOOD[:-20]))
    assert "hooks without 'use client'" in C.check_component(GOOD.replace('"use client"\n', ""))
    assert "prose before code" in C.check_component("Here is the component:\n" + GOOD)
    assert C.check_component(C.strip_fence("```tsx\n" + GOOD + "```")) == []


def test_dedupe_specs():
    items = [{"category": "x", "spec": "Build a pricing section with three tiers and a monthly yearly toggle"},
             {"category": "x", "spec": "Build a pricing section with three tiers and a yearly monthly toggle!"},
             {"category": "x", "spec": "Create a sign in form with email, password and inline validation errors"},
             {"category": "x", "spec": "too short"}]
    assert [i["spec"][:6] for i in C.dedupe_specs(items)] == ["Build ", "Create"]


def _recs(n_per_cat, cats=("a", "b", "c", "d")):
    return [{"messages": [], "meta": {"id": f"{c}{i}", "category": c, "spec": "s"}}
            for c in cats for i in range(n_per_cat)]


def test_balanced_split_deterministic_disjoint():
    recs = _recs(10)
    train, test = C.balanced_split(recs, 8)
    train2, test2 = C.balanced_split(list(reversed(recs)), 8)
    ids = lambda rows: sorted(r["meta"]["id"] for r in rows)  # noqa: E731
    assert ids(test) == ids(test2) and len(test) == 8 and len(train) == 32
    assert not set(ids(train)) & set(ids(test))
    per_cat = {c: sum(r["meta"]["category"] == c for r in test) for c in "abcd"}
    assert per_cat == {"a": 2, "b": 2, "c": 2, "d": 2}
    # a category with a single row stays in train
    train, test = C.balanced_split(_recs(1, ("solo",)) + _recs(5, ("a",)), 3)
    assert all(r["meta"]["category"] == "a" for r in test)


def fake_teacher(messages, **kw):
    user = messages[-1]["content"]
    if "training data" in user:  # spec generation
        cat = user.split("**")[1]
        batch = user.split("(batch ")[1].split(")")[0]
        return json.dumps({"specs": [f"Build a {cat} variant {batch}-{i} for {w} customers with realistic states"
                                     for i, w in enumerate(["retail", "fintech", "health", "travel", "devtools",
                                                            "school", "hotel", "farm"])]})
    assert messages[0]["content"].startswith(COMPONENT_SYSTEM)  # concise pass appends a teacher-only hint
    if "variant 0-3" in user:
        return 'import Image from "next/image"\n' + GOOD  # dropped by the filter
    return "```tsx\n" + GOOD + "```"


def test_build_component_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "dedupe_specs", lambda items, threshold=0.6: items)  # fake specs are near-identical
    teacher = FakeLLM(fake_teacher)
    stats = C.build(n=100, out_dir=tmp_path, teacher=teacher, n_test=25, count_tokens=lambda m: 500)
    train, test = read_jsonl(tmp_path / "train.jsonl"), read_jsonl(tmp_path / "test.jsonl")
    assert len(train) == 75 and len(test) == 25 and stats["n_train"] == 75
    assert stats["dropped"]["first_pass"].get("disallowed imports", 0) > 0
    assert stats["dropped"]["concise_pass"].get("disallowed imports", 0) > 0  # retried compactly, still bad
    assert len({r["meta"]["category"] for r in test}) == 25  # one test row per category
    for r in train + test:
        sys_m, user_m, asst = r["messages"]
        assert sys_m["content"] == COMPONENT_SYSTEM and user_m["content"] == r["meta"]["spec"]
        assert asst["content"] == GOOD and set(r["meta"]) >= {"id", "category", "spec"}
    assert not {r["meta"]["id"] for r in train} & {r["meta"]["id"] for r in test}


def test_record_token_limit(tmp_path):
    recs, drops = C.solve([{"category": "x", "spec": "Build a thing with many states please"}],
                          FakeLLM(lambda m, **kw: GOOD), count_tokens=lambda m: 5000)
    assert recs == [] and drops == {"record >= 4096 tokens": 1}
