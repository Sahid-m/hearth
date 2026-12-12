"""Unit tests for the component exam: no network, no node, no GPU."""
import json

import pytest

from hearth.train import component_exam as ce

GOOD = '''"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
} from "@/components/ui/card"
import { Check } from "lucide-react"
import { cn } from "@/lib/utils"

export default function Pricing() {
  const [on, setOn] = useState(false)
  return <Card><CardContent className={cn("p-4")}><Button onClick={() => setOn(!on)}><Check />Go</Button></CardContent></Card>
}
'''


# ---------------------------------------------------------------- fence stripping

def test_strip_fences_plain_text_untouched():
    assert ce.strip_fences("  export default function A() {}\n") == "export default function A() {}"


def test_strip_fences_wrapped_tsx_fence():
    assert ce.strip_fences("```tsx\nexport default function A() {}\n```") == "export default function A() {}"


def test_strip_fences_prose_around_and_longest_block():
    text = "Here you go:\n```bash\nnpm i\n```\nand the component:\n```tsx\nconst a = 1\nexport default a\n```\nEnjoy!"
    assert ce.strip_fences(text) == "const a = 1\nexport default a"


def test_strip_fences_truncated_fence_and_think_block():
    text = "<think>plan</think>\n```typescript\nexport default function A() {\n  return null"
    assert ce.strip_fences(text) == "export default function A() {\n  return null"


def test_strip_fences_none():
    assert ce.strip_fences(None) == ""


# ---------------------------------------------------------------- import checker

def test_static_good_component():
    r = ce.check_static(GOOD)
    assert r["ok"], r
    assert r["imports"] == ["react", "@/components/ui/button", "@/components/ui/card", "lucide-react", "@/lib/utils"]


@pytest.mark.parametrize("line", [
    'import { motion } from "framer-motion"',
    'import { Calendar } from "@/components/ui/calendar"',      # shadcn, but not in the allowed list
    'import Image from "next/image"',
    "import './styles.css'",
    'export { Foo } from "@/components/foo"',
    'const x = await import("zod")',
    'const y = require("lodash")',
    'import { Button } from "@/components/ui/Button"',          # case matters
])
def test_static_disallowed_imports(line):
    r = ce.check_static(line + "\n" + GOOD)
    assert not r["ok"]
    assert len(r["bad_imports"]) == 1


def test_static_type_import_and_multiline_allowed():
    code = 'import type { ReactNode } from "react"\nimport {\n  Tabs,\n  TabsList,\n} from "@/components/ui/tabs"\n' \
           "export default function A() { return null }"
    assert ce.check_static(code)["ok"]


def test_static_ignores_from_inside_strings():
    code = 'const quote = "shipped from \\"Berlin\\"";\nexport default function A() { return quote }'
    assert ce.check_static(code)["ok"]


def test_static_requires_default_export():
    r = ce.check_static('import { Button } from "@/components/ui/button"\nexport function A() { return null }')
    assert not r["ok"] and "no default export" in r["problems"]
    assert ce.check_static("function A() { return null }\nexport { A as default }")["ok"]


def test_static_empty():
    assert ce.check_static("")["problems"] == ["empty"]
    assert ce.check_static(None)["ok"] is False


# ---------------------------------------------------------------- tsc error attribution

TSC_OUT = """src/gen/base/sample-auth.tsx(25,6): error TS17008: JSX element 'Card' has no corresponding closing tag.
src/gen/teacher/row-1.tsx(11,10): error TS2305: Module '"lucide-react"' has no exported member 'Github'.
src/gen/base/sample-settings.tsx(163,37): error TS2322: Type 'Dispatch<SetStateAction<"a" | "b">>' is not assignable to type '(value: string) => void'.
  Types of parameters 'value' and 'value' are incompatible.
    Type 'string' is not assignable to type 'SetStateAction<"a" | "b">'.
/abs/path/evals/shadcn-sandbox/src/gen/candidate/x_1.tsx(1,1): error TS2304: Cannot find name 'useState'.
src/components/ui/button.tsx(3,1): error TS2307: Cannot find module 'radix-ui'.
"""


def test_attribute_tsc_per_file_and_continuations():
    per, other = ce.attribute_tsc(TSC_OUT)
    assert set(per) == {("base", "sample-auth"), ("teacher", "row-1"), ("base", "sample-settings"),
                        ("candidate", "x_1")}
    assert per[("teacher", "row-1")][0] == {"line": 11, "col": 10, "code": "TS2305",
                                            "msg": "Module '\"lucide-react\"' has no exported member 'Github'."}
    msg = per[("base", "sample-settings")][0]["msg"]
    assert "Types of parameters" in msg and "SetStateAction" in msg
    assert other == ["src/components/ui/button.tsx(3,1): error TS2307: Cannot find module 'radix-ui'."]


def test_attribute_tsc_empty_output():
    assert ce.attribute_tsc("") == ({}, [])


def test_error_classes():
    assert ce.is_syntax_error("TS1002") and ce.is_syntax_error("TS17008")
    assert not ce.is_syntax_error("TS2322")
    assert ce.is_hard_error("TS2305") and ce.is_hard_error("TS1005") and not ce.is_hard_error("TS2322")


# ---------------------------------------------------------------- grading and the gate

def _render(critical=0, rendered=True):
    return {"rendered": rendered, "status": "ready", "a11y": {"critical": critical, "serious": 1, "violations": []}}


OK_STATIC = {"ok": True, "answered": True}
OK_VERDICT = {"acceptable": True, "polish": 4, "meets_spec": True, "judge_error": False}


def test_grade_all_checks_must_hold():
    assert ce.grade(OK_STATIC, [], _render(), OK_VERDICT)["pass"]
    assert not ce.grade({"ok": False, "answered": True}, [], _render(), OK_VERDICT)["pass"]
    assert not ce.grade(OK_STATIC, [{"code": "TS2322"}], _render(), OK_VERDICT)["pass"]
    assert not ce.grade(OK_STATIC, [], _render(rendered=False), OK_VERDICT)["pass"]
    assert not ce.grade(OK_STATIC, [], _render(critical=1), OK_VERDICT)["pass"]
    assert not ce.grade(OK_STATIC, [], None, OK_VERDICT)["pass"]               # no render -> no a11y -> fail
    assert not ce.grade(OK_STATIC, [], _render(), OK_VERDICT | {"acceptable": False})["pass"]


def test_grade_judge_error_fail_closed():
    err = {"acceptable": False, "polish": None, "judge_error": True, "reason": "judge error"}
    assert not ce.grade(OK_STATIC, [], _render(), err, judge_error_counts_as=False)["pass"]   # candidate
    assert ce.grade(OK_STATIC, [], _render(), err, judge_error_counts_as=True)["pass"]        # teacher / base


def test_summarize_side_rates():
    rows = [ce.grade(OK_STATIC, [], _render(), OK_VERDICT),
            ce.grade(OK_STATIC, [{"code": "TS2322"}], _render(), OK_VERDICT | {"polish": 2, "acceptable": False})]
    s = ce.summarize_side(rows, [100, 300])
    assert s["pass_rate"] == 0.5 and s["compile_rate"] == 0.5 and s["render_rate"] == 1.0
    assert s["a11y_clean_rate"] == 1.0 and s["mean_polish"] == 3 and s["latency_p50_ms"] == 200


@pytest.mark.parametrize("cand,base,teacher,passed", [
    (0.90, 0.40, 1.00, True),    # exactly 90% of teacher
    (0.89, 0.40, 1.00, False),   # below the bar
    (0.50, 0.50, 0.50, False),   # meets the bar but not above base
    (0.55, 0.50, 0.50, True),
    (0.0, 0.0, 0.0, False),      # nothing passes anywhere: not above base
])
def test_decide_gate(cand, base, teacher, passed):
    g = ce.decide({"pass_rate": cand}, {"pass_rate": base}, {"pass_rate": teacher}, 0.9)
    assert g["passed"] is passed, g


def test_decide_fail_closed():
    assert not ce.decide(None, {"pass_rate": 0.1}, {"pass_rate": 0.5})["passed"]                 # no candidate
    assert not ce.decide({"pass_rate": 1.0}, {"pass_rate": 0.0}, None)["passed"]                  # no teacher
    g = ce.decide({"pass_rate": 1.0}, {"pass_rate": 0.0}, {"pass_rate": 0.5}, error="vite build failed")
    assert not g["passed"] and g["reason"] == "vite build failed"


# ---------------------------------------------------------------- judge parsing, ids, report

def test_parse_judge_strict():
    v = ce.parse_judge('```json\n{"meets_spec": true, "polish": 4.4, "acceptable": true, "reason": "ok"}\n```')
    assert v == {"meets_spec": True, "polish": 4, "acceptable": True, "reason": "ok"}
    for bad in ('{"meets_spec": "yes", "polish": 4, "acceptable": true}',
                '{"meets_spec": true, "polish": 9, "acceptable": true}', "no json"):
        with pytest.raises(ValueError):
            ce.parse_judge(bad)


def test_judge_one_never_raises():
    class Boom:
        def chat(self, *a, **k):
            raise RuntimeError("down")

    assert ce.judge_one(Boom(), "spec", None)["judge_error"] is False   # no screenshot: plain fail
    assert ce.judge_messages("spec", b"png")[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_safe_id_and_load_rows(tmp_path):
    assert ce.safe_id("cmp/42 pricing!", 0) == "cmp-42-pricing"
    assert ce.safe_id("", 3) == "row003"
    p = tmp_path / "t.jsonl"
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "build a card"},
                        {"role": "assistant", "content": "```tsx\nexport default function A() { return null }\n```"}],
           "meta": {"id": "a", "category": "card", "spec": "build a card"}}
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    rows = ce.load_rows(p, 10)
    assert [r["id"] for r in rows] == ["a", "a-1"]
    assert rows[0]["teacher"] == "export default function A() { return null }"


def test_render_report_smoke():
    g = ce.grade(OK_STATIC, [], _render(), OK_VERDICT | {"reason": "<b>clean</b>"}) | {"shot": "screenshots/base/a.png"}
    r = {"sides": ["base", "teacher"], "adapter_id": "x", "adapter_path": None, "base_model": "helper", "n": 1,
         "rel_threshold": 0.9, "passed": False, "reason": "no candidate examined", "judge_model": "j", "ts": 0,
         "timings": {"tsc_s": 1.0}, "candidate": None, "base": ce.summarize_side([g]), "teacher": ce.summarize_side([g]),
         "examples": [{"id": "a", "category": "card", "spec": "a <card>", "base": g, "teacher": g}]}
    out = ce.render_report(r)
    assert "screenshots/base/a.png" in out and "&lt;card&gt;" in out and "&lt;b&gt;clean" in out
    assert "BASELINE RUN" in out
