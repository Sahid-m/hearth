"""Verifiable exam for the Next.js + shadcn/ui component specialist: it must compile, render and look shippable.

    python -m hearth.train.component_exam --test <test.jsonl> --adapter <brunel path to adapter final> \
        --adapter-id <id> [--n 60] [--register]

Omit --adapter to examine only the teacher and the base (development / baseline run).
Test rows: {messages: [system, user, assistant (teacher solution)], meta: {id, category, spec}}.

Three sides per row: teacher (the row's assistant label), base (config.HELPER_MODEL) and candidate (the adapter,
hot-loaded into vLLM as cand-<id> and unloaded after). Every answer goes through the same checks:
  a) static     only allowed imports (react, lucide-react, @/lib/utils, @/components/ui/<allowed>), a default export
  b) compiles   every answer is written to evals/shadcn-sandbox/src/gen/<side>/<id>.tsx; ONE `tsc --noEmit` over the
                project (strict); errors are attributed to files
  c) renders    ONE `vite build` of the gallery (src/main.tsx renders ?side=..&id=.. inside an ErrorBoundary), served
                statically; Playwright opens every page at 1280x800, waits for network idle, records runtime and
                console errors and error-boundary hits, takes a full-page screenshot
  d) a11y       axe-core (WCAG 2.1 A/AA) on the component: critical + serious violation counts
  e) visual     a blind vision judge sees the spec and the screenshot -> {meets_spec, polish 1-5, acceptable, reason}
pass = static AND compiles AND renders AND critical a11y == 0 AND acceptable.
Gate: candidate pass rate >= 0.90 x teacher pass rate AND > base pass rate. Fail closed: a judge error fails the
candidate (and passes the teacher/base), any harness failure fails the exam.
Writes evals/results/<adapter-id>/{exam.json, exam_rows.jsonl, report.html, screenshots/}.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import fcntl
import functools
import html
import http.server
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from hearth.common import config
from hearth.common.prompts import COMPONENT_SYSTEM, SHADCN_COMPONENTS, messages_for
from hearth.common.schema import Kind

REPO = Path(__file__).resolve().parents[2]
SANDBOX = Path(os.environ.get("HEARTH_SHADCN_SANDBOX", REPO / "evals" / "shadcn-sandbox"))
RESULTS = Path(os.environ.get("HEARTH_COMPONENT_RESULTS", REPO / "evals" / "results"))
SIDES = ("base", "candidate", "teacher")
REL_THRESHOLD = float(os.environ.get("HEARTH_EXAM_REL_THRESHOLD", "0.90"))
GEN_CONCURRENCY = int(os.environ.get("HEARTH_EXAM_GEN_CONCURRENCY", "8"))
RENDER_CONCURRENCY = int(os.environ.get("HEARTH_EXAM_RENDER_CONCURRENCY", "8"))
JUDGE_CONCURRENCY = int(os.environ.get("HEARTH_EXAM_JUDGE_CONCURRENCY", "16"))
GEN_TEMPERATURE = 0.2
GEN_MAX_TOKENS = int(os.environ.get("HEARTH_EXAM_GEN_MAX_TOKENS", "8192"))
# Repetition guard, applied identically to base and candidate (vLLM sampling extension).
REPETITION_PENALTY = float(os.environ.get("HEARTH_EXAM_REPETITION_PENALTY", "1.05"))
# Verified generation: repair rounds (compile errors fed back to the same model); 0 = raw model only.
VERIFY_ROUNDS = int(os.environ.get("HEARTH_EXAM_VERIFY_ROUNDS", "2"))
ALLOWED_PACKAGES = ("react", "lucide-react", "@/lib/utils")
ALLOWED_UI = frozenset(SHADCN_COMPONENTS)


def _say(msg: str) -> None:
    print(f"[component-exam] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ static checks

_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_fences(text: str | None) -> str:
    """Return the .tsx source from a model answer: drops <think> blocks and markdown fences (with or without prose
    around them, closed or truncated). With several fenced blocks, keeps the longest. Unfenced text is returned
    stripped and otherwise untouched."""
    t = _THINK_RE.sub("", text or "").strip()
    if "```" not in t:
        return t
    blocks = [m.group(2) for m in _FENCE_RE.finditer(t)]
    if not blocks:
        return t.replace("```", "").strip()
    return max(blocks, key=len).strip()


_IMPORT_FROM_RE = re.compile(r"^[ \t]*import\b[^;]*?\bfrom\s*['\"]([^'\"]+)['\"]", re.MULTILINE | re.DOTALL)
_IMPORT_BARE_RE = re.compile(r"^[ \t]*import\s*['\"]([^'\"]+)['\"]", re.MULTILINE)
_EXPORT_FROM_RE = re.compile(r"^[ \t]*export\s+(?:type\s+)?(?:\*|\{)[^;]*?\bfrom\s*['\"]([^'\"]+)['\"]",
                             re.MULTILINE | re.DOTALL)
_DYNAMIC_RE = re.compile(r"\b(?:import|require)\s*\(\s*['\"]([^'\"]+)['\"]\s*\)")
_DEFAULT_RE = re.compile(r"^[ \t]*export\s+default\b|\bexport\s*\{[^}]*\bas\s+default\b", re.MULTILINE)


def find_imports(code: str) -> list[str]:
    """Module specifiers of every import/export-from/dynamic import/require, in source order (deduplicated)."""
    found: list[tuple[int, str]] = []
    for rx in (_IMPORT_FROM_RE, _IMPORT_BARE_RE, _EXPORT_FROM_RE, _DYNAMIC_RE):
        found += [(m.start(1), m.group(1)) for m in rx.finditer(code)]
    out: list[str] = []
    for _, spec in sorted(found):
        if spec not in out:
            out.append(spec)
    return out


def import_allowed(spec: str) -> bool:
    if spec in ALLOWED_PACKAGES:
        return True
    m = re.fullmatch(r"@/components/ui/([a-z0-9-]+)", spec)
    return bool(m and m.group(1) in ALLOWED_UI)


def check_static(code: str | None) -> dict:
    """{ok, imports, bad_imports, has_default_export, problems}."""
    if not code or not code.strip():
        return {"ok": False, "imports": [], "bad_imports": [], "has_default_export": False, "problems": ["empty"]}
    imports = find_imports(code)
    bad = [s for s in imports if not import_allowed(s)]
    has_default = bool(_DEFAULT_RE.search(code))
    problems = [f"disallowed import: {s}" for s in bad]
    if not has_default:
        problems.append("no default export")
    if "```" in code:
        problems.append("markdown fence left in code")
    return {"ok": not problems, "imports": imports, "bad_imports": bad, "has_default_export": has_default,
            "problems": problems}


# ------------------------------------------------------------------------------------------------ tsc

_TSC_LINE_RE = re.compile(r"^(?P<file>.+?)\((?P<line>\d+),(?P<col>\d+)\): error (?P<code>TS\d+): (?P<msg>.*)$")
_GEN_FILE_RE = re.compile(r"(?:^|/)src/gen/(?P<side>[^/]+)/(?P<id>[^/]+)\.tsx$")
# Errors that also break the bundler (syntax, unresolved modules, missing exports): such files are not built.
HARD_TS_CODES = {"TS2307", "TS2305", "TS2306", "TS2614", "TS2724", "TS1192", "TS2613"}


def is_hard_error(code: str) -> bool:
    return code in HARD_TS_CODES or re.fullmatch(r"TS1\d{3}", code) is not None


def attribute_tsc(output: str) -> tuple[dict[tuple[str, str], list[dict]], list[str]]:
    """Parse `tsc --pretty false` output. -> ({(side, id): [{line, col, code, msg}]}, [errors outside src/gen]).
    Indented continuation lines are appended to the previous error's message."""
    per_file: dict[tuple[str, str], list[dict]] = {}
    other: list[str] = []
    last: dict | None = None
    for raw in (output or "").splitlines():
        line = raw.rstrip()
        m = _TSC_LINE_RE.match(line)
        if m:
            path = m.group("file").replace("\\", "/")
            g = _GEN_FILE_RE.search(path)
            err = {"line": int(m.group("line")), "col": int(m.group("col")), "code": m.group("code"),
                   "msg": m.group("msg")}
            if g:
                per_file.setdefault((g.group("side"), g.group("id")), []).append(err)
                last = err
            else:
                other.append(line)
                last = None
        elif line.startswith((" ", "\t")) and last is not None:
            last["msg"] += " " + line.strip()
        elif line.strip() and "error TS" in line:
            other.append(line)
            last = None
    return per_file, other


def is_syntax_error(code: str) -> bool:
    return re.fullmatch(r"TS1\d{3}|TS17\d{3}", code) is not None


def run_tsc(sandbox: Path = SANDBOX, timeout: int = 600) -> tuple[int, str]:
    tsc = sandbox / "node_modules" / ".bin" / "tsc"
    p = subprocess.run([str(tsc), "--noEmit", "-p", "tsconfig.json", "--pretty", "false"], cwd=sandbox,
                       capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def typecheck(sandbox: Path = SANDBOX) -> tuple[int, dict[tuple[str, str], list[dict]], list[str]]:
    """Type-check every generated file at once. tsc reports only syntax errors while ANY file has one (semantic
    checking is skipped project-wide), so files with syntax errors are parked (renamed *.tsx.broken) and tsc runs a
    second time for everyone else. -> (exit code, per-file errors, errors outside src/gen)."""
    code, out = run_tsc(sandbox)
    per_file, other = attribute_tsc(out)
    broken = [k for k, errs in per_file.items() if any(is_syntax_error(e["code"]) for e in errs)]
    if not broken or other:
        return code, per_file, other
    gen = sandbox / "src" / "gen"
    for side, rid in broken:
        (gen / side / f"{rid}.tsx").rename(gen / side / f"{rid}.tsx.broken")
    try:
        code, out = run_tsc(sandbox)
        second, other = attribute_tsc(out)
    finally:
        for side, rid in broken:
            (gen / side / f"{rid}.tsx.broken").rename(gen / side / f"{rid}.tsx")
    return code, {k: per_file[k] for k in broken} | second, other


# ------------------------------------------------------------------------------------------------ build + render

def safe_id(raw: str, i: int) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", str(raw or "")).strip("-")[:60]
    return s or f"row{i:03d}"


@contextlib.contextmanager
def sandbox_lock(sandbox: Path):
    """One exam at a time per sandbox (src/gen and dist are shared state)."""
    with open(sandbox / ".exam.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def write_gen(sandbox: Path, answers: dict[tuple[str, str], str]) -> None:
    gen = sandbox / "src" / "gen"
    for side in SIDES:
        shutil.rmtree(gen / side, ignore_errors=True)
    for (side, rid), code in answers.items():
        p = gen / side / f"{rid}.tsx"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code + ("\n" if not code.endswith("\n") else ""))
    write_manifest(sandbox, [])


def write_manifest(sandbox: Path, keys: list[tuple[str, str]]) -> None:
    lines = ["// @ts-nocheck", "// Generated by hearth.train.component_exam: one lazy import per built component.",
             'import type { ComponentType } from "react"', "",
             "export const entries: Record<string, () => Promise<{ default: ComponentType }>> = {"]
    lines += [f'  {json.dumps(f"{s}/{i}")}: () => import({json.dumps(f"./{s}/{i}")}),' for s, i in sorted(keys)]
    lines += ["}", ""]
    (sandbox / "src" / "gen" / "manifest.ts").write_text("\n".join(lines))


def vite_build(sandbox: Path, keys: list[tuple[str, str]], max_retries: int = 8) -> tuple[list[tuple[str, str]],
                                                                                         dict[tuple[str, str], str]]:
    """Build the gallery with `keys`. If the bundler rejects a generated file, drop it and rebuild.
    -> (built keys, {dropped key: reason}). Raises RuntimeError if the build fails for another reason."""
    keys = list(keys)
    dropped: dict[tuple[str, str], str] = {}
    vite = sandbox / "node_modules" / ".bin" / "vite"
    for _ in range(max_retries + 1):
        write_manifest(sandbox, keys)
        p = subprocess.run([str(vite), "build", "--logLevel", "warn"], cwd=sandbox, capture_output=True, text=True,
                           timeout=600)
        if p.returncode == 0:
            return keys, dropped
        out = (p.stdout or "") + (p.stderr or "")
        bad = {(m.group(1), m.group(2)) for m in re.finditer(r"src/gen/([^/\s]+)/([^/\s]+?)\.tsx", out)}
        bad &= set(keys)
        if not bad:
            raise RuntimeError(f"vite build failed: {out[-1500:]}")
        for k in bad:
            dropped[k] = "bundler rejected file: " + _first_error_line(out, k)
            keys.remove(k)
    raise RuntimeError("vite build kept failing after dropping files")


def _first_error_line(out: str, key: tuple[str, str]) -> str:
    """The bundler message for `key` (rolldown prints `[CODE] message` then a `src/gen/<side>/<id>.tsx` frame)."""
    lines = out.splitlines()
    path = f"{key[0]}/{key[1]}.tsx"
    for i, ln in enumerate(lines):
        if path in ln:
            for prev in reversed(lines[max(0, i - 4):i + 1]):
                if re.search(r"\[[A-Z_]+\]", prev):
                    return prev.strip()[:300]
            return ln.strip()[:300]
    return ""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: far fewer connections from parallel pages

    def log_message(self, *args):  # noqa: D401 - silence access logs
        pass


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 256  # default backlog (5) refuses connections when 8 pages load chunks at once
    daemon_threads = True


def serve_dir(root: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(root))
    srv = _Server(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def render_all(sandbox: Path, keys: list[tuple[str, str]], shot_dir: Path, concurrency: int = RENDER_CONCURRENCY,
               timeout_ms: int = 15000) -> dict[tuple[str, str], dict]:
    if not keys:
        return {}
    srv, url = serve_dir(sandbox / "dist")
    try:
        work = shot_dir.parent / ".render"
        work.mkdir(parents=True, exist_ok=True)
        job, out = work / "job.json", work / "out.json"
        job.write_text(json.dumps({"baseUrl": url, "shotDir": str(shot_dir), "concurrency": concurrency,
                                   "timeoutMs": timeout_ms,
                                   "entries": [{"side": s, "id": i} for s, i in keys]}))
        p = subprocess.run(["node", "scripts/render.mjs", str(job), str(out)], cwd=sandbox, capture_output=True,
                           text=True, timeout=1200)
        if p.returncode != 0:
            raise RuntimeError(f"render harness failed: {(p.stderr or p.stdout)[-1500:]}")
        results = json.loads(out.read_text())["results"]
    finally:
        srv.shutdown()
    return {(r["side"], r["id"]): r for r in results}


# ------------------------------------------------------------------------------------------------ vision judge

JUDGE_SYSTEM = (
    "You are a design-conscious senior frontend reviewer. You see a product spec and a screenshot of a React "
    "component rendered at 1280x800 (page padding added by the harness). Judge only what is visible. "
    "meets_spec: the screenshot shows what the spec asks for (main elements present, no obvious missing parts). "
    "polish 1-5: 1 broken or unstyled, 2 clearly amateur (cramped, misaligned, inconsistent), 3 decent but generic "
    "or with visible flaws, 4 clean and professional, 5 excellent, refined hierarchy and spacing. "
    "This is a static FIRST render with no user interaction. Overlays (dialogs, sheets, dropdown menus, selects, "
    "popovers, tooltips) are closed, and states that need interaction or time are not shown: loading/pending/"
    "disabled-while-submitting states, validation errors, success or error toasts and alerts that follow an "
    "action, optimistic updates, expanded rows, hover states and tooltips, empty states of filled lists. The page is "
    "rendered in light mode, so dark-mode support cannot be seen and must not be held against it. Judge the spec only on "
    "what a first render can show: count such a feature as present when its trigger or affordance is visible (e.g. "
    "a visible 'Invite' button satisfies 'a button that opens a dialog with ...'), and never fail a component, "
    "nor lower meets_spec, because an interaction state is not visible. "
    "acceptable: a design-conscious reviewer would ship it as-is (meets the spec and polish >= 4, no broken layout, "
    "overflow, clipped text, placeholder junk or error messages). "
    'Reply with strict JSON only: {"meets_spec": true|false, "polish": 1-5, "acceptable": true|false, '
    '"reason": "<one short sentence>"}.'
)


def judge_messages(spec: str, png: bytes) -> list[dict]:
    """Blind: the judge never learns which side produced the screenshot."""
    b64 = base64.b64encode(png).decode()
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": f"=== SPEC ===\n{spec}\n\nJudge the screenshot of the component built for "
                                         "this spec. Return the JSON verdict."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]


def parse_judge(text: str) -> dict:
    t = strip_fences(text)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    obj = json.loads(t[start:end + 1])
    for k in ("meets_spec", "acceptable"):
        if not isinstance(obj.get(k), bool):
            raise ValueError(f"{k} is not a bool")
    pol = obj.get("polish")
    if isinstance(pol, bool) or not isinstance(pol, (int, float)) or not 1 <= pol <= 5:
        raise ValueError("polish not in 1..5")
    return {"meets_spec": obj["meets_spec"], "polish": int(round(pol)), "acceptable": obj["acceptable"],
            "reason": str(obj.get("reason", ""))[:300]}


def judge_one(judge, spec: str, shot: str | None) -> dict:
    """Never raises; judge failures come back with judge_error=True (graded fail-closed by `grade`)."""
    if not shot or not Path(shot).exists():
        return {"meets_spec": False, "polish": None, "acceptable": False, "reason": "no screenshot",
                "judge_error": False, "judged": False}
    try:
        v = parse_judge(judge.chat(judge_messages(spec, Path(shot).read_bytes()), max_tokens=2000, json_mode=True))
        return v | {"judge_error": False, "judged": True}
    except Exception as e:  # noqa: BLE001
        return {"meets_spec": False, "polish": None, "acceptable": False, "judged": False, "judge_error": True,
                "reason": f"judge error: {type(e).__name__}: {e}"[:300]}


# ------------------------------------------------------------------------------------------------ grading

def grade(static: dict, compile_errors: list[dict], render: dict | None, verdict: dict,
          judge_error_counts_as: bool = False) -> dict:
    """pass = static ok AND compiles AND renders AND no critical a11y violation AND acceptable.
    A judge error only replaces the `acceptable` term, by `judge_error_counts_as` (False for the candidate)."""
    render = render or {}
    a11y = render.get("a11y")
    compiles = static.get("answered", True) and not compile_errors
    rendered = bool(render.get("rendered"))
    a11y_clean = a11y is not None and a11y.get("critical", 0) == 0
    acceptable = judge_error_counts_as if verdict.get("judge_error") else bool(verdict.get("acceptable"))
    checks = {"static": bool(static.get("ok")), "compiles": bool(compiles), "renders": rendered,
              "a11y_clean": a11y_clean, "acceptable": acceptable}
    return {"pass": all(checks.values()), "checks": checks,
            "a11y_critical": None if a11y is None else a11y.get("critical"),
            "a11y_serious": None if a11y is None else a11y.get("serious"),
            "polish": verdict.get("polish"), "meets_spec": verdict.get("meets_spec"),
            "judge_error": bool(verdict.get("judge_error")), "reason": verdict.get("reason", "")}


def summarize_side(rows: list[dict], latencies: list[float | None] | None = None) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0, "pass_rate": 0.0}

    def rate(key):
        return round(sum(bool(r["checks"][key]) for r in rows) / n, 4)

    pol = [r["polish"] for r in rows if r.get("polish") is not None]
    lat = [x for x in (latencies or []) if x is not None]
    return {
        "n": n, "pass_rate": round(sum(r["pass"] for r in rows) / n, 4),
        "static_rate": rate("static"), "compile_rate": rate("compiles"), "render_rate": rate("renders"),
        "a11y_clean_rate": rate("a11y_clean"), "acceptable_rate": rate("acceptable"),
        "meets_spec_rate": round(sum(bool(r.get("meets_spec")) for r in rows) / n, 4),
        "mean_polish": round(statistics.mean(pol), 2) if pol else None,
        "mean_a11y_serious": round(statistics.mean([r["a11y_serious"] for r in rows if r["a11y_serious"] is not None]),
                                   2) if any(r["a11y_serious"] is not None for r in rows) else None,
        "judge_errors": sum(r["judge_error"] for r in rows),
        "gen_errors": sum(r.get("gen_error", False) for r in rows),
        "latency_p50_ms": round(statistics.median(lat)) if lat else None,
    }


def decide(cand: dict | None, base: dict | None, teacher: dict | None, rel_threshold: float = REL_THRESHOLD,
           error: str | None = None) -> dict:
    """Gate: candidate >= rel_threshold x teacher AND candidate > base. Fails closed without a candidate, without a
    teacher, or on any harness error."""
    from hearth.train.exam import gate

    if error:
        return {"passed": False, "mode": "relative", "threshold_abs": None, "ratio": None, "reason": error}
    if cand is None:
        t = (teacher or {}).get("pass_rate")
        return {"passed": False, "mode": "relative", "ratio": None, "reason": "no candidate examined",
                "threshold_abs": None if t is None else round(rel_threshold * t, 4)}
    return gate(cand["pass_rate"], (base or {}).get("pass_rate"), (teacher or {}).get("pass_rate"), rel_threshold)


# ------------------------------------------------------------------------------------------------ generation

class Gen:
    """OpenAI-compatible chat against vLLM (temperature 0.2), plus LoRA hot-load/unload."""

    def __init__(self, url: str = config.VLLM_URL, client: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.http = client or httpx.Client(timeout=600)

    def load_lora(self, name: str, path: str) -> None:
        r = self.http.post(f"{self.url}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
        if r.status_code >= 400 and "already" not in r.text.lower():
            raise RuntimeError(f"load_lora_adapter {name} failed: {r.status_code} {r.text[:300]}")

    def unload_lora(self, name: str) -> None:
        try:
            self.http.post(f"{self.url}/v1/unload_lora_adapter", json={"lora_name": name})
        except Exception as e:  # noqa: BLE001
            _say(f"unload {name} failed: {e}")

    def chat(self, model: str, messages: list[dict]) -> tuple[str, float, str | None]:
        t0 = time.time()
        r = self.http.post(f"{self.url}/v1/chat/completions",
                           json={"model": model, "messages": messages, "max_tokens": GEN_MAX_TOKENS,
                                 "temperature": GEN_TEMPERATURE, "repetition_penalty": REPETITION_PENALTY})
        r.raise_for_status()
        ch = r.json()["choices"][0]
        return ch["message"]["content"] or "", (time.time() - t0) * 1000, ch.get("finish_reason")


def generate(gen: Gen, model: str, specs: list[str]) -> list[dict]:
    from hearth.train.llm import pmap

    def one(spec):
        err = None
        for attempt in range(2):
            try:
                text, ms, finish = gen.chat(model, messages_for(Kind.component, spec, ""))
                return {"code": strip_fences(text), "ms": ms, "finish": finish}
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(1 + attempt)
        return {"code": None, "ms": None, "finish": None, "error": f"{type(err).__name__}: {err}"[:300]}

    return pmap(one, specs, workers=GEN_CONCURRENCY, label=f"gen:{model}")


def ask_many(gen: Gen, model: str, convs: dict) -> dict:
    """Batched repair turns: {key: messages} -> {key: code or None}."""
    from hearth.train.llm import pmap

    keys = list(convs)

    def one(k):
        for attempt in range(2):
            try:
                return strip_fences(gen.chat(model, convs[k])[0]) or None
            except Exception:  # noqa: BLE001
                time.sleep(1 + attempt)
        return None

    return dict(zip(keys, pmap(one, keys, workers=GEN_CONCURRENCY, label=f"repair:{model}")))


def check_codes(sandbox: Path, codes: dict[tuple[str, str], str]) -> dict[tuple[str, str], list[str]]:
    """Static check + ONE tsc over the given files -> {key: problem lines} (empty list = compiles)."""
    with sandbox_lock(sandbox):
        write_gen(sandbox, codes)
        _, errs, _ = typecheck(sandbox)
    out = {}
    for k, code in codes.items():
        st = check_static(code)
        out[k] = st["problems"] + [f"line {e['line']}:{e['col']} {e['code']}: {e['msg']}" for e in errs.get(k, [])]
    return out


# ------------------------------------------------------------------------------------------------ exam

def load_rows(path: Path, n: int) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()][:n]
    out, seen = [], set()
    for i, r in enumerate(rows):
        meta = r.get("meta") or {}
        rid = safe_id(meta.get("id"), i)
        while rid in seen:
            rid = f"{rid}-{i}"
        seen.add(rid)
        spec = meta.get("spec") or r["messages"][1]["content"]
        out.append({"id": rid, "category": meta.get("category", ""), "spec": spec,
                    "teacher": strip_fences(r["messages"][2]["content"]) if len(r["messages"]) > 2 else None})
    return out


def run_exam(test: Path, adapter: str | None, adapter_id: str, n: int = 60, rel_threshold: float = REL_THRESHOLD,
             gen: Gen | None = None, judge=None, base_model: str = config.HELPER_MODEL,
             sandbox: Path = SANDBOX, results_root: Path = RESULTS, reuse: Path | None = None,
             teacher_only: bool = False, reuse_base: Path | None = None, verify_rounds: int = VERIFY_ROUNDS) -> dict:
    """`reuse`: a previous exam_rows.jsonl; its base/candidate answers are re-graded instead of regenerated.
    `reuse_base`: take only the base answers from a previous exam_rows.jsonl (same test set); generate the rest."""
    t0 = time.time()
    rows = load_rows(test, n)
    if not rows:
        raise SystemExit(f"no test rows in {test}")
    out_dir = results_root / adapter_id
    shot_dir = out_dir / "screenshots"
    shutil.rmtree(shot_dir, ignore_errors=True)
    shot_dir.mkdir(parents=True, exist_ok=True)
    gen = gen or Gen()
    if judge is None:
        from hearth.train.llm import LLM

        judge = LLM(config.JUDGE_MODEL, cache_dir=sandbox / ".cache" / "judge")
    sides = ["teacher"] if teacher_only else [s for s in SIDES if s != "candidate" or adapter]
    specs = [r["spec"] for r in rows]
    errors: list[str] = []
    timings: dict[str, float] = {}

    # 1. generation: base and candidate in parallel (each with GEN_CONCURRENCY in flight)
    cand_name = f"cand-{adapter_id}"
    cand_loaded = False

    def gen_candidate():
        nonlocal cand_loaded
        try:
            gen.load_lora(cand_name, str(adapter))
            cand_loaded = True
        except Exception as e:  # noqa: BLE001 - cannot examine -> fail closed
            errors.append(f"candidate load failed: {e}"[:500])
            return [{"code": None, "ms": None, "finish": None, "error": "adapter not loaded"}] * len(rows)
        return generate(gen, cand_name, specs)

    t = time.time()
    prev = {}
    if reuse or reuse_base:
        prev = {d["id"]: d for d in (json.loads(ln) for ln in Path(reuse or reuse_base).read_text().splitlines()
                                     if ln.strip())}

    def reused(side):
        return [{"code": (prev.get(r["id"]) or {}).get(side), "ms": None, "finish": "reused"} for r in rows]

    with ThreadPoolExecutor(2) as ex:
        fut_base = None if (reuse or reuse_base or teacher_only) else ex.submit(generate, gen, base_model, specs)
        fut_cand = ex.submit(gen_candidate) if adapter and not reuse else None
        outs = {"base": fut_base.result() if fut_base else (None if teacher_only else reused("base")),
                "candidate": fut_cand.result() if fut_cand else (reused("candidate") if adapter else None),
                "teacher": [{"code": r["teacher"], "ms": None, "finish": "stop"} for r in rows]}
    timings["generate_s"] = round(time.time() - t, 1)

    # 1b. verified generation: compile-check base and candidate together, feed errors back to the same model
    verify: dict[str, dict] = {}
    try:
        repair_sides = [s for s in ("base", "candidate") if s in sides and outs.get(s)
                        and not (s == "base" and (reuse or reuse_base)) and not (s == "candidate" and reuse)]
        if verify_rounds > 0 and repair_sides:
            from hearth.train.component_verify import verify_and_repair

            t = time.time()
            model_of = {"base": base_model, "candidate": cand_name}
            codes = {(s, r["id"]): outs[s][i]["code"] for s in repair_sides for i, r in enumerate(rows)}
            convs = {(s, r["id"]): messages_for(Kind.component, r["spec"], "") for s in repair_sides for r in rows}

            def ask(batch):
                out = {}
                with ThreadPoolExecutor(2) as ex:
                    futs = [ex.submit(ask_many, gen, model_of[s], {k: v for k, v in batch.items() if k[0] == s})
                            for s in repair_sides]
                    for f in futs:
                        out |= f.result()
                return out

            v = verify_and_repair(codes, convs, lambda c: check_codes(sandbox, c), ask, rounds=verify_rounds)
            for s in repair_sides:
                keys = [(s, r["id"]) for r in rows]
                for i, k in enumerate(keys):
                    outs[s][i] = dict(outs[s][i]) | {"code": v["codes"][k], "repair_rounds": v["rounds"][k],
                                                     "raw_compiles": v["ok_before"][k]}
                n_ = len(keys)
                verify[s] = {"rounds_max": verify_rounds,
                             "compile_rate_raw": round(sum(v["ok_before"][k] for k in keys) / n_, 4),
                             "compile_rate_verified": round(sum(v["ok_after"][k] for k in keys) / n_, 4),
                             "mean_repair_rounds": round(sum(v["rounds"][k] for k in keys) / n_, 3),
                             "repaired": sum((not v["ok_before"][k]) and v["ok_after"][k] for k in keys)}
            timings["verify_s"] = round(time.time() - t, 1)
    finally:
        if cand_loaded:
            gen.unload_lora(cand_name)

    answers = {(s, r["id"]): outs[s][i]["code"] for s in sides for i, r in enumerate(rows)
               if outs[s][i]["code"]}
    statics = {(s, r["id"]): check_static(outs[s][i]["code"]) | {"answered": bool(outs[s][i]["code"])}
               for s in sides for i, r in enumerate(rows)}

    lock = sandbox_lock(sandbox)
    lock.__enter__()
    # 2. one tsc over the whole sandbox
    t = time.time()
    write_gen(sandbox, answers)
    code, tsc_errs, tsc_other = typecheck(sandbox)
    if tsc_other:
        errors.append("tsc errors outside generated files: " + " | ".join(tsc_other[:3]))
    elif code not in (0, 1, 2):
        errors.append(f"tsc crashed (exit {code})")
    timings["tsc_s"] = round(time.time() - t, 1)

    # 3. one vite build (files the bundler would reject are not built) + parallel Playwright render
    t = time.time()
    not_built: dict[tuple[str, str], str] = {}
    buildable = []
    for k in answers:
        hard = [e for e in tsc_errs.get(k, []) if is_hard_error(e["code"])]
        if not statics[k]["has_default_export"]:
            not_built[k] = "no default export"
        elif hard:
            not_built[k] = f"not built: {hard[0]['code']} {hard[0]['msg'][:200]}"
        else:
            buildable.append(k)
    renders: dict[tuple[str, str], dict] = {}
    try:
        built, dropped = vite_build(sandbox, buildable)
        not_built |= dropped
        timings["build_s"] = round(time.time() - t, 1)
        t = time.time()
        renders = render_all(sandbox, built, shot_dir)
    except Exception as e:  # noqa: BLE001 - harness failure -> fail closed
        errors.append(f"build/render failed: {e}"[:800])
    finally:
        lock.__exit__(None, None, None)
    timings["render_s"] = round(time.time() - t, 1)

    # 4. blind vision judge on every rendered screenshot (cached on disk)
    t = time.time()
    from hearth.train.llm import pmap

    jobs = [(k, rows[[r["id"] for r in rows].index(k[1])]["spec"], renders[k].get("shot"))
            for k in renders if renders[k].get("status") == "ready"]
    verdict_list = pmap(lambda j: judge_one(judge, j[1], j[2]), jobs, workers=JUDGE_CONCURRENCY, label="judge")
    verdicts = {j[0]: v for j, v in zip(jobs, verdict_list)}
    timings["judge_s"] = round(time.time() - t, 1)

    # 5. grade, summarize, gate
    graded: dict[str, list[dict]] = {}
    for s in sides:
        graded[s] = []
        for i, r in enumerate(rows):
            k = (s, r["id"])
            render = renders.get(k)
            v = verdicts.get(k) or {"acceptable": False, "polish": None, "meets_spec": False, "judge_error": False,
                                    "reason": not_built.get(k) or ("no answer" if k not in answers else
                                                                   _render_failure(render))}
            g = grade(statics[k], tsc_errs.get(k, []) if k in answers else [{"code": "-", "msg": "no answer"}],
                      render, v, judge_error_counts_as=(s != "candidate"))
            shot = render.get("shot") if render else None
            g |= {"gen_error": k not in answers, "finish": outs[s][i].get("finish"),
                  "static_problems": statics[k]["problems"],
                  "tsc_errors": [f"L{e['line']}:{e['col']} {e['code']} {e['msg']}"[:300]
                                 for e in tsc_errs.get(k, [])][:8],
                  "not_built": not_built.get(k),
                  "render_status": render.get("status") if render else None,
                  "runtime_errors": [f"{e.get('kind')}: {e.get('message')}"[:300]
                                     for e in (render or {}).get("errors", [])][:5],
                  "console_errors": (render or {}).get("console", [])[:5],
                  "a11y_violations": ((render or {}).get("a11y") or {}).get("violations", [])[:8],
                  "shot": os.path.relpath(shot, out_dir) if shot else None}
            graded[s].append(g)
    summary = {s: summarize_side(graded[s], [o["ms"] for o in outs[s]]) | (
        {"verify": verify[s]} if s in verify else {}) for s in sides}
    infra_error = "; ".join(errors) or None
    g = decide(summary.get("candidate"), summary.get("base"), summary.get("teacher"), rel_threshold, infra_error)

    examples = []
    for i, r in enumerate(rows):
        ex_row = {"id": r["id"], "category": r["category"], "spec": r["spec"]}
        for s in sides:
            ex_row[s] = graded[s][i]
            ex_row[f"{s}_pass"] = graded[s][i]["pass"]
        examples.append(ex_row)
    cand = summary.get("candidate")
    result = {
        "kind": str(Kind.component), "adapter_id": adapter_id, "adapter_path": adapter, "n": len(rows),
        "judge_model": getattr(judge, "model", None), "base_model": base_model, "ts": time.time(),
        "sides": sides, "verify_rounds": verify_rounds if verify else 0, "gen_max_tokens": GEN_MAX_TOKENS,
        "repetition_penalty": REPETITION_PENALTY, "passed": g["passed"], "reason": g["reason"], "gate_mode": g.get("mode", "relative"),
        "rel_threshold": rel_threshold, "threshold_abs": g.get("threshold_abs"), "threshold": g.get("threshold_abs"),
        "ratio_to_teacher": g.get("ratio"),
        "candidate": cand, "base": summary.get("base"), "teacher": summary.get("teacher"),
        "pass_rate": cand["pass_rate"] if cand else None,
        "base_pass_rate": (summary.get("base") or {}).get("pass_rate"),
        "teacher_pass_rate": summary["teacher"]["pass_rate"],
        "latency_p50_ms": {"candidate": cand["latency_p50_ms"] if cand else None,
                           "base": (summary.get("base") or {}).get("latency_p50_ms")},
        "error": infra_error, "timings": timings, "examples": examples,
        "judge_usage": judge.stats() if hasattr(judge, "stats") else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "exam.json").write_text(json.dumps(result, indent=2))
    with (out_dir / "exam_rows.jsonl").open("w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "spec": r["spec"],
                                **{s: outs[s][i]["code"] for s in sides}}) + "\n")
    (out_dir / "report.html").write_text(render_report(result))
    shutil.rmtree(out_dir / ".render", ignore_errors=True)
    return result


def _render_failure(render: dict | None) -> str:
    if not render:
        return "did not render"
    errs = render.get("errors") or []
    if errs:
        return f"did not render: {errs[0].get('message', '')}"[:300]
    return f"did not render ({render.get('status')})"


# ------------------------------------------------------------------------------------------------ verified distillation

CHECK_ORDER = ("static", "compiles", "renders", "a11y_clean", "acceptable")


def reject_reason(g: dict) -> str | None:
    """None if the teacher row passes every check (judge errors reject: data filtering is fail-closed too)."""
    if g.get("judge_error"):
        return "judge_error"
    for k in CHECK_ORDER:
        if not g["checks"][k]:
            return k
    return None


def grade_train(train: Path, out: Path, stats_path: Path, adapter_id: str = "train-verify") -> dict:
    """Teacher-only exam over a training set; writes the rows that pass everything to `out`."""
    raw = [json.loads(ln) for ln in Path(train).read_text().splitlines() if ln.strip()]
    r = run_exam(train, None, adapter_id, n=len(raw), teacher_only=True)
    from collections import Counter

    kept, why, tsc_codes, a11y_rules = [], Counter(), Counter(), Counter()
    cats_all, cats_kept = Counter(), Counter()
    for row, ex in zip(raw, r["examples"]):
        g = ex["teacher"]
        cat = (row.get("meta") or {}).get("category", "")
        cats_all[cat] += 1
        reason = reject_reason(g)
        if reason is None:
            kept.append(row)
            cats_kept[cat] += 1
            continue
        why[reason] += 1
        if reason == "compiles":
            tsc_codes.update({e.split(" ")[1] for e in g.get("tsc_errors") or []} or {"(not built)"})
        if reason == "a11y_clean":
            a11y_rules.update(v["id"] for v in g.get("a11y_violations") or [] if v["impact"] == "critical")
    out.write_text("".join(json.dumps(x) + "\n" for x in kept))
    stats = {"source": str(train), "n_in": len(raw), "n_kept": len(kept),
             "keep_rate": round(len(kept) / max(1, len(raw)), 4),
             "rejected_by_first_failed_check": dict(why.most_common()),
             "compile_error_codes": dict(tsc_codes.most_common(15)),
             "critical_a11y_rules": dict(a11y_rules.most_common()),
             "teacher_summary": r["teacher"], "timings": r["timings"], "elapsed_s": r["elapsed_s"],
             "categories_kept": {c: f"{cats_kept[c]}/{n}" for c, n in cats_all.most_common()},
             "judge_model": r["judge_model"], "error": r.get("error")}
    stats_path.write_text(json.dumps(stats, indent=2))
    return stats


# ------------------------------------------------------------------------------------------------ register

def register(result: dict, n_train: int = 0) -> str:
    from hearth.common.schema import AdapterInfo, AdapterStatus
    from hearth.train.registry import Registry

    info = AdapterInfo(id=result["adapter_id"], kind=Kind.component, base=config.BASE_MODEL,
                       path=str(result["adapter_path"]), n_train=n_train, n_test=result["n"],
                       exam_pass_rate=result["pass_rate"], teacher_pass_rate=result["teacher_pass_rate"],
                       base_pass_rate=result["base_pass_rate"], threshold=result["threshold"],
                       status=AdapterStatus.passed if result["passed"] else AdapterStatus.failed)
    slim = {k: v for k, v in result.items() if k != "examples"}
    return Registry().register(info, slim)


# ------------------------------------------------------------------------------------------------ report

def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def render_report(r: dict) -> str:
    """Static, self-contained (except fonts) side-by-side gallery in the Midnight Cobalt theme."""
    e = html.escape
    sides = r["sides"]
    verified = bool(r.get("verify_rounds"))
    labels = {"base": "Base model" + (" + verify" if verified else ""),
              "candidate": "Specialist" + (" + verify" if verified else ""), "teacher": "Teacher"}
    models = {"base": r.get("base_model") or "helper", "candidate": f"cand-{r['adapter_id']}",
              "teacher": config.TEACHER_MODEL}
    cols = ["base", "candidate", "teacher"]

    def stat(side):
        s = r.get(side)
        if not s:
            return (f'<div class="stat off"><div class="label">{labels[side]}</div><div class="big">&mdash;</div>'
                    f'<div class="meta">not examined</div></div>')
        hl = " focus" if side == "candidate" else ""
        vf = s.get("verify")
        raw = (f'<div class="meta vline">raw compile {_pct(vf["compile_rate_raw"])} &rarr; verified '
               f'{_pct(vf["compile_rate_verified"])} &middot; {vf["mean_repair_rounds"]:.2f} repair rounds/answer</div>'
               if vf else ('<div class="meta vline">frontier answer, used as-is</div>' if verified else ""))
        subs = "".join(f"<li><span>{k}</span><b>{v}</b></li>" for k, v in (
            ("compiles", _pct(s["compile_rate"])), ("renders", _pct(s["render_rate"])),
            ("a11y clean", _pct(s["a11y_clean_rate"])), ("ship-ready", _pct(s["acceptable_rate"])),
            ("polish", "n/a" if s["mean_polish"] is None else f"{s['mean_polish']:.1f}/5")))
        return (f'<div class="stat{hl}"><div class="label">{labels[side]} <em>{e(models[side])}</em></div>'
                f'<div class="big">{_pct(s["pass_rate"])}</div><div class="meta">pass rate &middot; n={s["n"]}</div>'
                f'{raw}<ul class="subs">{subs}</ul></div>')

    def chip(ok, text, title=""):
        cls = "ok" if ok else ("na" if ok is None else "bad")
        return f'<span class="chip {cls}" title="{e(title)}">{e(text)}</span>'

    def cell(ex, side):
        g = ex.get(side)
        if g is None:
            return '<td class="cell off"><div class="empty">not examined</div></td>'
        c = g["checks"]
        a11y_title = "; ".join(f"{v['impact']}: {v['id']} x{v['nodes']}" for v in g.get("a11y_violations") or [])
        tsc_title = "\n".join(g.get("tsc_errors") or []) or (g.get("not_built") or "")
        rt_title = "\n".join((g.get("runtime_errors") or []) + (g.get("console_errors") or []))
        chips = "".join([
            chip(c["static"], "static", "; ".join(g.get("static_problems") or [])),
            chip(c["compiles"], "tsc", tsc_title),
            chip(c["renders"], "render", rt_title or (g.get("render_status") or "")),
            chip(c["a11y_clean"] if g.get("a11y_critical") is not None else (None if not c["renders"] else False),
                 "a11y" + (f" {g['a11y_critical']}c/{g['a11y_serious']}s" if g.get("a11y_critical") is not None
                           else ""), a11y_title),
            chip(c["acceptable"], "judge" + (f" {g['polish']}/5" if g.get("polish") else ""), g.get("reason") or ""),
        ])
        if g.get("shot") and c["renders"]:
            shot = (f'<button class="shot" data-full="{e(g["shot"])}" aria-label="Enlarge {labels[side]} screenshot">'
                    f'<img src="{e(g["shot"])}" alt="{labels[side]} render for {e(ex["id"])}" loading="lazy"></button>')
        else:
            why = (g.get("not_built") or (g.get("runtime_errors") or [""])[0] or (g.get("tsc_errors") or [""])[0]
                   or g.get("reason") or "no render")
            shot = f'<div class="noshot"><span class="label">no render</span><code>{e(why[:220])}</code></div>'
        verdict = "pass" if g["pass"] else "fail"
        return (f'<td class="cell"><div class="cellhead"><span class="verdict {verdict}">{verdict}</span>'
                f'<span class="chips">{chips}</span></div>{shot}<p class="reason">{e(g.get("reason") or "")}</p></td>')

    rows_html = "".join(
        f'<tr><td class="spec"><div class="label">{e(ex.get("category") or "component")} &middot; {e(ex["id"])}</div>'
        f'<p>{e(ex["spec"])}</p></td>{"".join(cell(ex, s) for s in cols)}</tr>'
        for ex in r["examples"])
    passed = r["passed"]
    verdict = "PROMOTED" if passed else ("BASELINE RUN" if not r.get("candidate") else "HELD BACK")
    verify_line = (f'<p class="lede verify"><b>Verified generation.</b> The served system is the local model plus a '
                   f'local verifier: if an answer fails the import check or <code>tsc --strict</code>, the errors go '
                   f'back to the same model for up to {r["verify_rounds"]} repair turns. Base and specialist get the '
                   f'identical loop; the teacher answers once. Everything below is then checked as usual.</p>'
                   if verified else "")
    tm = r.get("timings") or {}
    timing = " &middot; ".join(f"{k.replace('_s', '')} {v}s" for k, v in tm.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hearth exam &middot; {e(r['adapter_id'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght,SOFT@0,9..144,300..600,0..100;1,9..144,300..600,0..100&family=Geist:wght@300..700&family=Geist+Mono:wght@400..600&display=swap" rel="stylesheet">
<style>{REPORT_CSS}</style></head>
<body>
<header class="hero"><div class="wrap">
  <div class="kicker"><span class="dot"></span>Hearth exam &middot; Next.js + shadcn/ui components</div>
  <h1>Does it <span class="hl">compile</span>, render and ship?</h1>
  <p class="lede">Every answer is written into a strict TypeScript sandbox, type-checked with <code>tsc</code>, bundled
  with Vite, rendered in Chromium, scanned with axe-core and shown blind to a vision judge. A specialist only serves
  traffic if it passes at least {r['rel_threshold']:.0%} as often as the teacher and beats the base model.</p>
  {verify_line}
  <div class="gate {'pass' if passed else 'fail'}"><span class="label">gate</span><b>{verdict}</b><span>{e(r['reason'] or '')}</span></div>
</div></header>
<section class="stats wrap">{"".join(stat(s) for s in cols)}</section>
<section class="wrap rule"><span class="label">pass = static imports ok &middot; tsc strict &middot; renders without errors &middot; 0 critical axe violations &middot; judge would ship it</span>
<span class="label">{r['n']} specs &middot; judge {e(str(r.get('judge_model')))} &middot; {timing}</span></section>
<main class="wrap"><table class="grid">
<thead><tr><th>Spec</th>{"".join(f'<th>{labels[s]} <em>{e(models[s])}</em></th>' for s in cols)}</tr></thead>
<tbody>{rows_html}</tbody></table></main>
<footer class="wrap"><span class="label">adapter {e(r['adapter_id'])} &middot; {e(str(r.get('adapter_path') or 'no adapter'))} &middot; {time.strftime('%Y-%m-%d %H:%M', time.localtime(r['ts']))}</span></footer>
<dialog id="lb"><button class="close" aria-label="Close">Close</button><img alt="Full screenshot"></dialog>
<script>
const lb = document.getElementById('lb');
document.querySelectorAll('.shot').forEach(b => b.addEventListener('click', () => {{
  lb.querySelector('img').src = b.dataset.full; lb.showModal(); }}));
lb.addEventListener('click', () => lb.close());
// Wide, short renders: show whole (contain); tall renders: fill the frame from the top (cover).
document.querySelectorAll('.shot img').forEach(img => {{
  const fit = () => {{ const b = img.parentElement.getBoundingClientRect();
    img.classList.toggle('wide', img.naturalWidth / img.naturalHeight > b.width / b.height); }};
  img.complete ? fit() : img.addEventListener('load', fit); }});
</script>
</body></html>"""


REPORT_CSS = """
:root{--bg:#eef2fa;--bg-2:#dfe6f3;--card:#fff;--card-2:#f1f5fc;--ink:#0b1430;--soft:#56607a;--accent:#2a5bff;
--accent-hi:#ff9a5c;--accent-2:#8fb0ff;--on-accent:#fff;--panel:#050a1f;--panel-2:#0c1a46;--panel-3:#15286a;
--panel-ink:#eaf0ff;--glow-b:#ff8a3d;--good:#1f9d63;--bad:#d9443a;
--line:color-mix(in srgb,var(--ink) 13%,transparent);--line-dark:color-mix(in srgb,var(--panel-ink) 13%,transparent);
--shadow-slip:0 1px 0 color-mix(in srgb,var(--ink) 4%,transparent),0 26px 40px -32px color-mix(in srgb,var(--ink) 55%,transparent);
--serif:"Fraunces",Georgia,serif;--sans:"Geist",ui-sans-serif,system-ui,sans-serif;--mono:"Geist Mono",ui-monospace,Menlo,monospace;
--ease:cubic-bezier(.16,1,.3,1)}
*{box-sizing:border-box}html{background:var(--bg);color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
body{margin:0}.wrap{max-width:1480px;margin:0 auto;padding:0 48px}
.label{font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--soft)}
code{font-family:var(--mono);font-size:.92em}
.hero{background:radial-gradient(1200px 420px at 85% -10%,color-mix(in srgb,var(--glow-b) 30%,transparent),transparent 60%),
radial-gradient(900px 500px at 10% 0%,var(--panel-3),transparent 70%),var(--panel);color:var(--panel-ink);padding:64px 0 56px}
.kicker{display:flex;align-items:center;gap:10px;font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;
text-transform:uppercase;color:color-mix(in srgb,var(--panel-ink) 70%,transparent)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--accent-hi);box-shadow:0 0 0 0 var(--accent-hi);animation:pulse 2s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent-hi) 60%,transparent)}70%{box-shadow:0 0 0 10px transparent}100%{box-shadow:0 0 0 0 transparent}}
@media (prefers-reduced-motion:reduce){.dot{animation:none}}
h1{font-family:var(--serif);font-weight:340;font-size:clamp(40px,5vw,68px);letter-spacing:-.03em;line-height:1.02;
font-variation-settings:"SOFT" 50;margin:18px 0 18px;max-width:900px}
.hl{display:inline-block;background:var(--accent);color:var(--on-accent);padding:0 .18em;transform:rotate(-2deg);border-radius:4px;font-style:italic}
.lede{max-width:760px;color:color-mix(in srgb,var(--panel-ink) 72%,transparent);font-size:16.5px;line-height:1.6;margin:0 0 28px}
.lede code{color:var(--panel-ink)}
.gate{display:inline-flex;align-items:center;gap:14px;border:1px solid var(--line-dark);border-radius:999px;padding:9px 18px 9px 16px;
background:color-mix(in srgb,var(--panel-ink) 6%,transparent);font-size:14px;color:color-mix(in srgb,var(--panel-ink) 80%,transparent)}
.gate b{font-family:var(--mono);letter-spacing:.12em;font-size:12.5px;color:var(--panel-ink)}
.gate.pass b{color:#7be3ae}.gate.fail b{color:var(--accent-hi)}
.gate .label{color:color-mix(in srgb,var(--panel-ink) 55%,transparent)}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:-28px;position:relative}
.stat{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:20px 22px 18px;box-shadow:var(--shadow-slip)}
.stat.focus{outline:2px solid var(--accent);outline-offset:-1px}.stat.off{opacity:.55}
.stat .label em{font-style:normal;text-transform:none;letter-spacing:0;color:var(--ink);opacity:.6;margin-left:6px}
.big{font-family:var(--serif);font-weight:320;font-size:56px;letter-spacing:-.03em;line-height:1;margin:12px 0 4px;font-variation-settings:"SOFT" 50}
.stat .meta{font-family:var(--mono);font-size:11.5px;color:var(--soft)}
.stat .vline{margin-top:8px;color:var(--ink);opacity:.75}
.lede.verify{border-left:2px solid var(--accent-hi);padding-left:14px;margin-top:-10px}
.lede.verify b{color:var(--panel-ink);font-weight:600}
.subs{list-style:none;margin:16px 0 0;padding:12px 0 0;border-top:1px dashed var(--line);display:grid;grid-template-columns:repeat(5,1fr);gap:6px}
.subs li{display:flex;flex-direction:column;gap:3px}.subs span{font-family:var(--mono);font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--soft)}
.subs b{font-family:var(--mono);font-weight:500;font-size:14px}
.rule{display:flex;justify-content:space-between;gap:24px;flex-wrap:wrap;margin-top:36px;padding-top:0}
.grid{width:100%;border-collapse:separate;border-spacing:0 18px;table-layout:fixed;margin-top:8px}
.grid th{text-align:left;font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--soft);font-weight:500;padding:0 10px}
.grid th em{font-style:normal;text-transform:none;letter-spacing:0;opacity:.7}
.grid th:first-child{width:22%}
.grid td{vertical-align:top;background:var(--card);border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px}
.grid td:first-child{border-left:1px solid var(--line);border-radius:6px 0 0 6px}
.grid td:last-child{border-right:1px solid var(--line);border-radius:0 6px 6px 0}
.grid tr{filter:drop-shadow(0 18px 22px color-mix(in srgb,var(--ink) 8%,transparent))}
.spec p{font-size:14px;line-height:1.55;margin:10px 0 0;color:var(--ink)}
.cell{border-left:1px dashed var(--line)}
.cellhead{display:flex;flex-direction:column;gap:8px;margin-bottom:10px}
.verdict{align-self:flex-start;font-family:var(--mono);font-size:11px;letter-spacing:.14em;text-transform:uppercase;padding:3px 9px;border-radius:999px}
.verdict.pass{background:color-mix(in srgb,var(--good) 14%,transparent);color:var(--good)}
.verdict.fail{background:color-mix(in srgb,var(--bad) 12%,transparent);color:var(--bad)}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{font-family:var(--mono);font-size:10.5px;padding:2px 7px;border-radius:4px;border:1px solid var(--line);color:var(--soft);cursor:default;white-space:nowrap}
.chip::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;margin-right:5px;vertical-align:1px;background:var(--soft)}
.chip.ok::before{background:var(--good)}.chip.bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 30%,transparent)}.chip.bad::before{background:var(--bad)}
.chip.na{opacity:.5}
.shot{display:block;width:100%;height:240px;padding:0;border:1px solid var(--line);border-radius:5px;overflow:hidden;background:#fff;cursor:zoom-in;transition:transform .4s var(--ease),box-shadow .4s var(--ease)}
.shot:hover{transform:translateY(-2px);box-shadow:0 18px 30px -22px color-mix(in srgb,var(--ink) 60%,transparent)}
.shot img{width:100%;height:100%;object-fit:cover;object-position:top center;display:block}
.shot img.wide{object-fit:contain}
.noshot{height:240px;border:1px dashed var(--line);border-radius:5px;background:var(--card-2);display:flex;flex-direction:column;gap:10px;padding:16px;overflow:hidden}
.noshot code{font-size:11.5px;color:var(--bad);line-height:1.5;word-break:break-word}
.reason{font-size:12.5px;line-height:1.5;color:var(--soft);margin:10px 0 0}
.off .empty{height:240px;display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--soft);opacity:.5;border:1px dashed var(--line);border-radius:5px}
footer{padding:20px 48px 56px}
dialog{border:none;padding:0;background:transparent;max-width:92vw;max-height:92vh}
dialog::backdrop{background:color-mix(in srgb,var(--panel) 80%,transparent);backdrop-filter:blur(4px)}
dialog img{max-width:92vw;max-height:88vh;display:block;border-radius:6px;box-shadow:0 30px 80px -20px #000}
dialog .close{position:absolute;top:8px;right:8px;font-family:var(--mono);font-size:11px;letter-spacing:.14em;text-transform:uppercase;border:none;border-radius:999px;padding:6px 12px;background:var(--panel);color:var(--panel-ink);cursor:pointer}
@media (max-width:900px){.wrap{padding:0 20px}.stats{grid-template-columns:1fr}.grid th:first-child{width:auto}}
"""


# ------------------------------------------------------------------------------------------------ sample rows

SAMPLE_SPECS = [
    ("pricing", "A pricing section with three tiers (Starter, Pro, Enterprise) as cards, a monthly/annual switch "
                "that updates prices, a 'Most popular' badge on Pro, feature lists with check icons and a CTA button "
                "per tier."),
    ("settings", "An account settings form: name and email inputs with labels, a bio textarea, a notification "
                 "preferences group with three switches, a theme radio group (light, dark, system) and Save/Cancel "
                 "buttons. Show inline validation for an invalid email."),
    ("table", "A team members table with avatar, name, email, role badge and status, a search input that filters "
              "rows, and a dropdown menu per row with Edit, Change role and Remove actions."),
    ("dashboard", "A dashboard overview: four KPI stat cards (revenue, active users, churn, MRR) with trend "
                  "indicators, a progress card for the monthly goal, and a recent activity list."),
    ("dialog", "An 'Invite teammates' card whose button opens a dialog with an email input, a role select "
               "(Admin, Member, Viewer), a checkbox to send a welcome email and Invite/Cancel actions."),
    ("auth", "A sign-in card with email and password inputs, a show/hide password toggle, a 'Remember me' "
             "checkbox, a primary Sign in button, social sign-in buttons for GitHub and Google, and a link to "
             "create an account."),
]


def make_samples(out: Path, teacher_model: str = config.TEACHER_MODEL) -> None:
    """Write sample test rows answered by the teacher (development aid until the real dataset lands)."""
    from hearth.train.llm import LLM, pmap

    teacher = LLM(teacher_model, cache_dir=SANDBOX / ".cache" / "teacher")

    def one(item):
        cat, spec = item
        msgs = messages_for(Kind.component, spec, "")
        return {"messages": msgs + [{"role": "assistant", "content": strip_fences(teacher.chat(msgs, max_tokens=12000))}],
                "meta": {"id": f"sample-{cat}", "category": cat, "spec": spec}}

    rows = pmap(one, SAMPLE_SPECS, workers=6, label="teacher")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _say(f"wrote {len(rows)} sample rows to {out}")


# ------------------------------------------------------------------------------------------------ CLI

def headline(r: dict) -> str:
    sides = " | ".join(f"{s} {_pct((r.get(s) or {}).get('pass_rate'))}" for s in ("candidate", "base", "teacher")
                       if r.get(s))
    return f"{sides}; bar {_pct(r.get('threshold_abs'))} -> {'PASSED' if r.get('passed') else 'FAILED'} ({r.get('reason')})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, help="test.jsonl")
    ap.add_argument("--adapter", default=None, help="adapter path ON THE GPU BOX (as vLLM sees it); omit to skip")
    ap.add_argument("--adapter-id", default=None)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--rel-threshold", type=float, default=REL_THRESHOLD)
    ap.add_argument("--vllm-url", default=config.VLLM_URL)
    ap.add_argument("--base-model", default=config.HELPER_MODEL)
    ap.add_argument("--n-train", type=int, default=0, help="training rows (recorded in the registry)")
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--reuse", type=Path, default=None,
                    help="re-grade the base/candidate answers of a previous exam_rows.jsonl instead of generating")
    ap.add_argument("--reuse-base", type=Path, default=None,
                    help="reuse only the base answers of a previous exam_rows.jsonl (same test set)")
    ap.add_argument("--grade-train", nargs=3, metavar=("TRAIN", "OUT", "STATS"), default=None,
                    help="teacher-only verification of a training set: keep the rows that pass every check")
    ap.add_argument("--make-samples", type=Path, default=None, help="write teacher-answered sample rows and exit")
    a = ap.parse_args(argv)
    if a.grade_train:
        src, out, st = a.grade_train
        stats = grade_train(Path(src), Path(out), Path(st))
        print(json.dumps({k: stats[k] for k in ("n_in", "n_kept", "keep_rate", "rejected_by_first_failed_check",
                                                "elapsed_s", "error")}, indent=2))
        return 0 if not stats.get("error") else 1
    if a.make_samples:
        make_samples(a.make_samples)
        return 0
    if not a.test:
        ap.error("--test is required")
    adapter_id = a.adapter_id
    if not adapter_id:
        if a.adapter:
            p = Path(a.adapter.rstrip("/"))
            adapter_id = (p.parent if p.name == "final" else p).name
        else:
            adapter_id = "baseline"
    r = run_exam(a.test, a.adapter, adapter_id, n=a.n, rel_threshold=a.rel_threshold, gen=Gen(a.vllm_url),
                 base_model=a.base_model, reuse=a.reuse,
                 reuse_base=a.reuse_base)
    print(json.dumps({k: r.get(k) for k in ("adapter_id", "passed", "reason", "pass_rate", "base_pass_rate",
                                            "teacher_pass_rate", "ratio_to_teacher", "threshold", "n", "timings",
                                            "elapsed_s")}, indent=2))
    print(headline(r))
    print(f"report: {RESULTS / adapter_id / 'report.html'}")
    if a.register:
        if not a.adapter:
            _say("--register needs --adapter; skipping")
        elif r.get("error"):
            _say(f"infrastructure error, not registering: {r['error']}")
        else:
            try:
                _say(f"registered via {register(r, a.n_train)}")
            except Exception as e:  # noqa: BLE001 - the exam result stands; registration can be retried
                _say(f"registration failed: {e}"[:600])
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
