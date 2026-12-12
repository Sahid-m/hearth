"""Print the bench before/after table.

    python -m bench.report                 # newest bench/results/*.json
    python -m bench.report --group X       # a specific run group (local file, else the Hearth API)
    python -m bench.report --api           # read from {API_URL}/v1/bench instead of local files
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import httpx

from hearth.common import config

RESULTS = Path(__file__).parent / "results"


def tokens(r: dict) -> int:
    return int(sum(int(r.get(k) or 0) for k in ("frontier_input_tokens", "frontier_output_tokens",
                                               "cache_read_tokens", "cache_write_tokens")))


def _fmt_tok(n: float) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e4:
        return f"{n / 1e3:.0f}k"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return f"{n:.0f}"


def _pct(before: float, after: float) -> str:
    if not before:
        return "—"
    return f"{(1 - after / before) * 100:+.0f}%".replace("+", "−", 1) if after <= before else f"+{(after / before - 1) * 100:.0f}%"


def summarise(rows: list[dict]) -> dict:
    """agent -> task -> mode -> median metrics (tolerates --repeat)."""
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        acc[r["agent"]][r["task"]][r["mode"]].append(r)
    out: dict = {}
    for agent, by_task in acc.items():
        out[agent] = {}
        for task, by_mode in by_task.items():
            out[agent][task] = {}
            for mode, rs in by_mode.items():
                n = len(rs)
                deleg = [r.get("delegations") for r in rs]
                uncached = [int(r.get("frontier_input_tokens") or 0) + int(r.get("frontier_output_tokens") or 0) for r in rs]
                cache = [int(r.get("cache_read_tokens") or 0) + int(r.get("cache_write_tokens") or 0) for r in rs]
                out[agent][task][mode] = {
                    "n": n,
                    "tokens": median(tokens(r) for r in rs),
                    "uncached_tokens": median(uncached),
                    "cache_tokens": median(cache),
                    "usd": median(float(r.get("usd") or 0) for r in rs),
                    "wall_s": median(float(r.get("wall_s") or 0) for r in rs),
                    "success": sum(1 for r in rs if r.get("success") in (1, True)),
                    "delegations": None if any(d is None for d in deleg) else median(deleg),
                }
    return out


def render(rows: list[dict]) -> str:
    if not rows:
        return "no bench rows"
    s = summarise(rows)
    lines = []
    hdr = (f"{'agent':<10} {'task':<18} {'base u+o':>9} {'hearth u+o':>10} {'Δu+o':>6} "
           f"{'base cache':>10} {'hearth cache':>12} {'base $':>8} {'hearth $':>9} {'Δ$':>6} {'ok b/h':>8} {'deleg':>5}")
    lines += [hdr, "─" * len(hdr)]
    for agent in sorted(s):
        tb = th = cb = ch = ub = uh = 0.0
        okb = okh = nb = nh = 0
        for task in sorted(s[agent]):
            b = s[agent][task].get("baseline")
            h = s[agent][task].get("hearth")
            if b:
                okb += b["success"]; nb += b["n"]
            if h:
                okh += h["success"]; nh += h["n"]
            if b and h:
                tb += b["uncached_tokens"]; th += h["uncached_tokens"]
                cb += b["cache_tokens"]; ch += h["cache_tokens"]
                ub += b["usd"]; uh += h["usd"]
            d = h["delegations"] if h else None
            okbh = f"{b['success']}/{b['n']}:{h['success']}/{h['n']}" if b and h else "—"
            lines.append(
                f"{agent:<10} {task:<18} "
                f"{_fmt_tok(b['uncached_tokens']) if b else '—':>9} {_fmt_tok(h['uncached_tokens']) if h else '—':>10} "
                f"{_pct(b['uncached_tokens'], h['uncached_tokens']) if b and h else '—':>6} "
                f"{_fmt_tok(b['cache_tokens']) if b else '—':>10} {_fmt_tok(h['cache_tokens']) if h else '—':>12} "
                f"{'$%.4f' % b['usd'] if b else '—':>8} {'$%.4f' % h['usd'] if h else '—':>9} "
                f"{_pct(b['usd'], h['usd']) if b and h else '—':>6} "
                f"{okbh:>8} {'?' if d is None else d:>5}")
        lines.append(
            f"{agent:<10} {'TOTAL (paired)':<18} {_fmt_tok(tb):>9} {_fmt_tok(th):>10} {_pct(tb, th):>6} "
            f"{_fmt_tok(cb):>10} {_fmt_tok(ch):>12} "
            f"{'$%.4f' % ub:>8} {'$%.4f' % uh:>9} {_pct(ub, uh):>6} {okb}/{nb} vs {okh}/{nh}")
        lines.append("")
    lines.append("u+o = median uncached frontier input + output tokens; cache = median cache read + write tokens; "
                 "per-task values are medians across repeats; Δ = change with Hearth vs baseline")
    return "\n".join(lines)


def load_rows(group: str | None = None, use_api: bool = False, results_dir: Path = RESULTS) -> tuple[str | None, list[dict]]:
    if not use_api:
        files = sorted(results_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if group:
            files = [f for f in files if f.stem == group]
        for f in files:
            data = json.loads(f.read_text())
            return data.get("run_group") or f.stem, data.get("rows") or []
        if not group:
            return None, []
    try:
        r = httpx.get(f"{config.API_URL.rstrip('/')}/v1/bench", params={"run_group": group} if group else None, timeout=10)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        print(f"could not read {config.API_URL}/v1/bench: {type(e).__name__}", file=sys.stderr)
        return group, []
    rows = data if isinstance(data, list) else data.get("runs") or []
    return (data.get("run_group") if isinstance(data, dict) else group), rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.report")
    ap.add_argument("--group", default=None)
    ap.add_argument("--api", action="store_true", help="read rows from the Hearth API")
    args = ap.parse_args(argv)
    group, rows = load_rows(args.group, args.api)
    if not rows:
        print("no bench results found (run `python -m bench.run` first)")
        return 1
    print(f"run group: {group}  ({len(rows)} runs)\n")
    print(render(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
