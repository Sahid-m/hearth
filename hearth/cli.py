"""`hearth` command line: init (wire agents), gateway-env (REPLACE path), status."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from hearth.common import config


def _cmd_init(args: argparse.Namespace) -> int:
    from hearth.init.agents import InitError, run

    try:
        report = run(args.agent, Path(args.project), uninstall=args.uninstall, dry_run=args.dry_run)
    except InitError as e:
        print(f"hearth init: {e}", file=sys.stderr)
        return 1
    print(report)
    if not args.dry_run and not args.uninstall:
        print("\nDone. Restart the agent so it picks up the hearth MCP server; open the SSH tunnel first "
              "(infra/brunel/tunnel.sh). Check with `hearth status`.")
    return 0


def _cmd_gateway_env(args: argparse.Namespace) -> int:
    gw = config.GATEWAY_URL.rstrip("/")
    if args.off:
        print("unset ANTHROPIC_BASE_URL")
        return 0
    print(f"""# Hearth REPLACE path: send the agent's model calls through the Hearth gateway (needs the SSH tunnel on {config.GATEWAY_PORT}).
# Usage: eval "$(hearth gateway-env)"   undo: eval "$(hearth gateway-env --off)"
export ANTHROPIC_BASE_URL={gw}
# Claude Code picks up ANTHROPIC_BASE_URL directly.
# OpenCode: in opencode.json set "provider": {{"anthropic": {{"options": {{"baseURL": "{gw}/v1"}}}}}}
# Codex (stretch): in ~/.codex/config.toml add [model_providers.hearth] base_url = "{gw}/v1", wire_api = "responses",
#   then run codex with -c model_provider=hearth""")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from hearth.mcp import tools

    text = asyncio.run(tools.status())
    print(text)
    return 1 if ": DOWN" in text.splitlines()[0] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hearth", description="Helper agents on your own GPUs for Claude Code, Codex and OpenCode.")
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser("init", help="register the hearth MCP server and write the delegation policy block")
    i.add_argument("agent", choices=["claude", "codex", "opencode", "all"])
    i.add_argument("--project", default=".", help="project dir for CLAUDE.md / AGENTS.md / opencode.json (default: .)")
    i.add_argument("--uninstall", action="store_true", help="remove everything hearth init added")
    i.add_argument("--dry-run", action="store_true", help="show what would change without touching anything")
    i.set_defaults(func=_cmd_init)

    g = sub.add_parser("gateway-env", help="print shell exports for the REPLACE path (gateway)")
    g.add_argument("--off", action="store_true", help="print the unset line instead")
    g.set_defaults(func=_cmd_gateway_env)

    s = sub.add_parser("status", help="helper health and today's savings")
    s.set_defaults(func=_cmd_status)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
