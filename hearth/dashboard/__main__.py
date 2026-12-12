import argparse

import uvicorn

from hearth.common import config

from .app import create_app


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m hearth.dashboard", description="Serve the Hearth dashboard.")
    ap.add_argument("--host", default=config.HOST)
    ap.add_argument("--port", type=int, default=config.DASHBOARD_PORT)
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
