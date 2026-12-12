import logging
import os
import signal

import uvicorn

from hearth.common import config

from .app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # tmux kill-session sends SIGHUP: turn it into a clean shutdown so a running trainer gets to checkpoint.
    signal.signal(signal.SIGHUP, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    uvicorn.run(create_app(), host=config.HOST, port=config.ENGINE_PORT, log_level="info")


if __name__ == "__main__":
    main()
