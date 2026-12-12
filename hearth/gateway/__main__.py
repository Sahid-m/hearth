import logging

import uvicorn

from hearth.common import config

from .app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host=config.HOST, port=config.GATEWAY_PORT, log_level="info")


if __name__ == "__main__":
    main()
