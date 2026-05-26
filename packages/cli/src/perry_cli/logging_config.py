"""Logging setup for the CLI."""

import logging

DEFAULT_LOG_FILE = "agent.log"


def setup_logging(level: str = "INFO", log_file: str = DEFAULT_LOG_FILE) -> None:
    """Configure file-only logging; terminal stays clean for the UI."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=log_file,
        filemode="a",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google").setLevel(logging.WARNING)

    console = logging.StreamHandler()
    console.setLevel(logging.CRITICAL)
    logging.getLogger("").addHandler(console)
