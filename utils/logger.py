
import logging
import sys
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | "
    "%(name)s | %(message)s"
)

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT)

    # Console handler: stderr is essential for MCP stdio.
    # Use the original process stderr so MCP stdio transport can reserve stdout exclusively for JSON-RPC.
    console_stream = getattr(sys, "__stderr__", None) or sys.stderr
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setFormatter(formatter)

    # Persistent log file.
    file_handler = logging.FileHandler(
        LOG_DIR / "shopmate.log",
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
