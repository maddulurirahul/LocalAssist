"""Logging configuration for LocalAssist."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(log_level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure application logging.

    Logs go to both the console and an optional file. Calling this multiple
    times is safe: existing handlers are replaced to avoid duplicate lines.
    """
    logger = logging.getLogger("localassist")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "localassist") -> logging.Logger:
    """Return a named logger under the LocalAssist namespace."""
    if name == "localassist":
        return logging.getLogger("localassist")
    return logging.getLogger(f"localassist.{name}")
