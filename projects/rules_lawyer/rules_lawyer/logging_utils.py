"""Structured JSON-lines logging for Rules Lawyer."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class JsonLinesFormatter(logging.Formatter):
    """Formats every log record as one compact JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "structured", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(
    *,
    level: int = logging.INFO,
    log_file: Path | None = None,
    stream: Any = None,
) -> logging.Logger:
    """Configure the root `rules_lawyer` logger with JSON-lines formatting."""
    logger = logging.getLogger("rules_lawyer")
    logger.setLevel(level)
    logger.handlers.clear()
    formatter = JsonLinesFormatter()

    stream_handler = logging.StreamHandler(stream or sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Emit a structured JSON-lines log entry."""
    logger.info(message, extra={"structured": fields})
