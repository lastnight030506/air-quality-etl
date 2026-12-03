"""Structured logging.

The pipeline runs unattended twice a day on a GitHub runner, so its log is the
only record of what happened. `print` gave us prose; a stage name, a row count
and a failure reason are all queryable when they are fields.

Two formats, one call site:

* human (default) - a short aligned line, so a local run stays readable.
* json (`AQETL_LOG_JSON=1`) - one JSON object per line, for the runner log and
  anything that greps a field rather than a phrase.

Records carry a `stage` when the caller sets one, which is the field the old
`print(f"{stage:<12} {detail}")` line half-encoded in its padding.

Diagnostic commands (`probe`, `discover`) still print their report to stdout:
that text is the product of the command, not a log line, and wrapping it in
JSON would break the `ST|`/`LOC|` rows a reader pipes into other tools.
"""

from __future__ import annotations

import json
import logging
import os
import sys

ROOT = "aqetl"
_ENV_JSON = "AQETL_LOG_JSON"
_ENV_LEVEL = "AQETL_LOG_LEVEL"

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


def _wants_json() -> bool:
    return os.environ.get(_ENV_JSON, "").strip().lower() in {"1", "true", "yes", "on"}


class _HumanFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        stage = getattr(record, "stage", "")
        prefix = f"{stage:<12}" if stage else ""
        text = f"{prefix}{record.getMessage()}"
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            text = f"{text}\n{record.exc_text}"
        return text


class JsonFormatter(logging.Formatter):
    """One JSON object per line: level, stage, message and any extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        stage = getattr(record, "stage", None)
        if stage:
            payload["stage"] = stage
        # Anything passed via `extra=` rides along, which is what makes a row
        # count or a failure reason machine-readable instead of prose.
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload.setdefault(key, value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup(level: str | None = None, *, stream=None) -> None:
    """Install the handler once. Safe to call from every entry point."""
    logger = logging.getLogger(ROOT)
    resolved = (level or os.environ.get(_ENV_LEVEL) or "INFO").upper()
    logger.setLevel(getattr(logging, resolved, logging.INFO))
    # A re-import or a second `main()` call must not double every line.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if _wants_json() else _HumanFormatter())
    logger.addHandler(handler)
    # The root logger would print the same record again in some hosts.
    logger.propagate = False


def get(name: str = "") -> logging.Logger:
    return logging.getLogger(f"{ROOT}.{name}" if name else ROOT)
