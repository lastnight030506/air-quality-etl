"""Tests for structured logging.

The JSON mode exists so an unattended run's log can be parsed rather than read,
so these assert the shape a consumer depends on: one object per line, a `stage`
field, and `extra=` values promoted to top-level members.
"""

from __future__ import annotations

import io
import json

import pytest

from aqetl import log


@pytest.fixture(autouse=True)
def _clean_logger():
    """Keep handlers from leaking between tests (setup() swaps them by design)."""
    yield
    logger = log.get()
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.propagate = False


def _capture(monkeypatch, *, as_json: bool) -> io.StringIO:
    stream = io.StringIO()
    if as_json:
        monkeypatch.setenv("AQETL_LOG_JSON", "1")
    else:
        monkeypatch.delenv("AQETL_LOG_JSON", raising=False)
    log.setup(stream=stream)
    return stream


def test_json_mode_emits_one_object_per_line(monkeypatch):
    stream = _capture(monkeypatch, as_json=True)
    log.get().info("first", extra={"stage": "extract"})
    log.get().warning("second", extra={"stage": "load", "rows": 3})

    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 2
    first, second = (json.loads(line) for line in lines)
    assert first == {"level": "info", "logger": "aqetl", "message": "first",
                     "stage": "extract"}
    assert second["level"] == "warning"
    assert second["stage"] == "load"
    assert second["rows"] == 3


def test_human_mode_is_readable_and_keeps_the_stage(monkeypatch):
    stream = _capture(monkeypatch, as_json=False)
    log.get().info("42 rows", extra={"stage": "extract"})
    text = stream.getvalue().rstrip("\n")
    assert "42 rows" in text
    assert text.lstrip().startswith("extract")
    # Human mode must not be JSON.
    with pytest.raises(json.JSONDecodeError):
        json.loads(text)


def test_named_logger_keeps_the_aqetl_prefix(monkeypatch):
    stream = _capture(monkeypatch, as_json=True)
    log.get("openaq").info("city", extra={"stage": "extract", "city": "hanoi"})
    payload = json.loads(stream.getvalue())
    assert payload["logger"] == "aqetl.openaq"
    assert payload["city"] == "hanoi"


def test_setup_is_idempotent_and_does_not_duplicate_lines(monkeypatch):
    stream = _capture(monkeypatch, as_json=True)
    log.setup(stream=stream)
    log.setup(stream=stream)
    log.get().info("once", extra={"stage": "x"})
    assert stream.getvalue().count("once") == 1


def test_exception_info_is_serialised(monkeypatch):
    stream = _capture(monkeypatch, as_json=True)
    try:
        raise ValueError("boom")
    except ValueError:
        log.get().error("failed", extra={"stage": "run"}, exc_info=True)
    payload = json.loads(stream.getvalue())
    assert "ValueError: boom" in payload["exception"]


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_json_env_values_are_recognised(monkeypatch, value):
    monkeypatch.setenv("AQETL_LOG_JSON", value)
    stream = io.StringIO()
    log.setup(stream=stream)
    log.get().info("m", extra={"stage": "s"})
    json.loads(stream.getvalue())  # must not raise


def test_unset_env_means_human_mode(monkeypatch):
    monkeypatch.delenv("AQETL_LOG_JSON", raising=False)
    stream = io.StringIO()
    log.setup(stream=stream)
    log.get().info("m", extra={"stage": "s"})
    assert not stream.getvalue().lstrip().startswith("{")
