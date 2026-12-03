"""Tests for the Open-Meteo extract.

Weather is enrichment, so its failure mode matters more than its happy path: a
silent empty frame would ship nulls as if the sky had no temperature. These
cover the retry, the archive/forecast split, and the clipping that keeps the
trailing window from bleeding past the requested days.
"""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import polars as pl
import pytest

from aqetl import config, openmeteo, schema

CITY = config.CITIES[0]


def _payload(stamps: list[str], **over) -> dict:
    hourly = {
        "time": stamps,
        "temperature_2m": [25.0] * len(stamps),
        "relative_humidity_2m": [60.0] * len(stamps),
        "wind_speed_10m": [2.0] * len(stamps),
        "precipitation": [0.0] * len(stamps),
    }
    hourly.update(over)
    return {"hourly": hourly}


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_converts_local_wall_clock_to_utc():
    """Open-Meteo sends ICT local strings; the store is UTC."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["params"] = dict(request.url.params)
        return httpx.Response(
            200, json=_payload(["2026-03-01T00:00", "2026-03-01T01:00"])
        )

    with _client(handler) as client:
        frame = openmeteo._fetch(
            client, CITY, date(2026, 3, 1), date(2026, 3, 1), archive=True
        )
    # 00:00 ICT is 17:00 UTC the previous day.
    assert frame["hour_utc"][0].hour == 17
    assert frame["city"].unique().to_list() == [CITY.key]
    assert seen["params"]["timezone"] == openmeteo.TIMEZONE


def test_archive_branch_sends_explicit_dates_and_forecast_sends_past_days():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        return httpx.Response(200, json=_payload(["2026-03-01T00:00"]))

    with _client(handler) as client:
        openmeteo._fetch(client, CITY, date(2026, 3, 1), date(2026, 3, 2), archive=True)
        openmeteo._fetch(client, CITY, date(2026, 3, 1), date(2026, 3, 2), archive=False)

    archive, forecast = calls
    assert archive["start_date"] == "2026-03-01"
    assert archive["end_date"] == "2026-03-02"
    # past_days is mutually exclusive with the date range (HTTP 400).
    assert "start_date" not in forecast
    assert "past_days" in forecast


def test_a_missing_variable_leaves_nulls_rather_than_shortening_the_frame():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = _payload(["2026-03-01T00:00", "2026-03-01T01:00"])
        del payload["hourly"]["precipitation"]
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        frame = openmeteo._fetch(
            client, CITY, date(2026, 3, 1), date(2026, 3, 1), archive=True
        )
    assert frame.height == 2
    assert frame["precipitation"].null_count() == 2
    assert frame.schema == schema.WEATHER_SCHEMA


def test_retry_recovers_from_a_transport_error():
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectTimeout("handshake timed out")
        return httpx.Response(200, json=_payload(["2026-03-01T00:00"]))

    with _client(handler) as client:
        response = openmeteo._get_with_retry(client, openmeteo.ARCHIVE_URL, {})
    assert response.status_code == 200
    assert attempts["n"] == 3


def test_retry_gives_up_after_the_attempt_budget(monkeypatch):
    monkeypatch.setattr(openmeteo, "sleep", lambda _s: None)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    with _client(handler) as client, pytest.raises(httpx.ConnectError):
        openmeteo._get_with_retry(client, openmeteo.ARCHIVE_URL, {})


def test_clip_trims_to_the_requested_window():
    stamps = [f"2026-03-0{d}T{h:02d}:00" for d in (1, 2, 3) for h in (0, 12)]
    with _client(lambda request: httpx.Response(200, json=_payload(stamps))) as client:
        frame = openmeteo._fetch(
            client, CITY, date(2026, 3, 1), date(2026, 3, 3), archive=True
        )
    clipped = openmeteo._clip(frame, date(2026, 3, 2), date(2026, 3, 2))
    # 2026-03-02 in ICT covers 2026-03-01T17:00Z .. 2026-03-02T17:00Z.
    assert clipped.height == 2
    assert all(stamp.day in (1, 2) for stamp in clipped["hour_utc"].to_list())


def test_city_with_no_frames_returns_typed_empty(monkeypatch):
    """A start/end entirely in the future matches neither branch."""
    monkeypatch.setattr(
        openmeteo, "fetch_city", openmeteo.fetch_city
    )  # keep the real function
    far = date.today() + timedelta(days=30)
    frame = openmeteo.fetch_city(
        _client(lambda request: httpx.Response(200, json=_payload([]))),
        CITY,
        far,
        far,
    )
    assert frame.is_empty()
    assert frame.schema == schema.WEATHER_SCHEMA


def test_fetch_all_is_empty_without_cities():
    frame = openmeteo.fetch_all(date(2026, 3, 1), date(2026, 3, 2), cities=())
    assert frame.is_empty()
    assert isinstance(frame, pl.DataFrame)
