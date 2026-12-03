"""End-to-end tests for the `run` command.

The other suites test stages in isolation. This one drives `cli._run`, which is
where a stage that works alone can still be wired up wrong: the order of the
writes, the counts that reach the manifest, and the failure paths that must stop
before anything is committed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl
import pytest

from aqetl import cli, openaq, raw, schema, storage, warehouse

START = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
HOURS = 48

LOCATION = {
    "id": 5,
    "name": "Test Station",
    "isMobile": False,
    "datetimeLast": {"utc": "2026-11-02T00:00:00Z"},
    "coordinates": {"latitude": 21.0, "longitude": 105.8},
    "sensors": [{"id": 900, "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"}}],
}


def _hours(values: list[float]) -> dict:
    results = []
    for i, value in enumerate(values):
        end = START + timedelta(hours=i + 1)
        results.append(
            {
                "value": value,
                "parameter": {"name": "pm25", "units": "µg/m³"},
                "period": {
                    "datetimeFrom": {
                        "utc": (end - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    },
                    "datetimeTo": {"utc": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
                },
                "coverage": {"percentComplete": 100.0},
            }
        )
    return {"meta": {"found": len(results)}, "results": results}


def _patch(monkeypatch, values: list[float], weather: pl.DataFrame | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/locations"):
            return httpx.Response(200, json={"meta": {"found": 1}, "results": [LOCATION]})
        if "/sensors/900/hours" in request.url.path:
            return httpx.Response(200, json=_hours(values))
        return httpx.Response(404, json={})

    monkeypatch.setenv("OPENAQ_API_KEY", "test-key")
    real_client = httpx.Client

    def patched(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(openaq.httpx, "Client", patched)

    from aqetl import openmeteo

    def fake_weather(*_args, **kwargs):
        if weather is None:
            raise RuntimeError("met host down")
        return weather

    monkeypatch.setattr(openmeteo, "fetch_all", fake_weather)


def _window(tmp_path: Path, monkeypatch) -> None:
    """Point every module-level path at tmp_path so nothing touches the repo."""
    root = tmp_path / "data"
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "CHART", tmp_path / "charts" / "aq.png")
    monkeypatch.setattr(storage, "DEFAULT_ROOT", root)
    monkeypatch.setattr(pl, "String", pl.String)


def _args(tmp_path: Path, **over):
    base = {
        "since": START.date(),
        "until": (START + timedelta(days=2)).date(),
        "cities": None,
        "dry_run": False,
        "raw_dir": str(tmp_path / "raw"),
    }
    base.update(over)
    return type("Args", (), base)()


def test_run_lands_raw_and_writes_a_manifest(tmp_path, monkeypatch):
    _window(tmp_path, monkeypatch)
    values = [10.0 + (i % 4) for i in range(HOURS)]
    values[5:11] = [42.0] * 6  # a stuck run, so qc_counts is not all zero
    _patch(monkeypatch, values)

    args = _args(tmp_path)
    args.cities = None
    from aqetl.config import CITIES

    args.cities = (CITIES[0],)
    assert cli._run(args) == 0

    landings = raw.runs(tmp_path / "raw")
    assert len(landings) == 1
    manifest = raw.read_manifest(landings[0])

    # The counts must describe what actually happened, in pipeline order.
    assert manifest["row_counts"]["extracted_rows"] == HOURS
    assert manifest["row_counts"]["curated_rows"] == HOURS
    assert manifest["qc_counts"]["qc_stuck"] > 0
    # Weather fails in this fixture: the run must record that, not hide it.
    assert manifest["weather"]["status"] == "unavailable"
    assert manifest["window"] == {"since": "2026-11-01", "until": "2026-11-03"}

    # The raw frame is the extract, byte-preserved through Parquet.
    landed = pl.read_parquet(landings[0] / raw.EXTRACT_NAME)
    assert landed.height == HOURS

    # And the warehouse is queryable over the curated store.
    con = warehouse.connect(tmp_path / "data")
    try:
        warehouse.assert_keys(con)
        assert con.execute("SELECT count(*) FROM dim_station").fetchone()[0] == 1
    finally:
        con.close()


def test_manifest_weather_status_is_ok_when_weather_arrives(tmp_path, monkeypatch):
    _window(tmp_path, monkeypatch)
    _patch(monkeypatch, [12.0] * HOURS)
    weather = pl.DataFrame(
        {
            "city": ["hanoi"] * HOURS,
            "hour_utc": [START + timedelta(hours=i) for i in range(HOURS)],
            "temperature_2m": [25.0] * HOURS,
            "relative_humidity_2m": [60.0] * HOURS,
            "wind_speed_10m": [2.0] * HOURS,
            "precipitation": [0.0] * HOURS,
        },
        schema=schema.WEATHER_SCHEMA,
    )
    # Re-patch after _patch installed the failing stub.
    from aqetl import openmeteo

    monkeypatch.setattr(openmeteo, "fetch_all", lambda *a, **k: weather)
    from aqetl.config import CITIES

    args = _args(tmp_path)
    args.cities = (CITIES[0],)
    assert cli._run(args) == 0

    manifest = raw.read_manifest(raw.runs(tmp_path / "raw")[0])
    assert manifest["weather"]["status"] == "ok"
    assert manifest["weather"]["rows"] == HOURS
    assert raw.WEATHER_NAME in manifest["files"]


def test_empty_extract_writes_nothing_and_exits_one(tmp_path, monkeypatch):
    """A zero-row extract must not leave a manifest claiming a healthy run."""
    _window(tmp_path, monkeypatch)
    _patch(monkeypatch, [])
    from aqetl.config import CITIES

    args = _args(tmp_path)
    args.cities = (CITIES[0],)
    assert cli._run(args) == 1
    assert raw.runs(tmp_path / "raw") == []
    assert not (tmp_path / "data" / "curated").exists()


def test_dry_run_persists_neither_raw_nor_curated(tmp_path, monkeypatch):
    _window(tmp_path, monkeypatch)
    _patch(monkeypatch, [9.0] * HOURS)
    from aqetl.config import CITIES

    args = _args(tmp_path, dry_run=True)
    args.cities = (CITIES[0],)
    assert cli._run(args) == 0
    assert raw.runs(tmp_path / "raw") == []
    assert not (tmp_path / "data" / "curated").exists()


def test_rerun_refuses_to_overwrite_the_same_raw_run(tmp_path, monkeypatch):
    """A real run id is clock-derived; a fixed one must not silently merge."""
    _window(tmp_path, monkeypatch)
    _patch(monkeypatch, [9.0] * HOURS)
    from aqetl.config import CITIES

    (tmp_path / "raw" / "run=fixed").mkdir(parents=True)
    monkeypatch.setattr(raw, "run_id", lambda now=None: "fixed")
    args = _args(tmp_path)
    args.cities = (CITIES[0],)
    with pytest.raises(FileExistsError):
        cli._run(args)


# ---------------------------------------------------------------------------
# Argument parsing and dispatch
#
# These are pure functions, so they get real tests: a bad `--cities` value or an
# inverted window is the difference between a clear error and a confusing
# failure twenty minutes into a scheduled run.
# ---------------------------------------------------------------------------
def test_parse_date_rejects_a_non_iso_value():
    with pytest.raises(Exception) as excinfo:
        cli._parse_date("01/11/2026")
    assert "YYYY-MM-DD" in str(excinfo.value)


def test_parse_date_accepts_iso():
    from datetime import date

    assert cli._parse_date("2026-11-01") == date(2026, 11, 1)


def test_cities_rejects_an_unknown_key():
    with pytest.raises(Exception) as excinfo:
        cli._cities("hanoi,atlantis")
    message = str(excinfo.value)
    assert "atlantis" in message
    # The error names the valid choices rather than only rejecting.
    assert "hanoi" in message


def test_cities_accepts_a_known_subset():
    from aqetl.config import CITIES

    assert cli._cities("hanoi") == (CITIES[0],)


def test_main_rejects_an_inverted_window(monkeypatch):
    """`--since` after `--until` must fail before spending any API calls."""
    called = {"run": False}
    monkeypatch.setattr(cli, "_run", lambda args: called.update(run=True) or 0)
    code = cli.main(["run", "--since", "2026-03-02", "--until", "2026-03-01"])
    assert code == 1
    assert called["run"] is False


def test_main_dispatches_run(monkeypatch):
    monkeypatch.setattr(cli, "_run", lambda args: 0)
    assert cli.main(["run", "--since", "2026-03-01", "--until", "2026-03-01"]) == 0


def test_main_dispatches_report(monkeypatch):
    monkeypatch.setattr(cli, "_report", lambda: 0)
    assert cli.main(["report"]) == 0


def test_main_turns_an_exception_into_exit_one(monkeypatch):
    """The workflow wants a legible one-line failure, not a traceback."""

    def boom(_args):
        raise RuntimeError("api exploded")

    monkeypatch.setattr(cli, "_run", boom)
    assert cli.main(["run", "--since", "2026-03-01", "--until", "2026-03-01"]) == 1


def test_parser_keeps_the_diagnostic_subcommands():
    """`probe`/`discover` are documented entry points; do not drop them."""
    parser = cli.build_parser()
    for command in ("run", "report", "probe", "discover"):
        assert command in parser._subparsers._group_actions[0].choices
