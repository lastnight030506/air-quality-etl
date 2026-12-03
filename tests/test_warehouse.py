"""Tests for the analytical warehouse.

The point of these is that the warehouse must agree with `report.py`, which is
the layer the published numbers actually come from. A schema that exists but
computes a different answer is worse than no schema: it looks authoritative.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from aqetl import report, schema, standards, storage, warehouse


def _hour(offset: int) -> datetime:
    return datetime(2026, 3, 1, tzinfo=UTC) + timedelta(hours=offset)


def _curated_rows(hours: int = 30, value: float = 80.0) -> pl.DataFrame:
    rows = [
        {
            "city": "hanoi",
            "station_id": 7,
            "station_name": "Hanoi Station",
            "sensor_id": 11,
            "parameter": "pm25",
            "hour_utc": _hour(i),
            "value_raw": value,
            "unit": "ug/m3",
            "unit_factor": 1.0,
            "value_ugm3": value,
            "coverage_pct": 100.0,
            "qc_negative": False,
            "qc_impossible": False,
            "qc_stuck": False,
            "qc_spike": False,
            "qc_missing": False,
            "qc_flags": 0,
            "value_clean": value,
            "temperature_2m": 25.0,
            "relative_humidity_2m": 60.0,
            "wind_speed_10m": 2.0,
            "precipitation": 0.0,
        }
        for i in range(hours)
    ]
    return pl.DataFrame(rows, schema=schema.CURATED_SCHEMA)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    storage.write_curated(_curated_rows(), root)
    return root


def test_dim_standard_reflects_the_pm25_change_date():
    """PM2.5 is 50 ug/m3 until 2025-12-31 and 45 from 2026-01-01."""
    rows = [row for row in warehouse._standard_rows() if row["parameter"] == "pm25"]
    qcvn = sorted(
        (row for row in rows if row["standard"] == "QCVN 05:2023"),
        key=lambda row: row["effective_from"],
    )
    assert len(qcvn) == 2
    older, newer = qcvn
    assert older["limit_ugm3"] == standards.QCVN_PM25_24H_BEFORE_2026
    assert older["effective_to"] < standards.QCVN_PM25_CHANGE_DATE
    assert newer["limit_ugm3"] == standards.QCVN_PM25_24H_FROM_2026
    assert newer["effective_from"] == standards.QCVN_PM25_CHANGE_DATE


def test_dim_standard_does_not_duplicate_unchanged_limits():
    """A parameter whose limit never changes gets one row, not two."""
    rows = [row for row in warehouse._standard_rows() if row["parameter"] == "pm10"]
    qcvn = [row for row in rows if row["standard"] == "QCVN 05:2023"]
    assert len(qcvn) == 1
    assert qcvn[0]["effective_from"] == warehouse._CALENDAR_START


def test_warehouse_builds_expected_views(store):
    con = warehouse.connect(store)
    try:
        counts = warehouse.build(con, store)
        assert counts["dim_station"] == 1
        assert counts["fct_hourly_reading"] == 30
        assert counts["dim_standard"] > 0
        assert counts["dim_date"] > 0
    finally:
        con.close()


def test_fact_preserves_every_curated_row(store):
    """Zero-loss: the warehouse is a view, so its count must equal the store's."""
    con = warehouse.connect(store)
    try:
        stored = storage.read_curated(store).height
        fact = con.execute("SELECT count(*) FROM fct_hourly_reading").fetchone()[0]
        assert fact == stored
    finally:
        con.close()


def test_keys_hold(store):
    con = warehouse.connect(store)
    try:
        warehouse.assert_keys(con)  # raises on any violation
    finally:
        con.close()


def test_mart_agrees_with_report_daily(store):
    """The warehouse must reproduce report.build_daily, not approximate it."""
    con = warehouse.connect(store)
    try:
        mine = pl.DataFrame(
            con.execute(
                "SELECT date, city, parameter, mean_ugm3, n_hours "
                "FROM mart_daily_exceedance"
            ).fetchall(),
            schema={
                "date": pl.Date,
                "city": pl.String,
                "parameter": pl.String,
                "mean_ugm3": pl.Float64,
                "n_hours": pl.Int64,
            },
            orient="row",
        )
        reference = report.build_daily(store, 400)
        assert mine.height == reference.height
        joined = mine.sort(["date", "city", "parameter"]).join(
            reference.sort(["date", "city", "parameter"]),
            on=["date", "city", "parameter"],
            how="inner",
            suffix=":ref",
        )
        assert joined.height == mine.height
        assert (joined["mean_ugm3"] - joined["mean_ugm3:ref"]).abs().max() < 1e-9
        assert joined["n_hours"].equals(joined["n_hours:ref"])
    finally:
        con.close()


def test_mart_joins_the_right_limit_across_the_pm25_change(store):
    """A 2026 date must compare against 45, not the pre-2026 50."""
    con = warehouse.connect(store)
    try:
        row = con.execute(
            "SELECT qcvn_limit_ugm3 FROM mart_daily_exceedance "
            "WHERE parameter = 'pm25' ORDER BY date LIMIT 1"
        ).fetchone()
        assert row is not None
        assert float(row[0]) == standards.QCVN_PM25_24H_FROM_2026
    finally:
        con.close()


def test_empty_store_yields_empty_typed_views(tmp_path):
    """A fresh checkout must not raise; the report still has to run."""
    root = tmp_path / "empty"
    con = warehouse.connect(root)
    try:
        counts = warehouse.build(con, root)
        assert counts["fct_hourly_reading"] == 0
        assert counts["dim_station"] == 0
        # dim_standard and dim_date are generated, so they are never empty.
        assert counts["dim_standard"] > 0
        warehouse.assert_keys(con)
    finally:
        con.close()


def test_assert_keys_catches_a_duplicated_fact(store):
    """Guard the guard: an invariant check that cannot fail proves nothing."""
    con = warehouse.connect(store)
    try:
        con.execute(
            "CREATE OR REPLACE VIEW fct_hourly_reading AS "
            "SELECT * FROM (SELECT * FROM curated UNION ALL SELECT * FROM curated)"
        )
        with pytest.raises(AssertionError, match="fct key is unique"):
            warehouse.assert_keys(con)
    finally:
        con.close()
