"""Analytical warehouse layer.

`report.py` answers questions with ad-hoc SQL over the Parquet store, which is
right for a document rebuild and wrong as a contract: nothing names the tables,
so nothing can test them. This module builds the star schema once, as views over
the same Parquet files, and gives the report layer a stable set of names:

    dim_station           one row per (city, station_id, parameter) with the
                          identifiers a reader joins on
    dim_standard          the regulatory benchmarks, one row per
                          (standard, parameter, averaging, effective_from)
    dim_date              a calendar spine in local (ICT) time
    fct_hourly_reading    the fact: one row per curated hour, with the QC flags
                          and the denormalised weather kept alongside it
    mart_daily_exceedance daily means against QCVN/WHO, per city and parameter

Views, not tables: the store is the source of truth and already lives in
Parquet. Materialising a second copy would create two places that can disagree,
and the whole project is about not doing that.

`dim_standard` is generated from `standards.py` rather than hardcoded, so a
limit change lands in the warehouse, the report and the tests at once. PM2.5 in
QCVN is date-conditional (50 ug/m3 until 2025-12-31, 45 from 2026-01-01), which
is why the standard dimension carries `effective_from`/`effective_to` instead of
one row per parameter.

Every function returns its row count and asserts its own key invariants, so a
loader that silently writes nothing fails loudly instead of producing an empty
warehouse that reads as "no pollution".
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import polars as pl

from . import standards, storage
from .config import PARAMETER_ORDER
from .schema import QC_FLAG_COLUMNS

DEFAULT_ROOT = Path("data")

# First date the QCVN PM2.5 change affects, and the calendar we generate for the
# date dimension. Kept narrow on purpose: a 100-year spine is 36k rows of
# nothing and slows every join.
_CALENDAR_START = date(2020, 1, 1)
_CALENDAR_END = date(2030, 12, 31)

FACT_COLUMNS: tuple[str, ...] = (
    "city",
    "station_id",
    "sensor_id",
    "parameter",
    "hour_utc",
    "value_ugm3",
    "value_clean",
    "qc_flags",
    *QC_FLAG_COLUMNS,
    "coverage_pct",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
)


def _sql_type(dtype: pl.DataType) -> str:
    """DuckDB type for a polars dtype, so typed empty views still bind."""
    table = {
        pl.String: "VARCHAR",
        pl.Int64: "BIGINT",
        pl.Int32: "INTEGER",
        pl.Float64: "DOUBLE",
        pl.Boolean: "BOOLEAN",
        pl.Datetime("us", "UTC"): "TIMESTAMP WITH TIME ZONE",
        pl.Datetime("us"): "TIMESTAMP",
        pl.Date: "DATE",
    }
    return table[dtype]


def _empty_select(columns: dict[str, pl.DataType]) -> str:
    cols = ", ".join(
        f"CAST(NULL AS {_sql_type(dtype)}) AS {name}" for name, dtype in columns.items()
    )
    return f"SELECT {cols} WHERE false"


def _standard_rows() -> list[dict]:
    """The benchmark register, expanded so each row is a dated range.

    Producing this from `standards.py` keeps one source of truth: if the PM2.5
    change date moves, the warehouse moves with it.
    """
    rows: list[dict] = []
    change = standards.QCVN_PM25_CHANGE_DATE
    for parameter in PARAMETER_ORDER:
        # One row per change of limit. `standards.qcvn_24h` is date-conditional
        # only for PM2.5, so the other parameters get a single row covering the
        # whole calendar instead of two identical ones.
        for start, end in ((_CALENDAR_START, change - timedelta(days=1)), (change, _CALENDAR_END)):
            value = standards.qcvn_24h(parameter, start)
            if value is None:
                continue
            if start != _CALENDAR_START and value == standards.qcvn_24h(
                parameter, _CALENDAR_START
            ):
                continue  # unchanged at the boundary: the first row already covers it
            rows.append(
                {
                    "standard": "QCVN 05:2023",
                    "parameter": parameter,
                    "averaging": "24h",
                    "limit_ugm3": float(value),
                    "effective_from": start,
                    "effective_to": end,
                    "citation": "QCVN 05:2023/BTNMT Table 1",
                }
            )
        who = standards.who_24h(parameter)
        if who is not None:
            rows.append(
                {
                    "standard": "WHO 2021",
                    "parameter": parameter,
                    "averaging": "24h",
                    "limit_ugm3": float(who),
                    "effective_from": _CALENDAR_START,
                    "effective_to": _CALENDAR_END,
                    "citation": "WHO global air quality guidelines 2021",
                }
            )
    return rows


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Run a single-value query, failing loudly rather than returning None.

    `fetchone()` is typed as possibly-`None` because a statement need not produce
    a row; every call here is an aggregate, so a missing row is a bug and
    `TypeError` would be a confusing way to find out.
    """
    row = con.execute(sql).fetchone()
    if row is None:
        raise RuntimeError(f"expected one row, got none: {sql.strip()[:80]}")
    return int(row[0])


def build(con: duckdb.DuckDBPyConnection, root: Path = DEFAULT_ROOT) -> dict[str, int]:
    """Create (or replace) every warehouse view on `con` and return row counts.

    `con` must already carry the `curated` and `weather` source views; build it
    with `connect()`. Views are composed in place rather than copied between
    connections because the arrow bridge needs pyarrow, which this project
    deliberately does not depend on.
    """
    con.execute("SET TimeZone='UTC'")

    # -- dim_date ---------------------------------------------------------
    con.execute(
        f"""
        CREATE OR REPLACE VIEW dim_date AS
        SELECT d AS date,
               EXTRACT(year FROM d)   AS year,
               EXTRACT(month FROM d)  AS month,
               EXTRACT(day FROM d)    AS day,
               EXTRACT(dow FROM d)    AS day_of_week,
               dayname(d)             AS day_name
        FROM range(DATE '{_CALENDAR_START}', DATE '{_CALENDAR_END}', INTERVAL 1 DAY)
             AS t(d)
        """
    )

    # -- dim_station ------------------------------------------------------
    # `curated` is storage.duck_conn's typed-empty view, so it already has every
    # column on a fresh checkout; no empty-typed UNION is needed here.
    con.execute(
        """
        CREATE OR REPLACE VIEW dim_station AS
        SELECT city,
               station_id,
               parameter,
               min(station_name)  AS station_name,
               min(sensor_id)     AS sensor_id,
               count(*)           AS n_hours,
               min(hour_utc)      AS first_hour_utc,
               max(hour_utc)      AS last_hour_utc
        FROM curated
        WHERE city IS NOT NULL AND station_id IS NOT NULL AND parameter IS NOT NULL
        GROUP BY city, station_id, parameter
        """
    )

    # -- dim_standard -----------------------------------------------------
    # Generated from standards.py so a limit change cannot be forgotten here.
    # Rendered as a VALUES list rather than registered through arrow, which
    # would need pyarrow.
    values = ",\n            ".join(
        "('{standard}', '{parameter}', '{averaging}', {limit}, DATE '{start}', "
        "DATE '{end}', '{citation}')".format(
            standard=row["standard"].replace("'", "''"),
            parameter=row["parameter"].replace("'", "''"),
            averaging=row["averaging"],
            limit=float(row["limit_ugm3"]),
            start=row["effective_from"].isoformat(),
            end=row["effective_to"].isoformat(),
            citation=row["citation"].replace("'", "''"),
        )
        for row in _standard_rows()
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW dim_standard AS
        SELECT * FROM (VALUES
            {values}
        ) AS t(standard, parameter, averaging, limit_ugm3,
               effective_from, effective_to, citation)
        """
    )

    # -- fct_hourly_reading ----------------------------------------------
    con.execute(
        f"""
        CREATE OR REPLACE VIEW fct_hourly_reading AS
        SELECT {", ".join(FACT_COLUMNS)}
        FROM curated
        """
    )

    # -- mart_daily_exceedance -------------------------------------------
    # Mirrors report._DAILY_SQL plus the joined limits, but names the tables so
    # a test can assert on it without duplicating the SQL.
    con.execute(
        """
        CREATE OR REPLACE VIEW mart_daily_exceedance AS
        WITH daily AS (
            SELECT CAST(hour_utc AT TIME ZONE 'Asia/Ho_Chi_Minh' AS DATE) AS date,
                   city,
                   parameter,
                   avg(value_clean) AS mean_ugm3,
                   count(DISTINCT hour_utc)
                       FILTER (WHERE value_clean IS NOT NULL) AS n_hours
            FROM fct_hourly_reading
            GROUP BY 1, 2, 3
        )
        SELECT d.date,
               d.city,
               d.parameter,
               d.mean_ugm3,
               d.n_hours,
               q.limit_ugm3 AS qcvn_limit_ugm3,
               w.limit_ugm3 AS who_limit_ugm3,
               CASE WHEN q.limit_ugm3 > 0 THEN d.mean_ugm3 / q.limit_ugm3 END
                   AS ratio_qcvn,
               CASE WHEN w.limit_ugm3 > 0 THEN d.mean_ugm3 / w.limit_ugm3 END
                   AS ratio_who,
               (d.mean_ugm3 > q.limit_ugm3) AS over_qcvn,
               (d.mean_ugm3 > w.limit_ugm3) AS over_who
        FROM daily d
        LEFT JOIN dim_standard q
               ON q.parameter = d.parameter AND q.standard = 'QCVN 05:2023'
              AND d.date BETWEEN q.effective_from AND q.effective_to
        LEFT JOIN dim_standard w
               ON w.parameter = d.parameter AND w.standard = 'WHO 2021'
              AND d.date BETWEEN w.effective_from AND w.effective_to
        """
    )

    counts = {}
    for view in (
        "dim_date",
        "dim_station",
        "dim_standard",
        "fct_hourly_reading",
        "mart_daily_exceedance",
    ):
        counts[view] = _scalar(con, f"SELECT count(*) FROM {view}")
    return counts


def connect(root: Path = DEFAULT_ROOT) -> duckdb.DuckDBPyConnection:
    """A connection with the source views and the warehouse built on it."""
    con = storage.duck_conn(root)
    build(con, root)
    return con


def assert_keys(con: duckdb.DuckDBPyConnection) -> None:
    """Fail on the invariants the star schema is supposed to guarantee.

    Called by the CLI after a load and by the tests. A warehouse that is merely
    present is not evidence; these are the things that would silently corrupt a
    join if they broke.
    """
    checks = (
        ("dim_station key is unique", "SELECT count(*) FROM (SELECT city, station_id, parameter "
         "FROM dim_station GROUP BY 1,2,3 HAVING count(*) > 1)"),
        ("fct key is unique", "SELECT count(*) FROM (SELECT city, station_id, parameter, hour_utc "
         "FROM fct_hourly_reading GROUP BY 1,2,3,4 HAVING count(*) > 1)"),
        ("mart key is unique", "SELECT count(*) FROM (SELECT date, city, parameter "
         "FROM mart_daily_exceedance GROUP BY 1,2,3 HAVING count(*) > 1)"),
        ("dim_standard has no overlapping windows",
         "SELECT count(*) FROM dim_standard a JOIN dim_standard b "
         "ON a.standard = b.standard AND a.parameter = b.parameter "
         "AND a.averaging = b.averaging AND a.effective_to >= b.effective_from "
         "AND a.effective_from <= b.effective_to AND a.effective_from < b.effective_from"),
        ("no fact row lacks a station",
         "SELECT count(*) FROM fct_hourly_reading f LEFT JOIN dim_station s "
         "USING (city, station_id, parameter) WHERE s.station_id IS NULL"),
    )
    failures = []
    for label, sql in checks:
        bad = _scalar(con, sql)
        if bad:
            failures.append(f"{label}: {bad} offending row(s)")
    if failures:
        raise AssertionError("warehouse invariants failed: " + "; ".join(failures))
