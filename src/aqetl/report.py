"""Reporting queries.

All aggregation happens in DuckDB over the Parquet store; this module only
supplies the date window and the benchmark limits, so a limit change never means
rewriting SQL. Every frame is rebuilt from disk, which is what lets `aqetl report`
refresh the README without touching the API.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import polars as pl

from . import standards, storage
from .config import PARAMETER_ORDER

DEFAULT_ROOT = Path("data")

# QCVN 05:2023 1.3.8 defines a 24-hour average over "one day and night", and the
# stations report in Vietnam time. Bucketing by the UTC date made every "day"
# run 07:00-07:00 ICT, so a 24 h mean was compared to a limit meant for a
# different 24 hours. `hour_utc` is TIMESTAMP WITH TIME ZONE, so one `AT TIME
# ZONE` converts it to the local wall clock and CAST to DATE yields the ICT day.
ICT = ZoneInfo("Asia/Ho_Chi_Minh")
_LOCAL_DATE = "CAST(hour_utc AT TIME ZONE 'Asia/Ho_Chi_Minh' AS DATE)"
_LOCAL_HOUR = "EXTRACT(hour FROM (hour_utc AT TIME ZONE 'Asia/Ho_Chi_Minh'))"

_DAILY_SQL = f"""
SELECT {_LOCAL_DATE} AS date,
       city,
       parameter,
       avg(value_clean) AS mean_ugm3,
       -- Distinct hours, not rows: several stations per city would otherwise
       -- report 58 "hours" in a 24-hour day and pass any coverage test.
       count(DISTINCT hour_utc) FILTER (WHERE value_clean IS NOT NULL) AS n_hours
FROM curated
WHERE hour_utc >= ? AND hour_utc < ?
GROUP BY 1, 2, 3
ORDER BY date, city, parameter
"""

# Anomaly rate is split into two numbers on purpose. A station that is offline
# has no readings to be suspicious of; calling that a 100% anomaly rate makes
# the whole metric useless, because coverage and data quality are different
# failures with different fixes. `anomaly_pct` is therefore bad readings as a
# share of hours actually RECEIVED, and `missing_pct` carries coverage.
_STATION_QC_SQL = """
SELECT city,
       station_id,
       coalesce(nullif(trim(min(station_name)), ''), 'station ' || cast(station_id AS VARCHAR))
           AS station_name,
       parameter,
       count(*) AS n_expected,
       count(*) FILTER (WHERE coalesce(qc_missing, false)) AS qc_missing,
       count(*) FILTER (WHERE NOT coalesce(qc_missing, false)) AS n_received,
       count(*) FILTER (WHERE coalesce(qc_negative, false)) AS qc_negative,
       count(*) FILTER (WHERE coalesce(qc_impossible, false)) AS qc_impossible,
       count(*) FILTER (WHERE coalesce(qc_stuck, false)) AS qc_stuck,
       count(*) FILTER (WHERE coalesce(qc_spike, false)) AS qc_spike,
       100.0 * count(*) FILTER (WHERE coalesce(qc_missing, false)) / count(*) AS missing_pct,
       100.0 * count(*) FILTER (
           WHERE NOT coalesce(qc_missing, false) AND coalesce(qc_flags, 0) > 0
       ) / nullif(count(*) FILTER (WHERE NOT coalesce(qc_missing, false)), 0) AS anomaly_pct
FROM curated
WHERE hour_utc >= ? AND hour_utc < ?
GROUP BY city, station_id, parameter
ORDER BY city, station_id, parameter
"""

# 24h mean needs 24 hourly values spanning exactly 23 h; a day contributes its
# last qualifying hour, so a station-day is counted once.
_EXCEEDANCE_SQL = f"""
WITH hourly AS (
    SELECT city, station_id, parameter, hour_utc, value_clean
    FROM curated
    WHERE hour_utc >= ? AND hour_utc < ?
), rolled AS (
    -- The store carries a gap-filled row per expected hour, so a 24-row window
    -- is 24 clock hours and the coverage test is on non-null clean values.
    SELECT city, station_id, parameter, hour_utc,
           {_LOCAL_DATE} AS d,
           avg(value_clean) OVER w AS m24,
           count(value_clean) OVER w AS n24,
           date_diff('hour', min(hour_utc) OVER w, hour_utc) AS span_h
    FROM hourly
    WINDOW w AS (PARTITION BY city, station_id, parameter ORDER BY hour_utc
                 ROWS BETWEEN 23 PRECEDING AND CURRENT ROW)
), full_days AS (
    -- A 24 h mean is attributed to the local date its window ENDS on, so the
    -- window must end at hour 23 of that ICT date. Without this, a station whose
    -- day ends early had a mostly-previous-day window labelled as today: 17 of
    -- 393 station-days in the shipped store. Today is then honestly absent until
    -- it completes, rather than appearing with a partial mean.
    SELECT * FROM rolled WHERE span_h = 23 AND n24 >= 18 AND {_LOCAL_HOUR} = 23
), day_last AS (
    SELECT *, row_number() OVER (PARTITION BY city, station_id, parameter, d
                                ORDER BY hour_utc DESC) AS rn
    FROM full_days
), station_day AS (
    SELECT t.city, t.parameter, t.d, t.m24, lmt.qcvn, lmt.who
    FROM day_last t
    JOIN limits lmt ON lmt.parameter = t.parameter AND lmt.d = t.d
    WHERE t.rn = 1
)
SELECT city,
       parameter,
       CAST(count(DISTINCT d) AS INTEGER) AS days_evaluated,
       CAST(count(DISTINCT d) FILTER (WHERE m24 > qcvn) AS INTEGER) AS days_over_qcvn,
       CAST(count(DISTINCT d) FILTER (WHERE m24 > who) AS INTEGER) AS days_over_who,
       avg(CASE WHEN qcvn > 0 THEN m24 / qcvn END) AS mean_ratio_qcvn
FROM station_day
GROUP BY city, parameter
ORDER BY city, parameter
"""


def _window(days: int, today: date) -> tuple[datetime, datetime]:
    """Half-open [start, end) covering `days` ICT calendar days.

    The bounds are converted from local midnight back to UTC instants, so the
    window contains whole local days. A UTC-midnight window would clip the first
    seven hours of its first day and the last seven of its last.
    """
    start_local = datetime.combine(today - timedelta(days=days - 1), time.min, tzinfo=ICT)
    end_local = datetime.combine(today + timedelta(days=1), time.min, tzinfo=ICT)
    return start_local.astimezone(UTC), end_local.astimezone(UTC)


# A 7-day rolling mean answers a different question from the 24 h limits: it is
# sustained exposure, so it is graded against the ANNUAL guidelines. Comparing a
# 7-day mean to a 24 h limit would pass almost everything and flatter the result.
# The window is a RANGE over the timestamp, not 168 ROWS, so a station with gaps
# gets a mean over elapsed time rather than over its last 168 observations.
_ROLLING_SQL = """
WITH hourly AS (
    SELECT city, station_id, hour_utc, value_clean
    FROM curated
    WHERE hour_utc >= ? AND hour_utc < ? AND parameter = ?
), rolled AS (
    SELECT city, station_id, hour_utc,
           -- Keep TIMESTAMPTZ: casting to a naive TIMESTAMP would make the
           -- later `AT TIME ZONE` reinterpret the UTC wall clock as ICT and
           -- shift the day the wrong way by seven hours.
           hour_utc AS ts,
           avg(value_clean) OVER w AS rolling7_ugm3,
           count(value_clean) OVER w AS n7
    FROM hourly
    -- 167 HOURS, not INTERVAL 6 DAYS: a 7-day hourly window is 168 points, and
    -- INTERVAL 6 DAYS spans only 145 of them. The trailing-inclusive frame means
    -- 167 preceding + the current row.
    WINDOW w AS (PARTITION BY city, station_id ORDER BY hour_utc
                 RANGE BETWEEN INTERVAL 167 HOURS PRECEDING AND CURRENT ROW)
), last_of_day AS (
    SELECT *,
           row_number() OVER (
               PARTITION BY city, station_id,
                            CAST(ts AT TIME ZONE 'Asia/Ho_Chi_Minh' AS DATE)
               ORDER BY ts DESC
           ) AS rn
    FROM rolled
)
SELECT t.city, t.station_id,
       CAST(t.ts AT TIME ZONE 'Asia/Ho_Chi_Minh' AS DATE) AS day,
       t.rolling7_ugm3, t.n7,
       lmt.qcvn_annual, lmt.who_annual,
       t.rolling7_ugm3 > lmt.qcvn_annual AS over_qcvn_annual,
       t.rolling7_ugm3 > lmt.who_annual  AS over_who_annual
FROM last_of_day t
JOIN limits lmt ON lmt.parameter = ? AND lmt.d = CAST(t.ts AT TIME ZONE 'Asia/Ho_Chi_Minh' AS DATE)
-- 96 of the 168 hours in the window: a rolling mean built from under 4 days of
-- a 7-day window is not a 7-day mean.
WHERE t.rn = 1 AND t.n7 >= 96
ORDER BY t.city, t.station_id, day
"""


def build_rolling(
    root: Path = DEFAULT_ROOT,
    days: int = 90,
    today: date | None = None,
    parameter: str = "pm25",
) -> pl.DataFrame:
    """7-day rolling mean per station, graded against annual guidelines."""
    today = today or date.today()
    start, end = _window(days, today)
    con = storage.duck_conn(root)
    try:
        _with_limits(con, days, today)
        return _conform(
            storage.fetch(con, _ROLLING_SQL, [start, end, parameter, parameter]),
            ROLLING_SCHEMA,
        )
    finally:
        con.close()


# Declared outputs: DuckDB on an empty store yields Object columns, which parquet
# cannot take, and the report is written on a fresh checkout too.
DAILY_SCHEMA = {
    "date": pl.Date,
    "city": pl.String,
    "parameter": pl.String,
    "mean_ugm3": pl.Float64,
    "n_hours": pl.Int64,
}

STATION_QC_SCHEMA = {
    "city": pl.String,
    "station_id": pl.Int64,
    "station_name": pl.String,
    "parameter": pl.String,
    "n_expected": pl.Int64,
    "qc_missing": pl.Int64,
    "n_received": pl.Int64,
    "qc_negative": pl.Int64,
    "qc_impossible": pl.Int64,
    "qc_stuck": pl.Int64,
    "qc_spike": pl.Int64,
    "missing_pct": pl.Float64,
    "anomaly_pct": pl.Float64,
}

ROLLING_SCHEMA = {
    "city": pl.String,
    "station_id": pl.Int64,
    "day": pl.Date,
    "rolling7_ugm3": pl.Float64,
    "n7": pl.Int64,
    "qcvn_annual": pl.Float64,
    "who_annual": pl.Float64,
    "over_qcvn_annual": pl.Boolean,
    "over_who_annual": pl.Boolean,
}

EXCEEDANCE_SCHEMA = {
    "city": pl.String,
    "parameter": pl.String,
    "days_evaluated": pl.Int32,
    "days_over_qcvn": pl.Int32,
    "days_over_who": pl.Int32,
    "mean_ratio_qcvn": pl.Float64,
}


def _conform(
    frame: pl.DataFrame, contract: Mapping[str, type[pl.DataType] | pl.DataType]
) -> pl.DataFrame:
    return frame.select(pl.col(name).cast(dtype) for name, dtype in contract.items())


def _with_limits(con: duckdb.DuckDBPyConnection, days: int, today: date) -> None:
    """Load (parameter, day, limit) for the window; limits resolved in standards."""
    con.execute(
        "CREATE TABLE limits (parameter VARCHAR, d DATE, qcvn DOUBLE, who DOUBLE,"
        " qcvn_annual DOUBLE, who_annual DOUBLE)"
    )
    rows = [
        (
            parameter,
            day,
            standards.limit_for("qcvn", parameter, "24h", day),
            standards.limit_for("who", parameter, "24h", day),
            standards.limit_for("qcvn", parameter, "annual", day),
            standards.limit_for("who", parameter, "annual", day),
        )
        for day in pl.date_range(
            today - timedelta(days=days - 1), today, interval="1d", eager=True
        ).to_list()
        for parameter in PARAMETER_ORDER
    ]
    con.executemany("INSERT INTO limits VALUES (?, ?, ?, ?, ?, ?)", rows)


def build_daily(
    root: Path = DEFAULT_ROOT, days: int = 30, today: date | None = None
) -> pl.DataFrame:
    start, end = _window(days, today or date.today())
    con = storage.duck_conn(root)
    try:
        return _conform(storage.fetch(con, _DAILY_SQL, [start, end]), DAILY_SCHEMA)
    finally:
        con.close()


def build_station_qc(
    root: Path = DEFAULT_ROOT, days: int = 30, today: date | None = None
) -> pl.DataFrame:
    start, end = _window(days, today or date.today())
    con = storage.duck_conn(root)
    try:
        return _conform(
            storage.fetch(con, _STATION_QC_SQL, [start, end]), STATION_QC_SCHEMA
        )
    finally:
        con.close()


def build_exceedance(
    root: Path = DEFAULT_ROOT, days: int = 90, today: date | None = None
) -> pl.DataFrame:
    today = today or date.today()
    start, end = _window(days, today)
    con = storage.duck_conn(root)
    try:
        _with_limits(con, days, today)
        return _conform(
            storage.fetch(con, _EXCEEDANCE_SQL, [start, end]), EXCEEDANCE_SCHEMA
        )
    finally:
        con.close()


def write_report(
    root: Path = DEFAULT_ROOT, today: date | None = None
) -> dict[str, Path]:
    today = today or date.today()
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    frames = {
        "daily": build_daily(root, 30, today),
        "station_qc": build_station_qc(root, 30, today),
        "exceedance": build_exceedance(root, 90, today),
        "rolling": build_rolling(root, 90, today),
    }
    paths: dict[str, Path] = {}
    for name, frame in frames.items():
        paths[name] = out / f"{name}.parquet"
        frame.write_parquet(paths[name], compression="zstd")
    return paths


_PARAM_LABEL = {"pm25": "PM2.5", "pm10": "PM10"}
_CITY_LABEL = {"hanoi": "Hanoi", "hcmc": "Ho Chi Minh City"}

def _city(key: str) -> str:
    return _CITY_LABEL.get(key, key.title())

_README_START = "<!-- RESULTS:START -->"
_README_END = "<!-- RESULTS:END -->"


def _results_markdown(root: Path, today: date) -> str:
    """The results tables, regenerated from the store.

    These are written into the README between markers on every run, because a
    README quoting "35 of 90 days" goes stale the moment the window slides, and
    stale numbers in a live-data repo are worse than no numbers.
    """
    ex = build_exceedance(root, 90, today)
    roll = build_rolling(root, 90, today)
    lines = [
        f"Rolling 90-day window ending **{today.isoformat()}**, from the stations",
        "reporting in that window.",
        "",
        "| City | Pollutant | Days evaluated | Over QCVN 24 h | Over WHO 24 h "
        "| 90-day mean ratio vs QCVN |",
        "|---|---|---|---|---|---|",
    ]
    for row in ex.sort("city", "parameter").iter_rows(named=True):
        # A parameter with no 24 h QCVN limit (O3, SO2) has a null ratio. An
        # absent limit is "not regulated", not "0 days over", so the row is
        # labelled rather than dropped — and never formatted as a number.
        limit_qcvn = row["mean_ratio_qcvn"]
        ratio = "not regulated" if limit_qcvn is None else f"{limit_qcvn:.2f}×"
        lines.append(
            f"| {_city(row['city'])} | {_PARAM_LABEL.get(row['parameter'], row['parameter'])} "
            f"| {row['days_evaluated']} | **{row['days_over_qcvn']}** | "
            f"**{row['days_over_who']}** | {ratio} |"
        )
    if not roll.is_empty():
        lines += [
            "",
            "7-day rolling mean per station, graded against the **annual** guidelines",
            "(sustained exposure, not daily peaks):",
            "",
            "| City | Station-days | Above QCVN annual (25 µg/m³) "
            "| Above WHO annual (5 µg/m³) | Worst 7-day mean |",
            "|---|---|---|---|---|",
        ]
        for row in (
            roll.group_by("city")
            .agg(
                pl.len().alias("sd"),
                (100 * pl.col("over_qcvn_annual").mean()).round(1).alias("pct_qcvn"),
                (100 * pl.col("over_who_annual").mean()).round(1).alias("pct_who"),
                pl.col("rolling7_ugm3").max().round(1).alias("max7"),
            )
            .sort("city")
            .iter_rows(named=True)
        ):
            lines.append(
                f"| {_city(row['city'])} | {row['sd']} | **{row['pct_qcvn']}%** "
                f"| **{row['pct_who']}%** | {row['max7']} µg/m³ |"
            )
    return "\n".join(lines)


def update_readme(
    root: Path = DEFAULT_ROOT,
    readme: Path = Path("README.md"),
    today: date | None = None,
) -> bool:
    """Rewrite the results block in place. Returns True if it changed."""
    if not readme.exists():
        return False
    text = readme.read_text()
    start = text.find(_README_START)
    end = text.find(_README_END)
    if start == -1 or end == -1:
        return False
    body = _results_markdown(root, today or date.today())
    updated = text[: start + len(_README_START)] + "\n" + body + "\n" + text[end:]
    if updated == text:
        return False
    readme.write_text(updated)
    return True


__all__ = [
    "build_daily",
    "update_readme",
    "build_rolling",
    "build_exceedance",
    "build_station_qc",
    "write_report",
]
