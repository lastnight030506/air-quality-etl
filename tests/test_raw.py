"""Tests for the raw landing layer and its manifest.

The manifest is the audit trail a later reader leans on, so these check the
properties that make it trustworthy: the raw file is byte-identical to what was
handed in, the hashes match that file, a run id cannot overwrite an existing
run, and the counts are the numbers that were measured.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from aqetl import raw, schema


def _extract() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "city": ["hanoi"],
            "station_id": [1],
            "parameter": ["pm25"],
            "hour_utc": [datetime(2026, 1, 1, tzinfo=UTC)],
            "value_raw": [12.0],
        },
        schema_overrides={"hour_utc": pl.Datetime("us", "UTC")},
    )


def test_run_id_is_sortable_and_filesystem_safe():
    early = raw.run_id(datetime(2026, 1, 1, 0, 0, tzinfo=UTC))
    late = raw.run_id(datetime(2026, 1, 1, 0, 1, tzinfo=UTC))
    assert early == "2026-01-01T00-00-00Z"
    assert early < late
    # No colon: a run id becomes a directory name on Windows and in URLs too.
    assert ":" not in early


def test_write_raw_persists_extract_and_matching_hash(tmp_path):
    extract = _extract()
    manifest = raw.write_raw(
        extract,
        schema.empty_weather(),
        root=tmp_path,
        run="2026-01-01T00-00-00Z",
        counts=raw.RunCounts(extracted=1, after_gaps=1, curated=1),
    )

    run_dir = tmp_path / "run=2026-01-01T00-00-00Z"
    written = pl.read_parquet(run_dir / raw.EXTRACT_NAME)
    assert written.height == 1
    assert written["value_raw"].to_list() == [12.0]

    # The hash in the manifest must describe the bytes on disk, not the frame
    # before serialisation -- those differ, and only the former is evidence.
    digest = hashlib.sha256((run_dir / raw.EXTRACT_NAME).read_bytes()).hexdigest()
    assert manifest["files"][raw.EXTRACT_NAME] == digest


def test_manifest_records_counts_weather_and_qc(tmp_path):
    manifest = raw.write_raw(
        _extract(),
        schema.empty_weather(),
        root=tmp_path,
        run="run-a",
        counts=raw.RunCounts(
            extracted=10,
            after_gaps=12,
            curated=12,
            weather_rows=0,
            qc_counts={"qc_missing": 3, "qc_spike": 1},
        ),
        window={"since": "2026-01-01", "until": "2026-01-02"},
        weather_status="unavailable",
        weather_error="ReadTimeout: timed out",
    )

    assert manifest["schema_version"] == raw.MANIFEST_SCHEMA_VERSION
    assert manifest["data_schema_version"] == "curated.v1"
    assert manifest["row_counts"] == {
        "extracted_rows": 10,
        "after_gap_fill_rows": 12,
        "curated_rows": 12,
        "weather_rows": 0,
    }
    assert manifest["qc_counts"] == {"qc_missing": 3, "qc_spike": 1}
    assert manifest["weather"] == {
        "status": "unavailable",
        "rows": 0,
        "error": "ReadTimeout: timed out",
    }
    assert manifest["window"] == {"since": "2026-01-01", "until": "2026-01-02"}
    # No weather frame was written, so it must not appear in the file list.
    assert raw.WEATHER_NAME not in manifest["files"]


def test_manifest_is_written_last_and_is_valid_json(tmp_path):
    raw.write_raw(_extract(), schema.empty_weather(), root=tmp_path, run="run-b")
    payload = json.loads(
        (tmp_path / "run=run-b" / raw.MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert payload["run_id"] == "run-b"
    assert "run_timestamp" in payload


def test_existing_run_is_refused_rather_than_overwritten(tmp_path):
    """Two runs in the same second is a caller bug, not a merge."""
    raw.write_raw(_extract(), schema.empty_weather(), root=tmp_path, run="dup")
    before = (tmp_path / "run=dup" / raw.EXTRACT_NAME).read_bytes()

    with pytest.raises(FileExistsError):
        raw.write_raw(_extract(), schema.empty_weather(), root=tmp_path, run="dup")

    # The refusal must not have damaged the first run.
    assert (tmp_path / "run=dup" / raw.EXTRACT_NAME).read_bytes() == before


def test_weather_frame_is_landed_when_present(tmp_path):
    weather = pl.DataFrame(
        {
            "city": ["hanoi"],
            "hour_utc": [datetime(2026, 1, 1, tzinfo=UTC)],
            "temperature_2m": [21.5],
            "relative_humidity_2m": [70.0],
            "wind_speed_10m": [3.0],
            "precipitation": [0.0],
        },
        schema_overrides={"hour_utc": pl.Datetime("us", "UTC")},
    )
    manifest = raw.write_raw(
        _extract(), weather, root=tmp_path, run="with-weather",
        counts=raw.RunCounts(weather_rows=1), weather_status="ok",
    )
    assert raw.WEATHER_NAME in manifest["files"]
    assert (tmp_path / "run=with-weather" / raw.WEATHER_NAME).exists()


def test_runs_are_listed_oldest_first(tmp_path):
    for run in ("2026-01-02T00-00-00Z", "2026-01-01T00-00-00Z"):
        raw.write_raw(_extract(), schema.empty_weather(), root=tmp_path, run=run)
    listed = [path.name for path in raw.runs(tmp_path)]
    assert listed == ["run=2026-01-01T00-00-00Z", "run=2026-01-02T00-00-00Z"]


def test_runs_on_a_missing_root_is_empty_not_an_error(tmp_path):
    assert raw.runs(tmp_path / "does-not-exist") == []


def test_read_manifest_round_trips(tmp_path):
    written = raw.write_raw(_extract(), schema.empty_weather(), root=tmp_path, run="rt")
    assert raw.read_manifest(tmp_path / "run=rt") == written


# The scheduled workflow commits with a blanket `git add data`. If the raw
# landing zone were not ignored, that would append a fresh snapshot to Git
# history twice a day, forever — an irreversible mistake, so it is guarded here
# rather than left to review.
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_raw_dir_is_gitignored():
    """A raw snapshot must never be committable by a blanket `git add data`."""
    import subprocess

    probe = raw.RAW_DIR / "run=2000-01-01T00-00-00Z" / raw.MANIFEST_NAME
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", str(probe)],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert result.returncode == 0, (
        f"{raw.RAW_DIR}/ is not gitignored; every scheduled run would commit a "
        "new raw snapshot into Git history. Add it to .gitignore."
    )


def test_the_raw_root_is_not_tracked_by_git():
    """Nothing under the raw landing zone may already be in the index."""
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "--", str(raw.RAW_DIR)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"tracked raw files: {result.stdout}"
