"""Immutable raw landing layer plus the per-run manifest.

Why a second copy of the extract exists
---------------------------------------
`data/curated/` is the deliverable, and it is mutable by design: a re-run inside
the retention window reclaims the same hours, and QA/QC rules improve over time.
That mutability is exactly what makes it unusable as evidence. When a number in
the README looks wrong six weeks later, the question is "what did the API
actually return", and the curated store cannot answer it -- it holds only the
latest interpretation.

So every run writes its extract, byte for byte, to `data/raw/` first. Raw files
are never rewritten, only added:

    data/raw/run=<YYYY-MM-DDTHH-MM-SSZ>/extract.parquet
    data/raw/run=<...>/manifest.json

`run_id` comes from the clock (or an explicit value), and a directory that
already exists is refused rather than overwritten -- two runs in the same second
is a caller bug, and silently merging them would destroy the boundary between
two extracts.

`manifest.json` (schema `raw-manifest.v1`) records only what was measured: the
run identity, the counts at each stage, per-flag QC counts, whether weather
arrived, and the hashes of the files that were written. It is written LAST, so
its presence means the run reached the end, and its hashes let a later reader
prove the raw frame was not edited after the fact.

Note that `data/raw/` is gitignored: the directory is append-only by
construction and a new one appears on every scheduled run, so tracking it would
grow Git history without bound. Durability comes from the scheduled workflow,
which uploads the directory as a build artifact with a retention window. Set
`--raw-dir` to keep snapshots somewhere else, such as object storage.

This module does no fetching and holds no policy: callers hand it frames and
numbers, which keeps it testable without a network or a clock.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

MANIFEST_SCHEMA_VERSION = "raw-manifest.v1"
MANIFEST_NAME = "manifest.json"
EXTRACT_NAME = "extract.parquet"
WEATHER_NAME = "weather.parquet"
RAW_DIR = Path("data/raw")


def run_id(now: datetime | None = None) -> str:
    """Sortable, filesystem-safe, and unambiguous about the timezone."""
    stamp = (now or datetime.now(tz=UTC)).astimezone(UTC)
    return stamp.strftime("%Y-%m-%dT%H-%M-%SZ")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class RunCounts:
    """Counts measured at each stage of one run.

    `extracted` is rows the API returned, `curated` is rows written to the store.
    They differ legitimately (gap filling adds rows, QC never drops any), so the
    pair is the audit trail for "did we lose data", not a redundancy.
    """

    extracted: int = 0
    after_gaps: int = 0
    curated: int = 0
    weather_rows: int = 0
    qc_counts: dict[str, int] | None = None


def _counts_payload(counts: RunCounts) -> dict[str, object]:
    return {
        "extracted_rows": counts.extracted,
        "after_gap_fill_rows": counts.after_gaps,
        "curated_rows": counts.curated,
        "weather_rows": counts.weather_rows,
    }


def write_raw(
    extract: pl.DataFrame,
    weather: pl.DataFrame,
    *,
    root: Path = RAW_DIR,
    run: str | None = None,
    counts: RunCounts | None = None,
    window: dict[str, str] | None = None,
    weather_status: str = "unknown",
    weather_error: str | None = None,
    schema_version: str = "curated.v1",
) -> dict:
    """Persist the extract immutably and return the manifest that describes it.

    `run` defaults to the current timestamp. An existing run directory raises
    `FileExistsError`; callers that want to retry must pass a fresh `run`.
    """
    run = run or run_id()
    target = root / f"run={run}"
    if target.exists():
        raise FileExistsError(
            f"raw run directory already exists: {target}. "
            "A run id must be unique; pass an explicit one to retry."
        )
    target.mkdir(parents=True)

    files: dict[str, str] = {}
    extract_path = target / EXTRACT_NAME
    extract.write_parquet(extract_path, compression="zstd")
    files[EXTRACT_NAME] = sha256_of(extract_path)

    if not weather.is_empty():
        weather_path = target / WEATHER_NAME
        weather.write_parquet(weather_path, compression="zstd")
        files[WEATHER_NAME] = sha256_of(weather_path)

    counts = counts or RunCounts()
    manifest: dict = {
        "manifest_version": 1,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "data_schema_version": schema_version,
        "run_id": run,
        "run_timestamp": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "row_counts": _counts_payload(counts),
        "qc_counts": dict(counts.qc_counts or {}),
        "weather": {
            "status": weather_status,
            "rows": counts.weather_rows,
            "error": weather_error,
        },
        "window": dict(window or {}),
        "files": files,
    }
    # Written last: its presence is the commit marker for the directory.
    (target / MANIFEST_NAME).write_text(_json(manifest), encoding="utf-8")
    return manifest


def _json(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"


def read_manifest(day: Path) -> dict:
    """Parse one run directory's manifest."""
    return json.loads((day / MANIFEST_NAME).read_text(encoding="utf-8"))


def runs(root: Path = RAW_DIR) -> list[Path]:
    """Run directories, oldest first (the run id sorts by time)."""
    if not root.exists():
        return []
    return sorted(path for path in root.glob("run=*") if path.is_dir())
