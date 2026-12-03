"""Command line entry point.

`run` spends API calls, `report` does not; the split exists so the README can be
refreshed from the committed store without touching a rate-limited free tier.

Logging contract
----------------
Stage progress and failures go through `aqetl.log` (stderr), which emits JSON
when `AQETL_LOG_JSON=1`. The `probe` and `discover` subcommands still print to
stdout on purpose: their output IS the deliverable -- a `ST|`/`LOC|` row per
station or locality, and a verbose dump of raw API responses. Wrapping those in
JSON log records would break the pipe the command exists for.
"""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from . import align, chart, log, qaqc, raw, report, storage, units, warehouse
from .config import CITIES, OPENAQ_BASE, PARAMETERS, City
from .schema import QC_FLAG_COLUMNS, empty_weather

ROOT = Path("data")
CHART = Path("charts/aq-30d.png")


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {value}") from exc


def _cities(value: str) -> tuple[City, ...]:
    keys = [part.strip() for part in value.split(",") if part.strip()]
    known = {city.key: city for city in CITIES}
    unknown = [key for key in keys if key not in known]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown city: {', '.join(unknown)} (choose from {', '.join(known)})"
        )
    return tuple(known[key] for key in keys)


def _log(stage: str, detail: str, **fields: object) -> None:
    """Emit a stage event on the `aqetl` logger.

    `fields` become JSON members in `AQETL_LOG_JSON=1` mode, so a row count or a
    failure class is greppable instead of buried in prose.
    """
    log.get().info(detail, extra={"stage": stage, **fields})


def _run(args: argparse.Namespace) -> int:
    # Imported here so `report` and the tests never need the extract layer.
    from .gaps import fill_gaps
    from .openaq import fetch_all
    from .openmeteo import fetch_all as fetch_weather

    start = datetime.combine(args.since, time.min, tzinfo=UTC)
    end = datetime.combine(args.until + timedelta(days=1), time.min, tzinfo=UTC)

    # Weather is fetched FIRST, before the OpenAQ extract. Ordering is not
    # cosmetic: once a few hundred OpenAQ requests have run on a GitHub runner,
    # every later TLS handshake to the met host times out, and fetching weather
    # afterwards failed 3/3 attempts on every run while the same call in
    # isolation succeeds in under a second.
    # Weather is also enrichment, not the deliverable: a met outage must not
    # discard observations we already paid API calls for.
    try:
        weather = fetch_weather(args.since, args.until, cities=args.cities)
        _log("weather", f"{len(weather)} rows", rows=len(weather), status="ok")
        weather_status, weather_error = ("ok", None) if not weather.is_empty() else (
            "empty",
            None,
        )
    except Exception as exc:
        _log(
            "weather",
            f"unavailable ({exc.__class__.__name__}: {exc}) — continuing",
            status="unavailable",
            error_type=exc.__class__.__name__,
        )
        weather = empty_weather()
        weather_status, weather_error = "unavailable", f"{exc.__class__.__name__}: {exc}"

    raw_rows = fetch_all(start, end, cities=args.cities)
    _log("extract", f"{len(raw_rows)} rows", rows=len(raw_rows))
    if raw_rows.is_empty():
        # Committing empty reports would look like a healthy run and erase the
        # evidence that the extract failed. Fail loudly instead.
        log.get().error(
            "aqetl run: extract returned no rows. Either the API key lacks access, "
            "no station in range reports the configured parameters, or the query "
            "shape is wrong. Nothing was written.",
            extra={"stage": "extract", "rows": 0},
        )
        return 1

    observed = units.to_ugm3(raw_rows)
    observed = fill_gaps(observed, start, end)
    _log("gaps", f"{len(observed)} rows", rows=len(observed))

    curated = qaqc.apply_all(observed)
    qc_counts = {name: int(curated[name].sum() or 0) for name in QC_FLAG_COLUMNS}
    counts = ", ".join(
        f"{name.removeprefix('qc_')}={qc_counts[name]}" for name in QC_FLAG_COLUMNS
    )
    _log("qc", f"{len(curated)} rows ({counts})", rows=len(curated), **qc_counts)

    joined = align.join_weather(curated, weather)
    _log("align", f"{len(joined)} rows", rows=len(joined))

    if args.dry_run:
        # Report is an aggregation step, so dry-run can still show its counts
        # without writing the frames it would otherwise persist.
        for name, frame in (
            ("daily", report.build_daily(ROOT, 30)),
            ("station_qc", report.build_station_qc(ROOT, 30)),
            ("exceedance", report.build_exceedance(ROOT, 90)),
        ):
            _log(name, f"{frame.height} rows")
        _log("dry-run", "nothing written")
        return 0

    paths = storage.write_curated(joined, ROOT)
    _log("load", f"{len(joined)} rows to {len(paths)} files", rows=len(joined), files=len(paths))
    storage.write_weather(weather, ROOT)
    _log("prune", f"{len(storage.prune(ROOT))} files removed")

    # Raw lands AFTER the curated write: the manifest describes what was
    # persisted, and a crash before this point leaves no manifest claiming a run
    # that never completed.
    manifest = raw.write_raw(
        raw_rows,
        weather,
        root=Path(args.raw_dir) if args.raw_dir else raw.RAW_DIR,
        counts=raw.RunCounts(
            extracted=len(raw_rows),
            after_gaps=len(observed),
            curated=len(joined),
            weather_rows=len(weather),
            qc_counts=qc_counts,
        ),
        window={"since": args.since.isoformat(), "until": args.until.isoformat()},
        weather_status=weather_status,
        weather_error=weather_error,
    )
    _log("raw", f"run={manifest['run_id']} manifest written", run_id=manifest["run_id"])

    counts_wh = warehouse.build(warehouse.connect(ROOT), ROOT)
    _log(
        "warehouse",
        " ".join(f"{name}={n}" for name, n in counts_wh.items()),
        **counts_wh,
    )

    _report()
    return 0


def _discover(args: argparse.Namespace) -> int:
    """Rank Vietnamese localities by how recently a station there reported.

    Coverage has to be measured, not assumed: the initial target list included a
    city with no live OpenAQ station at all, and only this enumeration showed it.
    """
    from collections import Counter, defaultdict

    import httpx

    from .openaq import _request

    cutoff = (datetime.now(tz=UTC) - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    localities: Counter[str] = Counter()
    newest: dict[str, str] = {}
    params: dict[str, set[str]] = defaultdict(set)
    all_last: list[str] = []
    fetched = 0
    page = 1
    with httpx.Client(timeout=30.0) as client:
        while page <= 20:
            payload = _request(
                client,
                f"{OPENAQ_BASE}/locations",
                {"iso": "VN", "limit": 1000, "page": page},
            )
            batch = payload.get("results") or []
            fetched += len(batch)
            for loc in batch:
                last = (loc.get("datetimeLast") or {}).get("utc") or ""
                all_last.append(last)
                if last < cutoff:
                    continue
                coords = loc.get("coordinates") or {}
                hits = sorted({
                    PARAMETERS[pid]
                    for s in (loc.get("sensors") or [])
                    if (pid := (s.get("parameter") or {}).get("id")) in PARAMETERS
                })
                print(
                    "ST|{}|{}|{:.3f},{:.3f}|{}|{}".format(
                        (loc.get("locality") or "").strip() or "-",
                        (loc.get("name") or "").replace("|", "/")[:38],
                        coords.get("latitude") or 0,
                        coords.get("longitude") or 0,
                        last,
                        ",".join(hits) or "none",
                    )
                )
                name = (loc.get("locality") or "unknown").strip()
                localities[name] += 1
                if last > newest.get(name, ""):
                    newest[name] = last
                for sensor in loc.get("sensors") or []:
                    pid = (sensor.get("parameter") or {}).get("id")
                    if pid in PARAMETERS:
                        params[name].add(PARAMETERS[pid])
            if len(batch) < 1000:
                break
            page += 1

    log.get("discover").info(
        f"localities with a station reporting in the last {args.days} days:",
        extra={"stage": "discover", "days": args.days, "fetched": fetched},
    )
    for name, count in localities.most_common():
        print(
            "LOC|{}|{}|{}|{}".format(
                name.replace("|", "/") or "unknown",
                count,
                newest[name],
                ",".join(sorted(params[name])) or "none",
            )
        )
    log.get("discover").info(
        f"  [diag] pages={page} fetched={fetched} recent={sum(localities.values())} "
        f"max_datetimeLast={max((x for x in all_last if x), default='none')}",
        extra={
            "stage": "discover",
            "pages": page,
            "fetched": fetched,
            "recent": sum(localities.values()),
        },
    )
    return 0


def _report() -> int:
    paths = report.write_report(ROOT)
    for name, path in paths.items():
        _log(name, str(path))
    _log("chart", str(chart.render(ROOT, CHART)))
    # The results tables live in the README, so they must move with the data.
    if report.update_readme(ROOT, Path("README.md")):
        _log("readme", "results block refreshed")
    return 0


def _probe(args: argparse.Namespace) -> int:
    """Print what the APIs actually return.

    Written because a zero-row run is otherwise indistinguishable from a healthy
    one, and the response shape cannot be observed without the key.
    """
    import json
    from datetime import timedelta
    from time import perf_counter

    import httpx

    from .openaq import _request, fetch_locations
    from .openmeteo import ARCHIVE_URL, FORECAST_URL

    log.get("probe").info("== network ==", extra={"stage": "network"})
    for label, url in (("archive", ARCHIVE_URL), ("forecast", FORECAST_URL)):
        started = perf_counter()
        try:
            response = httpx.get(
                url,
                params={"latitude": 21.0285, "longitude": 105.8542,
                        "hourly": "temperature_2m", "past_days": 1},
                timeout=20.0,
            )
            print(f"  {label:9} {response.status_code} in {perf_counter() - started:.2f}s")
        except Exception as exc:  # noqa: BLE001 - diagnostic
            print(f"  {label:9} FAILED in {perf_counter() - started:.2f}s "
                  f"{type(exc).__name__}: {exc}")

    # The bare-request test above passes in CI while the pipeline fails, so the
    # gap is somewhere in fetch_city. Exercise it exactly as the pipeline does.
    log.get("probe").info(
        "== openmeteo.fetch_all, as the pipeline calls it ==",
        extra={"stage": "openmeteo"},
    )
    from .openmeteo import fetch_all as fetch_meteo_all

    started = perf_counter()
    try:
        with httpx.Client(timeout=30.0) as client:
            frame = fetch_meteo_all(args.meteo_start, args.meteo_end)
        print(f"  ok rows={frame.height} in {perf_counter() - started:.2f}s "
              f"nulls={frame['temperature_2m'].null_count()} "
              f"cities={sorted(frame['city'].unique().to_list())}")
    except Exception as exc:  # noqa: BLE001 - diagnostic
        print(f"  FAILED in {perf_counter() - started:.2f}s "
              f"{type(exc).__name__}: {exc}")

    end = datetime.now(tz=UTC)
    with httpx.Client(timeout=30.0) as client:
        for city in args.cities:
            try:
                locations = fetch_locations(client, city)
            except Exception as exc:  # noqa: BLE001 - this command is diagnostic
                log.get("probe").warning(
                    f"{city.key}: locations call failed: {exc}",
                    extra={"stage": "probe", "city": city.key},
                )
                continue
            with_target = []
            print(f"\n== {city.key} == locations in range: {len(locations)}")
            recency: list[tuple[str, str]] = []
            for loc in locations:
                sensors = [
                    (s.get("id"), (s.get("parameter") or {}).get("id"),
                     (s.get("parameter") or {}).get("units"))
                    for s in (loc.get("sensors") or [])
                ]
                hits = [s for s in sensors if s[1] in PARAMETERS]
                if hits:
                    with_target.append((loc, hits))
                    last = (loc.get("datetimeLast") or {}).get("utc") or "never"
                    recency.append((last, str(loc.get("name"))))
            print(f"  with a target parameter: {len(with_target)}")
            # The decisive question: does ANY station in this city still report?
            for last, name in sorted(recency, reverse=True)[:5]:
                print(f"  newest: {last}  {name[:48]}")
            if not with_target:
                continue

            # Newest station, not just the first: an old station would make the
            # window test meaningless.
            with_target.sort(
                key=lambda pair: (pair[0].get("datetimeLast") or {}).get("utc") or "", reverse=True
            )
            loc, hits = with_target[0]
            sensor_id, param_id, units = hits[0]
            print(
                f"  sample station id={loc.get('id')} {loc.get('name')!r} "
                f"sensor={sensor_id} units={units}"
            )
            # The station's own reported coverage tells us whether a zero result
            # means "no data in this window" or "this station stopped years ago".
            meta = _request(client, f"{OPENAQ_BASE}/sensors/{sensor_id}", {})
            result = (meta.get("results") or [{}])[0]
            print(f"  datetimeFirst={result.get('datetimeFirst')}")
            print(f"  datetimeLast={result.get('datetimeLast')}")
            print(f"  latest={json.dumps(result.get('latest'))[:200]}")
            for label, days in (("2d", 2), ("90d", 90), ("365d", 365)):
                window_start = datetime.now(tz=UTC) - timedelta(days=days)
                payload = _request(
                    client,
                    f"{OPENAQ_BASE}/sensors/{sensor_id}/hours",
                    {
                        "datetime_from": window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "datetime_to": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "limit": 100,
                    },
                )
                results = payload.get("results") or []
                print(
                    f"  hours[{label}] found={(payload.get('meta') or {}).get('found')}"
                    f" returned={len(results)}"
                )
                if results:
                    print("  first record:", json.dumps(results[0])[:420])
                    break
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aqetl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="fetch, transform, load, report")
    run.add_argument("--since", type=_parse_date, default=date.today() - timedelta(days=30))
    run.add_argument("--until", type=_parse_date, default=date.today())
    run.add_argument("--cities", type=_cities, default=CITIES)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--raw-dir",
        default=None,
        help=f"immutable raw landing directory (default: {raw.RAW_DIR})",
    )

    sub.add_parser("report", help="rebuild reports and chart from stored parquet")

    probe = sub.add_parser("probe", help="print the raw OpenAQ station coverage per city")
    probe.add_argument("--cities", type=_cities, default=CITIES)
    probe.add_argument("--meteo-start", type=_parse_date,
                       default=date.today() - timedelta(days=90))
    probe.add_argument("--meteo-end", type=_parse_date, default=date.today())

    discover = sub.add_parser("discover", help="rank Vietnamese localities by live station count")
    discover.add_argument("--days", type=int, default=7)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log.setup()
    if args.command == "run" and args.since > args.until:
        log.get().error(
            "--since is after --until",
            extra={"stage": "run", "since": str(args.since), "until": str(args.until)},
        )
        return 1
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "probe":
            return _probe(args)
        if args.command == "discover":
            return _discover(args)
        return _report()
    except Exception as exc:  # the workflow wants a legible one-line failure
        log.get().error(
            f"aqetl {args.command}: {exc}",
            extra={"stage": args.command, "error_type": type(exc).__name__},
        )
        return 1


__all__ = ["build_parser", "main"]
