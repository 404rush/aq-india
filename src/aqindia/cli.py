"""Command line entry point.

    python -m aqindia week1 --region delhi_ncr --month 2025-11
    python -m aqindia cpcb-snapshot          (run every hour from cron)
    python -m aqindia cpcb-revisions
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from . import checks, config, cpcb_live, daily, firms, join, merra2, openaq, publish, viirs, weather
from .grid import Grid

log = logging.getLogger("aqindia")

SOURCES = ["openaq", "viirs", "firms", "weather", "pblh"]  # ﹏𓊝﹏


def month_range(month: str) -> tuple[str, str]:
    start = pd.Timestamp(f"{month}-01")
    end = start + pd.offsets.MonthEnd(0)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def ground_data(bbox, date_from, date_to, raw, low_cost):
    """Checked station-days plus the raw hours and sensors (for the audit)."""
    key = config.require_env("OPENAQ_API_KEY")
    # One extra day before the period, so the CPCB audit has a full 24-hour
    # window for the first published hours. The checks use the period only.
    day_before = (pd.Timestamp(date_from) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    sensors, hours = openaq.fetch(key, bbox, day_before, date_to, raw / "openaq", low_cost=low_cost)
    if sensors.empty:
        return join.empty_station_days(), hours, sensors
    meta = pd.DataFrame({
        "station_id": "openaq:" + sensors["sensor_id"].astype(str),
        "station": sensors["station"],
        "lat": sensors["lat"],
        "lon": sensors["lon"],
    })
    hourly = hours[hours["time_local"] >= pd.Timestamp(date_from)]
    hourly = hourly.assign(station_id="openaq:" + hourly["sensor_id"].astype(str))
    daily = checks.check(hourly, meta, date_from, date_to)
    daily = daily.merge(meta, on="station_id", how="left").assign(source="openaq")
    return daily[join.STATION_COLS], hours, sensors


def run_week1(args) -> int:
    bbox = config.REGIONS[args.region]
    grid = Grid(*bbox, step=config.GRID_STEP_DEG)
    date_from, date_to = args.date_from, args.date_to
    if args.month:
        date_from, date_to = month_range(args.month)
    if not (date_from and date_to):
        raise SystemExit("Give --month YYYY-MM or both --from and --to.")
    dates = pd.date_range(date_from, date_to, freq="D")
    skip = set(args.skip or [])
    raw = config.DATA_DIR / "raw"
    out_dir = config.DATA_DIR / "processed" / f"{args.region}_{date_from}_{date_to}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("%s: %d x %d cells, %d days", args.region, grid.nx, grid.ny, len(dates))
    notes = []

    station_days, hours, sensors = join.empty_station_days(), pd.DataFrame(), pd.DataFrame()
    if "openaq" not in skip:
        station_days, hours, sensors = ground_data(bbox, date_from, date_to, raw, args.low_cost)

    aod_parts = []
    if "viirs" not in skip:
        for sat in args.satellites:
            files = viirs.search_and_download(sat, bbox, date_from, date_to, raw / "viirs" / sat)
            aod_parts.append(viirs.grid_files(files, grid, sat))
            if args.delete_swaths:  # the grid keeps what is needed; swaths are large
                for f in files:
                    Path(f).unlink(missing_ok=True)

    fires = pd.DataFrame()
    if "firms" not in skip:
        key = config.require_env("FIRMS_MAP_KEY")
        points, missing = firms.fetch(key, grid, date_from, date_to, raw / "firms", sats=args.fire_sats)
        fires = firms.grid_fires(points, grid, dates, missing, sats=args.fire_sats)
        for sat, days in missing.items():
            gone = sorted(d for d in days if d in set(dates))
            if gone:
                notes.append(f"FIRMS {sat}: no data for {len(gone)} day(s); those days are blank, not zero.")

    wx = pd.DataFrame()
    if "weather" not in skip:
        # ERA5 reaches the archive about 5 days late; later days stay blank.
        wx_end = min(pd.Timestamp(date_to), pd.Timestamp.today().normalize() - pd.Timedelta(days=6))
        if wx_end >= pd.Timestamp(date_from):
            wx = weather.fetch(grid, date_from, wx_end.strftime("%Y-%m-%d"), raw / "weather")
        if wx_end < pd.Timestamp(date_to):
            notes.append(f"Weather: ERA5 is not out yet after {wx_end:%Y-%m-%d}; later days are blank.")

    pblh = pd.DataFrame()
    if "pblh" not in skip:
        pblh = merra2.fetch(grid, date_from, date_to, raw / "merra2")

    archive = cpcb_live.load_archive(raw / "cpcb_live")
    if not archive.empty and not hours.empty:
        lo, hi = pd.Timestamp(date_from), pd.Timestamp(date_to) + pd.Timedelta(days=1)
        feed = archive[(archive["last_update"] >= lo) & (archive["last_update"] < hi)]
        audit = cpcb_live.audit(feed, hours, sensors)
        if not audit.empty:
            audit.to_parquet(out_dir / "cpcb_audit.parquet", index=False)
            notes += join.audit_summary(audit)

    cell_days, training = join.build(grid, dates, aod_parts, wx, pblh, fires, station_days)
    cell_days.to_parquet(out_dir / "cell_days.parquet", index=False)
    station_days.to_parquet(out_dir / "station_days.parquet", index=False)
    training.to_parquet(out_dir / "training.parquet", index=False)
    report = join.coverage_report(cell_days, station_days, args.region, date_from, date_to, notes)
    (out_dir / "coverage.md").write_text(report)
    print(report)
    log.info("wrote %s", out_dir)
    return 0


def run_daily(args) -> int:
    archive = Path(args.cpcb_archive) if args.cpcb_archive else None
    if archive is not None and not archive.exists():
        log.warning("CPCB archive %s not found; the published AQI check is skipped", archive)
        archive = None
    store = daily.run(args.region, config.STORE_DIR, config.DATA_DIR / "raw", skip=set(args.skip or []),
                      cpcb_archive=archive)
    if not args.no_publish:
        dates = publish.publish(store, args.region, config.SITE_DIR, Path(args.bulletins) / args.region)
        print(f"published {len(dates)} day(s), newest {dates[0] if dates else 'none'}")
    failures = store.state.get("failures", {})
    if failures:
        print("sources that failed this run: " + ", ".join(sorted(failures)))
    if "model" in failures and os.environ.get("GITHUB_ACTIONS"):
        # The run still succeeds (the inputs and site are updated), so say it loudly.
        print(f"::warning title=PM2.5 model not applied::{failures['model']}")
    # Fail the run only if no input at all could be updated.
    inputs_failed = [f for f in failures if f in SOURCES]
    return 1 if inputs_failed and len(inputs_failed) >= len(set(SOURCES) - set(args.skip or [])) else 0


def run_train(args) -> int:
    from . import model

    if args.inputs:
        inputs = [Path(p) for p in args.inputs]  # a missing path the user named is an error
    else:
        default = config.DATA_DIR / "processed"
        inputs = [default] if default.exists() else []
    stores = []
    if not args.no_store:
        grid = Grid(*config.REGIONS[args.region], step=config.GRID_STEP_DEG)
        stores.append(daily.Store(config.STORE_DIR, args.region, grid))
    df = model.load_training(inputs, stores)
    if df.empty:
        raise SystemExit("No training data found. Run week1 for some months (or the daily job) first.")
    b = config.REGIONS[args.region]  # input folders may hold other regions' months too
    df = df[df["lon"].between(b[0], b[2]) & df["lat"].between(b[1], b[3])]
    meta = model.train(df, Path(args.out), args.region)
    print((Path(args.out) / args.region / "report.md").read_text())
    print(f"saved {len(meta['variants'])} model variant(s) to {Path(args.out) / args.region}")
    return 0


def run_check_keys(args) -> int:
    from . import keycheck

    results = keycheck.run()
    text = keycheck.table(results)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("## API keys\n\n" + text + "\n\n" + "❌ refused: the service rejected the key. "
                     "⬜ missing: not set as a repo secret. ⚠️ no answer: the service was down or slow, "
                     "so the key was not tested; run this again later.\n")
    if os.environ.get("GITHUB_ACTIONS"):
        for r in results:
            if r.failed:
                print(f"::error title={r.name} {r.status}::{r.detail}")
            elif r.status != keycheck.OK:
                print(f"::warning title={r.name} {r.status}::{r.detail}")
    return 1 if any(r.failed for r in results) else 0


def run_publish(args) -> int:
    grid = Grid(*config.REGIONS[args.region], step=config.GRID_STEP_DEG)
    store = daily.Store(config.STORE_DIR, args.region, grid)
    dates = publish.publish(store, args.region, config.SITE_DIR, Path(args.bulletins) / args.region)
    print(f"published {len(dates)} day(s)")
    return 0


def run_snapshot(args) -> int:
    key = config.require_env("DATA_GOV_IN_API_KEY")
    archive = Path(args.archive) if args.archive else config.DATA_DIR / "raw" / "cpcb_live"
    try:
        added = cpcb_live.snapshot(key, archive, pollutants=args.pollutants, one_file=args.one_file)
    except cpcb_live.FeedUnavailable as exc:
        # The feed is often slow. A missed hour is recorded as a warning on the
        # run rather than a failure, so a slow hour does not send an email.
        # A refused key still fails the run.
        print(f"::warning title=CPCB feed not saved this hour::{exc}" if os.environ.get("GITHUB_ACTIONS")
              else f"warning: CPCB feed not saved this hour: {exc}")
        return 0
    print(f"{added} new rows")
    return 0


def run_revisions(args) -> int:
    archive = Path(args.archive) if args.archive else config.DATA_DIR / "raw" / "cpcb_live"
    df = cpcb_live.load_archive(archive, pollutant=args.pollutant)
    rev = cpcb_live.revisions(df)
    print("No published value has changed between snapshots." if rev.empty else rev.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    config.load_env()
    p = argparse.ArgumentParser(prog="aqindia")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    w = sub.add_parser("week1", help="fetch one region and period, join onto the grid")
    w.add_argument("--region", default="delhi_ncr", choices=sorted(config.REGIONS))
    w.add_argument("--month", help="YYYY-MM")
    w.add_argument("--from", dest="date_from")
    w.add_argument("--to", dest="date_to")
    w.add_argument("--satellites", nargs="+", default=sorted(config.VIIRS_DB_PRODUCTS),
                   choices=sorted(config.VIIRS_DB_PRODUCTS), help="VIIRS aerosol satellites")
    w.add_argument("--fire-sats", nargs="+", default=sorted(config.FIRMS_SOURCES),
                   choices=sorted(config.FIRMS_SOURCES), help="VIIRS fire satellites")
    w.add_argument("--skip", nargs="*", choices=SOURCES, help="sources to leave out")
    w.add_argument("--delete-swaths", action="store_true",
                   help="delete each satellite file once it is on the grid (saves disk, e.g. on Colab)")
    w.add_argument("--low-cost", action="store_true",
                   help="also use OpenAQ low-cost sensors (not reference monitors)")
    w.set_defaults(func=run_week1)

    d = sub.add_parser("daily", help="update the store for recent days and build the website data")
    d.add_argument("--region", default="delhi_ncr", choices=sorted(config.REGIONS))
    d.add_argument("--skip", nargs="*", choices=SOURCES + ["model"], help="sources (or the model) to leave out")
    d.add_argument("--cpcb-archive", help="folder with the hourly CPCB feed archive")
    d.add_argument("--bulletins", default="bulletins", help="folder where bulletins are kept")
    d.add_argument("--no-publish", action="store_true")
    d.set_defaults(func=run_daily)

    t = sub.add_parser("train", help="train the PM2.5 model and write a report of held-out scores")
    t.add_argument("--region", default="delhi_ncr", choices=sorted(config.REGIONS))
    t.add_argument("--inputs", nargs="*", help="week1 output folders or training.parquet files "
                   "(default: everything under data/processed in this region)")
    t.add_argument("--no-store", action="store_true", help="do not add the daily job's store")
    t.add_argument("--out", default=str(config.MODEL_DIR), help="folder for the models (default models)")
    t.set_defaults(func=run_train)

    k = sub.add_parser("check-keys", help="check that every API key works, with one small request each")
    k.set_defaults(func=run_check_keys)

    pb = sub.add_parser("publish", help="rebuild the website data from the store")
    pb.add_argument("--region", default="delhi_ncr", choices=sorted(config.REGIONS))
    pb.add_argument("--bulletins", default="bulletins")
    pb.set_defaults(func=run_publish)

    s = sub.add_parser("cpcb-snapshot", help="save the current data.gov.in feed")
    s.add_argument("--archive", help="folder for the archive (default data/raw/cpcb_live)")
    s.add_argument("--pollutants", nargs="*", help="keep only these, e.g. PM2.5")
    s.add_argument("--one-file", action="store_true", help="write each snapshot to its own file")
    s.set_defaults(func=run_snapshot)

    r = sub.add_parser("cpcb-revisions", help="list published values that changed or appeared late")
    r.add_argument("--pollutant", default="PM2.5")
    r.add_argument("--archive", help="folder of the archive (default data/raw/cpcb_live)")
    r.set_defaults(func=run_revisions)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
