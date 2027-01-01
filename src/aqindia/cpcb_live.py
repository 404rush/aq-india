"""Hourly archive and audit of the CPCB live AQI feed on data.gov.in.

What the feed holds: for each station and pollutant, the latest hour only,
as AQI sub-index values (min, max and average), not concentrations. A CO
entry of "111" is an index number; CO in Delhi is a few mg/m3. CPCB computes
the PM index from a 24-hour average. So this feed is not used for training.
It is kept because it is what the government publishes, and that can be
checked:

  * revisions   a published value that later changes or vanishes
  * audit       the published PM2.5 index against the index recomputed from
                OpenAQ's hourly concentrations for the same station. OpenAQ
                mirrors CPCB's own monitors, so this is a consistency check
                (does the published index match the hourly data behind it?),
                not an independent measurement

The only way to build a history is to save the feed every hour, so run
`snapshot` from cron.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import DATA_GOV_IN_RESOURCE, SAME_SITE_KM
from .grid import haversine_km
from .http import Http

log = logging.getLogger(__name__)

BASE = "https://api.data.gov.in/resource"
PAGE_LIMIT = 100  # ﹏𓊝﹏

KEY_COLS = ["station", "pollutant_id", "last_update"]
FRAME_COLS = ["state", "city", "station", "lat", "lon", "pollutant_id", "last_update",
              "index_min", "index_max", "index_avg", "fetched_at_utc"]

# India National AQI breakpoints for PM2.5 (24-hour mean, ug/m3) and the
# sub-index range each maps to. Above 380 ug/m3 the index is capped at 500.
PM25_BREAKS = [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
               (90, 120, 200, 300), (120, 250, 300, 400), (250, 380, 400, 500)]
MIN_HOURS_FOR_INDEX = 16  # CPCB needs at least 16 of 24 hours for a PM index


class FeedUnavailable(RuntimeError):
    """data.gov.in did not answer. Its API is often slow; one missed hour is
    expected now and then and is not a reason to fail loudly."""


def fetch_records(api_key: str, http: Http | None = None, pollutant: str | None = None) -> list[dict]:
    """All records of the live feed, optionally for one pollutant only.

    Filtering on the server (PM2.5 is about 560 of some 3,900 records) and
    small pages keep each request quick, because slow answers time out. If a
    later page fails, the pages already fetched are kept.
    """
    http = http or Http(min_interval=0.5, max_retries=2, timeout=(15, 120))
    params = {"api-key": api_key, "format": "json", "limit": PAGE_LIMIT}
    if pollutant:
        params["filters[pollutant_id]"] = pollutant
    out: list[dict] = []
    offset, total = 0, 0
    while True:
        try:
            resp = http.get(f"{BASE}/{DATA_GOV_IN_RESOURCE}", params={**params, "offset": offset})
        except (requests.ConnectionError, requests.Timeout) as exc:
            if out:
                log.warning("data.gov.in: page at offset %d failed (%s); keeping the %d records fetched",
                            offset, type(exc).__name__, len(out))
                break
            raise FeedUnavailable(f"data.gov.in did not answer ({type(exc).__name__})") from exc
        if resp.status_code in (401, 403):
            raise SystemExit(f"data.gov.in refused the API key (HTTP {resp.status_code})")
        if resp.status_code >= 500:
            if out:
                log.warning("data.gov.in: HTTP %s at offset %d; keeping the %d records fetched",
                            resp.status_code, offset, len(out))
                break
            raise FeedUnavailable(f"data.gov.in answered HTTP {resp.status_code}")
        resp.raise_for_status()
        body = resp.json()
        if "records" not in body:
            msg = str(body.get("message") or body.get("error") or body)[:200]
            if "key" in msg.lower():
                raise SystemExit(f"data.gov.in refused the API key: {msg}")
            raise FeedUnavailable(f"data.gov.in answered without records: {msg}")
        records = body.get("records") or []
        out.extend(records)
        total = int(body.get("total") or 0)
        offset += len(records)
        if not records or offset >= total:
            break
    if total and len(out) < total:
        log.warning("data.gov.in returned %d of %d records", len(out), total)
    return out


def records_to_frame(records: list[dict], fetched_at: datetime | None = None) -> pd.DataFrame:
    """Clean raw records. Every value arrives as a string; 'NA' means missing."""
    fetched_at = fetched_at or datetime.now(timezone.utc)
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return pd.DataFrame(columns=FRAME_COLS)
    df = df.rename(columns={"latitude": "lat", "longitude": "lon", "min_value": "index_min",
                            "max_value": "index_max", "avg_value": "index_avg"})
    for col in ["lat", "lon", "index_min", "index_max", "index_avg"]:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    # India local time, day first: 27-12-2026 05:00:00
    df["last_update"] = pd.to_datetime(df["last_update"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
    df["pollutant_id"] = df["pollutant_id"].astype(str).str.strip()
    df["station"] = df["station"].astype(str).str.strip()
    df["fetched_at_utc"] = pd.Timestamp(fetched_at).tz_convert("UTC").tz_localize(None)
    for col in FRAME_COLS:
        if col not in df:
            df[col] = pd.NA
    return df[FRAME_COLS].dropna(subset=["last_update"])


def append_to_archive(df: pd.DataFrame, archive_dir: Path) -> int:
    """Add new rows to monthly parquet files and return how many were added.

    Nothing is overwritten. If a later snapshot reports a different value (or
    none) for the same station and hour, both rows are kept.
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    for month, part in df.groupby(df["last_update"].dt.strftime("%Y-%m")):
        path = archive_dir / f"cpcb_live_{month}.parquet"
        old = pd.read_parquet(path) if path.exists() else part.iloc[0:0]
        merged = pd.concat([old, part], ignore_index=True) if len(old) else part
        merged = merged.drop_duplicates(subset=KEY_COLS + ["index_avg"], keep="first")
        added += len(merged) - len(old)
        merged.sort_values(KEY_COLS + ["fetched_at_utc"]).to_parquet(path, index=False)
    return added


def write_snapshot(df: pd.DataFrame, archive_dir: Path, fetched_at: datetime | None = None) -> Path:
    """Save one snapshot as its own small file. Nothing is ever rewritten,
    which keeps a git-based archive from growing with every hour."""
    t = pd.Timestamp(fetched_at or datetime.now(timezone.utc))
    folder = archive_dir / t.strftime("%Y-%m")  # one folder per month keeps listings short
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"cpcb_live_snap_{t:%Y-%m-%dT%H%M}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_archive(archive_dir: Path, pollutant: str | None = "PM2.5") -> pd.DataFrame:
    files = sorted(Path(archive_dir).rglob("cpcb_live_*.parquet"))
    if not files:
        return pd.DataFrame(columns=FRAME_COLS)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Snapshot files repeat a station-hour until the feed moves on; keep the
    # first time each published value was seen.
    df = df.sort_values("fetched_at_utc").drop_duplicates(KEY_COLS + ["index_avg"], keep="first")
    return df if pollutant is None else df[df["pollutant_id"] == pollutant]


def revisions(df: pd.DataFrame) -> pd.DataFrame:
    """Station-hours whose published value changed, appeared late, or vanished."""
    counts = df.groupby(KEY_COLS)["index_avg"].nunique(dropna=False)
    changed = counts[counts > 1].index
    if len(changed) == 0:
        return df.iloc[0:0]
    rev = df.set_index(KEY_COLS).loc[changed].reset_index()
    return rev.sort_values(KEY_COLS + ["fetched_at_utc"]).reset_index(drop=True)


def first_published(df: pd.DataFrame) -> pd.DataFrame:
    """One row per station-hour: the first non-missing value published, with
    a note of whether it arrived late or changed afterwards."""
    d = df.sort_values("fetched_at_utc").assign(_was_missing=lambda x: x["index_avg"].isna())
    g = d.groupby(KEY_COLS)
    out = g.agg(index_avg=("index_avg", "first"),  # 'first' skips missing values
                first_was_missing=("_was_missing", "first"),  # a bool column has none to skip
                lat=("lat", "first"), lon=("lon", "first"),
                first_seen=("fetched_at_utc", "min"))
    out["revised"] = g["index_avg"].nunique(dropna=False) > 1
    out["late_value"] = out["first_was_missing"] & out["index_avg"].notna()
    return out.drop(columns="first_was_missing").reset_index()


def pm25_to_index(conc) -> np.ndarray:
    c = np.asarray(conc, dtype="float64")
    out = np.full(c.shape, np.nan)
    for lo, hi, ilo, ihi in PM25_BREAKS:
        m = (c >= lo) & (c <= hi) & np.isnan(out)
        out[m] = ilo + (c[m] - lo) * (ihi - ilo) / (hi - lo)
    out[c > PM25_BREAKS[-1][1]] = 500.0
    return out


def index_to_pm25(index) -> np.ndarray:
    """24-hour mean concentration implied by a PM2.5 sub-index. An index of
    500 only says 380 or more, so it returns NaN there."""
    x = np.asarray(index, dtype="float64")
    out = np.full(x.shape, np.nan)
    for lo, hi, ilo, ihi in PM25_BREAKS:
        m = (x >= ilo) & (x <= ihi) & np.isnan(out)
        out[m] = lo + (x[m] - ilo) * (hi - lo) / (ihi - ilo)
    out[x >= 500] = np.nan
    return out


def audit(feed: pd.DataFrame, openaq_hours: pd.DataFrame, openaq_sensors: pd.DataFrame) -> pd.DataFrame:
    """Published PM2.5 index against the index recomputed from OpenAQ hours.

    Assumes `last_update` is the end of the 24-hour window, so the window
    holds the hours that start in [last_update - 24 h, last_update); the
    hours must therefore reach back one day before the first published hour.
    Only stations within 300 m of an OpenAQ sensor are compared; the others
    are listed in the result's attrs["unmatched_stations"].
    """
    cols = ["station", "sensor_id", "last_update", "index_published", "index_recomputed",
            "hours_in_window", "ratio", "revised", "late_value"]
    pub = first_published(feed)
    pub = pub[pub["pollutant_id"] == "PM2.5"] if "pollutant_id" in pub else pub
    if pub.empty or openaq_hours.empty:
        return pd.DataFrame(columns=cols)
    sites = pub.drop_duplicates("station")[["station", "lat", "lon"]].dropna()
    sens = openaq_sensors.dropna(subset=["lat", "lon"])
    if sites.empty or sens.empty:
        return pd.DataFrame(columns=cols)
    d = haversine_km(sites["lat"].to_numpy()[:, None], sites["lon"].to_numpy()[:, None],
                     sens["lat"].to_numpy()[None, :], sens["lon"].to_numpy()[None, :])
    match = {}
    for i, st in enumerate(sites["station"]):
        j = int(np.argmin(d[i]))
        if d[i, j] <= SAME_SITE_KM:
            match[st] = int(sens["sensor_id"].iloc[j])
    rows = []
    hours = openaq_hours.dropna(subset=["pm25"]).set_index("time_local").sort_index()
    for st, sid in match.items():
        series = hours[hours["sensor_id"] == sid]["pm25"]
        for _, r in pub[pub["station"] == st].iterrows():
            end = r["last_update"]
            window = series[(series.index >= end - pd.Timedelta(hours=24)) & (series.index < end)]
            n = len(window)
            recomputed = float(pm25_to_index([window.mean()])[0]) if n >= MIN_HOURS_FOR_INDEX else np.nan
            ratio = r["index_avg"] / recomputed if recomputed and recomputed == recomputed else np.nan
            rows.append((st, sid, end, r["index_avg"], recomputed, n, ratio, r["revised"], r["late_value"]))
    out = pd.DataFrame(rows, columns=cols)
    out.attrs["unmatched_stations"] = sorted(set(sites["station"]) - set(match))
    return out


def snapshot(api_key: str, archive_dir: Path, pollutants: list[str] | None = None,
             one_file: bool = False) -> int:
    """Save the current feed. `pollutants` keeps only those (PM2.5 is what the
    audit uses). `one_file` writes each snapshot to its own file instead of
    merging into monthly files."""
    one = pollutants[0] if pollutants and len(pollutants) == 1 else None
    df = records_to_frame(fetch_records(api_key, pollutant=one))
    if pollutants:
        df = df[df["pollutant_id"].isin(pollutants)]
    if one_file:
        write_snapshot(df, archive_dir)
        added = len(df)
    else:
        added = append_to_archive(df, archive_dir)
    log.info("data.gov.in: %d records kept, %d new rows", len(df), added)
    return added
