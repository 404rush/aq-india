"""Active fires from NASA FIRMS, counted per cell and per 50 km area.

Each satellite is kept separate: S-NPP fire data ended in November 2026, so a
sum across satellites would drop by a third with no change on the ground.
NOAA-20 is the reference count (columns without a satellite suffix).
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import cache
from .config import CACHE_MIN_AGE_DAYS, FIRE_RADIUS_CELLS, FIRE_REFERENCE_SAT, FIRMS_SOURCES
from .grid import Grid, box_sum
from .http import Http

log = logging.getLogger(__name__)

BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
AVAIL = "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv"
MAX_DAY_RANGE = 5  # ﹏𓊝﹏
POINT_COLS = ["lat", "lon", "frp", "confidence", "date_local", "sat", "source"]


class FirmsError(RuntimeError):
    pass


def date_chunks(date_from: str, date_to: str, size: int = MAX_DAY_RANGE) -> list[tuple[str, int]]:
    """Split an inclusive date range into (start date, day count) pieces."""
    start, end = pd.Timestamp(date_from), pd.Timestamp(date_to)
    out = []
    while start <= end:
        n = min(size, (end - start).days + 1)
        out.append((start.strftime("%Y-%m-%d"), n))
        start += pd.Timedelta(days=n)
    return out


def padded(grid: Grid, radius: int = FIRE_RADIUS_CELLS) -> Grid:
    """The grid grown by `radius` cells on every side, so the 50 km window of
    an edge cell still sees fires outside the region."""
    pad = radius * grid.step
    return Grid(grid.west - pad, grid.south - pad, grid.east + pad, grid.north + pad, grid.step)


def fetch_chunk(map_key: str, source: str, area: str, day: str, count: int, raw_dir: Path,
                http: Http, min_age: int, version: str = "") -> str:
    """One area request. `version` goes into the cache key; for the archive it
    is the archive's date range, so a reprocessed or extended archive is
    fetched again instead of being served from old files."""
    end = pd.Timestamp(day) + pd.Timedelta(days=count - 1)
    path = raw_dir / f"{source}_{day}_{count}_{cache.key(area, version)}.csv"
    text = cache.read(path)
    if text is not None:
        return text
    resp = http.get(f"{BASE}/{map_key}/{source}/{area}/{count}/{day}")
    if resp.status_code >= 400:
        raise FirmsError(f"FIRMS {source} {day}: HTTP {resp.status_code}")
    text = resp.text
    if not text.lstrip().lower().startswith("latitude"):
        # FIRMS answers some errors with HTTP 200 and a message.
        msg = text.strip()[:200]
        if "map_key" in msg.lower() or "invalid key" in msg.lower():
            raise SystemExit(f"FIRMS refused the request: {msg}")
        raise FirmsError(f"FIRMS {source} {day}: {msg}")
    cache.write(path, text, end, min_age)
    return text


def parse_csv(text: str, sat: str, source: str) -> pd.DataFrame:
    if not text.strip():
        return pd.DataFrame(columns=POINT_COLS)
    df = pd.read_csv(io.StringIO(text), dtype={"acq_time": str, "confidence": str})
    if df.empty:
        return pd.DataFrame(columns=POINT_COLS)
    hhmm = df["acq_time"].str.zfill(4)
    t_utc = pd.to_datetime(df["acq_date"] + " " + hhmm, format="%Y-%m-%d %H%M")
    return pd.DataFrame(
        {
            "lat": df["latitude"].astype(float),
            "lon": df["longitude"].astype(float),
            "frp": pd.to_numeric(df.get("frp"), errors="coerce"),
            # VIIRS confidence is n / l / h (nominal, low, high).
            "confidence": df["confidence"].astype(str).str.lower().str[0],
            "date_local": (t_utc + pd.Timedelta(hours=5, minutes=30)).dt.normalize(),
            "sat": sat,
            "source": source,
        }
    )


def availability(map_key: str, http: Http) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """First and last UTC date each FIRMS source holds, from its own
    data-availability service. Asked fresh on every run, since the ranges move."""
    resp = http.get(f"{AVAIL}/{map_key}/ALL")
    text = resp.text if resp.status_code < 400 else ""
    if not text.strip():
        raise SystemExit(f"FIRMS data availability failed (HTTP {resp.status_code})")
    if "," not in text.strip().splitlines()[0]:
        raise SystemExit(f"FIRMS refused the request: {text.strip()[:200]}")
    df = pd.read_csv(io.StringIO(text))

    def column(*words):
        for c in df.columns:
            if any(w in c.lower() for w in words):
                return c
        raise SystemExit(f"Unexpected FIRMS availability columns: {list(df.columns)}")

    id_col, lo_col, hi_col = column("id", "source", "sensor"), column("min", "start"), column("max", "end")
    return {str(r[id_col]).strip(): (pd.Timestamp(r[lo_col]).normalize(), pd.Timestamp(r[hi_col]).normalize())
            for _, r in df.iterrows()}


def plan(sp: str, nrt: str, avail: dict, utc_days: pd.DatetimeIndex) -> dict[pd.Timestamp, str | None]:
    """Which source covers each UTC day: the archive where it exists, else
    near real time, else nothing (the day stays blank). The last NRT day is
    usually today, with overpasses still to come, so it is not counted."""
    out = {}
    for d in utc_days:
        out[d] = None
        for src in (sp, nrt):
            lo, hi = avail.get(src, (None, None))
            if src == nrt and hi is not None:
                hi = hi - pd.Timedelta(days=1)
            if lo is not None and lo <= d <= hi:
                out[d] = src
                break
    return out


def runs(day_source: dict) -> list[tuple[str, str, int]]:
    """Group consecutive days with the same source into (source, start, n)
    requests of at most MAX_DAY_RANGE days."""
    out = []
    for src, group in _consecutive(day_source):
        if src is None:
            continue
        for start, n in date_chunks(group[0].strftime("%Y-%m-%d"), group[-1].strftime("%Y-%m-%d")):
            out.append((src, start, n))
    return out


def _consecutive(day_source: dict):
    days = sorted(day_source)
    group, src = [], None
    for d in days:
        if group and day_source[d] != src:
            yield src, group
            group = []
        src = day_source[d]
        group.append(d)
    if group:
        yield src, group


def fetch(map_key: str, grid: Grid, date_from: str, date_to: str, raw_dir: Path,
          sats: list[str] | None = None, http: Http | None = None) -> tuple[pd.DataFrame, dict]:
    """Fire points for the padded region, and the India dates each satellite
    could not supply (they stay blank, never zero).

    Each day is taken from the archive (SP) if FIRMS says the archive covers
    it, else from near real time (NRT) if that covers it, else it is missing.
    An empty answer inside a covered range means no fires. Requests start one
    UTC day early: the first India day begins at 18:30 UTC the day before.
    """
    http = http or Http(min_interval=1.0)
    raw_dir.mkdir(parents=True, exist_ok=True)
    pg = padded(grid)
    area = f"{pg.west:.2f},{pg.south:.2f},{pg.east:.2f},{pg.north:.2f}"
    utc_days = pd.date_range(pd.Timestamp(date_from) - pd.Timedelta(days=1), date_to, freq="D")
    avail = availability(map_key, http)
    frames, missing = [], {}
    for sat in sats or list(FIRMS_SOURCES):
        sp, nrt = FIRMS_SOURCES[sat]
        day_source = plan(sp, nrt, avail, utc_days)
        gone = [d for d, src in day_source.items() if src is None]
        for src, day, count in runs(day_source):
            age = CACHE_MIN_AGE_DAYS["firms_sp" if src == sp else "firms_nrt"]
            version = ""
            if src == sp:
                # The archive's start date marks its version. Chunks close to
                # its end are also tied to the end date, since those are the
                # dates that change when the archive is extended.
                lo, hi = avail[src]
                near_end = (hi - pd.Timestamp(day)).days < 120
                version = f"{lo:%Y%m%d}" + (f"_{hi:%Y%m%d}" if near_end else "")
            try:
                text = fetch_chunk(map_key, src, area, day, count, raw_dir, http, age, version)
            except FirmsError as exc:
                log.warning("%s", exc)
                gone += list(pd.date_range(day, periods=count))
                continue
            frames.append(parse_csv(text, sat, src))
        # A missing UTC day leaves gaps in two India days.
        missing[sat] = {d for g in gone for d in (g, g + pd.Timedelta(days=1))}
        if gone:
            log.info("FIRMS %s: no source covers %d UTC day(s)", sat, len(gone))
    frames = [f for f in frames if not f.empty]
    pts = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=POINT_COLS)
    return pts, missing


def grid_fires(fires: pd.DataFrame, grid: Grid, dates: pd.DatetimeIndex,
               missing: dict | None = None, sats: list[str] | None = None) -> pd.DataFrame:
    """Per cell and day and satellite: fires in the cell, fires within about
    50 km (a square window of 11 x 11 cells), and their total FRP.

    Low-confidence detections are dropped. Days a satellite could not supply
    are NaN for that satellite. Wind direction is not used yet.
    """
    missing = missing or {}
    sats = sats or sorted(set(fires["sat"])) or [FIRE_REFERENCE_SAT]
    r = FIRE_RADIUS_CELLS
    pg = padded(grid, r)
    cells = grid.cells()
    fires = fires[fires["confidence"] != "l"].copy()
    fires["pcell"] = pg.cell_id(fires["lat"].to_numpy(float), fires["lon"].to_numpy(float))
    fires = fires[fires["pcell"] >= 0]
    out = []
    for d in dates:
        frame = pd.DataFrame({"cell_id": cells["cell_id"], "date": d})
        for sat in sats:
            day = fires[(fires["date_local"] == d) & (fires["sat"] == sat)]
            count = np.zeros((pg.ny, pg.nx))
            frp = np.zeros((pg.ny, pg.nx))
            if not day.empty:
                rr = (day["pcell"] // pg.nx).to_numpy()
                cc = (day["pcell"] % pg.nx).to_numpy()
                np.add.at(count, (rr, cc), 1)
                np.add.at(frp, (rr, cc), day["frp"].fillna(0).to_numpy(float))
            inner = (slice(r, r + grid.ny), slice(r, r + grid.nx))
            cols = {
                f"fires_cell_{sat}": count[inner].ravel(),
                f"fires_50km_{sat}": box_sum(count, r)[inner].ravel().round(),
                f"frp_50km_{sat}": box_sum(frp, r)[inner].ravel(),
            }
            gone = d in missing.get(sat, set())
            for k, v in cols.items():
                frame[k] = np.nan if gone else v
        out.append(frame)
    table = pd.concat(out, ignore_index=True)
    ref = FIRE_REFERENCE_SAT if FIRE_REFERENCE_SAT in sats else sats[0]
    for base in ["fires_cell", "fires_50km", "frp_50km"]:
        table[base] = table[f"{base}_{ref}"]
    return table
