"""The daily job behind the website.

Each source arrives on its own schedule, so the job keeps a small store of
processed tables (in the repo) and fills each day in as data turns up:

  ground stations  fetched again for the last 14 days on every run, because
                   the checks compare each day with the days around it and
                   late readings keep arriving
  fires            fetched again for the last 14 days (NRT is replaced by
                   the archive over time)
  aerosol (VIIRS)  tried for the last 10 days until a day has swaths; near
                   real time first, then the standard product replaces it
  weather (ERA5)   filled in once published, about 5 days late
  boundary layer   filled in once MERRA-2 is published, a few weeks late
  CPCB audit       from the hourly archive, when one is supplied

A day is never marked as done for a source until that source has delivered
it, and what is still missing is listed in the bulletin.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import checks, config, cpcb_live, firms, join, merra2, openaq, viirs, weather
from .grid import Grid

log = logging.getLogger(__name__)

KEYS = ["cell_id", "date"]  # ﹏𓊝﹏
STATION_COLS = join.STATION_COLS + ["site_id"]


def today_ist(now: datetime | None = None) -> pd.Timestamp:
    now = now or datetime.now(timezone.utc)
    return (pd.Timestamp(now).tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=5, minutes=30)).normalize()


# The live record: the first estimate the site published for each cell-day,
# kept unchanged, so it can be scored against monitors once their readings
# arrive. It holds the check estimate (shifted only by monitors in other
# cells), which is the one that can be scored fairly at a monitored cell.
LIVE_COLS = ["cell_id", "date", "published", "model_data_to", "model_trained", "pm25_model",
             "pm25_est", "pm25_check", "pm25_check_lo", "pm25_check_hi"]


class Store:
    """Processed tables for one region, kept as small parquet files."""

    def __init__(self, root: Path, region: str, grid: Grid):
        self.dir = Path(root) / region
        self.region = region
        self.grid = grid
        self.cells = self._read("cell_days", pd.DataFrame(columns=KEYS))
        self.stations = self._read("station_days", join.empty_station_days().assign(site_id=pd.Series(dtype=object)))
        self.audit = self._read("cpcb_audit", pd.DataFrame())
        self.live = self._read("live_log", pd.DataFrame(columns=LIVE_COLS))
        path = self.dir / "state.json"
        self.state = json.loads(path.read_text()) if path.exists() else {"aod": {}}

    def _read(self, name, empty):
        files = sorted(self.dir.glob(f"{name}_*.parquet"))
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else empty

    def _write(self, name: str, df: pd.DataFrame, date_col: str, sort: list[str]) -> None:
        """One file per month, so a daily commit only changes recent months
        and the repo history stays small."""
        for old in self.dir.glob(f"{name}_*.parquet"):
            old.unlink()
        if df.empty:
            return
        month = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m")
        for m, part in df.groupby(month):
            part.sort_values(sort).to_parquet(self.dir / f"{name}_{m}.parquet", index=False)

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._write("cell_days", self.cells, "date", KEYS)
        self._write("station_days", self.stations, "date", ["date", "station_id"])
        self._write("cpcb_audit", self.audit, "last_update", ["last_update", "station"])
        self._write("live_log", self.live, "date", KEYS)
        (self.dir / "state.json").write_text(json.dumps(self.state, indent=1, sort_keys=True))

    def upsert_cells(self, part: pd.DataFrame, cols: list[str]) -> None:
        """Write these columns for these cell-days. Missing values in `part`
        overwrite, so a value that turns out to be unknown becomes blank."""
        if part is None or part.empty:
            return
        part = part.copy()
        part["date"] = pd.to_datetime(part["date"])
        base = self.cells.copy()
        if not base.empty:
            base["date"] = pd.to_datetime(base["date"])
        new_days = sorted(set(part["date"]) - set(base["date"] if not base.empty else []))
        if new_days:
            add = join.base_table(self.grid, pd.DatetimeIndex(new_days))
            base = pd.concat([base, add], ignore_index=True) if not base.empty else add
        b = base.set_index(KEYS)
        p = part.set_index(KEYS)
        new = p.reindex(b.index)
        hit = b.index.isin(p.index)
        for c in cols:
            old = b[c] if c in b else pd.Series(np.nan, index=b.index)
            # Whole-column assignment with an explicit numeric type: setting
            # values into part of a column is refused by pandas 3 whenever
            # the two dtypes differ (an all-missing column can be "object").
            b[c] = pd.to_numeric(new[c].where(hit, old), errors="coerce").astype("float64")
        self.cells = b.reset_index()

    def log_live(self, est: pd.DataFrame, meta: dict, published: pd.Timestamp) -> int:
        """Add cell-days estimated for the first time; never change old rows."""
        new = est[est["pm25_est"].notna()].assign(
            published=pd.Timestamp(published), model_data_to=pd.Timestamp(meta["data_to"]),
            model_trained=str(meta["trained_utc"]), date=lambda d: pd.to_datetime(d["date"]))[LIVE_COLS]
        if not self.live.empty:
            seen = pd.MultiIndex.from_frame(self.live[KEYS].assign(date=lambda d: pd.to_datetime(d["date"])))
            new = new[~pd.MultiIndex.from_frame(new[KEYS]).isin(seen)]
        if len(new):
            self.live = pd.concat([self.live, new], ignore_index=True) if len(self.live) else new.reset_index(drop=True)
        return len(new)

    def replace_stations(self, rows: pd.DataFrame, dates: pd.DatetimeIndex) -> None:
        keep = self.stations[~pd.to_datetime(self.stations["date"]).isin(dates)]
        rows = rows.reindex(columns=STATION_COLS)
        self.stations = pd.concat([keep, rows], ignore_index=True) if len(keep) else rows

    def trim(self, keep_days: int, last: pd.Timestamp) -> None:
        first = last - pd.Timedelta(days=keep_days - 1)
        self.cells = self.cells[pd.to_datetime(self.cells["date"]) >= first]
        self.stations = self.stations[pd.to_datetime(self.stations["date"]) >= first]
        if not self.audit.empty:
            self.audit = self.audit[pd.to_datetime(self.audit["last_update"]) >= first]
        if not self.live.empty:
            self.live = self.live[pd.to_datetime(self.live["date"]) >= first]
        self.state["aod"] = {d: v for d, v in self.state.get("aod", {}).items() if pd.Timestamp(d) >= first}


def _days(last: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    return pd.date_range(last - pd.Timedelta(days=n - 1), last, freq="D")


def _s(d) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def _missing_days(store: Store, col: str, days: pd.DatetimeIndex) -> list[pd.Timestamp]:
    if store.cells.empty or col not in store.cells:
        return list(days)
    c = store.cells
    have = set(pd.to_datetime(c.loc[c[col].notna(), "date"]))
    return [d for d in days if d not in have]


def update_ground(store: Store, bbox, days, raw: Path, cpcb_archive: Path | None, low_cost=False) -> None:
    key = config.require_env("OPENAQ_API_KEY")
    first, last = days[0], days[-1]
    sensors, hours = openaq.fetch(key, bbox, _s(first - pd.Timedelta(days=1)), _s(last), raw / "openaq",
                                  low_cost=low_cost)
    known = store.stations[pd.to_datetime(store.stations["date"]).isin(days)]["station_id"].nunique()
    if known >= 3 and len(sensors) < 0.5 * known:
        # More likely an outage than half the monitors closing overnight; keep
        # what is stored rather than wiping two weeks of station rows.
        raise RuntimeError(f"OpenAQ listed {len(sensors)} PM2.5 sensors, against {known} stored; not replacing")
    st = store.stations
    stored_with_data = st[pd.to_datetime(st["date"]).isin(days) & (st["n_hours"] > 0)]["station_id"].nunique()
    fetched_with_data = hours.dropna(subset=["pm25"])["sensor_id"].nunique()
    if stored_with_data >= 3 and fetched_with_data < 0.5 * stored_with_data:
        raise RuntimeError(f"OpenAQ returned hourly data for {fetched_with_data} sensors, against "
                           f"{stored_with_data} stored; not replacing")
    meta = pd.DataFrame({"station_id": "openaq:" + sensors["sensor_id"].astype(str), "station": sensors["station"],
                         "lat": sensors["lat"], "lon": sensors["lon"]})
    window = hours[hours["time_local"] >= first].assign(
        station_id=lambda d: "openaq:" + d["sensor_id"].astype(str))
    every = checks.check(window, meta, _s(first), _s(last)).merge(meta, on="station_id", how="left")
    every = join.assign_sites(every.assign(source="openaq")[join.STATION_COLS])
    store.replace_stations(every, days)  # all sensors, for the station check page
    daily = join.drop_duplicate_sites(every)  # one per site, for the map

    sd = join.station_cells(daily, store.grid) if len(daily) else daily
    summary = join.cell_station_summary(sd)
    window_cells = join.base_table(store.grid, days)[KEYS]
    summary = window_cells.merge(summary, on=KEYS, how="left")
    summary["n_stations"] = summary["n_stations"].fillna(0).astype(int)
    summary["n_usable"] = summary["n_usable"].fillna(0).astype(int)
    store.upsert_cells(summary, ["n_stations", "n_usable", "pm25_obs"])

    if cpcb_archive is not None and not hours.empty:
        archive = cpcb_live.load_archive(cpcb_archive)
        lo, hi = first, last + pd.Timedelta(days=1)
        feed = archive[(archive["last_update"] >= lo) & (archive["last_update"] < hi)]
        audit = cpcb_live.audit(feed, hours, sensors)
        if not audit.empty:
            old = store.audit
            if not old.empty:
                old = old[(pd.to_datetime(old["last_update"]) < lo) | (pd.to_datetime(old["last_update"]) >= hi)]
            store.audit = pd.concat([old, audit], ignore_index=True) if len(old) else audit
            store.audit.attrs = {}
            store.state["audit_unmatched"] = audit.attrs.get("unmatched_stations", [])


def update_fires(store: Store, days, raw: Path) -> None:
    key = config.require_env("FIRMS_MAP_KEY")
    points, missing = firms.fetch(key, store.grid, _s(days[0]), _s(days[-1]), raw / "firms")
    fires = firms.grid_fires(points, store.grid, days, missing, sats=list(config.FIRMS_SOURCES))
    store.upsert_cells(fires, [c for c in fires.columns if c not in KEYS])


def aod_day_status(entry) -> str:
    """Summary of one day's per-satellite aerosol state for the site."""
    if isinstance(entry, str):  # older store format
        return entry
    kinds = set((entry or {}).values())
    if "nrt" in kinds:
        return "nrt"
    if "standard" in kinds:
        return "standard"
    if "error" in kinds:  # nothing delivered and at least one request failed
        return "error"
    return "pending"


def update_aod(store: Store, bbox, days, raw: Path, satellites: list[str]) -> None:
    """For each recent day, try every satellite that has no standard-product
    swaths yet: the standard product first, else the near real time copy
    (once). A satellite stays open until its standard product arrives or the
    day leaves the look-back window. Raises if every attempt failed, so the
    failure is reported instead of looking like "not published yet"."""
    state = store.state.setdefault("aod", {})
    attempts = errors = delivered = 0
    for d in days:
        day = _s(d)
        entry = state.get(day)
        entry = dict(entry) if isinstance(entry, dict) else {}
        parts = []
        for sat in satellites:
            if entry.get(sat) == "standard":
                continue
            for nrt in (False, True):
                if nrt and entry.get(sat) == "nrt":
                    break  # already have the near real time copy
                attempts += 1
                try:
                    files = viirs.search_and_download(sat, bbox, day, day, raw / "viirs" / sat, nrt=nrt)
                except Exception as exc:
                    errors += 1
                    log.warning("VIIRS %s %s%s: %s", sat, day, " NRT" if nrt else "", exc)
                    entry[sat] = entry.get(sat) if entry.get(sat) in ("nrt",) else "error"
                    break
                if files:
                    g = viirs.grid_files(files, store.grid, sat)
                    parts.append(g[g["date"] == d])
                    entry[sat] = "nrt" if nrt else "standard"
                    delivered += 1
                    for f in files:  # swaths are large; the grid keeps what is needed
                        Path(f).unlink(missing_ok=True)
                    break
                if entry.get(sat) not in ("nrt",):
                    entry[sat] = "none"
        state[day] = entry
        if parts:
            got = join.base_table(store.grid, pd.DatetimeIndex([d]))[KEYS]
            for p in parts:
                got = got.merge(p, on=KEYS, how="left")
            sat_cols = [c for c in got.columns if c.startswith("aod_")]
            store.upsert_cells(got, sat_cols)
        _recombine_aod(store, d, satellites)
    if errors and not delivered:
        raise RuntimeError(f"{errors} of {attempts} VIIRS requests failed and none delivered; "
                           "check the Earthdata login and LAADS status")


def _recombine_aod(store: Store, d: pd.Timestamp, satellites: list[str]) -> None:
    """Rebuild the combined AOD of a day from the stored per-satellite values."""
    c = store.cells
    if c.empty:
        return
    rows = c[pd.to_datetime(c["date"]) == d]
    sats = [s for s in satellites if f"aod_n_{s}" in rows]
    if rows.empty or not sats:
        return
    parts = [rows[KEYS + [f"aod_{s}", f"aod_n_{s}"]] for s in sats]
    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p, on=KEYS)
    combined = join.combine_aod([merged])[KEYS + ["aod", "aod_n", "aod_sats"]]
    store.upsert_cells(combined, ["aod", "aod_n", "aod_sats"])


def update_weather(store: Store, today: pd.Timestamp, raw: Path) -> None:
    newest = today - pd.Timedelta(days=6)
    todo = _missing_days(store, "t2m", _days(newest, config.DAILY_WEATHER_DAYS))
    if not todo:
        return
    wx = weather.fetch(store.grid, _s(min(todo)), _s(max(todo)), raw / "weather")
    wx = wx[pd.to_datetime(wx["date"]).isin(todo)]
    store.upsert_cells(wx, [c for c in wx.columns if c not in KEYS])


def update_pblh(store: Store, last: pd.Timestamp, raw: Path) -> None:
    todo = _missing_days(store, "blh_mean", _days(last, config.DAILY_PBLH_DAYS))
    if not todo:
        return
    p = merra2.fetch(store.grid, _s(min(todo)), _s(max(todo)), raw / "merra2")
    if p.empty:
        return
    p = p[pd.to_datetime(p["date"]).isin(todo) & p["blh_mean"].notna()]
    store.upsert_cells(p, ["blh_mean", "blh_min"])


def monitors(store: Store) -> pd.DataFrame:
    """Usable station-days, placed at the centre of their cell (as in training)."""
    if store.stations.empty:
        return pd.DataFrame(columns=["date", "cell_id", "site_id", "lat", "lon", "pm25"])
    sd = join.station_cells(join.drop_duplicate_sites(store.stations), store.grid)
    sd = sd[sd["usable"].astype(bool) & sd["pm25"].notna()]
    centres = store.grid.cells()[["cell_id", "lat", "lon"]]
    return (sd[["date", "cell_id", "site_id", "pm25"]].assign(date=lambda d: pd.to_datetime(d["date"]))
            .merge(centres, on="cell_id"))


def update_estimates(store: Store, model_dir: Path, today: pd.Timestamp | None = None) -> bool:
    """PM2.5 estimates for every cell-day the store holds, if a model has been
    trained for the region. All days are redone, since late inputs (weather,
    boundary layer height, monitor readings) improve them; the first estimate
    of each cell-day is also kept unchanged in the live record. Without a
    working model, old estimates are removed rather than left to go stale."""
    from . import model

    def clear():
        store.cells = store.cells.drop(columns=[c for c in model.ESTIMATE_COLS if c in store.cells])
        store.state.pop("model", None)

    try:
        loaded = model.load(model_dir, store.region)
        if loaded is None or store.cells.empty:
            clear()
            return False
        est = model.predict_cells(model.place_time(store.cells, store.grid), loaded, monitors(store))
        store.cells = store.cells.drop(columns=[c for c in model.ESTIMATE_COLS if c in store.cells])
        store.upsert_cells(est, model.ESTIMATE_COLS)
    except Exception:
        clear()
        raise
    meta = loaded[0]
    store.log_live(est, meta, today if today is not None else today_ist())
    store.state["model"] = {k: meta.get(k) for k in ("trained_utc", "data_from", "data_to", "rows", "sites", "months")}
    return True


def _where(exc: BaseException) -> str:
    """The last line of this project's code in the traceback, so a failure
    recorded in the store says where it happened."""
    import traceback

    frames = [f for f in traceback.extract_tb(exc.__traceback__) if "aqindia" in f.filename]
    if not frames:
        return ""
    f = frames[-1]
    return f" (at {Path(f.filename).name}:{f.lineno} in {f.name})"


def run(region: str, store_root: Path, raw: Path, skip: set[str] | None = None,
        cpcb_archive: Path | None = None, now: datetime | None = None,
        satellites: list[str] | None = None, model_dir: Path | None = None) -> Store:
    skip = skip or set()
    bbox = config.REGIONS[region]
    grid = Grid(*bbox, step=config.GRID_STEP_DEG)
    today = today_ist(now)
    last = today - pd.Timedelta(days=1)  # the last complete India day
    store = Store(store_root, region, grid)
    ground_days = _days(last, config.DAILY_GROUND_DAYS)

    steps = [
        ("openaq", lambda: update_ground(store, bbox, ground_days, raw, cpcb_archive)),
        ("firms", lambda: update_fires(store, ground_days, raw)),
        ("viirs", lambda: update_aod(store, bbox, _days(last, config.DAILY_AOD_DAYS), raw,
                                     satellites or sorted(config.VIIRS_DB_PRODUCTS))),
        ("weather", lambda: update_weather(store, today, raw)),
        ("pblh", lambda: update_pblh(store, last, raw)),
        ("model", lambda: update_estimates(store, model_dir or config.MODEL_DIR, today)),  # after the inputs
    ]
    failures = {}
    for name, step in steps:
        if name in skip:
            continue
        try:
            step()
        except (Exception, SystemExit) as exc:  # a missing or refused key included
            # One source being down should not stop the others or the site.
            log.exception("%s failed", name)
            failures[name] = f"{type(exc).__name__}: {exc}"[:240] + _where(exc)
    if store.cells.empty:
        store.upsert_cells(join.base_table(grid, pd.DatetimeIndex([last]))[KEYS].assign(n_stations=0), ["n_stations"])
    store.state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    store.state["last_day"] = _s(last)
    store.state["failures"] = failures
    store.trim(config.STORE_KEEP_DAYS, last)
    store.save()
    return store
