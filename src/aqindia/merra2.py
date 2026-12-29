"""Boundary layer height (PBLH) from NASA MERRA-2, per cell and India day.

PBLH is the depth of air that ground-level pollution mixes into, so it is one
of the strongest weather predictors of PM2.5. Open-Meteo's ERA5 archive does
not offer it; MERRA-2's hourly flux collection (M2T1NXFLX) does, at
0.5 x 0.625 degrees. The global daily files are large, so they are downloaded
one at a time, cut to the region and deleted before the next one.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MERRA2_FLX
from .grid import Grid

log = logging.getLogger(__name__)

IST = pd.Timedelta(hours=5, minutes=30)  # ﹏𓊝﹏
COLS = ["cell_id", "date", "blh_mean", "blh_min"]


def read_pblh(path: Path, bbox) -> pd.DataFrame:
    """Hourly PBLH in the box (plus one node of margin) as long format."""
    import netCDF4

    w, s, e, n = bbox
    with netCDF4.Dataset(path) as ds:
        lat = ds.variables["lat"][:].astype(float)
        lon = ds.variables["lon"][:].astype(float)
        tvar = ds.variables["time"]
        times = netCDF4.num2date(tvar[:], tvar.units, only_use_cftime_datetimes=False,
                                 only_use_python_datetimes=True)
        yi = np.where((lat >= s - 0.5) & (lat <= n + 0.5))[0]
        xi = np.where((lon >= w - 0.625) & (lon <= e + 0.625))[0]
        pblh = np.ma.filled(ds.variables["PBLH"][:, yi[0]: yi[-1] + 1, xi[0]: xi[-1] + 1].astype(float), np.nan)
    t = pd.to_datetime(list(times))
    tt, yy, xx = np.meshgrid(np.arange(len(t)), lat[yi[0]: yi[-1] + 1], lon[xi[0]: xi[-1] + 1], indexing="ij")
    return pd.DataFrame({"time_utc": t[tt.ravel()], "mlat": yy.ravel(), "mlon": xx.ravel(), "pblh": pblh.ravel()})


def _granule_text(g) -> str:
    try:
        return " ".join(g.data_links())
    except Exception:
        return str(g)


def fetch(grid: Grid, date_from: str, date_to: str, raw_dir: Path) -> pd.DataFrame:
    import earthaccess

    raw_dir.mkdir(parents=True, exist_ok=True)
    bbox = (grid.west, grid.south, grid.east, grid.north)
    # The first India day starts at 18:30 UTC the day before.
    utc_from = (pd.Timestamp(date_from) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    parts = []
    todo = []
    for day in pd.date_range(utc_from, date_to):
        sub = raw_dir / f"pblh_{day:%Y%m%d}_{grid.west}_{grid.south}_{grid.east}_{grid.north}.parquet"
        if sub.exists():
            parts.append(pd.read_parquet(sub))
        else:
            todo.append((day, sub))
    if todo:
        earthaccess.login()
        results = earthaccess.search_data(short_name=MERRA2_FLX, temporal=(todo[0][0].strftime("%Y-%m-%d"),
                                                                           todo[-1][0].strftime("%Y-%m-%d")))
        wanted = {d.strftime("%Y%m%d"): sub for d, sub in todo}
        for g in results:
            stamp = next((k for k in wanted if k in _granule_text(g)), None)
            if stamp is None:
                continue
            # One file at a time: download, cut to the region, delete.
            for f in map(Path, earthaccess.download([g], local_path=str(raw_dir))):
                try:
                    df = read_pblh(f, bbox)
                except OSError as exc:  # interrupted download; fetched again next run
                    log.warning("cannot read %s (%s); deleting it", f.name, exc)
                    f.unlink(missing_ok=True)
                    continue
                df.to_parquet(wanted[stamp], index=False)
                parts.append(df)
                f.unlink(missing_ok=True)
    if not parts:
        log.warning("MERRA-2: no PBLH data found")
        return pd.DataFrame(columns=COLS)
    return to_cells(pd.concat(parts, ignore_index=True), grid, date_from, date_to)


def to_cells(hourly: pd.DataFrame, grid: Grid, date_from: str, date_to: str) -> pd.DataFrame:
    h = hourly.copy()
    h["date"] = (pd.to_datetime(h["time_utc"]) + IST).dt.normalize()
    h = h[(h["date"] >= pd.Timestamp(date_from)) & (h["date"] <= pd.Timestamp(date_to))]
    g = h.groupby(["mlat", "mlon", "date"])["pblh"]
    daily = pd.DataFrame({"blh_mean": g.mean(), "blh_min": g.min(), "n": g.count()}).reset_index()
    daily.loc[daily["n"] < 18, ["blh_mean", "blh_min"]] = np.nan
    cells = grid.cells()
    mlats = np.sort(h["mlat"].unique())
    mlons = np.sort(h["mlon"].unique())
    near_lat = mlats[np.abs(cells["lat"].to_numpy()[:, None] - mlats[None, :]).argmin(axis=1)]
    near_lon = mlons[np.abs(cells["lon"].to_numpy()[:, None] - mlons[None, :]).argmin(axis=1)]
    m = pd.DataFrame({"cell_id": cells["cell_id"], "mlat": near_lat, "mlon": near_lon})
    out = m.merge(daily, on=["mlat", "mlon"], how="left")
    return out[COLS]
