"""Daily weather per cell from the Open-Meteo archive (ERA5 reanalysis).

ERA5 sits on a 0.25 degree grid, so weather is requested at the ERA5 nodes
themselves and each 0.1 degree cell takes its nearest node. Boundary layer
height is not offered by this archive; it comes from MERRA-2 (merra2.py).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import cache
from .config import CACHE_MIN_AGE_DAYS, IST_TZ, WEATHER_HOURLY_VARS, WEATHER_STEP_DEG
from .grid import Grid
from .http import Http

log = logging.getLogger(__name__)

URL = "https://archive-api.open-meteo.com/v1/archive"
BATCH = 50  # locations per request   ﹏𓊝﹏
LARGE_REQUEST = 1000  # points; the free tier allows about 10,000 calls a day


def _nodes(lo: float, hi: float, step: float) -> np.ndarray:
    first = np.floor(lo / step) * step
    last = np.ceil(hi / step) * step
    return np.round(np.arange(first, last + step / 2, step), 4)


def weather_points(grid: Grid, step: float = WEATHER_STEP_DEG) -> pd.DataFrame:
    """ERA5 nodes that are nearest to at least one cell of the grid."""
    m = cell_to_point(grid, step)
    pts = m.drop_duplicates("wpoint")[["wpoint", "wlat", "wlon"]]
    return pts.rename(columns={"wlat": "lat", "wlon": "lon"}).sort_values("wpoint").reset_index(drop=True)


def cell_to_point(grid: Grid, step: float = WEATHER_STEP_DEG) -> pd.DataFrame:
    cells = grid.cells()
    wlat = np.round(np.round(cells["lat"] / step) * step, 4)
    wlon = np.round(np.round(cells["lon"] / step) * step, 4)
    return pd.DataFrame({"cell_id": cells["cell_id"], "wlat": wlat, "wlon": wlon,
                         "wpoint": [f"{a:.2f}_{b:.2f}" for a, b in zip(wlat, wlon)]})


def fetch_points(points: pd.DataFrame, date_from: str, date_to: str, raw_dir: Path,
                 http: Http | None = None, variables: list[str] | None = None) -> pd.DataFrame:
    http = http or Http(min_interval=1.0)
    variables = list(variables or WEATHER_HOURLY_VARS)
    if len(points) > LARGE_REQUEST:
        log.warning("%d weather points is a large request for the free Open-Meteo tier", len(points))
    frames = []
    for i in range(0, len(points), BATCH):
        batch = points.iloc[i: i + BATCH]
        lat = ",".join(f"{v:.2f}" for v in batch["lat"])
        lon = ",".join(f"{v:.2f}" for v in batch["lon"])
        path = raw_dir / f"openmeteo_{cache.key(lat, lon, date_from, date_to, variables)}.json"
        text = cache.read(path)
        if text is not None:
            body = json.loads(text)
        else:
            body = _request(http, lat, lon, date_from, date_to, variables)
            cache.write(path, json.dumps(body), date_to, CACHE_MIN_AGE_DAYS["weather"])
        if isinstance(body, dict):
            body = [body]
        if len(body) != len(batch):
            raise RuntimeError(f"Open-Meteo returned {len(body)} locations for {len(batch)}")
        for wpoint, loc in zip(batch["wpoint"], body):
            hourly = pd.DataFrame(loc["hourly"])
            hourly["wpoint"] = wpoint
            frames.append(hourly)
    hourly = pd.concat(frames, ignore_index=True)
    hourly["time"] = pd.to_datetime(hourly["time"])
    return hourly


def _request(http: Http, lat: str, lon: str, date_from: str, date_to: str, variables: list[str]):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date_from,
        "end_date": date_to,
        "hourly": ",".join(variables),
        "models": "era5",
        "wind_speed_unit": "ms",
        "timezone": IST_TZ,
    }
    resp = http.get(URL, params=params)
    if resp.status_code == 400:
        raise SystemExit(f"Open-Meteo refused the request: {resp.text[:300]}")
    resp.raise_for_status()
    return resp.json()


def daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly (India time) to daily values per weather point. A day keeps a
    value only if most of its hours exist; missing hours are not treated as 0."""
    h = hourly.copy()
    h["date"] = h["time"].dt.normalize()
    if {"wind_speed_10m", "wind_direction_10m"} <= set(h.columns):
        rad = np.radians(h["wind_direction_10m"])
        # Direction is where the wind comes FROM, so u and v point the other way.
        h["wind_u"] = -h["wind_speed_10m"] * np.sin(rad)
        h["wind_v"] = -h["wind_speed_10m"] * np.cos(rad)
    g = h.groupby(["wpoint", "date"])
    out = pd.DataFrame(index=g.size().index)
    names = {"temperature_2m": "t2m", "relative_humidity_2m": "rh", "wind_speed_10m": "wind_speed",
             "wind_u": "wind_u", "wind_v": "wind_v", "surface_pressure": "pressure"}
    for col, name in names.items():
        if col in h:
            out[name] = g[col].mean()
    if "precipitation" in h:
        out["precip"] = g["precipitation"].sum(min_count=18)
    n = g["temperature_2m"].count() if "temperature_2m" in h else g.size()
    out.loc[n < 18, [c for c in out.columns]] = np.nan
    return out.reset_index()


def fetch(grid: Grid, date_from: str, date_to: str, raw_dir: Path) -> pd.DataFrame:
    pts = weather_points(grid)
    log.info("Open-Meteo: %d ERA5 nodes", len(pts))
    hourly = fetch_points(pts, date_from, date_to, raw_dir)
    return to_cells(daily(hourly), grid)


def to_cells(daily_points: pd.DataFrame, grid: Grid) -> pd.DataFrame:
    mapping = cell_to_point(grid)[["cell_id", "wpoint"]]
    return mapping.merge(daily_points, on="wpoint", how="left").drop(columns="wpoint")
