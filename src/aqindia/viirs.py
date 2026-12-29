"""VIIRS Deep Blue aerosol optical depth, averaged onto the grid per day.

Search and download go through `earthaccess` (needs a free Earthdata login).
Reading and gridding work on any local file, so they can be tested offline.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AOD_MAX_VALID, AOD_VARIABLE, VIIRS_DB_PRODUCTS, VIIRS_DB_VERSION
from .grid import Grid

log = logging.getLogger(__name__)

# AERDB_L2_VIIRS_SNPP.A2025305.0812.021.2025306...nc  -> year 2025, day 305, 08:12 UTC
_NAME_TIME = re.compile(r"\.A(\d{4})(\d{3})\.(\d{2})(\d{2})\.")  # ﹏𓊝﹏


def granule_time_utc(path: str | Path) -> datetime:
    m = _NAME_TIME.search(Path(path).name)
    if not m:
        raise ValueError(f"no acquisition time in file name: {path}")
    year, doy, hh, mm = (int(g) for g in m.groups())
    return datetime(year, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm)


def local_date(path: str | Path) -> pd.Timestamp:
    """Date in India time. The daytime pass is near 13:30 local, so this is
    normally the same as the UTC date, but it is computed rather than assumed."""
    t = pd.Timestamp(granule_time_utc(path)) + pd.Timedelta(hours=5, minutes=30)
    return t.normalize()


def search_and_download(
    satellite: str,
    bbox: tuple[float, float, float, float],
    date_from: str,
    date_to: str,
    out_dir: Path,
    version: str | None = VIIRS_DB_VERSION,
    nrt: bool = False,
) -> list[Path]:
    """Download the daytime swaths over the box. With nrt=True the near
    real time copy (LANCE) is used, which arrives within hours but is only
    kept for recent days; the standard product replaces it later."""
    import earthaccess  # imported here so the rest of the module works without it

    earthaccess.login()
    short_name = VIIRS_DB_PRODUCTS[satellite] + ("_NRT" if nrt else "")
    kwargs = dict(short_name=short_name, bounding_box=bbox, temporal=(date_from, date_to))
    results = earthaccess.search_data(version=version, **kwargs) if version else []
    if not results:
        log.warning("%s: nothing for version %s, searching all versions", short_name, version)
        results = earthaccess.search_data(**kwargs)
        results = _latest_version_only(results)
    # Keep daytime passes only; Deep Blue retrieves nothing at night but
    # the night files still cost a download.
    results = [g for g in results if _is_day_granule(g)]
    log.info("%s: %d granules", short_name, len(results))
    if not results:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    files = earthaccess.download(results, local_path=str(out_dir))
    return [Path(f) for f in files]


def _granule_name(g) -> str:
    """File name of a search result, from its download link if it has one."""
    try:
        links = g.data_links()
        if links:
            return links[0].rsplit("/", 1)[-1]
    except Exception:
        pass
    try:
        return g["umm"]["GranuleUR"]
    except (KeyError, TypeError):
        return str(g)


def _latest_version_only(results: list) -> list:
    def version_of(g) -> str:
        try:
            return str(g["umm"]["CollectionReference"].get("Version", ""))
        except (KeyError, TypeError, AttributeError):
            return ""

    versions = {version_of(g) for g in results}
    if len(versions) <= 1:
        return results
    best = max(versions, key=lambda v: [int(x) if x.isdigit() else 0 for x in re.split(r"\D+", v)])
    return [g for g in results if version_of(g) == best]


def _is_day_granule(g) -> bool:
    """Prefer the granule's own day/night flag; otherwise use its start time
    (over India the daytime pass is roughly 05:00 to 11:00 UTC)."""
    try:
        flag = str(g["umm"]["DataGranule"]["DayNightFlag"]).lower()
        if flag in ("day", "night"):
            return flag == "day"
    except (KeyError, TypeError):
        pass
    try:
        t = granule_time_utc(_granule_name(g))
    except ValueError:
        return True
    return 4 <= t.hour <= 11


def read_aod(path: str | Path) -> pd.DataFrame:
    """Valid AOD retrievals as points: lat, lon, aod."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        lat = _find_var(ds, "Latitude")
        lon = _find_var(ds, "Longitude")
        aod = _find_var(ds, AOD_VARIABLE)
        lat_v = np.ma.filled(lat[:].astype("float64"), np.nan)
        lon_v = np.ma.filled(lon[:].astype("float64"), np.nan)
        aod_v = np.ma.filled(aod[:].astype("float64"), np.nan)
    ok = np.isfinite(lat_v) & np.isfinite(lon_v) & np.isfinite(aod_v) & (aod_v >= 0) & (aod_v <= AOD_MAX_VALID)
    return pd.DataFrame({"lat": lat_v[ok], "lon": lon_v[ok], "aod": aod_v[ok]})


def _find_var(ds, name: str):
    if name in ds.variables:
        return ds.variables[name]
    for group in ds.groups.values():
        try:
            return _find_var(group, name)
        except KeyError:
            continue
    raise KeyError(f"{name} not found in file")


def grid_files(files: list[Path], grid: Grid, satellite: str) -> pd.DataFrame:
    """Mean AOD per cell and local day for one satellite.

    Retrievals are about 6 km wide and cells are about 10 km, so most cells
    collect one to four retrievals per pass. A cell with none stays missing;
    nothing here fills gaps.
    """
    parts = []
    for f in files:
        try:
            pts = read_aod(f)
        except OSError as exc:
            # Usually a download cut short; earthaccess would skip the broken
            # file next time, so remove it to force a fresh copy.
            log.warning("cannot read %s (%s); deleting it", Path(f).name, exc)
            Path(f).unlink(missing_ok=True)
            continue
        if pts.empty:
            continue
        pts["cell_id"] = grid.cell_id(pts["lat"].to_numpy(), pts["lon"].to_numpy())
        pts = pts[pts["cell_id"] >= 0]
        if pts.empty:
            continue
        pts["date"] = local_date(f)
        parts.append(pts[["cell_id", "date", "aod"]])
    cols = ["cell_id", "date", f"aod_{satellite}", f"aod_n_{satellite}"]
    if not parts:
        return pd.DataFrame(columns=cols)
    allpts = pd.concat(parts, ignore_index=True)
    out = allpts.groupby(["cell_id", "date"])["aod"].agg(["mean", "count"]).reset_index()
    out.columns = cols
    return out
