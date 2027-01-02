"""Settings shared by every step of the pipeline."""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("AQ_DATA_DIR", "data"))
# Small processed tables kept in the repo by the daily job, and the website.
STORE_DIR = Path(os.environ.get("AQ_STORE_DIR", "store"))
SITE_DIR = Path(os.environ.get("AQ_SITE_DIR", "site"))
MODEL_DIR = Path(os.environ.get("AQ_MODEL_DIR", "models"))

# India Standard Time is UTC+05:30 all year (no daylight saving).
IST_OFFSET = "5h30min"
IST_TZ = "Asia/Kolkata"

GRID_STEP_DEG = 0.1  # ﹏𓊝﹏

# west, south, east, north (degrees)
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "delhi_ncr": (76.5, 27.8, 78.0, 29.2),
    "punjab_haryana": (73.8, 28.4, 77.6, 32.6),
    "mumbai": (72.6, 18.8, 73.3, 19.4),
    "india": (68.0, 6.0, 98.0, 37.5),
}

# VIIRS Deep Blue Level-2 aerosol, one file per 6-minute swath.
VIIRS_DB_PRODUCTS = {
    "snpp": "AERDB_L2_VIIRS_SNPP",
    "noaa20": "AERDB_L2_VIIRS_NOAA20",
    "noaa21": "AERDB_L2_VIIRS_NOAA21",
}
VIIRS_DB_VERSION = "2.1"
AOD_VARIABLE = "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate"
AOD_MAX_VALID = 5.0

# FIRMS active fire sources per satellite: (archive, near real time).
# Standard processing (SP) is the archive; NRT covers recent months.
FIRMS_SOURCES = {
    "snpp": ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT"),
    "noaa20": ("VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"),
    "noaa21": ("VIIRS_NOAA21_SP", "VIIRS_NOAA21_NRT"),
}
# Satellites come and go (S-NPP fire data ended in Nov 2026), so summing them
# would change what a fire count means over time. NOAA-20 covers 2018 to now
# and is the reference count; the others are kept as their own columns.
FIRE_REFERENCE_SAT = "noaa20"
FIRE_RADIUS_CELLS = 5  # about 50 km at 0.1 degree

# Weather is sampled at ERA5 grid nodes (every 0.25 degree) and each 0.1
# degree cell takes its nearest node.
WEATHER_STEP_DEG = 0.25
WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
]
# Boundary layer height comes from NASA MERRA-2 (hourly PBLH in M2T1NXFLX).
MERRA2_FLX = "M2T1NXFLX"

# Data newer than this is still being revised or filled in upstream, so it is
# fetched fresh each run instead of being cached for good.
CACHE_MIN_AGE_DAYS = {
    "openaq": 3,
    "weather": 8,  # ERA5 arrives about 5 days late
    "firms_sp": 0,  # only requested for dates the archive already covers
    "firms_nrt": 2,
}
MIN_DAYS_FOR_GAP_CHECK = 7  # the "usual" level per clock hour needs a week
MIN_HOUR_COVERAGE = 75.0  # percent of sub-hourly readings behind an hourly value

# Ground station quality rules.
PM25_MIN_VALID = 1.0
PM25_MAX_VALID = 1000.0
CENSOR_NEAR = 800.0  # gaps next to readings this high may be cut-off peaks
CEILING_LOW = 985.0  # readings parked just under the 999 instrument ceiling
MIN_HOURS_PER_DAY = 18  # 75 % of 24 hours
STUCK_RUN_HOURS = 6  # identical readings for this many hours in a row
NEIGHBOUR_RADIUS_KM = 50.0
SAME_SITE_KM = 0.3  # closer than this counts as the same site, not a neighbour
GAP_RATIO_FLAG = 1.3  # neighbours this much dirtier (than usual) while silent
MIN_GAP_HOURS = 3
NETWORK_GAP_SHARE = 0.5  # half the stations nearby silent in the same hour
MIN_NETWORK_STATIONS = 3
# When most of the whole region is silent in the same hour, the data feed was
# usually down (CPCB or OpenAQ). The exception is a silence right after very
# high readings, which can be a region-wide cut-off in a smog peak; that one
# stays visible (checks.feed_outage).
OUTAGE_SHARE = 0.8  # share of live stations silent in an hour for a feed outage
MIN_OUTAGE_STATIONS = 5
OUTAGE_LIVE_HOURS = 72  # a station counts as live if it reported within this many hours
OUTAGE_HIGH_PM = 300.0  # no outage if the region's last hourly median before the gap was this high
DROP_RATIO_FLAG = 0.5  # station below half of its neighbours' median
DROP_NEIGHBOUR_MIN = 100.0  # only check drops on clearly polluted days
DIP_HOURS_FLAG = 3  # hours below half the neighbours in one day

# Daily job: how far back each source is (re)checked. Ground data and fires
# are fetched again for the whole window every day; satellite aerosol, weather
# and boundary layer height are filled in once they are published.
DAILY_GROUND_DAYS = 14
DAILY_AOD_DAYS = 10
DAILY_WEATHER_DAYS = 40
DAILY_PBLH_DAYS = 75
STORE_KEEP_DAYS = 400
SITE_KEEP_DAYS = 120

DATA_GOV_IN_RESOURCE = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"


def load_env(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (no overwrite)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing {name}. Add it to .env (see .env.example).")
    return value
