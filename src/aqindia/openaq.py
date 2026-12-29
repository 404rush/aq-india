"""Hourly PM2.5 from OpenAQ v3, which mirrors CPCB monitors and others.

Hourly rather than daily values are fetched, because the station checks
(stuck sensors, gaps at peak hours, short dips) need hours. A month is at
most 744 hours, which fits in one page, so this costs the same number of
requests as daily values.
"""

from __future__ import annotations

import json
import logging
import unicodedata
from pathlib import Path

import pandas as pd

from . import cache
from .config import CACHE_MIN_AGE_DAYS, MIN_HOUR_COVERAGE
from .http import Http

log = logging.getLogger(__name__)

BASE = "https://api.openaq.org/v3"
PAGE_LIMIT = 1000  # ﹏𓊝﹏
# Free keys allow 60 requests a minute and 2,000 an hour. 1.9 s keeps a long
# run under the hourly cap as well.
MIN_INTERVAL_S = 1.9
IST = pd.Timedelta(hours=5, minutes=30)

SENSOR_COLS = ["sensor_id", "location_id", "station", "provider", "is_monitor", "lat", "lon",
               "units", "first_utc", "last_utc"]
HOUR_COLS = ["sensor_id", "time_local", "pm25"]


class OpenAQ:
    def __init__(self, api_key: str, http: Http | None = None):
        self.http = http or Http(headers={"X-API-Key": api_key}, min_interval=MIN_INTERVAL_S)

    def _get(self, path: str, params: dict) -> dict:
        resp = self.http.get(f"{BASE}{path}", params=params)
        if resp.status_code == 401:
            raise SystemExit("OpenAQ rejected the API key (HTTP 401).")
        resp.raise_for_status()
        return resp.json()

    def _paged(self, path: str, params: dict) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            body = self._get(path, {**params, "limit": PAGE_LIMIT, "page": page})
            results = body.get("results", [])
            out.extend(results)
            if len(results) < PAGE_LIMIT:
                return out
            page += 1

    def pm25_sensors(self, bbox: tuple[float, float, float, float]) -> pd.DataFrame:
        """Fixed (not mobile) locations in the box that have a PM2.5 sensor."""
        w, s, e, n = bbox
        locations = self._paged("/locations", {"bbox": f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"})
        return sensors_from_locations(locations)

    def sensor_hours(self, sensor_id: int, date_from: str, date_to: str) -> list[dict]:
        # One hour of margin on each side; the result is clipped to whole
        # India days afterwards, whichever end of the hour the API filters on.
        start = (pd.Timestamp(date_from) - IST - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        end = (pd.Timestamp(date_to) + pd.Timedelta(days=1) - IST + pd.Timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        return self._paged(f"/sensors/{sensor_id}/hours", {"datetime_from": start, "datetime_to": end})


def _utc(obj) -> pd.Timestamp | None:
    if not obj:
        return None
    value = obj.get("utc") if isinstance(obj, dict) else obj
    return pd.Timestamp(value).tz_convert(None) if value else None


def sensors_from_locations(locations: list[dict]) -> pd.DataFrame:
    rows = []
    for loc in locations:
        if loc.get("isMobile"):
            continue
        coords = loc.get("coordinates") or {}
        for sensor in loc.get("sensors") or []:
            param = sensor.get("parameter") or {}
            if param.get("name") != "pm25":
                continue
            rows.append(
                {
                    "sensor_id": sensor["id"],
                    "location_id": loc.get("id"),
                    "station": loc.get("name"),
                    "provider": (loc.get("provider") or {}).get("name"),
                    "is_monitor": bool(loc.get("isMonitor")),
                    "lat": coords.get("latitude"),
                    "lon": coords.get("longitude"),
                    "units": param.get("units"),
                    "first_utc": _utc(loc.get("datetimeFirst")),
                    "last_utc": _utc(loc.get("datetimeLast")),
                }
            )
    return pd.DataFrame(rows, columns=SENSOR_COLS).drop_duplicates("sensor_id")


def _units_ok(units) -> bool:
    """ug/m3 however it is written: micro sign or Greek mu, superscript or not."""
    if units is None or units != units or units == "":
        return True
    u = unicodedata.normalize("NFKC", str(units)).lower().replace("\u03bc", "u").replace(" ", "")
    return u == "ug/m3"


def select_sensors(sensors: pd.DataFrame, date_from: str, date_to: str, low_cost: bool) -> pd.DataFrame:
    """Drop sensors that cannot help before spending requests on them."""
    s = sensors.copy()
    s = s[s["units"].map(_units_ok)]
    if not low_cost:
        s = s[s["is_monitor"]]
    start = pd.Timestamp(date_from) - IST
    end = pd.Timestamp(date_to) + pd.Timedelta(days=1) - IST
    active = (s["last_utc"].isna() | (s["last_utc"] >= start)) & (s["first_utc"].isna() | (s["first_utc"] < end))
    return s[active].reset_index(drop=True)


def hours_to_frame(sensor_id: int, results: list[dict], date_from: str, date_to: str) -> pd.DataFrame:
    """Hourly values labelled by the India hour they mostly fall in, clipped to
    the requested days.

    OpenAQ does not document whether hourly bins for India follow India hours
    or UTC hours (which are 30 minutes apart). Each value is placed on its
    start time plus 30 minutes, rounded down to the hour, so a bin from 00:00
    to 01:00 IST and one from 23:30 to 00:30 IST both land on 00:00. Hours
    built from too few sub-hourly readings are left out.
    """
    rows = []
    thin = 0
    for r in results:
        start = ((r.get("period") or {}).get("datetimeFrom") or {}).get("utc")
        if start is None:
            continue
        value = r.get("value")
        pct = (r.get("coverage") or {}).get("percentComplete")
        if value is not None and pct is not None and pct < MIN_HOUR_COVERAGE:
            thin += 1
            value = None
        if value is None:
            value = float("nan")
        t = pd.Timestamp(start).tz_convert(None) + IST
        rows.append({"sensor_id": sensor_id, "time_local": (t + pd.Timedelta(minutes=30)).floor("h"),
                     "pm25": float(value), "offset_min": t.minute})
    if results and thin > 0.2 * len(results):
        log.warning("OpenAQ sensor %s: %d of %d hours have under %.0f%% of their readings and were left out",
                    sensor_id, thin, len(results), MIN_HOUR_COVERAGE)
    df = pd.DataFrame(rows, columns=HOUR_COLS + ["offset_min"])
    if len(df) and (df["offset_min"] != 0).any():
        log.info("OpenAQ sensor %s: hourly bins start at :%02d India time; placed on the nearest India hour",
                 sensor_id, int(df["offset_min"].mode().iloc[0]))
    lo, hi = pd.Timestamp(date_from), pd.Timestamp(date_to) + pd.Timedelta(days=1)
    df = df[(df["time_local"] >= lo) & (df["time_local"] < hi)]
    return df.drop(columns="offset_min").drop_duplicates(["sensor_id", "time_local"]).reset_index(drop=True)


def fetch(
    api_key: str,
    bbox: tuple[float, float, float, float],
    date_from: str,
    date_to: str,
    raw_dir: Path,
    low_cost: bool = False,
    client: OpenAQ | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sensors, hourly values)."""
    client = client or OpenAQ(api_key)
    sensors = select_sensors(client.pm25_sensors(bbox), date_from, date_to, low_cost)
    log.info("OpenAQ: %d PM2.5 sensors to fetch", len(sensors))
    frames = []
    for sensor_id in sensors["sensor_id"]:
        path = raw_dir / f"hours_{sensor_id}_{cache.key(date_from, date_to)}.json"
        text = cache.read(path)
        if text is not None:
            results = json.loads(text)
        else:
            try:
                results = client.sensor_hours(int(sensor_id), date_from, date_to)
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (404, 410):
                    log.warning("OpenAQ sensor %s: HTTP %s, skipped", sensor_id, status)
                    continue
                raise
            cache.write(path, json.dumps(results), date_to, CACHE_MIN_AGE_DAYS["openaq"])
        frames.append(hours_to_frame(int(sensor_id), results, date_from, date_to))
    hours = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOUR_COLS)
    return sensors, hours
