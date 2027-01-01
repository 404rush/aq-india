"""Quality checks on hourly ground-station PM2.5.

Official readings are used for training only after these checks. A flag is a
reason to look closer, not proof that a station is wrong: a clean pocket next
to a dirty city can trip the neighbour checks too. Flagged days are kept out
of training and listed in the station report.

Hour-level rules
  bad_range          a value below 1 or above 1000 ug/m3
  stuck              the same value for 6 or more hours in a row
  at_ceiling         a value parked between 985 and 1000, just under the
                     instrument ceiling, where real peaks get cut off
Day-level rules
  low_coverage       fewer than 18 valid hours (includes days with no data)
  gaps_when_dirty    3+ missing hours, and stations within 50 km were more
                     polluted than usual for those clock hours (by 30 % or
                     more, relative to the hours this station did report).
                     "Usual" is the period's median per clock hour, so this
                     check needs at least 7 days and is skipped otherwise
  network_gap        3+ hours when this station and at least half of the
                     stations around it were silent together while the rest
                     of the region kept reporting, as happens when readings
                     over the ceiling are dropped in the worst-hit area.
                     Hours when at least 80 % of the whole region was silent
                     are counted as a feed outage instead (outage_hours) and
                     are not held against any station; they still count as
                     missing for low_coverage
  censor_suspect     a gap right next to a valid hour of 800 or more, or a
                     reading at the ceiling
  dip_vs_neighbours  3+ hours below half of the neighbours' median while that
                     median is 100 or more (short local dips, such as water
                     spraying near the monitor, show up this way)
  low_vs_neighbours  daily mean under half of the neighbours' median daily
                     mean on a day when that median is 100 or more

Neighbours are stations 0.3 to 50 km away, so a second sensor at the same
site never counts as independent support. Gaps are never filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CEILING_LOW,
    CENSOR_NEAR,
    DIP_HOURS_FLAG,
    DROP_NEIGHBOUR_MIN,
    DROP_RATIO_FLAG,
    GAP_RATIO_FLAG,
    MIN_DAYS_FOR_GAP_CHECK,
    MIN_GAP_HOURS,
    MIN_HOURS_PER_DAY,
    MIN_NETWORK_STATIONS,
    NEIGHBOUR_RADIUS_KM,
    NETWORK_GAP_SHARE,
    MIN_OUTAGE_STATIONS,
    OUTAGE_HIGH_PM,
    OUTAGE_LIVE_HOURS,
    OUTAGE_SHARE,
    PM25_MAX_VALID,
    PM25_MIN_VALID,
    SAME_SITE_KM,
    STUCK_RUN_HOURS,
)
from .grid import haversine_km

MIN_NEIGHBOURS = 2  # ﹏𓊝﹏

HOUR_FLAGS = ["bad_range", "stuck", "at_ceiling"]
FLAG_COLS = HOUR_FLAGS + [
    "low_coverage",
    "gaps_when_dirty",
    "network_gap",
    "censor_suspect",
    "dip_vs_neighbours",
    "low_vs_neighbours",
]
DAILY_COLS = ["station_id", "date", "pm25", "n_hours", "missing_hours", "gap_ratio",
              "network_gap_hours", "outage_hours", "dip_hours"] + FLAG_COLS + ["flags", "usable"]


def feed_outage(valid: pd.DataFrame) -> pd.Series:
    """Hours when most of the region's live stations are silent together: a
    gap in the data source, not in one station. A station is live in an hour
    if it reported within OUTAGE_LIVE_HOURS of it, so stations that have shut
    down do not count. An hour is not an outage if the region's last hourly
    median before it was very high, since a region-wide cut-off during a
    severe smog peak looks the same and must stay visible."""
    if valid.empty:
        return pd.Series(False, index=valid.index)
    window = 2 * OUTAGE_LIVE_HOURS + 1
    live = valid.notna().astype(float).rolling(window, center=True, min_periods=1).max().astype(bool)
    n_live = live.sum(axis=1)
    silent = (valid.isna() & live).sum(axis=1)
    share = silent / n_live.where(n_live > 0)
    outage = (n_live >= MIN_OUTAGE_STATIONS) & (share >= OUTAGE_SHARE)
    before = valid.median(axis=1).ffill().shift(1)
    return outage & ~(before >= OUTAGE_HIGH_PM)


def neighbours(stations: pd.DataFrame, radius_km: float = NEIGHBOUR_RADIUS_KM,
               same_site_km: float = SAME_SITE_KM) -> dict[str, list[str]]:
    """Station id -> ids of stations between same_site_km and radius_km away."""
    st = stations.drop_duplicates("station_id").dropna(subset=["lat", "lon"]).reset_index(drop=True)
    lat, lon = st["lat"].to_numpy(float), st["lon"].to_numpy(float)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    ids = st["station_id"].to_numpy()
    return {sid: list(ids[(d[i] <= radius_km) & (d[i] > same_site_km)]) for i, sid in enumerate(ids)}


def flag_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add hour-level flags. Input columns: station_id, time_local, pm25."""
    h = hourly.sort_values(["station_id", "time_local"]).reset_index(drop=True)
    v = h["pm25"]
    h["bad_range"] = v.notna() & ((v < PM25_MIN_VALID) | (v > PM25_MAX_VALID))
    h["at_ceiling"] = v.notna() & (v >= CEILING_LOW) & (v <= PM25_MAX_VALID)
    prev_same = (
        (h["station_id"] == h["station_id"].shift())
        & (v == v.shift())
        & ((h["time_local"] - h["time_local"].shift()) == pd.Timedelta(hours=1))
    )
    run_id = (~prev_same).cumsum()
    run_len = h.groupby(run_id)["pm25"].transform("size")
    h["stuck"] = v.notna() & (run_len >= STUCK_RUN_HOURS)
    h["valid"] = v.notna() & ~h["bad_range"] & ~h["stuck"] & ~h["at_ceiling"]
    return h


def _per_day(mask: pd.Series, day: pd.Index) -> pd.Series:
    return mask.astype(int).groupby(day).sum()


def check(hourly: pd.DataFrame, stations: pd.DataFrame, date_from: str, date_to: str) -> pd.DataFrame:
    """Daily means and flags for every station and every day in the range,
    including days on which a station sent nothing."""
    days = pd.date_range(date_from, date_to, freq="D")
    hours = pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h")
    ids = list(stations.drop_duplicates("station_id")["station_id"])
    if not ids:
        return pd.DataFrame(columns=DAILY_COLS)

    h = flag_hourly(hourly[hourly["station_id"].isin(ids)])
    valid = h[h["valid"]].pivot_table(index="time_local", columns="station_id", values="pm25", aggfunc="mean")
    n_before = int(valid.notna().sum().sum())
    valid = valid.reindex(index=hours, columns=ids)
    lost = n_before - int(valid.notna().sum().sum())
    if lost > 0.02 * max(n_before, 1):
        # Hours that are not on the India hour grid, or outside the range,
        # would vanish here without a trace.
        raise ValueError(f"{lost} of {n_before} hourly values do not fit the India hour grid")
    gap_check = len(days) >= MIN_DAYS_FOR_GAP_CHECK
    hour_flags = {}
    for f in HOUR_FLAGS:
        hf = h[h[f]].assign(x=1).pivot_table(index="time_local", columns="station_id", values="x", aggfunc="max")
        hour_flags[f] = hf.reindex(index=hours, columns=ids).notna()
    active = [s for s in ids if valid[s].notna().any()]
    outage = feed_outage(valid)
    nb = neighbours(stations)
    day = hours.normalize()
    clock = hours.hour

    out = []
    for sid in ids:
        own = valid[sid]
        missing = own.isna()
        rec = pd.DataFrame(index=days)
        rec["pm25"] = own.groupby(day).mean()
        rec["n_hours"] = own.notna().groupby(day).sum().astype(int)
        rec["missing_hours"] = 24 - rec["n_hours"]
        for f in HOUR_FLAGS:
            rec[f] = hour_flags[f][sid].groupby(day).any()

        # Censoring: a gap beside a very high hour, or a reading at the ceiling.
        high = own >= CENSOR_NEAR
        beside_gap = high & (missing.shift(1, fill_value=False) | missing.shift(-1, fill_value=False))
        gap_beside_high = missing & (high.shift(1, fill_value=False) | high.shift(-1, fill_value=False))
        rec["censor_suspect"] = (beside_gap | gap_beside_high).groupby(day).any() | rec["at_ceiling"]

        others = [o for o in nb.get(sid, []) if o in active]
        rec["gap_ratio"] = np.nan
        rec["dip_hours"] = 0
        rec["network_gap_hours"] = 0
        rec["outage_hours"] = _per_day(missing & outage, day)
        if len(others) >= MIN_NEIGHBOURS:
            nbv = valid[others]
            nbn = nbv.notna().sum(axis=1)
            ok = nbn >= MIN_NEIGHBOURS
            nbmean = nbv.mean(axis=1)
            nbmed = nbv.median(axis=1)
            # Compare neighbours with their own usual level for that clock
            # hour, so the normal evening peak does not look suspicious.
            usual = nbmean[ok].groupby(clock[ok]).median()
            anomaly = nbmean / pd.Series(clock, index=hours).map(usual)
            during_gap = anomaly.where(missing & ok).groupby(day).mean()
            while_reporting = anomaly.where(~missing & ok).groupby(day).mean()
            if gap_check:
                rec["gap_ratio"] = during_gap / while_reporting
            dip = ~missing & ok & (nbmed >= DROP_NEIGHBOUR_MIN) & (own < DROP_RATIO_FLAG * nbmed)
            rec["dip_hours"] = _per_day(dip, day)
        group = [sid] + others
        if len(group) >= MIN_NETWORK_STATIONS and sid in active:
            share = valid[group].isna().mean(axis=1)
            rec["network_gap_hours"] = _per_day(missing & (share >= NETWORK_GAP_SHARE) & ~outage, day)

        rec["gaps_when_dirty"] = (rec["missing_hours"] >= MIN_GAP_HOURS) & (rec["gap_ratio"] >= GAP_RATIO_FLAG)
        rec["network_gap"] = rec["network_gap_hours"] >= MIN_GAP_HOURS
        rec["dip_vs_neighbours"] = rec["dip_hours"] >= DIP_HOURS_FLAG
        rec["low_coverage"] = rec["n_hours"] < MIN_HOURS_PER_DAY
        rec["station_id"] = sid
        out.append(rec.rename_axis("date").reset_index())

    daily = pd.concat(out, ignore_index=True)
    daily["low_vs_neighbours"] = _low_vs_neighbours(daily, stations, nb)
    return finish(daily)


def _low_vs_neighbours(daily: pd.DataFrame, stations: pd.DataFrame, nb: dict) -> np.ndarray:
    """Compare each daily mean with neighbours' days that passed the basic checks."""
    basic_ok = ~daily["low_coverage"] & ~daily[HOUR_FLAGS].any(axis=1)
    clean = daily[basic_ok].pivot_table(index="date", columns="station_id", values="pm25")
    own = daily.pivot_table(index="date", columns="station_id", values="pm25")
    flags = pd.DataFrame(False, index=own.index, columns=own.columns)
    for sid in own.columns:
        others = [o for o in nb.get(sid, []) if o in clean.columns]
        if len(others) < MIN_NEIGHBOURS:
            continue
        med = clean[others].median(axis=1).reindex(own.index)
        n = clean[others].notna().sum(axis=1).reindex(own.index).fillna(0)
        flags[sid] = (n >= MIN_NEIGHBOURS) & (med >= DROP_NEIGHBOUR_MIN) & (own[sid] < DROP_RATIO_FLAG * med)
    long = flags.stack().rename("x").reset_index()
    merged = daily[["station_id", "date"]].merge(long, on=["station_id", "date"], how="left")
    return merged["x"].fillna(False).astype(bool).to_numpy()


def finish(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    for col in FLAG_COLS:
        if col not in d:
            d[col] = False
        d[col] = d[col].fillna(False).astype(bool)
    d["flags"] = d[FLAG_COLS].apply(lambda r: ",".join(c for c in FLAG_COLS if r[c]), axis=1) if len(d) else ""
    d["usable"] = d["pm25"].notna() & (d["flags"] == "")
    return d[DAILY_COLS]
