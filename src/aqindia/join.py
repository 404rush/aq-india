"""Put every source on the same cell-day table and report what is missing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .checks import FLAG_COLS
from .config import SAME_SITE_KM
from .grid import Grid, haversine_km  # ﹏𓊝﹏

STATION_COLS = ["station_id", "station", "source", "date", "lat", "lon", "pm25", "n_hours",
                "network_gap_hours", "outage_hours", "flags", "usable"] + FLAG_COLS


def empty_station_days() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in STATION_COLS})
    df["date"] = pd.Series(dtype="datetime64[ns]")
    for c in ["lat", "lon", "pm25"]:
        df[c] = pd.Series(dtype="float64")
    for c in ["n_hours", "network_gap_hours", "outage_hours"]:
        df[c] = pd.Series(dtype="int64")
    for c in FLAG_COLS + ["usable"]:
        df[c] = pd.Series(dtype="bool")
    return df


def base_table(grid: Grid, dates: pd.DatetimeIndex) -> pd.DataFrame:
    cells = grid.cells()
    idx = pd.MultiIndex.from_product([cells["cell_id"], dates], names=["cell_id", "date"])
    return idx.to_frame(index=False).merge(cells[["cell_id", "lat", "lon"]], on="cell_id", how="left")


def combine_aod(aod_parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge per-satellite AOD and add a retrieval-weighted mean across them."""
    parts = [p for p in aod_parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["cell_id", "date", "aod", "aod_n", "aod_sats"])
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on=["cell_id", "date"], how="outer")
    sats = [c[len("aod_n_"):] for c in out.columns if c.startswith("aod_n_")]
    n = sum(out[f"aod_n_{s}"].fillna(0) for s in sats)
    total = sum(out[f"aod_{s}"].fillna(0) * out[f"aod_n_{s}"].fillna(0) for s in sats)
    out["aod_n"] = n.astype(int)
    out["aod"] = np.where(n > 0, total / n.where(n > 0, 1), np.nan)
    out["aod_sats"] = sum(out[f"aod_n_{s}"].fillna(0).gt(0).astype(int) for s in sats)
    return out


def assign_sites(sd: pd.DataFrame) -> pd.DataFrame:
    """Add a site_id: sensors within 300 m of each other are one site. The id
    stays the same whichever sensor reports on a given day, so whole sites
    can be held out when testing. A station without coordinates is its own
    site."""
    out = sd.copy()
    if sd.empty:
        return out.assign(site_id=pd.Series(dtype="object"))
    sites = sd.drop_duplicates("station_id")[["station_id", "lat", "lon"]].dropna().reset_index(drop=True)
    lat, lon = sites["lat"].to_numpy(float), sites["lon"].to_numpy(float)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    group = np.arange(len(sites))  # connected groups of nearby sensors
    for i in range(len(sites)):
        for j in np.where(d[i] <= SAME_SITE_KM)[0]:
            gi, gj = group[i], group[j]
            if gi != gj:
                group[group == gj] = gi
    first_id = {g: min(sites["station_id"][group == g]) for g in set(group)}
    site_of = {sid: first_id[g] for sid, g in zip(sites["station_id"], group)}
    out["site_id"] = "site:" + out["station_id"].map(site_of).fillna(out["station_id"]).astype(str)
    return out


def drop_duplicate_sites(sd: pd.DataFrame) -> pd.DataFrame:
    """Two sensors at one site are one site: per day, keep the usable one
    with more valid hours, so the site is not counted twice."""
    out = assign_sites(sd)
    if out.empty:
        return out
    out = out.sort_values(["site_id", "date", "usable", "n_hours", "station_id"],
                          ascending=[True, True, False, False, True])
    return out.drop_duplicates(["site_id", "date"])


def station_cells(sd: pd.DataFrame, grid: Grid) -> pd.DataFrame:
    sd = sd.copy()
    sd["cell_id"] = grid.cell_id(sd["lat"].to_numpy(float), sd["lon"].to_numpy(float))
    return sd[sd["cell_id"] >= 0]


def cell_station_summary(sd: pd.DataFrame) -> pd.DataFrame:
    cols = ["cell_id", "date", "n_stations", "n_usable", "pm25_obs"]
    if sd.empty:
        return pd.DataFrame(columns=cols)
    g = sd.groupby(["cell_id", "date"])
    out = pd.DataFrame({"n_stations": g["station_id"].nunique(), "n_usable": g["usable"].sum()})
    out["pm25_obs"] = sd[sd["usable"]].groupby(["cell_id", "date"])["pm25"].mean()
    return out.reset_index()[cols]


def build(grid: Grid, dates: pd.DatetimeIndex, aod_parts: list[pd.DataFrame], weather: pd.DataFrame,
          pblh: pd.DataFrame, fires: pd.DataFrame, station_days: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cell_days, training).

    Training rows are usable station-days with the features of the cell the
    station sits in: one row per site, not per cell, so whole sites can be
    held out when testing (group on site_id).
    """
    keys = ["cell_id", "date"]
    table = base_table(grid, dates).merge(combine_aod(aod_parts), on=keys, how="left")
    for extra in (weather, pblh, fires):
        if extra is not None and not extra.empty:
            table = table.merge(extra, on=keys, how="left")
    sd = station_cells(drop_duplicate_sites(station_days), grid)
    table = table.merge(cell_station_summary(sd), on=keys, how="left")
    table["n_stations"] = table["n_stations"].fillna(0).astype(int)
    table["n_usable"] = table["n_usable"].fillna(0).astype(int)
    table["doy"] = table["date"].dt.dayofyear
    table["dow"] = table["date"].dt.dayofweek

    feature_cols = [c for c in table.columns if c not in ("pm25_obs", "n_stations", "n_usable")]
    usable = sd[sd["usable"].astype(bool)] if not sd.empty else sd
    training = usable[["site_id", "station_id", "station", "source", "date", "cell_id", "pm25"]].merge(
        table[feature_cols], on=keys, how="left")
    return table, training


def coverage_report(cell_days: pd.DataFrame, station_days: pd.DataFrame, region: str,
                    date_from: str, date_to: str, notes: list[str] | None = None) -> str:
    n = len(cell_days)
    lines = [
        f"# Coverage: {region}, {date_from} to {date_to}",
        "",
        f"{cell_days['cell_id'].nunique()} cells x {cell_days['date'].nunique()} days = {n} cell-days.",
        "",
        "| Input | Cell-days with a value | Share |",
        "|---|---|---|",
    ]

    def row(label, mask):
        k = int(mask.sum())
        lines.append(f"| {label} | {k} | {100 * k / n:.1f}% |" if n else f"| {label} | 0 | - |")

    for c in sorted(c for c in cell_days.columns if c.startswith("aod_n_")):
        row(f"AOD, {c[len('aod_n_'):]}", cell_days[c].fillna(0) > 0)
    if "aod" in cell_days:
        row("AOD, any satellite", cell_days["aod"].notna())
    for col, label in [("t2m", "Weather"), ("blh_mean", "Boundary layer height")]:
        if col in cell_days:
            row(label, cell_days[col].notna())
    for c in sorted(c for c in cell_days.columns if c.startswith("fires_50km_")):
        row(f"Fire data, {c[len('fires_50km_'):]}", cell_days[c].notna())
    row("Any ground station", cell_days["n_stations"] > 0)
    row("Usable ground reading", cell_days["n_usable"] > 0)
    if "aod" in cell_days:
        row("Usable ground reading and AOD", (cell_days["n_usable"] > 0) & cell_days["aod"].notna())

    if notes:
        lines += ["", "## Notes", ""] + [f"- {x}" for x in notes]

    lines += ["", "## Ground stations", ""]
    sd = drop_duplicate_sites(station_days)
    if sd.empty:
        lines.append("No station data.")
        return "\n".join(lines) + "\n"
    lines.append(f"{sd['station_id'].nunique()} stations, {len(sd)} station-days, "
                 f"{int(sd['usable'].sum())} usable ({100 * sd['usable'].mean():.1f}%).")
    lines += ["", "| Flag | Station-days |", "|---|---|"]
    for c in FLAG_COLS:
        if c in sd:
            lines.append(f"| {c} | {int(sd[c].sum())} |")
    worst = (sd.groupby(["station_id", "station"], dropna=False)
             .agg(days=("date", "size"), flagged=("usable", lambda s: int((~s.astype(bool)).sum())))
             .sort_values("flagged", ascending=False).head(10))
    worst = worst[worst["flagged"] > 0]
    if not worst.empty:
        lines += ["", "Most flagged stations:", "", "| Station | Id | Days | Flagged |", "|---|---|---|---|"]
        for (sid, name), r in worst.iterrows():
            lines.append(f"| {name} | {sid} | {r['days']} | {r['flagged']} |")
    return "\n".join(lines) + "\n"


def audit_summary(audit: pd.DataFrame) -> list[str]:
    """A few lines on how the published PM2.5 index compares with the index
    recomputed from hourly concentrations (a consistency check: both come
    from CPCB's monitors)."""
    a = audit.dropna(subset=["ratio"])
    unmatched = audit.attrs.get("unmatched_stations", [])
    extra = [f"{len(unmatched)} published station(s) had no OpenAQ sensor within 300 m and were not compared."] \
        if unmatched else []
    if a.empty:
        return extra
    low = a[a["ratio"] < 0.8]
    high = a[a["ratio"] > 1.25]
    return [
        f"Published CPCB PM2.5 index vs index recomputed from OpenAQ hours: {len(a)} station-hours, "
        f"median ratio {a['ratio'].median():.2f}.",
        f"Published at least 20% lower: {len(low)} ({100 * len(low) / len(a):.1f}%); "
        f"at least 25% higher: {len(high)} ({100 * len(high) / len(a):.1f}%).",
        f"Values revised after publication: {int(a['revised'].sum())}; published late: {int(a['late_value'].sum())}.",
    ] + extra
