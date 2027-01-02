"""Turn the store into the files the website reads, and write the bulletin."""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, daily, liverecord
from .checks import FLAG_COLS
from .grid import Grid

LAYERS = {  # column: (label, unit, decimals)
    "pm25_est": ("Estimated PM2.5 (model)", "µg/m³", 0),  # only listed once a model exists
    "aod": ("Aerosol optical depth (satellite haze)", "", 2),
    "fires_50km": ("Fires within about 50 km (NOAA-20)", "fires", 0),
    "fires_cell": ("Fires in the cell (NOAA-20)", "fires", 0),
    "t2m": ("Temperature", "°C", 1),
    "rh": ("Relative humidity", "%", 0),
    "wind_speed": ("Wind speed", "m/s", 1),
    "blh_mean": ("Boundary layer height (mixing depth)", "m", 0),
    "precip": ("Rain", "mm", 1),
}
FLAG_WORDS = {
    "bad_range": "a reading outside 1 to 1000 µg/m³",
    "stuck": "the same value for 6 or more hours",
    "at_ceiling": "readings parked just under the 999 instrument limit",
    "low_coverage": "fewer than 18 valid hours",
    "gaps_when_dirty": "missing hours while nearby stations were unusually polluted",
    "network_gap": "silent together with most nearby stations",
    "censor_suspect": "a gap right next to a very high reading",
    "dip_vs_neighbours": "3 or more hours far below nearby stations",
    "low_vs_neighbours": "a daily mean under half of nearby stations on a polluted day",
}
# India National AQI bands for the 24-hour PM2.5 mean (ug/m3).
NAQI = [(30, "Good"), (60, "Satisfactory"), (90, "Moderate"), (120, "Poor"), (250, "Very poor"),
        (math.inf, "Severe")]
REGION_NAMES = {"delhi_ncr": "Delhi NCR", "punjab_haryana": "Punjab and Haryana", "mumbai": "Mumbai",
                "india": "India"}  # ﹏𓊝﹏


def naqi(pm25: float) -> str:
    if pm25 is None or pm25 != pm25:
        return ""
    return next(name for limit, name in NAQI if round(pm25) <= limit)


def _clean(values, decimals: int) -> list:
    arr = np.asarray(values, dtype="float64")
    return [None if not np.isfinite(v) else (int(round(v)) if decimals == 0 else round(float(v), decimals))
            for v in arr]


def _dt(s) -> pd.Series:
    return pd.to_datetime(s)


def day_payload(cells: pd.DataFrame, stations: pd.DataFrame, grid: Grid, date: pd.Timestamp, state: dict,
                last: pd.Timestamp | None = None) -> dict:
    """One day's layers, stations and source status. A source that has not
    delivered is "pending" while the daily job still looks for it, and
    "missing" once the day is older than that look-back."""
    day = cells[_dt(cells["date"]) == date].set_index("cell_id").reindex(range(grid.n_cells))
    layers = {c: _clean(day[c], dec) for c, (_, _, dec) in LAYERS.items() if c in day}
    estimate = None
    if "pm25_est" in day and day["pm25_est"].notna().any():
        # The likely range and which model variant made each estimate
        # (3 all inputs, 2 no boundary layer height, 1 no weather).
        estimate = {"lo": _clean(day["pm25_lo"], 0), "hi": _clean(day["pm25_hi"], 0),
                    "variant": _clean(day["pm25_model"], 0),
                    "near": _clean(day["pm25_near_km"], 0) if "pm25_near_km" in day else None,
                    "note": model_note(date, state.get("model") or {})}
    st = stations[_dt(stations["date"]) == date]
    st_rows = []
    for _, r in st.sort_values("station_id").iterrows():
        flags = [f for f in str(r.get("flags") or "").split(",") if f]
        st_rows.append({
            "id": r["station_id"], "name": r.get("station") or r["station_id"], "site": r.get("site_id"),
            "lat": None if pd.isna(r["lat"]) else round(float(r["lat"]), 5),
            "lon": None if pd.isna(r["lon"]) else round(float(r["lon"]), 5),
            "pm25": None if pd.isna(r["pm25"]) else round(float(r["pm25"]), 1),
            "hours": int(r["n_hours"]) if pd.notna(r["n_hours"]) else 0,
            "flags": flags, "usable": bool(r["usable"]),
        })
    have = {c: bool(day[c].notna().any()) for c in ("aod", "t2m", "blh_mean", "fires_50km") if c in day}
    last = last or date
    age = (last - date).days
    from .daily import aod_day_status

    aod = aod_day_status(state.get("aod", {}).get(date.strftime("%Y-%m-%d")))
    if aod in ("pending", "error") and age >= config.DAILY_AOD_DAYS:
        aod = "missing"
    return {
        "date": date.strftime("%Y-%m-%d"),
        "layers": layers,
        "estimate": estimate,
        "stations": st_rows,
        "status": {
            "aod": aod,
            "weather": have.get("t2m", False),
            "weather_due": age + 1 < config.DAILY_WEATHER_DAYS + 6,
            "pblh": have.get("blh_mean", False),
            "pblh_due": age < config.DAILY_PBLH_DAYS,
            "fires": have.get("fires_50km", False),
        },
    }


STALE_AFTER_DAYS = 45


def model_note(date: pd.Timestamp, info: dict) -> str:
    """A warning for a day the model's tests do not cover well: far past the
    end of its training data, or at a time of year it was not trained on."""
    notes = []
    if info.get("months") and date.month not in info["months"]:
        notes.append(f"the model was not trained on any {date:%B} data")
    if info.get("data_to"):
        after = (date - pd.Timestamp(info["data_to"])).days
        if after > STALE_AFTER_DAYS:
            notes.append(f"this day is {after} days after the model's training data ends")
    return "; ".join(notes)


def station_summary(stations: pd.DataFrame, last: pd.Timestamp, days: int) -> dict:
    first = last - pd.Timedelta(days=days - 1)
    st = stations[(_dt(stations["date"]) >= first) & (_dt(stations["date"]) <= last)]
    rows = []
    for sid, g in st.groupby("station_id"):
        usable = g[g["usable"].astype(bool)]
        rows.append({
            "id": sid, "name": g["station"].dropna().iloc[0] if g["station"].notna().any() else sid,
            "site": g["site_id"].iloc[0] if "site_id" in g else None,
            "days": int(len(g)), "usable_days": int(len(usable)),
            "silent_days": int((g["n_hours"] == 0).sum()),
            "mean_pm25": None if usable.empty else round(float(usable["pm25"].mean()), 1),
            "flags": {f: int(g[f].astype(bool).sum()) for f in FLAG_COLS if f in g and g[f].astype(bool).any()},
        })
    rows.sort(key=lambda r: (-(r["days"] - r["usable_days"]), r["name"]))
    return {"first": first.strftime("%Y-%m-%d"), "last": last.strftime("%Y-%m-%d"), "stations": rows,
            "flag_words": FLAG_WORDS}


def audit_summary(audit: pd.DataFrame, unmatched: list) -> dict:
    if audit is None or audit.empty or "ratio" not in audit:
        return {"rows": 0, "unmatched": len(unmatched)}
    a = audit.dropna(subset=["ratio"])
    per = []
    for st, g in a.groupby("station"):
        per.append({"station": st, "hours": int(len(g)), "median_ratio": round(float(g["ratio"].median()), 2),
                    "share_low": round(float((g["ratio"] < 0.8).mean()), 3),
                    "revised": int(g["revised"].astype(bool).sum()), "late": int(g["late_value"].astype(bool).sum())})
    per.sort(key=lambda r: r["median_ratio"])
    return {"rows": int(len(a)), "median_ratio": round(float(a["ratio"].median()), 2) if len(a) else None,
            "share_low": round(float((a["ratio"] < 0.8).mean()), 3) if len(a) else None,
            "unmatched": len(unmatched), "stations": per}


def one_per_site(stations: list[dict]) -> list[dict]:
    """A site listed under two sensor ids is counted once: the usable sensor
    with the most hours stands for it."""
    best = {}
    for s in stations:
        key = s.get("site") or s["id"]
        rank = (s["usable"], s["hours"], -len(s["flags"]))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, s)
    return [v[1] for v in best.values()]


def bulletin(payload: dict, region: str, failures: dict, audit_rows: pd.DataFrame | None,
             recent: bool = False, live_day: dict | None = None) -> str:
    """The bulletin for one day. `recent` marks a day whose readings may still
    be arriving (OpenAQ receives CPCB data with a delay); such bulletins are
    written again by later runs."""
    date = pd.Timestamp(payload["date"])
    name = REGION_NAMES.get(region, region)
    st = one_per_site(payload["stations"])
    usable = [s for s in st if s["usable"]]
    reporting = [s for s in st if s["hours"] > 0]
    flagged = [s for s in st if s["flags"] and s["hours"] > 0]
    lines = [f"# {name} air quality bulletin, {date.day} {date:%B %Y}", ""]
    lines.append(f"Covers the India day from midnight to midnight. Made on {datetime.now(timezone.utc):%d %b %Y, %H:%M} UTC.")
    lines += ["", "## Ground stations", ""]
    if not st:
        lines.append("No ground station data for this day.")
    else:
        so_far = " so far" if recent else ""
        lines.append(f"{len(reporting)} of {len(st)} PM2.5 monitoring sites have data for this day{so_far}. "
                     f"{len(usable)} passed every check; "
                     f"{len(flagged)} {'was' if len(flagged) == 1 else 'were'} flagged for a closer look.")
        if usable:
            vals = sorted(s["pm25"] for s in usable)
            med = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
            lines.append(f"The median of the checked daily means was {med:.0f} µg/m³ ({naqi(med)} on the national scale).")
            lines += ["", "Highest checked daily means:", "", "| Station | PM2.5 (µg/m³) | Category |", "|---|---|---|"]
            for s in sorted(usable, key=lambda s: -s["pm25"])[:5]:
                lines.append(f"| {s['name']} | {s['pm25']:.0f} | {naqi(s['pm25'])} |")
        if flagged:
            lines += ["", "Flagged for a closer look (a flag is a reason to check, not proof of a fault):", ""]
            for s in sorted(flagged, key=lambda s: s["name"]):
                words = "; ".join(FLAG_WORDS.get(f, f) for f in s["flags"])
                lines.append(f"- {s['name']}: {words}")
        silent = [s for s in st if s["hours"] == 0]
        if silent:
            lines += ["", f"No data received from: {', '.join(sorted(s['name'] for s in silent))}."]
        if recent and len(reporting) < 0.5 * len(st):
            lines += ["", "Readings reach the data source with a delay, so this day is incomplete. "
                          "This bulletin is updated by the next runs as readings arrive."]

    lines += ["", "## Satellite and weather", ""]
    aod = [v for v in payload["layers"].get("aod", []) if v is not None]
    n = len(payload["layers"].get("aod", [])) or 1
    status = payload["status"]
    if status["aod"] in ("pending", "missing", "error"):
        lines.append({"pending": "Satellite aerosol: not published yet for this day.",
                      "missing": "Satellite aerosol: not collected for this day.",
                      "error": "Satellite aerosol: the download failed; it will be tried again."}[status["aod"]])
    else:
        kind = "near real time copy" if status["aod"] == "nrt" else "standard product"
        lines.append(f"Satellite aerosol ({kind}): {100 * len(aod) / n:.0f}% of the area had a usable retrieval "
                     f"(cloud, fog and very thick haze can block it).")
    cell_fires = [v for v in payload["layers"].get("fires_cell", []) if v is not None]
    if status["fires"] and cell_fires:
        lines.append(f"Fire detections inside the area (NOAA-20, day and night passes): {sum(cell_fires)}.")
    else:
        lines.append("Fire detections: not available for this day.")
    lines.append("Weather: included." if status["weather"] else
                 "Weather: not published yet (ERA5 arrives about 5 days late).")
    lines.append("Boundary layer height: included." if status["pblh"] else
                 "Boundary layer height: not published yet (MERRA-2 arrives a few weeks late).")

    if audit_rows is not None and not audit_rows.empty:
        a = audit_rows[_dt(audit_rows["last_update"]).dt.normalize() == date].dropna(subset=["ratio"])
        if len(a):
            low = (a["ratio"] < 0.8).mean()
            lines += ["", "## Published AQI check", "",
                      f"{len(a)} published station-hours were compared with the index recomputed from the "
                      f"hourly readings behind them. Median ratio {a['ratio'].median():.2f}; "
                      f"published at least 20% lower in {100 * low:.0f}% of hours."]
    if failures:
        lines += ["", "## Problems in this run", ""]
        lines += ["- model: the trained model could not be applied, so this day has no estimate. "
                  "Check the model files." if k == "model" else
                  f"- {k}: could not be updated today and will be tried again tomorrow." for k in sorted(failures)]
    lines += ["", "## Estimate for the whole area", ""]
    est = payload.get("estimate")
    vals = [v for v in payload["layers"].get("pm25_est", []) if v is not None]
    if est and vals:
        total = len(payload["layers"]["pm25_est"])
        med = float(np.median(vals))
        counts = {}
        for v in vals:
            counts[naqi(v)] = counts.get(naqi(v), 0) + 1
        shares = ", ".join(f"{name} {100 * counts[name] / len(vals):.0f}%" for _, name in NAQI if name in counts)
        variants = {3: "all inputs", 2: "no boundary layer height yet", 1: "satellite haze, no weather yet"}
        used = sorted({v for v in est["variant"] if v is not None}, reverse=True)
        lines.append(f"The model estimates PM2.5 for {100 * len(vals) / total:.0f}% of the area's "
                     f"{total} grid cells (about 10 km each); the middle cell value is {med:.0f} µg/m³ ({naqi(med)}). "
                     f"Share of estimated cells by national band: {shares}.")
        lines.append(f"Model inputs for this day: {', '.join(variants[v] for v in used)}. "
                     "Each cell has a likely range (hover on the map); the model report gives its held-out errors.")
        if est.get("note"):
            lines.append(f"Less reliable than usual: {est['note']}.")
        lines.append("Near monitors, the estimate is shifted towards that day's readings; with no monitor "
                     "within reach it is the model alone.")
        if live_day:
            base = (f"; distance weighting of the monitors in other cells, with their final readings, was off by "
                    f"{live_day['mae_baseline']}" if live_day.get("mae_baseline") is not None else "")
            lines.append(f"Live check: at {live_day['n']} monitors, the estimate first published on "
                         f"{live_day['published']} (without any reading from the monitor's own cell) was off by "
                         f"{live_day['mae_first']} µg/m³ on average{base}.")
    else:
        lines.append("No model estimate for this day: the model has not been trained yet, or its inputs are "
                     "missing (before weather arrives, an estimate needs satellite haze, which cloud can block).")
    lines.append("")
    return "\n".join(lines)


def publish(store, region: str, site_dir: Path, bulletin_dir: Path | None = None,
            keep_days: int = config.SITE_KEEP_DAYS, window_days: int = config.DAILY_GROUND_DAYS,
            model_dir: Path | None = None) -> list[str]:
    """Write site_dir/data/... and the bulletins for the recent days. Returns
    the published dates, newest first."""
    data = Path(site_dir) / "data" / region
    if data.exists():
        shutil.rmtree(data)
    (data / "days").mkdir(parents=True)
    (data / "bulletins").mkdir(parents=True)
    grid = store.grid
    cells, stations = store.cells, store.stations
    last = pd.Timestamp(store.state.get("last_day") or _dt(cells["date"]).max())
    dates = sorted({d for d in _dt(cells["date"]) if d <= last}, reverse=True)[:keep_days]

    payloads = {}
    for d in dates:
        payloads[d] = day_payload(cells, stations, grid, d, store.state, last)
        (data / "days" / f"{d:%Y-%m-%d}.json").write_text(json.dumps(payloads[d], separators=(",", ":")))

    # Ground readings keep arriving for days, and the daily job fetches the
    # last `window_days` again each run, so their bulletins are rewritten too.
    live = liverecord.score(store.live, cells, daily.monitors(store)) if "pm25_check" in cells else None
    per_day = live.pop("per_day") if live else {}
    bulletin_dir = Path(bulletin_dir) if bulletin_dir else None
    written = []
    for d in [d for d in dates if (last - d).days < window_days]:
        failures = store.state.get("failures", {}) if d == last else {}
        text = bulletin(payloads[d], region, failures, store.audit, recent=(last - d).days < 3,
                        live_day=per_day.get(f"{d:%Y-%m-%d}"))
        if bulletin_dir:
            bulletin_dir.mkdir(parents=True, exist_ok=True)
            (bulletin_dir / f"{d:%Y-%m-%d}.md").write_text(text)
        (data / "bulletins" / f"{d:%Y-%m-%d}.md").write_text(text)
        written.append(f"{d:%Y-%m-%d}")
    bulletins = written
    if bulletin_dir and bulletin_dir.exists():
        for f in sorted(bulletin_dir.glob("*.md"), reverse=True)[:keep_days]:
            if f.stem not in written:
                shutil.copy(f, data / "bulletins" / f.name)
        bulletins = [f.stem for f in sorted(bulletin_dir.glob("*.md"), reverse=True)[:keep_days]]

    (data / "stations.json").write_text(json.dumps(station_summary(stations, last, window_days)))
    (data / "audit.json").write_text(json.dumps(audit_summary(store.audit, store.state.get("audit_unmatched", []))))
    has_model = "pm25_est" in cells and cells["pm25_est"].notna().any()
    report = Path(model_dir or config.MODEL_DIR) / region / "report.md"
    if has_model and report.exists():
        shutil.copy(report, data / "model-report.md")
    index = {
        "region": region, "name": REGION_NAMES.get(region, region),
        "bbox": [grid.west, grid.south, grid.east, grid.north], "step": grid.step, "nx": grid.nx, "ny": grid.ny,
        "dates": [f"{d:%Y-%m-%d}" for d in dates], "bulletins": bulletins,
        "layers": {c: {"label": lab, "unit": unit} for c, (lab, unit, _) in LAYERS.items()
                   if c != "pm25_est" or has_model},
        "model": ({**store.state.get("model", {}), "report": (data / "model-report.md").exists()}
                  if has_model else None),
        "live": live,
        "naqi": [[None if math.isinf(lim) else lim, name] for lim, name in NAQI],
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "failures": store.state.get("failures", {}),
    }
    (data / "index.json").write_text(json.dumps(index))
    regions_file = Path(site_dir) / "data" / "regions.json"
    regions = json.loads(regions_file.read_text()) if regions_file.exists() else []
    if region not in regions:
        regions.append(region)
    regions_file.write_text(json.dumps(sorted(regions)))
    return index["dates"]
