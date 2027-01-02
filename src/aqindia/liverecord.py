"""Scoring the live record: the first estimate the site published for each
cell-day, against the monitor readings that arrived later. ﹏𓊝﹏

Only days after the end of the model's training data count, and only
estimates first published within LIVE_MAX_DELAY_DAYS of the day: when a model
is first deployed, the days between its training data and the deploy date are
estimated at once with complete readings, which is not the live case. At a
cell with a monitor, the estimate scored is the "check" one: shifted only by
monitors in other cells, so it never uses a reading from its own cell.

The baseline is distance weighting of the final readings at monitors in other
cells that day. It gets readings that had often not arrived when the estimate
was first published, so the comparison favours the baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import model

LIVE_MAX_DELAY_DAYS = 3


def score(live: pd.DataFrame, cells: pd.DataFrame, monitors: pd.DataFrame) -> dict | None:
    if live is None or live.empty or monitors is None or monitors.empty:
        return None
    rec = live.assign(date=pd.to_datetime(live["date"]), published=pd.to_datetime(live["published"]),
                      model_data_to=pd.to_datetime(live["model_data_to"]))
    rec = rec[rec["date"] > rec["model_data_to"]]
    late = int(((rec["published"] - rec["date"]).dt.days > LIVE_MAX_DELAY_DAYS).sum())
    rec = rec[(rec["published"] - rec["date"]).dt.days <= LIVE_MAX_DELAY_DAYS]
    mons = monitors.assign(date=pd.to_datetime(monitors["date"]))
    m = mons.merge(rec, on=["cell_id", "date"])
    if m.empty:
        return None
    latest = cells[["cell_id", "date", "pm25_check", "pm25_check_lo", "pm25_check_hi"]].rename(
        columns=lambda c: c.replace("pm25_check", "latest")).assign(date=lambda d: pd.to_datetime(d["date"]))
    m = m.merge(latest, on=["cell_id", "date"], how="left").reset_index(drop=True)
    obs = m["pm25"].to_numpy(float)
    first = m["pm25_check"].to_numpy(float)
    base = model.idw(mons, m[["date", "lat", "lon", "site_id", "cell_id"]], exclude="cell_id")
    both = np.isfinite(base)
    per_day = {}
    for d, g in m.assign(base=base).groupby("date"):
        b = g["base"].notna()
        per_day[f"{d:%Y-%m-%d}"] = {
            "n": int(len(g)), "published": f"{g['published'].min():%Y-%m-%d}",
            "mae_first": round(float((g["pm25_check"] - g["pm25"]).abs().mean()), 1),
            "mae_baseline": round(float((g.loc[b, "base"] - g.loc[b, "pm25"]).abs().mean()), 1) if b.any() else None,
        }
    return {
        "rows": int(len(m)), "cells": int(m["cell_id"].nunique()), "days": int(m["date"].nunique()),
        "from": f"{m['date'].min():%Y-%m-%d}", "to": f"{m['date'].max():%Y-%m-%d}",
        "delay_days": float(np.median((m["published"] - m["date"]).dt.days)),
        "max_delay_days": LIVE_MAX_DELAY_DAYS, "left_out_late": late,
        "first_published": model.metrics(obs, first, m["pm25_check_lo"].to_numpy(float),
                                         m["pm25_check_hi"].to_numpy(float)),
        "latest": model.metrics(obs, m["latest"].to_numpy(float), m["latest_lo"].to_numpy(float),
                                m["latest_hi"].to_numpy(float)),
        "first_where_baseline_exists": model.metrics(obs[both], first[both]),
        "baseline_idw": model.metrics(obs[both], base[both]),
        "vs_baseline": model.week_bootstrap(m["date"][both], first[both] - obs[both], base[both] - obs[both]),
        "per_day": per_day,
    }
