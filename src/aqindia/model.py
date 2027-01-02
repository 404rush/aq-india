"""PM2.5 model: daily PM2.5 for every cell, with a likely range.

What it learns from: usable station-days (after the checks) and the features
of the cell each station sits in: satellite haze, weather, boundary layer
height, fires, place and time of year.

How it is built
  * Gradient-boosted trees (LightGBM), one per quantile (10th, 50th and 90th
    percentile), fitted to log(1 + PM2.5). The estimate is the middle one, so
    it is a typical (median) value for the cell-day.
  * Three variants, because inputs arrive late: "full" (everything), "no_blh"
    (no boundary layer height, which comes weeks late) and "no_weather"
    (satellite haze, fires, place and time, for the days before ERA5 is out;
    it needs satellite haze, so a cloudy day without weather gets no estimate).
    Each cell-day gets the richest variant its inputs allow.
  * The 10 to 90 percent range is widened by conformal calibration, using
    held-out errors, so that about 80 % of readings fall inside it.

How it is tested (no test sees the readings it is scored on)
  * Next two weeks: trained on data up to a cut-off date, scored on the 14
    days after it, at the last 3 cut-offs. This is what the site does in the
    first two weeks after training, so it is the headline score. The baseline is the fairest
    alternative the site could offer: distance weighting of the other
    monitors' readings on that same day.
  * Held-out days: whole 14-day blocks left out at random (data from before
    and after them stays in). Required before a variant is saved.
  * Held-out areas: whole 0.5 degree areas left out, while other areas'
    readings on the same days stay in: filling a past day for a place with
    no monitor.
  * The published range uses the widest calibration of the three.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .grid import haversine_km

log = logging.getLogger(__name__)

QUANTILES = (0.1, 0.5, 0.9)  # ﹏𓊝﹏
COVERAGE = 0.8  # the 10th to 90th percentile
# Day of year as a circle, so late December and early January are neighbours.
BASE_FEATURES = ["aod", "fires_cell", "fires_50km", "frp_50km", "lat", "lon", "doy_sin", "doy_cos", "dow"]
WEATHER_FEATURES = ["t2m", "rh", "wind_speed", "wind_u", "wind_v", "pressure", "precip"]
BLH_FEATURES = ["blh_mean", "blh_min"]
VARIANTS = {  # name: (level, features); higher level = richer inputs
    "full": (3, BASE_FEATURES + WEATHER_FEATURES + BLH_FEATURES),
    "no_blh": (2, BASE_FEATURES + WEATHER_FEATURES),
    "no_weather": (1, BASE_FEATURES),
}
MIN_ROWS = 300
MIN_SITES = 8
N_FOLDS = 5
BLOCK_DEG = 0.5
BLOCK_DAYS = 14
IDW_RADIUS_KM = 100.0
PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 7,
    "deterministic": True,
    "num_threads": 2,
}
N_ROUNDS = 400


# ---------------------------------------------------------------- data

NOT_FEATURES = ("pm25_obs", "n_stations", "n_usable")  # and every pm25_* estimate column


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["date"])
    angle = 2 * np.pi * (d.dt.dayofyear - 1) / np.where(d.dt.is_leap_year, 366, 365)
    return df.assign(doy=d.dt.dayofyear, dow=d.dt.dayofweek, doy_sin=np.sin(angle), doy_cos=np.cos(angle))


def place_time(cells: pd.DataFrame, grid) -> pd.DataFrame:
    """Add the cell centre and day of year / week, which the store does not keep."""
    out = cells.drop(columns=[c for c in ("lat", "lon", "doy", "dow") if c in cells]).copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.merge(grid.cells()[["cell_id", "lat", "lon"]], on="cell_id", how="left")
    return add_season(out)


def training_from_store(store) -> pd.DataFrame:
    """Training rows from the daily job's store: usable site-days with the
    features of their cell."""
    from . import join

    if store.stations.empty or store.cells.empty:
        return pd.DataFrame()
    sd = join.station_cells(join.drop_duplicate_sites(store.stations), store.grid)
    sd = sd[sd["usable"].astype(bool)].assign(date=lambda d: pd.to_datetime(d["date"]))
    cells = place_time(store.cells, store.grid)
    feats = [c for c in cells.columns if c not in NOT_FEATURES and not c.startswith("pm25_")]
    return sd[["site_id", "station_id", "date", "cell_id", "pm25"]].merge(cells[feats], on=["cell_id", "date"], how="left")


def load_training(paths: list[Path], stores: list | None = None) -> pd.DataFrame:
    """All training rows from week1 outputs (training.parquet files, or folders
    holding them) and from daily-job stores. A station-day found twice keeps
    the last copy; so does a site-day (site ids are rebuilt on each run, so the
    station id is the one that stays the same)."""
    frames = []
    for p in map(Path, paths):
        if not p.exists():
            raise SystemExit(f"{p} does not exist")
        files = [p] if p.is_file() else sorted(p.rglob("training.parquet"))
        frames += [pd.read_parquet(f) for f in files]
    for st in stores or []:
        frames.append(training_from_store(st))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    for i, f in enumerate(frames):
        if "site_id" not in f or f["site_id"].isna().any():
            site = f["site_id"] if "site_id" in f else pd.Series(np.nan, index=f.index)
            frames[i] = f.assign(site_id=site.fillna("site:" + f["station_id"].astype(str)))
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["pm25", "lat", "lon"])
    df = df[df["pm25"] > 0]
    df = df.drop_duplicates(["station_id", "date"], keep="last")
    df = df.drop_duplicates(["site_id", "date"], keep="last").reset_index(drop=True)
    return add_season(df)


def matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for f in features:
        X[f] = pd.to_numeric(df[f], errors="coerce") if f in df else np.nan
    return X.astype("float64")


def usable_for(df: pd.DataFrame, variant: str) -> pd.Series:
    """Rows that have the inputs a variant needs (satellite haze may be missing)."""
    level = VARIANTS[variant][0]
    ok = pd.Series(True, index=df.index)
    if level == 1:  # place and season alone say too little for a day
        ok &= df["aod"].notna() if "aod" in df else False
    if level >= 2:
        ok &= df["t2m"].notna() if "t2m" in df else False
    if level >= 3:
        ok &= df["blh_mean"].notna() if "blh_mean" in df else False
    return ok


# ---------------------------------------------------------------- fitting

def fit(X: pd.DataFrame, y: np.ndarray) -> dict:
    import lightgbm as lgb

    models = {}
    for q in QUANTILES:
        ds = lgb.Dataset(X, label=y, free_raw_data=False)
        models[q] = lgb.train({**PARAMS, "alpha": q}, ds, num_boost_round=N_ROUNDS)
    return models


def predict_log(models: dict, X: pd.DataFrame) -> np.ndarray:
    """Columns lo, mid, hi in log space, sorted so they never cross."""
    raw = np.column_stack([models[q].predict(X) for q in QUANTILES])
    return np.sort(raw, axis=1)


def folds(groups: pd.Series, k: int = N_FOLDS, seed: int = 7) -> np.ndarray:
    """Fold number per row; every group (day block or area) sits in one fold."""
    uniq = np.array(sorted(groups.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return groups.map(fold_of).to_numpy()


def conformal_margin(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, coverage: float = COVERAGE) -> float:
    """How much to widen the range so that `coverage` of readings fall in it."""
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * coverage) / n)
    # Never narrower than the fitted quantiles, so the estimate stays inside its range.
    return max(0.0, float(np.quantile(scores, level, method="higher")))


def idw(train: pd.DataFrame, test: pd.DataFrame, radius_km: float = IDW_RADIUS_KM,
        exclude: str = "site_id") -> np.ndarray:
    """Baseline: each test row from the same day's readings at other sites
    within radius_km, weighted by 1 / distance squared. A reading with the
    same `exclude` value as the row (its own site, or every monitor in its
    own cell) is never used, so `train` may be the test rows themselves."""
    out = np.full(len(test), np.nan)
    tr_by_day = {d: g for d, g in train.groupby("date")}
    pos = {idx: i for i, idx in enumerate(test.index)}
    for d, g in test.groupby("date"):
        tr = tr_by_day.get(d)
        if tr is None or tr.empty:
            continue
        dist = haversine_km(g["lat"].to_numpy()[:, None], g["lon"].to_numpy()[:, None],
                            tr["lat"].to_numpy()[None, :], tr["lon"].to_numpy()[None, :])
        w = np.where(dist <= radius_km, 1.0 / np.maximum(dist, 0.5) ** 2, 0.0)
        key = exclude if exclude in g and exclude in tr else "site_id"  # never exclude nothing
        if key in g and key in tr:
            w[g[key].to_numpy()[:, None] == tr[key].to_numpy()[None, :]] = 0.0
        s = w.sum(axis=1)
        val = np.where(s > 0, (w * tr["pm25"].to_numpy()[None, :]).sum(axis=1) / np.where(s > 0, s, 1), np.nan)
        for idx, v in zip(g.index, val):
            out[pos[idx]] = v
    return out


def metrics(y: np.ndarray, pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
    ok = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    if len(y) == 0:
        return {"n": 0}
    err = pred - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    out = {
        "n": int(len(y)),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 1),
        "mae": round(float(np.abs(err).mean()), 1),
        "bias": round(float(err.mean()), 1),
        "r2": round(float(1 - (err ** 2).sum() / ss_tot), 3) if ss_tot > 0 else None,
        "median_abs_pct": round(float(np.median(np.abs(err) / np.maximum(y, 1)) * 100), 1),
    }
    if lo is not None and hi is not None:
        lo, hi = lo[ok], hi[ok]
        out["coverage"] = round(float(((y >= lo) & (y <= hi)).mean()), 3)
        out["mean_width"] = round(float((hi - lo).mean()), 1)
    return out


SCHEMES = {
    "forward": ("Next two weeks", None,
                "trained on data up to a cut-off date and scored on the 14 days after it, at the last "
                "3 cut-offs; this is what the site does in the first two weeks after training. Baseline: other monitors' "
                "readings on that same day"),
    "days": ("Held-out days", "block_days",
             "whole 14-day blocks left out at random, so the model has data from before and after them; "
             "baseline: other monitors' readings on that same day"),
    "areas": ("Held-out areas", "block_area",
              "whole 0.5 degree areas left out, while other areas' readings on the same days stay in "
              "(filling a past day for a place with no monitor); baseline: readings in other areas on that day"),
}
N_ORIGINS = 3
MIN_TRAIN_DAYS = 28


def add_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Day blocks, 0.5 degree areas, and a key for the 0.1 degree cell (rows
    carry the cell centre), so a test can leave out every monitor in a cell."""
    first = df["date"].min()
    return df.assign(
        cell_key=df["lat"].round(4).astype(str) + "," + df["lon"].round(4).astype(str),
        block_days=((df["date"] - first).dt.days // BLOCK_DAYS).astype(str),
        block_area=(np.floor(df["lat"] / BLOCK_DEG).astype(int).astype(str) + "_"
                    + np.floor(df["lon"] / BLOCK_DEG).astype(int).astype(str)))


def _splits(data: pd.DataFrame, scheme: str) -> list[tuple[np.ndarray, np.ndarray]] | str:
    """(train, test) masks for a scheme, or why it cannot run."""
    if scheme == "forward":
        last = data["date"].max()
        out = []
        for k in range(N_ORIGINS, 0, -1):
            cut = last - pd.Timedelta(days=BLOCK_DAYS * k)
            tr = (data["date"] <= cut).to_numpy()
            te = ((data["date"] > cut) & (data["date"] <= cut + pd.Timedelta(days=BLOCK_DAYS))).to_numpy()
            if data.loc[tr, "date"].nunique() >= MIN_TRAIN_DAYS and te.any() \
                    and data.loc[tr, "site_id"].nunique() >= MIN_SITES:
                out.append((tr, te))
        return out or f"needs at least {MIN_TRAIN_DAYS} days before the last {BLOCK_DAYS} days"
    col = SCHEMES[scheme][1]
    n = data[col].nunique()
    if n < N_FOLDS:
        return f"only {n} {'14-day' if scheme == 'days' else '0.5 degree'} blocks in the data; needs {N_FOLDS}"
    fold = folds(data[col])
    return [(fold != k, fold == k) for k in range(N_FOLDS)]


# ---------------------------------------------------------------- same-day monitors
#
# The model alone never sees the day's monitor readings. Where monitors are
# near, their readings are a strong guide, so the estimate is shifted by the
# model's errors at those monitors that day (log space), weighted by
# exp(-distance / length) and shrunk towards no shift when the monitors are
# few or far: shift = sum(w * error) / (sum(w) + shrink).

CORR_COMBOS = [(length, shrink) for length in (10.0, 25.0, 50.0) for shrink in (0.25, 1.0)]
# Cell centres are about 9.5 to 11 km apart, and diagonal neighbours 15 km, so
# the bins are: a monitor in the same cell, one in a touching cell, further.
DIST_BINS_KM = (1.0, 16.0)
DIST_LABELS = ("a monitor in the same cell", "nearest monitor in a touching cell",
               "nearest monitor further away, or none within reach")
REACH_CUTOFF = 3.0  # monitors beyond 3 reach lengths are not used at all
MIN_BIN_ROWS = 30
N_BOOT = 1000


def monitor_shift(targets: pd.DataFrame, sources: pd.DataFrame, combos: list[tuple[float, float]],
                  exclude: str | None = None) -> tuple[dict, np.ndarray]:
    """Shift (log space) for each target row, for each (length_km, shrink).

    targets: date, lat, lon (and the `exclude` column); sources: the same plus
    resid, the model's log error at that monitor. A source with the same
    `exclude` value as the target (its own site, or its own cell) is not used.
    Monitors further than REACH_CUTOFF reach lengths are not used. Also
    returns the distance to the nearest source within reach (NaN if none)."""
    t = targets.reset_index(drop=True)
    shifts = {c: np.zeros(len(t)) for c in combos}
    near = np.full(len(t), np.nan)
    by_day = {d: g for d, g in sources.groupby("date")} if len(sources) else {}
    for d, g in t.groupby("date"):
        src = by_day.get(d)
        if src is None:
            continue
        dist = haversine_km(g["lat"].to_numpy(float)[:, None], g["lon"].to_numpy(float)[:, None],
                            src["lat"].to_numpy(float)[None, :], src["lon"].to_numpy(float)[None, :])
        if exclude:
            dist = np.where(g[exclude].to_numpy()[:, None] == src[exclude].to_numpy()[None, :], np.inf, dist)
        idx = g.index.to_numpy()
        r = src["resid"].to_numpy(float)[None, :]
        reach = max(length for length, _ in combos) * REACH_CUTOFF
        nearest = np.where(dist <= reach, dist, np.inf).min(axis=1)
        near[idx] = np.where(np.isfinite(nearest), nearest, np.nan)
        for length, shrink in combos:
            w = np.where(dist <= length * REACH_CUTOFF, np.exp(-dist / length), 0.0)
            shifts[(length, shrink)][idx] = (w * r).sum(axis=1) / (w.sum(axis=1) + shrink)
    return shifts, near


def dist_bin(near: np.ndarray) -> np.ndarray:
    near = np.where(np.isfinite(near), near, np.inf)
    return np.digitize(near, DIST_BINS_KM)  # 0 near, 1 middle, 2 far or none


def week_bootstrap(dates: pd.Series, err_a: np.ndarray, err_b: np.ndarray, seed: int = 7) -> dict | None:
    """Mean |a| minus mean |b|, with a 90 % interval from resampling whole
    weeks (rows on the same day or week are not independent)."""
    ok = np.isfinite(err_a) & np.isfinite(err_b)
    if ok.sum() == 0:
        return None
    d = pd.to_datetime(pd.Series(dates).to_numpy()[ok])
    wk = ((d - d.min()).days // 7).to_numpy()
    uniq, inv = np.unique(wk, return_inverse=True)
    if len(uniq) < 4:
        return None
    a, b = np.abs(err_a[ok]), np.abs(err_b[ok])
    sa, sb = np.bincount(inv, a), np.bincount(inv, b)
    n = np.bincount(inv).astype(float)
    pick = np.random.default_rng(seed).integers(0, len(uniq), (N_BOOT, len(uniq)))
    diff = (sa[pick].sum(1) - sb[pick].sum(1)) / n[pick].sum(1)
    lo, hi = np.quantile(diff, [0.05, 0.95])
    return {"mae_diff": round(float(a.mean() - b.mean()), 1), "ci90": [round(float(lo), 1), round(float(hi), 1)],
            "weeks": int(len(uniq))}


def verdict(boot: dict | None, a: str, b: str) -> str:
    if not boot:
        return f"Too few weeks to say whether {a} beats {b}."
    lo, hi = boot["ci90"]
    gap = f"mean error {abs(boot['mae_diff'])} µg/m³ {'lower' if boot['mae_diff'] < 0 else 'higher'}; " \
          f"90% interval from resampling whole weeks: {lo} to {hi}"
    if hi < 0:
        return f"{a.capitalize()} beats {b} ({gap})."
    if lo > 0:
        return f"{a.capitalize()} does **not** beat {b} ({gap})."
    return f"No clear difference between {a} and {b} ({gap})."


# ---------------------------------------------------------------- testing

def cross_validate_raw(data: pd.DataFrame, features: list[str], scheme: str,
                       pool: pd.DataFrame | None = None) -> dict | str:
    """Held-out predictions (log space) for one scheme, with the baseline and
    the same-day monitor shifts for every candidate setting. Returns why the
    scheme cannot run, as a string, if it cannot.

    Monitor errors used for the shift: on held-out days (and the next two
    weeks), the other test sites' held-out errors that day, as on a new day
    live; on held-out areas, the fitted errors at monitors in the areas kept
    in, as for a past day inside the training period."""
    pool = data if pool is None else pool
    splits = _splits(data, scheme)
    if isinstance(splits, str):
        return splits
    data = data.reset_index(drop=True)
    y = np.log1p(data["pm25"].to_numpy())
    oof = np.full((len(data), 3), np.nan)
    base = np.full(len(data), np.nan)
    which = np.full(len(data), -1)
    shifts = {c: np.zeros(len(data)) for c in CORR_COMBOS}
    near = np.full(len(data), np.nan)
    # Every test leaves out all monitors in the test row's own cell, for the
    # baseline and for the shift alike: the score is "as for a cell with no
    # monitor", which is what the site is for and what the live record scores.
    cols = ["date", "lat", "lon", "site_id", "cell_key"]
    for k, (tr, te) in enumerate(splits):
        models = fit(matrix(data[tr], features), y[tr])
        oof[te] = predict_log(models, matrix(data[te], features))
        which[te] = k
        test = data[te]
        if scheme == "areas":
            src = pool[~pool["block_area"].isin(set(test["block_area"]))]
            mon = data[tr][cols].assign(resid=y[tr] - predict_log(models, matrix(data[tr], features))[:, 1])
        else:
            src = pool[pool["date"].isin(set(test["date"]))]
            mon = test[cols].assign(resid=y[te] - oof[te, 1])
        base[te] = idw(src, test, exclude="cell_key")
        sh, nr = monitor_shift(test[cols], mon, CORR_COMBOS, exclude="cell_key")
        for c in CORR_COMBOS:
            shifts[c][te] = sh[c]
        near[te] = nr
    done = which >= 0
    d = data[done]
    return {"n_splits": len(splits), "which": which[done], "y": y[done], "oof": oof[done], "base": base[done],
            "shifts": {c: v[done] for c, v in shifts.items()}, "near": near[done],
            "obs": d["pm25"].to_numpy(), "dates": d["date"].reset_index(drop=True),
            "has_aod": d["aod"].notna().to_numpy() if "aod" in d else np.zeros(len(d), bool),
            "test_days": int(d["date"].nunique()),
            "test_from": f"{d['date'].min():%Y-%m-%d}", "test_to": f"{d['date'].max():%Y-%m-%d}"}


def best_combo(raw: dict) -> tuple[float, float]:
    """The shift setting with the lowest held-out mean error."""
    def mae(c):
        return float(np.abs(np.expm1(raw["oof"][:, 1] + raw["shifts"][c]) - raw["obs"]).mean())
    return min(CORR_COMBOS, key=mae)


def _bin_margins(y, lo, hi, bins, rows) -> list[float]:
    """A margin per distance bin. A bin with too few rows takes the margin of
    the next bin out (wider, so on the safe side), or the overall one. The
    tests leave out each row's own cell, so the same-cell bin is always empty
    there and a cell with its own monitor gets the touching-cell margin."""
    out = [conformal_margin(y[rows], lo[rows], hi[rows])] * (len(DIST_BINS_KM) + 1)
    nxt = out[-1]
    for b in reversed(range(len(DIST_BINS_KM) + 1)):
        r = rows & (bins == b)
        out[b] = conformal_margin(y[r], lo[r], hi[r]) if r.sum() >= MIN_BIN_ROWS else nxt
        nxt = out[b]
    return out


def summarise(raw: dict, combo: tuple[float, float]) -> dict:
    """Scores for one scheme: the model alone, the model shifted towards the
    day's monitors, and the baseline. Each split's range is widened with
    margins learned from the other splits only, so the share inside the
    range is honest; the shifted model's margins depend on the distance to
    the nearest monitor."""
    y, oof, which, obs = raw["y"], raw["oof"], raw["which"], raw["obs"]
    sh = raw["shifts"][combo]
    bins = dist_bin(raw["near"])
    band_lo, band_hi = oof[:, 0] + sh, oof[:, 2] + sh  # never changed below: margins come from these
    lo_r, hi_r = oof[:, 0].copy(), oof[:, 2].copy()
    lo_c, hi_c = band_lo.copy(), band_hi.copy()
    for k in range(raw["n_splits"]):
        this, other = which == k, which != k
        if not other.any():
            continue
        m = conformal_margin(y[other], oof[other, 0], oof[other, 2])
        lo_r[this] -= m
        hi_r[this] += m
        mb = np.array(_bin_margins(y, band_lo, band_hi, bins, other))[bins[this]]
        lo_c[this] -= mb
        hi_c[this] += mb
    raw_pred = np.expm1(oof[:, 1])
    pred = np.expm1(oof[:, 1] + sh)
    plo, phi = np.expm1(lo_c).clip(0), np.expm1(hi_c)
    base = raw["base"]
    both = np.isfinite(base)
    aod = raw["has_aod"]
    out = {
        "rows": int(len(y)), "test_days": raw["test_days"], "test_from": raw["test_from"], "test_to": raw["test_to"],
        "model": metrics(obs, pred, plo, phi),
        "model_alone": metrics(obs, raw_pred, np.expm1(lo_r).clip(0), np.expm1(hi_r)),
        "model_where_baseline_exists": metrics(obs[both], pred[both]),
        "baseline_idw": metrics(obs[both], base[both]),
        "model_with_satellite_haze": metrics(obs[aod], pred[aod], plo[aod], phi[aod]),
        "model_without_satellite_haze": metrics(obs[~aod], pred[~aod], plo[~aod], phi[~aod]),
        "by_distance": [metrics(obs[bins == b], pred[bins == b], plo[bins == b], phi[bins == b])
                        for b in range(len(DIST_BINS_KM) + 1)],
        "vs_baseline": week_bootstrap(raw["dates"][both], pred[both] - obs[both], base[both] - obs[both]),
        "vs_model_alone": week_bootstrap(raw["dates"], pred - obs, raw_pred - obs),
        "_margin_alone": conformal_margin(y, oof[:, 0], oof[:, 2]),
        "_margins": _bin_margins(y, band_lo, band_hi, bins, np.ones(len(y), bool)),
    }
    return out


def cross_validate(data: pd.DataFrame, features: list[str], scheme: str, pool: pd.DataFrame | None = None,
                   combo: tuple[float, float] | None = None) -> dict:
    raw = cross_validate_raw(data, features, scheme, pool)
    if isinstance(raw, str):
        return {"skipped": raw}
    return summarise(raw, combo or best_combo(raw))


def train(df: pd.DataFrame, out_dir: Path, region: str) -> dict:
    """Cross-validate and fit every variant; save models and a report. The
    previous model stays in place until the new one is complete."""
    if len(df) < MIN_ROWS or df["site_id"].nunique() < MIN_SITES:
        raise SystemExit(f"Not enough training data: {len(df)} site-days from {df['site_id'].nunique()} sites "
                         f"(need {MIN_ROWS} and {MIN_SITES}). Backfill more months first.")
    df = add_blocks(add_season(df.copy()))
    meta = {
        "region": region,
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_from": f"{df['date'].min():%Y-%m-%d}", "data_to": f"{df['date'].max():%Y-%m-%d}",
        "rows": int(len(df)), "sites": int(df["site_id"].nunique()),
        "quantiles": list(QUANTILES), "coverage_target": COVERAGE,
        # A month counts as trained only with a week or more of days in it.
        "months": sorted(int(m) for m, n in df.groupby(df["date"].dt.month)["date"].nunique().items() if n >= 7),
        "distance_bins_km": list(DIST_BINS_KM),
        "variants": {},
    }
    final = Path(out_dir) / region
    work = Path(out_dir) / f".{region}.new"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for name, (level, features) in VARIANTS.items():
        data = df[usable_for(df, name)].reset_index(drop=True)
        if len(data) < MIN_ROWS or data["site_id"].nunique() < MIN_SITES:
            log.warning("variant %s: not enough rows (%d), skipped", name, len(data))
            continue
        log.info("variant %s: %d rows, cross-validating", name, len(data))
        raws = {scheme: cross_validate_raw(data, features, scheme, pool=df) for scheme in SCHEMES}
        if isinstance(raws["days"], str):
            # Without a test on days the model never saw, its range would be
            # calibrated only on same-day information: too narrow for new days.
            log.warning("variant %s: %s; not saved", name, raws["days"])
            continue
        # The shift setting is chosen on held-out days; the other tests then
        # score that one setting.
        combo = best_combo(raws["days"])
        cv = {s: summarise(r, combo) if isinstance(r, dict) else {"skipped": r} for s, r in raws.items()}
        ran = [c for c in cv.values() if "skipped" not in c]
        margins = [max(c["_margins"][b] for c in ran) for b in range(len(DIST_BINS_KM) + 1)]
        margin_alone = max(c["_margin_alone"] for c in ran)
        for c in ran:
            c.pop("_margins")
            c.pop("_margin_alone")
        for q, m in fit(matrix(data, features), np.log1p(data["pm25"].to_numpy())).items():
            with gzip.open(work / f"{name}_q{int(q * 100):02d}.txt.gz", "wt") as fh:  # about a tenth of the size
                fh.write(m.model_to_string())
        meta["variants"][name] = {"level": level, "features": features, "rows": int(len(data)),
                                  "monitor_shift": {"length_km": combo[0], "shrink": combo[1]},
                                  "margins_log": [round(m, 4) for m in margins],
                                  "conformal_margin_log": round(margin_alone, 4), "cv": cv}
    if not meta["variants"]:
        shutil.rmtree(work, ignore_errors=True)
        raise SystemExit("No variant had enough data to train and test on held-out days (about 70 days or more "
                         "are needed); the previous model is kept.")
    (work / "meta.json").write_text(json.dumps(meta, indent=1))
    (work / "report.md").write_text(report(meta))
    old = Path(out_dir) / f".{region}.old"
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    work.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    return meta


VARIANT_LABELS = {"full": "all inputs", "no_blh": "no boundary layer height yet",
                  "no_weather": "satellite haze, no weather yet"}


def _row(label: str, m: dict) -> str | None:
    if not m or not m.get("n"):
        return None
    cov = f"{100 * m['coverage']:.0f}%" if "coverage" in m else ""
    return f"| {label} | {m['n']} | {m['mae']} | {m['rmse']} | {m['r2']} | {m['bias']} | {cov} | {m.get('mean_width', '')} |"


def report(meta: dict) -> str:
    lines = [f"# Model report: {meta['region']}", "",
             f"Trained {meta['trained_utc']} on {meta['rows']} site-days from {meta['sites']} sites, "
             f"{meta['data_from']} to {meta['data_to']}. PM2.5 in µg/m³.", "",
             "All scores are on data the model did not see:", ""]
    for _, (label, _, how) in SCHEMES.items():
        lines.append(f"- **{label}:** {how}.")
    lines += ["",
              "Read **Next two weeks** as the score for the site's new days. The estimate drifts as days move "
              "further past the training data, so retrain each season.", "",
              "**Model alone** uses satellite haze, weather, fires, place and season. The site shows "
              "**model + same-day monitors**: the model shifted by its own errors at that day's monitors, "
              "more where they are near, not at all where none is within reach. The tests leave out every "
              "monitor in the scored row's own cell, for the shift and for the baseline, so they score "
              "cells without a monitor. They also assume every other monitor's reading for the day is in; "
              "the first estimate the site publishes often has only some of them, so judge that case by the "
              "live record on the site. The estimate is the middle (median) value. The range is the 10th to 90th "
              "percentile, widened so that about 80 % of held-out readings fall inside it, and it is narrower "
              "near monitors; the site uses the widest calibration of the three tests.", ""]
    for name, v in meta["variants"].items():
        ms = v.get("monitor_shift", {})
        lines += [f"## Variant `{name}`: {VARIANT_LABELS[name]} ({v['rows']} site-days)", "",
                  f"Monitor shift: reach {ms.get('length_km')} km, shrink {ms.get('shrink')} "
                  "(chosen on held-out days).", ""]
        for scheme, (label, _, _) in SCHEMES.items():
            c = v["cv"][scheme]
            if "skipped" in c:
                lines += [f"{label}: not tested ({c['skipped']}).", ""]
                continue
            lines += [f"### {label}", "",
                      f"{c['test_days']} test days from {c['test_from']} to {c['test_to']}. Days close together "
                      "share weather, so a short test span leaves a few points of noise in these numbers.", "",
                      "| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |",
                      "|---|---|---|---|---|---|---|---|"]
            rows = [("Model + same-day monitors", c["model"]), ("Model alone", c.get("model_alone")),
                    ("Model + monitors, rows the baseline can do", c["model_where_baseline_exists"]),
                    ("Baseline (distance weighting)", c["baseline_idw"])]
            rows += [(f"Model + monitors, {lab}", m) for lab, m in zip(DIST_LABELS, c.get("by_distance", []))]
            rows += [("Model + monitors, days with satellite haze", c["model_with_satellite_haze"]),
                     ("Model + monitors, days without satellite haze", c["model_without_satellite_haze"])]
            lines += [r for r in (_row(a, b) for a, b in rows) if r]
            lines += ["", verdict(c.get("vs_baseline"), "the model with monitors", "the baseline"),
                      verdict(c.get("vs_model_alone"), "adding the monitors", "the model alone"), ""]
    return "\n".join(lines)


def load(model_dir: Path, region: str):
    d = Path(model_dir) / region
    meta_path = d / "meta.json"
    if not meta_path.exists():
        return None
    import lightgbm as lgb

    meta = json.loads(meta_path.read_text())
    models = {}
    for name in meta["variants"]:
        models[name] = {}
        for q in QUANTILES:
            with gzip.open(d / f"{name}_q{int(q * 100):02d}.txt.gz", "rt") as fh:
                models[name][q] = lgb.Booster(model_str=fh.read())
    return meta, models


ESTIMATE_COLS = ["pm25_est", "pm25_lo", "pm25_hi", "pm25_model", "pm25_alone", "pm25_near_km",
                 "pm25_check", "pm25_check_lo", "pm25_check_hi"]


def _range(mid, lo, hi, shift, near, margins):
    m = np.asarray(margins, float)[dist_bin(near)]
    est = np.expm1(mid + shift)
    return est, np.minimum(np.expm1(lo + shift - m), est).clip(0), np.maximum(np.expm1(hi + shift + m), est)


def predict_cells(cells: pd.DataFrame, loaded, monitors: pd.DataFrame | None = None) -> pd.DataFrame:
    """Estimate, range and variant for every cell-day the inputs allow.

    cells: cell_id, date, lat, lon and the features. monitors: usable
    station-days (date, cell_id, lat, lon of the cell centre, pm25), or None.
    pm25_est is shifted towards that day's monitors; pm25_alone is the model
    without them; pm25_check is shifted using only monitors in other cells,
    so it can be scored against the cell's own monitor."""
    meta, models = loaded
    cells = cells.reset_index(drop=True)
    out = pd.DataFrame({"cell_id": cells["cell_id"], "date": pd.to_datetime(cells["date"])})
    for c in ESTIMATE_COLS:
        out[c] = np.nan
    logq = np.full((len(cells), 3), np.nan)
    variant = np.full(len(cells), None, dtype=object)
    done = pd.Series(False, index=cells.index)
    for name, (level, features) in sorted(VARIANTS.items(), key=lambda kv: -kv[1][0]):
        if name not in models:
            continue
        rows = usable_for(cells, name) & ~done
        if not rows.any():
            continue
        logq[rows.to_numpy()] = predict_log(models[name], matrix(cells[rows], features))
        variant[rows.to_numpy()] = name
        out.loc[rows, "pm25_model"] = float(level)
        done |= rows
    have = done.to_numpy()
    out.loc[have, "pm25_alone"] = np.expm1(logq[have, 1])
    # The model's error at each monitor that day, from the estimate of its cell.
    src = pd.DataFrame(columns=["date", "cell_id", "lat", "lon", "resid"])
    if monitors is not None and len(monitors):
        mids = pd.DataFrame({"cell_id": out["cell_id"], "date": out["date"], "mid": logq[:, 1]}).dropna()
        mon = monitors.assign(date=pd.to_datetime(monitors["date"])).merge(mids, on=["cell_id", "date"])
        src = mon.assign(resid=np.log1p(mon["pm25"].to_numpy(float)) - mon["mid"])
    targets = pd.DataFrame({"date": out["date"], "lat": cells["lat"], "lon": cells["lon"], "cell_id": cells["cell_id"]})
    for name in set(v for v in variant if v):
        v = meta["variants"][name]
        rows = variant == name
        ms = v.get("monitor_shift")  # a model trained before the shift existed has none
        combo = (ms["length_km"], ms["shrink"]) if ms else None
        margins = v.get("margins_log") or [max(0.0, v["conformal_margin_log"])] * (len(DIST_BINS_KM) + 1)
        t = targets[rows]
        mid, lo, hi = logq[rows, 1], logq[rows, 0], logq[rows, 2]
        for excl, cols in ((None, ("pm25_est", "pm25_lo", "pm25_hi")),
                           ("cell_id", ("pm25_check", "pm25_check_lo", "pm25_check_hi"))):
            if combo and len(src):
                sh, near = monitor_shift(t, src, [combo], exclude=excl)
                shift = sh[combo]
            else:
                shift, near = np.zeros(rows.sum()), np.full(rows.sum(), np.nan)
            est, elo, ehi = _range(mid, lo, hi, shift, near, margins)
            out.loc[rows, list(cols)] = np.column_stack([est, elo, ehi])
            if excl is None:
                out.loc[rows, "pm25_near_km"] = near
    return out
