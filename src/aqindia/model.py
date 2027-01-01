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

NOT_FEATURES = ("pm25_obs", "n_stations", "n_usable", "pm25_est", "pm25_lo", "pm25_hi", "pm25_model")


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
    feats = [c for c in cells.columns if c not in NOT_FEATURES]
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


def idw(train: pd.DataFrame, test: pd.DataFrame, radius_km: float = IDW_RADIUS_KM) -> np.ndarray:
    """Baseline: each test row from the same day's readings at other sites
    within radius_km, weighted by 1 / distance squared. A row's own site is
    never used, so `train` may be the test rows themselves."""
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
        if "site_id" in g and "site_id" in tr:
            w[g["site_id"].to_numpy()[:, None] == tr["site_id"].to_numpy()[None, :]] = 0.0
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
    first = df["date"].min()
    return df.assign(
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


def cross_validate(data: pd.DataFrame, features: list[str], scheme: str, pool: pd.DataFrame | None = None) -> dict:
    """Held-out predictions (log space) and scores for one scheme. Each split's
    range is widened with a margin learned from the other splits only, so the
    reported share inside the range is honest. The baseline draws on `pool`,
    every checked reading (not only rows with this variant's inputs), as the
    live site would."""
    pool = data if pool is None else pool
    splits = _splits(data, scheme)
    if isinstance(splits, str):
        return {"skipped": splits}
    y = np.log1p(data["pm25"].to_numpy())
    oof = np.full((len(data), 3), np.nan)
    base = np.full(len(data), np.nan)
    which = np.full(len(data), -1)
    for k, (tr, te) in enumerate(splits):
        oof[te] = predict_log(fit(matrix(data[tr], features), y[tr]), matrix(data[te], features))
        which[te] = k
        test = data[te]
        if scheme == "areas":  # readings from the areas that were kept in
            src = pool[~pool["block_area"].isin(set(test["block_area"]))]
        else:  # held-out days: the live site has that day's readings from other monitors
            src = pool[pool["date"].isin(set(test["date"]))]
        base[te] = idw(src, test)
    done = which >= 0
    lo, hi = oof[:, 0].copy(), oof[:, 2].copy()
    for k in range(len(splits)):
        other = done & (which != k)
        m = conformal_margin(y[other], oof[other, 0], oof[other, 2]) if other.any() else 0.0
        lo[which == k] -= m
        hi[which == k] += m
    d = data[done]
    span = {"test_days": int(d["date"].nunique()),
            "test_from": f"{d['date'].min():%Y-%m-%d}", "test_to": f"{d['date'].max():%Y-%m-%d}"}
    obs, y, oof = d["pm25"].to_numpy(), y[done], oof[done]
    base, lo, hi = base[done], lo[done], hi[done]
    pred, plo, phi = np.expm1(oof[:, 1]), np.expm1(lo).clip(0), np.expm1(hi)
    both = np.isfinite(base)
    has_aod = d["aod"].notna().to_numpy() if "aod" in d else np.zeros(len(d), bool)
    return {
        "rows": int(len(d)), **span,
        "model": metrics(obs, pred, plo, phi),
        "model_where_baseline_exists": metrics(obs[both], pred[both]),
        "baseline_idw": metrics(obs[both], base[both]),
        "model_where_no_monitor_within_100km": metrics(obs[~both], pred[~both]),
        "model_with_satellite_haze": metrics(obs[has_aod], pred[has_aod]),
        "model_without_satellite_haze": metrics(obs[~has_aod], pred[~has_aod]),
        "_oof": (y, oof),
    }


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
        cv = {scheme: cross_validate(data, features, scheme, pool=df) for scheme in SCHEMES}
        margins = [conformal_margin(*(lambda y, o: (y, o[:, 0], o[:, 2]))(*c.pop("_oof")))
                   for c in cv.values() if "_oof" in c]
        if "skipped" in cv["days"]:
            # Without a test on days the model never saw, its range would be
            # calibrated only on same-day information: too narrow for new days.
            log.warning("variant %s: %s; not saved", name, cv["days"]["skipped"])
            continue
        for q, m in fit(matrix(data, features), np.log1p(data["pm25"].to_numpy())).items():
            with gzip.open(work / f"{name}_q{int(q * 100):02d}.txt.gz", "wt") as fh:  # about a tenth of the size
                fh.write(m.model_to_string())
        meta["variants"][name] = {"level": level, "features": features, "rows": int(len(data)),
                                  "conformal_margin_log": round(max(margins), 4), "cv": cv}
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


def report(meta: dict) -> str:
    lines = [f"# Model report: {meta['region']}", "",
             f"Trained {meta['trained_utc']} on {meta['rows']} site-days from {meta['sites']} sites, "
             f"{meta['data_from']} to {meta['data_to']}. PM2.5 in µg/m³.", "",
             "All scores are on data the model did not see:", ""]
    for _, (label, _, how) in SCHEMES.items():
        lines.append(f"- **{label}:** {how}.")
    lines += ["",
              "Read **Next two weeks** as the score for the site's new days. The estimate drifts as days move "
              "further past the training data, so retrain each season. "
              "The estimate is the model's middle (median) value. The range is its 10th to 90th percentile, "
              "widened so that about 80 % of held-out readings fall inside; the site uses the widest "
              "calibration of the three tests. The model only knows the places and seasons it was trained on.", ""]
    for name, v in meta["variants"].items():
        lines += [f"## Variant `{name}`: {VARIANT_LABELS[name]} ({v['rows']} site-days)", ""]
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
            for row_label, key in [("Model, all rows", "model"),
                                   ("Model, rows the baseline can do", "model_where_baseline_exists"),
                                   ("Baseline (distance weighting)", "baseline_idw"),
                                   ("Model, no monitor within 100 km", "model_where_no_monitor_within_100km"),
                                   ("Model, days with satellite haze", "model_with_satellite_haze"),
                                   ("Model, days without satellite haze", "model_without_satellite_haze")]:
                m = c.get(key, {})
                if not m.get("n"):
                    continue
                cov = f"{100 * m['coverage']:.0f}%" if "coverage" in m else ""
                lines.append(f"| {row_label} | {m['n']} | {m['mae']} | {m['rmse']} | {m['r2']} | {m['bias']} | "
                             f"{cov} | {m.get('mean_width', '')} |")
            mb, b = c.get("model_where_baseline_exists", {}), c.get("baseline_idw", {})
            if mb.get("n") and b.get("n"):
                lines += ["", "The model beats the baseline here." if mb["mae"] < b["mae"] else
                          "The model does **not** beat the baseline here: where monitors are near, their "
                          "readings are the better guide."]
            lines.append("")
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


def predict_cells(cells: pd.DataFrame, loaded) -> pd.DataFrame:
    """Estimate, range and variant level for every cell-day the inputs allow."""
    meta, models = loaded
    cells = cells.reset_index(drop=True)
    out = pd.DataFrame({"cell_id": cells["cell_id"], "date": pd.to_datetime(cells["date"])})
    for c in ("pm25_est", "pm25_lo", "pm25_hi", "pm25_model"):
        out[c] = np.nan
    done = pd.Series(False, index=cells.index)
    for name, (level, features) in sorted(VARIANTS.items(), key=lambda kv: -kv[1][0]):
        if name not in models:
            continue
        rows = usable_for(cells, name) & ~done
        if not rows.any():
            continue
        pl = predict_log(models[name], matrix(cells[rows], features))
        m = meta["variants"][name]["conformal_margin_log"]
        m = max(0.0, m)
        out.loc[rows, "pm25_est"] = np.expm1(pl[:, 1])
        out.loc[rows, "pm25_lo"] = np.minimum(np.expm1(pl[:, 0] - m), np.expm1(pl[:, 1])).clip(0)
        out.loc[rows, "pm25_hi"] = np.maximum(np.expm1(pl[:, 2] + m), np.expm1(pl[:, 1]))
        out.loc[rows, "pm25_model"] = float(level)
        done |= rows
    return out
