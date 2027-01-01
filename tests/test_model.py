"""The PM2.5 model: training, held-out scores, ranges and use in the daily job. ﹏𓊝﹏"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aqindia import daily, model, publish
from test_daily import NOW, env  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(model, "N_ROUNDS", 80)


def synthetic(n_sites=20, n_days=90, seed=0, lat0=28.2, lon0=76.7):
    """PM2.5 driven by boundary layer height, fires and season, seen through
    noisy satellite haze that is missing 40 % of the time."""
    rng = np.random.default_rng(seed)
    sites = pd.DataFrame({"site_id": [f"s{i}" for i in range(n_sites)],
                          "lat": lat0 + rng.random(n_sites) * 0.9, "lon": lon0 + rng.random(n_sites) * 1.2})
    rows = []
    for d in pd.date_range("2025-11-01", periods=n_days):
        season = 1 + 0.8 * np.cos((d.dayofyear - 350) / 365 * 2 * np.pi)
        for s in sites.itertuples():
            blh = max(100.0, 800 - 220 * season + rng.normal(0, 100))
            fires = rng.poisson(3 * season)
            pm = float(np.exp(np.log(60 * season) + 0.5 * np.log(1000 / blh) + 0.03 * fires + rng.normal(0, 0.2)))
            aod = pm / 150 * rng.lognormal(0, 0.2) if rng.random() < 0.6 else np.nan
            rows.append(dict(site_id=s.site_id, station_id=s.site_id, date=d, lat=s.lat, lon=s.lon, pm25=pm,
                             aod=aod, aod_n=2, aod_sats=1, fires_cell=0, fires_50km=fires, frp_50km=5.0 * fires,
                             t2m=20 - 4 * season + rng.normal(0, 2), rh=60.0, wind_speed=2.0, wind_u=1.0,
                             wind_v=0.5, pressure=990.0, precip=0.0, blh_mean=blh, blh_min=0.4 * blh,
                             dow=d.dayofweek))
    return pd.DataFrame(rows)


def test_folds_never_split_a_site():
    g = pd.Series([f"s{i % 13}" for i in range(500)])
    f = model.folds(g)
    assert pd.DataFrame({"g": g, "f": f}).groupby("g")["f"].nunique().max() == 1
    assert sorted(set(f)) == list(range(model.N_FOLDS))


def test_conformal_margin_reaches_the_target_share():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 1, 2000)
    m = model.conformal_margin(y, np.full(2000, -0.5), np.full(2000, 0.5))
    assert ((y >= -0.5 - m) & (y <= 0.5 + m)).mean() >= model.COVERAGE
    assert ((y >= -0.5 - m + 0.05) & (y <= 0.5 + m - 0.05)).mean() < model.COVERAGE


def test_idw_uses_only_same_day_neighbours_in_range():
    tr = pd.DataFrame({"date": pd.to_datetime(["2026-01-01"] * 2 + ["2026-01-02"]),
                       "lat": [28.0, 28.0, 28.0], "lon": [77.0, 77.1, 77.0], "pm25": [100.0, 200.0, 999.0]})
    te = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
                       "lat": [28.0, 35.0], "lon": [77.05, 77.0]})
    out = model.idw(tr, te)
    assert out[0] == pytest.approx(150.0, abs=1) and np.isnan(out[1])


def test_train_scores_on_held_out_days_and_areas(tmp_path):
    df = synthetic()
    meta = model.train(df, tmp_path, "delhi_ncr")
    assert set(meta["variants"]) == {"full", "no_blh", "no_weather"}
    full = meta["variants"]["full"]["cv"]
    assert full["forward"]["rows"] > 0 and "coverage" in full["forward"]["model"]
    for scheme in ("days", "areas"):
        assert full[scheme]["model"]["n"] == len(df)
        assert abs(full[scheme]["model"]["coverage"] - model.COVERAGE) < 0.06  # the range holds what it says
    assert full["areas"]["model"]["r2"] > 0.5
    assert meta["variants"]["full"]["conformal_margin_log"] >= 0
    assert meta["variants"]["no_weather"]["rows"] < len(df)  # needs satellite haze
    text = (tmp_path / "delhi_ncr" / "report.md").read_text()
    assert "Next two weeks" in text and "Held-out days" in text and "Held-out areas" in text
    assert meta["months"] == [1, 11, 12]
    assert len(list((tmp_path / "delhi_ncr").glob("*.txt.gz"))) == 9


def test_held_out_days_are_never_in_training(monkeypatch):
    df = model.add_blocks(model.add_season(synthetic(n_sites=10, n_days=70)))
    seen = []
    real_fit = model.fit
    monkeypatch.setattr(model, "fit", lambda X, y: seen.append(X.index) or real_fit(X, y))
    model.cross_validate(df, model.VARIANTS["full"][1], "days")
    fold = model.folds(df["block_days"])
    for k, idx in enumerate(seen):
        test_days = set(df.loc[fold == k, "date"])
        assert not test_days & set(df.loc[idx, "date"])


def test_forward_test_only_trains_on_earlier_days(monkeypatch):
    df = model.add_blocks(model.add_season(synthetic(n_sites=10, n_days=90)))
    seen = []
    real_fit = model.fit
    monkeypatch.setattr(model, "fit", lambda X, y: seen.append(X.index) or real_fit(X, y))
    out = model.cross_validate(df, model.VARIANTS["full"][1], "forward")
    assert len(seen) == model.N_ORIGINS and out["rows"] == (df["date"] > df["date"].max() - pd.Timedelta(days=42)).sum()
    for idx in seen:
        cut = df.loc[idx, "date"].max()
        assert cut <= df["date"].max() - pd.Timedelta(days=14)


def test_baseline_draws_on_every_reading_not_only_the_variants_rows():
    pool = model.add_blocks(model.add_season(synthetic(n_sites=10, n_days=80)))
    data = pool[pool["aod"].notna()].reset_index(drop=True)
    few = model.cross_validate(data, model.VARIANTS["no_weather"][1], "days")
    full = model.cross_validate(data, model.VARIANTS["no_weather"][1], "days", pool=pool)
    assert full["baseline_idw"]["n"] >= few["baseline_idw"]["n"]
    assert full["baseline_idw"]["mae"] != few["baseline_idw"]["mae"]


def test_a_variant_without_a_held_out_day_test_is_not_saved(tmp_path):
    with pytest.raises(SystemExit, match="held-out days"):
        model.train(synthetic(n_sites=20, n_days=40), tmp_path, "delhi_ncr")


def test_day_baseline_uses_the_same_day_but_never_the_own_site():
    te = pd.DataFrame({"site_id": ["a", "b"], "date": pd.to_datetime(["2026-01-01"] * 2),
                       "lat": [28.0, 28.0], "lon": [77.0, 77.05], "pm25": [100.0, 300.0]})
    out = model.idw(te, te)
    assert out.tolist() == [300.0, 100.0]


def test_margin_is_never_negative():
    y = np.random.default_rng(2).normal(0, 0.2, 500)
    assert model.conformal_margin(y, np.full(500, -0.6), np.full(500, 0.6)) == 0.0


def test_a_failed_retrain_keeps_the_previous_model(tmp_path):
    model.train(synthetic(), tmp_path, "delhi_ncr")
    before = json.loads((tmp_path / "delhi_ncr" / "meta.json").read_text())["trained_utc"]
    with pytest.raises(SystemExit):
        model.train(synthetic(n_sites=4, n_days=20), tmp_path, "delhi_ncr")
    with pytest.raises(SystemExit):  # enough sites, but every variant fails its checks
        model.train(synthetic().assign(aod=np.nan, t2m=np.nan).iloc[:400], tmp_path, "delhi_ncr")
    assert json.loads((tmp_path / "delhi_ncr" / "meta.json").read_text())["trained_utc"] == before
    assert model.load(tmp_path, "delhi_ncr") is not None
    assert [p.name for p in tmp_path.iterdir()] == ["delhi_ncr"]


def test_each_cell_gets_the_richest_model_its_inputs_allow(tmp_path):
    model.train(synthetic(), tmp_path, "delhi_ncr")
    loaded = model.load(tmp_path, "delhi_ncr")
    cells = synthetic(n_sites=4, n_days=3, seed=5).drop(columns=["pm25"]).assign(cell_id=range(12))
    cells = model.add_season(cells).assign(aod=0.5)
    cells.loc[3:5, ["blh_mean", "blh_min"]] = np.nan
    cells.loc[6:8, ["t2m", "blh_mean", "blh_min"]] = np.nan
    cells.loc[0, "aod"] = np.nan  # with weather, cloud alone does not stop an estimate
    cells.loc[9:11, ["t2m", "blh_mean", "blh_min", "aod"]] = np.nan  # place and season only: no estimate
    out = model.predict_cells(cells, loaded)
    assert out["pm25_model"].iloc[:9].tolist() == [3] * 3 + [2] * 3 + [1] * 3
    assert out["pm25_est"].iloc[9:].isna().all()
    out = out.iloc[:9]
    assert (out["pm25_lo"] <= out["pm25_est"]).all() and (out["pm25_est"] <= out["pm25_hi"]).all()
    assert (out["pm25_lo"] >= 0).all()


def test_too_little_data_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="Not enough training data"):
        model.train(synthetic(n_sites=4, n_days=20), tmp_path, "delhi_ncr")
    assert model.load(tmp_path, "delhi_ncr") is None


def test_load_training_reads_week1_folders_and_drops_repeats(tmp_path):
    df = synthetic(n_sites=3, n_days=5)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    df.to_parquet(tmp_path / "a" / "training.parquet")
    # The same station under another site id, as a later run may number sites differently.
    df.iloc[:7].assign(site_id=lambda d: "renumbered:" + d["station_id"]).to_parquet(tmp_path / "b" / "training.parquet")
    out = model.load_training([tmp_path])
    assert len(out) == len(df) and not out.duplicated(["station_id", "date"]).any()
    with pytest.raises(SystemExit, match="does not exist"):
        model.load_training([tmp_path / "nope"])


def test_daily_job_adds_estimates_and_the_site_shows_them(env, tmp_path):  # noqa: F811
    tmp, fake, archive = env
    models = tmp / "models"
    # Train on synthetic rows placed in the Delhi box, then run the daily job.
    model.train(synthetic(lat0=28.0, lon0=76.8), models, "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"], model_dir=models)
    assert store.state["failures"] == {}
    c = store.cells.assign(date=lambda d: pd.to_datetime(d["date"]))
    wx_day = c[c["date"] == "2026-12-21"]  # has weather, no boundary layer height yet
    assert wx_day["pm25_est"].notna().all() and (wx_day["pm25_model"] == 2).all()
    newest = c[c["date"] == "2026-12-26"]  # weather not out yet: only where the satellite saw haze
    assert (newest["pm25_model"].dropna() == 1).all()
    assert newest["pm25_est"].notna().tolist() == newest["aod"].notna().tolist()
    assert (c[c["date"] == "2026-11-30"]["pm25_model"] == 3).all()
    e = c.dropna(subset=["pm25_est"])
    assert (e["pm25_lo"] <= e["pm25_est"]).all() and (e["pm25_est"] <= e["pm25_hi"]).all()

    site = tmp / "site"
    publish.publish(store, "delhi_ncr", site, tmp / "bulletins" / "delhi_ncr", model_dir=models)
    data = site / "data" / "delhi_ncr"
    index = json.loads((data / "index.json").read_text())
    assert "pm25_est" in index["layers"] and index["model"]["report"] is True
    assert (data / "model-report.md").exists()
    day = json.loads((data / "days" / "2026-12-26.json").read_text())
    assert len(day["estimate"]["lo"]) == len(day["layers"]["pm25_est"]) == 15 * 14
    text = (data / "bulletins" / "2026-12-26.md").read_text()
    assert "The model estimates PM2.5" in text and "satellite haze, no weather yet" in text

    # The model is taken away: the old estimates go with it.
    import shutil
    shutil.rmtree(models / "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"], model_dir=models)
    assert "pm25_est" not in store.cells and "model" not in store.state
    publish.publish(store, "delhi_ncr", site, model_dir=models)
    assert "pm25_est" not in json.loads((data / "index.json").read_text())["layers"]


def test_a_broken_model_is_a_reported_failure_and_clears_estimates(env, tmp_path):  # noqa: F811
    tmp, fake, archive = env
    models = tmp / "models"
    model.train(synthetic(lat0=28.0, lon0=76.8), models, "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"], model_dir=models)
    assert "pm25_est" in store.cells
    (models / "delhi_ncr" / "full_q50.txt.gz").write_bytes(b"not a model")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"], model_dir=models)
    assert "model" in store.state["failures"] and "pm25_est" not in store.cells


def test_without_a_model_the_site_has_no_estimate_layer(env):  # noqa: F811
    tmp, fake, archive = env
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"])
    publish.publish(store, "delhi_ncr", tmp / "site")
    index = json.loads((tmp / "site" / "data" / "delhi_ncr" / "index.json").read_text())
    assert "pm25_est" not in index["layers"] and index["model"] is None
    text = (tmp / "site" / "data" / "delhi_ncr" / "bulletins" / "2026-12-26.md").read_text()
    assert "has not been trained yet" in text
