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


def synthetic(n_sites=20, n_days=90, seed=0, lat0=28.2, lon0=76.7, shocks=0.0):
    """PM2.5 driven by boundary layer height, fires and season, seen through
    noisy satellite haze that is missing 40 % of the time."""
    rng = np.random.default_rng(seed)
    sites = pd.DataFrame({"site_id": [f"s{i}" for i in range(n_sites)],
                          "lat": lat0 + rng.random(n_sites) * 0.9, "lon": lon0 + rng.random(n_sites) * 1.2})
    rows = []
    for d in pd.date_range("2025-11-01", periods=n_days):
        season = 1 + 0.8 * np.cos((d.dayofyear - 350) / 365 * 2 * np.pi)
        shock = rng.normal(0, shocks) if shocks else 0.0  # region-wide, seen by no input
        for s in sites.itertuples():
            blh = max(100.0, 800 - 220 * season + rng.normal(0, 100))
            fires = rng.poisson(3 * season)
            pm = float(np.exp(np.log(60 * season) + 0.5 * np.log(1000 / blh) + 0.03 * fires + shock
                              + rng.normal(0, 0.2)))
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


def test_monitor_shift_uses_near_monitors_and_never_the_excluded_one():
    t = pd.DataFrame({"date": pd.to_datetime(["2026-01-01"] * 3), "lat": [28.0, 28.0, 31.0],
                      "lon": [77.0, 77.05, 77.0], "cell_id": [1, 2, 3]})
    src = pd.DataFrame({"date": pd.to_datetime(["2026-01-01"]), "lat": [28.0], "lon": [77.0],
                        "cell_id": [1], "resid": [0.5]})
    sh, near = model.monitor_shift(t, src, [(25.0, 0.25)])
    shift = sh[(25.0, 0.25)]
    assert shift[0] == pytest.approx(0.5 / 1.25) and 0 < shift[1] < shift[0] and shift[2] == 0
    assert near[0] == 0 and near[1] == pytest.approx(4.9, abs=0.2) and np.isnan(near[2])  # 333 km: beyond reach
    sh, near = model.monitor_shift(t, src, [(25.0, 0.25)], exclude="cell_id")
    assert sh[(25.0, 0.25)][0] == 0 and np.isnan(near[0])  # its own cell's monitor is left out


def test_week_bootstrap_says_when_a_gap_is_clear():
    dates = pd.Series(pd.date_range("2026-01-01", periods=70).repeat(5))
    rng = np.random.default_rng(3)
    small, big = rng.normal(0, 5, len(dates)), rng.normal(0, 20, len(dates))
    clear = model.week_bootstrap(dates, small, big)
    assert clear["ci90"][1] < 0 and "beats" in model.verdict(clear, "the model", "the baseline")
    same = model.week_bootstrap(dates, small, rng.normal(0, 5, len(dates)))
    assert same["ci90"][0] < 0 < same["ci90"][1] and "No clear difference" in model.verdict(same, "a", "b")
    assert model.week_bootstrap(dates[:10], small[:10], big[:10]) is None


def test_same_day_monitors_fix_what_no_input_can_see(tmp_path):
    """Region-wide day-to-day swings that no input explains: the monitors on
    that day reveal them, so the shifted estimate beats the model alone on
    held-out days, and the range still holds about 80 %."""
    df = model.add_blocks(model.add_season(synthetic(n_sites=20, n_days=100, shocks=0.35)))
    out = model.cross_validate(df, model.VARIANTS["full"][1], "days")
    assert out["model"]["mae"] < 0.8 * out["model_alone"]["mae"]
    assert out["vs_model_alone"]["ci90"][1] < 0
    assert abs(out["model"]["coverage"] - model.COVERAGE) < 0.03  # margins from unwidened bands
    near, far = out["by_distance"][0], out["by_distance"][2]
    assert near.get("n", 0) == 0 or far.get("n", 0) == 0 or near["mean_width"] <= far["mean_width"] * 1.5


def test_predict_shifts_towards_the_days_monitors_but_check_ignores_its_own(tmp_path):
    model.train(synthetic(), tmp_path, "delhi_ncr")
    loaded = model.load(tmp_path, "delhi_ncr")
    cells = model.add_season(synthetic(n_sites=3, n_days=1, seed=9).drop(columns=["pm25"]))
    cells = cells.assign(cell_id=[10, 11, 12], lat=[28.3, 28.35, 31.5], lon=[77.0, 77.0, 77.0], aod=0.5)
    alone = model.predict_cells(cells, loaded)
    assert np.allclose(alone["pm25_est"], alone["pm25_alone"])
    mon = pd.DataFrame({"date": cells["date"].iloc[:1], "cell_id": [10], "lat": [28.3], "lon": [77.0],
                        "site_id": ["m"], "pm25": [alone["pm25_alone"].iloc[0] * 3]})
    out = model.predict_cells(cells, loaded, mon)
    assert out["pm25_est"].iloc[0] > 1.5 * out["pm25_alone"].iloc[0]   # pulled up by its own monitor
    assert out["pm25_est"].iloc[1] > out["pm25_alone"].iloc[1]         # and its neighbour, 5.5 km away
    assert out["pm25_est"].iloc[2] == pytest.approx(out["pm25_alone"].iloc[2], rel=1e-3)  # 350 km: untouched
    assert out["pm25_check"].iloc[0] == pytest.approx(out["pm25_alone"].iloc[0])  # own monitor left out
    assert out["pm25_near_km"].iloc[0] == 0 and np.isnan(out["pm25_near_km"].iloc[2])
    assert (out["pm25_lo"] <= out["pm25_est"]).all() and (out["pm25_est"] <= out["pm25_hi"]).all()


def test_a_model_trained_before_the_monitor_shift_still_works(tmp_path):
    model.train(synthetic(), tmp_path, "delhi_ncr")
    meta_path = tmp_path / "delhi_ncr" / "meta.json"
    meta = json.loads(meta_path.read_text())
    for v in meta["variants"].values():
        v.pop("monitor_shift"), v.pop("margins_log")
    meta_path.write_text(json.dumps(meta))
    cells = model.add_season(synthetic(n_sites=2, n_days=1).drop(columns=["pm25"])).assign(cell_id=[1, 2])
    mon = pd.DataFrame({"date": cells["date"].iloc[:1], "cell_id": [1], "lat": cells["lat"].iloc[:1],
                        "lon": cells["lon"].iloc[:1], "site_id": ["m"], "pm25": [500.0]})
    out = model.predict_cells(cells, model.load(tmp_path, "delhi_ncr"), mon)
    assert np.allclose(out["pm25_est"], out["pm25_alone"])


def test_live_record_keeps_the_first_estimate_and_scores_it(env, tmp_path):  # noqa: F811
    tmp, fake, archive = env
    models = tmp / "models"
    model.train(synthetic(lat0=28.0, lon0=76.8), models, "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"], model_dir=models)
    first = store.live.set_index(["cell_id", "date"])["pm25_check"].copy()
    assert len(first) == store.cells["pm25_est"].notna().sum()
    # A later run with a retrained model: the record keeps the first estimates.
    model.train(synthetic(lat0=28.0, lon0=76.8, seed=4), models, "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"], model_dir=models)
    again = store.live.set_index(["cell_id", "date"])["pm25_check"]
    assert again.loc[first.index].equals(first)
    site = tmp / "site"
    publish.publish(store, "delhi_ncr", site, model_dir=models)
    index = json.loads((site / "data" / "delhi_ncr" / "index.json").read_text())
    live = index["live"]
    assert live["rows"] > 0 and live["first_published"]["n"] == live["rows"] and "per_day" not in live
    texts = [f.read_text() for f in (site / "data" / "delhi_ncr" / "bulletins").glob("*.md")]
    assert any("Live check: at" in t for t in texts)


def test_tests_leave_out_every_monitor_in_the_scored_cell():
    """A second site in the same cell shares the cell's features and sits at
    0 km; if the test let it in, the score would describe monitored cells."""
    df = synthetic(n_sites=12, n_days=80, shocks=0.3)
    twin = df.assign(site_id=lambda d: d["site_id"] + "-twin", station_id=lambda d: d["station_id"] + "-twin",
                     pm25=lambda d: d["pm25"] * 1.02)
    both = model.add_blocks(model.add_season(pd.concat([df, twin], ignore_index=True)))
    raw = model.cross_validate_raw(both, model.VARIANTS["full"][1], "days")
    assert np.nanmin(raw["near"]) > 1.0  # no source at 0 km: the twin was left out
    tr = both.iloc[:2].assign(date=pd.Timestamp("2026-01-01"))
    assert np.isnan(model.idw(tr, tr.iloc[:1], exclude="cell_key")[0])


def test_live_record_leaves_out_estimates_published_late():
    from aqindia import liverecord

    day = pd.Timestamp("2026-12-20")
    live = pd.DataFrame({"cell_id": [1, 2], "date": [day, day - pd.Timedelta(days=30)],
                         "published": [day + pd.Timedelta(days=1)] * 2, "model_data_to": [pd.Timestamp("2026-10-31")] * 2,
                         "model_trained": ["x"] * 2, "pm25_model": [3.0, 3.0], "pm25_est": [100.0, 100.0],
                         "pm25_check": [100.0, 100.0], "pm25_check_lo": [60.0, 60.0], "pm25_check_hi": [150.0, 150.0]})
    cells = live[["cell_id", "date", "pm25_check", "pm25_check_lo", "pm25_check_hi"]]
    mons = pd.DataFrame({"date": [day, day - pd.Timedelta(days=30)], "cell_id": [1, 2], "site_id": ["a", "b"],
                         "lat": [28.0, 28.1], "lon": [77.0, 77.1], "pm25": [120.0, 80.0]})
    out = liverecord.score(live, cells, mons)
    assert out["rows"] == 1 and out["left_out_late"] == 1 and out["first_published"]["mae"] == 20.0


def test_a_bulletin_never_says_both_that_there_is_and_is_not_an_estimate(env):  # noqa: F811
    tmp, fake, archive = env
    models = tmp / "models"
    model.train(synthetic(lat0=28.0, lon0=76.8), models, "delhi_ncr")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"], model_dir=models)
    publish.publish(store, "delhi_ncr", tmp / "site", model_dir=models)
    for f in (tmp / "site" / "data" / "delhi_ncr" / "bulletins").glob("*.md"):
        t = f.read_text()
        assert not ("The model estimates PM2.5" in t and "No model estimate for this day" in t), f.name
