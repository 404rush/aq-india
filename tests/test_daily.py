"""The daily job and the site data, run offline with fake services. ﹏𓊝﹏"""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aqindia import cpcb_live, daily, join, publish
from aqindia.http import Http
from test_pipeline import (FIRMS_HEADER, LOCATIONS, FakeResp, avail_csv, cpcb_record, hour_result,
                           openmeteo_handler, series, ts, write_fake_granule, write_fake_merra)

NOW = datetime(2026, 12, 27, 4, 0, tzinfo=timezone.utc)  # 09:30 India time on 27 Dec


class Granule(dict):
    def __init__(self, name):
        super().__init__(umm={"GranuleUR": name, "DataGranule": {"DayNightFlag": "Day"}})
        self.name = name

    def data_links(self):
        return [f"https://example.invalid/{self.name}"]


class FakeEarthdata(types.ModuleType):
    """Standard aerosol up to `std_until`, near real time for the days after
    it, MERRA-2 up to `merra_until`. Files are written when downloaded."""

    def __init__(self, std_until, merra_until):
        super().__init__("earthaccess")
        self.std_until, self.merra_until = pd.Timestamp(std_until), pd.Timestamp(merra_until)
        self.searches = []

    def login(self, *a, **k):
        return True

    def search_data(self, short_name=None, version=None, temporal=None, **kw):
        self.searches.append(short_name)
        days = pd.date_range(temporal[0], temporal[1])
        out = []
        for d in days:
            doy = d.dayofyear
            if short_name == "M2T1NXFLX" and d <= self.merra_until:
                out.append(Granule(f"MERRA2_400.tavg1_2d_flx_Nx.{d:%Y%m%d}.nc4"))
            elif short_name.startswith("AERDB_L2_VIIRS_NOAA20"):
                nrt = short_name.endswith("_NRT")
                if (not nrt and d <= self.std_until) or (nrt and d > self.std_until):
                    out.append(Granule(f"{short_name}.A{d.year}{doy:03d}.0718.021.2026{doy:03d}120000.nc"))
        return out

    def download(self, granules, local_path):
        Path(local_path).mkdir(parents=True, exist_ok=True)
        files = []
        for g in granules:
            f = Path(local_path) / g.name
            if g.name.startswith("MERRA2"):
                s = g.name.split(".")[-2]
                write_fake_merra(f, f"{s[:4]}-{s[4:6]}-{s[6:]}")
            else:
                aod = 1.4 if "_NRT" in g.name else 1.2
                write_fake_granule(f, np.array([[28.64, 28.65]]), np.array([[77.31, 77.32]]), np.array([[aod, aod]]))
            files.append(str(f))
        return files


def make_router(spike_station=None):
    om = openmeteo_handler()

    def openaq(url, params):
        if url.endswith("/locations"):
            return FakeResp(200, LOCATIONS)
        sid = int(url.split("/sensors/")[1].split("/")[0])
        start = pd.Timestamp(params["datetime_from"]).tz_convert(None) + pd.Timedelta(hours=5, minutes=30)
        end = pd.Timestamp(params["datetime_to"]).tz_convert(None) + pd.Timedelta(hours=5, minutes=30)
        hours, vals = series(start.normalize() + pd.Timedelta(days=1), (end - pd.Timedelta(days=1)).normalize(),
                             seed=sid)
        res = []
        for t, v in zip(hours, vals):
            if sid == spike_station and t.normalize() == pd.Timestamp("2026-12-26") and t.hour >= 16:
                continue  # silent from 16:00 on the last day
            res.append(hour_result(t, v))
        return FakeResp(200, {"results": res})

    def router(self, url, params=None):
        params = params or {}
        if "openaq" in url:
            return openaq(url, params)
        if "data_availability" in url:
            return FakeResp(200, text=avail_csv(today="2026-12-27"))
        if "firms" in url:
            return FakeResp(200, text=FIRMS_HEADER +
                            "28.35,77.05,330,0.4,0.4,2026-12-20,0812,N20,VIIRS,n,2.0NRT,290,5.0,D\n")
        if "open-meteo" in url:
            return om(url, params)
        raise AssertionError(url)

    return router


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAQ_API_KEY", "k")
    monkeypatch.setenv("FIRMS_MAP_KEY", "k")
    monkeypatch.setattr(Http, "get", make_router())
    monkeypatch.setattr(daily.config, "MODEL_DIR", tmp_path / "models")  # no model unless a test trains one
    fake = FakeEarthdata(std_until="2026-12-24", merra_until="2026-12-01")
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    archive = tmp_path / "cpcb"
    for h in range(0, 24, 6):
        df = cpcb_live.records_to_frame([cpcb_record("ITO", h, 300, day="26-12-2026")],
                                        ts(f"2026-12-26T{h:02d}:10Z"))
        cpcb_live.write_snapshot(df, archive, ts(f"2026-12-26T{h:02d}:10Z"))
    return tmp_path, fake, archive


def test_daily_run_fills_sources_on_their_own_schedules(env):
    tmp, fake, archive = env
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"])
    assert store.state["last_day"] == "2026-12-26" and store.state["failures"] == {}
    c = store.cells.copy()
    c["date"] = pd.to_datetime(c["date"])
    by_day = c.groupby("date")
    # Ground data and fires: the last 14 days.
    assert set(store.stations["date"].astype(str).str[:10]) == {f"2026-12-{d:02d}" for d in range(13, 27)}
    assert by_day["fires_50km"].apply(lambda s: s.notna().all())[pd.Timestamp("2026-12-26")]
    # Aerosol: standard up to 24 Dec, near real time after.
    assert store.state["aod"]["2026-12-24"] == {"noaa20": "standard"}
    assert daily.aod_day_status(store.state["aod"]["2026-12-26"]) == "nrt"
    assert by_day["aod"].max()[pd.Timestamp("2026-12-26")] == pytest.approx(1.4)
    # Weather stops 6 days before today; boundary layer where MERRA-2 exists.
    assert by_day["t2m"].apply(lambda s: s.notna().all())[pd.Timestamp("2026-12-21")]
    assert by_day["t2m"].apply(lambda s: s.isna().all())[pd.Timestamp("2026-12-22")]
    assert by_day["blh_mean"].apply(lambda s: s.notna().all())[pd.Timestamp("2026-11-30")]
    assert by_day["blh_mean"].apply(lambda s: s.isna().all())[pd.Timestamp("2026-12-10")]
    # The audit ran against the archive.
    assert not store.audit.empty
    assert list((tmp / "raw" / "viirs").rglob("*.nc")) == []  # swaths deleted after gridding

    # Next day: the near real time day is replaced by the standard product,
    # and weather moves on by one day.
    fake.std_until = pd.Timestamp("2026-12-26")
    store2 = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW + pd.Timedelta(days=1),
                       satellites=["noaa20"])
    assert store2.state["aod"]["2026-12-26"] == {"noaa20": "standard"}
    c2 = store2.cells.assign(date=lambda d: pd.to_datetime(d["date"]))
    assert c2[c2["date"] == "2026-12-26"]["aod"].max() == pytest.approx(1.2)
    assert c2[c2["date"] == "2026-12-22"]["t2m"].notna().all()
    # Ground days older than the window are kept, not wiped.
    assert (pd.to_datetime(store2.stations["date"]) == "2026-12-13").any()
    assert c2.duplicated(["cell_id", "date"]).sum() == 0


def test_one_failing_source_does_not_stop_the_rest(env, monkeypatch):
    tmp, fake, archive = env
    base = make_router()

    def broken_firms(self, url, params=None):
        if "firms" in url and "data_availability" not in url:
            return FakeResp(500, text="server error")
        return base(self, url, params)

    monkeypatch.setattr(Http, "get", broken_firms)
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"],
                      skip={"viirs", "pblh"})
    assert "firms" not in store.state["failures"]  # failed chunks are blank days, not a crash
    c = store.cells.assign(date=lambda d: pd.to_datetime(d["date"]))
    assert c["fires_50km"].isna().all()
    assert len(store.stations) > 0


def test_publish_writes_site_files_and_bulletin(env):
    tmp, fake, archive = env
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", cpcb_archive=archive, now=NOW,
                      satellites=["noaa20"])
    site = tmp / "site"
    dates = publish.publish(store, "delhi_ncr", site, tmp / "bulletins" / "delhi_ncr")
    data = site / "data" / "delhi_ncr"
    index = json.loads((data / "index.json").read_text())
    assert index["dates"][0] == "2026-12-26" and dates == index["dates"]
    assert (index["nx"], index["ny"]) == (15, 14)
    day = json.loads((data / "days" / "2026-12-26.json").read_text())
    assert len(day["layers"]["aod"]) == 15 * 14
    assert day["status"]["aod"] == "nrt" and not day["status"]["weather"]
    assert {s["id"] for s in day["stations"]} == {"openaq:11", "openaq:51", "openaq:61"}
    text = (tmp / "bulletins" / "delhi_ncr" / "2026-12-26.md").read_text()
    assert text.startswith("# Delhi NCR air quality bulletin, 26 December 2026")
    assert "Weather: not published yet" in text and "near real time copy" in text
    assert "—" not in text
    assert json.loads((site / "data" / "regions.json").read_text()) == ["delhi_ncr"]
    check = json.loads((data / "stations.json").read_text())
    assert len(check["stations"]) == 3 and check["last"] == "2026-12-26"
    audit = json.loads((data / "audit.json").read_text())
    assert audit["rows"] > 0
    # Store files are split by month.
    assert sorted(p.name for p in (tmp / "store" / "delhi_ncr").glob("cell_days_*.parquet"))[-1] == \
        "cell_days_2026-12.parquet"


def test_flagged_station_shows_in_bulletin(env, monkeypatch):
    tmp, fake, archive = env
    monkeypatch.setattr(Http, "get", make_router(spike_station=51))
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"],
                      skip={"viirs", "pblh", "weather", "firms"})
    publish.publish(store, "delhi_ncr", tmp / "site", tmp / "b")
    text = (tmp / "b" / "2026-12-26.md").read_text()
    assert "- ITO, Delhi - CPCB: fewer than 18 valid hours" in text
    assert "2 passed every check; 1 was flagged" in text
    day = json.loads((tmp / "site" / "data" / "delhi_ncr" / "days" / "2026-12-26.json").read_text())
    ito = next(s for s in day["stations"] if s["id"] == "openaq:51")
    assert ito["hours"] == 16 and not ito["usable"] and "low_coverage" in ito["flags"]


def test_missing_key_is_a_failed_step_not_a_dead_job(env, monkeypatch):
    tmp, fake, archive = env
    monkeypatch.delenv("FIRMS_MAP_KEY")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"],
                      skip={"viirs", "pblh", "weather"})
    assert "firms" in store.state["failures"] and "FIRMS_MAP_KEY" in store.state["failures"]["firms"]
    assert len(store.stations) > 0 and (tmp / "store" / "delhi_ncr" / "state.json").exists()
    publish.publish(store, "delhi_ncr", tmp / "site", tmp / "b")
    assert "- firms: could not be updated" in (tmp / "b" / "2026-12-26.md").read_text()


def test_viirs_failing_everywhere_is_reported(env, monkeypatch):
    tmp, fake, archive = env

    def broken(*a, **k):
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr(fake, "search_data", broken)
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"],
                      skip={"openaq", "firms", "pblh", "weather"})
    assert "viirs" in store.state["failures"]
    assert daily.aod_day_status(store.state["aod"]["2026-12-26"]) == "error"
    # The next run, with Earthdata back, fills the day in.
    monkeypatch.setattr(fake, "search_data", FakeEarthdata.search_data.__get__(fake))
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20"],
                      skip={"openaq", "firms", "pblh", "weather"})
    assert daily.aod_day_status(store.state["aod"]["2026-12-26"]) == "nrt"


def test_second_satellite_is_still_tried_after_the_first_arrives(env, monkeypatch):
    tmp, fake, archive = env
    calls = []
    real = fake.search_data

    def search(short_name=None, **kw):
        calls.append(short_name)
        return real(short_name=short_name, **kw)

    monkeypatch.setattr(fake, "search_data", search)
    first = None
    for _ in range(2):
        calls.clear()
        store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20", "noaa21"],
                          skip={"openaq", "firms", "pblh", "weather"})
        first = first or list(calls)
    assert store.state["aod"]["2026-12-20"] == {"noaa20": "standard", "noaa21": "none"}
    # NOAA-21 never delivers here, so the second run asks again for all 10 days
    # (each search also retries without the version). NOAA-20 has the standard
    # product for 8 days, so only its 2 near real time days are asked again,
    # and their NRT copies are not downloaded twice.
    assert calls.count("AERDB_L2_VIIRS_NOAA21") == 2 * 10
    assert calls.count("AERDB_L2_VIIRS_NOAA20") == 2 * 2
    assert calls.count("AERDB_L2_VIIRS_NOAA20_NRT") == 0 and first.count("AERDB_L2_VIIRS_NOAA20_NRT") == 2


def test_empty_openaq_answer_does_not_wipe_stored_days(env, monkeypatch):
    tmp, fake, archive = env
    daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, skip={"viirs", "pblh", "weather", "firms"})
    base = make_router()

    def empty(self, url, params=None):
        if url.endswith("/locations"):
            return FakeResp(200, {"results": []})
        return base(self, url, params)

    monkeypatch.setattr(Http, "get", empty)
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw2", now=NOW, skip={"viirs", "pblh", "weather", "firms"})
    assert "openaq" in store.state["failures"]
    assert store.stations["station_id"].nunique() == 3


def test_failed_hourly_downloads_do_not_wipe_stored_days(env, monkeypatch):
    tmp, fake, archive = env
    daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, skip={"viirs", "pblh", "weather", "firms"})
    base = make_router()

    def no_hours(self, url, params=None):
        if url.endswith("/hours"):
            return FakeResp(200, {"results": []})
        return base(self, url, params)

    monkeypatch.setattr(Http, "get", no_hours)
    # A fresh download folder, so the first run's cached hours are not reused.
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw2", now=NOW, skip={"viirs", "pblh", "weather", "firms"})
    assert "openaq" in store.state["failures"]
    assert (store.stations["n_hours"] > 0).any()


def test_download_errors_with_no_delivery_are_reported(env, monkeypatch):
    tmp, fake, archive = env
    real = fake.download

    def broken_download(granules, local_path):
        raise ConnectionError("LAADS is down")

    monkeypatch.setattr(fake, "download", broken_download)
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, satellites=["noaa20", "noaa21"],
                      skip={"openaq", "firms", "pblh", "weather"})
    # NOAA-21 has nothing ("none"), NOAA-20 errors: the day reads as an error, not as pending.
    assert store.state["aod"]["2026-12-20"] == {"noaa20": "error", "noaa21": "none"}
    assert daily.aod_day_status(store.state["aod"]["2026-12-20"]) == "error"
    assert "viirs" in store.state["failures"]


def test_model_note_for_days_the_tests_do_not_cover():
    info = {"data_to": "2026-03-31", "months": [11, 12, 1, 2, 3]}
    assert publish.model_note(pd.Timestamp("2026-04-10"), info) == "the model was not trained on any April data"
    assert "days after" in publish.model_note(pd.Timestamp("2026-12-26"), info)
    assert publish.model_note(pd.Timestamp("2026-03-20"), info) == ""


def test_daily_workflow_runs_the_tests_before_touching_data():
    text = open(".github/workflows/daily.yml").read()
    tests, run = text.index("python -m pytest"), text.index("python -m aqindia daily")
    assert tests < run
    step = text[text.rindex("- name:", 0, tests):tests]
    assert "continue-on-error" not in step  # a failing test must stop the job


def test_naqi_bands():
    assert [publish.naqi(v) for v in (30.4, 30.6, 60, 91, 250, 251)] == \
        ["Good", "Satisfactory", "Satisfactory", "Poor", "Very poor", "Severe"]


def test_bulletin_counts_each_site_once():
    a = {"id": "openaq:1", "site": "site:openaq:1", "usable": True, "hours": 24, "flags": [], "pm25": 200.0}
    b = {"id": "openaq:2", "site": "site:openaq:1", "usable": False, "hours": 10, "flags": ["low_coverage"],
         "pm25": 150.0}
    c = {"id": "openaq:3", "site": "site:openaq:3", "usable": True, "hours": 23, "flags": [], "pm25": 90.0}
    kept = publish.one_per_site([b, a, c])
    assert sorted(s["id"] for s in kept) == ["openaq:1", "openaq:3"]


def test_upsert_accepts_all_missing_object_columns(tmp_path):
    """pandas 3 refuses to set an all-missing "object" array into a float
    column ("Invalid value '[nan nan ...]' for dtype 'float64'"), which
    stopped the ground step on the first live run."""
    from aqindia.grid import Grid
    from aqindia import config

    grid = Grid(*config.REGIONS["delhi_ncr"])
    store = daily.Store(tmp_path, "delhi_ncr", grid)
    days = pd.date_range("2026-12-30", "2026-12-31")
    part = join.base_table(grid, days)[daily.KEYS].assign(pm25_obs=pd.Series([None] * (grid.n_cells * 2), dtype=object))
    store.upsert_cells(part.assign(n_stations=0), ["n_stations", "pm25_obs"])
    store.upsert_cells(part, ["pm25_obs"])  # again, now into an existing float column
    assert store.cells["pm25_obs"].dtype == "float64" and store.cells["pm25_obs"].isna().all()
    assert len(store.cells) == grid.n_cells * 2


def test_failure_message_says_where(env, monkeypatch):
    tmp, fake, archive = env
    monkeypatch.delenv("FIRMS_MAP_KEY")
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, skip={"viirs", "pblh", "weather", "openaq"})
    assert "(at config.py:" in store.state["failures"]["firms"]


def test_recent_bulletins_are_rewritten_as_readings_arrive(env, monkeypatch):
    tmp, fake, archive = env
    monkeypatch.setattr(Http, "get", make_router(spike_station=51))
    store = daily.run("delhi_ncr", tmp / "store", tmp / "raw", now=NOW, skip={"viirs", "pblh", "weather", "firms"})
    publish.publish(store, "delhi_ncr", tmp / "site", tmp / "b")
    written = sorted(p.stem for p in (tmp / "b").glob("*.md"))
    assert written[0] == "2026-12-13" and written[-1] == "2026-12-26" and len(written) == 14
    text = (tmp / "b" / "2026-12-26.md").read_text()
    assert "have data for this day so far" in text
    assert "have data for this day." in (tmp / "b" / "2026-12-20.md").read_text()
