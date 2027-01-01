"""Offline tests. Every fake response follows the shape of the real API's."""

from __future__ import annotations

import json
import shutil
import sys
import types
from datetime import date

import netCDF4
import numpy as np
import pandas as pd
import pytest
import requests

from aqindia import cache, checks, cpcb_live, firms, join, merra2, openaq, viirs, weather
from aqindia.grid import Grid, box_sum
from aqindia.http import Http

BOX = (76.5, 27.8, 78.0, 29.2)  # ﹏𓊝﹏


@pytest.fixture
def grid():
    return Grid(*BOX, step=0.1)


# ================================================================ fakes

class FakeResp:
    def __init__(self, status=200, body=None, text=None, headers=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else json.dumps(body)
        self.headers = headers or {}

    def json(self):
        return self._body if self._body is not None else json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err


class FakeSession:
    def __init__(self, handler):
        self.handler = handler
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.handler(url, params or {})


def fake_http(handler):
    return Http(session=FakeSession(handler), sleep=lambda s: None)


# ================================================================ grid, http, cache

def test_grid_shape_and_edges(grid):
    assert (grid.nx, grid.ny) == (15, 14)
    row, col = grid.row_col([28.3, 27.8, 29.2, 27.79], [76.5, 76.5, 76.5, 77.0])
    assert list(row) == [5, 0, -1, -1]  # 28.3 is an edge; it goes to the cell above
    assert list(col) == [0, 0, -1, -1]
    first = grid.cells().iloc[0]
    assert first["lat"] == pytest.approx(27.85) and first["lon"] == pytest.approx(76.55)


def test_box_sum_matches_brute_force():
    a = np.random.default_rng(0).integers(0, 5, size=(9, 11)).astype(float)
    r = 2
    brute = np.array([[a[max(0, i - r): i + r + 1, max(0, j - r): j + r + 1].sum()
                       for j in range(a.shape[1])] for i in range(a.shape[0])])
    assert np.array_equal(box_sum(a, r), brute)


def test_http_retries_429_then_succeeds():
    seq = [FakeResp(429, {}, headers={"x-ratelimit-reset": "2"}), FakeResp(200, {"ok": 1})]
    slept = []
    h = Http(session=FakeSession(lambda u, p: seq.pop(0)), sleep=slept.append)
    assert h.get("http://x").json() == {"ok": 1}
    assert 2.0 in slept


def test_cache_does_not_keep_recent_periods(tmp_path):
    today = date(2026, 12, 27)
    assert cache.settled("2026-12-10", 8, today) and not cache.settled("2026-12-22", 8, today)
    recent = (pd.Timestamp.today() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cache.write(tmp_path / "a.txt", "x", recent, 8)
    cache.write(tmp_path / "b.txt", "x", "2020-01-01", 8)
    assert not (tmp_path / "a.txt").exists() and (tmp_path / "b.txt").exists()
    assert cache.key("a", [1, 2]) != cache.key("a", [1, 3])


# ================================================================ OpenAQ

def location(lid, name, lat, lon, sensors, monitor=True, mobile=False, last="2026-12-26T00:00:00Z"):
    return {"id": lid, "name": name, "isMobile": mobile, "isMonitor": monitor, "provider": {"name": "CPCB"},
            "coordinates": {"latitude": lat, "longitude": lon},
            "datetimeFirst": {"utc": "2018-01-01T00:00:00Z"}, "datetimeLast": {"utc": last},
            "sensors": sensors}


def pm25(sid):
    return {"id": sid, "name": "pm25 µg/m³", "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"}}


LOCATIONS = {"results": [
    location(1, "Anand Vihar, Delhi - DPCC", 28.6468, 77.3160,
             [pm25(11), {"id": 12, "parameter": {"id": 1, "name": "pm10", "units": "µg/m³"}}]),
    location(2, "Van", 28.6, 77.2, [pm25(21)], monitor=False, mobile=True),
    location(3, "Rooftop sensor", 28.5, 77.1, [pm25(31)], monitor=False),
    location(4, "Closed in 2020", 28.7, 77.0, [pm25(41)], last="2020-03-01T00:00:00Z"),
    location(5, "ITO, Delhi - CPCB", 28.6286, 77.2410, [pm25(51)]),
    location(6, "RK Puram, Delhi - DPCC", 28.5633, 77.1869, [pm25(61)]),
]}


def hour_result(t_local: pd.Timestamp, value):
    """One /hours result. OpenAQ labels a period by its start and end."""
    start_utc = t_local - pd.Timedelta(hours=5, minutes=30)
    end_utc = start_utc + pd.Timedelta(hours=1)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    ist = lambda t: (t + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%dT%H:%M:%S+05:30")
    return {"value": value, "parameter": {"id": 2, "name": "pm25", "units": "µg/m³"},
            "period": {"label": "1hour", "interval": "01:00:00",
                       "datetimeFrom": {"utc": start_utc.strftime(fmt), "local": ist(start_utc)},
                       "datetimeTo": {"utc": end_utc.strftime(fmt), "local": ist(end_utc)}},
            "coverage": {"expectedCount": 1, "observedCount": 1, "percentComplete": 100.0}}


def series(date_from, date_to, base=200.0, seed=0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range(date_from, pd.Timestamp(date_to) + pd.Timedelta(hours=23), freq="h")
    # A daily cycle plus noise, like a real station.
    vals = base * (1 + 0.3 * np.sin((hours.hour - 3) / 24 * 2 * np.pi)) + rng.normal(0, 5, len(hours))
    return hours, np.round(vals, 2)


def openaq_handler(date_from, date_to, overrides=None):
    overrides = overrides or {}

    def handler(url, params):
        if url.endswith("/locations"):
            assert params["bbox"] == "76.5000,27.8000,78.0000,29.2000"
            return FakeResp(200, LOCATIONS)
        if url.endswith("/hours"):
            sid = int(url.split("/sensors/")[1].split("/")[0])
            if sid in overrides:
                return overrides[sid](params)
            hours, vals = series(date_from, date_to, seed=sid)
            # One hour before the range, which must be clipped away.
            hours = hours.insert(0, hours[0] - pd.Timedelta(hours=1))
            vals = np.insert(vals, 0, 999.0)
            return FakeResp(200, {"results": [hour_result(t, v) for t, v in zip(hours, vals)]})
        raise AssertionError(url)

    return handler


def test_openaq_sensor_selection_and_hours(tmp_path):
    client = openaq.OpenAQ("k", http=fake_http(openaq_handler("2025-11-01", "2025-11-02")))
    sensors, hours = openaq.fetch("k", BOX, "2025-11-01", "2025-11-02", tmp_path, client=client)
    # pm10, the van, the rooftop low-cost sensor and the closed site are not fetched.
    assert set(sensors["sensor_id"]) == {11, 51, 61}
    assert len([u for u, _ in client.http.session.calls if u.endswith("/hours")]) == 3
    assert len(hours) == 3 * 48  # the hour before 1 Nov is clipped
    assert hours["time_local"].min() == pd.Timestamp("2025-11-01 00:00")
    # India midnight is 18:30 UTC the day before; one hour of margin is added.
    assert client.http.session.calls[1][1]["datetime_from"] == "2025-10-31T17:30:00Z"
    n = len(client.http.session.calls)
    openaq.fetch("k", BOX, "2025-11-01", "2025-11-02", tmp_path, client=client)
    assert len(client.http.session.calls) == n + 1  # cached; only /locations again


def test_openaq_low_cost_and_missing_sensor(tmp_path):
    overrides = {31: lambda p: FakeResp(404, {"detail": "not found"})}
    client = openaq.OpenAQ("k", http=fake_http(openaq_handler("2025-11-01", "2025-11-01", overrides)))
    sensors, hours = openaq.fetch("k", BOX, "2025-11-01", "2025-11-01", tmp_path, low_cost=True, client=client)
    assert 31 in set(sensors["sensor_id"])
    assert 31 not in set(hours["sensor_id"])  # the 404 is skipped and the run continues


def test_openaq_hours_aligned_to_utc_and_thin_hours():
    """If OpenAQ bins Indian hours on UTC boundaries (starting at :30 India
    time), the values still land on India hours instead of vanishing."""
    def utc_bin(start_utc, value, pct=100.0):
        r = hour_result(pd.Timestamp(start_utc) + pd.Timedelta(hours=5, minutes=30), value)
        r["coverage"]["percentComplete"] = pct
        return r

    results = [utc_bin(t, 100.0) for t in pd.date_range("2025-10-31 18:00", periods=24, freq="h")]
    results[5] = utc_bin("2025-10-31 23:00", 100.0, pct=25.0)  # one of four readings
    df = openaq.hours_to_frame(11, results, "2025-11-01", "2025-11-01")
    assert len(df) == 24 and (df["time_local"].dt.minute == 0).all()
    assert df["time_local"].min() == pd.Timestamp("2025-11-01 00:00")
    assert df["pm25"].isna().sum() == 1


def test_openaq_units():
    assert openaq._units_ok("µg/m³") and openaq._units_ok("\u03bcg/m\u00b3") and not openaq._units_ok("ppm")


def test_openaq_paging():
    pages = {1: [{"x": i} for i in range(1000)], 2: [{"x": 1}]}
    client = openaq.OpenAQ("k", http=fake_http(lambda u, p: FakeResp(200, {"results": pages[p["page"]]})))
    assert len(client._paged("/locations", {})) == 1001


# ================================================================ data.gov.in

def cpcb_record(station, hour, value, pollutant="PM2.5", lat="28.6286", lon="77.2410", day="01-11-2025"):
    return {"country": "India", "state": "Delhi", "city": "Delhi", "station": station,
            "last_update": f"{day} {hour:02d}:00:00", "latitude": lat, "longitude": lon,
            "pollutant_id": pollutant, "min_value": "NA", "max_value": "NA", "avg_value": str(value)}


def ts(s):
    return pd.Timestamp(s).to_pydatetime()


def test_cpcb_archive_revisions_and_late_values(tmp_path):
    first = cpcb_live.records_to_frame(
        [cpcb_record("A", 5, 310), cpcb_record("A", 5, 111, "CO"), cpcb_record("B", 5, "NA")],
        ts("2025-10-31T23:40Z"))
    assert first["last_update"].iloc[0] == pd.Timestamp("2025-11-01 05:00")
    assert cpcb_live.append_to_archive(first, tmp_path) == 3
    assert cpcb_live.append_to_archive(first, tmp_path) == 0
    later = cpcb_live.records_to_frame([cpcb_record("A", 5, 280), cpcb_record("B", 5, 350)],
                                       ts("2025-11-01T00:40Z"))
    assert cpcb_live.append_to_archive(later, tmp_path) == 2
    arch = cpcb_live.load_archive(tmp_path)
    assert set(cpcb_live.revisions(arch)["station"]) == {"A", "B"}  # NA then a value counts too
    pub = cpcb_live.first_published(arch).set_index("station")
    assert pub.loc["A", "index_avg"] == 310 and pub.loc["A", "revised"] and not pub.loc["A", "late_value"]
    assert pub.loc["B", "index_avg"] == 350 and pub.loc["B", "late_value"]


def test_cpcb_paging_stops_at_total():
    def handler(url, params):
        off = params["offset"]
        recs = [cpcb_record(f"S{i}", 5, 100) for i in range(off, min(off + 1000, 1500))]
        return FakeResp(200, {"total": 1500, "records": recs})

    assert len(cpcb_live.fetch_records("k", http=fake_http(handler))) == 1500


def test_cpcb_fetch_filters_on_the_server_and_pages():
    seen = []

    def handler(url, params):
        seen.append(dict(params))
        off = params["offset"]
        recs = [cpcb_record(f"S{i}", 5, 100) for i in range(off, min(off + params["limit"], 560))]
        return FakeResp(200, {"total": 560, "records": recs})

    recs = cpcb_live.fetch_records("k", http=fake_http(handler), pollutant="PM2.5")
    assert len(recs) == 560
    assert all(p["filters[pollutant_id]"] == "PM2.5" and p["limit"] == 100 for p in seen)
    assert [p["offset"] for p in seen] == [0, 100, 200, 300, 400, 500]


def test_cpcb_timeouts_keep_pages_already_fetched():
    def handler(url, params):
        if params["offset"] > 0:
            raise requests.ReadTimeout("slow")
        return FakeResp(200, {"total": 560, "records": [cpcb_record("S0", 5, 100)] * 100})

    http = fake_http(handler)
    http.max_retries = 0
    assert len(cpcb_live.fetch_records("k", http=http, pollutant="PM2.5")) == 100


def test_cpcb_no_answer_is_a_warning_not_a_failed_run(tmp_path, monkeypatch, capsys):
    from aqindia import cli, config

    def slow(self, url, params=None):
        raise requests.ReadTimeout("read timed out")

    monkeypatch.setattr(Http, "get", slow)
    monkeypatch.setenv("DATA_GOV_IN_API_KEY", "k")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert cli.main(["cpcb-snapshot", "--pollutants", "PM2.5", "--one-file"]) == 0
    assert capsys.readouterr().out.startswith("::warning title=CPCB feed not saved this hour::")


def test_cpcb_refused_key_fails_the_run(tmp_path, monkeypatch):
    from aqindia import cli, config

    monkeypatch.setattr(Http, "get", lambda self, url, params=None: FakeResp(403, {"message": "Invalid key"}))
    monkeypatch.setenv("DATA_GOV_IN_API_KEY", "bad")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["cpcb-snapshot", "--pollutants", "PM2.5", "--one-file"])


def test_index_conversion_round_trip():
    conc = np.array([0, 15, 30, 45, 60, 75, 100, 150, 250, 300])
    idx = cpcb_live.pm25_to_index(conc)
    assert idx[3] == pytest.approx(75)  # CPCB's worked example: 45 ug/m3 -> 75
    assert idx[7] == pytest.approx(300 + 30 * 100 / 130)  # and 150 ug/m3 -> 323
    assert np.allclose(cpcb_live.index_to_pm25(idx), conc)
    assert np.isnan(cpcb_live.index_to_pm25([500])[0])  # capped: only says ">= 380"


def test_audit_compares_published_index_with_openaq():
    hours = pd.date_range("2025-10-31 06:00", "2025-11-01 05:00", freq="h")
    oa_hours = pd.DataFrame({"sensor_id": 51, "time_local": hours, "pm25": 150.0})
    sensors = pd.DataFrame({"sensor_id": [51], "lat": [28.6286], "lon": [77.2410]})
    feed = cpcb_live.records_to_frame([cpcb_record("ITO", 6, 250)], ts("2025-11-01T01:00Z"))
    a = cpcb_live.audit(feed, oa_hours, sensors)
    assert len(a) == 1 and a["hours_in_window"].iloc[0] == 24
    assert a["index_recomputed"].iloc[0] == pytest.approx(323.08, abs=0.01)
    assert a["ratio"].iloc[0] == pytest.approx(250 / 323.08, abs=1e-3)
    assert "lower: 1" in join.audit_summary(a)[1]


# ================================================================ VIIRS

def write_fake_granule(path, lat, lon, aod, group=None):
    with netCDF4.Dataset(path, "w") as ds:
        target = ds.createGroup(group) if group else ds
        target.createDimension("y", lat.shape[0])
        target.createDimension("x", lat.shape[1])
        for name, arr in [("Latitude", lat), ("Longitude", lon),
                          ("Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate", aod)]:
            v = target.createVariable(name, "f4", ("y", "x"), fill_value=-999.0)
            v[:] = arr


def test_viirs_read_and_grid(tmp_path, grid):
    lat = np.array([[28.31, 28.33], [28.35, 29.5]])
    lon = np.array([[77.01, 77.03], [77.05, 77.0]])
    aod = np.array([[0.8, 1.0], [-999.0, 0.5]])  # a fill value, and a point outside the box
    f = tmp_path / "AERDB_L2_VIIRS_SNPP.A2025305.0812.021.2025306120000.nc"
    write_fake_granule(f, lat, lon, aod)
    g = tmp_path / "AERDB_L2_VIIRS_NOAA20.A2025305.0718.021.2025306120000.nc"
    write_fake_granule(g, lat, lon, aod * 2, group="geophysical_data")
    broken = tmp_path / "AERDB_L2_VIIRS_SNPP.A2025305.0954.021.2025306120000.nc"
    broken.write_bytes(b"half a file")

    assert viirs.local_date(f) == pd.Timestamp("2025-11-01")
    out = viirs.grid_files([f, broken], grid, "snpp")
    assert not broken.exists()  # removed so the next run downloads it again
    assert out["aod_snpp"].iloc[0] == pytest.approx(0.9) and out["aod_n_snpp"].iloc[0] == 2
    combined = join.combine_aod([out, viirs.grid_files([g], grid, "noaa20")])
    assert combined["aod"].iloc[0] == pytest.approx((0.8 + 1.0 + 1.6 + 2.0) / 4)
    assert combined["aod_sats"].iloc[0] == 2


def test_viirs_late_utc_pass_shifts_date():
    assert viirs.local_date("X.A2025305.2000.021.x.nc") == pd.Timestamp("2025-11-02")


class FakeGranule(dict):
    def __init__(self, name, day_night=None, version="2.1"):
        umm = {"GranuleUR": name, "CollectionReference": {"Version": version}, "DataGranule": {}}
        if day_night:
            umm["DataGranule"]["DayNightFlag"] = day_night
        super().__init__(umm=umm)
        self.name = name

    def data_links(self):
        return [f"https://example.invalid/{self.name}"]


def test_viirs_day_filter():
    assert viirs._is_day_granule(FakeGranule("AERDB_L2_VIIRS_SNPP.A2025305.2000.021.x.nc", "Day"))
    assert not viirs._is_day_granule(FakeGranule("AERDB_L2_VIIRS_SNPP.A2025305.0800.021.x.nc", "Night"))
    assert not viirs._is_day_granule(FakeGranule("AERDB_L2_VIIRS_SNPP.A2025305.2000.021.x.nc"))
    assert viirs._is_day_granule(FakeGranule("AERDB_L2_VIIRS_SNPP.A2025305.0800.021.x.nc", "Both"))


# ================================================================ FIRMS

FIRMS_HEADER = ("latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,"
                "confidence,version,bright_ti5,frp,daynight\n")
FIRMS_CSV = FIRMS_HEADER + """28.35,77.05,330.1,0.39,0.36,2025-11-01,0812,N20,VIIRS,n,2.0,290.2,12.5,D
28.36,77.06,331.1,0.39,0.36,2025-11-01,812,N20,VIIRS,h,2.0,290.2,7.5,D
28.80,77.50,320.0,0.39,0.36,2025-11-01,0812,N20,VIIRS,l,2.0,290.2,3.0,D
28.35,77.05,320.0,0.39,0.36,2025-10-31,2000,N20,VIIRS,n,2.0,290.2,4.0,N
30.20,75.90,340.0,0.39,0.36,2025-11-01,0812,N20,VIIRS,n,2.0,290.2,30.0,D
28.30,76.20,340.0,0.39,0.36,2025-11-01,0812,N20,VIIRS,n,2.0,290.2,9.0,D
"""


def avail_csv(sp_end="2026-09-30", nrt_start="2026-09-01", today="2026-12-27"):
    rows = ["data_id,min_date,max_date"]
    for sat in ["NOAA20", "NOAA21"]:
        rows.append(f"VIIRS_{sat}_SP,2018-04-01,{sp_end}")
        rows.append(f"VIIRS_{sat}_NRT,{nrt_start},{today}")
    rows.append(f"VIIRS_SNPP_SP,2012-01-20,{sp_end}")
    rows.append(f"VIIRS_SNPP_NRT,{nrt_start},2026-11-02")  # S-NPP fire data ended
    return "\n".join(rows) + "\n"


def firms_router(area_handler, avail=None):
    def handler(url, params):
        if "data_availability" in url:
            return FakeResp(200, text=avail or avail_csv())
        return area_handler(url, params)
    return handler


def test_firms_chunks():
    assert firms.date_chunks("2025-11-01", "2025-11-12") == [
        ("2025-11-01", 5), ("2025-11-06", 5), ("2025-11-11", 2)]


def test_firms_fetch_grid_and_edges(tmp_path, grid):
    seen = []

    def handler(url, params):
        seen.append(url)
        assert "/76.00,27.30,78.50,29.70/" in url  # region padded by 50 km
        return FakeResp(200, text=FIRMS_CSV if "VIIRS_NOAA20_SP" in url else FIRMS_HEADER)

    pts, missing = firms.fetch("key", grid, "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"],
                               http=fake_http(firms_router(handler)))
    assert any(u.endswith("/2/2025-10-31") for u in seen)  # starts one UTC day early
    assert missing == {"noaa20": set()}
    g = firms.grid_fires(pts, grid, pd.date_range("2025-11-01", "2025-11-01"), missing, sats=["noaa20"])
    cid = int(grid.cell_id([28.35], [77.05])[0])
    row = g[g["cell_id"] == cid].iloc[0]
    # Two day fires, plus the 20:00 UTC fire of 31 Oct (01:30 on 1 Nov in India).
    assert row["fires_cell"] == 3 and row["frp_50km"] == pytest.approx(24.0)
    # A fire 0.3 degree west of the region still counts for the edge cell.
    edge = int(grid.cell_id([28.35], [76.55])[0])
    assert g[g["cell_id"] == edge]["fires_50km"].iloc[0] >= 1
    far = int(grid.cell_id([29.15], [77.95])[0])
    assert g[g["cell_id"] == far]["fires_50km"].iloc[0] == 0


def test_firms_sources_follow_availability(tmp_path, grid):
    """Archive where it exists, NRT after it, nothing where neither reaches.
    An empty answer inside a covered range is a real zero; a satellite that
    has ended, or a request that fails, leaves blank days."""
    seen = []

    def handler(url, params):
        seen.append(url)
        if "VIIRS_NOAA21_NRT" in url:
            return FakeResp(503, text="down")
        count, start = url.rsplit("/", 2)[-2:]
        covered = pd.date_range(start, periods=int(count))
        if "VIIRS_NOAA20_NRT" in url and pd.Timestamp("2026-12-10") in covered:
            return FakeResp(200, text=FIRMS_HEADER +
                            "28.35,77.05,330,0.4,0.4,2026-12-10,0812,N20,VIIRS,n,2.0NRT,290,5.0,D\n")
        return FakeResp(200, text=FIRMS_HEADER)

    http = fake_http(firms_router(handler))
    http.max_retries = 0
    pts, missing = firms.fetch("key", grid, "2026-09-29", "2026-12-12", tmp_path,
                               sats=["noaa20", "noaa21", "snpp"], http=http)
    assert any("VIIRS_NOAA20_SP" in u and u.endswith("/2026-09-28") for u in seen)
    assert any("VIIRS_NOAA20_NRT" in u and u.endswith("/2026-10-01") for u in seen)
    assert not any("VIIRS_NOAA20_NRT" in u and "/2026-09-" in u for u in seen)  # archive first
    assert not missing["noaa20"]
    assert pd.Timestamp("2026-12-10") in missing["snpp"] and pd.Timestamp("2026-10-15") not in missing["snpp"]
    assert pd.Timestamp("2026-10-15") in missing["noaa21"]  # NRT failed
    days = pd.DatetimeIndex(["2026-10-15", "2026-12-10"])
    g = firms.grid_fires(pts, grid, days, missing, sats=["noaa20", "noaa21", "snpp"])
    assert g["fires_50km_noaa21"].isna().all()
    snpp = g.groupby("date")["fires_50km_snpp"].apply(lambda s: s.isna().all())
    assert not snpp[pd.Timestamp("2026-10-15")] and snpp[pd.Timestamp("2026-12-10")]
    assert g[g["date"] == days[1]]["fires_50km"].max() == 1  # reference column is NOAA-20
    assert g[g["date"] == days[0]]["fires_50km"].max() == 0  # covered and empty: a real zero


def test_firms_bad_key_stops(tmp_path, grid):
    http = fake_http(lambda u, p: FakeResp(200, text="Invalid MAP_KEY."))
    with pytest.raises(SystemExit):
        firms.fetch("bad", grid, "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"], http=http)
    http = fake_http(firms_router(lambda u, p: FakeResp(200, text="Invalid MAP_KEY.")))
    with pytest.raises(SystemExit):
        firms.fetch("bad", grid, "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"], http=http)


def test_firms_cache_is_per_region(tmp_path):
    calls = []

    def handler(url, params):
        calls.append(url)
        return FakeResp(200, text=FIRMS_CSV)

    firms.fetch("k", Grid(*BOX), "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"],
                http=fake_http(firms_router(handler)))
    n = len(calls)
    firms.fetch("k", Grid(72.6, 18.8, 73.3, 19.4), "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"],
                http=fake_http(firms_router(handler)))
    assert len(calls) == 2 * n  # Mumbai does not reuse Delhi's files


# ================================================================ weather

def openmeteo_body(points, start, days, variables, missing_hours=0):
    times = pd.date_range(start, periods=24 * days, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    out = []
    for i in range(points):
        hourly = {"time": times}
        for v in variables:
            value = {"wind_direction_10m": 270.0, "wind_speed_10m": 2.0, "precipitation": 0.5}.get(v, float(i))
            col = [value] * len(times)
            for k in range(missing_hours):
                col[k] = None
            hourly[v] = col
        out.append({"latitude": 0, "longitude": 0, "hourly": hourly})
    return out


def openmeteo_handler(missing_hours=0):
    def handler(url, params):
        assert params["models"] == "era5" and params["wind_speed_unit"] == "ms"
        n = len(params["latitude"].split(","))
        days = (pd.Timestamp(params["end_date"]) - pd.Timestamp(params["start_date"])).days + 1
        return FakeResp(200, openmeteo_body(n, params["start_date"], days, params["hourly"].split(","),
                                            missing_hours))
    return handler


def test_weather_points_sit_on_era5_nodes(grid):
    pts = weather.weather_points(grid)
    assert np.allclose(pts["lat"] % 0.25, 0) and np.allclose(pts["lon"] % 0.25, 0)
    m = weather.cell_to_point(grid)
    assert (abs(m["wlat"] - grid.cells()["lat"]) <= 0.125 + 1e-9).all()


def test_weather_daily_and_cells(tmp_path, grid):
    pts = weather.weather_points(grid)
    hourly = weather.fetch_points(pts, "2025-11-01", "2025-11-01", tmp_path, http=fake_http(openmeteo_handler()))
    d = weather.daily(hourly)
    assert d["wind_u"].iloc[0] == pytest.approx(2.0)  # a westerly blows towards the east
    assert d["wind_v"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert d["precip"].iloc[0] == pytest.approx(12.0)
    cells = weather.to_cells(d, grid)
    assert len(cells) == grid.n_cells and cells["t2m"].notna().all()


def test_weather_incomplete_day_is_blank(tmp_path, grid):
    pts = weather.weather_points(grid).head(2)
    hourly = weather.fetch_points(pts, "2025-11-01", "2025-11-01", tmp_path,
                                  http=fake_http(openmeteo_handler(missing_hours=10)))
    d = weather.daily(hourly)
    assert d["precip"].isna().all() and d["t2m"].isna().all()


def test_weather_cache_is_per_region(tmp_path):
    calls = []

    def handler(url, params):
        calls.append(params["latitude"])
        return openmeteo_handler()(url, params)

    for g in (Grid(*BOX), Grid(73.8, 28.4, 77.6, 32.6)):
        weather.fetch_points(weather.weather_points(g), "2025-11-01", "2025-11-01", tmp_path,
                             http=fake_http(handler))
    assert len(set(calls)) == len(calls)  # no batch came from another region's file


# ================================================================ MERRA-2

def write_fake_merra(path, day: str, value=500.0):
    lat = np.arange(27.0, 30.01, 0.5)
    lon = np.arange(75.625, 78.76, 0.625)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 24)
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        t = ds.createVariable("time", "i4", ("time",))
        t.units = f"minutes since {day} 00:30:00"
        t[:] = np.arange(24) * 60
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        p = ds.createVariable("PBLH", "f4", ("time", "lat", "lon"))
        p[:] = value + np.arange(24)[:, None, None] * 10 + np.zeros((24, len(lat), len(lon)))


def test_merra2_pblh_by_india_day(tmp_path, grid):
    f1 = tmp_path / "MERRA2_400.tavg1_2d_flx_Nx.20251031.nc4"
    f2 = tmp_path / "MERRA2_400.tavg1_2d_flx_Nx.20251101.nc4"
    write_fake_merra(f1, "2025-10-31")
    write_fake_merra(f2, "2025-11-01")
    hourly = pd.concat([merra2.read_pblh(f, BOX) for f in (f1, f2)])
    out = merra2.to_cells(hourly, grid, "2025-11-01", "2025-11-01")
    assert len(out) == grid.n_cells
    # The India day of 1 Nov runs from 18:30 UTC on 31 Oct: hours 18 to 23 of
    # the first file (680 to 730) and hours 0 to 17 of the second (500 to 670).
    expected = np.mean(list(range(680, 740, 10)) + list(range(500, 680, 10)))
    assert out["blh_mean"].iloc[0] == pytest.approx(expected)
    assert out["blh_min"].iloc[0] == pytest.approx(500)


# ================================================================ station checks

def hourly_frame(values_by_station, start="2025-11-01"):
    rows = []
    for sid, values in values_by_station.items():
        for h, v in enumerate(values):
            rows.append({"station_id": sid, "time_local": pd.Timestamp(start) + pd.Timedelta(hours=h), "pm25": v})
    return pd.DataFrame(rows)


def wobble(values, seed=0):
    """Real readings change a little every hour; flat test series would trip
    the stuck-sensor rule."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    return list(np.where(np.isnan(v), np.nan, v + rng.uniform(0, 1, len(v))))


STATIONS = pd.DataFrame({
    "station_id": ["A", "B", "C", "D", "A2", "FAR"],
    "lat": [28.60, 28.66, 28.55, 28.64, 28.6005, 31.0],
    "lon": [77.20, 77.26, 77.15, 77.12, 77.2005, 75.0],
})


def _cycle(level):
    # An ordinary daily cycle: low at night, peak around 20:00.
    return [level * (1 + 0.6 * np.exp(-((h - 20) % 24) ** 2 / 8)) for h in range(24)]


def test_hour_flags():
    vals = [100, 120, 130, 130, 130, 130, 130, 130, 90, 2000, 990] + [100 + i for i in range(13)]
    h = checks.flag_hourly(hourly_frame({"A": vals}))
    assert h["stuck"].sum() == 6 and h["bad_range"].sum() == 1 and h["at_ceiling"].sum() == 1
    assert h["valid"].sum() == 24 - 8


def test_silent_day_still_gets_a_row():
    hourly = hourly_frame({"A": wobble([100.0] * 24), "B": wobble([100.0] * 24, 1)})
    d = checks.check(hourly, STATIONS, "2025-11-01", "2025-11-02")
    a2 = d[(d["station_id"] == "A") & (d["date"] == pd.Timestamp("2025-11-02"))].iloc[0]
    assert a2["n_hours"] == 0 and a2["low_coverage"] and not a2["usable"]
    assert set(d["station_id"]) == set(STATIONS["station_id"])


def test_gap_check_ignores_the_normal_evening_peak():
    """D misses three evening hours every day; the neighbours peak then as
    usual, so that is not suspicious. A misses the same hours only on a day
    when the neighbours were far dirtier than usual for that time."""
    n = 8
    normal = [v for _ in range(n) for v in _cycle(100)]
    spiked = [v for d in range(n) for v in (_cycle(100) if d < 7 else _cycle(100)[:18] + [400.0] * 6)]

    def gappy(vals, days):
        return [np.nan if (i // 24 in days and 19 <= i % 24 <= 21) else v for i, v in enumerate(vals)]

    hourly = hourly_frame({
        "A": wobble(gappy(spiked, {7}), 1),
        "B": wobble(spiked, 2),
        "C": wobble(spiked, 3),
        "D": wobble(gappy(normal, set(range(n))), 4),
    })
    st = STATIONS[STATIONS["station_id"].isin(["A", "B", "C", "D"])]
    d = checks.check(hourly, st, "2025-11-01", "2025-11-08").set_index(["station_id", "date"])
    assert d.loc[("A", pd.Timestamp("2025-11-08")), "gaps_when_dirty"]
    assert not d.loc[("D", pd.Timestamp("2025-11-03")), "gaps_when_dirty"]
    # With under a week there is no "usual" level to compare with, so no verdict.
    short = checks.check(hourly[hourly["time_local"] >= "2025-11-04"], st, "2025-11-04", "2025-11-08")
    assert short["gap_ratio"].isna().all() and not short["gaps_when_dirty"].any()


def test_hours_off_the_india_grid_are_not_silently_lost():
    hourly = hourly_frame({"A": wobble([100.0] * 24), "B": wobble([100.0] * 24, 1)})
    hourly["time_local"] += pd.Timedelta(minutes=30)
    with pytest.raises(ValueError):
        checks.check(hourly, STATIONS, "2025-11-01", "2025-11-01")


REGION = pd.DataFrame({
    "station_id": ["A", "B", "C", "D", "E", "F"],
    "lat": [28.60, 28.66, 28.55, 28.64, 29.10, 29.05],
    "lon": [77.20, 77.26, 77.15, 77.12, 77.90, 77.95],  # E and F are about 80 km away
})


def test_network_gap_and_censoring():
    """A cluster goes silent together after a reading near 900 while the rest
    of the region keeps reporting, as when readings over the ceiling are
    dropped in the worst-hit area."""
    base = _cycle(300)
    base[19] = 900.0
    silent = [v if not 20 <= i <= 23 else np.nan for i, v in enumerate(base)]
    calm = _cycle(120)
    hourly = hourly_frame({**{s: wobble(silent, k) for k, s in enumerate(["A", "B", "C", "D"])},
                           "E": wobble(calm, 7), "F": wobble(calm, 8)})
    d = checks.check(hourly, REGION, "2025-11-01", "2025-11-01").set_index("station_id")
    assert d.loc["A", "missing_hours"] == 4 and d.loc["A", "outage_hours"] == 0
    assert d.loc[["A", "B", "C", "D"], "network_gap"].all() and d.loc[["A", "B", "C", "D"], "censor_suspect"].all()
    assert not d.loc[["A", "B", "C", "D"], "usable"].any()
    assert d.loc[["E", "F"], "usable"].all()


def test_region_wide_silence_is_a_feed_outage_not_a_station_fault():
    """Every station stops for the same 4 ordinary hours: the feed was down.
    Nobody is flagged, and 20 hours is still enough for a daily mean."""
    calm = _cycle(150)
    silent = [v if not 2 <= i <= 5 else np.nan for i, v in enumerate(calm)]
    hourly = hourly_frame({s: wobble(silent, k) for k, s in enumerate(REGION["station_id"])})
    d = checks.check(hourly, REGION, "2025-11-01", "2025-11-01").set_index("station_id")
    assert (d["outage_hours"] == 4).all() and (d["network_gap_hours"] == 0).all()
    assert d["usable"].all()


def test_dip_low_vs_neighbours_and_same_site():
    dirty = _cycle(250)
    sprayed = [v * 0.3 if 10 <= i <= 14 else v for i, v in enumerate(dirty)]
    hourly = hourly_frame({
        "A": wobble(sprayed, 1), "B": wobble(dirty, 2), "C": wobble(dirty, 3), "D": wobble(dirty, 4),
        "A2": wobble([v * 0.4 for v in dirty], 5),  # a second sensor at A's site, low all day
        "FAR": wobble([40.0] * 24, 6),
    })
    d = checks.check(hourly, STATIONS, "2025-11-01", "2025-11-01").set_index("station_id")
    assert d.loc["A", "dip_vs_neighbours"] and d.loc["A", "dip_hours"] == 5
    assert d.loc["A2", "low_vs_neighbours"]
    assert "A2" not in checks.neighbours(STATIONS)["A"]  # 70 m away: same site, not a neighbour
    assert d.loc["B", "usable"] and d.loc["FAR", "usable"]  # FAR has no neighbours: no verdict


def test_region_wide_silence_after_severe_hours_stays_visible():
    """All stations stop together right after hourly readings near 500: that
    can be a cut-off during a smog peak, so it is not excused as an outage."""
    peak = [150.0] * 24
    peak[1] = 520.0
    silent = [v if not 2 <= i <= 5 else np.nan for i, v in enumerate(peak)]
    hourly = hourly_frame({s: wobble(silent, k) for k, s in enumerate(REGION["station_id"])})
    d = checks.check(hourly, REGION, "2025-11-01", "2025-11-01").set_index("station_id")
    assert (d["outage_hours"] == 0).all()
    cluster = ["A", "B", "C", "D"]  # E and F, 80 km away, have too few neighbours for this check
    assert (d.loc[cluster, "network_gap_hours"] == 4).all() and d.loc[cluster, "network_gap"].all()


def test_stations_that_shut_down_do_not_count_towards_an_outage():
    frame = checks.feed_outage(pd.DataFrame(
        {"A": [100.0] * 4 + [np.nan] * 200, "B": [100.0] * 204, "C": [100.0] * 204,
         "D": [100.0] * 204, "E": [100.0] * 204, "F": [100.0] * 100 + [np.nan] * 4 + [100.0] * 100},
        index=pd.date_range("2025-11-01", periods=204, freq="h")))
    assert not frame.any()  # A long dead and F briefly silent: 2 of 5 live, not an outage


# ================================================================ join

def station_day(sid, lat, lon, pm, usable=True, n_hours=24):
    row = {c: False for c in checks.FLAG_COLS}
    row.update(station_id=sid, station=sid, source="openaq", date=pd.Timestamp("2025-11-01"), lat=lat,
               lon=lon, pm25=pm, n_hours=n_hours, flags="" if usable else "low_coverage", usable=usable)
    return row


def test_join_end_to_end(grid):
    dates = pd.date_range("2025-11-01", "2025-11-02")
    cid = int(grid.cell_id([28.35], [77.05])[0])
    aod = pd.DataFrame({"cell_id": [cid], "date": [dates[0]], "aod_snpp": [0.9], "aod_n_snpp": [2]})
    wx = pd.DataFrame({"cell_id": np.repeat(grid.cells()["cell_id"], 2), "date": np.tile(dates, grid.n_cells),
                       "t2m": 20.0})
    sd = pd.DataFrame([
        station_day("openaq:1", 28.351, 77.051, 250.0, n_hours=23),
        station_day("openaq:2", 28.352, 77.052, 240.0, n_hours=20),  # same site, fewer hours
        station_day("openaq:3", 28.95, 77.95, 90.0),
        station_day("openaq:4", 28.75, 77.55, 120.0, usable=False, n_hours=10),
    ])
    cells, training = join.build(grid, dates, [aod], wx, pd.DataFrame(), pd.DataFrame(), sd)
    assert len(cells) == grid.n_cells * 2
    row = cells[(cells["cell_id"] == cid) & (cells["date"] == dates[0])].iloc[0]
    assert row["aod"] == pytest.approx(0.9)
    assert row["n_stations"] == 1 and row["pm25_obs"] == 250.0
    assert set(training["station_id"]) == {"openaq:1", "openaq:3"}
    assert training.set_index("station_id").loc["openaq:1", "site_id"] == "site:openaq:1"
    assert "3 stations" in join.coverage_report(cells, sd, "delhi_ncr", "2025-11-01", "2025-11-02")


def test_join_with_no_station_data(grid):
    dates = pd.date_range("2025-11-01", "2025-11-01")
    cells, training = join.build(grid, dates, [], pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                                 join.empty_station_days())
    assert len(cells) == grid.n_cells and training.empty
    assert "No station data." in join.coverage_report(cells, join.empty_station_days(), "x", "a", "b")


# ================================================================ whole command

class FakeEarthaccess(types.ModuleType):
    """Stands in for earthaccess: search returns granule records and download
    copies prepared files into the target folder."""

    def __init__(self, files):
        super().__init__("earthaccess")
        self.files = files

    def login(self, *a, **k):
        return True

    def search_data(self, short_name=None, version=None, **kwargs):
        return [FakeGranule(p.name, "Day") for p in self.files if p.name.startswith(short_name)
                or (short_name == "M2T1NXFLX" and "flx_Nx" in p.name)]

    def download(self, granules, local_path):
        out = []
        for g in granules:
            src = next(p for p in self.files if p.name == g.name)
            shutil.copy(src, f"{local_path}/{src.name}")
            out.append(f"{local_path}/{src.name}")
        return out


def test_week1_command_offline(tmp_path, monkeypatch):
    """The real command with only the network swapped out."""
    from aqindia import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("OPENAQ_API_KEY", "k")
    monkeypatch.setenv("FIRMS_MAP_KEY", "k")
    src = tmp_path / "src"
    src.mkdir()
    write_fake_granule(src / "AERDB_L2_VIIRS_NOAA20.A2025305.0718.021.2025306120000.nc",
                       np.array([[28.64, 28.65]]), np.array([[77.31, 77.32]]), np.array([[1.2, 1.4]]))
    for day in ["2025-10-31", "2025-11-01", "2025-11-02"]:
        write_fake_merra(src / f"MERRA2_400.tavg1_2d_flx_Nx.{day.replace('-', '')}.nc4", day)
    monkeypatch.setitem(sys.modules, "earthaccess", FakeEarthaccess(sorted(src.iterdir())))

    oa = openaq_handler("2025-11-01", "2025-11-02")
    om = openmeteo_handler()

    def router(self, url, params=None):
        if "openaq" in url:
            return oa(url, params or {})
        if "data_availability" in url:
            return FakeResp(200, text=avail_csv())
        if "firms" in url:
            return FakeResp(200, text=FIRMS_CSV if "NOAA20_SP" in url else FIRMS_HEADER)
        if "open-meteo" in url:
            return om(url, params or {})
        raise AssertionError(url)

    monkeypatch.setattr(Http, "get", router)
    # An archived CPCB feed row for ITO (OpenAQ sensor 51), for the audit.
    feed = cpcb_live.records_to_frame([cpcb_record("ITO", 23, 300)], ts("2025-11-01T18:00Z"))
    cpcb_live.append_to_archive(feed, tmp_path / "data" / "raw" / "cpcb_live")

    assert cli.main(["week1", "--region", "delhi_ncr", "--from", "2025-11-01", "--to", "2025-11-02",
                     "--satellites", "noaa20", "--fire-sats", "noaa20"]) == 0
    out = tmp_path / "data" / "processed" / "delhi_ncr_2025-11-01_2025-11-02"
    cells = pd.read_parquet(out / "cell_days.parquet")
    training = pd.read_parquet(out / "training.parquet")
    assert len(cells) == 15 * 14 * 2
    assert cells["aod"].notna().sum() == 1
    assert cells["blh_mean"].notna().all() and cells["t2m"].notna().all()
    assert cells["fires_50km"].notna().all()
    assert len(training) > 0 and set(training["station_id"]) <= {"openaq:11", "openaq:51", "openaq:61"}
    report = (out / "coverage.md").read_text()
    assert report.startswith("# Coverage: delhi_ncr") and "Published CPCB PM2.5 index" in report
    assert (out / "cpcb_audit.parquet").exists()
    assert not list((tmp_path / "data" / "raw" / "merra2").glob("*.nc4"))  # large files removed


def test_week1_runs_with_every_source_skipped(tmp_path, monkeypatch):
    from aqindia import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert cli.main(["week1", "--month", "2025-11", "--skip", *cli.SOURCES]) == 0


def test_firms_does_not_count_todays_partial_day(tmp_path, grid):
    """NRT's last date is today, with overpasses still to come."""
    http = fake_http(firms_router(lambda u, p: FakeResp(200, text=FIRMS_HEADER)))
    _, missing = firms.fetch("key", grid, "2026-12-26", "2026-12-27", tmp_path, sats=["noaa20"], http=http)
    assert pd.Timestamp("2026-12-27") in missing["noaa20"]
    assert pd.Timestamp("2026-12-26") not in missing["noaa20"]


def test_firms_archive_cache_follows_archive_version(tmp_path, grid):
    calls = []

    def handler(url, params):
        calls.append(url)
        return FakeResp(200, text=FIRMS_HEADER)

    for sp_end in ("2026-09-30", "2026-10-31"):  # the archive is extended
        firms.fetch("k", grid, "2025-11-01", "2025-11-01", tmp_path, sats=["noaa20"],
                    http=fake_http(firms_router(handler, avail_csv(sp_end=sp_end))))
    assert len([u for u in calls if "_SP/" in u]) == 1  # old months are still served from cache
    for sp_end in ("2025-11-30", "2025-12-31"):  # chunks near the archive's end are fetched again
        firms.fetch("k", grid, "2025-11-01", "2025-11-01", tmp_path / "b", sats=["noaa20"],
                    http=fake_http(firms_router(handler, avail_csv(sp_end=sp_end))))
    assert len([u for u in calls if "_SP/" in u]) == 3


def test_week1_current_month_leaves_recent_weather_blank(tmp_path, monkeypatch):
    from aqindia import cli, config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    requested = []

    def router(self, url, params=None):
        requested.append(params["end_date"])
        return openmeteo_handler()(url, params)

    monkeypatch.setattr(Http, "get", router)
    today = pd.Timestamp.today().normalize()
    start = (today - pd.Timedelta(days=8)).strftime("%Y-%m-%d")
    assert cli.main(["week1", "--from", start, "--to", today.strftime("%Y-%m-%d"),
                     "--skip", "openaq", "viirs", "firms", "pblh"]) == 0
    assert max(requested) == (today - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    out = next((tmp_path / "processed").iterdir())
    cells = pd.read_parquet(out / "cell_days.parquet")
    assert cells[cells["date"] == today]["t2m"].isna().all()
    assert "ERA5 is not out yet" in (out / "coverage.md").read_text()


def test_sites_without_coordinates_stay_separate():
    sd = pd.DataFrame([station_day("x:1", np.nan, np.nan, 100.0), station_day("x:2", np.nan, np.nan, 120.0),
                       station_day("x:3", 28.6, 77.2, 90.0)])
    out = join.drop_duplicate_sites(sd)
    assert len(out) == 3 and out["site_id"].nunique() == 3
