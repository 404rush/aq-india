# Changelog

All notable changes to this project are listed here, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow the commit titles (`v0.3.0` and so on). Entries up to 0.3.0 were written after the fact from the commits.

## [0.4.1] - 2027-01-02

### Added
- `ROADMAP.md`: 25 planned items, each with the reason for it and how to tell whether it worked. They are in stages: dependable data, measuring the model, the model's known weak spots, a more useful site, and research. Items that need the most work or are least certain come last, and a "Parked" section explains what is not planned and why.

### Changed
- `pyproject.toml` version set to 0.4.1. It had stayed at 0.3.2 in the 0.4.0 release.
- README links to the roadmap.

## [0.4.0] - 2027-01-02

### Added
- **First trained model for Delhi NCR** (`models/delhi_ncr/`). The site now shows estimated PM2.5 for every cell, with a likely range, and the live record starts scoring first-published estimates from the next daily run.
  - Trained on 18,449 checked station-days from 65 sites, 2025-10-01 to 2026-12-31. Every month of the year is covered.
  - Variants saved: full, no_blh and no_weather. All three use a monitor shift with a 25 km reach and a shrink of 0.25.
  - Next two weeks test (all inputs, model with same-day monitors, cut-offs from 2026-10-21 to 2026-12-01): mean error 27.7 µg/m³, with 80% of readings inside the range. The baseline's mean error was 27.9 µg/m³, so there is no clear difference (90% interval -0.9 to 0.3).
  - Without weather or boundary layer height, the model with monitors beats the baseline in the next two weeks test: 24.9 against 26.4 µg/m³ with no boundary layer height, and 25.8 against 26.9 with no weather.
  - Held-out days test (all inputs): mean error 16.4 µg/m³ against the baseline's 18.3, a clear win (90% interval -2.3 to -1.6).
  - Full scores are in `models/delhi_ncr/report.md` and in the site's About tab.

### Notes
- Same-day monitors do most of the work on new days. In the next two weeks test, the model alone had a mean error of 55.7 µg/m³ and read 20.7 µg/m³ too high on average. With the monitor shift, the mean error fell to 27.7.
- In areas with no monitor (held-out areas test), the estimates read about 12 µg/m³ too low on average, and the range held 86% of readings instead of 80%.

## [0.3.2] - 2027-01-02

### Added
- **Key check** (`python -m aqindia check-keys`, and the "Check API keys" workflow, run by hand from the Actions tab): one small request to OpenAQ, FIRMS, NASA Earthdata and data.gov.in, with the result for each key in a table on the run's summary page. A refused key, or a missing one that the daily job needs, fails the run. A service that does not answer only gives a warning. Key values are never printed.

## [0.3.1] - 2027-01-02

### Added
- This changelog

### Changed
- `pyproject.toml` version set to 0.3.1. It had stayed at 0.1.0 since the first release.
- README links to the changelog.

### Fixed
- A comment in `config.py` said a region-wide silence can never come from readings over the instrument limit. Since 0.2.0 the outage rule allows for exactly that case.

## [0.3.0] - 2027-01-02

Ideas brought over from aqi-forecast.

### Added
- **Same-day monitor shift:** estimates are shifted towards the model's own errors at that day's monitors, weighted by distance and shrunk towards no shift where monitors are few or far. Monitors beyond three reach lengths are ignored. The reach and shrink are chosen on held-out days. The likely range is calibrated separately by distance to the nearest monitor.
- **Live record** (`liverecord.py`, `live_log_*.parquet` in the store): the first estimate published for each cell-day is kept unchanged and scored against monitor readings once they arrive, next to a baseline. Only days after the model's training data count, and only estimates published within 3 days of the day. The results are shown in the About tab, and each bulletin gets a "Live check" line.
- **Week-resampled comparisons:** the model report and the live record give a 90% interval for the difference in mean error, from resampling whole weeks, and say "beats", "does not beat" or "no clear difference".
- The daily job runs the test suite before it fetches anything. A failing test stops the job and leaves yesterday's site up.
- `.github/constraints.txt` pins numpy, pandas, pyarrow, requests, netCDF4, lightgbm and pytest for the daily job.
- New store columns: `pm25_alone`, `pm25_near_km`, `pm25_check`, `pm25_check_lo` and `pm25_check_hi`.
- The map hover shows the distance to the nearest monitor that day, or says the estimate is from the model alone.

### Changed
- Every model test leaves out all monitors in the scored row's own 10 km cell, for the shift and for the baseline, so scores describe cells without a monitor.
- The model report adds rows for the model alone, the model with monitors, and the model by distance to the nearest monitor.
- A model trained before 0.3.0 still works, without the shift.

### Fixed
- The range after the monitor shift held about 75% of readings instead of 80%, because later folds took their margins from bands already widened. Margins now come from the unwidened bands.
- Bulletins that had an estimate could also say "No model estimate for this day".

## [0.2.0] - 2027-01-02

### Added
- **PM2.5 model** (`model.py`, `python -m aqindia train`): LightGBM quantile models (10th, 50th and 90th percentiles) on log(1 + PM2.5). There are three variants for late inputs: all inputs, no boundary layer height, and satellite haze with no weather. The range uses conformal calibration. Models are saved gzipped in `models/<region>/` with `report.md` and `meta.json`. A retrain replaces the old model only when it finishes.
- **Model testing:**
  - "Next two weeks" (train up to a date, score the 14 days after it, at three cut-offs).
  - Held-out 14-day blocks, and held-out 0.5° areas.
  - Each test is set against a distance-weighting baseline that uses every checked reading.
  - A variant is saved only if it passes the held-out-days test.
- The daily job adds the estimates for every stored day once a model is committed. Old estimates are removed if the model is missing or cannot be read, and a broken model gives a warning on the run.
- **Site:** an "Estimated PM2.5" layer in National AQI colours, with the likely range and inputs on hover. The model report is shown in the About tab, and each bulletin has a section on the estimate for the whole area.
- Days more than 45 days past the training data, or in months the model never saw, are marked "less reliable".
- `week1 --delete-swaths` deletes satellite files once they are on the grid.
- `notebooks/backfill_colab.ipynb` backfills month by month on Google Colab, saves to Drive, skips months already done, and trains at the end.
- The `lightgbm` dependency.

### Changed
- **Feed outages:** an hour when at least 80% of the region's live stations are silent no longer counts towards `network_gap`, unless the region was very polluted just before. Station-days record `outage_hours` and `network_gap_hours`.
- Day of year is used as a circle (sine and cosine), so late December and early January are neighbours. The satellite count columns are no longer model inputs.

## [0.1.7] - 2027-01-01

### Fixed
- The ground stations step failed under pandas 3 when a column was entirely missing. The store update now writes whole columns with a numeric type.
- Bulletins for the last 14 days are rewritten each run as late readings arrive. Recent days say "so far" and note when they are incomplete. This fixes bulletins that reported "1 of 67 sites sent data" because of delays at OpenAQ.
- Failures recorded in the store say which file and line they came from.
- CPCB feed pages reduced from 250 to 100 records.

## [0.1.6] - 2027-01-01

### Fixed
- The hourly CPCB feed job timed out on data.gov.in. It now asks for PM2.5 only, in pages of 250, and waits up to two minutes per page. Pages already fetched are kept if a later one fails. An hour the feed does not answer is a warning on the run, not a failure. A refused key still fails.
- The hourly job's time limit went up from 15 to 25 minutes.

## [0.1.5] - 2027-01-01

### Fixed
- Workflows failed with exit code 126 because the helper scripts were committed without the executable bit. The scripts are now run through `bash`.

## [0.1.4] - 2027-01-01

### Added
- A keep-alive step in the daily job. It adds an empty commit when the code branch has been quiet for 50 days, because GitHub turns off schedules after 60 days without activity.
- A README section on which API keys are needed and where to put them.

### Fixed
- A daily test that depended on the date, after New Year.

## [0.1.3] - 2026-12-30

### Added
- **The static site** (`site/`): a map of the 10 km grid with each layer and the monitors in National AQI colours, a station check page, daily bulletins and an About page. Leaflet is bundled with the site.
- README sections on the live site, how the daily job works, and how to turn it on.

## [0.1.2] - 2026-12-30

### Added
- Leaflet's map images.

## [0.1.1] - 2026-12-30

### Added
- **GitHub Actions workflows:**
  - `daily.yml` updates the store, builds the site and deploys it to GitHub Pages.
  - `cpcb-feed.yml` saves the hourly CPCB feed.
- **Helper scripts** for the `data` branch (replaced every day, with `data-prev` as backup) and the `cpcb-archive` branch (partial clone, sparse reads).

## [0.1.0] - 2026-12-30

### Added
- **The daily job** (`daily.py`, `python -m aqindia daily`):
  - It keeps a store of monthly parquet tables and fills each day in as sources publish.
  - Ground and fires are fetched again for 14 days, satellite haze for 10, weather for 40 and boundary layer height for 75.
  - If one source fails, the others still run.
- **Publishing** (`publish.py`): site data files and daily bulletins.
- **CPCB feed audit:** published PM2.5 index values compared with the index recomputed from hourly readings.

## [0.0.6] - 2026-12-30

### Added
- Leaflet's licence file, and more entries in `.gitignore`.

## [0.0.5] - 2026-12-30

### Added
- README and `.env.example`.

## [0.0.4] - 2026-12-30

### Added
- Offline tests with fake responses shaped like each real API.

## [0.0.3] - 2026-12-30

### Added
- `.gitignore`.

## [0.0.2] - 2026-12-30

### Added
- **The Week 1 pipeline** (`python -m aqindia week1`):
  - Sources: OpenAQ hourly PM2.5, NASA VIIRS Deep Blue aerosol, NASA FIRMS fires, ERA5 weather through Open-Meteo, and MERRA-2 boundary layer height.
  - It grids everything to 0.1° and joins it into one cell-by-day table, plus training rows.
  - Hourly and daily station checks: out-of-range values, stuck sensors, readings at the instrument ceiling, low coverage, gaps on dirty days, network gaps, likely censoring, and dips below neighbours.
  - A client for the data.gov.in CPCB live feed.

## [0.0.1] - 2026-12-30

### Added
- `pyproject.toml`.

<!-- ﹏𓊝﹏ -->
