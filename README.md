# aqindia

Daily PM2.5 estimates on a 10 km grid for India, including the many places that have no air quality monitor. The gaps between monitors are filled with NASA satellite aerosol data, weather and fire detections. Official monitor readings are checked before the model learns from them.

`week1` fetches every source for one region and period and joins them onto one cell-by-day table. `train` fits the PM2.5 model on those tables and reports its errors on days and areas it never saw. A daily job keeps the tables up to date, applies the model, and publishes the results as a public website on GitHub Pages.

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md), and planned work in [ROADMAP.md](ROADMAP.md).

## Sources

| Source | What | Access |
|---|---|---|
| NASA VIIRS Deep Blue L2 (SNPP, NOAA-20, NOAA-21) | Aerosol optical depth at 550 nm, about 6 km per retrieval | Earthdata login, through `earthaccess` |
| NASA MERRA-2 (M2T1NXFLX) | Hourly planetary boundary layer height | Earthdata login, through `earthaccess` |
| NASA FIRMS | VIIRS active fire detections, 375 m | Free MAP_KEY |
| OpenAQ v3 | Hourly PM2.5 from CPCB and state board monitors | Free API key |
| Open-Meteo archive (ERA5) | Temperature, humidity, wind, rain, pressure | No key |
| data.gov.in (CPCB live AQI feed) | The AQI sub-index CPCB publishes for each station | Free API key |

MODIS Terra stopped collecting data on 1 December 2026, and Aqua follows in 2027. For that reason, aerosol data comes from VIIRS only.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env    # then fill in the keys
```

### API keys

Five values are needed. All are free. The same names are used in both places they can go:

- **On your own computer:** in a `.env` file in the project folder (copy `.env.example`). The file is listed in `.gitignore`, so it is never committed.
- **For the live site:** as repository secrets on GitHub, under **Settings > Secrets and variables > Actions > New repository secret**. Only the workflows can read them; visitors never see them.

| Name | What it is | Where to get it | Used by |
|---|---|---|---|
| `OPENAQ_API_KEY` | OpenAQ API key | Sign up at explore.openaq.org, then copy the key from the account settings | Ground PM2.5 (`week1`, `daily`) |
| `FIRMS_MAP_KEY` | NASA FIRMS MAP_KEY | Request one at firms.modaps.eosdis.nasa.gov/api (sent by email) | Fires (`week1`, `daily`) |
| `EARTHDATA_USERNAME` | NASA Earthdata user name | Register at urs.earthdata.nasa.gov | Satellite aerosol and boundary layer height (`week1`, `daily`) |
| `EARTHDATA_PASSWORD` | NASA Earthdata password | The password of that account | Same as above |
| `DATA_GOV_IN_API_KEY` | data.gov.in API key | Sign up at data.gov.in, then copy the personal key from "My Account" (the public sample key returns only 10 records) | The hourly CPCB feed (`cpcb-snapshot`) |

One more step for the Earthdata account: in its profile, under **Applications > Authorized Apps**, approve **NASA GESDISC DATA ARCHIVE**, which MERRA-2 needs. If a download still fails with an authorisation error, approve the application that the error names in the same place. Instead of the two Earthdata lines, a local run can also use a `~/.netrc` entry for `urs.earthdata.nasa.gov`.

Open-Meteo (weather) needs no key.

Which secrets each workflow uses:

| Workflow | Secrets |
|---|---|
| Daily update (`daily.yml`) | `OPENAQ_API_KEY`, `FIRMS_MAP_KEY`, `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD` |
| Save CPCB feed (`cpcb-feed.yml`) | `DATA_GOV_IN_API_KEY` |
| Check API keys (`check-keys.yml`) | All five |

If a key is missing or refused, the daily job still updates the other sources and names the failed one on the site and in the bulletin.

#### Checking the keys

After adding or renewing a key, run **Actions > Check API keys > Run workflow**. It sends one small request to each service and shows a table on the run's summary page. Key values are never printed.

| Result | Meaning |
|---|---|
| ok | The service accepted the key |
| refused | The service answered and rejected the key. The run fails |
| missing | The secret is not set. The run fails, unless it is the optional `DATA_GOV_IN_API_KEY` |
| no answer | The service was down or slow, so the key was not tested. Run the check again later |

On your own computer, the same check reads the keys from `.env`:

```bash
python -m aqindia check-keys
```

## Run

```bash
# one month over Delhi NCR (210 cells)
python -m aqindia week1 --region delhi_ncr --month 2025-11

# leave sources out while testing
python -m aqindia week1 --region delhi_ncr --month 2025-11 --skip viirs pblh

# save the CPCB live feed; schedule this every hour
python -m aqindia cpcb-snapshot

# published values that changed, or appeared late, after first publication
python -m aqindia cpcb-revisions

# the daily job behind the website (see "The live site")
python -m aqindia daily --region delhi_ncr

# delete satellite files once they are on the grid (saves several GB a month)
python -m aqindia week1 --region delhi_ncr --month 2025-11 --delete-swaths

# train the model on every week1 month under data/processed, plus the daily store
python -m aqindia train --region delhi_ncr
```

To backfill many months without filling your own disk, use `notebooks/backfill_colab.ipynb` on Google Colab. It runs `week1` month by month with `--delete-swaths`, saves each month to Google Drive, skips months already saved, and trains the model at the end.

A cron line for the hourly snapshot, at 20 minutes past each hour so that the feed has updated:

```
20 * * * * cd /path/to/aqindia && .venv/bin/python -m aqindia cpcb-snapshot >> data/snapshot.log 2>&1
```

Raw responses are cached under `data/raw/`. The cache key includes the region and the request parameters. Data for recent dates is not cached, because upstream sources still fill in or revise those dates:

| Source | Cached when the period ended at least |
|---|---|
| OpenAQ | 3 days ago |
| Open-Meteo (ERA5 arrives about 5 days late) | 8 days ago |
| FIRMS near real time | 2 days ago |
| FIRMS standard processing | always; the key holds the archive's start date, and also its end date for chunks within 120 days of that end |

Sensor lists, satellite searches and the FIRMS availability check run on every call.

VIIRS downloads include only daytime swaths that cross the region. This is usually two or three files per satellite per day. MERRA-2 daily files are global, so they are downloaded one at a time, cut to the region and deleted before the next one.

## The live site

A scheduled GitHub Actions job runs the pipeline once a day and publishes a static site on GitHub Pages. Visitors need no keys and no setup: the keys are used only inside the job, and the site reads the files the job wrote.

The site has four parts:

- **Map:** the 10 km grid for a chosen day and layer (satellite haze, fires, temperature, humidity, wind, boundary layer height, rain), with each monitor shown by its daily PM2.5 band in the National AQI colours. Flagged monitors are drawn as dashed rings and are not used. Hovering (or tapping, on a phone) shows a cell's value. Once a model is committed (see "The model"), the map opens on **Estimated PM2.5** for every cell, in the same colours. Hovering shows the likely range, the inputs used and the distance to the nearest monitor that day.
- **Station check:** every monitor over the last 14 days, with its flags, plus the published AQI check.
- **Bulletin:** a short daily summary for the previous India day, also kept as Markdown in `bulletins/`.
- **About:** sources, limits, the **live record** (below) and the model report.

### How the daily job works

Each source arrives on its own schedule, so the job keeps a small store of processed tables (`store/<region>/`, one parquet file per month) and fills each day in as data turns up:

| Source | What the job does each day |
|---|---|
| Ground stations | Fetches the last 14 days again and reruns the checks, because late readings arrive and the checks compare days |
| Fires | Fetches the last 14 days again |
| Satellite aerosol | For each of the last 10 days, asks each satellite that has no standard product yet; uses the near real time copy until the standard one arrives |
| Weather | Fills in days once ERA5 publishes them (about 5 days late), up to 40 days back |
| Boundary layer height | Fills in days once MERRA-2 publishes them (a few weeks late), up to 75 days back |

Before any of this, the job runs the test suite. If a test fails, the job stops there: nothing is fetched or saved, and yesterday's site stays up. A site that is a day old is better than one built by broken code. The job installs the library versions pinned in `.github/constraints.txt`, so a new release upstream cannot change the results or stop the site unannounced; to upgrade, change a version there and run the tests.

If a source fails, including a missing or refused key, the other sources still update. The failure is named in that day's bulletin and on the map page, and the workflow run is marked as failed so that GitHub sends a notice. A source that has not delivered yet is shown as pending, not as zero.

Where things are kept:

- **The code branch** holds only code. The daily job does not commit to it.
- **The `data` branch** holds `store/` and `bulletins/`. Each run replaces it with one new commit, so it never builds up history; the version before is kept as `data-prev`. The run only replaces the branch after it has restored it (or confirmed that it does not exist yet), so a failed network call cannot wipe it.
- **The `cpcb-archive` branch** holds the hourly CPCB feed: one small PM2.5-only file per snapshot, in a folder per month. The hourly job adds one file without downloading the older ones, and the daily job downloads only the current and previous month. The job asks data.gov.in for PM2.5 only, in pages of 100, and waits up to two minutes for each page, because the feed is often slow. If it still does not answer, that hour is skipped and the run shows a warning instead of failing; a refused key does fail the run. Scheduled GitHub runs can also start late or be skipped when GitHub is busy. A missed hour cannot be recovered. This archive grows by roughly 200 MB a year.

### Turning it on

1. Push the repo to GitHub. A public repo is best: Actions minutes are free for public repos, and the hourly feed job uses about 24 short runs a day.
2. In **Settings > Secrets and variables > Actions**, add the five repository secrets listed under "API keys" above.
3. In **Settings > Pages**, set **Source** to **GitHub Actions**.
4. In the **Actions** tab, run **Daily update** once by hand (**Run workflow**). Its deploy step prints the site address. After that it runs every morning at about 08:47 India time.
5. Optionally run **Save CPCB feed** once by hand to create the `cpcb-archive` branch; it then runs every hour.

In a public repo, GitHub turns off scheduled workflows after 60 days without repository activity. The daily job otherwise writes only to the `data` branch, so when the code branch has had no commit for 50 days it adds an empty commit there ("Keep scheduled jobs active"). If the schedules are ever turned off anyway, GitHub sends an email and one click in the Actions tab turns them back on.

The region is set by `REGION` in `.github/workflows/daily.yml` (default `delhi_ncr`). On a new repo the site starts with recent days only and fills in going back as the job runs; for older months, run `week1` locally.

To preview the site locally after a run:

```bash
python -m aqindia daily --region delhi_ncr      # or: python -m aqindia publish
python -m http.server -d site 8000              # then open http://localhost:8000
```

## Output

`data/processed/<region>_<from>_<to>/`

| File | One row per | Contents |
|---|---|---|
| `cell_days.parquet` | cell and day | AOD per satellite and combined, weather, boundary layer height, fires per satellite, ground summary (and, in the daily store, the PM2.5 estimates) |
| `station_days.parquet` | station and day | Daily PM2.5, hours observed, network gap and feed outage hours, every quality flag (also days with no data) |
| `training.parquet` | usable site-day | The reading plus the features of its cell, and a `site_id` for holding out whole sites |
| `cpcb_audit.parquet` | published station-hour | The published PM2.5 index next to the index recomputed from hourly data |
| `coverage.md` | | How much of the table each source fills, the flag counts, the most flagged stations and the audit summary |

Dates and hours are India Standard Time. A fire detection, or a satellite pass, at 20:00 UTC belongs to the next India day. When a source has no data for a day, that day stays blank and is not set to zero. A weather or boundary layer value needs 18 of 24 hours. ERA5 weather is published about 5 days late, so in a run that reaches the last few days those days have no weather, and the report says so.

For fires, the FIRMS availability service says which dates each source holds. Each day comes from the archive (SP) if it covers that day, otherwise from near real time (NRT), otherwise it stays blank. The last NRT day is usually today, with overpasses still to come, so it stays blank too. An empty answer for a covered day means no fires were detected. Fire counts use NOAA-20 as the reference (`fires_cell`, `fires_50km`, `frp_50km`). The other satellites have their own columns. S-NPP fire data ended in November 2026, so its columns are blank after that, and a sum across satellites would change meaning over time. Fires are counted in a window of about 50 km that reaches outside the region, so edge cells still see fires upwind.

OpenAQ does not document whether its hourly values for India follow India hours or UTC hours, which are 30 minutes apart. Each value is placed on its start time plus 30 minutes, rounded down to the hour, so both kinds land on India hours. An hour built from fewer than 75% of its readings is treated as missing.

## The model

`python -m aqindia train` fits the PM2.5 model and writes it to `models/<region>/`, with a report (`report.md`, also shown in the site's About tab) and the scores in `meta.json`.

- **What it learns from:** checked station-days (flagged days left out) and the features of the cell the station sits in: satellite haze, weather, boundary layer height, fires, place, and time of year (as a circle, so late December and early January are close).
- **Method:** gradient-boosted trees (LightGBM) fitted to log(1 + PM2.5) at the 10th, 50th and 90th percentiles. The estimate is the middle one, a typical value for the cell-day rather than a mean. The range is widened by conformal calibration on held-out errors so that about 80% of readings fall inside it.
- **Same-day monitors:** the model's inputs never include that day's monitor readings, so on its own it can miss a swing that is visible at the monitors, such as a smog day that no input explains. The estimate is therefore shifted by the model's own errors at that day's monitors (in log space), weighted by exp(−distance / reach) and shrunk towards no shift where monitors are few or far: shift = Σ w·error / (Σ w + shrink). The reach (10, 25 or 50 km) and the shrink (0.25 or 1) are chosen on held-out days. Monitors further than three reach lengths are not used at all, so a cell with no monitor within that distance gets the model alone, and the hover says so. The range is calibrated separately for cells with a monitor in a touching cell and for cells further away; a cell with its own monitor uses the touching-cell range. The idea comes from the strongest inputs in aqi-forecast (the city's mean that day, and how unusual a day is).
- **Late inputs:** weather arrives about 5 days late and boundary layer height a few weeks late, so three versions are trained: all inputs, no boundary layer height, and satellite haze with no weather. Each cell-day uses the richest version its inputs allow, and the daily job redoes every day as inputs arrive. Before weather arrives, a cell gets an estimate only where the satellite saw haze, because place and season alone say too little about one day. The map and bulletin say which version was used.
- **Testing:** three tests, each on readings the model never saw and each set against a baseline of distance-weighted readings from other monitors. The baseline draws on every checked reading, as the live site does:
  - *Next two weeks* (the headline score): trained on data up to a cut-off date and scored on the 14 days after it, at the last three cut-offs. This is what the site does in the first two weeks after training; the report gives the dates this test covers. The baseline gets the other monitors' readings from that same day, so it is hard to beat near monitors; the model's value is mostly where there are none.
  - *Held-out days:* whole 14-day blocks left out at random, with data from before and after them kept in.
  - *Held-out areas:* whole 0.5° areas left out, while other areas' readings on the same days stay in. This matches filling in a past day for a place with no monitor.
  Every test leaves out all monitors in the scored row's own 10 km cell, for the shift and for the baseline, so the scores describe cells without a monitor. On held-out days the shift uses the other test monitors' held-out errors that day, as on a new day live; on held-out areas it uses the fitted errors at monitors in the areas kept in, as for a past day inside the training data. The tests assume every other monitor's reading for the day is in; the site's first estimate for a day often has only some of them, and the live record measures that case. The report gives the model alone, the model with monitors and the baseline side by side, split by distance to the nearest monitor and by days with and without satellite haze.
- **Is the gap real?** Readings on the same day or week are not independent, so the report resamples whole weeks (1,000 times) and gives a 90% interval for the difference in mean error between the model with monitors and the baseline, and between the model with and without monitors. It says "beats", "does not beat" or "no clear difference" from that interval, not from the point estimate. The published range uses the widest calibration of the three tests.
- **Drift:** the daily job does not retrain, so the tests cover the first two weeks after training. An estimate for a day more than 45 days past the training data, or in a month the model was not trained on (a month counts with 7 or more days of data), is marked "less reliable" on the map and in the bulletin. Retrain each season.
- **Needs:** at least 300 site-days from 8 sites, over about 70 days or more (a version is saved only if it could be tested on held-out days). A few months of one region is enough to start; months across a whole winter give a better model.

Training writes to a temporary folder and replaces `models/<region>/` only when it has finished, so a failed retrain keeps the previous model.

To put a model on the live site, commit `models/<region>/` to the main branch (about 3 MB gzipped; each retrain adds that much to the history, so retrain when there is a real gain, such as a new season of data). The daily job then adds `pm25_est`, `pm25_lo`, `pm25_hi`, `pm25_model` (3 all inputs, 2 no boundary layer height, 1 satellite haze with no weather), `pm25_alone` (without monitors), `pm25_near_km` (nearest monitor that day) and `pm25_check`, `pm25_check_lo`, `pm25_check_hi` (shifted only by monitors in other cells) to the store, the map and the bulletins. A model trained before the monitor shift existed still works, without the shift. If the model is removed, or its files cannot be read, the daily job removes the old estimates, and in the second case it reports the failure on the site and as a warning on the run. Without a model the site shows the inputs only.

Limits: the model only knows the places and seasons it was trained on. Monitors in Delhi NCR are mostly urban, so rural estimates carry more error than the report can show. The ground truth is the official network, so any bias in it, such as missing hours on the worst days, carries into the model.

### The live record

Every test above uses data from before the model was saved, and the test days were looked at while the model was being built. A fairer test is an estimate published before anyone knew the answer. This idea comes from the forecast log in aqi-forecast.

The daily job keeps the first estimate it publishes for each cell-day in `store/<region>/live_log_*.parquet` and never changes it, even when later runs improve the estimate or the model is retrained. Like the rest of the store, it keeps the last 400 days. Once the monitor readings for that day arrive (OpenAQ often delivers them a day or two late), the site scores those first estimates:

- Only days after the end of the model's training data count, and only estimates first published within 3 days of the day. When a model is first committed, the days between its training data and that date are all estimated at once with complete readings; those are not live, so they are left out.
- At a monitor, the estimate scored is the check estimate: shifted only by monitors in other cells, so it used no reading from that monitor's own cell.
- The baseline is distance weighting of the final readings at monitors in other cells that day. Many of those readings had not arrived when the estimate was first published, so the comparison favours the baseline.
- The 90% interval from resampling whole weeks says whether the gap is real.

The result is in the About tab, with the estimates as first published and as they are now. Each day's bulletin adds a line once that day can be scored.

## How station readings are checked

Official readings have documented problems: hours missing at the worst times, readings above the instrument limit dropped, water sprayed near monitors. A flag means "look closer", not "this station lies". A flagged day is kept out of training and listed in `coverage.md`.

| Flag | Rule |
|---|---|
| `bad_range` | An hour below 1 or above 1000 µg/m³ |
| `stuck` | The same value for 6 or more hours in a row |
| `at_ceiling` | An hour parked between 985 and 1000, just under the instrument limit |
| `low_coverage` | Fewer than 18 valid hours, including days with no data at all |
| `gaps_when_dirty` | 3 or more missing hours, and stations within 50 km were at least 30% more polluted than usual for those clock hours, compared with the hours this station did report. Needs a period of 7 days or more |
| `network_gap` | 3 or more hours when this station and at least half of the stations around it were silent together, not counting feed outages (below). A local outage still looks the same, so read it with `censor_suspect` |
| `censor_suspect` | A gap next to a valid hour of 800 or more, or a reading at the ceiling |
| `dip_vs_neighbours` | 3 or more hours below half of the neighbours' median while that median is 100 or more |
| `low_vs_neighbours` | A daily mean under half of the neighbours' median daily mean, on a day when that median is 100 or more |

A **feed outage** is an hour when at least 80% of the region's live stations are silent (needs 5 or more live stations; a station is live if it reported within 72 hours, so stations that have shut down do not count). That is a gap in the data source, such as OpenAQ falling behind, not a station going quiet, so those hours do not count towards `network_gap`. The exception is a silence that starts right after the region's hourly median reached 300 µg/m³ or more: a region-wide cut-off during a smog peak looks the same, so it stays in `network_gap`. Each station-day records its outage hours in `outage_hours` and its network gap hours in `network_gap_hours`.

Neighbours are stations from 0.3 km to 50 km away. A second sensor at the same site does not count as a neighbour, and only one sensor per site goes into training. "Usual for those clock hours" means the neighbours' median at that hour across the whole period, so a normal evening peak does not look suspicious.

Leaving flagged days out makes the training set lean towards cleaner days, because censoring and network gaps happen on the worst days. `station_days.parquet` keeps every day with its flags, so the model stage can decide how to use them.

## The CPCB live feed

The data.gov.in feed holds AQI sub-index numbers, not concentrations. For example, a CO entry of 111 is an index value. The PM index is computed from a 24-hour average. The feed also shows only the latest hour, so its history starts when the hourly snapshot job starts. For these reasons the feed is not used for training. It is kept because it is what the government publishes, and the published values can be checked:

- `cpcb-revisions` lists station-hours whose published value changed, appeared late or disappeared between snapshots.
- During `week1`, the PM2.5 index published for each station is compared with the index recomputed from OpenAQ's hourly concentrations for the same station (matched within 300 m). The recomputation uses the India National AQI breakpoints over the 24 hours before the published hour, so the run fetches one extra day of hourly data. The report gives the median ratio, how often the published value is at least 20% lower, and how many values were revised or published late.

OpenAQ copies its Indian data from the same CPCB monitors. So the audit is a consistency check (does the published index match the hourly data behind it?), not an independent measurement. Independent checks come later, from satellite estimates and low-cost sensors.

## Regions

`delhi_ncr`, `punjab_haryana`, `mumbai` and `india` are defined in `src/aqindia/config.py` as west, south, east, north. Add more there. The `india` region needs tens of thousands of Open-Meteo calls, which is over the free daily limit.

## Tests

```bash
pytest
```

The tests run offline, and the daily job runs them before it publishes. Each fake response follows the shape of the real one: OpenAQ v3 JSON, data.gov.in records (all values as strings, `NA` for missing), FIRMS CSV, Open-Meteo multi-location JSON, and netCDF files laid out like Deep Blue and MERRA-2 files. One test runs the full `week1` command with only the network replaced.

## Site credits

The map uses Leaflet (BSD 2-Clause, bundled in `site/vendor/leaflet`) and OpenStreetMap tiles.

## Data credits

NASA LANCE, LAADS DAAC and GES DISC (VIIRS Deep Blue, FIRMS, MERRA-2), OpenAQ, the Central Pollution Control Board through data.gov.in (Government Open Data License, India), and Open-Meteo with Copernicus ERA5 (CC BY 4.0).

﹏𓊝﹏
