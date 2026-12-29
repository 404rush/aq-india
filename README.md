# aqindia

Daily PM2.5 estimates on a 10 km grid for India, including the many places that have no air quality monitor. The gaps between monitors are filled with NASA satellite aerosol data, weather and fire detections. Official monitor readings are checked before the model learns from them.

This is the Week 1 stage. It fetches every source for one region and period, then joins them onto one cell-by-day table. The model comes next.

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

Keys:

- OpenAQ: sign up at explore.openaq.org, then copy the key from the account settings.
- data.gov.in: sign up, then take a personal key from "My Account". The public sample key returns only 10 records.
- FIRMS: request a MAP_KEY at firms.modaps.eosdis.nasa.gov/api.
- Earthdata: register at urs.earthdata.nasa.gov. `earthaccess` reads `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD`, or a `~/.netrc` entry. MERRA-2 also needs the "NASA GESDISC DATA ARCHIVE" application approved in the Earthdata profile.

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
```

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

## Output

`data/processed/<region>_<from>_<to>/`

| File | One row per | Contents |
|---|---|---|
| `cell_days.parquet` | cell and day | AOD per satellite and combined, weather, boundary layer height, fires per satellite, ground summary |
| `station_days.parquet` | station and day | Daily PM2.5, hours observed, every quality flag (also days with no data) |
| `training.parquet` | usable site-day | The reading plus the features of its cell, and a `site_id` for holding out whole sites |
| `cpcb_audit.parquet` | published station-hour | The published PM2.5 index next to the index recomputed from hourly data |
| `coverage.md` | | How much of the table each source fills, the flag counts, the most flagged stations and the audit summary |

Dates and hours are India Standard Time. A fire detection, or a satellite pass, at 20:00 UTC belongs to the next India day. When a source has no data for a day, that day stays blank and is not set to zero. A weather or boundary layer value needs 18 of 24 hours. ERA5 weather is published about 5 days late, so in a run that reaches the last few days those days have no weather, and the report says so.

For fires, the FIRMS availability service says which dates each source holds. Each day comes from the archive (SP) if it covers that day, otherwise from near real time (NRT), otherwise it stays blank. The last NRT day is usually today, with overpasses still to come, so it stays blank too. An empty answer for a covered day means no fires were detected. Fire counts use NOAA-20 as the reference (`fires_cell`, `fires_50km`, `frp_50km`). The other satellites have their own columns. S-NPP fire data ended in November 2026, so its columns are blank after that, and a sum across satellites would change meaning over time. Fires are counted in a window of about 50 km that reaches outside the region, so edge cells still see fires upwind.

OpenAQ does not document whether its hourly values for India follow India hours or UTC hours, which are 30 minutes apart. Each value is placed on its start time plus 30 minutes, rounded down to the hour, so both kinds land on India hours. An hour built from fewer than 75% of its readings is treated as missing.

## How station readings are checked

Official readings have documented problems: hours missing at the worst times, readings above the instrument limit dropped, water sprayed near monitors. A flag means "look closer", not "this station lies". A flagged day is kept out of training and listed in the report.

| Flag | Rule |
|---|---|
| `bad_range` | An hour below 1 or above 1000 µg/m³ |
| `stuck` | The same value for 6 or more hours in a row |
| `at_ceiling` | An hour parked between 985 and 1000, just under the instrument limit |
| `low_coverage` | Fewer than 18 valid hours, including days with no data at all |
| `gaps_when_dirty` | 3 or more missing hours, and stations within 50 km were at least 30% more polluted than usual for those clock hours, compared with the hours this station did report. Needs a period of 7 days or more |
| `network_gap` | 3 or more hours when this station and at least half of the stations around it were silent together. A data outage looks the same, so read it with `censor_suspect` |
| `censor_suspect` | A gap next to a valid hour of 800 or more, or a reading at the ceiling |
| `dip_vs_neighbours` | 3 or more hours below half of the neighbours' median while that median is 100 or more |
| `low_vs_neighbours` | A daily mean under half of the neighbours' median daily mean, on a day when that median is 100 or more |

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

The tests run offline. Each fake response follows the shape of the real one: OpenAQ v3 JSON, data.gov.in records (all values as strings, `NA` for missing), FIRMS CSV, Open-Meteo multi-location JSON, and netCDF files laid out like Deep Blue and MERRA-2 files. One test runs the full `week1` command with only the network replaced.

## Data credits

NASA LANCE, LAADS DAAC and GES DISC (VIIRS Deep Blue, FIRMS, MERRA-2), OpenAQ, the Central Pollution Control Board through data.gov.in (Government Open Data License, India), and Open-Meteo with Copernicus ERA5 (CC BY 4.0).

﹏𓊝﹏
