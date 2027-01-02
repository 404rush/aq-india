# Roadmap

Ideas for where aq-india goes next, in order of priority, with the items that need the most work or are least certain near the end. Each item says why it matters and how to tell whether it worked. Finished work moves to [CHANGELOG.md](CHANGELOG.md).

The priorities come from the first Delhi NCR model (v0.4.0, `models/delhi_ncr/report.md`):

- **New days:** on new days the model with same-day monitors ties the baseline (27.7 against 27.9 µg/m³).
- **Without monitors:** the model alone reads about 21 µg/m³ too high on new days.
- **Areas with no monitor:** estimates read about 12 µg/m³ too low.
- **CPCB feed:** the hourly feed has never reached the archive from GitHub.

## Now: make the data dependable

### 1. Fix the CPCB feed archive
- **Why:** the `cpcb-archive` branch does not exist yet. Every run so far has ended with "no answer" from data.gov.in, and the feed itself may have stopped updating on 30 December 2026. Without the archive there is no record of what the official feed showed, and no later check of revised values.
- **Steps:**
  - Confirm from outside GitHub whether the feed answers and how old its newest `last_update` is.
  - Detect a stale feed (newest reading more than a few hours old) and save no duplicate copies.
  - If GitHub's servers are the problem, add a way to run the snapshot from another machine on a schedule and push it to the same branch.
- **Done when:** the branch gains a new snapshot most hours, and a stale or silent feed shows as a warning with the date of its last update.

### 2. Keep a record of every daily run
- **Why:** a failed source is listed on the site for that day, but nothing shows how often sources fail or fall behind. The CPCB archive has never worked, and that is visible only in run logs. A site that claims to be daily needs a record that shows it.
- **Steps:**
  - Log each run: the date, whether the site was published, and for each source whether it updated and the newest day it holds.
  - Show a panel with each source's newest day and delay, plus its success rate over the last 30 and 90 days.
  - Warn when a delay is longer than usual.
- **Done when:** the site shows 90 days of run history, with the site published every day and each source the daily job needs updating on at least 95% of days.

### 3. Support an Earthdata token as well as a password
- **Why:** some people would rather give a token than a password to a workflow. earthaccess accepts `EARTHDATA_TOKEN`, but tokens expire after 60 days.
- **Steps:**
  - Accept either login.
  - Have the key check report the token's expiry date.
  - Warn two weeks before it expires.
- **Done when:** the key check passes with a token alone.

### 4. Read the live record
- **Why:** it is the only test with estimates published before the answer was known. The report's tie on new days needs this check.
- **Steps:** after about four weeks, read the live record's interval against the baseline, and split it by the inputs used and by distance to the nearest monitor.
- **Done when:** there is a first verdict on new days, good or bad, written into the changelog.

## Next: measure the model properly

### 5. Report by season
- **Why:** the model meets very different conditions through the year. Monsoon cloud hides satellite haze, winter traps smoke near the ground, and post-monsoon brings crop burning. One overall score can hide a season where the model fails.
- **Steps:**
  - Split every test in the model report into winter (December to February), summer (March to May), monsoon (June to September) and post-monsoon (October and November).
  - Do the same in the live record.
  - Say when a season has too few rows to judge.
- **Done when:** each model report and the live record give scores for each season, and the live record has covered a full year.

### 6. Report on the worst days
- **Why:** Very Poor and Severe days matter most to readers, and models of this kind tend to pull peaks towards the average.
- **Steps:**
  - Split the errors and the share inside the range by the observed national band.
  - Report separately on the first bad day of an episode.
  - Note that on the worst days the monitors themselves may miss readings (item 21), so measured errors there may look better than the truth.
- **Done when:** the report and the live record show accuracy for Very Poor and Severe days, and for the start of episodes.

### 7. Keep the range honest in every group
- **Why:** the range holds 80% of readings overall, but 86% in the held-out areas test, and it is not yet measured by season, band or satellite cover. A range that is too narrow on bad days misleads the most when it matters most.
- **Steps:**
  - Measure the share inside the range for each season, band and satellite cover.
  - Where a group drifts, calibrate it separately, as the range already is by distance to the nearest monitor.
  - Fall back to a wider group when there are too few rows.
- **Done when:** every group with enough rows holds between 75% and 85% of readings in every test.

## Then: fix the model's known weak spots

### 8. Tell built-up areas from open land
- **Why:** in areas with no monitor the estimates read about 12 µg/m³ too low. The model has no input that says how built up a cell is. Monitors are mostly in cities, so it learns city levels from satellite haze and fires alone.
- **Candidate inputs:**
  - built-up area (GHSL)
  - population (WorldPop)
  - land cover (ESA WorldCover)
  - road length (OpenStreetMap)
  - elevation

  These are fixed per cell, so each is fetched once, not daily.
- **Done when:** the bias in held-out areas moves close to zero and the mean error there falls, with the week-resampled interval agreeing.

### 9. See the late-afternoon fires
- **Why:** farmers in Punjab and Haryana now burn mostly after the midday satellite passes, so VIIRS counts miss most fires. The fire inputs then mean less each year.
- **Candidate inputs:**
  - MODIS on Aqua, which now passes later in the afternoon, through the same FIRMS key. Aqua's orbit is drifting, so this may not last.
  - Geostationary fire products that see the whole day. Their availability over India needs checking.
- **Also:** weight fires by wind direction, so smoke upwind of a cell counts and smoke downwind does not.
- **Done when:** errors on October and November days fall in the held-out days test.

### 10. Correct drift on new days
- **Why:** on new days the model alone reads about 21 µg/m³ too high with all inputs, and about 73 to 74 when boundary layer height or weather is missing. The monitor shift hides this near monitors but not far from them.
- **Steps:**
  - Check where the bias comes from: season, satellite changes, or a change in the monitors.
  - Try a running bias correction from the live record, or retrain more often.
- **Done when:** the bias of the model alone in the next two weeks test is within about 5 µg/m³.

### 11. Test a simple linear model
- **Why:** in aqi-forecast, ridge regression was almost as good as LightGBM. If that holds here, the simpler model is easier to explain and to trust.
- **Steps:** add ridge regression as another row in the report, with the same features, tests and monitor shift.
- **Done when:** the report shows whether the trees earn their complexity.

### 12. Add nitrogen dioxide from Sentinel-5P
- **Why:** NO₂ marks traffic and combustion, which satellite haze does not separate from dust or humidity.
- **Steps:** grid the daily TROPOMI NO₂ column onto the 0.1° cells, allowing for missing days.
- **Done when:** the held-out areas test improves, or the report shows that it does not and the input is dropped.

### 13. Use finer satellite haze
- **Why:** VIIRS Deep Blue is coarse next to a 10 km cell. MAIAC gives 1 km aerosol from MODIS.
- **Steps:** try MAIAC as an extra input, with an eye on the MODIS satellites' remaining life.
- **Done when:** errors on days with satellite haze fall.

### 14. Retrain each season
- **Why:** the "less reliable" note appears once days are more than 45 days past the training data.
- **Steps:**
  - Run the Colab notebook each season with the new months.
  - Keep each report, so that seasons can be compared.
  - Record the gain in the changelog.
- **Done when:** each season's model has its report and a changelog entry.

## Later: a more useful site

### 15. Look up a place
- **Why:** people think in localities, not grid cells.
- **Steps:**
  - Add a search box for a place name.
  - Show a chart of the cell's estimates over the last 120 days, with the nearest monitors' readings beside it.
- **Done when:** a reader can answer "how was the air where I live last month" in two clicks.

### 16. Let people download the data
- **Why:** researchers and journalists can reuse the grid only if it is easy to take away.
- **Steps:**
  - Offer a daily CSV of the grid, and a GeoTIFF if the size allows.
  - Document the site's JSON files as a simple read-only API, with the data licence beside them.
- **Done when:** a day's grid can be loaded into a spreadsheet or GIS tool without code.

### 17. Follow along without visiting
- **Why:** bad-air days matter most to people who will not check a website every morning.
- **Steps:**
  - Add an RSS feed of the daily bulletins.
  - Add a short summary for Very Poor and Severe days that can be sent to a chat channel.
- **Done when:** a reader can subscribe in a feed reader.

### 18. Reach more readers
- **Steps:**
  - Add a Hindi version of the interface and bulletins.
  - Link each national band to CPCB's official health advice. Write none of our own.
  - Run an accessibility check on colours, keyboard use and screen readers.
  - Check the layout on small phones.
- **Done when:** the site passes an accessibility check and the Hindi version covers the map and bulletins.

### 19. Join up with aqi-forecast
- **Why:** aqi-forecast forecasts monitor stations one to three days ahead, while aq-india estimates today between monitors. Together they would give a forecast map.
- **Steps:**
  - Share the cleaning and checking code.
  - Show station forecasts as a layer on this map.
- **Done when:** one site shows today's estimate and the station forecasts, with each project's scores beside them.

### 20. Make every estimate reproducible
- **Why:** the `data` branch is replaced every day with one backup, so the inputs behind an old estimate are lost. A write-up, or any dispute about a published number, needs the exact inputs and versions.
- **Steps:**
  - Record the code version and a hash of the model files with every estimate in the live record.
  - Archive each day's cell inputs, a few hundred rows a day, in monthly files on a separate branch or as release files.
  - Add a command that rebuilds any past day's estimates from the archive and checks that they match.
- **Done when:** any estimate from the last 90 days can be rebuilt exactly.

## Research

### 21. Do the official monitors go quiet on the worst days?
- **Why:** the station checks already flag readings at the instrument ceiling, gaps on dirty days, network gaps and likely censoring. Over a full winter these flags can show whether official monitors lose more data when the air is worst, and by how much.
- **Steps:** measure the share of missing hours against the region's pollution level, allow for ordinary outages, and test whether the pattern is stronger than chance.
- **Done when:** there is a short write-up with the method, the numbers and their limits, fair to both innocent and less innocent explanations.

### 22. Does the monitor shift beat distance weighting?
- **Why:** on new days it is a tie so far, and on past days it is a clear win. A short write-up would be useful to anyone who fills gaps between monitors.
- **Steps:** use the model report and at least one season of the live record.
- **Done when:** there is a write-up with the live numbers and their intervals.

## Harder: more work or less certain

### 23. Check against monitors outside the CPCB network
- **Why:** the model trains on CPCB monitors, so scoring it on other CPCB monitors is not independent. A reference monitor run by someone else, such as the US Embassy monitor in New Delhi, would be a true outside check.
- **Steps:** find which such monitors OpenAQ carries for the region, keep them out of training entirely, and score the estimates for their cells.
- **Catch:** there may be only one or two, so this is a spot check, not a full validation, and it depends on what OpenAQ carries.
- **Done when:** the report has a row for outside monitors, or a note that none are available.

### 24. Test on a region the model has never seen
- **Why:** this is the strongest test of how well the model transfers to new places, which is the point of estimating between monitors.
- **Steps:** score the Delhi NCR model on another region's data without retraining, then compare with that region's own model.
- **Catch:** it needs a full backfill of the second region first (item 25).
- **Done when:** the report shows the transfer score next to the local model's score.

### 25. Add more regions
- **Why:** the Indo-Gangetic Plain shares Delhi's winter problem, and many of its cities have few monitors, which is where estimates help most.
- **Steps:** add regions one at a time, each with its own backfill, model and report. Start with one whose climate differs from Delhi's, such as humid coastal Mumbai, and which has a fair number of monitors, so that the tests mean something.
- **Catch:** each region adds satellite downloads, GitHub Actions time, and one more report and live record to watch. Do it only after the Delhi NCR model's weak spots are fixed.
- **Done when:** each new region has a model report and a live record.


## Parked

These are not planned, and the reasons are kept here so the questions do not return without new facts.

- **Hourly estimates:** the polar satellites pass once or twice a day, so hourly maps would rest almost entirely on monitors and weather. Revisit if geostationary aerosol data for India becomes easy to use.
- **Deep learning:** the data is a table, and trees suit tables. Revisit only if better features stop helping.
- **Paid data or services:** the project stays free to run and free to read.
- **Validation in remote rural areas:** there are almost no reference monitors in rural India, which is why estimates are needed there in the first place. Accuracy there cannot be measured with public data, so it stays a stated limit in the README rather than a milestone. The most rural CPCB stations in a region can still be reported separately when item 24 is done.
- **Checking OpenAQ's copy against CPCB's own archive:** it would test the data pipeline, not the model, and matching hundreds of station names across the two sources is a lot of work. The station checks already catch most copying faults.

<!-- ﹏𓊝﹏ -->
