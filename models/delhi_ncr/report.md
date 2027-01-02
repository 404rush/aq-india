# Model report: delhi_ncr

Trained 2027-01-02T10:54:38Z on 18449 site-days from 65 sites, 2025-10-01 to 2026-12-31. PM2.5 in µg/m³.

All scores are on data the model did not see:

- **Next two weeks:** trained on data up to a cut-off date and scored on the 14 days after it, at the last 3 cut-offs; this is what the site does in the first two weeks after training. Baseline: other monitors' readings on that same day.
- **Held-out days:** whole 14-day blocks left out at random, so the model has data from before and after them; baseline: other monitors' readings on that same day.
- **Held-out areas:** whole 0.5 degree areas left out, while other areas' readings on the same days stay in (filling a past day for a place with no monitor); baseline: readings in other areas on that day.

Read **Next two weeks** as the score for the site's new days. The estimate drifts as days move further past the training data, so retrain each season.

**Model alone** uses satellite haze, weather, fires, place and season. The site shows **model + same-day monitors**: the model shifted by its own errors at that day's monitors, more where they are near, not at all where none is within reach. The tests leave out every monitor in the scored row's own cell, for the shift and for the baseline, so they score cells without a monitor. They also assume every other monitor's reading for the day is in; the first estimate the site publishes often has only some of them, so judge that case by the live record on the site. The estimate is the middle (median) value. The range is the 10th to 90th percentile, widened so that about 80 % of held-out readings fall inside it, and it is narrower near monitors; the site uses the widest calibration of the three tests.

## Variant `full`: all inputs (17517 site-days)

Monitor shift: reach 25.0 km, shrink 0.25 (chosen on held-out days).

### Next two weeks

42 test days from 2026-10-21 to 2026-12-01. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 1488 | 27.7 | 36.1 | 0.697 | -2.3 | 80% | 93.7 |
| Model alone | 1488 | 55.7 | 68.6 | -0.096 | 20.7 | 80% | 206.2 |
| Model + monitors, rows the baseline can do | 1479 | 27.7 | 36.0 | 0.698 | -2.4 |  |  |
| Baseline (distance weighting) | 1479 | 27.9 | 36.3 | 0.692 | 3.5 |  |  |
| Model + monitors, nearest monitor in a touching cell | 1384 | 27.7 | 36.0 | 0.703 | -3.1 | 80% | 93.7 |
| Model + monitors, nearest monitor further away, or none within reach | 104 | 28.1 | 37.6 | 0.469 | 8.6 | 84% | 93.4 |
| Model + monitors, days with satellite haze | 1365 | 28.4 | 36.6 | 0.668 | -1.9 | 80% | 94.9 |
| Model + monitors, days without satellite haze | 123 | 20.2 | 29.9 | 0.849 | -6.1 | 86% | 80.8 |

No clear difference between the model with monitors and the baseline (mean error 0.2 µg/m³ lower; 90% interval from resampling whole weeks: -0.9 to 0.3).
Adding the monitors beats the model alone (mean error 28.0 µg/m³ lower; 90% interval from resampling whole weeks: -37.9 to -19.5).

### Held-out days

424 test days from 2025-10-01 to 2026-12-01. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 17517 | 16.4 | 25.1 | 0.876 | -2.1 | 80% | 57.0 |
| Model alone | 17517 | 27.7 | 42.1 | 0.653 | -2.8 | 80% | 86.5 |
| Model + monitors, rows the baseline can do | 17471 | 16.3 | 25.1 | 0.877 | -2.1 |  |  |
| Baseline (distance weighting) | 17471 | 18.3 | 26.9 | 0.858 | 1.3 |  |  |
| Model + monitors, nearest monitor in a touching cell | 16370 | 16.5 | 25.2 | 0.878 | -2.2 | 80% | 57.5 |
| Model + monitors, nearest monitor further away, or none within reach | 1147 | 15.0 | 24.1 | 0.807 | -0.3 | 81% | 49.7 |
| Model + monitors, days with satellite haze | 10604 | 19.1 | 28.2 | 0.853 | -1.9 | 80% | 66.0 |
| Model + monitors, days without satellite haze | 6913 | 12.1 | 19.6 | 0.87 | -2.3 | 80% | 43.1 |

The model with monitors beats the baseline (mean error 2.0 µg/m³ lower; 90% interval from resampling whole weeks: -2.3 to -1.6).
Adding the monitors beats the model alone (mean error 11.3 µg/m³ lower; 90% interval from resampling whole weeks: -14.1 to -8.7).

### Held-out areas

424 test days from 2025-10-01 to 2026-12-01. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 17517 | 21.9 | 34.2 | 0.771 | -12.3 | 86% | 88.8 |
| Model alone | 17517 | 22.8 | 35.8 | 0.749 | -13.0 | 86% | 84.7 |
| Model + monitors, rows the baseline can do | 17461 | 21.9 | 34.1 | 0.772 | -12.3 |  |  |
| Baseline (distance weighting) | 17461 | 22.6 | 34.1 | 0.772 | -5.5 |  |  |
| Model + monitors, nearest monitor in a touching cell | 6933 | 18.8 | 28.5 | 0.826 | -7.6 | 82% | 65.5 |
| Model + monitors, nearest monitor further away, or none within reach | 10584 | 24.0 | 37.4 | 0.74 | -15.4 | 89% | 104.0 |
| Model + monitors, days with satellite haze | 10604 | 25.1 | 37.0 | 0.746 | -13.8 | 87% | 103.4 |
| Model + monitors, days without satellite haze | 6913 | 17.1 | 29.4 | 0.709 | -9.9 | 85% | 66.3 |

The model with monitors beats the baseline (mean error 0.7 µg/m³ lower; 90% interval from resampling whole weeks: -1.3 to -0.2).
Adding the monitors beats the model alone (mean error 0.9 µg/m³ lower; 90% interval from resampling whole weeks: -1.2 to -0.6).

## Variant `no_blh`: no boundary layer height yet (18310 site-days)

Monitor shift: reach 25.0 km, shrink 0.25 (chosen on held-out days).

### Next two weeks

42 test days from 2026-11-16 to 2026-12-27. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 1382 | 24.9 | 31.7 | 0.648 | -1.8 | 80% | 85.4 |
| Model alone | 1382 | 76.0 | 86.8 | -1.634 | 72.8 | 78% | 313.5 |
| Model + monitors, rows the baseline can do | 1369 | 24.8 | 31.6 | 0.644 | -1.8 |  |  |
| Baseline (distance weighting) | 1369 | 26.4 | 33.4 | 0.6 | 4.2 |  |  |
| Model + monitors, nearest monitor in a touching cell | 1293 | 25.0 | 31.8 | 0.638 | -2.2 | 80% | 85.6 |
| Model + monitors, nearest monitor further away, or none within reach | 89 | 23.2 | 30.2 | 0.694 | 4.0 | 80% | 81.6 |
| Model + monitors, days with satellite haze | 1112 | 25.8 | 32.7 | 0.64 | -1.4 | 78% | 84.4 |
| Model + monitors, days without satellite haze | 270 | 21.3 | 27.2 | 0.634 | -3.6 | 86% | 89.2 |

The model with monitors beats the baseline (mean error 1.7 µg/m³ lower; 90% interval from resampling whole weeks: -2.9 to -0.7).
Adding the monitors beats the model alone (mean error 51.1 µg/m³ lower; 90% interval from resampling whole weeks: -63.1 to -35.5).

### Held-out days

450 test days from 2025-10-01 to 2026-12-27. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 18310 | 16.8 | 25.6 | 0.872 | -2.4 | 80% | 59.5 |
| Model alone | 18310 | 29.6 | 45.9 | 0.586 | -6.8 | 80% | 89.2 |
| Model + monitors, rows the baseline can do | 18254 | 16.7 | 25.4 | 0.873 | -2.4 |  |  |
| Baseline (distance weighting) | 18254 | 18.7 | 27.3 | 0.853 | 1.5 |  |  |
| Model + monitors, nearest monitor in a touching cell | 17106 | 16.9 | 25.6 | 0.874 | -2.5 | 80% | 60.0 |
| Model + monitors, nearest monitor further away, or none within reach | 1204 | 15.5 | 25.1 | 0.796 | -1.8 | 80% | 52.0 |
| Model + monitors, days with satellite haze | 11128 | 19.6 | 28.6 | 0.848 | -2.3 | 80% | 69.6 |
| Model + monitors, days without satellite haze | 7182 | 12.4 | 20.0 | 0.867 | -2.6 | 80% | 43.9 |

The model with monitors beats the baseline (mean error 2.0 µg/m³ lower; 90% interval from resampling whole weeks: -2.2 to -1.7).
Adding the monitors beats the model alone (mean error 12.8 µg/m³ lower; 90% interval from resampling whole weeks: -16.1 to -10.0).

### Held-out areas

450 test days from 2025-10-01 to 2026-12-27. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 18310 | 22.2 | 34.6 | 0.765 | -12.0 | 85% | 86.5 |
| Model alone | 18310 | 23.1 | 36.6 | 0.738 | -12.8 | 85% | 82.3 |
| Model + monitors, rows the baseline can do | 18244 | 22.1 | 34.5 | 0.766 | -11.9 |  |  |
| Baseline (distance weighting) | 18244 | 23.2 | 34.7 | 0.763 | -5.7 |  |  |
| Model + monitors, nearest monitor in a touching cell | 7266 | 19.2 | 29.1 | 0.818 | -7.1 | 80% | 63.2 |
| Model + monitors, nearest monitor further away, or none within reach | 11044 | 24.1 | 37.8 | 0.734 | -15.2 | 88% | 101.8 |
| Model + monitors, days with satellite haze | 11128 | 25.2 | 37.1 | 0.744 | -13.3 | 86% | 100.6 |
| Model + monitors, days without satellite haze | 7182 | 17.6 | 30.4 | 0.69 | -10.0 | 85% | 64.6 |

The model with monitors beats the baseline (mean error 1.1 µg/m³ lower; 90% interval from resampling whole weeks: -1.7 to -0.4).
Adding the monitors beats the model alone (mean error 1.0 µg/m³ lower; 90% interval from resampling whole weeks: -1.3 to -0.6).

## Variant `no_weather`: satellite haze, no weather yet (11248 site-days)

Monitor shift: reach 25.0 km, shrink 0.25 (chosen on held-out days).

### Next two weeks

36 test days from 2026-11-19 to 2026-12-30. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 1070 | 25.8 | 33.2 | 0.633 | -1.1 | 81% | 86.4 |
| Model alone | 1070 | 79.5 | 90.5 | -1.731 | 74.4 | 81% | 374.2 |
| Model + monitors, rows the baseline can do | 1061 | 25.6 | 33.0 | 0.628 | -1.3 |  |  |
| Baseline (distance weighting) | 1061 | 26.9 | 34.0 | 0.605 | 4.4 |  |  |
| Model + monitors, nearest monitor in a touching cell | 994 | 25.9 | 33.2 | 0.625 | -1.8 | 81% | 87.1 |
| Model + monitors, nearest monitor further away, or none within reach | 76 | 24.3 | 32.4 | 0.628 | 8.2 | 86% | 77.1 |
| Model + monitors, days with satellite haze | 1070 | 25.8 | 33.2 | 0.633 | -1.1 | 81% | 86.4 |

The model with monitors beats the baseline (mean error 1.2 µg/m³ lower; 90% interval from resampling whole weeks: -2.0 to -0.3).
Adding the monitors beats the model alone (mean error 53.8 µg/m³ lower; 90% interval from resampling whole weeks: -70.4 to -35.2).

### Held-out days

348 test days from 2025-10-01 to 2026-12-30. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 11248 | 19.9 | 29.0 | 0.842 | -2.6 | 80% | 73.3 |
| Model alone | 11248 | 42.4 | 60.4 | 0.315 | -7.7 | 80% | 133.0 |
| Model + monitors, rows the baseline can do | 11202 | 19.9 | 28.9 | 0.843 | -2.6 |  |  |
| Baseline (distance weighting) | 11202 | 21.7 | 30.5 | 0.825 | 2.0 |  |  |
| Model + monitors, nearest monitor in a touching cell | 10442 | 20.0 | 29.1 | 0.844 | -2.7 | 80% | 73.7 |
| Model + monitors, nearest monitor further away, or none within reach | 806 | 19.1 | 28.1 | 0.768 | -1.8 | 80% | 67.9 |
| Model + monitors, days with satellite haze | 11248 | 19.9 | 29.0 | 0.842 | -2.6 | 80% | 73.3 |

The model with monitors beats the baseline (mean error 1.8 µg/m³ lower; 90% interval from resampling whole weeks: -2.2 to -1.4).
Adding the monitors beats the model alone (mean error 22.5 µg/m³ lower; 90% interval from resampling whole weeks: -28.4 to -17.4).

### Held-out areas

348 test days from 2025-10-01 to 2026-12-30. Days close together share weather, so a short test span leaves a few points of noise in these numbers.

| Test | Rows | MAE | RMSE | R² | Bias | In range | Range width |
|---|---|---|---|---|---|---|---|
| Model + same-day monitors | 11248 | 26.3 | 39.0 | 0.714 | -13.3 | 84% | 93.7 |
| Model alone | 11248 | 28.7 | 43.0 | 0.654 | -14.0 | 81% | 92.4 |
| Model + monitors, rows the baseline can do | 11198 | 26.2 | 38.9 | 0.715 | -13.2 |  |  |
| Baseline (distance weighting) | 11198 | 27.0 | 38.9 | 0.715 | -8.1 |  |  |
| Model + monitors, nearest monitor in a touching cell | 4377 | 23.7 | 34.9 | 0.749 | -9.2 | 79% | 73.9 |
| Model + monitors, nearest monitor further away, or none within reach | 6871 | 28.0 | 41.5 | 0.695 | -15.9 | 87% | 106.3 |
| Model + monitors, days with satellite haze | 11248 | 26.3 | 39.0 | 0.714 | -13.3 | 84% | 93.7 |

No clear difference between the model with monitors and the baseline (mean error 0.8 µg/m³ lower; 90% interval from resampling whole weeks: -1.6 to 0.1).
Adding the monitors beats the model alone (mean error 2.4 µg/m³ lower; 90% interval from resampling whole weeks: -3.3 to -1.6).
