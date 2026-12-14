# series_min_coverage

**Question.** Each value of the map series is the deviation of a cell from the mean of all valid cells of that day. (a) Which share of the city must be valid for that mean to stand for the city? (b) How many days does a cell need in a year for its yearly mean deviation to be stable? Supplement: the same two questions when the day level is estimated jointly with the usual value of each place.

**Data.** The 10 m maps of arm L4 (`final/products/block1000-masked/l4/<year>/overpass`, under `BLST_THESIS_DATA`): 20 overpass days in 2025, 21 in 2026, one map per day. Averaged to the 100 m grid; a cell is valid when all 100 pixels are finite. City: 87 942 cells whose 100 pixels all lie inside `aoi_10m.tif`. Validity patterns: 157 days (2017 to 2024 from the `training_eligible` masks, 11, 15, 13, 13, 6, 19, 23, 16 per year; 2025 and 2026 from the maps, 20 and 21). On the 20 days of 2025 the map validity matches the masks exactly, so the all-pixel rule needed no relaxing.

**Joint day level** (supplement). Least squares fit of T = a(cell) + d(day) + e on all valid cell-days of the 41 map days of 2025 and 2026 together (exact solve of the normal equations; on synthetic data it agrees with backfitting to 1e-13 K and recovers a day level that the simple mean misses by 3 K). Cells in the fit: the 82 984 city cells valid on at least 3 of the 41 days. 415 cells have 1 or 2 valid days and stay out of the fit (their deviation is still T - d); 4 543 are never valid. a averages to zero over the 82 984 cells, so d is the model's mean of the day over them. Both years go into one fit because a is the usual value of the place over the period the series averages; a fit per year rests it on 20 days, half of them nearly empty (reported as a sensitivity).

The fit rests on two years. The only temperature maps in the thesis data are the 10 m products of 2025 and 2026. 2024 has one full-scene L4 map (`inference/val2024-fullscene`, seed 2, not the masked product) and three 1.6 km excerpts: one day from another product would add little to a and mix two products. 2017 to 2023 have no maps (training years). The training data hold only eligibility masks. Observed Landsat temperatures would need the network and are a different quantity (100 m observation, not 10 m model output).

**Criterion** (fixed before each run, `decisions/README.md`). (a) The lower edge of the lowest 5-point bin from which on every bin with at least 20 combinations has a 95th percentile of the relative bias below 0.10; for the simple and the joint estimator alike. (b) Per year the smallest n with Noise(n) at most half the signal; the larger of the two years.

**Outcome (a).** 5 reference days (2025-07-02, 08-11, 09-28; 2026-05-02, 05-26; 77 to 95 % valid), 780 combinations, all with cells left. Unit: the combination; median and percentile over combinations. Bias in K against the mean of all valid cells of the unmasked reference day; relative = |bias| / the reference day's spatial SD over its valid cells. Simple = mean of the valid cells left. Joint = d of the refitted model, with the other 40 days unchanged.

| share valid % | combinations | simple: median \|bias\| K | P95 \|bias\| K | median rel. | P95 rel. | joint: median \|bias\| K | P95 \|bias\| K | median rel. | P95 rel. |
|---|---|---|---|---|---|---|---|---|---|
| 0-5 | 168 | 0.95 | 3.48 | 0.27 | 0.886 | 0.32 | 1.27 | 0.08 | 0.444 |
| 5-10 | 116 | 1.01 | 1.98 | 0.28 | 0.500 | 0.23 | 0.79 | 0.06 | 0.287 |
| 10-15 | 84 | 0.83 | 1.99 | 0.23 | 0.466 | 0.21 | 0.79 | 0.06 | 0.224 |
| 15-20 | 40 | 0.74 | 1.65 | 0.22 | 0.405 | 0.20 | 0.61 | 0.06 | 0.179 |
| 20-25 | 19 | 0.39 | 1.39 | 0.10 | 0.376 | 0.16 | 0.52 | 0.05 | 0.119 |
| 25-30 | 22 | 0.33 | 1.08 | 0.11 | 0.365 | 0.14 | 0.57 | 0.04 | 0.163 |
| 30-35 | 25 | 0.55 | 1.38 | 0.15 | 0.348 | 0.12 | 0.43 | 0.03 | 0.148 |
| 35-40 | 21 | 0.40 | 1.46 | 0.13 | 0.318 | 0.15 | 0.51 | 0.04 | 0.162 |
| 40-45 | 26 | 0.48 | 1.03 | 0.13 | 0.267 | 0.09 | 0.41 | 0.03 | 0.111 |
| 45-50 | 36 | 0.53 | 1.10 | 0.15 | 0.250 | 0.09 | 0.33 | 0.03 | 0.113 |
| 50-55 | 43 | 0.49 | 0.97 | 0.16 | 0.242 | 0.12 | 0.45 | 0.03 | 0.133 |
| 55-60 | 38 | 0.47 | 0.96 | 0.13 | 0.230 | 0.10 | 0.42 | 0.03 | **0.098** |
| 60-65 | 35 | 0.50 | 0.98 | 0.14 | 0.214 | 0.13 | 0.40 | 0.03 | 0.095 |
| 65-70 | 24 | 0.14 | 0.77 | 0.05 | 0.192 | 0.08 | 0.22 | 0.02 | 0.076 |
| 70-75 | 27 | 0.11 | 0.94 | 0.04 | 0.205 | 0.09 | 0.38 | 0.02 | 0.082 |
| 75-80 | 23 | 0.04 | 0.22 | 0.01 | **0.055** | 0.08 | 0.12 | 0.03 | 0.053 |
| 80-85 | 17 | 0.05 | 0.23 | 0.01 | 0.052 | 0.06 | 0.12 | 0.02 | 0.031 |
| 85-90 | 7 | 0.01 | 0.29 | 0.00 | 0.064 | 0.08 | 0.14 | 0.02 | 0.032 |
| 90-95 | 9 | 0.08 | 0.15 | 0.02 | 0.034 | 0.08 | 0.10 | 0.02 | 0.022 |

- **Minimum share, simple: 75 %.** It rests on the 75 to 80 % bin alone (23 combinations); the higher bins have fewer than 20. The median signed bias is +0.30 to +0.53 K between 30 and 65 %: the cells that cloud patterns leave are warmer than the city mean.
- **Minimum share, joint: 55 %.** The bins from 55 to 80 % pass with 0.053 to 0.098; the 50 to 55 % bin fails with 0.133. The margin is thin: 55 to 60 % and 60 to 65 % pass at 0.098 and 0.095. The median signed bias of the joint estimator is -0.02 to +0.11 K in every bin, against up to +0.65 K for the simple one. Below 55 % the joint 95th percentile is still 0.11 to 0.44, about half that of the simple estimator.
- Floor: the unmasked joint fit already differs from the reference day's mean of valid cells by -0.08 to +0.11 K per reference day (the reference days themselves miss 5 to 23 % of the city). Part of the joint bias in the table is this floor, not the masking.
- Sensitivities, deciding nothing. One fit per year instead of both years together: 65 % (95th percentile 0.117 at 55 to 60 %, 0.111 at 60 to 65 %, 0.084 at 65 to 70 %). Measured against the unmasked joint fit instead of the reference day's mean (the shift the masking alone causes): 65 % (0.138 at 60 to 65 %).

**Outcome (b).** Unit: a draw of n days; noise pooled over cells (variance over draws, mean over cells), signal = SD over cells. 500 draws per n. Deviation = cell minus the simple mean of the day, or cell minus d of the joint fit on all 41 days.

| estimator, days used | days | signal K | n = 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|---|
| simple, 2025, share >= 75 % | 3 | 3.38 | 0.59 | | | | | |
| simple, 2026, share >= 75 % | 2 | 3.77 | | | | | | |
| joint, 2025, share >= 55 % | 8 | 3.43 | 0.79 | 0.54 | 0.38 | 0.29 | 0.22 | |
| joint, 2026, share >= 55 % | 5 | 3.39 | 0.48 | 0.34 | 0.20 | | | |
| simple, 2025, share >= 25 % | 10 | 3.16 | 0.87 | 0.60 | 0.45 | 0.37 | 0.30 | 0.14 |
| simple, 2026, share >= 25 % | 8 | 3.31 | 0.70 | 0.46 | 0.35 | 0.25 | 0.17 | |
| joint, 2025, share >= 25 % | 10 | 3.19 | 0.84 | 0.58 | 0.43 | 0.35 | 0.29 | 0.13 |
| joint, 2026, share >= 25 % | 8 | 3.32 | 0.68 | 0.44 | 0.34 | 0.25 | 0.16 | |

Noise(n) in K. Joint at 55 %: cells behind the noise at n = 2: 82 989 (2025) and 79 473 (2026); signal over 74 801 and 65 394 cells. Days at 55 %: 2025-05-07, 06-17, 07-02, 08-11, 08-12, 08-19, 09-28, 09-29; 2026-05-02, 05-03, 05-26, 05-27, 08-15.

- **Simple, by the criterion as written: not decidable.** At 75 % 2025 keeps 3 days and gives n = 2 (only 3 distinct pairs); 2026 keeps 2 days, and no n below the number of days remains.
- **Joint at 55 %: n = 2 in both years.** The noise at n = 2 (0.79 K in 2025, 0.48 K in 2026) is a quarter and a seventh of the signal, so the criterion is passed at the first step. 2026 has 5 days, so its curve ends at n = 4.
- Sensitivity at 25 %: n = 2 in both years for both estimators; the joint level lowers the noise by at most 0.03 K.

**Deviations from the README.**
- n stays below the number of days: n = all days has no spread by construction and would pass trivially.
- (b) is also run at 25 %, because the simple share from (a) leaves 2 and 3 days. The README asks for 25 % only if (a) gives no share.

**Caveats.**
- Five reference days, all clear days. A pattern laid on a clear day is not a cloudy day: the temperature next to cloud is lower (`landsat_cloud_mask`), which this check does not see.
- The simple 75 % sits on the floor of the reference days (77 % and up), so a bin above it needs a pattern that removes almost nothing; the 70 to 75 % bin fails at 0.21.
- The joint 55 % passes by 0.002 and 0.005 in its two lowest bins, and both sensitivities give 65 %. The reference days are the days with the most weight in a, and each stays in the fit with the cells the pattern leaves, so the check is slightly kinder to the joint estimator than a day that is cloudy in itself.
- The additive model gives every day the same spatial pattern; on a day with a stronger or weaker contrast the bias of a partly cloudy day scales with that difference. The table measures this, it does not remove it.
- The signal is the whole spatial pattern of the city (water, forest, sealed ground), so half of it is a loose bar; 0.5 to 0.8 K of noise at two days is large next to the differences the series is meant to show.
- The draws overlap with the full set of days, and only two years carry the result and the joint fit.
- The maps are the old run's model output for 2025 and 2026, the re-run's validation and test years.
- The run takes about 18 minutes on 8 cores (780 refits for each of the two joint variants).
