# precipitation_window
**Question.** Over how many hours before the overpass (12, 24, 48, 72) should precipitation be summed?
**Data used.** Landsat 100 m surface temperature, 201 manifest scenes (landsat-c2-l2) of 2017 to 2023; clear cell =
flag 0, inside Berlin (aoi_100m). 175 scenes have at least 5 000 clear cells and were used (2017: 17, 2018: 28,
2019: 19, 2020: 22, 2021: 13, 2022: 31, 2023: 45), on 93 days. ERA5-Land hourly fields: the monthly NetCDF files
in the bucket (`_raw/dynamic/era5_land`), bilinear at 52.52 N 13.42 E; the Open-Meteo fallback was not needed.
Against the per-scene values the pipeline stored: r = 0.9999 (t2m), 0.9999 (radiation), 0.9997 (wind), 0.998 (72 h
precipitation, largest difference 2.0 mm).
**Criterion (fixed before the run).** The window with the highest R^2 is taken if the 95 % bootstrap interval (over
scenes) of its difference to the second best excludes zero. Otherwise 48 h.
**Outcome.** Leave-one-year-out R^2, pooled over out-of-fold predictions (95 % interval over scenes):
none 0.632 (0.536 to 0.706); 12 h 0.631 (0.537 to 0.706); 24 h 0.617 (0.518 to 0.694); 48 h 0.608 (0.502 to 0.687);
72 h 0.621 (0.522 to 0.697). Mean of the seven per-year R^2: 0.594, 0.589, 0.576, 0.567, 0.582 (same order).
Best window 12 h, second best 72 h: difference +0.010, interval -0.004 to +0.027, includes zero (resampling whole
days: -0.011 to +0.034). Difference to the model without precipitation: 12 h -0.015 to +0.015, 24 h -0.030 to
-0.001, 48 h -0.039 to -0.011, 72 h -0.021 to -0.003.
Signal: Spearman correlation of amplitude with the precipitation sum -0.29 (12 h), -0.20, -0.13, -0.22 (72 h).
Scenes with at least 0.1 mm: 40, 71, 117, 141 (at least 1 mm: 8, 30, 53, 83). ERA5-Land has more than 0 mm in
138, 164, 173 and 175 scenes, so "any rain" says little.
**Decision by the criterion.** The interval includes zero: **48 h**. This is the fallback, not a finding: no window
beats the model without precipitation, and 48 h has the lowest R^2 of the four.
**Details fixed before looking at R^2.** Residual = cell minus the mean of the clear cells of its 1 km block (10 x 10
cells, at least 50 clear). Pattern = mean residual of the training-year scenes, recomputed in every fold (cells need
20 scenes), so no held-out scene enters its pattern. Amplitude = OLS slope on it (at least 1 000 cells). Predictors:
t2m, radiation, wind at the nearest hour, log(1 + sum in mm), standardised in the training fold; plain OLS.
Bootstrap: 5 000 resamples, seed 0, of fixed out-of-fold predictions (no refit).
**Deviations.** `figure.png` is missing: matplotlib is not in the project environment (check.py writes it when it is
importable). Weather is read at one point; the pipeline uses the Berlin mean of the bilinear field.
**Caveats.** 99 of 102 overpass days have two adjacent frames (rows 23 and 24) over the same cells with near-equal
temperatures, so 175 scenes are about 93 independent days; the scene bootstrap is too narrow. 26 scenes fall under
5 000 clear cells at 100 m although the manifest lists at least 5 % clear. With the rasterised boundary polygon
(89 068 cells instead of 90 396) all R^2 change by less than 0.001, decision unchanged. Seven folds, May to
September only, one city. Checked: R^2 equals sklearn r2_score; one amplitude equals np.polyfit; in the scene of
2022-05-15 a Grunewald cell is cold (292.8 K) and Tempelhofer Feld warm (306.8 K). Not checked: ERA5 rain against stations.
