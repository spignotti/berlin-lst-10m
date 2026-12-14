# weather_scalars
**Question.** Do the vapour pressure deficit (VPD) at the overpass and the mean radiation of the 72 h before it
explain how strongly the thermal pattern of Berlin shows on a day, beyond air temperature, radiation, wind and 48 h precipitation?
**Data used.** Landsat 100 m scenes of 2017 to 2023: 201 manifest scenes (landsat-c2-l2), 175 with at least 5 000 clear
cells inside Berlin (aoi_100m), all 175 with an amplitude (2017: 17, 2018: 28, 2019: 19, 2020: 22, 2021: 13, 2022: 31,
2023: 45), on 93 overpass days. ERA5-Land hourly monthly files, April to September of each year as one continuous
series, bilinear at 52.52 N 13.42 E. VPD = es(t2m) - es(d2m), Tetens as in the pipeline, computed on the native grid.
Radiation 72 h = mean of the 72 hourly de-accumulated values ending with the overpass hour.
**Criterion (fixed before the run).** A value joins if the 95 % interval (resampling overpass days) of the gain in R^2
over the base model excludes zero and the gain is at least 0.02. Otherwise the group stays at four values.
**Outcome.** Leave-one-year-out R^2, pooled, 95 % interval over days (5 000 resamples, seed 0):
base 0.608 (0.455 to 0.714); + VPD 0.565 (0.392 to 0.685); + radiation 72 h 0.729 (0.604 to 0.810);
+ both 0.704 (0.561 to 0.794).
Gain over base: VPD -0.044 (-0.073 to -0.023); radiation 72 h +0.120 (+0.040 to +0.217); both +0.096 (+0.008 to +0.191).
Correlation over 93 days with t2m / radiation / wind / log precipitation: VPD +0.89 / +0.42 / -0.08 / -0.31;
radiation 72 h +0.37 / +0.74 / -0.06 / -0.40. VPD with radiation 72 h: +0.49.
**Decision by the criterion.** VPD: interval excludes zero but on the negative side, gain below 0.02: **stays out**.
Radiation 72 h: interval excludes zero, gain 0.120 >= 0.02: **joins** (group of five values). Adding both is worse than
radiation 72 h alone (0.704 against 0.729), so VPD does not help in combination either.
**Details.** Residual, pattern (recomputed per fold from the training years), amplitude, folds, OLS with predictors
standardised on the training fold, and the scene selection are those of `precipitation_window`. Bootstrap resamples
whole days with fixed out-of-fold predictions (no refit). Day-level correlations use the mean over a day's scenes.
**Check against the neighbour.** Base R^2 0.608 equals its 48 h result (0.608). Scene bootstrap of the base: 0.503 to 0.687
(neighbour 0.502 to 0.687); the day bootstrap is wider (0.455 to 0.714) because the two frames of a day are not independent.
**Deviations.** None from the stated method. Weather is read at one point, not as the Berlin mean of the bilinear field.
The 72 h mean uses a continuous series, so it does not lose hours at a month start (the pipeline function does).
**Caveats.** About 93 independent days, seven folds, May to September, one city. VPD is mostly air temperature (r = 0.89),
which explains why it adds nothing. The radiation 72 h gain has a wide interval (+0.04 to +0.22); its sign and size were
not checked on other cities or years. Not checked: ERA5-Land d2m and radiation against stations.
