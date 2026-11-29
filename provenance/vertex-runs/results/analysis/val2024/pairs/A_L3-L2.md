# Paired scene bootstrap: L3 vs L2

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| L3 | 0.3951 | 0.3956 | 0.3997 | 0.3968 | 0.0025 |
| L2 | 0.3951 | 0.4014 | 0.4032 | 0.3999 | 0.0042 |

## Paired scene difference (A - B)

Point estimate: 0.0032; 95% percentile CI [-0.0026, 0.0096] (B=10000, rng_seed=0, unit=scene).

Scenes where L3 is better: 66.7%; ties: 0.0%; scenes where L2 is better: 33.3%.

## Per-seed differences (A - B)

- seed 0: -0.0000
- seed 1: -0.0058
- seed 2: -0.0035

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate 0.0032; 95% percentile CI [-0.0036, 0.0102] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
