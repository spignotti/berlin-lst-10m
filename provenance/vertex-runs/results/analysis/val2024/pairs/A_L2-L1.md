# Paired scene bootstrap: L2 vs L1

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| L2 | 0.3951 | 0.4014 | 0.4032 | 0.3999 | 0.0042 |
| L1 | 0.4118 | 0.4064 | 0.4143 | 0.4108 | 0.0040 |

## Paired scene difference (A - B)

Point estimate: -0.0089; 95% percentile CI [-0.0194, 0.0004] (B=10000, rng_seed=0, unit=scene).

Scenes where L2 is better: 70.4%; ties: 0.0%; scenes where L1 is better: 29.6%.

## Per-seed differences (A - B)

- seed 0: -0.0166
- seed 1: -0.0050
- seed 2: -0.0112

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate -0.0089; 95% percentile CI [-0.0226, 0.0029] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
