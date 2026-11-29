# Paired scene bootstrap: L4 vs L1

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| L4 | 0.3801 | 0.3756 | 0.3767 | 0.3775 | 0.0024 |
| L1 | 0.4118 | 0.4064 | 0.4143 | 0.4108 | 0.0040 |

## Paired scene difference (A - B)

Point estimate: -0.0176; 95% percentile CI [-0.0351, 0.0002] (B=10000, rng_seed=0, unit=scene).

Scenes where L4 is better: 70.4%; ties: 0.0%; scenes where L1 is better: 29.6%.

## Per-seed differences (A - B)

- seed 0: -0.0316
- seed 1: -0.0309
- seed 2: -0.0376

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate -0.0176; 95% percentile CI [-0.0404, 0.0079] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
