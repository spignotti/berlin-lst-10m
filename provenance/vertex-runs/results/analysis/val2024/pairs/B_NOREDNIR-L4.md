# Paired scene bootstrap: NO-RED-NIR-IDX vs L4

Split: validation; metric: mae_100m (lower_is_better); retained scenes: 27.

## Seed summaries (pooled overall metrics, not the primary estimand)

| arm | seed 0 | seed 1 | seed 2 | mean | SD (ddof=1) |
| --- | --- | --- | --- | --- | --- |
| NO-RED-NIR-IDX | 0.3851 | 0.3829 | 0.3838 | 0.3839 | 0.0011 |
| L4 | 0.3801 | 0.3756 | 0.3767 | 0.3775 | 0.0024 |

## Paired scene difference (A - B)

Point estimate: 0.0063; 95% percentile CI [-0.0022, 0.0158] (B=10000, rng_seed=0, unit=scene).

Scenes where NO-RED-NIR-IDX is better: 37.0%; ties: 0.0%; scenes where L4 is better: 63.0%.

## Per-seed differences (A - B)

- seed 0: +0.0049
- seed 1: +0.0073
- seed 2: +0.0071

Sign consistency: 3/3 same sign (0 tied).

## Dropped scenes

None.

## Sensitivity: overpass as resampling unit (not the frozen rule)

Sensitivity, not the frozen rule: scenes of one platform, path and date (adjacent rows of one overpass) are resampled together as one unit. The frozen rule resamples scenes.

Scene-equal point estimate 0.0063; 95% percentile CI [-0.0034, 0.0187] over 15 overpasses (27 scenes; B=10000, rng_seed=0).
